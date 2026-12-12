"""Activation statistics, SmoothQuant smoothing and INT8 fake quantization for OPT."""
from functools import partial

import torch
import torch.nn as nn

from .opt import layer0_inputs, linears, run_layer


@torch.no_grad()
def act_stats(model, batches, dev, keep_tokens=False):
    """Per input channel absmax of every linear's input (and absmax of its output),
    collected layer by layer. With keep_tokens, also store for the fc1 / q_proj inputs the
    fraction of all tokens with |x| >= 6, per channel."""
    xs, ctxs = layer0_inputs(model, batches, dev)
    stats = {}

    def hook(name, mod, inp, out):
        x = inp[0].reshape(-1, inp[0].shape[-1]).abs().float()
        cmax = x.max(dim=0).values
        omax = out.abs().max().float()
        s = stats.setdefault(name, {"in_ch": torch.zeros_like(cmax), "out": torch.zeros(()).to(cmax)})
        s["in_ch"] = torch.maximum(s["in_ch"], cmax)
        s["out"] = torch.maximum(s["out"], omax)
        if keep_tokens and (name.endswith("fc1") or name.endswith("q_proj")):
            s["hits"] = s.get("hits", 0) + (x >= 6.0).sum(dim=0).cpu()
            s["n_tok"] = s.get("n_tok", 0) + x.shape[0]

    for li, layer in enumerate(model.model.decoder.layers):
        layer.to(dev)
        hs = [m.register_forward_hook(partial(hook, f"model.decoder.layers.{li}.{n}"))
              for n, m in linears(layer).items()]
        xs = run_layer(layer, xs, ctxs)
        for h in hs:
            h.remove()
        layer.cpu()
    for s in stats.values():
        s["in_ch"], s["out"] = s["in_ch"].cpu(), s["out"].cpu()
        if "hits" in s:
            # pooled over all tokens, so short and long texts weigh by their length
            s["tok_ch"] = s.pop("hits").float() / s.pop("n_tok")
    return stats


@torch.no_grad()
def smooth_ln_fcs(ln, fcs, act_max, alpha):
    w_max = torch.stack([fc.weight.abs().max(dim=0).values for fc in fcs]).max(dim=0).values
    w_max = w_max.float().clamp(min=1e-5)
    s = (act_max.float().pow(alpha) / w_max.cpu().pow(1 - alpha)).clamp(min=1e-5)
    s = s.to(ln.weight.device, ln.weight.dtype)
    ln.weight.div_(s)
    ln.bias.div_(s)
    for fc in fcs:
        fc.weight.mul_(s.view(1, -1))
    return s


@torch.no_grad()
def smooth_opt(model, stats, alpha=0.5):
    # folding the scale into a LayerNorm only works if that LayerNorm feeds the Linear directly
    # (pre-norm). OPT-350M is post-norm; every other OPT size is pre-norm.
    if not model.config.do_layer_norm_before:
        raise ValueError("SmoothQuant for OPT requires pre-layer normalization")
    for li, layer in enumerate(model.model.decoder.layers):
        pre = f"model.decoder.layers.{li}."
        at = layer.self_attn
        smooth_ln_fcs(layer.self_attn_layer_norm, [at.q_proj, at.k_proj, at.v_proj],
                      stats[pre + "self_attn.q_proj"]["in_ch"], alpha)
        smooth_ln_fcs(layer.final_layer_norm, [layer.fc1], stats[pre + "fc1"]["in_ch"], alpha)


def _absmax_q(t, scale, qmax=127):
    return (t / scale).round().clamp(-qmax, qmax) * scale


def quant_weight(w, granularity):
    # kept in the weight's dtype (fp16) like the reference fake_quant.py; fp16 rounding of
    # w / scale can occasionally move a value one level compared with doing it in fp32
    if granularity == "per_channel":
        scale = w.abs().amax(dim=-1, keepdim=True)
    else:
        scale = w.abs().max()
    return _absmax_q(w, scale.clamp(min=1e-5) / 127)


def quant_act(x, granularity, static_max=None):
    if granularity == "none":
        return x
    if granularity == "per_token":
        scale = x.abs().amax(dim=-1, keepdim=True)
    elif granularity == "per_tensor":
        scale = x.abs().max()
    elif granularity == "static":
        scale = static_max
    else:
        raise ValueError(granularity)
    return _absmax_q(x, scale.clamp(min=1e-5) / 127)


class W8A8Linear(nn.Module):
    def __init__(self, lin, w_gran, a_gran, quant_out=False, in_max=None, out_max=None):
        super().__init__()
        self.weight = nn.Parameter(quant_weight(lin.weight.data, w_gran), requires_grad=False)
        self.bias = lin.bias
        self.a_gran, self.quant_out = a_gran, quant_out
        dev, dt = lin.weight.device, lin.weight.dtype
        self.register_buffer("in_max", None if in_max is None else in_max.to(dev, dt))
        self.register_buffer("out_max", None if out_max is None else out_max.to(dev, dt))

    def forward(self, x):
        x = quant_act(x, self.a_gran, self.in_max)
        y = nn.functional.linear(x, self.weight, self.bias)
        if self.quant_out:
            y = quant_act(y, self.a_gran, self.out_max)
        return y


def quantize_opt_w8a8(model, w_gran, a_gran, stats=None):
    """Replace all decoder linears. q/k/v outputs are quantized too, standing in for the
    INT8 BMMs in attention. `stats` (input channel max / output max) is needed for static."""
    for li, layer in enumerate(model.model.decoder.layers):
        pre = f"model.decoder.layers.{li}."
        for name, lin in list(linears(layer).items()):
            in_max = out_max = None
            if a_gran == "static":
                in_max = stats[pre + name]["in_ch"].max()
                out_max = stats[pre + name]["out"]
            q_out = name.split(".")[-1] in ("q_proj", "k_proj", "v_proj")
            parent = layer.get_submodule(name.rsplit(".", 1)[0]) if "." in name else layer
            setattr(parent, name.split(".")[-1], W8A8Linear(lin, w_gran, a_gran, q_out, in_max, out_max))
    return model

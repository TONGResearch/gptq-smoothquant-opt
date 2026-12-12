"""Layer-by-layer helpers for OPT: the full model stays on CPU and only one decoder
layer is on the GPU at a time, so the same code works for 125M up to 6.7B on 8 GB."""
import torch
import torch.nn as nn
from transformers import AutoTokenizer, OPTForCausalLM

from .gptq import GPTQ, rtn_


def load_opt(name):
    # eager = explicit matmul + softmax, the attention path the GPTQ reference ran on
    # (transformers 4.21). The default SDPA kernel gives slightly different logits.
    model = OPTForCausalLM.from_pretrained(name, dtype=torch.float16, attn_implementation="eager")
    model.config.use_cache = False
    model.eval()
    tok = AutoTokenizer.from_pretrained(name, use_fast=False)
    return model, tok


def linears(module):
    return {n: m for n, m in module.named_modules() if isinstance(m, nn.Linear)}


class _Stop(Exception):
    pass


@torch.no_grad()
def layer0_inputs(model, batches, dev):
    """Run embeddings only and return, per sample, the hidden states entering layer 0
    and the extra (args, kwargs) the decoder passes to every layer (mask, positions...).
    Samples can have different lengths (pile), so each keeps its own context; samples of
    the same shape share one to save memory."""
    dec = model.model.decoder
    front = [dec.embed_tokens, dec.embed_positions, dec.project_in]
    for m in front:
        if m is not None:
            m.to(dev)
    xs, ctxs, by_shape = [], [], {}

    def grab(mod, args, kwargs):
        x = args[0]
        xs.append(x)
        ctxs.append(by_shape.setdefault(tuple(x.shape[:2]), (args[1:], kwargs)))
        raise _Stop

    h = dec.layers[0].register_forward_pre_hook(grab, with_kwargs=True)
    try:
        for ids in batches:
            try:
                # no KV cache: samples of one shape share a context, a cache would make it stateful
                model(ids.to(dev), use_cache=False)
            except _Stop:
                pass
    finally:
        h.remove()
        for m in front:
            if m is not None:
                m.cpu()
    return xs, ctxs


def run_layer(layer, xs, ctxs):
    outs = []
    for x, (args, kwargs) in zip(xs, ctxs, strict=True):
        out = layer(x, *args, **kwargs)
        outs.append(out[0] if isinstance(out, tuple) else out)
    return outs


@torch.no_grad()
def quantize(model, calib, dev, method, bits, groupsize=-1, actorder=False,
             percdamp=0.01, blocksize=128, log=print):
    layers = model.model.decoder.layers
    if method == "rtn":
        for layer in layers:
            for lin in linears(layer).values():
                rtn_(lin, bits, groupsize)
        return {}

    xs, ctxs = layer0_inputs(model, calib, dev)
    errs = {}
    for li, layer in enumerate(layers):
        layer.to(dev)
        subs = linears(layer)
        g = {n: GPTQ(m) for n, m in subs.items()}
        hooks = [m.register_forward_hook(lambda m, inp, out, n=n: g[n].add_batch(inp[0].data))
                 for n, m in subs.items()]
        run_layer(layer, xs, ctxs)
        for h in hooks:
            h.remove()
        # all sublayers of a layer see inputs from the unquantized layer (reference behaviour,
        # i.e. no "true-sequential")
        for n in subs:
            errs[f"{li}.{n}"] = g[n].quantize(bits, blocksize, percdamp, groupsize, actorder)
            log(f"layer {li:2d} {n:16s} err {errs[f'{li}.{n}']:.2f}")
        del g
        xs = run_layer(layer, xs, ctxs)
        layer.cpu()
        torch.cuda.empty_cache()
    return errs


@torch.no_grad()
def perplexity(model, ids, dev, seqlen=2048):
    """Non-overlapping windows of `seqlen`, leftover tail dropped, same as GPTQ's opt_eval."""
    n = ids.shape[1] // seqlen
    windows = [ids[:, i * seqlen:(i + 1) * seqlen] for i in range(n)]
    xs, ctxs = layer0_inputs(model, windows, dev)
    for layer in model.model.decoder.layers:
        layer.to(dev)
        xs = run_layer(layer, xs, ctxs)
        layer.cpu()
        torch.cuda.empty_cache()

    dec = model.model.decoder
    tail = [dec.final_layer_norm, dec.project_out, model.lm_head]
    for m in tail:
        if m is not None:
            m.to(dev)
    nlls = []
    for x, w in zip(xs, windows):
        for m in tail:
            if m is not None:
                x = m(x)
        # loss in the logits' own dtype (fp16), then upcast: same as the reference opt_eval
        logits = x[:, :-1]
        target = w[:, 1:].to(dev)
        loss = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
        nlls.append(loss.float() * seqlen)
    for m in tail:
        if m is not None:
            m.cpu()
    return torch.exp(torch.stack(nlls).sum() / (n * seqlen)).item()

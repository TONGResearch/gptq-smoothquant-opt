"""Step 2a: look at per-channel activation magnitudes in OPT before/after smoothing.

    python act_outliers.py facebook/opt-1.3b --layer 12
Writes figures to figs/<model>/ and a small json summary to results/step2/<model>/.
"""
import argparse
import copy
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from quant.data import pile_calib
from quant.env import save, seed_all
from quant.opt import load_opt
from quant.w8a8 import act_stats, smooth_opt

ACT, WGT = "#257de0", "#f47230"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96"])

plt.rcParams.update({
    "axes.edgecolor": AXIS, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130, "font.size": 9,
})

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--layer", type=int, default=None, help="layer for the per-channel plots (default: middle)")
p.add_argument("--n", type=int, default=512, help="pile-val texts (512, same as the W8A8 runs)")
p.add_argument("--alpha", type=float, default=0.5)
a = p.parse_args()

seed_all(0)
dev = torch.device("cuda")
model, tok = load_opt(a.model)
short = a.model.split("/")[-1]
figdir = Path("figs") / short
figdir.mkdir(parents=True, exist_ok=True)

layers = model.model.decoder.layers
L = len(layers)
li = a.layer if a.layer is not None else L // 2
calib = pile_calib(tok, a.n)
st = act_stats(model, calib, dev, keep_tokens=True)


def key(i, name):
    return f"model.decoder.layers.{i}.{name}"


def w_colmax(lin):
    return lin.weight.detach().float().abs().amax(dim=0)


# --- 1. per-channel max |X| and max |W| for one layer, fc1 and q_proj inputs
fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True)
for ax, name, lin in [(axes[0], "self_attn.q_proj", layers[li].self_attn.q_proj),
                      (axes[1], "fc1", layers[li].fc1)]:
    x = st[key(li, name)]["in_ch"]
    ax.plot(x.numpy(), color=ACT, lw=1, label="activation  max|X_j|")
    ax.plot(w_colmax(lin).numpy(), color=WGT, lw=1, label="weight  max|W_j|")
    ax.set_yscale("log")
    ax.set_ylabel(f"{name} input")
    top = torch.topk(x, 3).indices.tolist()
    for c in top:
        ax.annotate(str(c), (c, x[c].item()), textcoords="offset points", xytext=(3, 2), fontsize=7)
axes[0].legend(frameon=False, loc="upper right")
axes[1].set_xlabel("input channel")
axes[0].set_title(f"{short}, layer {li}: per-channel absmax over {a.n} pile-val texts")
fig.tight_layout()
fig.savefig(figdir / f"channels_layer{li}.png")

# --- 2. heatmap layers x channels for q_proj input (log color)
M = torch.stack([st[key(i, "self_attn.q_proj")]["in_ch"] for i in range(L)])
fig, ax = plt.subplots(figsize=(9, 3.6))
im = ax.imshow(M.numpy(), aspect="auto", cmap=BLUES, norm=LogNorm(vmin=max(M.min().item(), 1e-2), vmax=M.max().item()),
               interpolation="nearest")
ax.grid(False)
ax.set_xlabel("channel")
ax.set_ylabel("layer")
ax.set_title("max |X| entering q/k/v, every layer")
fig.colorbar(im, ax=ax, label="max |X_j|")
fig.tight_layout()
# 390 dpi: at the default 130 dpi the image has fewer pixel columns than the 2048 channels and
# nearest-neighbour downsampling drops some of them (including outlier channels)
fig.savefig(figdir / "qkv_input_heatmap.png", dpi=390)

# --- 3. LLM.int8() style criterion: |x| >= 6 in >= 25% of layers and >= 6% of tokens.
# Our own approximation: a layer counts for channel j if the q/k/v input or the fc1 input
# (both LayerNorm outputs of the same residual stream) passes the 6% token threshold.
# The paper also tracks attention output projections, which we don't.
hidden = M.shape[1]
hit_layers = torch.zeros(hidden)
for i in range(L):
    hit = (st[key(i, "self_attn.q_proj")]["tok_ch"] >= 0.06) | (st[key(i, "fc1")]["tok_ch"] >= 0.06)
    hit_layers += hit.float()
systematic = torch.nonzero(hit_layers / L >= 0.25).flatten().tolist()
ratio = [(st[key(i, "fc1")]["in_ch"].max() / st[key(i, "fc1")]["in_ch"].median()).item() for i in range(L)]
ratio_q = [(st[key(i, "self_attn.q_proj")]["in_ch"].max() / st[key(i, "self_attn.q_proj")]["in_ch"].median()).item()
           for i in range(L)]

# --- 4. the same layer after smoothing
sm = copy.deepcopy(model)
smooth_opt(sm, st, a.alpha)
st2 = act_stats(sm, calib, dev)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for ax, (title, s, lin) in zip(axes, [("before", st, layers[li].fc1), (f"after, alpha={a.alpha}", st2, sm.model.decoder.layers[li].fc1)]):
    # weight drawn wide underneath, activation thin on top, so both stay visible when they coincide
    ax.plot(w_colmax(lin).numpy(), color=WGT, lw=2.4, label="weight  max|W_j|")
    ax.plot(s[key(li, "fc1")]["in_ch"].numpy(), color=ACT, lw=0.8, label="activation  max|X_j|")
    ax.set_yscale("log")
    ax.set_title(f"fc1 input, layer {li}, {title}")
    ax.set_xlabel("input channel")
axes[0].legend(frameon=False)
if a.alpha == 0.5:
    # s_j = sqrt(max|X_j| / max|W_j|) makes both maxima sqrt(max|X_j| * max|W_j|)
    axes[1].text(0.02, 0.95, "alpha = 0.5: both maxima become equal,\nso the two lines coincide",
                 transform=axes[1].transAxes, va="top", fontsize=7, color="#555555")
fig.tight_layout()
fig.savefig(figdir / f"smoothing_layer{li}.png")

summary = {
    "model": a.model,
    "n_texts": a.n,
    "systematic_outlier_channels": systematic,
    "max_over_median_fc1": ratio,
    "max_over_median_qkv": ratio_q,
    "top5_qkv_channels_per_layer": [torch.topk(M[i], 5).indices.tolist() for i in range(L)],
}
save(f"results/step2/{short}/outliers.json", summary)
print("systematic outlier channels (LLM.int8 criterion):", systematic)
print("max/median of q/k/v input per layer:", [round(r, 1) for r in ratio_q])

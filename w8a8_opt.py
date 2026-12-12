"""Step 2: W8A8 fake quantization of OPT, with and without SmoothQuant.

    python w8a8_opt.py facebook/opt-1.3b --w per_tensor --a per_tensor            # naive W8A8
    python w8a8_opt.py facebook/opt-1.3b --w per_tensor --a static --smooth 0.5   # SQ-O3
"""
import argparse

import torch

from quant.data import pile_calib, wikitext2_ids
from quant.env import save, seed_all
from quant.opt import load_opt, perplexity
from quant.w8a8 import act_stats, quantize_opt_w8a8, smooth_opt

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--w", choices=["per_channel", "per_tensor"], default="per_tensor")
p.add_argument("--a", choices=["none", "per_token", "per_tensor", "static"], default="per_tensor")
p.add_argument("--smooth", type=float, default=None, help="alpha; omit for no smoothing")
p.add_argument("--fp16", action="store_true", help="no quantization at all")
p.add_argument("--calib", type=int, default=512)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default=None)
a = p.parse_args()

dev = torch.device("cuda")
seed_all(a.seed)
model, tok = load_opt(a.model)
short = a.model.split("/")[-1]

stats = None
if not a.fp16 and (a.smooth is not None or a.a == "static"):
    # Stats are recomputed every run (about a minute on 1.3B) instead of cached on disk:
    # a cache keyed by name could silently reuse ranges from another model or input.
    calib = pile_calib(tok, a.calib)
    stats = act_stats(model, calib, dev)
    if a.smooth is not None:
        smooth_opt(model, stats, a.smooth)
        if a.a == "static":
            # static ranges have to be measured on the smoothed model
            stats = act_stats(model, calib, dev)

if not a.fp16:
    quantize_opt_w8a8(model, a.w, a.a, stats)

ppl = perplexity(model, wikitext2_ids(tok), dev)
tag = "fp16" if a.fp16 else f"w-{a.w}_a-{a.a}" + (f"_sq{a.smooth}" if a.smooth is not None else "")
if a.calib != 512:  # keep off-protocol runs from overwriting the main results
    tag += f"_calib{a.calib}"
print(f"{a.model} {tag} -> wikitext2 ppl {ppl:.2f}")
save(a.out or f"results/step2/{short}/{tag}.json", {"args": vars(a), "ppl": ppl})

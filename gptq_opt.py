"""Step 1: weight-only quantization of OPT, FP16 vs RTN vs GPTQ, WikiText-2 perplexity.

    python gptq_opt.py facebook/opt-125m --method gptq --wbits 4
"""
import argparse
import time

import torch

from quant.data import c4_calib, wikitext2_ids
from quant.env import save, seed_all
from quant.opt import load_opt, perplexity, quantize

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--method", choices=["fp16", "rtn", "gptq"], default="gptq")
p.add_argument("--wbits", type=int, default=4)
p.add_argument("--groupsize", type=int, default=-1)
p.add_argument("--act-order", action="store_true")
p.add_argument("--nsamples", type=int, default=128)
p.add_argument("--percdamp", type=float, default=0.01)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--split", default="test", help="wikitext-2 split used for perplexity")
p.add_argument("--out", default=None)
a = p.parse_args()

dev = torch.device("cuda")
seed_all(a.seed)
model, tok = load_opt(a.model)

t0 = time.time()
errs = {}
if a.method != "fp16":
    calib = c4_calib(tok, a.nsamples, 2048, a.seed) if a.method == "gptq" else None
    errs = quantize(model, calib, dev, a.method, a.wbits, a.groupsize, a.act_order, a.percdamp)
qtime = time.time() - t0

ppl = perplexity(model, wikitext2_ids(tok, a.split), dev)
bits = "" if a.method == "fp16" else f" w{a.wbits}"
print(f"{a.model} {a.method}{bits} -> wikitext2 ({a.split}) ppl {ppl:.2f}")

short = a.model.split("/")[-1]
tag = "fp16" if a.method == "fp16" else f"{a.method}_w{a.wbits}" + (f"_g{a.groupsize}" if a.groupsize > 0 else "") + ("_ao" if a.act_order else "")
save(a.out or f"results/step1/{short}/{tag}_s{a.seed}.json", {
    "args": vars(a),
    "ppl": ppl,
    "quant_seconds": qtime,
    "layer_errors": errs,
})

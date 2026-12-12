"""Side-by-side text continuation from FP16 and quantized OPT.

Quantized weights come from `gptq_opt.py ... --save`, stored under cache/quantized/<model>/<tag>.pt.

    python demo.py facebook/opt-1.3b --configs fp16 rtn_w3_s0 gptq_w3_s0

Decoding is greedy (no sampling, one beam), so the output is fixed for given weights and prompts.
Every output is kept, including short or empty ones that hit EOS early.
Prompts are read from demo/prompts.txt, one per line; a literal \\n inside a line is a newline.
"""
import argparse
from pathlib import Path

import torch

from quant.env import save
from quant.opt import load_opt

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--configs", nargs="+", default=["fp16"],
               help="fp16, or tags of saved runs such as rtn_w3_s0 / gptq_w3_s0")
p.add_argument("--prompts", default="demo/prompts.txt")
p.add_argument("--max-new-tokens", type=int, default=40)
p.add_argument("--out", default=None)
a = p.parse_args()

dev = torch.device("cuda")
short = a.model.split("/")[-1]
prompts = [line.rstrip("\n").replace("\\n", "\n")
           for line in Path(a.prompts).read_text(encoding="utf-8").splitlines() if line.strip()]

outputs = {}
for cfg in a.configs:
    model, tok = load_opt(a.model)
    if cfg != "fp16":
        path = Path("cache/quantized") / short / f"{cfg}.pt"
        model.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
    model.to(dev)
    outputs[cfg] = []
    for prompt in prompts:
        ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
        with torch.no_grad():
            out = model.generate(ids, do_sample=False, num_beams=1, max_new_tokens=a.max_new_tokens,
                                 use_cache=True, pad_token_id=tok.pad_token_id)
        outputs[cfg].append(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
    del model
    torch.cuda.empty_cache()

for i, prompt in enumerate(prompts):
    print("=" * 80)
    print(prompt)
    for cfg in a.configs:
        print(f"--- {cfg}")
        print(outputs[cfg][i].strip())

# one file per set of configs, so a second call never overwrites an earlier demo
save(a.out or f"results/demo/{short}/{'+'.join(a.configs)}.json", {
    "args": vars(a),
    "prompts": prompts,
    "outputs": outputs,
})

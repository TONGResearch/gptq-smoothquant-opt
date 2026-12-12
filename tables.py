"""Collect results/*.json into markdown tables, step 1 next to the paper numbers."""
import json
import statistics
from collections import defaultdict
from pathlib import Path

PAPER = {  # GPTQ Table 3, WikiText-2
    "opt-125m": {"fp16": 27.65, "rtn_w4": 37.28, "gptq_w4": 31.12, "rtn_w3": 1.3e3, "gptq_w3": 53.85},
    "opt-350m": {"fp16": 22.00, "rtn_w4": 25.94, "gptq_w4": 24.24, "rtn_w3": 64.57, "gptq_w3": 33.79},
    "opt-1.3b": {"fp16": 14.63, "rtn_w4": 48.17, "gptq_w4": 15.47, "rtn_w3": 1.3e4, "gptq_w3": 20.97},
}
COLS = ["fp16", "rtn_w4", "gptq_w4", "rtn_w3", "gptq_w3"]


def fmt(x):
    # >= 1000 printed like the paper (1.3e3): 2 significant digits, which is also the match rule
    if x >= 1000:
        mant, exp = f"{x:.1e}".split("e")
        return f"{mant}e{int(exp)}"
    return f"{x:.2f}"


def step1():
    seeds = defaultdict(dict)
    for f in Path("results/step1").glob("*/*.json"):
        r = json.loads(f.read_text())
        if r.get("env", {}).get("dirty") is not False:  # PROTOCOL: dirty-tree runs stay out
            continue
        a = r["args"]
        if a["split"] != "test" or a["groupsize"] != -1 or a["act_order"]:
            continue
        col = "fp16" if a["method"] == "fp16" else f"{a['method']}_w{a['wbits']}"
        m = a["model"].split("/")[-1]
        # only the protocol runs: GPTQ seeds 0-2 with 128 samples and 1% damping
        if a["method"] == "gptq" and (a["seed"] not in (0, 1, 2)
                or a.get("nsamples") != 128 or a.get("percdamp") != 0.01):
            continue
        cell = seeds[(m, col)]
        if a["seed"] in cell:
            raise ValueError(f"duplicate run for {m} {col} seed {a['seed']}: {f}")
        cell[a["seed"]] = r["ppl"]
    lines =["| model | " + " | ".join(COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    for m in PAPER:
        cells = []
        for c in COLS:
            v = list(seeds.get((m, c), {}).values())
            if not v or (c.startswith("gptq_") and len(v) != 3):
                cells.append("–")
                continue
            mean = statistics.mean(v)
            s = fmt(mean)
            if len(v) > 1:
                s += f" ± {statistics.stdev(v):.2f}"
            s += f" ({fmt(PAPER[m][c])})"
            cells.append(s)
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines.append("\nours (paper). ± = std over seeds.")

    # PROTOCOL judges the seed mean against the 2% rule; single seeds are listed, not judged
    lines += ["\nGPTQ deviation from the paper, per seed and for the mean:\n",
              "| model | config | seed 0 | seed 1 | seed 2 | mean |", "|---|---|---|---|---|---|"]
    for m in PAPER:
        for c in ("gptq_w4", "gptq_w3"):
            by_seed = seeds.get((m, c))
            if not by_seed:
                continue
            ref = PAPER[m][c]
            cells = [f"{100 * (by_seed[s] - ref) / ref:+.1f}%" if s in by_seed else "–" for s in (0, 1, 2)]
            if len(by_seed) == 3:
                mean = statistics.mean(by_seed.values())
                cells.append(f"{100 * (mean - ref) / ref:+.1f}%")
            else:
                cells.append("–")
            lines.append(f"| {m} | {c} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def step2():
    rows = []
    for f in sorted(Path("results/step2").glob("*/*.json")):
        if f.name == "outliers.json":
            continue
        r = json.loads(f.read_text())
        if r.get("env", {}).get("dirty") is not False:
            continue
        rows.append(f"| {f.parent.name} | {f.stem} | {r['ppl']:.2f} |")
    return "| model | config | ppl |\n|---|---|---|\n" + "\n".join(rows)


if __name__ == "__main__":
    print("## Step 1\n\n" + step1() + "\n\n## Step 2\n\n" + step2())

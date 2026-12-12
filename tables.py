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
    return f"{x:.3g}" if x >= 1000 else f"{x:.2f}"


def step1():
    runs = defaultdict(list)
    for f in Path("results/step1").glob("*/*.json"):
        r = json.loads(f.read_text())
        if r.get("env", {}).get("dirty") is not False:  # PROTOCOL: dirty-tree runs stay out
            continue
        a = r["args"]
        if a["split"] != "test" or a["groupsize"] != -1 or a["act_order"]:
            continue
        col = "fp16" if a["method"] == "fp16" else f"{a['method']}_w{a['wbits']}"
        m = a["model"].split("/")[-1]
        runs[(m, col)].append(r["ppl"])
    lines = ["| model | " + " | ".join(COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    for m in PAPER:
        cells = []
        for c in COLS:
            v = runs.get((m, c))
            if not v:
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

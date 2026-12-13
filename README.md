# GPTQ and SmoothQuant on small OPT models

I reproduced two quantization papers on models small enough for an 8 GB laptop GPU.

- **Step 1:** [GPTQ](https://arxiv.org/abs/2210.17323) weight-only quantization on OPT-125M, 350M and 1.3B, compared with Table 3 of the paper.
- **Step 2:** activation outliers in OPT-1.3B, and W8A8 with and without [SmoothQuant](https://arxiv.org/abs/2211.10438).

The short version: at 3 bits, plain round-to-nearest breaks OPT-1.3B (WikiText-2 perplexity goes from 14.62 to 13,338.87), while GPTQ keeps it at 21.17 (mean of three calibration seeds). With static W8A8, SmoothQuant brings perplexity from 15.88 down to 15.09.

All my measurements below come from the JSON files in [results/](results/); the paper's values in parentheses are typed into `tables.py`. `python tables.py` rebuilds the tables from them and only needs the standard library. I wrote down the comparison rules in [PROTOCOL.md](PROTOCOL.md) before running anything, and added dated notes there whenever I changed or clarified something later.

## Step 1: GPTQ, weight-only

These are the three smallest OPT models from [GPTQ Table 3](https://arxiv.org/pdf/2210.17323v2#page=7). Numbers are WikiText-2 perplexity (lower is better), with the paper's value in parentheses. GPTQ cells are mean ± sample std over seeds 0, 1 and 2.

| Model | FP16 | RTN 4-bit | GPTQ 4-bit | RTN 3-bit | GPTQ 3-bit |
|:---|---:|---:|---:|---:|---:|
| OPT-125M | 27.65 (27.65) | 37.28 (37.28) | 30.94 ± 0.10 (31.12) | 1.3e3 (1.3e3) | 54.23 ± 2.03 (53.85) |
| OPT-350M | 22.00 (22.00) | 25.94 (25.94) | 24.12 ± 0.12 (24.24) | 64.57 (64.57) | 33.76 ± 0.70 (33.79) |
| OPT-1.3B | 14.62 (14.63) | 48.19 (48.17) | 15.54 ± 0.18 (15.47) | 1.3e4 (1.3e4) | 21.17 ± 0.29 (20.97) |

RTN and [GPTQ](quant/gptq.py) use the same grid: asymmetric, one scale per output row. RTN rounds every weight on its own. GPTQ rounds one column at a time and uses calibration data to push the rounding error onto the columns it hasn't quantized yet.

Only the linear layers inside the decoder blocks are quantized. Per seed, GPTQ uses 128 random 2,048-token windows from C4, block size 128 and 1% damping. No grouping, no act-order.

How close is it? All 15 cells pass the rules in the protocol:

- FP16 and RTN are within 0.05 of the paper, except the two RTN 3-bit cells that the paper itself gives in scientific notation. Those match to two significant digits.
- All six GPTQ means are within 2%. The protocol didn't say explicitly whether the 2% check applies to the mean or to each run. I used the mean while the runs were still going and wrote it down in the [dated notes](PROTOCOL.md#dated-notes) afterwards.
- Individually, 3 of the [18 GPTQ runs](results/step1/) are more than 2% off. All three are 3-bit: OPT-125M seeds 0 and 2, and OPT-350M seed 1. `python tables.py` prints the per-seed deviations.

One thing I had to check was which WikiText-2 split the paper uses. [Appendix A.2.1](https://arxiv.org/pdf/2210.17323v2#page=13) says validation, but the [released data loader](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/datautils.py#L9-L13) loads test. I ran FP16 on both. On test all three models are within 0.006 of the paper; on [validation](results/checks/) I get 28.80, 22.79 and 15.13 (same order as the table), which is clearly further off. So everything here uses the raw test split. The [evaluator](quant/opt.py) [joins the texts](quant/data.py) with two newlines, cuts the result into non-overlapping 2,048-token windows and drops the incomplete last one.

## Step 2: activation outliers and W8A8 on OPT-1.3B

Some hidden channels in OPT carry much larger activations than the rest. At the input to the Q/K/V projections in layer 12, channel 1359 peaks at 12.5 times the median channel peak. If the whole tensor shares one INT8 scale, a channel like this can set the range, leaving most other channels only a few rounding levels.

![Peak absolute activation per channel and layer at the input to the attention projections](figs/opt-1.3b/qkv_input_heatmap.png)

The [outlier scan](results/step2/opt-1.3b/outliers.json) finds five channels that stand out across layers: 236, 654, 1177, 1359 and 1767. The [rule I used](act_outliers.py) is an approximation of the one in [LLM.int8()](https://arxiv.org/abs/2208.07339). A channel counts in a layer if at least 6% of the calibration tokens reach |x| ≥ 6 there, at either the Q/K/V input or the `fc1` input. It is reported if it counts in at least 6 of the 24 layers. The [layer 12 plot](figs/opt-1.3b/channels_layer12.png) shows both places.

SmoothQuant divides each input channel by a scale and multiplies the matching weight column by the same scale, so the layer computes the same thing before any rounding. With α = 0.5 the activation peak and the weight peak at `fc1` end up equal for every channel, which is why the two curves lie on top of each other in the right panel.

![Activation and weight peaks at the fc1 input in layer 12, before and after smoothing](figs/opt-1.3b/smoothing_layer12.png)

| Configuration | Weight scale | Activation scale | PPL |
|:---|:---|:---|---:|
| FP16 | – | – | 14.62 |
| Naive W8A8 | per tensor | per tensor, dynamic | 15.84 |
| Fine-grained W8A8 | per channel | per token, dynamic | 15.18 |
| Static W8A8 | per tensor | per tensor, static | 15.88 |
| SmoothQuant-O1 | per tensor | per token, dynamic | 14.76 |
| SmoothQuant-O2 | per tensor | per tensor, dynamic | 15.04 |
| SmoothQuant-O3 | per tensor | per tensor, static | 15.09 |

The SmoothQuant rows all use α = 0.5. O1 has the lowest perplexity, but comparing it with the fine-grained row also changes the weight granularity. The fair comparisons are the pairs where only smoothing changes: naive vs O2 (15.84 → 15.04) and static vs O3 (15.88 → 15.09).

I also swept α with static W8A8:

| Static W8A8 | no smoothing | α = 0 | α = 0.25 | α = 0.5 | α = 0.75 | α = 0.9 |
|:---|---:|---:|---:|---:|---:|---:|
| PPL | 15.88 | 17.02 | 15.65 | 15.09 | 14.98 | 14.98 |

α = 0 is worse than not smoothing at all, which surprised me at first. Without smoothing every scale is 1. At α = 0, each weight column is divided by its own peak magnitude *m* and its input channel is multiplied by *m*. Q, K and V share one *m* per channel. Channels that already had small activations can then end up closer to zero on the shared INT8 grid, and perplexity rises to 17.02.

The [implementation](quant/w8a8.py) follows the [SmoothQuant code](https://github.com/mit-han-lab/smoothquant) for calibration: 512 texts from the Pile validation set, shuffled with seed 42, each truncated to at most 512 tokens. Quantization is simulated. Weights and activations are rounded to symmetric INT8 levels (including the Q/K/V outputs, standing in for the INT8 attention matmuls), but the weights stay in FP16 and the matrix multiplications still run in floating point. So this only measures the effect on perplexity, not speed or memory. I only ran W8A8 on OPT-1.3B with one calibration set, and I haven't looked at 6.7B or larger. According to LLM.int8(), that is the scale at which outlier features like these spread to almost every layer.

## What 3-bit text looks like

I fixed [eight prompts](demo/prompts.txt) before generating anything and ran greedy decoding on OPT-1.3B, up to 40 new tokens each. GPTQ here is the [seed 0 model](results/exports/opt-1.3b/gptq_w3_s0_test.json) (20.83 PPL). Three of the outputs, cut short:

| Prompt | FP16 | RTN 3-bit | GPTQ 3-bit |
|:---|:---|:---|:---|
| Capital of Japan | `Tokyo.` | `What.` … | `The capital of Japan is Tokyo.` … |
| Red Planet | `Mars.` | `.` … | `The Red Planet is the planet that is known as the Red Planet.` … |
| `7 + 5 =` | `10.` … | `2` … | `7 + 5.` … |

GPTQ gets Japan right and then starts repeating the question. For the Red Planet it just restates the clue. FP16 gets the sum wrong too. Eight prompts are far too few to say anything about accuracy; the point is only to show what the failures look like. All 24 outputs are in [this file](results/demo/opt-1.3b/fp16+rtn_w3_s0+gptq_w3_s0.json).

## Reproducing

I ran everything on an RTX 4060 Laptop GPU (8 GB) under WSL2 Ubuntu 22.04, with Python 3.10.12, PyTorch 2.11.0+cu128, Transformers 5.20.2 and Datasets 5.2.0. [requirements.txt](requirements.txt) allows other versions, but I haven't tested them.

Install and run the CPU tests from the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

The experiments need CUDA and download the models and datasets on first use. The scripts write to `results/` and `figs/` relative to the current directory, so running them inside the repository would overwrite the committed files, and `tables.py` skips any result recorded with uncommitted changes. To avoid both, start from a clean checkout and run a copy of the code under the ignored `cache/` folder:

```bash
mkdir -p cache
run=$(mktemp -d "$PWD/cache/run.XXXXXX") &&
  cp -r ./*.py quant scripts demo "$run/" &&
  cd "$run"
```

Then run the 27 weight-only evaluations, the three FP16 validation-split checks and the W8A8 experiments. Both scripts finish by printing the tables.

```bash
bash scripts/step1.sh
for model in facebook/opt-125m facebook/opt-350m facebook/opt-1.3b; do
  python gptq_opt.py "$model" --method fp16 --split validation
done
bash scripts/step2.sh
```

For the generation demo, save the two 3-bit models first:

```bash
python gptq_opt.py facebook/opt-1.3b --method rtn --wbits 3 --seed 0 --save
python gptq_opt.py facebook/opt-1.3b --method gptq --wbits 3 --seed 0 --save
python demo.py facebook/opt-1.3b --configs fp16 rtn_w3_s0 gptq_w3_s0
```

Results go to `results/`, figures to `figs/` and the saved models to `cache/quantized/`, all inside the run directory. Each result file records the git commit, whether the working tree was clean, and the library versions.

## License

[MIT](LICENSE)

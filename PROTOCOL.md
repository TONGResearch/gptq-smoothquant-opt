# Comparison protocol (fixed before running)

Written before any number was produced. If a rule changes later, add a dated note below instead of editing the rule.

## Step 1: GPTQ, OPT weight-only

Target: GPTQ paper (arXiv 2210.17323 v2), Table 3, WikiText-2 perplexity.

| model | FP16 | RTN w4 | GPTQ w4 | RTN w3 | GPTQ w3 |
|---|---|---|---|---|---|
| OPT-125M | 27.65 | 37.28 | 31.12 | 1.3e3 | 53.85 |
| OPT-350M | 22.00 | 25.94 | 24.24 | 64.57 | 33.79 |
| OPT-1.3B | 14.63 | 48.17 | 15.47 | 1.3e4 | 20.97 |

Setup taken from the paper and the released code:

- per-row asymmetric min-max grid, no grouping, no act-order, damping 1% of mean diag(H), block size 128
- calibration: 128 random 2048-token windows from C4 shard `en/c4-train.00000-of-01024`, `random.seed(0)`
- only linear layers inside decoder blocks are quantized; embeddings, lm_head (and OPT-350M project_in/out) stay FP16
- perplexity: WikiText-2 raw, texts joined with `"\n\n"`, non-overlapping 2048 windows, tail dropped
- known ambiguity: the paper text says *validation* set, the released code loads `split='test'`. Default here is `test`; the other is run once as a check.

Match rules:

- FP16 and RTN are deterministic: expect |diff| ≤ 0.05 (numerics of fp16 kernels only).
- GPTQ: |diff| ≤ 2% relative counts as reproduced. Run seeds 0,1,2 and report mean ± std; the paper number is a single run.
- RTN w3 values printed as 1.3e3 / 1.3e4: match if the same order of magnitude and rounds to the same 2 significant digits.
- Anything outside these: open an entry in `NOTES.md` and chase it down before moving on. Don't tune anything to make a number match.

## Step 2: activation outliers + SmoothQuant, OPT-1.3B

- act scales: 512 texts from pile-val (`mit-han-lab/pile-val-backup`), shuffled with seed 42, truncated to 512 tokens (same as `generate_act_scales.py`)
- smoothing: s_j = max|X_j|^α / max|W_j|^(1-α), α = 0.5, applied to (self_attn_layer_norm → q,k,v) and (final_layer_norm → fc1) only
- fake quant, symmetric absmax INT8. Configs: naive W8A8 (per-tensor W, per-tensor dynamic A), per-channel W + per-token A, SQ-O1/O2/O3 (per-tensor W; A = per-token dyn / per-tensor dyn / per-tensor static). q/k/v outputs also quantized (stand-in for INT8 BMM).
- metric: same WikiText-2 perplexity as step 1.
- the paper has no OPT-1.3B WikiText numbers, so there is no target table here. Expectation to test: LLM.int8() says systematic outliers emerge around 6.7B, so the naive W8A8 gap at 1.3B should be much smaller than at 6.7B+.

## Environment

Recorded automatically into every result JSON (commit hash, dirty flag, library versions, GPU). A result from a dirty tree doesn't go into a table.

## Dated notes

- 2026-12-11. No rule changed. Two implementation details were aligned with the GPTQ reference after review: attention runs in eager mode (explicit matmul + softmax, as in transformers 4.21) and the eval cross-entropy is computed in fp16 before upcasting. Both were found by reading the reference code, not by looking at which setting gives closer numbers.
- 2026-12-11. Refinement of the step-2 expectation: LLM.int8() Appendix C already shows outlier features in some layers at 1.3B; what changes around 6.7B is that they spread to almost all layers and most sequence positions. So "smaller gap at 1.3B" is still the expectation, but outlier channels should be visible at 1.3B.
- 2026-12-12. The original rule specified three seeds and mean ± std but did not explicitly name the statistic for the 2% check. We used the three-seed mean in the interim review (22/27 runs) and confirmed that interpretation at 23/27. This note was added after all 27 runs. No cell verdict changed from that interpretation. All six GPTQ means pass. Three of 18 individual runs exceed 2%, so requiring every seed to pass would flag OPT-125M and OPT-350M at 3 bits. The per-seed table shows all runs.

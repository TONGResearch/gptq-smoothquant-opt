#!/usr/bin/env bash
# Step-2 grid on OPT-1.3B.
set -e
PY=${PY:-python}
M=${M:-facebook/opt-1.3b}
$PY act_outliers.py $M
$PY w8a8_opt.py $M --fp16
$PY w8a8_opt.py $M --w per_tensor  --a per_tensor               # naive W8A8
$PY w8a8_opt.py $M --w per_channel --a per_token                # fine-grained, no smoothing
$PY w8a8_opt.py $M --w per_tensor  --a static                   # O3 granularity, no smoothing
$PY w8a8_opt.py $M --w per_tensor  --a per_token  --smooth 0.5  # SQ-O1
$PY w8a8_opt.py $M --w per_tensor  --a per_tensor --smooth 0.5  # SQ-O2
$PY w8a8_opt.py $M --w per_tensor  --a static     --smooth 0.5  # SQ-O3
for al in 0.0 0.25 0.75 0.9; do
  $PY w8a8_opt.py $M --w per_tensor --a static --smooth $al
done
$PY tables.py

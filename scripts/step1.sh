#!/usr/bin/env bash
# Full step-1 grid: 3 models x {fp16, rtn, gptq} x {4, 3} bits, gptq with seeds 0-2.
set -e
PY=${PY:-python}
for m in facebook/opt-125m facebook/opt-350m facebook/opt-1.3b; do
  $PY gptq_opt.py $m --method fp16
  for b in 4 3; do
    $PY gptq_opt.py $m --method rtn --wbits $b
    for s in 0 1 2; do
      $PY gptq_opt.py $m --method gptq --wbits $b --seed $s
    done
  done
done
$PY tables.py

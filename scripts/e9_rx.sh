#!/usr/bin/env bash
# E9 takip, alici merkezli graf: kanal basina prep (graf + alici tarafi tablosal onbellek) ve koşular (yalniz CPU).
#   systemd-run --user --unit=cpm-e9-rx-<kanal> --collect -p WorkingDirectory=<kod> scripts/e9_rx.sh <kanal> <aileler...>
set -eo pipefail
CH=$1; shift
PY="$HOME/miniconda3/envs/cpmbench/bin/python"; export CUDA_VISIBLE_DEVICES=""
D="$HOME/cpmbench_r1/e1_v3/v3"; E9="$HOME/cpmbench_r1/results_r1/e9"; OUT="$HOME/cpmbench_r1/results_r1/e9_rx"
mkdir -p "$OUT/logs"
$PY scripts/e9_rx.py prep --dataset "$D" --channel "$CH" --workers 24 > "$OUT/logs/prep2_$CH.log" 2>&1
pids=()
for f in "$@"; do for s in 42 43 44 45 46; do
  $PY scripts/e9_rx.py run --dataset "$D" --tune-out "$E9" --out "$OUT" --channel "$CH" --family "$f" --seed "$s" --threads 4 \
    > "$OUT/logs/${CH}_${f}_$s.log" 2>&1 & pids+=($!)
done; done
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
exit $fail

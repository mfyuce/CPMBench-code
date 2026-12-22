#!/usr/bin/env bash
# Y4 : duzeltilmis T3 enjeksiyonu (v3_t3fix) uzerinde ana E9 secimleri, 5 tohum x 5 aile, yeniden ayar yok. Yalniz CPU.
#   systemd-run --user --unit=cpm-e9-t3fix --collect -p WorkingDirectory=<kod> scripts/e9_t3fix.sh <veri> <e9_dizini> <cikti>
set -eo pipefail
DATA=$1; TUNE=$2; OUT=$3
PY="$HOME/miniconda3/envs/cpmbench/bin/python"
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$OUT/logs"
log() { echo "[$(date '+%F %T')] $*" >> "$OUT/logs/hat.log"; }
log "prep"
$PY scripts/e9_tune.py prep --dataset "$DATA" --workers 32 > "$OUT/logs/prep.log" 2>&1
$PY -c "import sys;sys.path.insert(0,'scripts');from pathlib import Path;import e9_tune;e9_tune._setup(8);from nbr_features import nbr_table;nbr_table(Path('$DATA'),Path.home()/'.cache'/'cpmbench')" >> "$OUT/logs/prep.log" 2>&1
log "kosular"
run() { $PY scripts/e9_tune.py rerun --dataset "$DATA" --out "$OUT" --tune-out "$TUNE" --family "$1" --seed "$2" --threads "$3" \
          > "$OUT/logs/$1_$2.log" 2>&1 || echo "HATA $1 $2" >> "$OUT/logs/hat.log"; }
pids=()
for s in 42 43 44 45 46; do run lp $s 8 & pids+=($!); done
( for s in 42 43 44 45 46; do for f in lgbm xgb lgbm_nbr xgb_nbr; do run $f $s 16; done; done ) & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done
log "BITTI"

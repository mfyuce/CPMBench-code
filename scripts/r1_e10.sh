#!/usr/bin/env bash
# E10.5 : v4 verisi (T2/T5 puruzsuz kalici telafili iz, T5 gercek kimlik benign) + yeni GNN girdisi
# (pencerenin tum tikleri, CPM_GNN_WINDOW=all) + E10 arama uzayi (LP: beklenen-gorus grafi ve TransformerConv eklenir;
# CPM_SEARCH_SPACE=e10). Her aileye esit butce (K=24), 5 tohum, secim yalniz val (e9_tune select), tum denemeler denemeler.csv'de.
# LP isciler GPU'da (kart basina PER; baslarken baskasinin kullandigi kart atlanir), GBM isciler CPU'da.
# LP iscileri BEKLE birimi (ornegin kontrol kuyrugu) bitince baslar.
#   systemd-run --user --unit=cpm-r1-e10 --collect -p WorkingDirectory=<kod> scripts/r1_e10.sh <e1> <cikti> "0 1 3" [PER] [BEKLE]
set -eo pipefail
E1=$1; OUT=$2; GPUS=$3; PER=${4:-4}; WAIT_UNIT=${5:-}
PY="$HOME/miniconda3/envs/cpmbench/bin/python"
export CPM_GNN_WINDOW=all CPM_SEARCH_SPACE=e10
DATA="$E1/v4"; mkdir -p "$OUT/logs"
log() { echo "[$(date '+%F %T')] $*" >> "$OUT/logs/hat.log"; }
NGBM=${NGBM:-4}; MAXUSED=${MAXUSED:-2000}   # kartta bu kadar MiB doluysa atlanir

log "prep (v4, pencere=all, uzay=e10)"
CUDA_VISIBLE_DEVICES= $PY scripts/e9_tune.py prep --dataset "$DATA" --workers 32 > "$OUT/logs/prep.log" 2>&1
CUDA_VISIBLE_DEVICES= $PY -c "import sys;sys.path.insert(0,'scripts');from pathlib import Path;import e9_tune;e9_tune._setup(8);from nbr_features import nbr_table;nbr_table(Path('$DATA'),Path.home()/'.cache'/'cpmbench')" >> "$OUT/logs/prep.log" 2>&1
log "prep bitti"

pids=()
for i in $(seq 1 "$NGBM"); do
  CUDA_VISIBLE_DEVICES= $PY scripts/e9_tune.py worker --dataset "$DATA" --out "$OUT" --families lgbm xgb lgbm_nbr xgb_nbr \
    --threads 8 --name g$i > "$OUT/logs/w_g$i.log" 2>&1 & pids+=($!)
done
if [ -n "$WAIT_UNIT" ]; then
  log "LP: $WAIT_UNIT bitmesi bekleniyor"
  while systemctl --user is-active -q "$WAIT_UNIT"; do sleep 300; done
fi
for g in $GPUS; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" | tr -d ' ')
  if [ "$used" -gt "$MAXUSED" ]; then log "GPU $g dolu ($used MiB), atlandi"; continue; fi
  for k in $(seq 1 "$PER"); do
    CUDA_VISIBLE_DEVICES=$g $PY scripts/e9_tune.py worker --dataset "$DATA" --out "$OUT" --families lp --threads 4 \
      --name lp$g.$k > "$OUT/logs/w_lp$g.$k.log" 2>&1 & pids+=($!)
    sleep 10
  done
  log "GPU $g: $PER LP isci"
done
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
log "tarama bitti (hata=$fail)"
CUDA_VISIBLE_DEVICES= $PY scripts/e9_tune.py select --out "$OUT" > "$OUT/logs/select.log" 2>&1
log "secim bitti"

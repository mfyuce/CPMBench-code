#!/usr/bin/env bash
# Y3 = b : karisik siddet (v3_sevmix) uzerinde E9 taramasi (5 aile x 5 tohum x 24 deneme, yalniz-val secim),
# sonra yeni uzlasi yapilandirmalariyla E8 (12 ayar + siddet 0.5 tohum 43/44 tekrari). Yalniz CPU.
#   systemd-run --user --unit=cpm-e9-sevmix --collect -p WorkingDirectory=<kod> scripts/e9_sevmix.sh <e1_dizini> <cikti> <e8_settings>
set -eo pipefail
E1=$1; OUT=$2; SETTINGS=$3
PY="$HOME/miniconda3/envs/cpmbench/bin/python"
export CUDA_VISIBLE_DEVICES=""
DATA="$E1/v3_sevmix"; mkdir -p "$OUT/logs"
log() { echo "[$(date '+%F %T')] $*" >> "$OUT/logs/hat.log"; }
NLP=${NLP:-24}; NGBM=${NGBM:-3}

log "prep"
$PY scripts/e9_tune.py prep --dataset "$DATA" --workers 32 > "$OUT/logs/prep.log" 2>&1
$PY -c "import sys;sys.path.insert(0,'scripts');from pathlib import Path;import e9_tune;e9_tune._setup(8);from nbr_features import nbr_table;nbr_table(Path('$DATA'),Path.home()/'.cache'/'cpmbench')" >> "$OUT/logs/prep.log" 2>&1
log "tarama: $NLP LP + $NGBM GBM isci"
pids=()
for i in $(seq 1 "$NLP"); do
  $PY scripts/e9_tune.py worker --dataset "$DATA" --out "$OUT" --families lp --threads 4 --name lp$i > "$OUT/logs/w_lp$i.log" 2>&1 & pids+=($!)
done
for i in $(seq 1 "$NGBM"); do
  $PY scripts/e9_tune.py worker --dataset "$DATA" --out "$OUT" --families lgbm xgb lgbm_nbr xgb_nbr --threads 8 --name g$i \
    > "$OUT/logs/w_g$i.log" 2>&1 & pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
log "tarama bitti (hata=$fail)"
$PY scripts/e9_tune.py select --out "$OUT" > "$OUT/logs/select.log" 2>&1
log "secim bitti"

# E8: yeni uzlasi yapilandirmalari
E8="$OUT/e8"; mkdir -p "$E8/logs"
jobs="$OUT/logs/e8_jobs.txt"; : > "$jobs"
while read -r name data rest; do
  [ -z "$name" ] && continue
  echo "$name 42 $data${rest:+ $rest}" >> "$jobs"   # sonda bosluk yok: xargs -L satiri birlestirir
done < "$SETTINGS"
for s in 43 44; do echo "v3_sev05_s$s $s $E1/v3_sev05" >> "$jobs"; done
run_e8() {  # run_e8 <aile> <threads> <name> <seed> <data> [ek]
  local f=$1 th=$2 name=$3 seed=$4 data=$5; shift 5
  $PY scripts/e9_tune.py e8 --dataset "$data" --out "$E8" --tune-out "$OUT" --family "$f" --name "$name" --seed "$seed" \
    --threads "$th" "$@" > "$E8/logs/${f}_$name.log" 2>&1 || echo "HATA $f $name" >> "$OUT/logs/hat.log"
}
export -f run_e8; export PY E8 OUT
( while read -r name seed data rest; do for f in lgbm xgb lgbm_nbr xgb_nbr; do run_e8 "$f" 16 "$name" "$seed" "$data" $rest; done; done < "$jobs" ) &
gp=$!
xargs -P 14 -L 1 bash -c 'run_e8 lp 4 "$@"' _ < "$jobs"
wait "$gp"
log "E8 BITTI"

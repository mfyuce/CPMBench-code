#!/usr/bin/env bash
# Y5 : E8 (genelleme/varyant) ayarlarini duzeltilmis T3 verisinde ana E9 uzlasi yapilandirmalariyla yeniden kos
# (yeniden ayar yok). 12 ayar + siddet 0.5 tohum 43/44 tekrari, 5 aile. Yalniz CPU.
#   systemd-run --user --unit=cpm-e9-e8t3 --collect -p WorkingDirectory=<kod> scripts/e9_e8_t3fix.sh <e1_dizini> <e9_dizini> <cikti>
set -eo pipefail
E1=$1; TUNE=$2; OUT=$3
PY="$HOME/miniconda3/envs/cpmbench/bin/python"
export CUDA_VISIBLE_DEVICES=""
E8="$OUT/e8"; mkdir -p "$E8/logs" "$OUT/logs"
log() { echo "[$(date '+%F %T')] $*" >> "$OUT/logs/hat_e8.log"; }
META="$E1/scenarios.csv"
S="$OUT/logs/e8_settings.txt"; : > "$S"
for t in Town04 Town05 Town10HD; do echo "holdout_town_$t 42 $E1/v3_t3fix --holdout town=$t --scenario-meta $META" >> "$S"; done
for w in ClearNoon ClearSunset CloudyNoon CloudySunset WetNoon; do echo "holdout_weather_$w 42 $E1/v3_t3fix --holdout weather=$w --scenario-meta $META" >> "$S"; done
for v in v3_sev05 v3_sev20 v3_duty55 v3_mixed; do echo "$v 42 $E1/${v}_t3fix" >> "$S"; done
for s in 43 44; do echo "v3_sev05_s$s $s $E1/v3_sev05_t3fix" >> "$S"; done
cp "$S" "$E8/settings.txt"
# onbellek: her yeni veri icin bir kez (paralel isler ayni onbellegi yarisarak kurmasin)
for d in v3_t3fix v3_sev05_t3fix v3_sev20_t3fix v3_duty55_t3fix v3_mixed_t3fix; do
  log "prep $d"
  $PY scripts/e9_tune.py prep --dataset "$E1/$d" --workers 32 > "$OUT/logs/prep_e8_$d.log" 2>&1
  $PY -c "import sys;sys.path.insert(0,'scripts');from pathlib import Path;import e9_tune;e9_tune._setup(8);from nbr_features import nbr_table;nbr_table(Path('$E1/$d'),Path.home()/'.cache'/'cpmbench')" >> "$OUT/logs/prep_e8_$d.log" 2>&1
done
run_e8() {  # run_e8 <aile> <threads> <name> <seed> <data> [ek]
  local f=$1 th=$2 name=$3 seed=$4 data=$5; shift 5
  $PY scripts/e9_tune.py e8 --dataset "$data" --out "$E8" --tune-out "$TUNE" --family "$f" --name "$name" --seed "$seed" \
    --threads "$th" "$@" > "$E8/logs/${f}_$name.log" 2>&1 || echo "HATA $f $name" >> "$OUT/logs/hat_e8.log"
}
export -f run_e8; export PY E8 TUNE OUT
log "E8 basliyor"
( while read -r name seed data rest; do for f in lgbm xgb lgbm_nbr xgb_nbr; do run_e8 "$f" 16 "$name" "$seed" "$data" $rest; done; done < "$S" ) &
gp=$!
xargs -P 14 -L 1 bash -c 'run_e8 lp 4 "$@"' _ < "$S"
wait "$gp"
log "E8 BITTI"

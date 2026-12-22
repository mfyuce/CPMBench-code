#!/usr/bin/env bash
# H2-6: kasaba disarida birakma, 5 tohum (e15_r1 kademe 1'de yalniz tohum 42 vardi). Veri v3_r1, yeniden ayar YOK (E9 secimi),
# test = disarida birakilan kasabanin butun senaryolari; egitim/dogrulama yalniz diger iki kasaba. Yalniz CPU. Biten is atlanir.
#   systemd-run --user --unit=cpm-town --collect -p WorkingDirectory=<kod> scripts/holdout_town5.sh <e1_v3> <e9> <v3_r1> <yeni_dizin>
set -eo pipefail
E1=$1; E9=$2; DATA=$3; OUT=$4/sonuc
PY="${PY:-$HOME/miniconda3/envs/cpmbench/bin/python}"; LPJ="${LPJ:-12}"
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$OUT/logs/is"
git rev-parse HEAD > "$OUT/kod_sha.txt"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/hat.log"; }
is() {
  local n=$1; shift
  [ -f "$OUT/logs/is/$n.ok" ] && return 0
  if "$@" > "$OUT/logs/is/$n.log" 2>&1; then touch "$OUT/logs/is/$n.ok"; else echo "[$(date '+%F %T')] HATA $n" >> "$OUT/logs/hat.log"; return 1; fi
}
export -f is; export PY OUT E1 E9 DATA
Q="$OUT/logs/q.txt"; : > "$Q"
for s in 42 43 44 45 46; do for t in Town04 Town05 Town10HD; do for f in lp lgbm_nbr; do
  th=4; [ $f = lp ] || th=8
  echo "is ${t}_${f}_s$s $PY scripts/e9_tune.py e8 --dataset $DATA --out $OUT --tune-out $E9 --family $f --name holdout_town_${t}_s$s --seed $s --threads $th --holdout town=$t --scenario-meta $E1/scenarios.csv" >> "$Q"
done; done; done
log "basla: $(wc -l < "$Q") is"
xargs -a "$Q" -d '\n' -P "$LPJ" -I{} bash -c '{}' || { log "HATA eksik is (hat.log); ayni komut kalanlari kosar"; exit 1; }
log "TOWN BITTI"

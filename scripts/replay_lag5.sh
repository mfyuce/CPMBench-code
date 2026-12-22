#!/usr/bin/env bash
# R1 replay ek deneyi (cpmbench_audit docs/R1_replay_gecikme.md, on kayitli): gecikmeli tutarlilik (CPM_FEATURES=plaus_lag) ile LightGBM ve
# LightGBM+komsu; karsilastirma icin LightGBM plaus. E9 uzlasi yapilandirmasi, yeniden ayar YOK, e8, tohum 42-46. Yalniz CPU (aarch64: CPM_MKLDNN=0).
#   setsid nohup scripts/replay_lag5.sh <v3_r1> <e9> <yeni_dizin> &      # isaret <yeni>/sonuc_lag/BITTI (hata: HATA)
set -eo pipefail
V3=$1; E9=$2; OUT=$3/sonuc_lag
PY="${PY:-$HOME/miniconda3/envs/cpmbench/bin/python}"; J="${J:-15}"; W="${W:-60}"; CACHE="${CACHE:-$3/cache}"
export CUDA_VISIBLE_DEVICES="" CPM_MKLDNN=0
mkdir -p "$OUT/logs/is" "$CACHE"
rm -f "$OUT/BITTI" "$OUT/HATA"
trap '[ -f "$OUT/BITTI" ] || touch "$OUT/HATA"' EXIT
git rev-parse HEAD > "$OUT/kod_sha.txt"; git diff --quiet HEAD -- scripts || { echo "HATA scripts/ degismis" | tee -a "$OUT/logs/hat.log"; exit 1; }
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/hat.log"; }
step() {
  local n=$1; shift
  [ -f "$OUT/logs/$n.ok" ] && return 0
  log "$n"; "$@" > "$OUT/logs/$n.log" 2>&1 || { log "HATA $n (rc $?)"; return 1; }
  touch "$OUT/logs/$n.ok"
}
prep() {  # ozellik + komsuluk onbellegi (CPM_FEATURES ortamdan)
  $PY -c "
import sys; sys.path.insert(0, 'scripts')
from pathlib import Path
import e9_tune as E, train_eval as te
from feature_extractor import load_dataset, FEATURE_COLS
from nbr_features import nbr_table, NBR_GRAPHS
E._setup(4); c = Path('$CACHE'); d = Path('$V3'); te._EXTRACT_WORKERS['n'] = $W
print(len(FEATURE_COLS), FEATURE_COLS[-4:], flush=True)
sids = sorted(load_dataset(d, cache_dir=c, workers=$W)['scenario_id'].unique())
for mode, prox in set(NBR_GRAPHS.values()):
    te.load_gnn_sequences(d, sids, FEATURE_COLS, edge_mode=mode, proximity_threshold_m=prox, cache_dir=c); print(mode, prox, flush=True)
nbr_table(d, c, workers=$W); print('hazir', len(sids))"
}
step prep_lag env CPM_FEATURES=plaus_lag bash -c "$(declare -f prep); PY=$PY CACHE=$CACHE V3=$V3 W=$W prep"
Q="$OUT/logs/q.txt"; : > "$Q"
for s in 42 43 44 45 46; do
  for f in lgbm lgbm_nbr; do
    echo "is lag_s${s}_$f env CPM_FEATURES=plaus_lag $PY scripts/e9_tune.py e8 --dataset $V3 --out $OUT/lag --tune-out $E9 --family $f --name s$s --seed $s --threads 4 --cache-dir $CACHE" >> "$Q"
  done
  echo "is base_s${s}_lgbm env CPM_FEATURES=plaus $PY scripts/e9_tune.py e8 --dataset $V3 --out $OUT/base --tune-out $E9 --family lgbm --name s$s --seed $s --threads 4 --cache-dir $CACHE" >> "$Q"
done
is() {
  local n=$1; shift
  [ -f "$OUT/logs/is/$n.ok" ] && return 0
  echo "[$(date '+%F %T')] basla $n" >> "$OUT/logs/isler.log"
  if "$@" > "$OUT/logs/is/$n.log" 2>&1; then touch "$OUT/logs/is/$n.ok"; echo "[$(date '+%F %T')] bitti $n" >> "$OUT/logs/isler.log"
  else echo "[$(date '+%F %T')] HATA $n" >> "$OUT/logs/hat.log"; return 1; fi
}
export -f is; export OUT
log "egitim basla: $(wc -l < "$Q") is"
xargs -a "$Q" -d '\n' -P "$J" -I{} bash -c '{}' || { log "HATA eksik is; ayni komut kalanlari kosar"; exit 1; }
log "REPLAY-LAG BITTI"
touch "$OUT/BITTI"

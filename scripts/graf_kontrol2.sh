#!/usr/bin/env bash
# R1 graf denetimi adim 2 (Mehmet): E10 ayariyla (CPM_GNN_WINDOW=all, CPM_SEARCH_SPACE=e10, v4 verisi) graf karsilastirmasi:
# beklenen-gorus (expected_p80, E10 deneme 20, transformer) vs algi (perception_p100, deneme 15, transformer) vs grafsiz (algi grafi +
# no_edges, deneme 15), tutarlilik acik ve kapali (--drop-cons): 6 kol x 5 tohum. Her graf kendi en iyi E10 denemesiyle
# (graf basina val F1 ortalamasi en yuksek deneme); grafsiz kol icin E10 uzayinda deneme yok -> algi denemesi 15. Yeni ayar yok.
# Yalniz verilen kartlar; kart baslarken MAXUSED MiB'den fazla doluysa atlanir. Sonuc: <sonuc>/<ad>/s<tohum>.{json,test.csv.gz}
#   systemd-run --user --unit=cpm-graf-kontrol2 --collect -p WorkingDirectory=<kod> scripts/graf_kontrol2.sh <e1> <sonuc> "0 1" [4]
set -eo pipefail
E1=$1; RES=$2; GPUS=$3; PER=${4:-4}; MAXUSED=${MAXUSED:-2000}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$HOME/miniconda3/envs/cpmbench/bin/python"
export CPM_GNN_WINDOW=all CPM_SEARCH_SPACE=e10
V4="$E1/v4"; mkdir -p "$RES/claim" "$RES/log"
log() { echo "[$(date '+%F %T')] $*" >> "$RES/hat.log"; }
GQ="$RES/gpu_kuyruk.txt"; : > "$GQ"
for s in 42 43 44 45 46; do
  for c in "" "_nocons"; do
    dc=""; [ -n "$c" ] && dc="--drop-cons"
    echo "e10g_exp$c|$V4|$s|--family lp --trial 20 $dc" >> "$GQ"
    echo "e10g_perc$c|$V4|$s|--family lp --trial 15 $dc" >> "$GQ"
    echo "e10g_noedges$c|$V4|$s|--family lp --trial 15 --variant no_edges $dc" >> "$GQ"
  done
done
log "kuyruk: $(wc -l < "$GQ") is, kartlar: $GPUS x $PER"
worker() {
  local id=$1 gpu=$2 line name data seed args
  while true; do
    line=""
    while IFS= read -r l; do
      IFS='|' read -r n _ s _ <<< "$l"
      if mkdir "$RES/claim/${n}_s$s" 2>/dev/null; then line=$l; break; fi
    done < "$GQ"
    [ -z "$line" ] && break
    IFS='|' read -r name data seed args <<< "$line"
    if [ -f "$RES/$name/s$seed.json" ]; then continue; fi
    log "basla [$id]: ${name}_s$seed"
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=8 $PY "$REPO/scripts/graf_kontrol.py" --dataset "$data" --seed "$seed" --out "$RES" \
      --name "$name" --threads 8 $args > "$RES/log/${name}_s$seed.log" 2>&1 \
      && log "bitti [$id]: ${name}_s$seed" || log "HATA [$id]: ${name}_s$seed"
  done
  log "isci bitti: $id"
}
pids=()
for g in $GPUS; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" | tr -d ' ')
  if [ "$used" -gt "$MAXUSED" ]; then log "GPU $g dolu ($used MiB), atlandi"; continue; fi
  for k in $(seq 1 "$PER"); do worker "g$g.$k" "$g" & pids+=($!); sleep 20; done
done
for p in "${pids[@]}"; do wait "$p"; done
log "BITTI"

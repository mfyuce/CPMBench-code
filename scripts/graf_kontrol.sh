#!/usr/bin/env bash
# graf denetimi (a, b, d): graf_kontrol.py kosulari, uzlasi yapilandirmalari (yeni ayar yok).
# Sira: (a) ekilmis sinyal + (b) kenar karistirma, sonra (d) tutarlilik cikarilmis. GPU kuyrugu (LP) yalniz verilen
# kartlarda (kart basina PER isci), CPU kuyrugu GBM.
#   systemd-run --user --unit=cpm-graf-kontrol --collect -p WorkingDirectory=<kod> scripts/graf_kontrol.sh <e1> <sonuc> "0 1 3" [2]
set -eo pipefail
E1=$1; RES=$2; GPUS=$3; PER=${4:-2}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$HOME/miniconda3/envs/cpmbench/bin/python"
V3="$E1/v3_t3fix"; PL="$E1/planted_m"; mkdir -p "$RES/claim"
log() { echo "[$(date '+%F %T')] $*" >> "$RES/hat.log"; }
GQ="$RES/gpu_kuyruk.txt"; CQ="$RES/cpu_kuyruk.txt"; : > "$GQ"; : > "$CQ"
# ad|veri|tohum|arglar
for s in 42 43 44; do                                                       # (a)
  echo "planted_lp_perc|$PL|$s|--family lp --graph perception_p100" >> "$GQ"
  echo "planted_lp_noedges|$PL|$s|--family lp --graph perception_p100 --variant no_edges" >> "$GQ"
  echo "planted_lp_prox|$PL|$s|--family lp --graph proximity_only_p100" >> "$GQ"
  echo "planted_lp_perc_shuf|$PL|$s|--family lp --graph perception_p100 --shuffle" >> "$GQ"
  echo "planted_lgbm_nocons|$PL|$s|--family lgbm --drop-cons" >> "$CQ"
  echo "planted_lgbm|$PL|$s|--family lgbm" >> "$CQ"
  echo "planted_lgbm_nbr|$PL|$s|--family lgbm_nbr" >> "$CQ"
done
for s in 42 43 44 45 46; do                                                 # (b)
  echo "main_lp_perc|$V3|$s|--family lp --graph perception_p100" >> "$GQ"
  echo "main_lp_perc_shuf|$V3|$s|--family lp --graph perception_p100 --shuffle" >> "$GQ"
  echo "main_lp_prox|$V3|$s|--family lp --graph proximity_only_p100" >> "$GQ"
  echo "main_lp_prox_shuf|$V3|$s|--family lp --graph proximity_only_p100 --shuffle" >> "$GQ"
  echo "main_lp_noedges|$V3|$s|--family lp --graph perception_p100 --variant no_edges" >> "$GQ"
done
for s in 42 43 44 45 46; do                                                 # (d)
  echo "main_lp_perc_nocons|$V3|$s|--family lp --graph perception_p100 --drop-cons" >> "$GQ"
  echo "main_lp_noedges_nocons|$V3|$s|--family lp --graph perception_p100 --variant no_edges --drop-cons" >> "$GQ"
  echo "main_lp_prox_nocons|$V3|$s|--family lp --graph proximity_only_p100 --drop-cons" >> "$GQ"
  echo "main_lgbm|$V3|$s|--family lgbm" >> "$CQ"
  echo "main_lgbm_nocons|$V3|$s|--family lgbm --drop-cons" >> "$CQ"
  echo "main_lgbm_nbr|$V3|$s|--family lgbm_nbr" >> "$CQ"
  echo "main_lgbm_nbr_nocons|$V3|$s|--family lgbm_nbr --drop-cons" >> "$CQ"
done
log "kuyruklar: GPU $(wc -l < "$GQ"), CPU $(wc -l < "$CQ") is"

worker() {  # worker <ad> <gpu|-> <kuyruk>
  local id=$1 gpu=$2 q=$3 line name data seed args
  while true; do
    line=""
    while IFS= read -r l; do
      IFS='|' read -r n _ s _ <<< "$l"
      if mkdir "$RES/claim/${n}_s$s" 2>/dev/null; then line=$l; break; fi
    done < "$q"
    [ -z "$line" ] && break
    IFS='|' read -r name data seed args <<< "$line"
    if [ -f "$RES/$name/s$seed.json" ]; then log "atla (var): ${name}_s$seed"; continue; fi
    log "basla [$id]: ${name}_s$seed"
    if [ "$gpu" = "-" ]; then env=(CUDA_VISIBLE_DEVICES=); else env=(CUDA_VISIBLE_DEVICES=$gpu); fi
    mkdir -p "$RES/log"
    # shellcheck disable=SC2086
    env "${env[@]}" OMP_NUM_THREADS=8 $PY "$REPO/scripts/graf_kontrol.py" --dataset "$data" --seed "$seed" --out "$RES" \
      --name "$name" --threads 8 $args > "$RES/log/${name}_s$seed.log" 2>&1 \
      && log "bitti [$id]: ${name}_s$seed" || log "HATA [$id]: ${name}_s$seed"
  done
  log "isci bitti: $id"
}
pids=()
for g in $GPUS; do
  for k in $(seq 1 "$PER"); do worker "g$g.$k" "$g" "$GQ" & pids+=($!); sleep 20; done
done
for k in 1 2 3; do worker "c$k" "-" "$CQ" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
log "BITTI"

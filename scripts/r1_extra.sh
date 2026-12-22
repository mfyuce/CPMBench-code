#!/usr/bin/env bash
# r1_pipeline seritlerinin listelerini SONDAN alan ek kosucu (ayni GPU'da kendi sureclerimiz; modeller kucuk,
# darbogaz Python dongusu). Seritler bu islere ulasmadan bitmesi beklenir; ana serit run() table3.csv varsa atlar.
# Kullanim: r1_extra.sh <e1_dizini> <sonuc_dizini> <gpu> <is1> [is2 ...]   (is adlari r1_pipeline ile ayni)
set -eo pipefail
E1=$1; RES=$2; GPU=$3; shift 3
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate cpmbench
V3="$E1/v3"; LOG="$RES/pipeline.log"; export OMP_NUM_THREADS=8
G=$(python -c "import json;print(json.load(open('$RES/e2_gate.json'))['selected_gate_m'])")
log() { echo "[$(date '+%F %T')] [extra] $*" | tee -a "$LOG"; }
for name in "$@"; do
  compgen -G "$RES/$name/table3*.csv" >/dev/null && { log "atla (var): $name"; continue; }
  case $name in
    main_plaus_s*) a=(--features plaus --matching deployable --seed "${name##*_s}" --gnn-seeds "${name##*_s}");;
    lp_full_s*) a=(--features plaus --matching deployable --only-model local_preserving --seed "${name##*_s}" --gnn-seeds "${name##*_s}");;
    base_deploy_s42) a=(--features base --matching deployable --seed 42 --gnn-seeds 42);;
    oracle_plaus_s42) a=(--features plaus --matching oracle --seed 42 --gnn-seeds 42);;
    *) log "bilinmeyen is: $name"; continue;;
  esac
  log "basla GPU$GPU: $name"
  CUDA_VISIBLE_DEVICES=$GPU python "$REPO/scripts/train_eval.py" --dataset "$V3" --output "$RES/$name" \
    --unit window --match-gate "$G" --gnn-val-ckpt true --extract-workers 16 --threads 8 "${a[@]}" \
    > "$RES/$name.log" 2>&1 && log "bitti: $name" || log "HATA: $name (log: $RES/$name.log)"
done
log "ek kosucu bitti: $*"

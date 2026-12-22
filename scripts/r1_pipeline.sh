#!/usr/bin/env bash
# R1 gece hatti: E1 bitince -> cevrimdisi enjeksiyon (v3) -> E2 eslestirme kalitesi + kapi secimi (validation)
# -> iki GPU seridi (A: ana kosu 5 bolme tohumu; B: LP-GNN + E5 ablasyon + oracle/base karsilastirma) -> E6.
# Oturumdan bagimsiz baslat:  systemd-run --user --unit=cpm-r1-pipeline --collect scripts/r1_pipeline.sh <e1_dizini> <sonuc_dizini>
# Paylasimli makine: GPU her istan hemen once secilir (bellek < 500 MiB ve sureci yok); baskasinin GPU'suna dokunulmaz.
set -eo pipefail
E1=$1; RES=$2
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate cpmbench
mkdir -p "$RES"; LOG="$RES/pipeline.log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
export OMP_NUM_THREADS=16

# ── 0. E1 bitisini bekle ──
while systemctl --user list-units 'cpm-e1-*' --no-legend --state=active 2>/dev/null | grep -q .; do sleep 60; done
N=$(ls "$E1/clean"/*.jsonl | wc -l); log "E1 bitti: $N temiz senaryo"
[ "$N" -ge 490 ] || { log "HATA: temiz senaryo az ($N)"; exit 1; }

# ── 1. cevrimdisi enjeksiyon ──
V3="$E1/v3"
if [ ! -f "$V3/manifest.csv" ]; then
  python "$REPO/scripts/inject_offline.py" --clean-dir "$E1/clean" --out-dir "$V3" --plan auto --seed 42 --workers 32 >> "$LOG" 2>&1
fi
cp "$E1/logs/scenario_stats.csv" "$E1/scenarios.csv"
log "v3: $(ls "$V3"/*.ann.jsonl | wc -l) senaryo"

# ── 2. E2: eslestirme kalitesi (oracle yalniz olcum) + kapi secimi (validation) ──
python -I "$REPO/scripts/e2_match_probe.py" "$REPO" 100 "$V3" > "$RES/e2_match_quality_v3.txt" 2>&1 || true
python "$REPO/scripts/e2_gate_select.py" --dataset "$V3" --gates 1 2 4 8 --features plaus --workers 32 \
  --out "$RES/e2_gate.json" >> "$LOG" 2>&1
G=$(python -c "import json;print(json.load(open('$RES/e2_gate.json'))['selected_gate_m'])")
log "secilen kapi: $G m"

free_gpu() {  # bellek < 500 MiB ve sureci olmayan, $1 haric ilk GPU
  local skip=${1:--1}
  local busy; busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
  nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits | while IFS=', ' read -r i u m; do
    [ "$i" = "$skip" ] && continue
    [ "$m" -lt 500 ] && ! grep -q "$u" <<<"$busy" && { echo "$i"; break; }
  done
}

run() {  # run <gpu> <ad> <train_eval argumanlari...>
  local gpu=$1 name=$2; shift 2
  # --only-model kosulari table3_<etiket>.csv yazar; ikisi de "bitti" sayilir
  if compgen -G "$RES/$name/table3*.csv" >/dev/null && ! grep -q YER_TUTUCU "$RES/$name"/table3*.csv 2>/dev/null; then log "atla (var): $name"; return 0; fi
  log "basla GPU$gpu: $name"
  CUDA_VISIBLE_DEVICES=$gpu python "$REPO/scripts/train_eval.py" --dataset "$V3" --output "$RES/$name" \
    --unit window --match-gate "$G" --gnn-val-ckpt true --extract-workers 32 --threads 16 "$@" \
    > "$RES/$name.log" 2>&1 && log "bitti: $name" || log "HATA: $name (log: $RES/$name.log)"
}

GA=$(free_gpu); GB=$(free_gpu "$GA")
[ -n "$GA" ] && [ -n "$GB" ] || { log "HATA: bos GPU yok (A=$GA B=$GB)"; exit 1; }
log "GPU seritleri: A=$GA B=$GB"

# Tablosal ozellik onbellegi (plaus + secilen kapi) e2_gate_select tarafindan ayni anahtarla kuruldu.

(  # serit A: ana kosu, 5 bolme tohumu (tablosal + EvolveGCNO + TGN)
  for s in 42 43 44 45 46; do
    run "$GA" "main_plaus_s$s" --features plaus --matching deployable --seed "$s" --gnn-seeds "$s"
  done
) &
(  # serit B: LP-GNN + E5 ablasyon (tohum 42), EvolveGCN-H, karsilastirmalar, LP diger tohumlar
  for v in full gru_only gat_only mean no_edge_attr no_edges; do
    run "$GB" "lp_${v}_s42" --features plaus --matching deployable --only-model local_preserving --lp-variant "$v" --seed 42 --gnn-seeds 42
  done
  run "$GB" evolvegcn_hi_s42 --features plaus --matching deployable --only-model evolvegcn_hi --seed 42 --gnn-seeds 42
  run "$GB" oracle_plaus_s42 --features plaus --matching oracle --seed 42 --gnn-seeds 42
  run "$GB" base_deploy_s42 --features base --matching deployable --seed 42 --gnn-seeds 42
  for s in 43 44 45 46; do
    run "$GB" "lp_full_s$s" --features plaus --matching deployable --only-model local_preserving --seed "$s" --gnn-seeds "$s"
  done
) &
wait

# ── E6 ──
python "$REPO/scripts/e6_stats.py" --runs "$RES"/main_plaus_s4? --manifest "$V3/manifest.csv" \
  --scenarios "$E1/scenarios.csv" --ref LightGBM --out "$RES/e6_main" >> "$LOG" 2>&1 || log "HATA: e6 main"
python "$REPO/scripts/e6_stats.py" --runs "$RES"/lp_*_s42 "$RES"/lp_full_s4? --manifest "$V3/manifest.csv" \
  --scenarios "$E1/scenarios.csv" --out "$RES/e6_lp" >> "$LOG" 2>&1 || log "HATA: e6 lp"
log "HAT BITTI"

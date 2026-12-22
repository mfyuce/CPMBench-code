#!/usr/bin/env bash
# : E5 / oracle / base / E8 icin ek tohumlar + E8'in GNN'li surumu, DUZELTILMIS T3 verisinde (Y4: v3_t3fix ve
# <varyant>_t3fix), varsayilan yapilandirma (train_eval; ayarsiz) ile. Tum tohumlar 42-46 (referans ana kosu dahil: eski veride
# tek tohumlu sayilarla karisim olmasin). GPU kuyrugu: yalniz verilen GPU'lar (kart basina N isci); CPU kuyrugu: E8 tablosal.
#   systemd-run --user --unit=cpm-r1-seeds --collect -p WorkingDirectory=<kod> scripts/r1_seeds_t3fix.sh <e1> <sonuc> "0 1 2 3" [isci/kart]
set -eo pipefail
E1=$1; RES=$2; GPUS=$3; PER=${4:-2}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$HOME/miniconda3/envs/cpmbench/bin/python"
V3="$E1/v3_t3fix"; META="$E1/scenarios.csv"; mkdir -p "$RES/claim"
G=$($PY -c "import json;print(json.load(open('$HOME/cpmbench_r1/results_r1/e2_gate.json'))['selected_gate_m'])")
log() { echo "[$(date '+%F %T')] $*" >> "$RES/hat.log"; }
HQ="$RES/agir_kuyruk.txt"; GQ="$RES/hafif_kuyruk.txt"; CQ="$RES/cpu_kuyruk.txt"; : > "$HQ"; : > "$GQ"; : > "$CQ"
# agir: tum modeller (EvolveGCNO ~110 M parametre, tek basina ~68 GB GPU) -> kart basina 1; hafif: LP / EvolveGCN-H / E8 LP -> kart basina PER
SEEDS="42 43 44 45 46"
common="--unit window --match-gate $G --gnn-val-ckpt true --extract-workers 16 --threads 8"
for s in $SEEDS; do
  echo "oracle_plaus_s$s|$V3|--features plaus --matching oracle --seed $s --gnn-seeds $s" >> "$HQ"
  echo "base_deploy_s$s|$V3|--features base --matching deployable --seed $s --gnn-seeds $s" >> "$HQ"
  echo "main_plaus_s$s|$V3|--features plaus --matching deployable --seed $s --gnn-seeds $s" >> "$HQ"
  for v in full gru_only gat_only mean no_edge_attr no_edges; do
    echo "lp_${v}_s$s|$V3|--features plaus --matching deployable --only-model local_preserving --lp-variant $v --seed $s --gnn-seeds $s" >> "$GQ"
  done
  echo "evolvegcn_hi_s$s|$V3|--features plaus --matching deployable --only-model evolvegcn_hi --seed $s --gnn-seeds $s" >> "$GQ"
done
# E8 (varsayilan yapilandirma): LP-GNN (GPU) ve tablosal (CPU), tohum 42-44
e8set() {
  for t in Town04 Town05 Town10HD; do echo "holdout_town_$t|$V3|--holdout town=$t --scenario-meta $META"; done
  for w in ClearNoon ClearSunset CloudyNoon CloudySunset WetNoon; do echo "holdout_weather_$w|$V3|--holdout weather=$w --scenario-meta $META"; done
  for v in v3_sev05 v3_sev20 v3_duty55 v3_mixed; do echo "$v|$E1/${v}_t3fix|"; done
}
for s in 42 43 44; do
  e8set | while IFS='|' read -r n d x; do
    echo "e8lp_${n}_s$s|$d|--features plaus --matching deployable --only-model local_preserving $x --seed $s --gnn-seeds $s" >> "$GQ"
    echo "e8tab_${n}_s$s|$d|--features plaus --matching deployable --skip-gnn --tabnet-epochs 50 $x --seed $s" >> "$CQ"
  done
done
log "kuyruklar: agir $(wc -l < "$HQ"), hafif $(wc -l < "$GQ"), CPU $(wc -l < "$CQ") is, kapi $G m, veri $V3"

worker() {  # worker <ad> <gpu|-> <kuyruk...>  (kuyruklari sirayla tuketir)
  local id=$1 gpu=$2 line name data args q; shift 2
  while true; do
    line=""
    for q in "$@"; do
      while IFS= read -r l; do
        n=${l%%|*}
        if mkdir "$RES/claim/$n" 2>/dev/null; then line=$l; break; fi
      done < "$q"
      [ -n "$line" ] && break
    done
    [ -z "$line" ] && break
    name=${line%%|*}; rest=${line#*|}; data=${rest%%|*}; args=${rest#*|}
    if [ -f "$RES/$name/table3.csv" ] || compgen -G "$RES/$name/table3_[el]*.csv" >/dev/null; then log "atla (var): $name"; continue; fi
    log "basla [$id]: $name"
    if [ "$gpu" = "-" ]; then env=(CUDA_VISIBLE_DEVICES=); else env=(CUDA_VISIBLE_DEVICES=$gpu); fi
    env "${env[@]}" OMP_NUM_THREADS=8 $PY "$REPO/scripts/train_eval.py" --dataset "$data" --output "$RES/$name" $common $args \
      > "$RES/$name.log" 2>&1 && log "bitti [$id]: $name" || log "HATA [$id]: $name"
  done
  log "isci bitti: $id"
}
pids=()
for g in $GPUS; do
  worker "h$g" "$g" "$HQ" "$GQ" & pids+=($!); sleep 30
  for k in $(seq 1 "$PER"); do worker "l$g.$k" "$g" "$GQ" & pids+=($!); sleep 20; done
done
for k in 1 2 3; do worker "c$k" "-" "$CQ" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
log "BITTI"

#!/usr/bin/env bash
# E8 gece hatti (CPU, tablosal; GPU kullanmaz): v3 + secilen kapi hazir olunca
#   kasaba/hava disarida birakma, siddet taramasi (0.5, 2), aralikli (5 s/5 s), karisik saldiri; ana kosular bitince alici-tarafi olcu.
# systemd-run --user --unit=cpm-r1-e8 --collect scripts/r1_e8.sh <e1_dizini> <sonuc_dizini>
set -eo pipefail
E1=$1; RES=$2
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate cpmbench
V3="$E1/v3"; OUT="$RES/e8"; mkdir -p "$OUT"; LOG="$OUT/e8.log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
export OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=""

until [ -f "$RES/e2_gate.json" ] && [ -f "$V3/manifest.csv" ]; do sleep 120; done
G=$(python -c "import json;print(json.load(open('$RES/e2_gate.json'))['selected_gate_m'])")
log "basla, kapi $G m"

tab() {  # tab <ad> <veri> <ek argumanlar>
  local name=$1 data=$2; shift 2
  [ -f "$OUT/$name/table3.csv" ] && { log "atla: $name"; return 0; }
  log "basla: $name"
  python "$REPO/scripts/train_eval.py" --dataset "$data" --output "$OUT/$name" --unit window --features plaus \
    --matching deployable --match-gate "$G" --skip-gnn --extract-workers 24 --threads 16 --tabnet-epochs 50 "$@" \
    > "$OUT/$name.log" 2>&1 && log "bitti: $name" || log "HATA: $name"
}

# genelleme
for t in Town04 Town05 Town10HD; do tab "holdout_town_$t" "$V3" --holdout "town=$t" --scenario-meta "$E1/scenarios.csv"; done
for w in $(python -c "import pandas as pd;print(' '.join(sorted(pd.read_csv('$E1/scenarios.csv').weather.unique())))"); do
  tab "holdout_weather_$w" "$V3" --holdout "weather=$w" --scenario-meta "$E1/scenarios.csv"
done

# ayni plan (tip/oran) ile varyant veri setleri
python - "$V3/manifest.csv" "$OUT/plan_v3.csv" "$OUT/plan_mixed.csv" <<'PY'
import sys, pandas as pd
m = pd.read_csv(sys.argv[1]); m[["scenario_id", "attack_type", "attacker_ratio"]].to_csv(sys.argv[2], index=False)
types = ["ghost_vehicle", "position_falsification", "object_pos_falsification", "replay", "sybil", "coordinated_fdi"]
mx = m[["scenario_id", "attack_type", "attacker_ratio"]].copy()
att = mx.attack_type != "benign_only"
mx.loc[att, "attack_type"] = mx.loc[att, "attack_type"].map(lambda t: t + "+" + types[(types.index(t) + 1) % 6])
mx.loc[att, "attacker_ratio"] = mx.loc[att, "attacker_ratio"].clip(lower=0.25)
mx.to_csv(sys.argv[3], index=False)
PY
mk() {  # mk <ad> <inject_offline ek argumanlar>
  local name=$1; shift
  [ -f "$E1/$name/manifest.csv" ] || python "$REPO/scripts/inject_offline.py" --clean-dir "$E1/clean" \
    --out-dir "$E1/$name" --seed 42 --workers 32 "$@" >> "$LOG" 2>&1
}
mk v3_sev05 --plan "$OUT/plan_v3.csv" --severity 0.5
mk v3_sev20 --plan "$OUT/plan_v3.csv" --severity 2.0
mk v3_duty55 --plan "$OUT/plan_v3.csv" --duty 5,5
mk v3_mixed --plan "$OUT/plan_mixed.csv"
for d in v3_sev05 v3_sev20 v3_duty55 v3_mixed; do tab "$d" "$E1/$d"; done

# alici-tarafi olcu: ana kosularin dokumleri (hat bitince)
until grep -q "HAT BITTI" "$RES/pipeline.log" 2>/dev/null; do sleep 300; done
python "$REPO/scripts/e8_receiver.py" --v3 "$V3" --pred "$RES"/main_plaus_s42/pred_units_*.csv.gz \
  --out "$OUT/receiver_main_s42.csv" >> "$LOG" 2>&1 || log "HATA: receiver"
log "E8 BITTI"

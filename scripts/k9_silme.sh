#!/usr/bin/env bash
# K9: nesne silme (object_removal) surumu. K1-K6 BITTIKTEN sonra, AYRI klonda (dal r1/k9-silme) kosulur. Yapilandirmalar E9 secimi,
# yeniden ayar YOK. Yalniz CPU. Biten adim atlanir. E1, E9 ve K dizinleri YALNIZ OKUNUR; cikti <yeni_dizin> altinda.
# DATA_ONLY=1: veri + denetim, egitim yok. BASE=<dizin>: ana veri (varsayilan <e1>/v3_t3fix; R1 son hali e15_r1/veri/v3_r1).
#   systemd-run --user --unit=cpm-k9 --collect -p WorkingDirectory=<kod> scripts/k9_silme.sh <e1_dizini> <e9_dizini> <yeni_dizin>
set -eo pipefail
E1=$1; TUNE=$2; ROOT=$3; NEW="$ROOT/veri"; OUT="$ROOT/sonuc"
case "$(realpath -m "$ROOT")/" in "$(realpath "$E1")"/*) echo "HATA: yeni dizin e1 altinda olamaz"; exit 1;; esac
PY="${PY:-$HOME/miniconda3/envs/cpmbench/bin/python}"; W="${W:-32}"; LPJ="${LPJ:-5}"
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$OUT/logs" "$NEW"
ln -sfn "$(realpath "$E1")/truth" "$NEW/truth"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/hat.log"; }
step() {
  local n=$1; shift
  [ -f "$OUT/logs/$n.ok" ] && return 0
  log "$n"; "$@" > "$OUT/logs/$n.log" 2>&1 || { log "HATA $n"; return 1; }
  touch "$OUT/logs/$n.ok"
}
if [ ! -f "$OUT/logs/cps.ok" ] && [ "$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)" -lt "${MIN_GB:-50}" ]; then log "HATA bos alan < ${MIN_GB:-50} GB"; exit 1; fi
git rev-parse HEAD > "$OUT/kod_sha.txt"
B="${BASE:-$E1/v3_t3fix}"; PLAN="$NEW/k9_plan.csv"; D="$NEW/v3_rm"

step plan $PY scripts/mk_k9_plan.py --manifest "$B/manifest.csv" --out "$PLAN"
step inject $PY scripts/inject_offline.py --clean-dir "$E1/clean" --out-dir "$D" --plan "$PLAN" --seed 42 --workers "$W"
step cmp $PY scripts/mk_k9_plan.py --manifest "$B/manifest.csv" --out "$PLAN" --check "$B" "$D"
step leak $PY scripts/leak_audit_v3.py --v3 "$D" --n 504 --out "$OUT/leak_audit_rm.csv"
step zaman $PY scripts/timing_probe.py --data "$D" --workers "$W" --out "$OUT/timing_rm.csv" --max-auc 0.6
step iz $PY scripts/track_probe.py --data "$D" --workers "$W" --out "$OUT/track_rm.csv" --max-f1 0.1
step cps $PY scripts/realism_layers.py cps --data-dir "$D" --clean-dir "$E1/clean" --out-dir "$NEW/v3_rm_cps_ts" --workers "$W"
step uper bash -c "
  for s in \$($PY -c \"import pandas as pd; print(*pd.read_csv('$D/manifest.csv').query('attack_type==\\\"object_removal\\\"').head(3).scenario_id)\"); do
    for d in '$D' '$NEW/v3_rm_cps_ts/wire'; do echo \"== \$d \$s\"; $PY scripts/asn1_cpm.py --check \"\$d/\$s.jsonl\" || exit 1; done
  done"
[ -z "${DATA_ONLY:-}" ] || { log "DATA_ONLY: duruldu"; exit 0; }

declare -A DATA=([rm]="$D" [rm_cps]="$NEW/v3_rm_cps_ts/ldm")
for n in rm rm_cps; do
  step "prep_$n" $PY scripts/e9_tune.py prep --dataset "${DATA[$n]}" --workers "$W"
  step "nbr_$n" $PY -c "import sys;sys.path.insert(0,'scripts');from pathlib import Path;import e9_tune;e9_tune._setup(8);from nbr_features import nbr_table;nbr_table(Path('${DATA[$n]}'),Path.home()/'.cache'/'cpmbench')"
done
run() { $PY scripts/e9_tune.py rerun --dataset "$1" --out "$OUT/$2" --tune-out "$TUNE" --family "$3" --seed "$4" --threads "$5" > "$OUT/logs/$2_$3_s$4.log" 2>&1 || { echo "HATA $2 $3 $4" >> "$OUT/logs/hat.log"; return 1; }; }
export -f run; export PY OUT TUNE
log "egitim basliyor"
for n in rm rm_cps; do for s in 42 43 44 45 46; do echo "${DATA[$n]} $n lp $s 4"; done; done | xargs -P "$LPJ" -L 1 bash -c 'run "$@"' _ &
lp=$!
bad=0
for n in rm rm_cps; do for s in 42 43 44 45 46; do for f in lgbm lgbm_nbr; do run "${DATA[$n]}" $n $f $s 16 || bad=1; done; done; done
wait $lp || bad=1
[ "$bad" = 0 ] || { log "HATA egitim eksik, istatistik uretilmedi"; exit 1; }
for n in rm rm_cps; do step "stats_$n" $PY scripts/k4_attack_stats.py --runs "$OUT/$n"/sel/s4? --manifest "$D/manifest.csv" --out "$OUT/$n"; done
log "K9 BITTI"

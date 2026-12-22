#!/usr/bin/env bash
# K1-K6 (kabul plani, 16 Ara 2026): gercekcilik katmanlari + eksik olcumler. Yapilandirmalar E9 secimi, YENIDEN AYAR YOK. Yalniz CPU.
# Yeniden baslatilabilir: biten adim/is atlanir. E1 ve E9 dizinleri YALNIZ OKUNUR; her sey <yeni_dizin> altina yazilir
# (veri/: katmanlar ~65 GB, sonuc/: metrikler). Ozellik ve graf onbellegi ~/.cache/cpmbench. DATA_ONLY=1: egitimden once dur.
#   systemd-run --user --unit=cpm-k --collect -p WorkingDirectory=<kod> scripts/k_deney.sh <e1_dizini> <e9_dizini> <e9_t3fix_dizini> <yeni_dizin>
set -eo pipefail
E1=$1; TUNE=$2; T3=$3; ROOT=$4; NEW="$ROOT/veri"; OUT="$ROOT/sonuc"
case "$(realpath -m "$ROOT")/" in "$(realpath "$E1")"/*) echo "HATA: yeni dizin e1 altinda olamaz"; exit 1;; esac
PY="${PY:-$HOME/miniconda3/envs/cpmbench/bin/python}"; W="${W:-32}"; LPJ="${LPJ:-12}"
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$OUT/logs" "$NEW"
ln -sfn "$(realpath "$E1")/truth" "$NEW/truth"      # inject_offline ivmeyi <temiz>/../truth altindan okur
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/hat.log"; }
step() {  # step <ad> <komut...>
  local n=$1; shift
  [ -f "$OUT/logs/$n.ok" ] && return 0
  log "$n"; "$@" > "$OUT/logs/$n.log" 2>&1 || { log "HATA $n"; return 1; }
  touch "$OUT/logs/$n.ok"
}
if [ ! -f "$OUT/logs/cps_f1.ok" ] && [ "$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)" -lt "${MIN_GB:-100}" ]; then log "HATA bos alan < ${MIN_GB:-100} GB"; exit 1; fi
git rev-parse HEAD > "$OUT/kod_sha.txt"
B="$E1/v3_t3fix"; MAN="$B/manifest.csv"
[ "$(awk -F, 'NR>1 && $4!="1.0"' "$MAN" | wc -l)" = 0 ] || { log "HATA manifest siddeti 1.0 degil"; exit 1; }

# kontrol: enjektor, degismemis temiz akista v3_t3fix'i bayt bayt yeniden uretmeli (tohum/plan ayni mi)
step ctl_inject $PY scripts/inject_offline.py --clean-dir "$E1/clean" --out-dir "$NEW/k_ctl" --plan "$MAN" --seed 42 --workers "$W"
step ctl_cmp bash scripts/k_ctl_cmp.sh "$NEW/k_ctl" "$B"

# K2 algi hatalari, K1 uretim kurallari
for l in 1 2; do
  step faults_$l $PY scripts/realism_layers.py faults --clean-dir "$E1/clean" --out-dir "$NEW/clean_f$l" --level $l --workers "$W"
  step inject_f$l $PY scripts/inject_offline.py --clean-dir "$NEW/clean_f$l" --out-dir "$NEW/v3_f$l" --plan "$MAN" --seed 42 --workers "$W"
done
step cps_base $PY scripts/realism_layers.py cps --data-dir "$B" --clean-dir "$E1/clean" --out-dir "$NEW/v3_cps" --workers "$W"
step cps_f1 $PY scripts/realism_layers.py cps --data-dir "$NEW/v3_f1" --clean-dir "$NEW/clean_f1" --out-dir "$NEW/v3_f1_cps" --workers "$W"

# K6 UPER: sinif basina 3 senaryo, hem yogun hem telden gecen akis (altı saldiri + benign)
step uper bash -c "
  for s in \$($PY -c \"import pandas as pd; print(*pd.read_csv('$MAN').groupby('attack_type').head(3).scenario_id)\"); do
    for d in '$B' '$NEW/v3_cps/wire'; do echo \"== \$d \$s\"; $PY scripts/asn1_cpm.py --check \"\$d/\$s.jsonl\"; done
  done"

# K3 alici olcusu ve K4 saldiri basina istatistik: var olan ayarli tahminlerden (5 tohum)
step k3 $PY scripts/e8_receiver.py --v3 "$B" --pred "$T3"/sel/s*/pred_units_{LP-GNN,LightGBM,LightGBM+komsu}_ayarli.csv.gz --out "$OUT/k3_receiver.csv"
step k4 $PY scripts/k4_attack_stats.py --runs "$T3"/sel/s4? --manifest "$MAN" --out "$OUT/k4"
step k5 $PY scripts/k5_latency.py --dataset "$B" --tune-out "$TUNE" --rerun-out "$T3" --out "$OUT/k5.json"

# yeniden egitim: 4 veri x 5 tohum x 3 aile
declare -A DATA=([f1]="$NEW/v3_f1" [f2]="$NEW/v3_f2" [cps]="$NEW/v3_cps/ldm" [f1_cps]="$NEW/v3_f1_cps/ldm")
for n in f1 f2 cps f1_cps; do
  step "prep_$n" $PY scripts/e9_tune.py prep --dataset "${DATA[$n]}" --workers "$W"
  step "nbr_$n" $PY -c "import sys;sys.path.insert(0,'scripts');from pathlib import Path;import e9_tune;e9_tune._setup(8);from nbr_features import nbr_table;nbr_table(Path('${DATA[$n]}'),Path.home()/'.cache'/'cpmbench')"
done
run() { $PY scripts/e9_tune.py rerun --dataset "$1" --out "$OUT/$2" --tune-out "$TUNE" --family "$3" --seed "$4" --threads "$5" > "$OUT/logs/$2_$3_s$4.log" 2>&1 || echo "HATA $2 $3 $4" >> "$OUT/logs/hat.log"; }
export -f run; export PY OUT TUNE
[ -z "${DATA_ONLY:-}" ] || { log "DATA_ONLY: duruldu"; exit 0; }
log "egitim basliyor"
for n in f1 f2 cps f1_cps; do for s in 42 43 44 45 46; do echo "${DATA[$n]} $n lp $s 4"; done; done | xargs -P "$LPJ" -L 1 bash -c 'run "$@"' _ &
lp=$!
for n in f1 f2 cps f1_cps; do for s in 42 43 44 45 46; do for f in lgbm lgbm_nbr; do run "${DATA[$n]}" $n $f $s 16; done; done; done
wait $lp
for n in f1 f2 cps f1_cps; do step "stats_$n" $PY scripts/k4_attack_stats.py --runs "$OUT/$n"/sel/s4? --manifest "$MAN" --out "$OUT/$n"; done
$PY - "$OUT" <<'PY' | tee "$OUT/ozet.txt"
import json, sys, pathlib, pandas as pd
o = pathlib.Path(sys.argv[1])
r = [{"veri": p.parts[-4], **{k: v for k, v in json.loads(p.read_text()).items() if k in ("family", "seed", "test_F1")}} for p in o.glob("*/sel/s*/*.json")]
print(pd.DataFrame(r).groupby(["veri", "family"])["test_F1"].agg(["count", "mean", "std"]).round(4))
PY
log "K BITTI"

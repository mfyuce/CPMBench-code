#!/usr/bin/env bash
# Y11 : cps ve f1_cps katmanlari TS 103 324 kosul 2d (hiz yonu) ile yeniden. K1-K6 hattinin (k_deney.sh) <yeni_dizin>i
# YALNIZ OKUNUR (v3_f1, clean_f1); eski v3_cps, v3_f1_cps ve sonuclari yerinde kalir. Cikti AYRI dizinde, `_ts` ekli adlarla.
# K1-K6 hatti bitmeden baslamaz. Yapilandirmalar E9 secimi, yeniden ayar YOK. Yalniz CPU. Biten adim atlanir. DATA_ONLY=1: egitimsiz.
#   systemd-run --user --unit=cpm-k1yon --collect -p WorkingDirectory=<kod> scripts/k1_yon.sh <e1> <e9> <k_dizini> <yeni_dizin>
set -eo pipefail
E1=$1; TUNE=$2; K=$3; ROOT=$4; NEW="$ROOT/veri"; OUT="$ROOT/sonuc"
for x in "$E1" "$TUNE" "$K"; do
  case "$(realpath -m "$ROOT")/" in "$(realpath "$x")"/*) echo "HATA: yeni dizin $x altinda olamaz"; exit 1;; esac
done
grep -q "K BITTI" "$K/sonuc/logs/hat.log" || { echo "HATA: K1-K6 hatti bitmemis ($K/sonuc/logs/hat.log)"; exit 1; }
PY="${PY:-$HOME/miniconda3/envs/cpmbench/bin/python}"; W="${W:-32}"; LPJ="${LPJ:-10}"
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$OUT/logs" "$NEW"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/hat.log"; }
step() {
  local n=$1; shift
  [ -f "$OUT/logs/$n.ok" ] && return 0
  log "$n"; "$@" > "$OUT/logs/$n.log" 2>&1 || { log "HATA $n"; return 1; }
  touch "$OUT/logs/$n.ok"
}
if [ ! -f "$OUT/logs/f1_cps_ts.ok" ] && [ "$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)" -lt "${MIN_GB:-50}" ]; then log "HATA bos alan < ${MIN_GB:-50} GB"; exit 1; fi
git rev-parse HEAD > "$OUT/kod_sha.txt"
B="$E1/v3_t3fix"; MAN="$B/manifest.csv"

# kontrol: bu kod, eski kuralla (--rules 2020) K hattinin v3_cps'ini bayt bayt yeniden uretiyor mu (12 senaryo)
ctl() {
  local d="$NEW/ctl"; rm -rf "$d"; mkdir -p "$d/in"
  for s in $(tail -n +2 "$MAN" | cut -d, -f1 | awk 'NR%42==1'); do ln -s "$(realpath "$B/$s.jsonl")" "$(realpath "$B/$s.ann.jsonl")" "$d/in/"; done
  $PY scripts/realism_layers.py cps --data-dir "$d/in" --clean-dir "$E1/clean" --out-dir "$d/out" --rules 2020 --workers "$W"
  local n=0
  for k in wire ldm; do for f in "$d/out/$k"/*.jsonl; do cmp "$f" "$K/veri/v3_cps/$k/$(basename "$f")" || return 1; n=$((n+1)); done; done
  [ "$n" -gt 0 ] || return 1
  echo "ctl: $n dosya birebir"
}
step ctl ctl
step cps_ts $PY scripts/realism_layers.py cps --data-dir "$B" --clean-dir "$E1/clean" --out-dir "$NEW/v3_cps_ts" --workers "$W"
step f1_cps_ts $PY scripts/realism_layers.py cps --data-dir "$K/veri/v3_f1" --clean-dir "$K/veri/clean_f1" --out-dir "$NEW/v3_f1_cps_ts" --workers "$W"
step uper bash -c "
  for s in \$($PY -c \"import pandas as pd; print(*pd.read_csv('$MAN').groupby('attack_type').head(3).scenario_id)\"); do
    for d in '$B' '$NEW/v3_cps_ts/wire'; do echo \"== \$d \$s\"; $PY scripts/asn1_cpm.py --check \"\$d/\$s.jsonl\" || exit 1; done
  done"
# K7f: kayitli RSU verisiyle karsilastirmanin bizim tarafi (docs/K7f_yontem.md)
step k7f_yogun $PY scripts/k7f_cpm_stats.py --format cpmbench --data "$B" --only benign_only --workers "$W" --out "$OUT/k7f_yogun.json"
step k7f_cps $PY scripts/k7f_cpm_stats.py --format cpmbench --data "$NEW/v3_cps_ts/wire" --only benign_only --workers "$W" --out "$OUT/k7f_cps_ts.json"
[ -z "${DATA_ONLY:-}" ] || { log "DATA_ONLY: duruldu"; exit 0; }

declare -A DATA=([cps_ts]="$NEW/v3_cps_ts/ldm" [f1_cps_ts]="$NEW/v3_f1_cps_ts/ldm")
for n in cps_ts f1_cps_ts; do
  step "prep_$n" $PY scripts/e9_tune.py prep --dataset "${DATA[$n]}" --workers "$W"
  step "nbr_$n" $PY -c "import sys;sys.path.insert(0,'scripts');from pathlib import Path;import e9_tune;e9_tune._setup(8);from nbr_features import nbr_table;nbr_table(Path('${DATA[$n]}'),Path.home()/'.cache'/'cpmbench')"
done
run() { $PY scripts/e9_tune.py rerun --dataset "$1" --out "$OUT/$2" --tune-out "$TUNE" --family "$3" --seed "$4" --threads "$5" > "$OUT/logs/$2_$3_s$4.log" 2>&1 || { echo "HATA $2 $3 $4" >> "$OUT/logs/hat.log"; return 1; }; }
export -f run; export PY OUT TUNE
log "egitim basliyor"
for n in cps_ts f1_cps_ts; do for s in 42 43 44 45 46; do echo "${DATA[$n]} $n lp $s 4"; done; done | xargs -P "$LPJ" -L 1 bash -c 'run "$@"' _ &
lp=$!
bad=0
for n in cps_ts f1_cps_ts; do for s in 42 43 44 45 46; do for f in lgbm lgbm_nbr; do run "${DATA[$n]}" $n $f $s 16 || bad=1; done; done; done
wait $lp || bad=1
[ "$bad" = 0 ] || { log "HATA egitim eksik, istatistik uretilmedi"; exit 1; }
for n in cps_ts f1_cps_ts; do step "stats_$n" $PY scripts/k4_attack_stats.py --runs "$OUT/$n"/sel/s4? --manifest "$MAN" --out "$OUT/$n"; done
log "K1YON BITTI"

#!/usr/bin/env bash
# R1 deney 3, A1' sizinti kapisi (docs/R1_fren_uyum.md duzeltme 3; tanim dedektor sonucundan ONCE). fren_uyum5.sh'in A1 kapisi durdu.
# A1' havuzu (mk_uyum.py ilk) -> uyarlanmis veri v3_uyum2 (A1', A2, A3) -> leak_audit_v3 (--n 504, A1 kapisiyla ayni) -> ayni durma olcutu
# (eski = fren_uyum5.sh'in leak_v3_r1.csv'si). Gecerse (b) egitimleri ayri adim; gecmezse deney 3 "yapilamadi: iz".
#   setsid nohup scripts/uyum_a1p.sh <v3_r1> <temiz_kok> <yeni_dizin> &     # isaret <yeni>/sonuc/A1P_GECTI | A1P_DURDU | A1P_HATA
set -eo pipefail
V3=$1; TZ=$2; OUT=$3/sonuc; D=$3/veri
PY="${PY:-$HOME/miniconda3/envs/cpmbench/bin/python}"; W="${W:-20}"
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$OUT/logs"
rm -f "$OUT/A1P_GECTI" "$OUT/A1P_DURDU" "$OUT/A1P_HATA"
trap '[ -f "$OUT/A1P_GECTI" ] || [ -f "$OUT/A1P_DURDU" ] || touch "$OUT/A1P_HATA"' EXIT
git rev-parse HEAD > "$OUT/kod_sha_a1p.txt"; git diff --quiet HEAD -- scripts || { echo "HATA scripts/ degismis" | tee -a "$OUT/logs/hat.log"; exit 1; }
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/hat.log"; }
step() {
  local n=$1; shift
  [ -f "$OUT/logs/$n.ok" ] && return 0
  log "$n"; "$@" > "$OUT/logs/$n.log" 2>&1 || { log "HATA $n (rc $?)"; return 1; }
  touch "$OUT/logs/$n.ok"
}
UY2="$D/v3_uyum2"
[ -f "$OUT/leak_v3_r1.csv" ] || { log "HATA leak_v3_r1.csv yok (fren_uyum5.sh)"; exit 1; }
step a1p_ilk $PY -I scripts/mk_uyum.py ilk --v3 "$V3" --out "$D/uyum_ilk.json" --workers "$W"
step a1p_uret bash -c "rm -rf '$UY2' && $PY -I scripts/mk_uyum.py uret --v3 '$V3' --clean '$TZ/clean' --p95 '$D/uyum_p95.json' --ilk '$D/uyum_ilk.json' --dst '$UY2' --workers $W"
step a1p_leak $PY -I scripts/leak_audit_v3.py --v3 "$UY2" --n 504 --out "$OUT/leak_uyum2.csv"
set +e; $PY -I scripts/mk_uyum.py sizinti --eski "$OUT/leak_v3_r1.csv" --yeni "$OUT/leak_uyum2.csv" --out "$OUT/sizinti_karsi_a1p.csv" \
  > "$OUT/logs/sizinti_a1p.log" 2>&1; rc=$?; set -e
case $rc in
  0) log "A1' KAPI GECTI (logs/sizinti_a1p.log)"; touch "$OUT/A1P_GECTI";;
  2) log "A1' KAPI DURDU: deney 3 yapilamadi: iz (logs/sizinti_a1p.log)"; touch "$OUT/A1P_DURDU";;
  *) log "HATA sizinti_a1p"; exit 1;;
esac

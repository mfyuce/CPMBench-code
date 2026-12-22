#!/usr/bin/env bash
# H2-6 devami: Tablo XI'in tek bolmeli genelleme ayarlari (duty55, mixed, sev20, sev05) icin 5 tohum (e15_r1 kademe 1'de yalniz
# tohum 42; sev05'te 42-44). kasaba_5tohum ile ayni protokol: veri e15_r1 varyantlari, E9 uzlasi yapilandirmasi, yeniden ayar YOK,
# e8 yolu (test birimi ve esik ayni). Butun tohumlar yeniden kosulur; e15_r1'de olan tohumlar birebir kontrol icindir. Yalniz CPU.
#   systemd-run --user --unit=cpm-gen5 --collect -p WorkingDirectory=<kod> scripts/genelleme5.sh <e15_veri> <e9> <yeni_dizin>
set -eo pipefail
D=$1; E9=$2; OUT=$3/sonuc
PY="${PY:-$HOME/miniconda3/envs/cpmbench/bin/python}"; J="${J:-16}"
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$OUT/logs/is"
git rev-parse HEAD > "$OUT/kod_sha.txt"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/hat.log"; }
is() {
  local n=$1; shift
  [ -f "$OUT/logs/is/$n.ok" ] && return 0
  if "$@" > "$OUT/logs/is/$n.log" 2>&1; then touch "$OUT/logs/is/$n.ok"; else echo "[$(date '+%F %T')] HATA $n" >> "$OUT/logs/hat.log"; return 1; fi
}
export -f is; export PY OUT
declare -A SET=([sev05]="$D/v3_sev05_r1" [sev20]="$D/v3_sev20_r1" [duty55]="$D/v3_duty55_r1" [mixed]="$D/v3_mixed_r1")
Q="$OUT/logs/q.txt"; : > "$Q"
for f in lp lgbm_nbr lgbm; do for v in duty55 mixed sev20 sev05; do for s in 42 43 44 45 46; do  # LP once (en uzun)
  th=4; [ $f = lp ] || th=8
  echo "is v3_${v}_s${s}_$f $PY scripts/e9_tune.py e8 --dataset ${SET[$v]} --out $OUT --tune-out $E9 --family $f --name v3_${v}_s$s --seed $s --threads $th" >> "$Q"
done; done; done
log "basla: $(wc -l < "$Q") is"
xargs -a "$Q" -d '\n' -P "$J" -I{} bash -c '{}' || { log "HATA eksik is (hat.log); ayni komut kalanlari kosar"; exit 1; }
log "GENELLEME BITTI"

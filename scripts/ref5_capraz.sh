#!/usr/bin/env bash
# H2-9 capraz veri ([5], docs/ref5_capraz.md). Yeniden ayar YOK (E9 uzlasi yapilandirmasi, e8 yolu). Yalniz CPU. Biten is atlanir.
#  capraz: egitim+dogrulama yalniz CPMBench v3_r1 (504 senaryo), test yalniz [5] (r5_00..r5_10)    -> --holdout kaynak=ref5
#  ic    : yalniz [5]; egitim r5_00..r5_07 (dogrulama bunlardan), test r5_08..r5_10 (zamanca sonraki) -> --holdout bolum=test
#   systemd-run --user --unit=cpm-ref5 --collect -p WorkingDirectory=<kod> scripts/ref5_capraz.sh <v3_r1> <ref5> <e9> <yeni_dizin>
set -eo pipefail
V3=$1; R5=$2; E9=$3; ROOT=$4; D="$ROOT/veri"; OUT="$ROOT/sonuc"
PY="${PY:-$HOME/miniconda3/envs/cpmbench/bin/python}"; W="${W:-32}"; J="${J:-12}"
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$OUT/logs/is" "$D/birlesik" "$D/ic"
git rev-parse HEAD > "$OUT/kod_sha.txt"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/hat.log"; }
step() { local n=$1; shift; [ -f "$OUT/logs/$n.ok" ] && return 0; log "$n"; "$@" > "$OUT/logs/$n.log" 2>&1 || { log "HATA $n"; return 1; }; touch "$OUT/logs/$n.ok"; }
# veri dizinleri: sembolik baglanti (kaynaklar yalniz okunur)
for f in "$V3"/s*.jsonl "$R5"/r5_*.jsonl; do ln -sfn "$(realpath "$f")" "$D/birlesik/$(basename "$f")"; done
for f in "$R5"/r5_*.jsonl; do ln -sfn "$(realpath "$f")" "$D/ic/$(basename "$f")"; done
{ echo "scenario_id,kaynak,bolum"
  for f in "$D"/birlesik/*.jsonl; do s=$(basename "$f" .jsonl); case $s in *.ann) continue;; esac
    case $s in r5_0[89]_*|r5_1[0-9]_*) echo "$s,ref5,test";; r5_*) echo "$s,ref5,egitim";; *) echo "$s,cpmbench,egitim";; esac; done; } > "$D/meta.csv"
nbr() { $PY -c "import sys;sys.path.insert(0,'scripts');from pathlib import Path;import e9_tune;e9_tune._setup(8);from nbr_features import nbr_table;nbr_table(Path('$1'),Path.home()/'.cache'/'cpmbench')"; }
is() { local n=$1; shift; [ -f "$OUT/logs/is/$n.ok" ] && return 0
  if "$@" > "$OUT/logs/is/$n.log" 2>&1; then touch "$OUT/logs/is/$n.ok"; else echo "[$(date '+%F %T')] HATA $n" >> "$OUT/logs/hat.log"; return 1; fi; }
export -f is; export PY OUT
# ic kol once (yalniz [5], kucuk): hazirlik + agaclar; capraz kolun hazirligiyla yan yana
QI="$OUT/logs/q_ic.txt"; Q="$OUT/logs/q.txt"; : > "$QI"; : > "$Q"
for s in 42 43 44 45 46; do
  for f in lgbm_nbr lgbm; do
    echo "is ic_${f}_s$s $PY scripts/e9_tune.py e8 --dataset $D/ic --out $OUT --tune-out $E9 --family $f --name ic_s$s --seed $s --threads 8 --holdout bolum=test --scenario-meta $D/meta.csv" >> "$QI"; done
  for f in lp lgbm_nbr lgbm; do th=4; [ $f = lp ] || th=8
    echo "is capraz_${f}_s$s $PY scripts/e9_tune.py e8 --dataset $D/birlesik --out $OUT --tune-out $E9 --family $f --name capraz_s$s --seed $s --threads $th --holdout kaynak=ref5 --scenario-meta $D/meta.csv" >> "$Q"; done
done
( step prep_ic $PY scripts/e9_tune.py prep --dataset "$D/ic" --workers "$W" && step nbr_ic nbr "$D/ic" &&
  xargs -a "$QI" -d '\n' -P 10 -I{} bash -c '{}' && log "IC BITTI" ) & ic=$!
step prep_birlesik $PY scripts/e9_tune.py prep --dataset "$D/birlesik" --workers "$W"
step nbr_birlesik nbr "$D/birlesik"
log "capraz egitim: $(wc -l < "$Q") is"
bad=0
xargs -a "$Q" -d '\n' -P "$J" -I{} bash -c '{}' || bad=1
wait $ic || bad=1
[ "$bad" = 0 ] || { log "HATA eksik is; ayni komut kalanlari kosar"; exit 1; }
log "REF5 BITTI"

#!/usr/bin/env bash
# H2-9 yan kontrol (cpmaudit onerisi, 18 Ara): tek gonderenli hucreleri ATMADAN (--min-st 1) test; secim yanliligi buyuk mu?
# Yalniz LightGBM (komsu ozelligi yok), yeniden ayar yok, 5 tohum. Egitim ana kollarla ayni kalir:
#   capraz_tam: egitim+dogrulama CPMBench v3_r1, test [5]'in BUTUN mesajlari (r5a_*)
#   ic_tam    : egitim+dogrulama ref5b r5_00..07 (ana ic kolla ayni), test r5a_08..10 (butun mesajlar)
#   systemd-run --user --unit=cpm-ref5tam --collect -p WorkingDirectory=<kod> scripts/ref5_tam.sh <v3_r1> <ref5b> <csv> <e9> <yeni_dizin>
set -eo pipefail
V3=$1; R5B=$2; CSV=$3; E9=$4; ROOT=$5; D="$ROOT/veri"; OUT="$ROOT/sonuc"
PY="${PY:-$HOME/miniconda3/envs/cpmbench/bin/python}"
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$OUT/logs/is" "$D/capraz_tam" "$D/ic_tam"
git rev-parse HEAD > "$OUT/kod_sha.txt"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/hat.log"; }
step() { local n=$1; shift; [ -f "$OUT/logs/$n.ok" ] && return 0; log "$n"; "$@" > "$OUT/logs/$n.log" 2>&1 || { log "HATA $n"; return 1; }; touch "$OUT/logs/$n.ok"; }
step donustur $PY scripts/ref5_convert.py --csv "$CSV" --out "$D/ref5c" --min-st 1 --prefix r5a
for f in "$V3"/s*.jsonl "$D"/ref5c/r5a_*.jsonl; do ln -sfn "$(realpath "$f")" "$D/capraz_tam/$(basename "$f")"; done
for f in "$R5B"/r5_0[0-7]_*.jsonl "$D"/ref5c/r5a_0[89]_*.jsonl "$D"/ref5c/r5a_1[0-9]_*.jsonl; do ln -sfn "$(realpath "$f")" "$D/ic_tam/$(basename "$f")"; done
{ echo "scenario_id,kaynak,bolum"
  for f in "$D"/capraz_tam/*.jsonl "$D"/ic_tam/*.jsonl; do s=$(basename "$f" .jsonl); case $s in *.ann) continue;; esac
    case $s in r5a_*) echo "$s,ref5,test";; r5_*) echo "$s,ref5,egitim";; *) echo "$s,cpmbench,egitim";; esac; done | sort -u; } > "$D/meta.csv"
ozellik() { $PY -c "import sys;sys.path.insert(0,'scripts');from pathlib import Path;import e9_tune;e9_tune._setup(8);from feature_extractor import load_dataset;load_dataset(Path('$1'),cache_dir=Path.home()/'.cache'/'cpmbench')"; }
step ozellik_ic ozellik "$D/ic_tam"
step ozellik_capraz ozellik "$D/capraz_tam"
is() { local n=$1; shift; [ -f "$OUT/logs/is/$n.ok" ] && return 0
  if "$@" > "$OUT/logs/is/$n.log" 2>&1; then touch "$OUT/logs/is/$n.ok"; else echo "[$(date '+%F %T')] HATA $n" >> "$OUT/logs/hat.log"; return 1; fi; }
export -f is; export PY OUT
Q="$OUT/logs/q.txt"; : > "$Q"
for s in 42 43 44 45 46; do
  echo "is ic_tam_s$s $PY scripts/e9_tune.py e8 --dataset $D/ic_tam --out $OUT --tune-out $E9 --family lgbm --name ic_tam_s$s --seed $s --threads 8 --holdout bolum=test --scenario-meta $D/meta.csv" >> "$Q"
  echo "is capraz_tam_s$s $PY scripts/e9_tune.py e8 --dataset $D/capraz_tam --out $OUT --tune-out $E9 --family lgbm --name capraz_tam_s$s --seed $s --threads 8 --holdout kaynak=ref5 --scenario-meta $D/meta.csv" >> "$Q"
done
xargs -a "$Q" -d '\n' -P 10 -I{} bash -c '{}' || { log "HATA eksik is"; exit 1; }
log "TAM BITTI"

#!/usr/bin/env bash
# S5 tam uretim, CPU kismi: gorunurluk (tarama, 1 Hz) + plan + algi/enjeksiyon/ETSI hatti. Parcali: ayni dizini paylasan makinelerde
# SHARD=K/N ile ayri ayri kosulabilir (sahne basina bagimsiz; biten atlanir). TAM URETIM: kapi KABUL.
# Kullanim: CPM_ENV=cpmsensor s5_post.sh <cikti> <scan dizini> [isci=64]
set -eo pipefail
OUT=$1; SCAN=$2; W=${3:-64}; SHARD=${SHARD:-0/1}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate "${CPM_ENV:-cpmsensor}"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
[ -e "$OUT/scan" ] || ln -s "$(realpath "$SCAN")" "$OUT/scan"
if [ "${VIS:-scan}" = ref ]; then                    # S2-5 d: gorunur mu = referans (A yolu), pay = tarama
  nice -n 10 python "$REPO/scripts/ref_visibility.py" --root "$OUT" --workers "$W" --shard "$SHARD"
else
  nice -n 10 python "$REPO/scripts/visibility.py" build --root "$OUT" --scan --every 10 --workers "$W" --shard "$SHARD"
fi
if [ ! -f "$OUT/plan.csv" ]; then                      # plan bir kez, 648 sahnenin hepsi varken (once SHARD=0/N kossun)
  [ "$(ls "$OUT/scene" | wc -l)" -ge 648 ] || { echo "DUR: 648 sahne yok"; exit 5; }
  python - "$OUT" "$REPO/scripts" <<'P'
import sys, csv
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from sensor_scene import read_header
out = Path(sys.argv[1])
with open(out / "scenes.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["scenario_id", "town"])
    for p in sorted((out / "scene").glob("*.scene.jsonl.xz")):
        h = read_header(p); w.writerow([h["scenario_id"], h["town"]])
P
  python "$REPO/scripts/sensor_plan.py" attacks --scenes "$OUT/scenes.csv" --out "$OUT/plan.csv"
  python "$REPO/scripts/sensor_plan.py" conditions --plan "$OUT/plan.csv" --seed 42 --out "$OUT/kosul_s42.csv"
fi
nice -n 10 python "$REPO/scripts/sensor_pipeline.py" build --root "$OUT" --plan "$OUT/plan.csv" --out "$OUT/D" --workers "$W" --shard "$SHARD"
echo "BITTI parca $SHARD: $OUT/D"

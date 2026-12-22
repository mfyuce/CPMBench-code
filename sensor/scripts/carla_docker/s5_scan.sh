#!/usr/bin/env bash
# S5 ucuncu yol, CARLA adimi (onayi 20 Ara: kisa tarama + 6 yeni sahne; tam uretim ve egitim DEGIL).
# Kapi 1 (tarama tamligi) ve 2 (modeller) -> 6 yeni sahne (12-17, kabul icin; 0-11 ayar) -> kapi 3 (uyusma) -> kapi 4 icin sure (--every 10).
# GPU baskasiyla paylasilacaksa: GPU_MAX_USED=<MiB> (varsayilan 1000; elle ayarlanir)
# Kullanim: CPM_ENV=cpmsensor s5_scan.sh <cikti> <bos gpu> [isci=8]    Kesilirse ayni komut surdurur. CPU/RAM/disk onceligi R1'de.
set -eo pipefail
OUT=$1; GPU=$2; W=${3:-8}; START=${START:-12}
[ -n "$OUT" ] && [ -n "$GPU" ] || { echo "kullanim: s5_scan.sh <cikti> <gpu> [isci]"; exit 2; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PORT=2900; TMP=8900; NAME=cpm-s5-scan                     # R1 portlarindan ayri
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate "${CPM_ENV:-cpmsensor}"
renice -n 19 $$ >/dev/null; export OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=1
export CARLA_CPUS=${CARLA_CPUS:-8} CARLA_CPU_SHARES=${CARLA_CPU_SHARES:-128} CARLA_CFG_DIR="$OUT/carla_cfg"
mkdir -p "$OUT/logs" "$OUT/scan"
python -c "import carla, numba"
USED=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
if [ "$USED" -gt "${GPU_MAX_USED:-1000}" ] && ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then echo "GPU $GPU dolu ($USED MiB)"; exit 3; fi
{ date; uptime; free -g; df -h "$OUT"; nvidia-smi; } > "$OUT/logs/yuk_$(date +%H%M%S).txt"
trap 'docker rm -f "$NAME" >/dev/null 2>&1 || true' EXIT

up() {  # $1 = kasaba
  "$REPO/scripts/carla_docker/carla_up.sh" "${1}_Opt" "$GPU" "$PORT" "$NAME" >/dev/null
  for _ in $(seq 1 40); do
    timeout 15 python -c "import carla;c=carla.Client('localhost',$PORT);c.set_timeout(10);c.get_world()" 2>/dev/null && return 0
    sleep 5
  done
  echo "sunucu acilmadi: $1"; exit 4
}

i=$START
for T in Town04 Town05 Town10HD; do
  NEED=0
  [ -f "$OUT/scan/$T.npz" ] || NEED=1
  [ "$T" != Town04 ] || [ -f "$OUT/scan/models.npz" ] || NEED=1
  for j in $i $((i + 1)); do [ -f "$OUT/scene/$(printf s%05d "$j").scene.jsonl.xz" ] || NEED=1; done
  if [ "$NEED" = 1 ]; then
    up "$T"
    python "$REPO/scripts/scan_run.py" town --port "$PORT" --town "$T" --out "$OUT/scan" 2>&1 | tee -a "$OUT/logs/scan_$T.log"
    [ "$T" != Town04 ] || python "$REPO/scripts/scan_run.py" models --port "$PORT" --out "$OUT/scan" 2>&1 | tee -a "$OUT/logs/models.log"
    python "$REPO/scripts/sensor_scene_gen.py" --root "$OUT" --town "$T" --offset "$i" --count 2 --port "$PORT" --tm-port "$TMP" --ref
    docker rm -f "$NAME" >/dev/null
  fi
  python "$REPO/scripts/scan_world.py" holdout --scan "$OUT/scan" --town "$T" | tee -a "$OUT/kapi1.txt" || echo "KAPI 1 GECMEDI: $T" | tee -a "$OUT/kapi1.txt"
  i=$((i + 2))
done
python "$REPO/scripts/scan_world.py" info --scan "$OUT/scan" | tee "$OUT/kapi2.txt"
python "$REPO/scripts/visibility.py" build --root "$OUT" --workers "$W" --scan 2>&1 | tee "$OUT/logs/vis_full.log"
python "$REPO/scripts/visibility.py" compare --root "$OUT" --out "$OUT/uyusma_scan.csv" --scan | tee "$OUT/kapi3.txt" || true
mkdir -p "$OUT/sure" && mv "$OUT/vis" "$OUT/vis_full" && { /usr/bin/time -v python "$REPO/scripts/visibility.py" build --root "$OUT" --workers 1 --scan --every 10; } > "$OUT/sure/every10.log" 2>&1
mv "$OUT/vis" "$OUT/sure/vis_every10" && mv "$OUT/vis_full" "$OUT/vis"
echo "BITTI: $OUT (kapi1.txt kapi2.txt kapi3.txt sure/every10.log)"

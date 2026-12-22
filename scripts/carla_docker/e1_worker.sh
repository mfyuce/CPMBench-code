#!/usr/bin/env bash
# E1 temiz uretim isci: kendi CARLA konteynerini acar, araligini --resume ile bitirir; sunucu cokerse
# konteyneri yeniden acip devam eder. Oturumdan bagimsiz baslat (e1_launch.sh).
# Kullanim: e1_worker.sh <Town04|Town05|Town10HD> <gpu> <k> <offset> <count> <out>
set -eo pipefail
TOWN=$1; GPU=$2; K=$3; OFF=$4; N=$5; OUT=$6
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PORT=$((2000 + 10 * K)); TMP=$((8100 + 10 * K)); NAME=cpm-e1-$K
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate cpmbench
log() { echo "[$(date '+%F %T')] w$K $*"; }
done_count() { comm -12 <(seq -f 's%05g' "$OFF" $((OFF + N - 1)) | sort) \
  <(sort -u "$OUT/checkpoints/completed.txt" 2>/dev/null) | wc -l; }
mkdir -p "$OUT"
for attempt in $(seq 1 15); do
  log "deneme $attempt: sunucu $TOWN GPU$GPU port $PORT (tamam $(done_count)/$N)"
  "$REPO/scripts/carla_docker/carla_up.sh" "${TOWN}_Opt" "$GPU" "$PORT" "$NAME" >/dev/null
  ok=0
  for i in $(seq 1 40); do
    if timeout 15 python -c "import carla;c=carla.Client('localhost',$PORT);c.set_timeout(10);c.get_world()" 2>/dev/null; then ok=1; break; fi
    sleep 5
  done
  [ $ok = 1 ] || { log "sunucu acilmadi"; continue; }
  python "$REPO/scripts/cp_scenario_gen.py" --clean --resume --town "$TOWN" --scenarios "$N" \
    --scenario-offset "$OFF" --output "$OUT" --seed 42 --port "$PORT" --tm-port "$TMP" || true
  [ "$(done_count)" -ge "$N" ] && break
  log "eksik kaldi ($(done_count)/$N), sunucu yeniden aciliyor"
done
docker rm -f "$NAME" >/dev/null 2>&1 || true
log "BITTI: $(done_count)/$N"

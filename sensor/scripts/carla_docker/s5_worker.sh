#!/usr/bin/env bash
# S5 tam uretim isci: kendi CARLA konteyneri, kendi sahne araligi; sunucu cokerse yeniden acar (biten sahne atlanir).
# Kullanim: s5_worker.sh <kasaba> <gpu> <k> <offset> <count> <cikti>     (s5_produce.sh baslatir)
# TAM URETIM: kapi 1-3 KABUL ve sahibin ayri onayi olmadan baslatilmaz.
set -eo pipefail
TOWN=$1; GPU=$2; K=$3; OFF=$4; N=$5; OUT=$6
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PORT=$((2900 + 10 * K)); TMP=$((8900 + 10 * K)); NAME=cpm-s5-w$K      # R1 portlarindan (2000-2050, 8100-8150) ayri
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate "${CPM_ENV:-cpmsensor}"
export CARLA_CPUS=${CARLA_CPUS:-8} CARLA_CPU_SHARES=${CARLA_CPU_SHARES:-128} CARLA_CFG_DIR="$OUT/carla_cfg_w$K"
log() { echo "[$(date '+%F %T')] w$K $*"; }
left() { local n=0; for i in $(seq "$OFF" $((OFF + N - 1))); do [ -f "$OUT/scene/$(printf s%05d "$i").scene.jsonl.xz" ] || n=$((n + 1)); done; echo $n; }
trap 'docker rm -f "$NAME" >/dev/null 2>&1 || true' EXIT
for attempt in $(seq 1 15); do
  [ "$(left)" = 0 ] && break
  log "deneme $attempt: $TOWN GPU$GPU port $PORT, kalan $(left)/$N"
  "$REPO/scripts/carla_docker/carla_up.sh" "${TOWN}_Opt" "$GPU" "$PORT" "$NAME" >/dev/null
  ok=0
  for _ in $(seq 1 40); do
    timeout 15 python -c "import carla;c=carla.Client('localhost',$PORT);c.set_timeout(10);c.get_world()" 2>/dev/null && { ok=1; break; }
    sleep 5
  done
  [ "$ok" = 1 ] || { log "sunucu acilmadi"; continue; }
  nice -n 10 python "$REPO/scripts/sensor_scene_gen.py" --root "$OUT" --town "$TOWN" --offset "$OFF" --count "$N" --port "$PORT" --tm-port "$TMP" ${SCENE_EXTRA:-} || true   # S2-5 d: SCENE_EXTRA=--ref, CPM_REF_N=38
  docker rm -f "$NAME" >/dev/null 2>&1 || true
done
log "BITTI: kalan $(left)/$N"

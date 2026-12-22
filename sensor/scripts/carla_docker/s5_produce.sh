#!/usr/bin/env bash
# S5 tam uretim, CARLA kismi: 648 sahne (3 kasaba x 216, kimlik 1000-1647; on deneyin 0-17'si ayri) GPU'lara bolunur.
# TAM URETIM: kapi 1-3 KABUL ve sahibin ayri onayi olmadan baslatilmaz. Sonra: s5_post.sh (gorunurluk + hat, CPU, parcali).
# Kullanim: s5_produce.sh <cikti> <gpu,gpu,...> [kasaba basina isci=2]     Ornek: s5_produce.sh WORK/s5_full 3,3 2
#   Bir GPU birden cok yazilirsa o GPU'da o kadar sunucu acilir. Isciler systemd-run ile oturumdan bagimsiz.
set -eo pipefail
OUT=$1; GPUS=$2; PER=${3:-2}; BASE=${BASE:-1000}; PERTOWN=216
[ -n "$OUT" ] && [ -n "$GPUS" ] || { echo "kullanim: s5_produce.sh <cikti> <gpu,gpu,...> [isci]"; exit 2; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IFS=, read -r -a G <<< "$GPUS"
mkdir -p "$OUT/logs"
k=0; t=0
for T in Town04 Town05 Town10HD; do
  step=$(( (PERTOWN + PER - 1) / PER ))
  for j in $(seq 0 $((PER - 1))); do
    off=$((BASE + t * PERTOWN + j * step)); n=$(( j == PER - 1 ? PERTOWN - j * step : step ))
    gpu=${G[$((k % ${#G[@]}))]}
    systemd-run --user --unit="cpm-s5-w$k" --collect --property=Restart=no \
      --setenv=SCENE_EXTRA="${SCENE_EXTRA:-}" --setenv=CPM_REF_N="${CPM_REF_N:-8}" --setenv=CPM_ENV="${CPM_ENV:-cpmsensor}" \
      /bin/bash -c "exec '$REPO/scripts/carla_docker/s5_worker.sh' $T $gpu $k $off $n '$OUT' >> '$OUT/logs/worker_$k.log' 2>&1"
    echo "w$k: $T GPU$gpu sahne $off-$((off + n - 1))"
    k=$((k + 1)); sleep 20
  done
  t=$((t + 1))
done
systemctl --user list-units 'cpm-s5-*' --no-pager

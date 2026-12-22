#!/usr/bin/env bash
# E1: 504 temiz senaryo (3 kasaba x 168), GPU basina 3 sunucu, oturumdan bagimsiz (systemd-run --user).
# Kullanim: e1_launch.sh <out> <gpuA> <gpuB>    (GPU'lari baslatmadan once nvidia-smi ile bos sec)
set -eo pipefail
OUT=$1; GA=$2; GB=$3
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "$OUT/logs"
# k  town      gpu  offset count
W=( "0 Town04 $GA 0 84" "1 Town05 $GA 84 84" "2 Town10HD $GA 168 84"
    "3 Town04 $GB 252 84" "4 Town05 $GB 336 84" "5 Town10HD $GB 420 84" )
for w in "${W[@]}"; do
  set -- $w
  systemd-run --user --unit="cpm-e1-w$1" --collect --property=Restart=no \
    /bin/bash -c "exec '$REPO/scripts/carla_docker/e1_worker.sh' $2 $3 $1 $4 $5 '$OUT' >> '$OUT/logs/worker_$1.log' 2>&1"
  sleep 20   # sunucu acilislari ust uste binmesin
done
systemctl --user list-units 'cpm-e1-*' --no-pager

#!/usr/bin/env bash
# CARLA 0.9.15 sunucusu (Docker, ekransiz). Harita -map ile DEGISMIYOR: DefaultEngine.ini bind-mount edilir.
# Kullanim: carla_up.sh <Town04_Opt|Town05_Opt|Town10HD_Opt> <gpu> [rpc_port=2000] [ad=cpm-carla]
# Yalniz kendi adli konteynerini yonetir. Town03(_Opt) bu imajda cokuyor (karar Y1).
set -eo pipefail
T=$1; GPU=${2:-0}; PORT=${3:-2000}; NAME=${4:-cpm-carla}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CFG=${CARLA_CFG_DIR:-$HOME/cpmbench_r1/carla_cfg}; mkdir -p "$CFG"
sed "s#/Game/Carla/Maps/Town10HD_Opt.Town10HD_Opt#/Game/Carla/Maps/$T.$T#g" "$HERE/DefaultEngine.0.9.15.ini" > "$CFG/DefaultEngine.$T.ini"
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --gpus "\"device=$GPU\"" -e NVIDIA_DRIVER_CAPABILITIES=all --net=host \
  -v "$CFG/DefaultEngine.$T.ini:/home/carla/CarlaUE4/Config/DefaultEngine.ini:ro" \
  carlasim/carla:0.9.15 /bin/bash ./CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low -carla-rpc-port="$PORT"

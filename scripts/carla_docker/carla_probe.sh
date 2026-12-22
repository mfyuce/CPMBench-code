#!/usr/bin/env bash
# carla_probe.sh <harita> : sunucuyu açar, harita adı + TM + 1 tik dener
source ~/miniconda3/etc/profile.d/conda.sh; conda activate cpmbench
~/cpmbench_r1/carla_up.sh $1 0 >/dev/null
for i in $(seq 1 30); do timeout 15 python -c "import carla;c=carla.Client('localhost',2000);c.set_timeout(10);c.get_world()" 2>/dev/null && break; sleep 5; done
timeout 100 python -X faulthandler -c "
import carla
c=carla.Client('localhost',2000); c.set_timeout(60); w=c.get_world(); print(w.get_map().name,flush=True)
tm=c.get_trafficmanager(8000); print('tm ok',flush=True)
" 2>&1 | grep -E "ok|Fatal|Carla" | tr '\n' ' '; echo "[$1] status: $(docker ps -a --filter name=cpm-carla --format '{{.Status}}')"

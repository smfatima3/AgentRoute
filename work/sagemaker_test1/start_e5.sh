#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs/e5 checkpoints logs study
exec 9>runs/e5/controller.lock
flock -n 9 || exit 0
if [[ -f runs/e5/verification.json ]]; then exit 0; fi
cp -n experiment3.tar.gz private_quality.py reproduce_private.py quality_statistics.py study/
image=vllm/vllm-openai:v0.8.5
for ((i=0;i<180;i++)); do
    if docker image inspect "$image" >/dev/null 2>&1 && [[ -s weights/model/model.safetensors && -e checkpoints/weights-ready ]]; then break; fi
    sleep 10
done
docker image inspect "$image" --format '{{.Id}}' > runs/e5/image-id.txt
test -s weights/model/model.safetensors && test -e checkpoints/weights-ready
for phase in interrupt resume; do
    if [[ "$phase" == interrupt && -s runs/e5/interrupt.json ]]; then continue; fi
    date -u "+%FT%TZ $phase" >> runs/e5/phases.txt
    code=0
    docker run --rm --gpus device=0 --shm-size=4g --network none --cpus=4 --memory=16g \
        --user "$(id -u):$(id -g)" -e HOME=/tmp -e XDG_CACHE_HOME=/tmp/cache \
        -e HF_HUB_OFFLINE=1 -e VLLM_USE_V1=1 -e PYTHONPATH=/study -e PYTHONUNBUFFERED=1 \
        -v "$PWD/study:/study:ro" -v "$PWD/weights:/weights:ro" -v "$PWD/runs/e5:/evidence" \
        --entrypoint python3 "$image" /study/reproduce_private.py "$phase" >> "logs/e5-$phase.log" 2>&1 || code=$?
    echo "$phase $code" >> runs/e5/exits.txt
    if [[ "$phase" == interrupt ]]; then [[ "$code" == 75 ]] && test -s runs/e5/interrupt.json || exit 1
    else [[ "$code" == 0 ]] && test -s runs/e5/verification.json || exit 1; fi
done

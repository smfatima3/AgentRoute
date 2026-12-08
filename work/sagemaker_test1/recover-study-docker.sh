#!/usr/bin/env bash
# Recover the study daemon on the prepared test1 notebook and verify both images.
set -euo pipefail
cd "$HOME/SageMaker/AgentRoute_2026_11_25"
store="$PWD/.containers"
study_socket="unix://$store/socket"
system_socket=unix:///var/run/docker.sock
gpu_image='vllm/vllm-openai:v0.8.5'
transport_image='agentroute-test1-transport:1'
fail() { echo "$*" >&2; exit 1; }
[[ -r checkpoints/frozen-image-ready ]] || fail "Missing frozen GPU image receipt on this volume."
expected=$(<checkpoints/frozen-image-ready)
[[ "$expected" =~ ^sha256:[[:xdigit:]]{64}$ ]] || fail "Invalid frozen GPU image receipt."
exec 8>>runs/network-controller.lock
flock -n 8 || fail "A study controller owns the network lock. Retry recovery after it exits."
if ! docker -H "$study_socket" info >/dev/null 2>&1; then
    sudo -n test -d "$store/data" || fail "Cannot access the existing study image store with sudo -n."
    command -v nvidia-container-runtime >/dev/null || fail "NVIDIA container runtime missing."
    # A live PID or bound socket can indicate a daemon in the middle of startup.
    if [[ -S "$store/socket" ]] && ss -xlH | grep -F -- "$store/socket" >/dev/null; then
        fail "The study socket already has a listener. Check socket permissions and logs/study-docker.log."
    fi
    if sudo -n test -s "$store/pid"; then
        old_pid=$(sudo -n cat "$store/pid")
        if [[ "$old_pid" =~ ^[0-9]+$ ]] && sudo -n test -e "/proc/$old_pid/exe"; then
            old_exe=$(sudo -n readlink "/proc/$old_pid/exe")
            [[ "${old_exe##*/}" != dockerd ]] || fail "Existing dockerd PID $old_pid is still live. Inspect logs/study-docker.log."
        fi
    fi
    log="logs/study-docker-recovery-$(date -u +%Y%m%dT%H%M%SZ).log"
    echo "Starting the study daemon with its original image store. Log: $log"
    # Close the recovery lock in the long-lived daemon.
    nohup sudo -n dockerd --config-file "$store/daemon.json" \
        --data-root "$store/data" --exec-root "$store/exec" --pidfile "$store/pid" \
        --host "$study_socket" --bridge=none --iptables=false --ip-forward=false \
        --ip-masq=false --userland-proxy=false \
        --add-runtime "nvidia=$(command -v nvidia-container-runtime)" \
        8>&- </dev/null >>"$log" 2>&1 &
    launcher=$!
    for ((i=0;i<60;i++)); do
        if docker -H "$study_socket" info >/dev/null 2>&1; then break; fi
        if ! kill -0 "$launcher" 2>/dev/null; then break; fi
        sleep 1
    done
    if ! docker -H "$study_socket" info >/dev/null 2>&1; then
        tail -n 25 "$log" >&2
        fail "Study daemon failed readiness. See $log."
    fi
fi
actual_root=$(docker -H "$study_socket" info --format '{{.DockerRootDir}}')
[[ "$actual_root" == "$store/data" ]] || fail "Unexpected Docker data root: $actual_root"
actual=$(docker -H "$study_socket" image inspect "$gpu_image" --format '{{.Id}}') || fail "Study daemon is up, but the frozen image tag is missing."
[[ "$actual" == "$expected" ]] || fail "GPU image differs from checkpoints/frozen-image-ready."
docker -H "$study_socket" run --rm --network none --gpus all --entrypoint python3 \
    "$gpu_image" -c 'import torch; assert torch.cuda.is_available(); print("GPU ready:", torch.cuda.get_device_name(0))'
echo "Verified frozen GPU image: $actual"
docker -H "$system_socket" info >/dev/null || fail "The default Docker daemon is unavailable. Check systemctl status docker."
if ! docker -H "$system_socket" image inspect "$transport_image" >/dev/null 2>&1; then
    recipe="$PWD/transport-image/Dockerfile"
    [[ -r "$recipe" ]] || fail "Missing transport build recipe: $recipe"
    echo "Building $transport_image on the default Docker daemon."
    docker -H "$system_socket" build --network=host --tag "$transport_image" - < "$recipe"
fi
docker -H "$system_socket" image inspect "$transport_image" --format 'Transport image: {{.Id}}'
network=agentroute-transport-east
if ! docker -H "$system_socket" network inspect "$network" >/dev/null 2>&1; then
    docker -H "$system_socket" network create --driver bridge --label study=AgentRoute "$network"
fi
driver=$(docker -H "$system_socket" network inspect "$network" --format '{{.Driver}}')
[[ "$driver" == bridge ]] || fail "Expected a bridge network for the transport sender."
docker -H "$system_socket" run --rm --network "$network" "$transport_image" sh -ec 'python --version; tc -V; openssl version'
echo "Recovery checks passed."

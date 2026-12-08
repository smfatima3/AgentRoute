#!/usr/bin/env bash
set -euo pipefail
umask 077
action=$1
id=$2
[[ $id =~ ^[a-f0-9]{32}$ ]]
name="ar-paper-$id"
cd "$HOME/.agentroute-$id"
mkdir -p config captures
require_owned() {
    test "$(docker inspect -f '{{ index .Config.Labels "agentroute.run" }}' "$name")" = "$id"
}
host_link() {
    local index
    index=$(docker exec "$name" cat /sys/class/net/eth0/iflink)
    link=$(ip -o link | awk -v num="$index:" '$1==num {sub(/@.*/,"",$2); sub(/:$/,"",$2); print $2}')
    [[ "$link" =~ ^veth[[:alnum:]]+$ ]]
    test "$(cat "/sys/class/net/$link/ifindex")" = "$index"
}
root_tc() {
    if [[ $(id -u) == 0 ]]; then tc "$@"; else sudo -n tc "$@"; fi
}
case "$action" in
setup)
    address=$3
    if ! test -s config/cert.pem; then
        openssl req -x509 -newkey rsa:2048 -nodes -days 90 -subj /CN=AgentRoute-study -addext "subjectAltName=IP:$address" -keyout config/key.pem -out config/cert.pem 2>/dev/null
    fi
    if ! test -s config/token; then openssl rand -hex 32 > config/token; fi
    if docker inspect "$name" >/dev/null 2>&1; then
        require_owned
        test "$(docker inspect -f '{{.State.Running}}' "$name")" = true || docker start "$name" >/dev/null
    else
        docker build -q -t "$name" . >/dev/null
        docker run -d --name "$name" --label "agentroute.run=$id" --cap-add NET_ADMIN --publish 18443:8443 --network bridge -v "$PWD/config:/config:ro" -v "$PWD/captures:/captures" "$name" >/dev/null
    fi
    docker inspect --format '{{.Image}}' "$name"
    ;;
config) cat "config/$3" ;;
identity) cat /etc/machine-id ;;
shape)
    require_owned
    host_link
    mode=$3
    case "$mode" in ordinary|live|physical) ;; *) exit 2;; esac
    # Only the two ends of this container's dedicated veth may be shaped.
    for side in host peer; do
        if [[ $side = host ]]; then cmd=(root_tc); dev="$link"; else cmd=(docker exec "$name" tc); dev=eth0; fi
        current=$("${cmd[@]}" qdisc show dev "$dev")
        if [[ $current == *"qdisc netem 7a10:"* ]]; then "${cmd[@]}" qdisc del dev "$dev" root; fi
        if [[ $mode = physical || ( $mode = live && $side = peer ) ]]; then
            delay=25ms
            if [[ $mode = live ]]; then delay=50ms; fi
            "${cmd[@]}" qdisc add dev "$dev" root handle 7a10: netem delay "$delay" rate 10mbit
        fi
        "${cmd[@]}" qdisc show dev "$dev"
    done
    ;;
capture)
    require_owned
    key=$3
    [[ $key =~ ^[a-f0-9]{32}$ ]]
    test ! -e "captures/$key.pcap"
    docker exec -d "$name" sh -c 'echo $$ > "/captures/$1.pid"; exec tcpdump -Z root -U -i eth0 -s 128 -w "/captures/$1.pcap" tcp port 8443 2>"/captures/$1.log"' sh "$key"
    for i in {1..100}; do if grep -q 'listening on' "captures/$key.log" 2>/dev/null; then exit 0; fi; sleep .1; done
    exit 1
    ;;
end|fetch|caplog)
    require_owned
    key=$3
    [[ $key =~ ^[a-f0-9]{32}$ ]]
    if [[ $action = end ]]; then
        docker exec "$name" sh -ec 'pid=$(cat "/captures/$1.pid"); if test -r "/proc/$pid/cmdline" && tr "\\000" "\\n" < "/proc/$pid/cmdline" | grep -Fxq "/captures/$1.pcap"; then kill -INT "$pid"; fi' sh "$key"
        for i in {1..100}; do if grep -q 'packets captured' "captures/$key.log"; then docker exec "$name" sha256sum "/captures/$key.pcap"; exit 0; fi; sleep .1; done
        exit 1
    elif [[ $action = fetch ]]; then docker exec "$name" cat "/captures/$key.pcap"; else cat "captures/$key.log"; fi
    ;;
stop) require_owned; docker stop "$name" >/dev/null ;;
*) exit 2 ;;
esac

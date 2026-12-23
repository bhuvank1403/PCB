#!/bin/sh
# Run from the installation root. Use disk-backed temporary storage.
set -eu
cd "$(dirname "$0")/.."
: "${1:?New evidence directory required}"
mkdir "$1"
export TMPDIR="$(cd "$1" && pwd)"
monitor() {
    while :; do
        date -u
        vcgencmd measure_temp
        vcgencmd get_throttled
        head -n 1 /proc/stat
        grep MemAvailable /proc/meminfo
        cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq
        sleep 5
    done
}
command -v vcgencmd >/dev/null
monitor > "$1/telemetry.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
i=1
while [ "$i" -le "${PCB_RUNS:-1}" ]; do
    kill -0 "$pid"
    .venv-arm/bin/python benchmark_archival.py --device "$1/run-$i.json" \
        --threads "${PCB_THREADS:-4}" --depth "${PCB_DEPTH:-0}"
    kill -0 "$pid"
    i=$((i+1))
done

#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ "${PCB_CSI:-0}" = 1 ]; then
    python3 -m venv --system-site-packages ../.venv-arm
    ../.venv-arm/bin/python -c 'import picamera2'
else
    python3 -m venv ../.venv-arm
fi
../.venv-arm/bin/python -m pip install --only-binary=:all: -r requirements.txt

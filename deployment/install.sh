#!/bin/sh
set -eu
cd "$(dirname "$0")"
python3 -m venv ../.venv-arm
../.venv-arm/bin/python -m pip install --only-binary=:all: -r requirements.txt

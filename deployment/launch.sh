#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec ../.venv-arm/bin/python run.py "${1:-config.json}"

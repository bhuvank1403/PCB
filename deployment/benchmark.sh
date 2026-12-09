#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
: "${1:?Specify the model path relative to the repository or an absolute path}"
: "${2:?Specify a new output directory}"
mkdir "$2"
.venv-arm/bin/python pcb_batch_replay.py --model "$1" --threads "${PCB_THREADS:-4}" \
  --quality-config quality_gate_results/quality_gate_config.json replay \
  --val-dir "${PCB_VALIDATION_DIR:-pcb_group_disjoint_yolo/images/val}" \
  --limit 50 --seed 42 --warmup 5 --db-path "$2/history.sqlite" --output-json "$2/benchmark.json"

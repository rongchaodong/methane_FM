#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
config="${SIMULATION_CONFIG:-moe/configs/moe.yaml}"
run_dir="${2:-moe/runs/simulation-global-physics-nc-covered-v1}"
train=(python -u -m moe.train --config "$config" --stage pretrain)

case "${1:-train}" in
    environment)
        shift
        exec python -u -m preprocessing.rectangular_environment "$@"
        ;;
    prepare)
        exec "${train[@]}" --prepare-data
        ;;
    coverage)
        exec python -u -m moe.simulation_benchmark coverage --config "$config" --workers 8
        ;;
    train)
        exec "${train[@]}" --output-dir "$run_dir"
        ;;
    resume)
        exec "${train[@]}" --output-dir "$run_dir" --resume "$run_dir/last.pt"
        ;;
    *)
        echo "Usage: $0 {prepare|coverage|train|resume} [run-directory], or $0 environment [options]" >&2
        exit 2
        ;;
esac

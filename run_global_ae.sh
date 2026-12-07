#!/usr/bin/env bash
set -euo pipefail

# Run from the fm conda environment; use nohup outside this script.
cd "${PROJECT_DIR:-$HOME/methane_FM}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

AE_ROOT="${AE_ROOT:-/common/users/rd1281/methane_data/environment/task2_global_ae_v1}"
CONFIG="${AE_CONFIG:-encoding/configs/global_ae_research.yaml}"
BATCH_SIZE="${BATCH_SIZE:-2048}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-1024}"
WORKERS="${WORKERS:-4}"
RUN_SUFFIX="${RUN_SUFFIX:-_bs${BATCH_SIZE}}"
DOWNSTREAM_SCRIPT="${DOWNSTREAM_SCRIPT:-encoding/run_global_ae_downstream.sh}"
MODE="${1:-train}"

case "$MODE" in
    train|--downstream-only) ;;
    *) echo "Usage: $0 [train|--downstream-only]" >&2; exit 2 ;;
esac

mkdir -p "$AE_ROOT/nohup"
test -f "$CONFIG"

for model in temporal_physics temporal_vanilla point_physics point_vanilla; do
    run_name="${model}${RUN_SUFFIX}"
    run_dir="$AE_ROOT/research/$run_name"
    encoder="$run_dir/encoder_best.pt"
    echo "[$(date)] Starting $run_name ($MODE)"

    if [[ "$MODE" == train ]]; then
        if [[ ! -f "$run_dir/.pretrain_complete" ]]; then
            args=(train --config "$CONFIG" --model "$model"
                --output-root "$AE_ROOT" --run-name "$run_name"
                --batch-size "$BATCH_SIZE" --validation-batch-size "$VAL_BATCH_SIZE"
                --point-micro-batch 65536 --workers "$WORKERS")
            if [[ -f "$run_dir/last.pt" ]]; then
                echo "[$(date)] Resuming existing checkpoint: $run_dir/last.pt"
                args+=(--resume)
            fi
            python -u -m encoding.train_global_ae "${args[@]}" \
                >> "$AE_ROOT/nohup/research-${run_name}.log" 2>&1
            test -f "$run_dir/best.pt"
            python -m encoding.train_global_ae export \
                --checkpoint "$run_dir/best.pt" --output "$encoder"
            python -m encoding.train_global_ae plot \
                --run-dir "$run_dir" --output "$run_dir/loss_curves.png"
            touch "$run_dir/.pretrain_complete"
        else
            echo "[$(date)] Pretraining already completed; skipping."
        fi
    fi

    test -f "$encoder"
    # Proposed downstream hook contract, to be implemented separately by Codex.
    # Check at each model boundary so the hook can be added while training runs.
    if [[ -f "$DOWNSTREAM_SCRIPT" ]]; then
        if [[ ! -f "$run_dir/.downstream_complete" ]]; then
            echo "[$(date)] Running downstream experiments for $run_name"
            bash "$DOWNSTREAM_SCRIPT" --model "$model" --encoder "$encoder" \
                --output-dir "$run_dir/downstream" \
                >> "$AE_ROOT/nohup/downstream-${run_name}.log" 2>&1
            touch "$run_dir/.downstream_complete"
        else
            echo "[$(date)] Downstream already completed; skipping."
        fi
    elif [[ "$MODE" == --downstream-only ]]; then
        echo "Missing downstream hook: $DOWNSTREAM_SCRIPT" >&2
        exit 1
    else
        echo "[$(date)] WARNING: downstream hook not implemented yet; continuing pretraining."
        echo "Run $0 --downstream-only after the hook is ready."
    fi
    echo "[$(date)] Finished $run_name"
done

echo "[$(date)] All requested runs finished."

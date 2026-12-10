#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ "${CONDA_DEFAULT_ENV:-}" != fm ]]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
    conda activate fm
fi
set -u
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

ae_root="${AE_ROOT:-/common/users/rd1281/methane_data/environment/task2_global_ae_v1}"
batch_size=2048
mkdir -p -- "$ae_root/nohup"

for ablation in global global-local; do
    run_name="temporal_physics_${ablation}_bs${batch_size}"
    run_dir="$ae_root/research/$run_name"
    log="$ae_root/nohup/research-${run_name}.log"
    args=(train --config encoding/configs/global_ae_research.yaml --model temporal_physics
          --contrastive "$ablation" --output-root "$ae_root" --run-name "$run_name"
          --batch-size "$batch_size" --validation-batch-size 1024)
    if [[ -f "$run_dir/last.pt" ]]; then
        args+=(--resume)
        printf '[%s] Resuming %s. Log %s\n' "$(date)" "$run_name" "$log"
    else
        printf '[%s] Starting %s. Log %s\n' "$(date)" "$run_name" "$log"
    fi

    python -u -m encoding.train_global_ae "${args[@]}" >> "$log" 2>&1
    if [[ ! -f "$run_dir/encoder_last.pt" ]]; then
        printf '[%s] %s stopped before completion. See %s\n' "$(date)" "$run_name" "$log" >&2
        exit 1
    fi
    printf '[%s] Finished %s.\n' "$(date)" "$run_name"
done

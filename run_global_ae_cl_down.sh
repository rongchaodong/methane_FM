#!/usr/bin/env bash
set -eo pipefail

cd /common/home/rd1281/methane_FM
if [[ "${CONDA_DEFAULT_ENV:-}" != fm ]]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
    conda activate fm
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

ae_root="${AE_ROOT:-/common/users/rd1281/methane_data/environment/task2_global_ae_v1}"
ae_runs=(temporal_physics_global_bs2048 temporal_physics_global-local_bs2048)
for ae_name in "${ae_runs[@]}"; do
    if [[ ! -s "$ae_root/research/$ae_name/encoder_best.pt" ]]; then
        printf 'Frozen encoder for %s is not ready yet.\n' "$ae_name" >&2
        exit 1
    fi
done
mkdir -p "$ae_root/nohup"

nohup bash -c '
set -euo pipefail
ae_root=$1
shift

for ae_name in "$@"; do
    ae_run="$ae_root/research/$ae_name"
    echo "Running downstream for $ae_name"
    bash encoding/run_global_ae_downstream.sh \
        --model temporal_physics \
        --encoder "$ae_run/encoder_best.pt" \
        --output-dir "$ae_run/downstream" \
        --seed 42 >> "$ae_root/nohup/downstream-${ae_name}.log" 2>&1
done
' bash "$ae_root" "${ae_runs[@]}" >> "$ae_root/nohup/downstream-cl-launcher.log" 2>&1 &

echo $!

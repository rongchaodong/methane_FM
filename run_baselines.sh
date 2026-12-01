
#!/usr/bin/env bash

set -Eeuo pipefail

cd "${PROJECT_DIR:-$HOME/methane_FM}"

# 默认运行全部产品，也可以通过命令行指定产品
if [[ $# -gt 0 ]]; then
    PRODUCTS=("$@")
else
    PRODUCTS=(
        fluxnet
        chamber
        memo_uptake
        tem_uptake
        tem_emission
    )
fi

EXPERIMENTS=(
    raw
    random
    jepa
    end_to_end
    autoencoder
)

# 正式 Autoencoder 训练轮数
AE_EPOCHS=4

# 可以通过环境变量跳过已经完成的准备阶段
SKIP_PREPARE="${SKIP_PREPARE:-0}"
SKIP_AE="${SKIP_AE:-0}"

# 每次启动使用独立日志目录
RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"
LOG_DIR="logs/baselines_${RUN_ID}"

mkdir -p "$LOG_DIR"

export PYTHONUNBUFFERED=1

# 运行单个阶段，并保存独立日志
run_stage() {
    local logfile="$1"
    shift

    mkdir -p "$(dirname "$logfile")"

    echo
    echo "=================================================="
    echo "START: $(date)"
    echo "COMMAND: $*"
    echo "LOG: $logfile"
    echo "=================================================="

    local start
    start=$(date +%s)

    if "$@" 2>&1 | tee "$logfile"; then
        local elapsed
        elapsed=$(($(date +%s) - start))

        echo "FINISHED: $(date)"
        echo "ELAPSED: ${elapsed}s"
    else
        local rc=$?

        echo "FAILED: $*"
        echo "CHECK LOG: $logfile"

        return "$rc"
    fi
}

# 检查数据产品名称
for product in "${PRODUCTS[@]}"; do
    case "$product" in
        fluxnet|chamber|memo_uptake|tem_uptake|tem_emission)
            ;;
        *)
            echo "Unknown product: $product"
            exit 1
            ;;
    esac
done

# 环境检查
echo "Working directory: $(pwd)"
echo "Git branch: $(git branch --show-current)"
echo "Git commit: $(git rev-parse HEAD)"
echo "Python: $(which python)"
echo "Conda environment: ${CONDA_DEFAULT_ENV:-unknown}"
echo "Products: ${PRODUCTS[*]}"
echo "Logs: $LOG_DIR"

nvidia-smi

python -c '
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
'

df -h .

# Stage 1: Prepare baseline manifests
if [[ "$SKIP_PREPARE" == "0" ]]; then
    run_stage "$LOG_DIR/prepare.log" \
        python -u -m baseline.train prepare
else
    echo "Skipping manifest preparation."
fi

# Stage 2: Train the shared Autoencoder
if [[ "$SKIP_AE" == "0" ]]; then
    run_stage "$LOG_DIR/autoencoder_pretrain.log" \
        python -u -m encoding.train_environmental_autoencoder \
        --epochs "$AE_EPOCHS"
else
    echo "Skipping Autoencoder pretraining."
fi

# Stage 3: Run five models for each product
for product in "${PRODUCTS[@]}"; do

    PRODUCT_LOG="$LOG_DIR/$product"
    mkdir -p "$PRODUCT_LOG"

    echo
    echo "##################################################"
    echo "PRODUCT: $product"
    echo "##################################################"

    for experiment in "${EXPERIMENTS[@]}"; do

        EXP_LOG="$PRODUCT_LOG/$experiment"
        mkdir -p "$EXP_LOG"

        echo
        echo "PRODUCT: $product | MODEL: $experiment"

        # End-to-End does not use embedding cache
        if [[ "$experiment" != "end_to_end" ]]; then

            run_stage "$EXP_LOG/cache_fit.log" \
                python -u -m baseline.train cache \
                --experiment "$experiment" \
                --product "$product" \
                --split fit

        fi

        # Train on training set and select best on validation
        run_stage "$EXP_LOG/train.log" \
            python -u -m baseline.train train \
            --experiment "$experiment" \
            --product "$product"

        # Generate testing features only after training
        if [[ "$experiment" != "end_to_end" ]]; then

            run_stage "$EXP_LOG/cache_testing.log" \
                python -u -m baseline.train cache \
                --experiment "$experiment" \
                --product "$product" \
                --split testing

        fi

        # Test using validation-selected best checkpoint
        run_stage "$EXP_LOG/test.log" \
            python -u -m baseline.train test \
            --experiment "$experiment" \
            --product "$product"

    done

    # Collect testing outputs for direct comparison
    {
        echo "PRODUCT: $product"

        for experiment in "${EXPERIMENTS[@]}"; do
            echo
            echo "========== $experiment =========="
            cat "$PRODUCT_LOG/$experiment/test.log"
        done
    } > "$PRODUCT_LOG/test_summary.log"

    echo
    echo "All five models completed for $product"
    echo "Results: $PRODUCT_LOG/test_summary.log"

done

echo
echo "=================================================="
echo "ALL REQUESTED EXPERIMENTS COMPLETED"
echo "FINISHED: $(date)"
echo "LOG DIRECTORY: $LOG_DIR"
echo "=================================================="

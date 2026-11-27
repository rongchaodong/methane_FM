# methane_FM
Foundation Model for Retrospective Global Methane Flux Estimation

## ERA5 数据预处理

下载 1979–2025 ERA5 Daily Statistics，每次请求一个变量的一整年，逐个顺序提交；`tp` 用 Sum，其余用 Mean。
处理时保留原始 0.25° 网格，仅转换单位，每个变量每年输出一个 NetCDF。

默认数据根目录：`/common/users/rd1281/ERA5_daily/`。
`downloads/{mean,sum}` 存放 ZIP 或待归位的 NetCDF；`netcdf/{mean,sum}/{year}` 存放按变量命名的原始数据；`processed` 存放转换结果。直接返回的 NetCDF 校验后移入 `netcdf`，ZIP 则保留并解压。

从项目根目录运行，实际下载前需配置 `~/.cdsapirc` 并接受 CDS 数据许可：

```bash
conda activate fm
cd preprocessing/ERA5_download
python download_era5_daily.py --dry-run  # 仅查看计划
python download_era5_daily.py           # 下载并解压
python process_era5_daily.py            # 单位转换
```

单年试运行可在两个脚本后加 `--start-year 1980 --end-year 1980`。
下载器可加 `--variable swvl1` 只下载指定变量，支持 `t2m/d2m/msdwswrf/swvl1/tp`。
中断后重跑相同命令，已验证完成的数据会自动跳过。
完成检查在启动时执行；多个进程需自行分配不重叠的年份或变量。

## 环境表示学习（Environmental JEPA）

[encoding/](encoding/README.md) 在各来源的原生网格上按日联合编码 17 个环境变量。模型使用空间 Cross Attention、滑动窗口 GRU 和 Query-conditioned Temporal Readout。下游估计读取 Query 前 90 天及 Query 内的实际环境，日、整月和任意连续多日 Query 均输出默认 `[B, 64]`。JEPA 自监督同时预测 Context 结束后的 1 天与连续 30 天 ERA5 表示。

```bash
conda activate fm
python -m pip install -r encoding/requirements.txt
python -m encoding.train_environmental_jepa --config encoding/configs/environmental_jepa.yaml
python -m encoding.train_environmental_jepa --plan-global
```

第一条训练命令使用配置中的示例地点。`--plan-global` 固定 64,662 条全球验证 Query 并报告工作量。全球训练使用显式 `--global`，每个完整 epoch 均执行正式验证并据此保存 `best.pt`。RTX 5000 Ada 的起步配置为训练批大小 64 / 64 / 48 / 32 / 16、验证批大小 128 / 128 / 96 / 64 / 32，各使用 8 个 reader worker。 [验证和真实性能基准](encoding/README.md)

## 甲烷响应专家（Continual MoE）

[moe/](moe/README.md) 用冻结的 Environmental JEPA 和共享专家库估计带符号的 Emission 与 Uptake。输入维度随 Encoder 导出权重确定。两个任务使用独立的 Dense Router 和 Training 归一化，默认在归一化空间计算 MSE。模拟预训练沿用从 1979 年起的全量 TEM / MeMo 标签与固定时间划分。观测用单一微调阶段和站内时间划分，Replay 与蒸馏可分别开启。

运行 `python -m moe.train --config moe/configs/moe.yaml --stage pretrain --prepare-data` 核验模拟清单，初始观测将 `--stage` 改为 `finetune`。分块 Embedding Cache、按 optimizer steps 保存与验证、物理单位指标及 checkpoint 恢复见 [MoE 说明](moe/README.md)。

离线 Cache 按原生网格和连续时间块读取冻结清单，跨多个推理 batch 共享 Daily Spatial Embedding。逐 Query GRU 使用独立的初始状态，最终结果写入原有按年分片的 SQLite。 [Cache 配置与续跑](moe/README.md#embedding-cache)

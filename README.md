# methane_FM
Foundation Model for Retrospective Global Methane Flux Estimation

## Task 1 全球 5 km 环境数据

`global_environment_5km_v1.nc` 是 Point 和 Temporal 数据访问共用的 NetCDF4 文件，覆盖 1979-01-01 至 2025-12-31 共 17,167 个 UTC 公历日。样本的位置以 SoilGrids 原生 5 km 像元为单位。ERA5 和 0.5° 静态数据按包含像元中心的原生格读取，时间窗左闭右开。

### 文件与覆盖

正式文件位于 `/common/users/rd1281/methane_data/environment/`，也可通过已有的 `data/methane_data/environment/` 路径访问。同目录的 `.manifest.json`、`.audit.json` 和 `.benchmark.json` 分别记录数据定义与输入版本、源文件校验与驱动统计、以及 I/O 实测与时间估算。

本次生成的文件为 89,253,899,820 字节（89.25 GB）。47 个时间块共用时 26 分 43 秒，涵盖三次启动和两次检查点恢复。

- 共同有效的 SoilGrids 像元有 5,045,863 个，引用 245,724 个 ERA5 原生格和 65,018 个粗静态原生格。`soil_id = row * 7962 + col`。文件同时保存原始投影坐标、经纬度、CRS、affine 和原生格索引。
- 原始矩形的 23,105,724 个像元中，18,059,861 个未通过六驱动共同有效筛选。其中 17,903,450 个在六层均缺失，156,411 个只有部分层有效。矩形内可转换的格心纬度约为 55.97°S 至 82.68°N。以历史 `clelev` 掩膜对照，有 465,832 个被排除的格心仍落在有效 `clelev` 格内，北美和格陵兰的经纬分区计数见 manifest。共同有效像元中另有 61,058 个缺少有效 `clelev`，含 8,359 个落在原投影定义域外的格心。后者保留 SoilGrids 值和原生位置，ERA5 与粗静态索引为 `-1`。
- 六个土壤连续变量按 `soil_cell` 存储。`clelev` 与三个原始整数 category ID 按 `coarse_cell` 存储。动态变量按 `[era5_cell, time, 5]` 存储，有效性使用每格每天一个字节的五个位。年度值按 `[year, 2]` 存储，按自然年结束后开始可见。1979 年逐日读取的年度值为缺失，2025 年年值保留在年度表。
- 连续值使用原单位和 `float32`，经纬度使用 `float64`。`clelev`、`CH4_concentration` 和 `CO2_concentration` 的当前文件及 Registry 缺少单位元数据，输出单位标为 `unknown`。缺失和异常记录分别保留，统计阈值只用于审计。Registry 归一化参数保存在元数据中。

### 生成、恢复和校验

在仓库根目录使用现有 `fm` 环境运行。先执行小规模真实数据基准，再按 [global_environment_5km.yaml](encoding/configs/global_environment_5km.yaml) 的布局生成。`--chunk-shape 32 366 5`、`--compression-level 0` 和 `--extract-workers 5` 可覆盖生成参数。

```bash
conda activate fm
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m preprocessing.environment_benchmark
python -m preprocessing.global_environment --max-slabs 1
python -m preprocessing.global_environment
python -m preprocessing.environment_audit --samples 10000 --all-slabs
python -m preprocessing.environment_benchmark --existing --points 8192 --sequences 1536
python -m pytest -q encoding/tests/test_global_environment.py
```

生成前检查文件系统空间、个人 quota 和目录写入权限。本次完整文件的含预留空间预算为 93.22 GB，目标文件系统当时有约 179 TiB 可用空间，用户已使用约 332 GiB，个人上限为 2,048 GiB。每个输出时间块在与 HDF5 chunk 对齐的边界写入，关闭并同步文件后提交独立进度。可以发送 `SIGINT` 或 `SIGTERM` 在当前块完成后暂停。继续时使用同一来源和布局，程序会核对输入身份、空间映射摘要和最后已提交块的校验和。完整文件和 manifest 发布后清除进度。

验收逐值核对了 10,000 个随机像元日和 653 个边界像元日的 17 个驱动及有效性，复读验证了全部 47 个块的校验和。投影检查覆盖四条 IGH 分界线及每侧最近的实际格心，报告保存了真实格心到分界线的距离。Point、Sequence 及逐日 Physics Target 在 14,784 个像元日上逐位一致，涵盖闰日、跨年和完整自然年。仓库回归 140 项通过、2 项跳过。

### Python 访问

```python
from encoding.environment import Environment, physics_for_environment
from encoding.environment_loader import PointDataset, TemporalDataset, environment_loader

path = "data/methane_data/environment/global_environment_5km_v1.nc"
with Environment(path, cache_static=True, chunk_cache_mib=32) as env:
    soil_id = int(env.soil_ids[0])
    point = env.get_point(soil_id, "2000-02-29")
    sequence = env.get_sequence(soil_id, "2000-01-01", "2001-01-01")
    batch = env.get_sequences([soil_id, soil_id], ["1999-12-28", "2000-01-01"],
                              ["2000-01-04", "2000-01-08"])
    targets, valid, anomalies = physics_for_environment(batch)

    points = PointDataset(env, [soil_id], ["2000-02-29"])
    annual = TemporalDataset(env, [soil_id], "2000-01-01", "2001-01-01")
    loader = environment_loader(annual, batch_size=128, workers=4, prefetch_factor=2,
                                block_shuffle_size=512, seed=42)
    first_batch = next(iter(loader))
```

整数 day ID 从文件首日开始计数，也可以传入日期。静态数据每个样本返回一次。`get_points` 和 `get_sequences` 支持批量读取，混合长度的批量序列用 `time_valid` 标记补齐部分。`physics_for_environment` 复用 `baseline/physics.py` 的公式、单位转换和阈值，并逐日使用 SM。DataLoader 复用批内原生格和窗口读取，各 worker 独立打开句柄，由文件自动识别 chunk 布局。`order="random"` 可用作随机对照，默认 `order="block"` 按实际空间与时间 chunk 分组后进行可复现打乱。

### I/O 布局

面板取 1999–2001 年真实数据，覆盖 173,543 个 SoilGrids 像元和 8,192 个 ERA5 原生格。对六种布局分别比较无压缩和 zlib 1，包含单点随机、块打乱、批量 Point、完整自然年和固定 365 天。在等权综合 Point 和 Temporal 的首次与重复读取吞吐下，`[32, 366, 5]` 无压缩得分最高，面板文件为 204.3 MB。该布局的 zlib 1 面板为 151.4 MB。首次读取前请求丢弃 NFS 客户端文件页缓存，第二次沿用缓存。报告分别给出 NFS 服务端读取量和返回给调用方的展开数据量。正式文件的再次测量和年度序列时间外推同样记录在 benchmark，均为数据读取性能。

正式文件复测使用 batch 128、4 个 worker、32 MiB chunk cache 和 prefetch 2。表中的耗时是整轮测试耗时。首次读取的 NFS 吞吐为 603–651 MB/s，重复读取在所测窗口内命中客户端缓存。父子进程合计 PSS 约 1.36–1.40 GiB。面板同时测试了 0、2、4、8 个 worker 与 batch 32、128。

| 工作负载 | 首次 / 复读样本每秒 | 首次 / 复读像元日每秒 | 首次 / 复读耗时（秒） |
| --- | ---: | ---: | ---: |
| 批量 Point | 2,256 / 16,890 | 2,256 / 16,890 | 3.63 / 0.49 |
| 完整自然年（366 天） | 1,203 / 10,525 | 440,345 / 3,851,991 | 1.28 / 0.15 |
| 固定 365 天 | 1,160 / 10,270 | 423,459 / 3,748,714 | 1.32 / 0.15 |

在同一批年度内抽样的 Point 请求上，直接读取实测为首次 5,597、复读 30,894 样本每秒，先读整年再抽样为 3,877、26,647，默认使用直接读取。根据正式文件的完整自然年实测吞吐，100 万、1,000 万、5,000 万条序列的首次读取外推分别为 13.9 分钟、2.31 小时、11.54 小时，重复读取外推分别为 1.6 分钟、15.8 分钟、1.32 小时。外推沿用本次样本局部性和缓存条件。小面板外推预处理约 7.1 分钟，实际 NFS 分块写入、统计与同步使整次构建耗时 26 分 43 秒。

## Task 2 全球 5 km 环境 Autoencoder

Point Vanilla、Point Physics、Temporal Vanilla 和 Temporal Physics 共用 Task 1 的正式 NC。17 个环境驱动包含已结束年份的 CH₄ 和 CO₂ 浓度，训练与模型选择只使用环境 X。Point 从整年数据中展开有效日期。Temporal 在每个 5 km 像元上运行一次 GRU，用同一投影生成 1、7、30 天及自然年四种 Query，各自重建区间内的所有日期。Physics 模型通过同一 Task 1 接口以 FP32 计算五个逐日目标。

合法成员要求投影及 ERA5 映射有效，至少有一个可用的静态、逐日或已可见的年度驱动。有效像元有 5,037,504 个。seed 42 的采样先完成一轮全空间覆盖，再进入下一轮，跨 epoch 不放回。Research 的 211,575,168 条成员来自 1979–2020 年，每轮按固定 2021–2025 年清单验证并按各模型的目标损失选取 `best.pt`。Full-data 使用全时段 236,762,688 条成员，`auto` 对应 119 轮，末轮 762,688 条，最终导出 `last.pt` 对应的 Encoder。

### 数据检查和归一化

服务器 GPU 基准使用 `hypno.cs.rutgers.edu` 上的 RTX 5000 Ada。CUDA 训练和验收在 GPU 可见的终端中激活 `fm`。默认执行沙箱可能隐藏 GPU 设备。

```bash
conda activate fm
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ae_research=encoding/configs/global_ae_research.yaml
ae_full=encoding/configs/global_ae_full_data.yaml
ae_root=/common/users/rd1281/methane_data/environment/task2_global_ae_v1

python -m encoding.global_ae_data --config "$ae_research" --inspect
python -m encoding.global_ae_data --config "$ae_research" --all-validation
python -m encoding.global_ae_data --config "$ae_full"
```

预处理目录按模式隔离。连续变量统计为训练范围内有效像元日的总体矩。Physics 统计使用各模式固定的 32,768 条训练序列，保存种子、成员摘要及目标有效数。采用 `soil_coverage`、`era5_coverage` 和 `full` 时，固定验证清单分别有 5,037,504、245,724 和 25,187,520 条成员。Query 起点由像元、年份、Query 类型与种子确定。默认目录已备齐两套统计和三份清单，准备命令可按数据身份复用它们。

### 正式训练

```bash
python -m encoding.train_global_ae train --config "$ae_research" --model point_vanilla
python -m encoding.train_global_ae train --config "$ae_research" --model point_physics
python -m encoding.train_global_ae train --config "$ae_research" --model temporal_vanilla
python -m encoding.train_global_ae train --config "$ae_research" --model temporal_physics

python -m encoding.train_global_ae train --config "$ae_full" --model temporal_physics
```

Full-data 命令同样支持四个 `--model` 值，可用 `--epochs` 指定较小预算。两种模式分别写入 `$ae_root/research` 和 `$ae_root/full_data`。`--output-root` 可在准备和训练时共同覆盖。运行目录默认取模型名，使用 `--run-name` 可保留不同实验。

### Temporal Physics Contrastive Learning

两个 CL 分支默认关闭。在 GPU 终端运行根目录脚本即可依次训练 Global CL 和 Global + Local CL。脚本自动激活 `fm`，训练与验证 batch size 分别为 2,048 和 1,024。重新运行同一脚本会从已有的 `last.pt` 继续，日志分别写入 `$ae_root/nohup/`。

```bash
chmod +x run_global_ae_cl.sh
./run_global_ae_cl.sh
```

以下命令可手动运行三组消融，结果写入独立目录。用 `--resume` 恢复时须传入同一组实验参数。也可在 YAML 的 `contrastive.global` 和 `contrastive.local` 下独立配置开关与超参数。

```bash
for ablation in off global global-local; do
  python -m encoding.train_global_ae train --config "$ae_research" --model temporal_physics \
    --contrastive "$ablation" --run-name "temporal_physics_${ablation}_bs2048" \
    --batch-size 2048 --validation-batch-size 1024
done
```

两个分支复用各 Query 的 32D embedding。Global 在跨 0.5° 网格中选 2 个正样本和 32 个负样本，Local 在同格不同像元中按 physics 与大圆距离排名，动态选至多 2 个正样本和 8 个负样本。启用分支的默认 temperature 为 0.1，loss 权重为 0.2。Research 使用包含启用分支的验证总损失选取 `best.pt` 和执行早停。 [采样与指标定义](encoding/README.md#temporal-physics-contrastive-learning)

### 验证规模

以下示例切换至固定的 20,000 条分层 ERA5 验证清单，并设置训练批、验证批、Point micro-batch 和 worker 数量。去掉两条命令中的 `--validation-count` 可使用完整 `era5_coverage`，`--validation-mode full` 选择五年全部成员。

```bash
python -m encoding.global_ae_data --config "$ae_research" --validation-mode era5_coverage --validation-count 20000
python -m encoding.train_global_ae train --config "$ae_research" --model point_physics \
  --run-name point_physics_era5_20k --validation-mode era5_coverage --validation-count 20000 \
  --batch-size 2048 --validation-batch-size 1024 --point-micro-batch 65536 --workers 4
```

### 后台运行与恢复

```bash
mkdir -p "$ae_root/nohup"
ae_log="$ae_root/nohup/research-temporal_physics.log"
nohup python -u -m encoding.train_global_ae train --config "$ae_research" --model temporal_physics \
  > "$ae_log" 2>&1 &
echo $!
tail -f "$ae_log"

# Resume a stopped run using the same experiment options.
nohup python -u -m encoding.train_global_ae train --config "$ae_research" --model temporal_physics \
  --resume >> "$ae_log" 2>&1 &
```

`SIGTERM` 或 `SIGINT` 会在当前更新后保存进度。`--checkpoint-every-steps` 控制周期，默认 100 次更新。恢复点以 `last.pt` 的已完成批次为准。`metrics.jsonl` 记录完整 epoch 的覆盖、损失、各变量有效数、各 Query 的 covariance spectrum 与 effective rank。

### 导出、曲线与复测

```bash
ae_run="$ae_root/research/temporal_physics"
python -m encoding.train_global_ae export --checkpoint "$ae_run/best.pt" --output "$ae_run/encoder_best.pt"
python -m encoding.train_global_ae plot --run-dir "$ae_run" --output "$ae_run/loss_curves.png"

mkdir -p "$ae_root/benchmarks"
python -m encoding.benchmark_global_ae --output "$ae_root/benchmarks/rtx5000_ada_recheck.json"
python -m pytest -q encoding/tests/test_global_environment.py encoding/tests/test_global_ae.py
```

Full-data 导出使用同一命令的 `last.pt`。导出的 Point Encoder 提供 `encode_point(raw)`，Temporal Encoder 提供 `encode_sequence(raw)` 和 `encode_temporal_query(raw, start, end)`。`raw` 来自 Task 1 的 `get_point(s)` 或 `get_sequence(s)`。`start` 和 `end` 是相对输入起点的日偏移，左闭右开。 [Task 2 技术说明与真实 RTX 5000 Ada 基准](encoding/README.md#task-2-全球-5-km-环境-autoencoder)

## Task 3 全球冻结 Encoder 的观测下游实验

FLUXNET 和 Chamber 使用 Task 6C 的完整 temporal split、原标签归一化和原 Raw103D 缓存。命令每次接收一个 Task 2 Frozen Encoder，对两个数据集分别运行 32 维 Embedding 和 135 维 Raw103D + Embedding。冻结 Encoder 用 FP32 eval 生成特征，只有下游 MLP 更新。默认沿用 Task 6C 的 CUDA BF16 训练配置。

```bash
conda activate fm
bash encoding/run_global_ae_downstream.sh \
  --model temporal_physics \
  --encoder /path/to/encoder_best.pt \
  --output-dir /path/to/downstream
```

`--model` 支持 `point_vanilla`、`point_physics`、`temporal_vanilla`、`temporal_physics`。`--seed` 可重复指定，每个 seed 使用对应的 Task 6C 归档 Raw103D 权重。默认 seed 为 42，使用 `baseline/configs/temporal.yaml`。Raw103D 整集指标取自原 `testing.json`，测试分组用同一归档权重评分并在四个 Encoder 间共享。`--config` 可指定其他包含该 seed 已归档 Raw103D 对照的 Task 6C 配置。

点查询优先读取原址像元的 Task 1 NC 记录。缺少该记录时，按原经纬度用 DriverRegistry 读取 SoilGrids、ERA5、粗静态与年度浓度，保留物理值及逐变量 mask。原址像元年的 fallback 输入可由四个 Encoder 共用。Temporal 用从 1 月 1 日到 Query 结束的有效前缀，Point 只编码 Query 内的日期。两个路径都由同一 Frozen Encoder 应用 Task 2 归一化。矩形查询使用相交且映射有效的 NC 像元并做等权池化。

运行目录中的 `results.json` 和 `results.csv` 记录完整测试集指标、有效秩、各 split 样本数、读取路径和耗时。测试集按六个土壤变量全有效、部分缺失和全缺失分别评分，各 split 的训练成员保持 Task 6C 定义。任一正式样本无法生成有效 embedding 时，命令报错退出。

| 测试集 | 土壤六项全有效 | 部分缺失 | 六项全缺失 | 总数 |
| --- | ---: | ---: | ---: | ---: |
| FLUXNET | 5,732 | 1,462 | 788 | 7,982 |
| Chamber | 1,060 | 40 | 176 | 1,276 |

Embedding、MLP checkpoint 和结果保存在指定运行目录。默认共用的 fallback 和 Raw103D 评分缓存位于 `/common/users/rd1281/methane_data/environment/task3_global_ae_downstream_v1/`，可用 `--fallback-cache-dir` 和 `--shared-baseline-dir` 覆盖。正式清单需要的 217 份原址像元年已准备到默认 fallback 目录。相同输入和配置可直接重跑同一命令复用已有产物。用 CPU 做独立短跑时，可另选临时输出和缓存目录，并加上 `--device cpu --precision fp32 --smoke-rows 24 --epochs 2`。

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
python -m encoding.train_environmental_jepa --config encoding/configs/environmental_jepa.yaml --epochs 4
python -m encoding.train_environmental_jepa --plan-global --plan-epochs 4
python -m encoding.train_environmental_jepa --global --epochs 4
```

第一条训练命令使用配置中的示例地点。`--plan-global` 固定 v3 的 64,469 条全球验证 Query 并报告工作量。全球训练默认写入 `encoding/model_save/environmental_jepa_global_v3/`。每轮保存 `epoch_NNN.pt`，按完整验证保存 `best.pt` 和 `encoder_best.pt`，同步保存 `last.pt` 和 `encoder_last.pt`。终端提供训练摘要，详细指标写入 `metrics.jsonl`。 [训练控制、地理配准和真实性能](encoding/README.md)

## Task 4 Global Physics AE 与 MoE Simulation Pretraining

统一输入为 `torch.cat((raw103d, embedding32d), dim=-1)`。Raw103D 沿用观测下游的原生空间聚合、90 天历史和驱动归一化。冻结的 Temporal Physics AE 用 checkpoint 内的统计量，以 FP32 做 5 km 像元的年内因果 GRU 推理和时间、空间等权池化。BF16 MoE 使用四个共享残差专家及两个任务独立的 Router，保留 FP64 Signature 和有符号标签。

| 产品 | Training 年份 | Training 成员／位置 | Validation 年份 | Validation 成员／位置 |
| --- | --- | ---: | --- | ---: |
| TEM Daily | 1979–2010 | 67,026,589 / 60,032 | 2011–2018 | 120,050 / 60,025 |
| TEM Monthly | 1979–2012 | 24,617,088 / 60,336 | 2013–2020 | 60,336 / 60,336 |
| MeMo Monthly | 1990–2005 | 2,279,951 / 11,943 | 2006–2009 | 11,943 / 11,943 |

正式 Training 共 **93,923,628** 条，Validation 固定 **192,329** 条。Daily 使用每个保留位置原先抽取的约 10% 有效日，两个 Monthly 产品保留可映射位置的全部有效 Training 标签。验证保留原先每位置抽取的 2、1、1 条成员。全池种子为 42，每轮 200 万条，规划 47 轮及 45,882 次 optimizer 更新（batch 2048），末轮有 1,923,628 条。 [正式统计](moe/runs/simulation-nc-covered-v1/statistics.json)

独立投影及原始 SoilGrids 掩膜复核确认 3,292,504 条 Training、6,437 条 Validation 缺少 5 km NC 映射。正式清单排除这些矩形位置，沿用其余成员的时段、标签和原始顺序。完整清单和逐条排除记录均保留。 [MoE Simulation 数据、审计与启动](moe/README.md#simulation-固定划分与覆盖)

矩形 Raw103D 从 `/common/users/rd1281/methane_data/environment/` 下的 `environment_05deg_v1` 和 `environment_1deg_v1` 按需读取。预处理保存 1979–2025 年每天的原生网格空间均值、静态场和年度气体表。RawDrivers 仍在线计算当前和两个历史窗口的均值与标准差。Temporal Physics AE 继续读取原 5 km NC。 [矩形环境产品定义](moe/README.md#预聚合环境产品)

```bash
conda activate fm
./run_simulation.sh environment --workers 6
./run_simulation.sh environment --verify
./run_simulation.sh prepare
./run_simulation.sh coverage
mkdir -p log
nohup ./run_simulation.sh train > log/moe-simulation.log 2>&1 &
```

中断后恢复同一运行目录。

```bash
nohup ./run_simulation.sh resume >> log/moe-simulation.log 2>&1 &
```

FLUXNET、Chamber 的历史划分及观测特征缓存继续用于对照。MoE 微调通过 `--checkpoint` 继承模型和 Training 标签尺度，独立观测试验使用 `--from-scratch`。Raw-only、Random、JEPA 和其他 AE 保留供消融。历史 Simulation 全量和空间采样清单可用于追查已完成的实验。

固定 K=4 的 Simulation 实验已完成 47 轮，完整 Validation 选出第 46 轮。FLUXNET + Chamber 正式微调继承该 `best.pt`，启用四候选 Expert Growth，最多 100 轮，完整 Validation 的早停 patience 为 5。Testing 在训练结束后读取选出的 `best.pt`。 [正式微调命令与阈值](moe/README.md#fluxnet--chamber-正式微调)

后续 Growing Simulation 使用独立配置和运行目录。固定 Training、Validation 探针用于四候选比较，主训练沿用原无放回采样和每轮完整 Validation。 [Growing Simulation 配置和命令](moe/README.md#growing-simulation-正式配置)

## Task 5 Observation 续训、Raw103D 缓存与独立对照

Observation 默认从 FP32 缓存读取 Raw103D，并在 GPU 上按配置在线计算冻结的 Environmental Embedding。缓存包含 Train、Validation、Testing 的 45,742 个唯一 Query，三组原有 46,754 条监督记录各自保留标签及权重。更换冻结 Encoder 可继续使用同一 Raw103D 缓存。MoE checkpoint 另行校验完整 Feature Provider 和冻结 Encoder。

Observation 续训核对确定的 epoch 排列与已提交批次。Growth Probe 在相同预算内按站点分层，两个配对胜率分别使用整体和目标任务最优的 Fixed-K 对照。新的 MoE checkpoint 按固定 Anchors 刷新专家响应。正式 Observation 的两份修正指纹单独保存。 [复现口径与命令](moe/README.md#observation-raw103d-缓存与无预训练对照)

Without Simulation Pretraining 对照使用随机初始化的 K=4 MoE。推荐用正式 Simulation Training 清单中的归一化统计控制标签尺度，配置和输出目录见启动示例。 [独立对照](moe/README.md#without-simulation-pretraining)

[仅专家的观测 MoE](moe/README.md#仅专家的观测-moe) 关闭共享预测器，四个初始专家各用 `135 → 32 → GELU → 2` 直接预测归一化通量。它沿用无预训练对照的标签尺度、冻结 Encoder、观测划分与四候选 Growth。旧配置和 checkpoint 默认启用共享预测器。

观测 MoE 可用 `training.finetune.growth.proposal_screening: false` 关闭候选结构初筛。仅关闭初筛时，平台期触发后仍按难例选择任务和父专家，四个候选用完整 Training Probe 训练，沿用原验证接纳条件。默认继续筛选，详见 [Expert Growth](moe/README.md)。

将 `training.finetune.growth.parent_selection` 设为 `all` 可在同一轮逐一尝试分裂所有父专家，共用三个固定专家数对照。只接纳符合原条件且联合验证探针 MSE 最低的一个候选。默认 `nearest` 保留原选择方式。

候选训练还支持在目标任务的固定难例上优化完整 MoE 的预测误差、独立积累子专家 Signature，以及要求联合验证探针 MSE 严格优于 Live。分裂候选只更新新专家及其 Router 分支。三个选项默认关闭，见 [MoE 配置](moe/README.md)。

## Task 6B 时序基线

历史 Task 6B 实验曾按五个产品分别训练。四个固定特征实验只更新 `Input → Linear(32) → GELU → Linear(1)` 的回归头。端到端实验同一步更新空间 Cross Attention、GRU、时间读出和回归头。Encoder 沿用 Task 6A 的逐日原生空间读入、4 个注意力头、单层单向 GRU、独立初始状态和 90 天历史。当前 Query 内的状态读出 64 维向量。1979 年开头沿用已有 ERA5 可见范围。

| 实验参数 | 输入 | 可训练／总参数 |
|---|---|---:|
| `raw` | 103 维原生驱动统计 | 3,361 / 3,361 |
| `random` | 一次初始化后保存并冻结的 64 维 Encoder | 2,113 / 94,145 |
| `jepa` | 历史 JEPA 第 2 轮的冻结 Online Encoder | 2,113 / 94,145 |
| `end_to_end` | 随机初始化、与头联合训练的 64 维 Encoder | 94,145 / 94,145 |
| `autoencoder` | 独立环境重建训练后导出的冻结 64 维 Encoder | 2,113 / 94,145 |

历史 JEPA 权重的原训练几何早于 Task 6A。已知的第 2 轮权重通过 SHA-256、架构、驱动顺序、尺度及采样定义核验，通过已记录的粗静态格心偏移在统一的 v3 输入上执行。其他未识别的输入定义变化会拒绝加载。历史权重的 Global Validation Loss 为 0.329796。该组测量历史权重在修正输入上的迁移表现。

### Raw 特征

连续列使用环境配置中已固定的单位尺度。各日先在有效原生像元上等权平均，再在指定时段计算日均序列的均值与总体标准差。类别列表示原生类别 ID 的像元比例。年度列分别取窗口中首次、末次可见的已完成年度记录。全窗口只有一个合法记录时两列取同值。缺测的连续统计或类别组填标准化零值。

| 零起始列 | 含义 |
|---|---|
| 0–29 | TAIR、VAPR、PREC、SOLR、SM 各 6 列，依次为 Query 内、前 1–7 天、前 8–90 天的均值和标准差 |
| 30–36 | Bd、Clay、Ph、SOC、Sand、Silt、clelev 各自的原生像元均值 |
| 37–40、41–76、77–89 | climatetype 的 4 类、cltveg 的 36 类及 vegetation_type_11 的 13 类，均从类 ID 0 顺序排列 |
| 90–93 | CH₄ 的首次和末次可见记录，CO₂ 的首次和末次可见记录 |
| 94–102 | 球面坐标 x/y/z、季节 sin/cos、缩放后的年份、时间支持、纬向宽度、经向宽度 |

### Query-conditioned Autoencoder

每条环境 Query 产生 `Z [B,64]`。Decoder 以 ragged 方式接收 `[N,8]` 相对坐标、时间、原生分辨率和 Query 支持，加上 `[N]` 的变量 ID、来源 ID、所属 Query 索引。共享 MLP 使用 16 维变量嵌入、8 维来源嵌入和 32 维 metadata 投影。输出连续值 `[N]` 和类别变量各自的 logits `[N_j,C_j]`。真实值只进入目标与损失。所有类别、原生像元和时段按有效 mask 处理。

固定训练环境样本估计连续目标的均值和标准差。每个原生静态像元在当前 Query 的同一变量目标中最多出现一次。年度每个可见独立记录重建一次。动态目标按当前、前 1–7、8–30、31–60、61–90 天分层。变化项比较同一原生像元、同一变量在相距 1–7 天或 31–90 天的标准化差分。组内先算每变量 MSE 或分类交叉熵，再等权平均。总损失为 `static + annual + dynamic + 0.25 × change`。每轮用相同的完整全球验证 Query 和固定目标，记录 Normal、Zero、全局固定打乱的 Z 和独立训练的 Metadata-only Decoder。日志包含分变量物理 RMSE 或 Accuracy/CE、支持和时间层指标、latent 协方差谱及天气扰动。

正式训练复用 v3 全球计划和固定验证清单的 64,469 条 Query。沿用原计划对未来日期的入选约束来保持成员，训练只读取当前及历史窗口。历史 TEM Daily 的 10% 空间采样用于该版下游回归。

```bash
conda activate fm
python -m encoding.train_environmental_autoencoder --epochs 4
# Resume the same run and extend the total budget if needed.
python -m encoding.train_environmental_autoencoder --resume --epochs 8
```

默认目录为 `encoding/runs/environmental_autoencoder_v1/seed-42`。每轮、best 和 last 都有独立 checkpoint 及对应 Encoder 导出。正式下游的 Autoencoder 组读取 `encoder_best.pt`。

### 固定数据、拟合和测试

```bash
product=chamber
experiment=raw
python -m baseline.train cache --experiment "$experiment" --product "$product" --split fit
python -m baseline.train train --experiment "$experiment" --product "$product"
python -m baseline.train cache --experiment "$experiment" --product "$product" --split testing
python -m baseline.train test --experiment "$experiment" --product "$product"
```

观测训练读取已归档的 `baseline/runs/manifests-v1`。可选产品为 `fluxnet`、`chamber`，可选模型包括 `raw`、`random`、`jepa`、`autoencoder` 和 `end_to_end`。训练和随机 Encoder 分别用 `--training-seed`、`--encoder-seed` 指定种子。`train --resume` 恢复当前实验的 last，`test` 读取 Validation 选出的 best。`summarize --training-seeds 42 43` 汇总种子。下表保留历史 Simulation 和观测成员及各自的 Testing 定义。

| 产品 | Training | Validation | Testing |
|---|---:|---:|---:|
| TEM Daily | 69,422,600（1979–2010） | 8,671,796（2011–2014） | 8,678,166（2015–2018） |
| TEM Monthly | 25,493,064（1979–2012） | 2,999,184（2013–2016） | 2,999,184（2017–2020） |
| MeMo Monthly | 2,279,951（1990–2005） | 284,155（2006–2007） | 283,947（2008–2009） |
| FLUXNET | 23,954 | 7,982 | 7,982 |
| Chamber | 4,313 | 1,247 | 1,276 |

TEM Daily 的 62,177 个候选来自 Training 年份的合法原生标签。空间 seed 42 均匀无放回选中 6,218 格，三个角色的实际覆盖格集合一致。月产品保留全量位图成员，观测继承 v3 站内角色与重复规则。各产品的五种模型共用该产品最终 Training 的总体均值及标准差，训练在归一化空间计算等权 MSE。测试将误差转换为 mg CH₄ m⁻² day⁻¹，并从完整预测残差计算 RMSE、MAE、Bias 和 R²。冻结特征默认 FP32 推理、FP16 缓存，保留原 Encoder 尺度。端到端路径直接用本步 Encoder 输出。历史环境训练可能覆盖回归留出年份，旧审查也探索了少量模拟留出年份。实验解释为回顾估计。

### Task 6C Raw Feature Embedding Ablation

两个模型只读同一个已有的 103 维 Raw Feature Cache，沿用 Temporal Manifest、Training 标签归一化和全量 Validation 选型。`raw_autoencoder` 先在同一产品的完整 Training 输入上学习 `103 → 128 → 64 → 128 → 103`，再冻结 Validation 选中的 Linear Encoder 输出，用 `64 → 32 → 1` 回归甲烷。重建沿用缓存固定尺度，分别计算逐日气象、静态连续、类别、年度气体和 Query 元数据的 MSE，再对五组等权平均。`raw_deep_mlp` 使用 `103 → 128 → 64 → 32 → 1` 直接以甲烷 MSE 联合训练。两者隐藏层使用 GELU。

```bash
conda activate fm
product=fluxnet  # chamber, memo_uptake, tem_uptake, or tem_emission
python -m baseline.train pretrain-raw --product "$product"
for experiment in raw_autoencoder raw_deep_mlp; do
  python -m baseline.train train --experiment "$experiment" --product "$product"
  python -m baseline.train test --experiment "$experiment" --product "$product"
done
```

命令需要相应产品的完整已有 Raw 缓存。重建只读取 Training 和 Validation 的缓存，默认 FP32、最多 100 轮、耐心值 10，可用 `pretrain-raw --epochs` 调整预算。预训练结果位于 `baseline/runs/temporal-v1/raw_autoencoder/<product>/reconstruction/seed-42/`，其中 `best.pt` 保存选中的 Encoder，`reconstruction.json` 保存完整 Validation 的各组误差、Effective Rank 和 64 个协方差特征值。甲烷训练沿用原固定特征配置的 100 轮上限、耐心值 5 和 seed 42，保存每轮 `metrics.jsonl`、`best.pt` 及 `testing.json`。后者含原单位指标、参数数目、Training 与 Validation 耗时。

### Physics-guided Environmental Embedding Ablation

`raw_physics.enabled` 或 `pretrain-raw --physics` 在 Raw AE 的 64 维 Encoder 后接一个 `Linear(64, 5)`。五个 target 分别为孔隙度、充气孔隙度、WFPS、粗孔隙因子和气体扩散因子。粗孔隙因子采用 TEM C3，扩散因子采用 MeMo 13–16 的土壤项，五项均为无量纲物理 proxy。[TEM](https://doi.org/10.1029/2004GB002239) · [MeMo](https://doi.org/10.5194/gmd-11-2009-2018)。

先在 Raw103D 的 Query 空间支持和 current 窗口内聚合 SoilGrids 0–5 cm 的 BD、Clay、Sand、Silt 和 ERA5 0–7 cm 的 SM，再用聚合后的值求 proxy。非线性 target 因此使用聚合驱动近似。Gather 提供独立有效性并逐值核对 Raw103D 反标准化。计算优先用反标准化值，缓存量化跨越物理有效性边界时采用 Gather 聚合值。默认截断 `[-0.001, 0)` 内的 SM，低于阈值或超过孔隙度时只屏蔽依赖水气分布的 target。`audit-physics` 输出逐项统计、异常计数、反标准化误差与干燥、湿润和近饱和示例。

标准化只使用预训练 Training 各 target 的有效值。预训练按每项有效元素取 MSE，再对有观测的 target 等权平均。重建和物理损失各占 0.5，无有效 target 的 batch 使用完整重建损失。完整 Validation 上的加权损失选出 `best.pt` 并导出冻结 Encoder，`last.pt` 保留完整模型和优化器。`metrics.jsonl` 记录两个损失、加权损失和定期采样的 Encoder 梯度范数。预训练只需要环境输入和固定成员标识。

六组下游共用 Task 6C 的 MLP、完整 Temporal Manifest、seed 42 和 Validation MSE 选型。`raw_plus_physics` 用对应 Training 均值填充缺失 target，标准化后填充值为 0。两组 embedding-only 各 64 维，和 Raw103D 拼接后为 167 维，直接拼接 Physics5D 为 108 维。

复跑时从 `baseline/configs/temporal.yaml` 复制运行配置，将 `output_dir` 设为新目录并设 `reuse_existing_raw_cache: true`。本轮使用的配置和产物在 `baseline/runs/physics-ablation-v1/`。

```bash
config=/tmp/physics-ablation.yaml
for product in fluxnet chamber; do
  python -m baseline.train --config "$config" audit-physics --product "$product" --split all
  python -m baseline.train --config "$config" pretrain-raw --product "$product" --no-physics
  python -m baseline.train --config "$config" pretrain-raw --product "$product" --physics
  for experiment in raw raw_autoencoder raw_plus_autoencoder raw_plus_physics physics_autoencoder raw_plus_physics_autoencoder; do
    python -m baseline.train --config "$config" train --experiment "$experiment" --product "$product"
    python -m baseline.train --config "$config" test --experiment "$experiment" --product "$product"
  done
done
```

### 短跑和性能基准

```bash
python -m encoding.train_environmental_autoencoder --config encoding/configs/environmental_autoencoder_smoke.yaml
python -m baseline.train --config baseline/configs/temporal_smoke.yaml train --experiment end_to_end --product tem_emission
benchmark_dir=$(mktemp -d /tmp/methane-benchmark.XXXXXX)
python -m baseline.benchmark --output "$benchmark_dir" autoencoder --reader-workers 0 4 8
python -m baseline.benchmark --output "$benchmark_dir" temporal --products tem_emission \
  --experiments raw random jepa autoencoder end_to_end \
  --autoencoder-export encoding/runs/environmental_autoencoder_smoke_v1/seed-42/encoder_best.pt
python -m pytest -q encoding/tests moe/tests baseline/tests
```

短跑和基准使用独立输出及真实数据面板。基准分别测量固定特征写入、读入和 GPU 计算，保存吞吐、优化步数、显存以及按正式成员数外推的耗时和磁盘预算。正式配置位于 [baseline/configs/temporal.yaml](baseline/configs/temporal.yaml) 和 [encoding/configs/environmental_autoencoder.yaml](encoding/configs/environmental_autoencoder.yaml)。

RTX 5000 Ada 实测使用以下起跑配置。固定特征训练的 reader 基准选用 0 个 worker，验证和测试均为 2,048。端到端训练使用 4 个 worker。固定特征共同比较不同批次的吞吐和相同短程样本预算下的优化更新数，观测用较小批量保留每轮更新数。

| 产品 | 固定特征 Training | 端到端 Training | 端到端 Validation／Testing |
|---|---:|---:|---:|
| TEM Daily | 512 | 512 | 256 |
| TEM Monthly | 1,024 | 256 | 256 |
| MeMo | 1,024 | 128 | 256 |
| FLUXNET | 512 | 128 | 256 |
| Chamber | 256 | 32 | 128 |

8 个 reader 的全球 Autoencoder 面板测得 Training 约 97、含四类对照的 Validation 约 101 Query/s。四轮真实计划共 254,123 个训练 Query 和 257,876 个验证 Query，短面板外推训练加验证约 1.44 小时。基准数据、每组预测耗时和磁盘预算见 [RTX 5000 Ada 性能记录](baseline/runs/performance-v1/rtx5000ada-task6b.json)。这些是本地短面板估计，正式工作量取决于实际 NFS 读入与空间局部性。

## 历史 Task 2B / 3：输入独立的 MoE 与专家增长

首轮默认 Raw 103 维，完整定义在上方 Raw 特征表。`moe.model.ContinualMethaneMoE` 仍使用 `b_q(X)+Σ_k π_qk(X)r_qk(X)`、共享残差专家、Emission/Uptake 独立 Dense Router、K=4、有符号输出与归一化 MSE。Signature 的责任度加权均值、M2、权重保持 FP64；原逐维平均距离仍是默认，另可按 Dynamic、Continuous Static、Categorical Static、Annual、Query Metadata 五组等权距离。特征提供器、列定义、归一化、维度及哈希均进入 checkpoint，跨不兼容 Provider 禁止恢复。已有 JEPA 与 Baseline 权重保持独立。

观测阶段的 Growth 使用固定 Training Probe 监测 plateau。`fixed`、`monitor`、`evaluate` 可用于微调及 continual。`evaluate` 比较 Router-only、Fixed-K Expert+Router、普通 Fixed-K Continued、Growing-K 四个同预算候选。Fixed-K Continued 使用 Live optimizer 动量的独立副本。接纳要求验证配对效应量、样本支持、复杂度惩罚和历史 manifest 的逐任务、逐产品指标。Replay 与蒸馏默认关闭。当前 plateau、效应量、复杂度及遗忘阈值尚未定标。 `model.analyze` 返回分任务专家 ID、权重、熵、物理单位 base/residual/贡献、Signature、anchors、fingerprint 与 Growth history。

同成员正式入口使用 [moe.compare](moe/compare.py)，独立产品的五类模型都读取同一 baseline Temporal Manifest；`--product` 可选 `fluxnet`、`chamber`、`memo_uptake`、`tem_uptake`、`tem_emission`。TEM 两产品需先建立对应 Raw Cache。跨产品 MoE 应单独报告，不能与单产品 baseline 的不同监督预算混作公平对照。以下两条是 Fixed-K 和 Growing-K 的可执行正式命令，后一条当前只监测；要评估新专家，先在独立配置中定标阈值，再添加 `--moe-config <校准配置> --growth-mode evaluate`。

```bash
python -m moe.compare --model fixed_k_moe --comparison-scope independent_product \
  --product chamber --stage finetune --epochs 100 --batch-size 512 \
  --output-dir moe/runs/task3/chamber-fixed --execute
python -m moe.compare --model growing_k_moe --comparison-scope independent_product \
  --product chamber --stage finetune --epochs 100 --batch-size 512 \
  --output-dir moe/runs/task3/chamber-growing --execute
python -m moe.compare --model fixed_k_moe --comparison-scope independent_product \
  --product chamber --stage finetune --epochs 100 --batch-size 512 \
  --output-dir moe/runs/task3/chamber-fixed --test
```

将 `--model` 换成 `raw_mlp`、`raw_deep_mlp`、`parameter_matched_mlp`，为每组指定独立 `--output-dir`，即可按相同训练预算执行三组 Dense 对照。独立 MoE Testing 可运行 `python -m moe.evaluate --config <feature-config> --checkpoint <run>/best.pt`，使用该 checkpoint 对应的 Provider 配置。Simulation 统一使用本页 Task 4 的入口。

真实 Chamber Raw Cache 的 CPU FP32 一轮短跑：五组均为 Training 4,313、Validation 1,247、Testing 1,276、9 次更新，seed 42、batch 512、AdamW `3e-4`、任务和来源 Loss 权重 1.0。

| 模型 | 参数 | Validation 归一化 MSE | Testing 归一化 MSE |
| --- | ---: | ---: | ---: |
| Raw MLP | 3,361 | 0.806091 | 0.715857 |
| Raw Deep MLP | 23,681 | 0.861039 | 0.777454 |
| Parameter-matched Dense MLP | 109,279 | 0.791779 | 0.690021 |
| Fixed-K MoE | 109,322 | 0.804578 | 0.717811 |
| Growing-K monitor-only | 109,322 | 0.804578 | 0.717811 |

Growing-K 未触发增长，K 仍为 4。另在 Conda `fm`、RTX 5000 Ada 上完成同一 Chamber Cache 的 Fixed-K/Growing-K BF16 短跑与完整 Testing：两者 Validation MSE 均为 **0.804669**，Testing MSE 均为 **0.717904**，各 9 次更新。真实 Cache 的 GPU batch 512/1,024/2,048/4,096 吞吐、CPU 基准及 103 维 Signature 尺度见 [MoE 详细记录](moe/README.md#本轮真实短跑与性能)。这些短跑不足以判断 MoE 或增长的科研有效性。

本轮新增 [moe/growth_run.py](moe/growth_run.py)、[moe/compare.py](moe/compare.py)、[moe/evaluate.py](moe/evaluate.py)、[moe/tests/test_feature_analysis.py](moe/tests/test_feature_analysis.py)、[moe/tests/test_growth_run.py](moe/tests/test_growth_run.py)；修改 [moe/model.py](moe/model.py)、[moe/growth.py](moe/growth.py)、[moe/checkpoint.py](moe/checkpoint.py)、[moe/encoder.py](moe/encoder.py)、[moe/data.py](moe/data.py)、[moe/cache.py](moe/cache.py)、[moe/splits.py](moe/splits.py)、[moe/training.py](moe/training.py)、[moe/configs/moe.yaml](moe/configs/moe.yaml)、[baseline/train.py](baseline/train.py)、[baseline/raw_ablation.py](baseline/raw_ablation.py)、[baseline/benchmark.py](baseline/benchmark.py)、[baseline/configs/temporal.yaml](baseline/configs/temporal.yaml) 及相关原有测试。GPU 可见的 `fm` 环境执行 `encoding/tests moe/tests baseline/tests` 共 **119 passed**；完整测试命令见 [MoE 测试](moe/README.md#测试)。

## Task 4 专家可视化、归因与增长诊断

`python -m moe.analysis` 使用已有 Fixed-K 或 Growing-K checkpoint 运行推理、地图、Signature、Reference Anchor、Fingerprint、环境驱动敏感性、Validation Ablation 和 Growth History。输入默认沿用 Raw Feature Provider，支持冻结 Encoder。空间结果按纬带写 NetCDF，逐窗口推理后按实际日数聚合。任务的物理预测为共享 base `μ_q + σ_q b_q` 加上各专家贡献 `σ_q π_qk r_qk`。[分析命令、定义和输出说明](moe/README.md#task-4-专家分析)

在 Conda `fm` 与 RTX 5000 Ada 上，以真实 Chamber Raw Cache 验证了同预算四候选、Growth 接纳与拒绝、K=5 继续训练和中途恢复。两条路径使用独立验收配置，正式增长门槛、复杂度惩罚与最小效应量待定标。GPU 完整回归共 **134 passed**。[真实 Growth 验收](moe/README.md#真实-chamber-growth-验收)

真实 0.5° 小面板、Chamber Signature、Fingerprint、Ablation 及 Growth History 样例保存在 `moe/runs/task4-example`。[主导专家地图](moe/runs/task4-example/maps/uptake_dominant.png) · [Fingerprint](moe/runs/task4-example/fingerprint/fingerprints.npz) · [Ablation](moe/runs/task4-example/ablation/expert_ablation.csv) · [Growth History](moe/runs/task4-example/history-accepted/growth_history.json)

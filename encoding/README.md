# Environmental JEPA

Spatio-Temporal Recurrent JEPA 学习可用于点、区域、日和多日 Query 的 Environmental Embedding。默认空间表示、GRU hidden state 和最终表示均为 64 维，注意力头数为 4，GRU 为单层单向。模型维度、层数、方向和历史长度在 [配置](configs/environmental_jepa.yaml) 中定义。

## 原生空间编码

[QuerySpec](specs.py) 的 `delta_lat` 和 `delta_lon` 是矩形完整宽度，单位为度，每轴最多 2°。两轴为零时，按点所属像元读取各来源。矩形选取与 Query 有正面积相交的原生像元。NetCDF 优先用文件内 bounds，缺省时由格心推导。经度回绕，纬度裁至两极。历史 checkpoint 可用 `spatial_selection: centers` 重放原始选择。

[数据源](sources.py) 读取原生 0.25° ERA5 的 TAIR、VAPR、PREC、SOLR、SM，0.5° 地形和类别，及 5 km SoilGrids 的 6 个变量。SoilGrids 保留 Interrupted Goode Homolosine 像元，查询跨投影分瓣时按原生行列号去重。全球 CH₄、CO₂ 浓度在每日 UTC 日界使用最近完整年份，沿用以公历年结束近似数据可用日期的约定。静态、年度、日变量共享一个空间编码器和各自的变量 mask、来源标签及原生空间支持。

[空间编码](model.py) 的 Q 使用该日的坐标、日期和空间支持。K/V 使用原生像元中心、宽度、真实相对空间偏移、年份及变量值。固定中心、支持和日期时，eval 模式的 Daily Spatial Embedding 可在不同 Query 间复用。输入以原生行和按日索引表示，分别为 `[K, 17]` 和 `[U, N_max]`，其中 `U` 是一个分支在当前 batch 的唯一空间日期数。空间注意力得到 `[U, 64]`，随后按各样本窗口组装为 `[B, T, 64]`。

## 时间窗口与缺失

UTC 区间左闭右开。90 天历史从 Query 起点向前计算。日查询进入 91 个日步，公历 7 月查询进入 121 个日步。28、29、30 天的月份分别进入 118、119、120 步。跨月、跨年 Query 使用实际日期推进。每个滑动窗口以零状态初始化 GRU，默认得到 `[B, T, 64]`。

训练与推理读取截至 Query 结束日界的动态数据。数据起始附近截断至 `sampling.daily_start`，batch 记录 `history_lengths`、`observed_history_days`、`daily_dynamic_mask` 和独立的序列长度与 padding。缺失变量由变量 mask 排除。全日缺失动态环境时，保留这个公历日，用可用的慢变量和可学习的缺失向量进入 GRU。年度数据和动态数据都缺失时，仍有日期和位置条件。缺少所需的 ERA5 年文件会报告路径。变长序列通过 PyTorch packed GRU 计算。

Temporal Readout 用 Query 起点、持续时间和空间支持构造 Q，使用各日的相对位置、季节、年份及 hidden state 构造 K，从当前 Query 区间内的 hidden states 取得 V。注意力输出乘以 Query 门控 `1 + tanh(q)`，再归一化并投影为 `[B, 64]`。门控让单日权重为 1 时也能感知 Query 元数据。历史通过当前 hidden state 影响结果。默认单向 GRU 支持逐日时间因果性。显式双向配置仅适用于回顾估计，反向状态也限制在各样本的 Query 结束日界内。

## 自监督目标

Context 使用 90 天历史加 1 天或 30 天当前 Query。设 Context 结束日界为 `e`，两个 Future Target 分别是 `[e, e+1d)` 和 `[e, e+30d)`。当前配置只把 ERA5 的动态变量交给 EMA Target Encoder。两个 Target 共享重叠日期的空间计算，各自从零初始化 GRU。Online 与 EMA 分支各自计算空间表示。

现有 [MLP Predictor](jepa.py) 将未来 Query 的 9 个坐标及时间特征投影到 64 维，经 LayerNorm 后与 Context 拼接。预测网络的两层线性映射为 `128 → 64 → 64`，中间为 GELU。每个 Target 在 FP32 计算 latent MSE，通过 `jepa.target_weights` 归一化加权，初始为等权。Context 继续使用已有 batch 标准差惩罚。EMA Target 始终 eval，成功的 optimizer update 后按 `θ_ema ← m θ_ema + (1 − m) θ_online` 更新。默认 `m = 0.996`。

## 本地训练和推理

从项目根目录运行。配置默认用 CUDA BF16 跑示例地点。CPU 验收可设置 `training.device: cpu` 与 `mixed_precision: fp32`。注意力使用 AMP，GRU 和目标损失保持 FP32。

```bash
conda activate fm
python -m encoding.train_environmental_jepa --config encoding/configs/environmental_jepa.yaml
python -m encoding.train_environmental_jepa --resume encoding/model_save/environmental_jepa/last.pt
```

`last.pt` 保存 Online、EMA、Predictor、optimizer、scaler、批次游标和 PyTorch RNG。使用 `--max-steps` 限制累计成功更新数。日志记录各预测窗口损失、实际 token、Daily Spatial Encoding 和 GRU 数量。可按 optimizer steps 配置日志、验证和保存。导出的 `encoder.pt` 记录模型架构、维度、驱动表和采样设置。

```python
import torch
from encoding import EnvironmentalCollator, MultiResolutionGatherer, QuerySpec, build_data_sources, load_encoder

path = "encoding/model_save/environmental_jepa/encoder.pt"
encoder = load_encoder(path)
sampling = torch.load(path, weights_only=True)["sampling"]
registry = encoder.registry
gatherer = MultiResolutionGatherer(registry, build_data_sources(registry, sampling), sampling)
query = QuerySpec(40.5, -93.5, "2020-02-01", "2020-03-01", 0.5, 0.5)
try:
    batch = EnvironmentalCollator(registry).collate_contexts([gatherer.gather_sequence(query)])
    with torch.inference_mode():
        embedding = encoder(batch)
finally:
    gatherer.close()
```

原版 `EnvironmentalEncoder` 和旧导出保持可读。已有权重位于 `encoding/model_save/soil_5km_trial_4/encoder.pt`，原训练设置随同目录 `last.pt` 保存。原版一次注意力聚合时间窗内全部 native tokens，再输出 128 维。复现时使用 `gather` 和旧 checkpoint 配置。本项目的配对基准也可让该 baseline 读取与新模型相同的日期和空间支持。

## 全球计划

[全球采样](sampling.py) 用 1° 粗格及其 16 个 0.25° 子格组织采样。默认以 `clelev.nc` 的有效陆地覆盖、6 个 SoilGrids 原生文件 mask 的交集及 5 个 ERA5 驱动在四个训练期参考日的有效性筛选。对子格内部检查多个探测点，抽样点再次通过相同的原生 mask 检查。沿海窄有效区域可回退到有效探测位置，计划记录其频次。4 个采样轮次覆盖所有具有 16 个有效子格的粗格；部分有效粗格在一轮打乱顺序的末次只取剩余子格。

默认约 15% 中心从本地真实 TEM、MeMo、ERA5 网格中心中选择。空间支持独立分配为 Point、0.05°、0.25°、0.5°、1°。Batch 按空间支持、Context 长度、邻近区域和时间块组织。各组从分层打乱的年月池取日期，支持每个中心从同一块抽取相邻的合法窗口。每个独立窗口均重置 GRU。静态、年度、原生索引和连续日数据以有限的 CPU 缓存复用。相同权重分支在当前 batch 复用相同中心的 Daily Spatial Embedding。训练每次更新重新计算它们。

默认 Training 的动态环境覆盖 `[1980-01-01, 2021-01-01)`，Validation 为 `[2021-01-01, 2026-01-01)`。History、Context、Target 整体都绑定各自的动态时间分区。验证可共享训练地理区域和静态变量。计划统计下游 observation Testing 的 ERA5 格点日期交集及 simulation Validation 年份覆盖。下游使用真实无标签环境预训练覆盖，属于回顾估计。

正式 `validation_queries_v2.json` 固定 **64,662 条 Query**，覆盖全部 **16,782 个有效粗格**及其 64,662 个有效子格。1,142 个粗格的有效子格少于配额 4，清单保留实际可用位置。采样 provenance 记录输入指纹、时区边界、种子、空间支持、对齐方式和两项 Target。验证的独立种子与抽样历史固定在 `global_validation`。调整训练种子、模型结构、模型维度、batch 或 worker 可复用这些 Query identities。617 条旧清单使用旧文件名，指定为正式清单会触发版本校验。

默认 `scope: full` 使用全部固定 Query。根据连续时间轴，30、90、180、365 天历史分别支持 64,662、64,662、61,269、54,082 条。比较不同历史的消融实验时统一使用 `scope: common`，由同一份清单明确选择 54,082 条共同 Query。正式评估另报告实际有效与缺失样本数。清单列出的历史长度是时间轴上的连续可用性，各网格变量缺失仍按原规则处理。

正式验证每个完整 epoch 执行一次。两个 Target 的 MSE 先在样本层面计算，再按有效样本总数汇总。总 Loss 用覆盖整个验证集合的 latent 方差计算原有方差惩罚。日志提供 Context 长度、空间支持、两者组合、年份、季节和地理区域分项及各自样本数，另提供组合等权平均和固定真实天气诊断。全球 `best.pt` 按完整验证 Loss 选择。`validate_every_steps` 与 `probe_queries` 启用固定身份的步间 `validation_probe`。验证用自己的 inference batch size、worker 与预取配置。

```bash
python -m encoding.train_environmental_jepa --plan-global --plan-epochs 4
python -m encoding.train_environmental_jepa --global --max-steps 40 --output-dir /tmp/methane-jepa-pilot
python -m encoding.train_environmental_jepa --global --resume /tmp/methane-jepa-pilot/last.pt --max-steps 80
```

`--plan-global` 只准备固定验证清单并输出计划工作量。获得正式训练批准后，可运行 `python -m encoding.train_environmental_jepa --global`。默认 20 个 epoch 是规划预算。初始试验可将 `global_training.epochs` 设为 4，以完成子格覆盖并估计下一阶段预算。

## 基准与诊断

```bash
python -m encoding.benchmark --device cuda --checkpoint <run_dir>/last.pt --queries 24 --batch-size 8 --train-batches 4
```

更换为 `--device cpu` 可测 CPU。基准在相同原生窗口比较旧版、新版独立编码、同批空间日期复用，用真实 TEM 日和 MeMo 月样本写入临时分片缓存。报告原始读取、注意力、GRU、Readout、落盘、吞吐、进程 RSS 及 CUDA 指标。诊断使用真实环境序列，报告同站跨日与站间方差、替换当天或历史天气、置换事件顺序，以及固定 EMA 目标的 Static-only、Calendar-only 和完整输入损失。受控诊断显示表示的依赖关系，小规模训练结果需结合正式留出评估解释。

Task 5C 的 CUDA 基准按相同 Query 工作量比较各配置，从一个已产生的短训 checkpoint 加载网络。首次读取指进程内 reader cache 新建，系统页缓存由宿主管理。热跑使用同一 loader 和顺序重放。worker RSS 求和含共享映射。

```bash
PILOT=/tmp/methane-jepa-pilot
python -m encoding.train_environmental_jepa --max-steps 16 --output-dir "$PILOT"
python -m encoding.performance training --checkpoint "$PILOT/last.pt"
python -m encoding.performance training-workers --checkpoint "$PILOT/last.pt" --panel-multiple 2 --loader-tuning
python -m encoding.performance validation --checkpoint "$PILOT/last.pt" --factors 4 8 16 32 --sweep-workers 4
python -m encoding.performance validation-workers --checkpoint "$PILOT/last.pt" --worker-factor 16 --workers 0 2 4 8
python -m encoding.performance validation-workers --checkpoint "$PILOT/last.pt" \
  --worker-factor 8 --workers 8 --panel-multiple 2 --no-persistent-workers --validation-strata
python -m encoding.performance cache --checkpoint "$PILOT/last.pt" --sweep-workers 4 \
  --cache-tuning moe/configs/moe.yaml
```

默认训练批大小 64 / 64 / 48 / 32 / 16 依次对应 Point、0.05°、0.25°、0.5°、1°。验证独立使用 128 / 128 / 96 / 64 / 32。两者用 8 个 reader worker、预取深度 2 与 pinned memory。每轮结束释放训练 reader，再启动验证 reader。RTX 5000 Ada 上，8 worker 的训练面板使用正式 loader 首读 124.9 序列/秒，保留 worker 时的同面板热读为 136.2 序列/秒。固定的 1,792 条验证性能样本使用正式 loader 首读约 192 序列/秒。按 4 轮 252,759 条和 20 轮 1,262,536 条训练任务以及每轮 64,662 条验证任务外推，总耗时约 0.9–1.0 小时和 4.3–4.9 小时。估算来自真实短跑，正式运行另计冷读、诊断和 checkpoint 波动。

20 轮的计划 optimizer 更新由约 15.2 万降至 36,929。学习率仍为 0.0003，EMA 每次更新的动量为 0.996。较大的同类 batch 会改变方差惩罚所见的样本范围与 EMA 对样本的有效时间尺度。正式调参可用固定验证集比较按样本计的收敛速度。

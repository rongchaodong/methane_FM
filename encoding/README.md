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
python -m encoding.train_environmental_jepa --config encoding/configs/environmental_jepa.yaml --epochs 4
python -m encoding.train_environmental_jepa --resume encoding/model_save/environmental_jepa_v3/last.pt --epochs 6
```

`--epochs` 指总轮数，包含恢复前完成的轮数。配置默认使用 `training.epochs`。旧配置同时给出不同的 `training.epochs` 与 `global_training.epochs` 时，须显式传 `--epochs` 或统一 YAML。`--max-steps` 可为短跑设置累计成功更新上限。新训练须使用独立输出目录，同目录恢复使用 `last.pt`。

`epoch_001.pt` 等快照保存 Online、EMA、Predictor、optimizer、scaler、Python / NumPy / PyTorch RNG、有效配置、游标和累计指标。`last.pt` 在中途保存和轮末更新，`best.pt` 对应完整验证最低的快照。各自的 Online 导出为 `encoder_last.pt` 和 `encoder_best.pt`，记录实际 epoch、已完成轮数、optimizer step、权重和源文件 SHA-256。无验证的试验只有 last 导出。v3 可恢复当前清单和批次计划，旧 run 的权重仍可作历史对照。

CPU 位级恢复短测使用 `training.cpu_threads: 1` 与 `training.deterministic: true`。真实全球第 2 步中断后恢复到第 3 步，模型、optimizer、RNG 与批序逐位匹配。两线程默认执行的两次连续运行本身也有约 `4.2e-7` 的参数差异，短测的位级结果限于上述执行设置。

终端显示启动信息、交互式进度和逐轮摘要。重定向或 `nohup` 下只写摘要和即时异常。`metrics.jsonl` 保留分层和详细指标。`log_every_steps` 默认 0，打开后步级记录继续写入文件。`checkpoint_every_steps` 单独控制中途保存。

```python
import torch
from encoding import EnvironmentalCollator, MultiResolutionGatherer, QuerySpec, build_data_sources, load_encoder

path = "encoding/model_save/environmental_jepa_v3/encoder_best.pt"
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

默认约 15% 中心从本地真实 TEM、MeMo、ERA5 网格中心中选择。空间支持独立分配为 Point、0.05°、0.25°、0.5°、1°。Batch 按空间支持、Context 长度、邻近区域和时间块组织。成批后按每 8 批一组打乱训练顺序，保留组内顺序和原有批次。各组从分层打乱的年月池取日期。每个独立窗口均重置 GRU。静态、年度、原生索引和连续日数据以有限的 CPU 缓存复用。相同权重分支在当前 batch 复用相同中心的 Daily Spatial Embedding。训练每次更新重新计算它们。

默认 Training 的动态环境覆盖 `[1980-01-01, 2021-01-01)`，Validation 为 `[2021-01-01, 2026-01-01)`。History、Context、Target 整体都绑定各自的动态时间分区。验证可共享训练地理区域和静态变量。计划统计下游 observation Testing 的 ERA5 格点日期交集及 simulation Validation 年份覆盖。下游使用真实无标签环境预训练覆盖，属于回顾估计。

正式 `validation_queries_v3.json` 固定 **64,469 条 Query**，覆盖全部 **16,312 个有效粗格**。采样 provenance 记录输入指纹、时间边界、种子、空间支持、对齐方式和两项 Target。验证的种子与抽样历史固定在 `global_validation`。`training_plan_v3.json` 冻结训练计划，每轮在 `metrics.jsonl` 记录计划成员数、批次数和批序 SHA-256。打乱批次前后使用同一 v3 验证清单。几何 v2 的 64,662 条清单随历史权重保留。

默认 `scope: full` 使用全部固定 Query。`scope: common` 从同一份清单选择 30、90、180、365 天历史均可访问的 54,199 条 Query。清单的历史长度按连续日期计算，各网格变量缺失仍由读取时的 mask 表示。

正式验证每轮执行一次，实际样本数与固定清单不符会中止该轮选型，训练游标留在可重试验证的位置。`prediction_mse` 是按样本及配置 Target 权重合并的 MSE。Training `loss` 使用按样本加权的 batch 方差惩罚，Validation `loss` 使用整个验证集合的总体方差惩罚。两种 penalty 都单独记录，训练总体方差汇集本轮各更新时刻产生的表示。Context、EMA Target 和 Predictor 的指标包括逐元素 RMS、逐向量 L2 范数的均值、总体协方差谱、有效秩和前五个方向的方差占比。验证日志还记录空间、年份、季节和区域的分项。全球 `best.pt` 仍按完整验证 Loss 选择。`validate_every_steps` 与 `probe_queries` 可启用步间验证探针。

```bash
python -m encoding.train_environmental_jepa --plan-global --plan-epochs 4
python -m encoding.train_environmental_jepa --global --epochs 4
python -m encoding.train_environmental_jepa --global --epochs 4 --max-steps 40 --output-dir /tmp/methane-jepa-pilot
python -m encoding.train_environmental_jepa --global --epochs 4 --resume /tmp/methane-jepa-pilot/last.pt --max-steps 80
```

`--plan-global` 准备训练和验证清单并输出预算。`--plan-epochs` 仅适用于计划。全球训练默认保存到 `encoding/model_save/environmental_jepa_global_v3`。

## Task 6A 地理配准与批序验收

TEM Daily、TEM Monthly 的有效行以及 `clelev`、`climatetype`、`cltveg`、`vegetation_type_11` 的格心均为原纬度和经度各加 0.25°。在五个年月对比中，旧坐标产生相同的 5,890 格日月掩膜差异。调整 Monthly 的地理纬度 0.5° 后五次均为零。在两个真实月份，同像元日排放非负日均值与 Monthly 文件内排放的 Spearman ρ 分别从 0.614、0.651 提升至 0.702、0.708。配准通过解释轴值完成，原始索引和标签数组保留。

绝对位置使用独立的 GMT 6′ SRTM15+ v2.5.5 地形检验。对每个候选 0.5° 格采样 25 个规则分布的地形高程点。内陆误差在全部候选均高于 100 m 的 44,461 个共同格上计算。12,571 个高起伏内陆格的误差额外扣除局部平滑高程。海岸点为候选地形陆海判断有分歧的 9,296 个格。SoilGrids 用原生 5 km Bd 投影和 nodata，ERA5 用带原生坐标的 2000-01-15 表层土壤水分 `>0.01 m³/m³` 作陆面代理。 [GMT 地形数据](https://www.generic-mapping-tools.org/remote-datasets/earth-relief.html) · [SRTM15+ 原始论文](https://doi.org/10.1029/2019EA000658) · [ERA5 数据说明](https://confluence.ecmwf.int/pages/viewpage.action?pageId=235603127)

| 纬／经偏移（°） | 内陆高起伏 RMSE（m） | 内陆 MAE（m） | 海岸吻合率 | SoilGrids Jaccard | ERA5 代理 Jaccard |
| --- | ---: | ---: | ---: | ---: | ---: |
| −0.25／−0.25 | 388.7 | 187.0 | 34.2% | .8240 | .6082 |
| −0.25／0 | 356.2 | 166.3 | 41.5% | .8346 | .6141 |
| −0.25／+0.25 | 339.4 | 157.6 | 44.2% | .8376 | .6165 |
| 0／−0.25 | 328.0 | 152.6 | 52.0% | .8435 | .6249 |
| 0／0 | 255.9 | 120.6 | 64.1% | .8602 | .6346 |
| 0／+0.25 | 215.6 | 103.8 | 69.1% | .8688 | .6391 |
| +0.25／−0.25 | 288.2 | 134.2 | 61.8% | .8532 | .6365 |
| +0.25／0 | 183.7 | 91.9 | 78.5% | .8760 | .6492 |
| +0.25／+0.25 | 116.4 | 63.9 | 88.7% | .8900 | .6560 |

安第斯、喜马拉雅和落基山三个区域分别选出相同偏移。反经线两侧的 31 个高起伏内陆控制格上，该偏移的去趋势 MAE 为 32.0 m，次佳为 50.3 m。原始 `clelev[310,0]` 为 41 m，新格心 `(65.25, −179.75)` 的地形均值为 16.8 m，SoilGrids 和 ERA5 均有陆面信号。旧点 `(65.0, −180.0)` 的地形均值为 −6.5 m。静态格心正好覆盖 `[-89.75, 89.75]`，支持边界到达两极。Monthly 纬度标记 90° 的行在 1950–2020 的三个变量中均为空，单个变量检查了 613,440 个槽位。静态南极虽有独立地形参考，高程驱动与 SoilGrids 在当地缺覆盖，现有标签独立性和边界由原始 mask 与实际读取验证。

在 v3 几何下，打乱前后四轮的 254,123 条序列、7,422 批及 235,440 个子格覆盖逐一一致。四轮的纬度与批序 Spearman ρ 由 `0.9900 / 0.9907 / 0.9902 / 0.9901` 降为 `0.0772 / −0.1091 / −0.1251 / 0.1086`。吞吐使用 v3 第一轮原批序的零基索引 256–263、880–887、1504–1511，共 800 条真实序列。CPU FP32 测试使用 2 个 PyTorch 线程及主进程 reader，包含读数据、collate、前向、反向、optimizer 和 EMA。热页时原顺序 19.47 条/秒，打乱后两次分别为 19.53 和 19.25 条/秒。第一次原顺序读取为 14.83 条/秒。数值适用于该主机的短面板。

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

## Task 2 全球 5 km 环境 Autoencoder

输入宽度为 43，包括 14 个连续值、3 张各 4 维的类别 embedding，以及 17 个变量有效位。类别原始 ID 通过冻结的词表映射，索引 0 表示缺失。Point 将一次年度块读入展开，按整批有效元素计算组权重，再将梯度累积至一次 AdamW 更新。Temporal 的 64 维单向 GRU 从年首零状态开始。四种时间范围共享 hidden states，分别取区间均值，再通过同一个 32 维投影。逐日解码使用年内日序的正弦、余弦与 Query 内相对位置。闰年使用 366 日周期和完整重建范围。

`physics_for_environment` 的 FP32 路径沿用已验收的公式、阈值和逐目标 mask。模型在读取后从原始值计算 Physics。连续变量用训练范围内的有效像元日计算总体均值与方差。原生格的动态变量按关联的 5 km 像元数加权。Research 直接对 1979–2020 年流式统计，动态统计耗时 132 秒。Full-data 复用了经身份校验的 Task 1 全期动态总体矩。各模式的 Physics 统计分别来自 11,968,856 和 11,968,727 个像元日。验证先汇总各变量的误差和有效数，再按组及 Query 加权。

固定验证清单按年份和原生格排列。`soil_coverage` 各年份分别有 1,007,501、1,007,501、1,007,501、1,007,501、1,007,500 条。`era5_coverage` 各年份有 49,145、49,145、49,145、49,145、49,144 条。`full` 每年有 5,037,504 条。配置 `validation.count` 时，从按年份及空间排列的清单分层抽取固定成员。每轮验证完整遍历对应清单。

### Temporal Physics Contrastive Learning

每种 Query 独立在 batch 内配对。两个已标准化的 physics target 分别对各自有效日取均值。Anchor 和候选的两个均值都有效时才能配对。同一候选像元最多使用一次，重复像元年按距离排名保留入选的那条。距离恰好相等时使用 batch 内的固定顺序。

Global 按两个 physics 均值的欧氏距离取最近 2 个和最远 32 个。Local 额外加入大圆距离除以原生 0.5° 网格半对角线的分量，半对角线按网格中心纬度计算为 `27.8 * sqrt(1 + cos(latitude_in_radians)^2)` km。同格有 `C >= 2` 个有效候选时，Local 取最近 `P = min(2, C - 1)` 个和其余候选中最远的 `min(8, C - P)` 个。两种配对均允许跨年份和日期。空间信息取自已有缓存，四种 Query 复用同次 GRU forward。

每个正样本使用共同的一组负样本计算 cosine InfoNCE。先按 anchor 平均正样本，再按 Query 平均有效 anchor，最后对分支内有有效 anchor 的 Query 等权平均。Epoch 指标先按 Query 汇总整个 pass 再计算对应均值。`metrics.jsonl` 中的 `original_loss`、各分支 `contrastive.*.loss` 和加权后的 `total_loss` 同时出现在训练与验证报告中，各 Query 也记录覆盖率、正负样本数、平均距离和 cosine similarity。`contrastive_performance` 记录 CL forward 的耗时、每批平均耗时，以及这一段相对于进入 CL 前的 CUDA allocator 峰值增量。CPU 的显存字段为 `null`。 [消融命令](../README.md#temporal-physics-contrastive-learning)

RTX 5000 Ada 的 BF16 对照复用正式 checkpoint 和已加载的 3 个真实训练 batch（2,048 条/批）及 3 个固定验证 batch（1,024 条/批）。关闭 CL、仅 Global、双分支的完整更新中位耗时分别为 43.30、52.15、55.12 ms，三组完整更新的峰值分配均约 2,886 MiB。Global 和双分支的训练 CL forward 平均分别为 3.98、5.52 ms，阶段峰值比进入 CL 前分别高 103.58、111.75 MiB。训练面板 Global / Local 覆盖为 99.74% / 93.61%，验证面板为 99.93% / 66.32%。

### RTX 5000 Ada 实测

PyTorch 2.14.1+cu126、CUDA BF16、4 个 reader、预取 2。每次测试从实际训练计划或固定验证清单的八个空间和时间窗口读取 32,768 条年度序列。首次读取前请求逐出 NC 的客户端页缓存，复读重用同一 loader 与工作负载。训练包含 NC 读取、传输、全部 Query 和日期的 forward、适用时的逐日 Physics、backward、latent 统计和 AdamW 更新。下表单位为首次／复读序列每秒，Point 的 micro-batch 固定为 65,536 像元日。

| 模型 | Batch 128 | Batch 512 | Batch 1,024 | Batch 2,048 | Batch 4,096 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Point Vanilla | 6,431 / 15,530 | 8,304 / 25,409 | 8,897 / 35,738 | 9,547 / 42,293 | 8,934 / 40,017 |
| Point Physics | 6,711 / 14,387 | 8,236 / 23,480 | 8,713 / 31,285 | 9,193 / 34,689 | 9,215 / 33,211 |
| Temporal Vanilla | 6,255 / 12,608 | 7,924 / 25,700 | 9,007 / 34,838 | 9,394 / 46,891 | 9,441 / 46,138 |
| Temporal Physics | 5,968 / 10,944 | 8,034 / 23,240 | 8,655 / 30,870 | 9,019 / 35,467 | 8,953 / 30,594 |

在年度 batch 1,024 时，Point Vanilla 的 micro-batch 32,768 与 131,072 分别实测 8,700／25,345 和 8,900／36,085 序列每秒。Point Physics 分别为 8,293／22,807 和 8,576／30,958。四个模型默认 batch 1,024，首读吞吐与各自最快的批量相差约 4%–7%，每轮 1,954 次更新。Point 默认 micro-batch 65,536，一次更新处理一个年度 batch，面板平均为 374,023 个像元日。

| 模型 | 百万像元日/秒 | Loader 等待秒 | GPU 传输／计算秒（首次） | GPU 利用率 | GPU 峰值分配 MiB | CPU 核心 | PSS GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Point Vanilla | 3.25 / 13.05 | 3.12 / 0.23 | 0.020 / 0.531 | 3% / 18% | 190 | 1.49 / 4.54 | 2.63 / 2.66 |
| Point Physics | 3.18 / 11.43 | 3.14 / 0.27 | 0.031 / 0.575 | 2% / 43% | 215 | 1.63 / 4.68 | 3.06 / 3.09 |
| Temporal Vanilla | 3.29 / 12.72 | 3.27 / 0.55 | 0.020 / 0.493 | 6% / 49% | 1,449 | 1.47 / 4.30 | 3.59 / 3.60 |
| Temporal Physics | 3.16 / 11.28 | 3.25 / 0.52 | 0.032 / 0.688 | 25% / 64% | 1,475 | 1.59 / 4.44 | 3.62 / 3.68 |

双值列依次为首次／复读。默认批的首次 NFS 读入为 889–928 MB/s，复读的挂载点计数增量为零。Loader 等待与 GPU 执行存在重叠。GPU 利用率使用 200 ms 采样。各轮的 CPU、PSS、RSS、GPU 峰值保留显存、optimizer steps 和 NFS 计数保存在 common storage。 [完整 RTX 5000 Ada 基准](/common/users/rd1281/methane_data/environment/task2_global_ae_v1/benchmarks/rtx5000_ada_20261205.json)

验证在真实 NC 上运行完整 forward 和指标汇总。每格先列 32,768 条面板的实测首次／复读秒，再列全清单的首次外推秒和相对于该模型训练一轮的开销。

| 模型 | Soil Coverage | ERA5 Coverage | Full |
| --- | ---: | ---: | ---: |
| Point Vanilla | 0.58 / 0.29 → 89.8 s（40%） | 2.70 / 0.60 → 20.3 s（9%） | 0.43 / 0.32 → 333.4 s（148%） |
| Point Physics | 0.69 / 0.40 → 106.7 s（46%） | 2.85 / 0.74 → 21.4 s（9%） | 0.55 / 0.40 → 422.6 s（184%） |
| Temporal Vanilla | 0.59 / 0.27 → 90.3 s（41%） | 2.75 / 0.61 → 20.6 s（9%） | 0.43 / 0.25 → 333.2 s（150%） |
| Temporal Physics | 0.71 / 0.40 → 109.1 s（47%） | 2.84 / 0.82 → 21.3 s（9%） | 0.56 / 0.39 → 427.2 s（185%） |

Research 的累计外推每轮包含 200 万条训练序列与默认 `soil_coverage`，按完成指定轮数计算。Full-data 由独立面板的首次吞吐 7,642–8,042 序列每秒和全部 236,762,688 条成员外推。时间随实际缓存、NFS 负载及早停轮数变化。

| 模型 | 单轮训练分钟 | Research 10 轮 h | 20 轮 h | 50 轮 h | 100 轮 h | Full-data h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Point Vanilla | 3.75 | 0.87 | 1.75 | 4.37 | 8.74 | 8.25 |
| Point Physics | 3.83 | 0.93 | 1.87 | 4.67 | 9.34 | 8.37 |
| Temporal Vanilla | 3.70 | 0.87 | 1.74 | 4.34 | 8.68 | 8.18 |
| Temporal Physics | 3.85 | 0.94 | 1.89 | 4.72 | 9.45 | 8.61 |

### 使用 Frozen Encoder

```python
from encoding.environment import Environment
from encoding.global_ae import load_frozen_encoder

root = "/common/users/rd1281/methane_data/environment"
point = load_frozen_encoder(f"{root}/task2_global_ae_v1/research/point_vanilla/encoder_best.pt", device="cuda")
temporal = load_frozen_encoder(f"{root}/task2_global_ae_v1/research/temporal_physics/encoder_best.pt", device="cuda")

with Environment(f"{root}/global_environment_5km_v1.nc") as environment:
    soil_id = int(environment.soil_ids[10000])
    z_day = point.encode_point(environment.get_points([soil_id], "2000-02-29"))
    annual = environment.get_sequences([soil_id], "2000-01-01", "2001-01-01")
    z_year = temporal.encode_sequence(annual)
    z_query = temporal.encode_temporal_query(annual, start=59, end=89)
```

每个接口输出 `[B, 32]`。GRU 从输入首日的零状态开始，Query 可指定每行不同的合法日偏移。池化只使用对应时间区间的 hidden states。模型文件附带环境统计、类别词表、驱动顺序、单位和数据身份。 [数据准备、训练、恢复与导出命令](../README.md#task-2-全球-5-km-环境-autoencoder)

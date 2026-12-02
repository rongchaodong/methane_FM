# Continual Mixture of Response Experts

同一个模型估计 Emission 和 Uptake，分别对应自然甲烷排放与 upland 土壤甲烷交换。默认输入 \(X\) 是 baseline 已定义的 103 维 Raw Features。冻结的 Random、JEPA、Autoencoder 以及自定义固定维度缓存也可作为 Feature Provider。共享预测器、专家、两个 Router、Signature 和 anchor 均按实际输入维度构建。`ContinualMethaneMoE` 对同一输入计算共享基础预测 \(b(X)\in\mathbb R^2\)、各专家的残差 \(r_k(X)\in\mathbb R^2\)，以及每个任务单独的路由

\[
\pi_{q,k}(X)=\operatorname{softmax}_k\!\left(\frac{g_{q,k}(X)-\beta_q d_{k,q}(X)}{\tau}+m_k\right),
\qquad \hat y_q=b_q(X)+\sum_k\pi_{q,k}(X)r_{k,q}(X).
\]

这里 \(m_k\) 是 split 时保存的 Router log mass；默认初始值为零。通量为正表示向大气释放，为负表示吸收。四个初始残差专家各输出两个有符号分量，两个任务使用独立 Dense Router 和共享 Expert Bank。默认在各任务 Training 标签归一化空间用 MSE 拟合；推理路由只读取可观测输入与训练积累的 Signature，不读取标签、产品 ID 或未来数据。Replay 与蒸馏默认关闭。

默认温度固定为 1.0。通过 `moe.routing_temperature` 设定初始温度，通过 `training.common.temperature_schedule` 或阶段覆盖配置 `{kind: linear, end: 0.5, steps: 10000}` 开启线性退火。进度按成功的 optimizer updates 计算。默认的 `{kind: fixed}` 维持初始温度。`balance_weight` 可开启低使用率惩罚，默认权重为零。

## Feature Provider 与 Query

- `feature.kind: raw` 直接调用 `baseline.features.RawDrivers`，不另写 Raw Feature Extraction。103 列及其单位尺度见根 README。`random`、`jepa`、`autoencoder` 复用 baseline 的冻结特征来源；`custom` 要求固定维度、定义、归一化与预处理哈希，仅支持已有缓存。未设置 `feature` 时保留原 `encoder` JEPA 入口和已有 128 维 debug 对照。
- 每个 checkpoint 固定 Provider、列定义、归一化、输入维度、权重与环境文件身份，以及对应 SHA-256。恢复时逐项核对，不允许跨不兼容输入定义继承模型、Router 或 Signature。
- `data.gather_mode: history_and_query_window` 供 Raw 与 Recurrent Encoder 使用。日 Query 读取当日及其之前 90 天，月 Query 读取全月及月初前 90 天；UTC 左闭右开。旧 128 维 Cross Attention 仍使用其历史 Gather 设置。
- `data.baseline_manifest_dir` 选择 Task 6B 固定 TEM Daily 10% 空间采样和完整 Monthly、Observation 清单；Task 1 的全量 `moe/runs/splits-v3` 保持原样。`data.cache_paths` 按产品指向已有 baseline Raw Cache，严格核对清单、列定义与缓存身份。相同 Chamber Query 的在线 Raw 与 FP16 缓存最大绝对差为 0.000643。
- `moe_debug.yaml` 可复现原先 128 维 Cross Attention baseline。其第 4 轮 `jepa_loss=0.0142367887`，含方差惩罚的最低总损失在第 3 轮。旧模型支持 `history` 和 `query_window`。设置 `centers` 可重放该 checkpoint 原先的空间选择。新配置默认 `intersects`，读取与矩形有正面积相交的原生像元，每轴完整宽度最多 2°。
- MoE 的正常训练和候选适配均固定 Provider。在线和默认 Cache 用 FP32 生成特征，可独立设置缓存精度；MoE 可用 FP32、BF16 或 FP16。[原 JEPA 训练入口](../encoding/README.md)

## Expert Signature

每个专家和任务保存 \(S_{k,q}=(\mu_{k,q},\sigma^2_{k,q},\rho_{k,q})\)。中心和逐维方差通过有效样本的路由权重更新。用于路由的距离为

\[
d_{k,q}^{\mathrm{legacy}}(X)=\frac{1}{D}\sum_d\frac{(X_d-\mu_{k,q,d})^2}{\sigma^2_{k,q,d}+\epsilon}.
\]

`signature_distance_mode: legacy` 为默认兼容模式。`group_balanced` 先分别计算 Dynamic（0–29）、Continuous Static（30–36）、Categorical Static（37–89）、Annual（90–93）、Query Metadata（94–102）组内逐维平均，再对五组等权平均；其他维度用 `signature_groups` 明确指定不重叠且覆盖全部列的 `[start, stop)` 区间。类别组有 53 维不等于其物理重要性更高。尚无统计量时距离为零，保留可学习路由。累计权重、均值和 M2 在 FP64 中合并及保存，距离在 FP64 计算后转换为路由精度。拆分时平分累计权重与 M2，方差不变。Response Fingerprint 是专家在任务固定训练 anchor 上的残差序列，统计和 anchor 均随 checkpoint 保存。

## 归一化、Loss 与验证

按任务从固定 Training 分区计算总体均值与标准差。全量模拟直接合并 Task 1 扫描位图时逐 tile 累计的精确矩，观测使用固定的 Training 标签。统计使用每条有效标签一次，检查均值有限和标准差大于 `1e-8`。

| 全量模拟 Training | 样本数 | Mean | Std |
| --- | ---: | ---: | ---: |
| Emission | 694,352,596 | 131.356484 | 324.594291 |
| Uptake | 27,773,015 | −0.595501 | 2.062101 |

Task 6B 采样清单的模拟 Training 则有 TEM Daily 69,422,600、TEM Monthly 25,493,064、MeMo 2,279,951 条。联合任务尺度固定为 Emission `mean=134.775510, std=347.198560`，Uptake `mean=-0.595501, std=2.062101`；与 Task 1 全量 Emission 尺度不同，二者的 Cache 与 checkpoint 不可混用。batch 512 按原生 shard 分批的计划每轮更新分别为 136,229、49,810、4,461，任务和来源 Loss 权重均为 1.0；这是清单预算，本次未启动 Simulation 训练。实际运行的按产品/任务样本、更新次数及权重记录在 `metrics.jsonl`。

模型和 Expert Matching 使用归一化输出 `(y - mean_task) / std_task`。验证和 `model.eval().predict_physical(latent)` 使用 `y_norm * std_task + mean_task`。默认 Loss 是归一化 MSE，Huber 可显式选择。每个 batch 先按有效 mask 与样本权重计算每个任务 × 来源的风险，再乘上 `task_weights` 与 `source_weights` 求和。两个任务的默认权重均为 1.0。TEM 的日排放和月氧化分别计损失。Replay、蒸馏、专家匹配和候选比较沿用同一个标签尺度。

验证按任务、来源 × 任务、产品报告物理单位 RMSE、MAE、R² 和归一化 MSE。每条样本等权的指标之外，观测验证还给出站点等权的 `site_equal` 指标，各站点先在站内平均。模型选择使用配置指定的 `weighted_normalized_mse`，即对应权重方案下的任务 × 来源归一化 MSE 加权和。训练目标中启用的 Huber、蒸馏、Replay、均衡和物理正则项各自记录。

源校准和物理约束默认权重为零。可选源校准按来源和任务在归一化空间计算仿射变换。符号约束用物理零点，惩罚按任务标准差缩放。启用 `physical_response_weight` 时，在线 batch 须包含可信的 `physical_response[task]["reference"]` 和可选 `weights`，形状与 `environment["values"]` 一致。Recurrent 模式的 `[K, driver]` 原生行可被多条 Query 共用，参考值须采用相同布局并对应对这些 Query 预测总和的导数。参考值单位为通量率除以驱动的原始物理单位，输入导数经过冻结 JEPA，再乘任务标准差。

## 训练阶段

1. **Simulation Pretraining** 同时训练共享预测、Router 和专家。每条 TEM / MeMo 标签用原生支持的 Query 预测通量率，全量训练维持 Task 1 的 tile 和 batch 顺序规则。
2. **Observation Fine-tuning** 用一个阶段训练 MoE。使用 `--checkpoint` 继承已有模型和 Training 归一化，使用 `--resume` 恢复已有微调。仅观测的独立实验须用 `--from-scratch`，按观测 Training 拟合尺度并标记 `observation_from_scratch`。模拟和历史观测 Replay 各自配置 `training.finetune.replay.simulation` 与 `replay.observation` 的 `weight`、`sources` 和可选 cache 参数，默认关闭。用已有观测 checkpoint 微调新数据时，指定新的 `data.observation_cohort`，历史观测 Training 由该 checkpoint 的清单继承。`distillation_weight` 默认是零，启用后使用阶段入口快照在当前 Training Query 上蒸馏。Teacher 与自己的拓扑一起随 checkpoint 保存。
3. **Continual Growth** 可在 Pretraining、Finetuning 和 Continual 阶段启用。正常更新经过配置的 optimizer steps warm-up 后，按固定 Training Probe 的 MSE 监测；多个窗口的相对改善不足只触发评估。候选难例需有足够样本、多个时间段与环境上下文，检查残差符号和环境离散度，再按最近的输入 Signature 选 Parent。环境距离与 Response Fingerprint 是辅助证据。无标签时不判断新的甲烷响应机制。

`growth.mode: fixed` 保持固定 K；`monitor` 正常训练并记录探针，默认不提出候选；`evaluate` 在明确配置 plateau 和接纳阈值后比较 Router-only、Fixed-K Expert+Router、普通 Fixed-K Continued Training、Growing-K 四个独立候选。四者从同一个 Live checkpoint 出发，用同一固定 Training Probe、optimizer steps、样本预算、Validation 成员、Replay/蒸馏配置，并分别记录参数数、耗时和样本哈希。Fixed-K Continued 复制 Live optimizer 动量到独立 optimizer，其他候选用新 optimizer；四者互不修改 Live 状态。Growing-K 仅更新新增专家及其 Router 分支；已有专家和 Shared Predictor 冻结。拆分时 Parent 与 Child Router mass 各减去 `log(2)`，Signature weight 与 M2 各平分，瞬时预测保持一致。

接纳需要目标任务相对所有 Fixed-K 对照达到预设最小效应量、配对样本支持、复杂度惩罚后仍占优，且已有任务、各产品及每个可用历史 manifest 的 Validation 退化不超阈值；非有限更新或新专家无使用率则拒绝。历史阶段各自使用固定 Validation 面板，分别保存任务、产品和来源指标，避免多个 cohort 聚合后掩盖退化。候选训练只用 Training，Testing 只在选型后通过独立评估入口读取。拒绝保留 Live 模型、optimizer、Signature 和 RNG；接纳迁移旧参数与新分支 optimizer state，并保存持久 Expert ID、父子关系、证据、Cooldown 和监测状态。`max_experts`、`max_growth_evaluations` 和 `candidate_max_batches` 限制成本。Replay 与 Distillation 默认关闭，仍执行独立的历史 Validation 检查。当前相对改善、最小效应量、复杂度和遗忘阈值均未正式定标；默认 `monitor` 不能解释为经验证的自主增长能力。

## 本地数据与监督单位

`data/methane_data` 链接本地数据。统一物理标签单位为 `mg_ch4_m2_day`（mg CH₄ m⁻² d⁻¹）。Query 保留标签的日或月时间支持，面积分母仍按源产品定义。

| 产品和相对路径 | 本地字段与原始质量基准 | 时间和面积支持及处理 |
| --- | --- | --- |
| TEM `simulations/TEM_EMISSION/CH4_emission_intensity_{year}.nc` | `CH4_emission(latitude, longitude, month, day)`，360 × 720 × 12 × 31。数据提供者已确认以 mg CH₄ 计，文件缺少单位属性。 | 40 个年度文件，1979–2018，0.5° 日格点。原值已经是日速率。跳过公历无效日期，过滤全部负值与无效值，保留零。文件未注明面积分母是整格、湿地面积还是其他面积。 |
| TEM `simulations/TEM_ch4_wetland_soilsink_1950_2020_mgm2day.nc4` | `ch4_oxidation(month, year, longitude, latitude)`，12 × 71 × 720 × 360。文件单位为 `mg/m2/day`，字段描述为土壤 CH₄ 氧化汇。 | 文件覆盖 1950–2020，正式模拟选取 1979–2020。0.5° 整月标签已经是有符号日通量率，按原符号读取。Training 符号计数用于检查。面积分母及正值的过程来源细分未记录。 |
| MeMo `simulations/MeMo_1990-2009_monthly_corrected.nc` | `CH4uptake(Time, Lat, Lon)`，240 × 180 × 360。文件明确标注 `mgCH4/m2/month`，`Time` 从 1 开始对应 1990-01。 | 1990–2009，1°。正吸收量除以当月公历天数后取负，包含闰年二月。负的原始吸收量按无效值过滤。文件未注明面积分母的土地覆盖口径。 |
| FLUXNET `observations/FLUXNET-CH4/FLUXNET_T1_DD.csv` 与 `FLUXNET_CH4_2024.csv` | 日表 `FCH4_F_ANNOPTLM` 为 gap-filled 净生态系统交换，量纲为 nmol CH₄ m⁻² s⁻¹。以规范化后的 `Site` 和 `SITE_ID` 连接站点元数据。 | 涡度协方差通量按站点通量足迹解释，当前 CSV 无逐条足迹面积或本地时区字段。默认 `WET`、有限且非负，从原始单位一次乘以 1.386072。可选月模式按合格日速率取均值，默认至少 20 天。 |
| Chamber `observations/chamber_processed.csv` | 末列 `FCH4_monthly_processed`，日模式使用 `FCH4_daily_mean`。按项目确认使用 mg CH₄ m⁻² d⁻¹，CSV 缺少单位属性。 | 默认以给定月速率监督整月 Query。同站点、研究、坐标和月份的重复行只计一次。当前表的站点均标为 upland，保留正、负和零。`nonpositive_uptake: true` 可过滤正值。具体 chamber 面积和逐条月内采样覆盖未记录。 |

默认假设湿地 FLUXNET 的非负净交换能提供 emission 代理监督。通量包含净源汇共同作用，无法从这列直接分离 gross emission。当前本地日表有 `FCH4_F` 对照列，缺少正式 QC 标志和 ANN 填补不确定度。数据审计统计可用的 QC 列、缺测及筛选计数，维持现有 gap-filled 标签使用方式。[FLUXNET-CH₄ 数据发布说明](https://essd.copernicus.org/articles/13/3607/2021/#appendix-B)

Chamber 月模式直接使用先前研究确认的 `FCH4_monthly_processed`，有效零与正月值均进入 uptake。当前 14,484 行中 7,565 行是同站点、研究、坐标和月份的重复行，得到 6,919 条月标签，其中 5,987 条为负、932 条为零，缺测和其他适配器过滤均为 0。旧 Site Split 另去除 2 条跨集合副本，得到 6,917 条。当前站内时间划分去除 83 条跨集合副本，得到 6,836 条。被移除的月值在留出集合中均有相同 Query 和数值的副本。

v3 的 Training、Validation、Testing 分别有 4,313／1,247／1,276 条 Chamber 标签、3,690／1,061／1,073 个不同 Query，以及 552／174／190 条零值。932 个原始零月组中，698 组逐日均为正，832 组至少有一天为正，46 组逐日均为零。`Drivers/chamber.ipynb` 含将非负值设为零的处理，尚缺它与当前 CSV 的直接生成记录。本版保留这些零、重复 Query 和权重。

观测 CSV 以名义日期的 UTC 日界生成 Query。默认使用点 Query，可按产品配置 `spatial_support`。可选 `quality_filters` 支持 `allowed`、`min`、`max`，`sample_weight_column` 可传入已有权重。

## TEM 网格中心

TEM 两份产品的有效格均使用原纬度和经度各加 0.25°，经度归一到 [−180°, 180°)。Monthly 原纬度 90° 的行是空边界，若出现有效标签会报错。原始数组索引保持对应，支持窗口仍为 0.5° × 0.5°。MeMo 使用自己的原生格心。`GridProduct.physical_lat` 指示可生成物理 Query 的纬行。全量时间划分的三个产品位图 SHA-256 与 v2 逐一相同，原生训练及验证成员保持一致。按新格心计算，Monthly 两个分区各占用 937 个 5° 空间块，旧坐标下各为 942 个。 [地理控制点和候选证据](../encoding/README.md#task-6a-地理配准与批序验收)

## 全量模拟与固定划分

- 正式配置 `simulation_mode: full` 使用 1979 年起全部可用的合法网格标签。默认 `simulation_split_mode: temporal` 按产品将末段约 20% 的整年划给 Validation，前段用于 Training。当前 TEM 日排放留出 2011–2018，TEM 月氧化留出 2013–2020，MeMo 留出 2006–2009。可用 `simulation_split_mode: spatial` 恢复全球共享 5° 空间块的 80/20 划分，同样遍历全部有效标签。模拟阶段只有 Training 和 Validation。
- 清单记录 native tile、有效标签数、位图偏移和 SHA-256。训练按需读取 tile，打乱 shard 和 shard 内的连续 128-batch 区间。每个完整 epoch 覆盖全部 Training 和 Validation。旧 batch 8 方案需要约 9,027 万次更新；当前默认 batch 512 按原生 shard 计算为 TEM Daily 1,356,827、TEM Monthly 49,836、MeMo 4,454，合计 1,411,117 次计划更新。每批属于同一产品，数据仍按原始频率进入 optimizer，未引入复杂任务平衡。
- `log_interval_steps` 默认 0，启用后步级记录写入 `metrics.jsonl`。固定 K 的 `validation_interval_steps` 与 `checkpoint_interval_steps` 分别控制步间选型和保存；默认 16 个固定 Validation batch/产品作为步间选型面板，epoch 末仍报告完整 Validation。Growth 模式每个配置的成功 optimizer step 间隔评估固定 Training Probe，候选使用单独固定 Validation panel，epoch 末仍扫描完整 Validation。游标、累计统计、RNG 与 Growth 状态可从 `last.pt` 恢复。
- 1979 年初按 `simulation_daily_start: '1979-01-01'` 截断历史，使用当期动态数据和可用静态变量。全日缺失动态时 Encoder 提供显式缺失表示。缺少所需的日驱动年度文件会报告路径。
- `samples_per_simulation_source` 仅在 `simulation_mode: debug` 下决定候选上限。独立的 [moe_debug.yaml](configs/moe_debug.yaml) 用于小规模运行。

## 观测划分和 Replay

- `observation_split_mode: temporal` 在每一个 FLUXNET 站按日、每一个 Chamber 站按去重后的月对有效标签排序。同一个日期或月份的记录一起进入一组。有至少三个时段时站内按连续的约 60% / 20% / 20% 划分，按有效时段数取整并保证各集合都有时段。各站时间边界独立。默认 `observation_short_sites: train_only` 将一至两个有效时段的站点留在 Training。可选 `train_validation` 对两个时段各留一个训练和验证，或设为 `exclude`。可用 `observation_split_mode: spatial` 恢复按站点末次记录时间排序的 Site Split。
- 同一标签或精确 Query 的跨集合副本保留在最严格的留出集合。单站时间支持有重叠时数据审计报错。审计记录各集合站点数、重叠站点、最近大圆距离、共享空间块和研究编号。站内划分的相同站点最近距离可为零。
- `data.split_seed` 控制划分随机性，`training.common.training_seed` 控制训练随机性。默认 v3 清单在 `moe/runs/splits-v3`。启动时断言清单哈希、分区角色、成员数、full/debug 模式、模拟位图及源文件版本。v2 清单留在历史目录。
- 初始微调使用 `initial_observation.json`。新 cohort 设置 `training.continual.data.observation_cohort` 和数据范围。时间模式下同站新批次须晚于已冻结记录，空间模式下历史站点沿用原集合。两种模式都保护原 Testing 标签和 Query。Replay 监督来自冻结的历史 Training，历史 Validation 单独供 Growth 验收，Testing 保留在原清单。
- 离线审计按来源和划分报告原始量、有效量、正负零、缺测、过滤原因及分布。全量模拟另外记录各年精确计数、公历有效槽位、完整 pass 的 steps 和位图大小。模拟分位数使用小样本近似，其余统计和训练覆盖来自全量扫描。
- TEM 月氧化沿用土壤汇的有符号物理定义，固定 `sign=1`。全量 Training 检查得到 14,984,783 负、873 正、10,507,408 零。Validation 的符号分布仅作为留出统计输出。

## 配置和启动

在仓库根目录运行，需要项目的 `fm` 环境和 [encoding/requirements.txt](../encoding/requirements.txt) 中的依赖。

使用 `--prepare-data` 生成或核验清单并在标准输出查看统计。指定上阶段的 `--checkpoint` 时同时检查 Replay 来源和跨阶段交集。

~~~bash
conda activate fm
python -m moe.train --config moe/configs/moe.yaml --stage pretrain --prepare-data
python -m moe.train --config moe/configs/moe.yaml --stage finetune --prepare-data
python -m moe.train --config moe/configs/moe_debug.yaml --stage pretrain --prepare-data
~~~

切换划分或数据版本前，将相应 YAML 的 `data.split_manifest_dir` 设为新目录，再运行对应 `--prepare-data` 命令。已保存的清单和位图可用于继续之前的训练。

默认 [moe.yaml](configs/moe.yaml) 使用 103 维 Raw、batch 512、BF16、monitor-only Growth 和 Task 1 原全量清单。可用 `training.finetune.data.observation_site_ids` 或 `observation_date_range` 为后续 cohort 留出范围，并为实验指定独立的 `data.split_manifest_dir`。Continual 运行需要唯一的 cohort ID 与新增观测范围。本次没有启动全量 Simulation Training。

~~~bash
python -m moe.train --config moe/configs/moe.yaml --stage pretrain
python -m moe.train --config moe/configs/moe.yaml --stage finetune \
  --checkpoint moe/runs/pretrain/best.pt
python -m moe.train --config moe/configs/moe.yaml --stage finetune --from-scratch
python -m moe.train --config moe/configs/moe.yaml --stage continual \
  --checkpoint moe/runs/finetune/best.pt
~~~

用 `--resume <run_dir>/last.pt` 从同一阶段已保存的游标继续，训练有效配置须匹配。`--checkpoint` 启动新阶段，同一 lineage 的 Feature Provider、输入语义和已有 MoE 拓扑必须匹配。不同阶段的训练设置按 common 再按该阶段合并。可用 `--output-dir` 指定实验目录。CUDA 支持 `mixed_precision: fp32`、`fp16` 或 `bf16`，调试配置默认 CPU FP32。

`effective_config.json` 与 checkpoint 记录合并后的设置、Feature Definition、归一化来源与上阶段 checkpoint 哈希。Checkpoint v5 保存动态专家数量、持久 ID、父子关系、Router mass、FP64 Signature、optimizer、RNG、Teacher、plateau 历史和 cooldown。v3/v4 仅作旧权重读取兼容；完整恢复须匹配当前清单和特征谱系。

### 同成员架构对照与 Testing

`moe.compare` 用同一 baseline Temporal Manifest、Raw Cache、标签尺度、训练 seed、batch、优化器和评价单位调度 Raw MLP、Raw Deep MLP、Parameter-matched Dense MLP、Fixed-K MoE、Growing-K MoE。独立产品取 `fluxnet`、`chamber`、`memo_uptake`、`tem_uptake` 或 `tem_emission`，对应 `finetune` 或 `pretrain` 阶段；跨产品只能单独报告 MoE，不能与单产品监督预算混作架构公平比较。TEM 两个产品要先建立对应 Raw Cache。`--execute` 显式启动训练，`--test` 只在 Validation 选型后读取原清单 Testing；不带二者只审计成员和计划。

~~~bash
# Fixed-K formal independent-product run; use a distinct output directory per model.
python -m moe.compare --model fixed_k_moe --comparison-scope independent_product \
  --product chamber --stage finetune --epochs 100 --batch-size 512 \
  --output-dir moe/runs/task3/chamber-fixed --execute
# Growing-K monitor-only run under the same budget.
python -m moe.compare --model growing_k_moe --comparison-scope independent_product \
  --product chamber --stage finetune --epochs 100 --batch-size 512 \
  --output-dir moe/runs/task3/chamber-growing-monitor --execute
# After calibrating growth thresholds in a separate config, enable evaluation.
python -m moe.compare --model growing_k_moe --comparison-scope independent_product \
  --product chamber --stage finetune --epochs 100 --batch-size 512 \
  --moe-config path/to/calibrated-moe.yaml --growth-mode evaluate \
  --output-dir moe/runs/task3/chamber-growing-evaluate --execute
python -m moe.compare --model fixed_k_moe --comparison-scope independent_product \
  --product chamber --stage finetune --epochs 100 --batch-size 512 \
  --output-dir moe/runs/task3/chamber-fixed --test
~~~

其余三组将 `--model` 改为 `raw_mlp`、`raw_deep_mlp`、`parameter_matched_mlp`，使用相同产品与预算。若要在原 Task 1 全量清单上直接跑 MoE，使用上面的 `moe.train --stage pretrain` 命令和独立输出目录。独立 Testing 入口为 `python -m moe.evaluate --config moe/configs/moe.yaml --checkpoint <run>/best.pt`。Growth 评估前须在配置中定标 `min_relative_improvement`、`min_effect_size`、`complexity_penalty`、`max_historical_degradation`、`min_improved_fraction` 及必要支持阈值；当前 `null` 值不会触发正式自主接纳。

### Embedding Cache

配置 `data.cache_path` 为目录，`data.cache_dtype` 默认 `float16`。 `data.cache_export` 独立控制离线推理，含 `batch_sizes`、`block_rows`、`block_rows_by_product`、`num_workers`、`prefetch_factor`、`pin_memory`、`precision` 及 reader cache 上限。构建与恢复使用同一个命令。

~~~bash
python -m moe.train --config moe/configs/moe.yaml --stage pretrain --build-cache
~~~

完成后设 `data.embedding_mode: cached` 开始相应阶段。构建只覆盖该阶段的固定 Training 和 Validation，可将多个阶段的 Query 存到同一兼容目录。不同历史池可在 `replay.simulation.data`、`replay.observation.data`、`growth_validation_data` 指定 `embedding_mode`、`cache_path`、`cache_dtype`。

按年分片的 SQLite 缓存仍可构建和续写。JEPA 模式的冻结推理继续复用 Daily Spatial Embedding；Raw 模式直接用 baseline 的提取器和原有 Raw Cache。Task 6B 采样清单须明确设置 `baseline_manifest_dir`，缓存目录与清单成员严格一致，不能套用 Task 1 全量清单。

在 RTX 5000 Ada 节点上推荐 4 个专用 Cache reader、每 worker 预取 1 块与 32 MiB NetCDF chunk cache。默认推理 batch / 读取块分别为 TEM 日 512 / 1,024、TEM 月 128 / 256、MeMo 月 64 / 192、FLUXNET 256 / 256、Chamber 128 / 128。较小的月度读取块让预取 worker 更容易并行。默认用 FP32 计算后存为 FP16。真实样本上 FP16 单独量化的最大绝对误差约 0.00055，使用 BF16 计算约 0.019。每个完整 TEM 日序列上的跨批复用可把空间日编码从 4,505 次降到 455 次。

构建按 `cache_chunk_rows` 提交并记录游标。每个分片的唯一键数、显式空值数和内容校验和在同一 SQLite 事务更新。续建核对实际文件、SQLite `quick_check`、键结构、向量内容以及游标的分片记录。发现缺失、损坏或回退的年份时重建该年，损坏文件保留 `.damaged-*` 后缀，完整分片继续复用。实际权重、原生驱动、Gather、Collator、批量编码、运行库、推理设备和批大小设置都进入 provenance。新版本或影响数值的设置变化使用独立 Cache 目录。调整 reader worker、预取和 reader cache 上限可继续沿用原目录。

按全量 Training 和 Validation 的 902,238,273 个标签各存一个 64 维向量估算，FP32 为 231.0 GB，FP16 为 115.5 GB。三个真实分片面板测得含 SQLite 页面和 Query 键的空间约 215–246 B/标签，按产品数量加权约 195 GB，正式运行应为 SQLite 页增长和临时文件留空间。同一版本的相同 Query 可以去重。FP16 是存储精度，模型读入时转为 FP32。

按 TEM 日、TEM 月、MeMo 月的连续 8,306 / 4,104 / 4,133 条面板首轮实测 1,329 / 161 / 76 条/秒，单节点顺序构建外推约 10.3 天。其他年份和区域的小块首轮外推约 53 天，重复读取同范围的热页结果约 3.9 天。估算对 NFS 读状态和空间局部性敏感，按年构建时可根据实际进度重新估计。MeMo 首轮 54.2 秒中，等待准备 52.9 秒、GPU 三阶段约 0.85 秒、SQLite 写入 0.31 秒。`encoding.performance cache` 覆盖三个模拟源和两个观测源，分别测量推理批大小、并行预取、时间块、SQLite 写入与精度。

### 指标与专家记录

终端显示启动摘要、交互式进度和逐轮 Loss、各任务 Loss、学习率、计时及 best 状态。`metrics.jsonl` 保留所有详细指标和已启用的步级记录。Dense Router 的权重、覆盖和熵继续写入详细指标。梯度诊断由 `gradient_diagnostic_interval_steps` 控制。非有限 Loss 停止扫描，非有限梯度即时输出并跳过本次 optimizer、Signature 和 anchor 更新。

`metrics.json` 与 `metrics.csv` 保存完整 epoch 和增长记录。用 `moe.checkpoint.load_checkpoint` 与 `restore_model` 恢复拓扑，`restore_encoder` 核对冻结 Provider。专家的 ID、父 ID、出生 checkpoint 和增长结果见 `model.expert_records` 与 checkpoint 的 `growth`。固定 anchors、统计和 fingerprints 来自 `model.signatures`。

Task 4 可调用 `model.analyze(features, growth_history=(checkpoint.get("growth") or {}).get("history", []))`，分别返回 Emission/Uptake 的 dominant expert ID、routing weights、entropy、每专家物理单位 residual 与实际加权贡献、shared base、最终预测、FP64 Signature、固定 reference anchors、归一化和物理单位 Response Fingerprint。反归一化时均值只加在 shared base，贡献之和等于最终预测。

### 本轮真实短跑与性能

真实 Chamber 既有 FP16 Raw Cache，baseline Temporal Manifest SHA-256 `df44c6c062f2f4460d58e2e2d5f9c1790cbfbc6a3aa6ef4394f43fcaf603ec40`，全部五模型均为 CPU FP32、seed 42、AdamW、lr `3e-4`、batch 512、1 epoch；Training 4,313 条/9 次更新，Validation 1,247 条，Testing 1,276 条。两个任务权重和 Chamber 来源权重均为 1.0。下表是一次短跑的模型检查，不能据此判定架构优劣。

| 模型 | 参数 | Validation 归一化 MSE | Testing 归一化 MSE | Testing RMSE (mg CH₄ m⁻² d⁻¹) |
| --- | ---: | ---: | ---: | ---: |
| Raw MLP | 3,361 | 0.806091 | 0.715857 | 1.026800 |
| Raw Deep MLP | 23,681 | 0.861039 | 0.777454 | 1.070065 |
| Parameter-matched Dense MLP | 109,279 | 0.791779 | 0.690021 | 1.008101 |
| Fixed-K MoE | 109,322 | 0.804578 | 0.717811 | 1.028200 |
| Growing-K MoE，monitor-only | 109,322 | 0.804578 | 0.717811 | 1.028200 |

CPU Growing-K 在 step 2/4/6/8 记录固定 Training Probe，因正式阈值尚未定标而没有提出候选，K 仍为 4。Parameter-matched Dense 的参数量比初始 MoE 少 43（0.039%）。

同一 Chamber Cache 另在 Conda `fm`、NVIDIA RTX 5000 Ada Generation 上完成 BF16 一轮短跑。Fixed-K 与 Growing-K monitor-only 均训练 4,313 条/9 次更新，Validation 1,247 条的归一化 MSE 均为 **0.804669**，完整 Testing 1,276 条的归一化 MSE 均为 **0.717904**、RMSE 均为 **1.028267 mg CH₄ m⁻² d⁻¹**。两份模型权重逐位相同；Growing-K 在 step 2/4/6/8 监测，K 保持 4。GPU 可见性需要使用沙箱外的执行方式；默认执行沙箱隔离了设备。

GPU Fixed-K 使用同一 4,313 条 Training、seed 42、AdamW `3e-4`、BF16，比较真实 Cache 含 SQLite 读入的一轮性能。训练秒数来自 epoch 计时，包含批次读取与优化，不含模型启动和 Validation。

| Batch | 更新次数 | 训练秒数 | Training 标签/秒 | Validation 归一化 MSE |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 9 | 2.998 | 1,439 | 0.804669 |
| 1,024 | 5 | 1.687 | 2,557 | 0.813786 |
| 2,048 | 3 | 1.268 | 3,401 | 0.817599 |
| 4,096 | 2 | 0.791 | 5,454 | 0.819053 |

单轮中大 batch 的吞吐更高，但更新次数更少、Validation MSE 更高；这些数值不能外推长期收敛。

同一真实 Chamber Cache 的 CPU 面板按相同 8,192 标签预算比较 MoE 预加载计算：batch 512/1,024/2,048/4,096 对应 16/8/4/2 次更新、约 101k/74k/88k/88k 标签每秒，固定 1,024 条 Validation 的归一化 MSE 为 0.81417/0.82621/0.82882/0.83528。另测含 SQLite 读入的 Parameter-matched Dense 3 步面板，batch 512/1,024/2,048 为约 3,413/4,717/8,151 标签每秒。短预算下大 batch 更新次数更少，收敛不能只用吞吐判断。103 维 Chamber Validation 首批 512 条的最近专家 Signature 距离：legacy 中位数 0.503、p95 1.025；group-balanced 中位数 0.568、p95 1.302。两种距离均有限，类别组维数优势由等组平均消除，但物理重要性需要独立解释。

## 测试

~~~bash
smoke_dir=$(mktemp -d)
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider \
  --basetemp "$smoke_dir" moe/tests
test_status=$?
rm -rf -- "$smoke_dir"
exit "$test_status"
~~~

测试覆盖固定划分、归一化、不同输入维度的 forward/backward、Dense Router、FP64 Signature 与等组距离、函数保持 split、四模式同成员预算、Fixed-K Continued optimizer 动量独立副本、逐历史阶段退化门槛、拒绝后的 Live 状态不变、接受后的 optimizer 迁移及恢复、合成分段响应与无新增模式对照、物理单位贡献加和、特征 Cache 与 manifest 隔离。本轮在 GPU 可见的 `fm` 环境执行 `python -m pytest -q -p no:cacheprovider encoding/tests moe/tests baseline/tests`，结果为 **119 passed**；其中 RTX 5000 Ada 的 FP32/BF16/FP16 非有限梯度处理及 checkpoint 精度名称测试为 4 passed。真实 JEPA 的旧 CUDA 验收记录属于先前 Task 5/6。

## Task 4 专家分析

`python -m moe.analysis` 从恢复后的 MoE checkpoint 做只读分析。使用 checkpoint 的特征定义、归一化、标签单位和 Expert ID。Raw 特征列来自已有 Registry 和 Feature Definition。冻结 Encoder 从 checkpoint 内的权重恢复，在线提取前校验当前数据和预处理身份。已有特征矩阵也可直接用于推理。所有输出命令都要求新的分析目录，训练产物和输入缓存可按只读方式复用。

两个 Router 按 Emission、Uptake 的顺序分别输出。任务 `q` 的归一化预测为 `b_q + Σ_k π_qk r_qk`。物理单位下的 base、单专家贡献和最终预测定义如下。

\[
B_q=\mu_q+\sigma_q b_q,\qquad
C_{qk}=\sigma_q\pi_{qk}r_{qk},\qquad
\hat Y_q=B_q+\sum_k C_{qk}.
\]

标签均值只进入共享 base。分析接口逐批检查上式与模型单独反归一化的结果一致。`moe.analysis.infer_experts(model, X)` 返回两个任务的归一化与物理单位张量、持久 ID 和父 ID、权重、主导专家、原始及归一化熵和 checkpoint Signature。`model.analyze` 保留按任务组织的接口。权重、残差和贡献以 `[sample, task, expert]` 排列，base、峰值专家、熵和预测以 `[sample, task]` 排列。物理通量统一为 mg CH₄ m⁻² d⁻¹。

### 命令

在仓库根目录激活 Conda `fm`。下面的命令使用真实 Chamber 短跑保存的 K=5 checkpoint，也可替换为符合输入身份的 Fixed-K 或 Growing-K checkpoint。`out` 下的各分析目录应为新目录。`--device cuda --precision bf16` 可追加到各命令。默认分析精度为 FP32，冻结 Encoder 提取保持 FP32。

```bash
conda activate fm
example=moe/runs/task4-example
ckpt="$example/accept/last.pt"
out=moe/runs/my-expert-analysis

python -m moe.analysis maps --checkpoint "$ckpt" --output "$out/maps" \
  --start 2020-02-01 --end 2020-04-01 --interval month --resolution 0.5 \
  --bounds 38.5 41.5 -76 -72 --batch-size 2048 --read-batch-size 12 \
  --rows-per-shard 3 --plots --write-feature-cache "$out/map-features"
python -m moe.analysis maps --checkpoint "$ckpt" --output "$out/maps-from-cache" \
  --start 2020-02-01 --end 2020-04-01 --interval month --resolution 0.5 \
  --bounds 38.5 41.5 -76 -72 --cache-path "$out/map-features"

python -m moe.analysis signature --checkpoint "$ckpt" --output "$out/signature"
python -m moe.analysis anchors --checkpoint "$ckpt" --output "$out/anchors" --count 96 --seed 42
anchors="$out/anchors/anchors.npz"
python -m moe.analysis fingerprint --checkpoint "$ckpt" --anchors "$anchors" --output "$out/fingerprint"
python -m moe.analysis drivers --checkpoint "$ckpt" --anchors "$anchors" --output "$out/drivers"
python -m moe.analysis ablation --checkpoint "$ckpt" --output "$out/ablation"
python -m moe.analysis history --checkpoint "$ckpt" --anchors "$anchors" --output "$out/history"
python -m moe.analysis infer --checkpoint "$ckpt" --features "$example/anchors/features.npy" --output "$out/infer"
```

- **全球地图**支持 `--date YYYY-MM-DD`、`--month YYYY-MM`、UTC 左闭右开 `--start/--end`。时间范围以日或月逐窗推理，范围首尾不满月时使用实际交集。经纬网格在指定分辨率的格心直接构造 Query。`--grid-product` 复用已有模拟产品的原生格心和支持宽度。省略 `--bounds` 可运行全球。`--rows-per-shard` 控制按纬带分片，`--read-batch-size` 控制原生驱动和 Encoder 的读入批量，`--batch-size` 控制 MoE 推理批量。
- NetCDF 保存 UTC 时间边界、坐标、空间支持、缺测 mask、`expert_code` 与持久 `expert` ID 的映射、父 ID、固定配色和逐窗输出。只有静态驱动齐全且该窗口每天所有逐日驱动都有效时才纳入预测。逐日驱动有效表示至少有一个原生有效像元。`available_days` 和 `analyzed_days` 分别记录数据支持和实际纳入日数。聚合先逐窗推理，再以窗口真实日数聚合权重、主导频率、正负贡献、绝对贡献和熵。`dominant_by_mean_weight_code` 与 `dominant_by_frequency_code` 分别对应平均权重和日数加权频率。熵描述路由集中程度，归一化熵在 K=1 时为零。
- `--cache-path` 使用版本化 Query Cache。`--cache-product` 使用已配置的产品缓存，必要时通过 `--config` 指定对应 `data.cache_paths`。`maps.json` 记录匹配、缺键、空条目以及在线特征计数。精确键包括空间中心、宽度、时间边界和模拟上下文。`--write-feature-cache` 只保存本次请求中在线生成的有效特征。已有缓存的特征定义或预处理身份不一致时会报错，可用在线模式生成符合当前 checkpoint 的查询子集。
- **Signature** 分别输出训练累计量与本次数据子集新算的 FP64 责任度矩，含均值、方差、覆盖数、路由直方图、相对 checkpoint Signature 的距离分布及两种统计各自的距离矩阵。默认在同一数据上分别应用两个 Router。用 `--observed-tasks` 可限制为各标签对应 Router。Raw 按 Dynamic、Continuous Static、Categorical Static、Annual 和 Query Metadata 分组，按 Registry 还原连续量尺度，类别表附有按已覆盖类别质量归一后的比例。历史累计只保存责任度质量，样本覆盖数来自描述性计算。Signature 描述各专家接收的环境分布。
- **Anchors 与 Fingerprint** 由固定清单中的真实环境样本选择，按区域、季节及 Raw 主要驱动的样本秩覆盖，保存 Query、ID、seed、特征身份和数据版本。各专家评估完全相同的 Anchor。Fingerprint NPZ 的残差张量为 `[anchor, task, expert]`，距离为配对响应 RMS，相关性用 Pearson，权重与实际贡献相似性用余弦。常数残差的 Pearson 与零向量的余弦记为缺失。Signature 距离与响应函数相似性各自解释。
- **Drivers** 在每个 Anchor 上替换一个驱动的完整观测剖面。日驱动共同更换当前、前 1–7 日、前 8–90 日各自的均值和标准差，SOC 和 pH 只替换其各自的静态列。供体按季节、纬带、窗口长度、已有历史和空间支持匹配。CSV 含原始对照与经验分位数剖面的 base、专家残差、权重、加权贡献和最终预测。JSON 记录实际替换列、样本和供体 ID。无法构造合法对照时记录原因。这些结果用于解释模型敏感性。
- **Ablation** 对固定 Validation 逐产品、逐真实监督任务池化物理误差。直接移除为 `Y_full - C_k`。Router 重新归一化用其余概率除以剩余质量并重新组合残差。剩余质量为零时使用共享 base，并报告样本数。CSV 中差值为移除后的 RMSE、MAE、R²、MSE 减去原模型。报告采用样本等权的物理输出，源校准属于训练损失配置。Signature、Anchors 与 Ablation 均支持 `--product`，Signature 和 Anchors 也支持 `--split train`。
- **Growth History** 导出所选训练阶段的实际监测、决策、候选 Validation、历史退化与父子谱系。新接纳事件同时保存 `before-<id>.pt` 和 `birth-<id>.pt`，分别含适配前 Live 模型和刚接纳的新模型。传入共同 `--anchors` 可比较父专家、新专家、base 和最终预测的变化。旧模型可显式传 `--before-checkpoint` 及 `--after-checkpoint`，前后快照缺失时报告该事件的比较不可用。未变化的 K 会显示为常数，接受与拒绝分别记录。

### 真实 Chamber Growth 验收

RTX 5000 Ada 与 Conda `fm` 上，CUDA BF16 使用真实 Chamber Raw Cache。seed 43，完整一轮 4,313 条 Training、17 个 Live 更新、1,247 条 Validation。第 2 步触发评估，每个候选训练 3 步、768 条相同成员，在同一 256 条 Validation 面板评估。验收配置的最小效应量为 0，配对改善 155/256。下表为面板的加权归一化 MSE。

| Live | Router-only | Fixed-K Expert+Router | Fixed-K Continued | Growing-K |
| ---: | ---: | ---: | ---: | ---: |
| 0.900527 | 0.900739 | 0.988373 | 1.001105 | 0.898598 |

验收用惩罚系数为 0 时接纳，`expert_0003` 分出 `expert_g000000`，K 达到 5。系数 `1e-6` 时惩罚为 0.021906，同一候选的改善 0.002140 被拒绝，K 为 4。新增专家梯度范数最大 0.052979、参数最大变化 0.012020。候选适配冻结的 Shared Predictor、既有专家和既有 Router 分支逐位相同。双 Router 的父子权重之和与拆分前最大差为 `5.96e-8`。决策前后 Live 参数、optimizer、Signature、ID 和 RNG 逐位一致。接纳的运行从 birth checkpoint 继续到第 17 步，权重和 optimizer 与不中断运行逐位一致。两个配置仅用于机制验收，正式增长门槛、复杂度惩罚和最小效应量待定标。

```bash
python -m moe.train --stage finetune --from-scratch \
  --config moe/runs/task4-example/accept-config.json --output-dir moe/runs/task4-accept-repro
python -m moe.train --stage finetune --from-scratch \
  --config moe/runs/task4-example/reject-config.json --output-dir moe/runs/task4-reject-repro
python -m pytest -q -p no:cacheprovider encoding/tests moe/tests baseline/tests
```

示例位于 `moe/runs/task4-example`，与训练 Baseline 分开。Raw 地图为美国东海岸 0.5° 的 48 格，27 格有完整环境输入，两个月窗口为 29 日和 31 日。54 份特征经独立缓存复读后，NetCDF 数值和 mask 逐项一致。同一月缓存请求单日时 4 个键均未命中，在线生成了 3 个有效格点的特征。MeMo 原生月面板复用现有 9 个精确键，并在线生成 3 个有效缺键。主要样例包括以下文件。

| 分析 | 文件 |
| --- | --- |
| 主导专家与通量地图 | [Uptake 主导图](runs/task4-example/maps/uptake_dominant.png) · [PDF](runs/task4-example/maps/uptake_dominant.pdf) · [NetCDF](runs/task4-example/maps/lat-00000.nc) |
| Signature | [描述性 Uptake heatmap](runs/task4-example/signature/signature_analysis_subset_uptake.png) · [Signature 矩](runs/task4-example/signature/signature_features.csv) |
| Fingerprint | [NPZ](runs/task4-example/fingerprint/fingerprints.npz) · [专家响应图](runs/task4-example/fingerprint/fingerprint_uptake.png) |
| Driver sensitivity | [CSV](runs/task4-example/drivers/driver_response.csv) · [供体记录](runs/task4-example/drivers/driver_response.json) |
| Ablation | [Chamber Validation CSV](runs/task4-example/ablation/expert_ablation.csv) |
| Growth History | [接纳与父子谱系](runs/task4-example/history-accepted/expert_lineage.png) · [接纳记录](runs/task4-example/history-accepted/growth_events.csv) · [拒绝记录](runs/task4-example/history-rejected/growth_events.csv) · [共同 Anchor 对照](runs/task4-example/history-accepted/growth-response-00000002.npz) |

真实 Chamber 选择了 96 个 Anchor，覆盖 22 个区域与四季。固定 Validation 的 Uptake 全模型 RMSE 为 1.074477 mg CH₄ m⁻² d⁻¹。移除新专家的直接贡献或重新归一化其余权重后，RMSE 分别增加 0.017308 和 0.016090。只有 Uptake 有 Chamber 监督，Emission 地图和响应为接口示例。

同一真实 Raw Cache 的 K=4、K=5 FP32 最终预测 CPU/CUDA 最大绝对差为 `1.53e-5` mg CH₄ m⁻² d⁻¹。真实样本的 BF16 最终预测最大绝对差为 0.20935，按 `1+|FP32 预测|` 缩放后最大差为 0.15%。已测试单批 4,096 条 Raw 特征的 CUDA BF16 推理。现有历史 JEPA 权重也在真实日面板上验证，64 维在线特征 CPU/CUDA 最大绝对差为 `1.46e-4`，K=1 的路由权重恒为 1、归一化熵为 0。[冻结 JEPA 地图 NetCDF](runs/task4-example/maps-frozen/lat-00000.nc)

完整回归在 RTX 5000 Ada 上共 **134 passed**。分析代码位于 [moe/analysis](analysis)，分析正确性测试位于 [moe/tests/test_analysis.py](tests/test_analysis.py)。

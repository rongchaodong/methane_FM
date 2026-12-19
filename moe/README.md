# Continual Mixture of Response Experts

同一个模型估计 Emission 和 Uptake，分别对应自然甲烷排放与 upland 土壤甲烷交换。默认输入 \(X\) 是 Raw103D 与冻结 Temporal Physics AE32D 的拼接。冻结的 Random、JEPA、Autoencoder 以及自定义固定维度缓存也可作为 Feature Provider。共享预测器、专家、两个 Router、Signature 和 anchor 均按实际输入维度构建。`ContinualMethaneMoE` 对同一输入计算共享基础预测 \(b(X)\in\mathbb R^2\)、各专家的残差 \(r_k(X)\in\mathbb R^2\)，以及每个任务单独的路由

\[
\pi_{q,k}(X)=\operatorname{softmax}_k\!\left(\frac{g_{q,k}(X)-\beta_q d_{k,q}(X)}{\tau}+m_k\right),
\qquad \hat y_q=b_q(X)+\sum_k\pi_{q,k}(X)r_{k,q}(X).
\]

这里 \(m_k\) 是 split 时保存的 Router log mass；默认初始值为零。通量为正表示向大气释放，为负表示吸收。四个初始残差专家各输出两个有符号分量，两个任务使用独立 Dense Router 和共享 Expert Bank。默认在各任务 Training 标签归一化空间用 MSE 拟合；推理路由只读取可观测输入与训练积累的 Signature，不读取标签、产品 ID 或未来数据。Replay 与蒸馏默认关闭。

以上为默认的 `moe.shared_enabled: true`，也适用于缺少该字段的旧 checkpoint。[仅专家的观测 MoE](#仅专家的观测-moe) 关闭此分支后，专家输出与固定 Anchor 上的响应指纹均为直接预测的归一化通量。

默认温度固定为 1.0。通过 `moe.routing_temperature` 设定初始温度，通过 `training.common.temperature_schedule` 或阶段覆盖配置 `{kind: linear, end: 0.5, steps: 10000}` 开启线性退火。进度按成功的 optimizer updates 计算。默认的 `{kind: fixed}` 维持初始温度。`balance_weight` 可开启低使用率惩罚，默认权重为零。

## Feature Provider 与 Query

- `feature.kind: raw_global_temporal_physics` 在 CPU 从预聚合产品读取矩形 Raw103D 的空间统计，在 GPU 执行冻结 FP32 的 5 km 像元编码并拼接成 135D。GRU micro-batch 单独设置。观测 Point Query 沿用原生读取。
- `feature.kind: raw` 直接调用 `baseline.features.RawDrivers`，不另写 Raw Feature Extraction。103 列及其单位尺度见根 README。`random`、`jepa`、`autoencoder` 复用 baseline 的冻结特征来源；`custom` 要求固定维度、定义、归一化与预处理哈希，仅支持已有缓存。未设置 `feature` 时保留原 `encoder` JEPA 入口和已有 128 维 debug 对照。
- 每个 checkpoint 固定 Provider、列定义、归一化、输入维度、权重与环境文件身份，以及对应 SHA-256。恢复时逐项核对，不允许跨不兼容输入定义继承模型、Router 或 Signature。
- `data.gather_mode: history_and_query_window` 供 Raw 与 Recurrent Encoder 使用。日 Query 读取当日及其之前 90 天，月 Query 读取全月及月初前 90 天；UTC 左闭右开。旧 128 维 Cross Attention 仍使用其历史 Gather 设置。
- `data.baseline_manifest_dir` 和按产品的 `data.cache_paths` 用于重用历史观测 Raw Cache。Simulation 读取固定成员、预聚合环境数据和 5 km NC，特征在每个 batch 内生成。
- `moe_debug.yaml` 可复现原先 128 维 Cross Attention baseline。其第 4 轮 `jepa_loss=0.0142367887`，含方差惩罚的最低总损失在第 3 轮。旧模型支持 `history` 和 `query_window`。设置 `centers` 可重放该 checkpoint 原先的空间选择。新配置默认 `intersects`，读取与矩形有正面积相交的原生像元，每轴完整宽度最多 2°。
- MoE 的正常训练和候选适配均固定 Provider。在线和默认 Cache 用 FP32 生成特征，可独立设置缓存精度；MoE 可用 FP32、BF16 或 FP16。[原 JEPA 训练入口](../encoding/README.md)

## Expert Signature

每个专家和任务保存 \(S_{k,q}=(\mu_{k,q},\sigma^2_{k,q},\rho_{k,q})\)。中心和逐维方差通过有效样本的路由权重更新。用于路由的距离为

\[
d_{k,q}^{\mathrm{legacy}}(X)=\frac{1}{D}\sum_d\frac{(X_d-\mu_{k,q,d})^2}{\sigma^2_{k,q,d}+\epsilon}.
\]

`signature_distance_mode: legacy` 为默认兼容模式。`group_balanced` 先分别计算 Dynamic（0–29）、Continuous Static（30–36）、Categorical Static（37–89）、Annual（90–93）、Query Metadata（94–102）组内逐维平均，再对五组等权平均；其他维度用 `signature_groups` 明确指定不重叠且覆盖全部列的 `[start, stop)` 区间。类别组有 53 维不等于其物理重要性更高。尚无统计量时距离为零，保留可学习路由。累计权重、均值和 M2 在 FP64 中合并及保存，距离在 FP64 计算后转换为路由精度。拆分时平分累计权重与 M2，方差不变。Response Fingerprint 是专家在任务固定训练 anchor 上的归一化输出序列，统计和 anchor 均随 checkpoint 保存。

## 归一化、Loss 与验证

从新模拟清单的有效 Training 标签计算总体矩，Validation 只用于完整评估。按任务归一化后，每条 Simulation 标签以相同权重进入 MSE，混合 batch 不做分产品或分任务平均。训练末尾的部分 batch 按实际容量缩放其 optimizer 目标，epoch 报告汇总真实样本平均值。观测历史配置继续使用其原有的任务与来源 reduction。

| Simulation Training | 样本数 | Mean | Std |
| --- | ---: | ---: | ---: |
| Emission | 67,026,589 | 136.096510 | 329.496064 |
| Uptake | 26,897,039 | −0.606591 | 2.080654 |

验证将预测还原为物理通量并报告各任务和产品的 RMSE、MAE、R²。Simulation 的 Best Checkpoint、ReduceLROnPlateau 和 Early Stopping 共用完整 Validation 的逐样本归一化 MSE。观测验证还支持站点等权指标。

源校准和物理约束默认权重为零。可选源校准按来源和任务在归一化空间计算仿射变换。符号约束用物理零点，惩罚按任务标准差缩放。启用 `physical_response_weight` 时，在线 batch 须包含可信的 `physical_response[task]["reference"]` 和可选 `weights`，形状与 `environment["values"]` 一致。Recurrent 模式的 `[K, driver]` 原生行可被多条 Query 共用，参考值须采用相同布局并对应对这些 Query 预测总和的导数。参考值单位为通量率除以驱动的原始物理单位，输入导数经过冻结 JEPA，再乘任务标准差。

## 训练阶段

1. **Simulation Pretraining** 同时训练共享预测、Router 和专家。TEM 和 MeMo 用原生矩形支持预测通量率。训练按全池不放回的固定 epoch 计划。默认配置用于 monitor-only 对照，独立 Growing 配置启用四候选评估。
2. **Observation Fine-tuning** 用一个阶段训练 MoE。使用 `--checkpoint` 继承已有模型和 Training 归一化，使用 `--resume` 恢复已有微调。`--from-scratch` 随机初始化并标记 `observation_from_scratch`，默认按观测 Training 拟合尺度，也可显式读取 Simulation Training 的标签统计。模拟和历史观测 Replay 各自配置 `training.finetune.replay.simulation` 与 `replay.observation` 的 `weight`、`sources` 和可选 cache 参数，默认关闭。用已有观测 checkpoint 微调新数据时，指定新的 `data.observation_cohort`，历史观测 Training 由该 checkpoint 的清单继承。`distillation_weight` 默认是零，启用后使用阶段入口快照在当前 Training Query 上蒸馏。Teacher 与自己的拓扑一起随 checkpoint 保存。
3. **Expert Growth** 在观测阶段经过 optimizer warm-up 后，用固定 Training Probe 的 MSE 监测。多个窗口的相对改善不足时启动评估。默认启用 `growth.proposal_screening`，按样本量、时间段、环境上下文、残差同号率和环境离散度筛选候选。最近的输入 Signature 确定 Parent。

设置 `training.finetune.growth.proposal_screening: false` 时，每个有有效标签的任务取平方残差最大的 `ceil(n × candidate_fraction)` 条难例，保留全部诊断。只要求有可用的父专家、有限的距离和误差统计、可用的专家容量与评估预算。按难例平均平方残差选出一个任务，候选默认使用完整 Training Probe。监测的 `min_samples`、验证和历史样本下限及所有接纳条件继续生效。缺少该字段的旧配置和 checkpoint 沿用原筛选逻辑。

`training.finetune.growth.parent_selection` 默认是 `nearest`，沿用最近 Signature。设为 `all` 时，最近匹配只用于诊断。每轮从同一 Live 模型独立分裂全部 K 个父专家，三个 Fixed-K 对照各训练一次。每个分裂单独执行原接纳检查，通过者中联合验证探针 MSE 最低的一个获得该轮预留的新专家 ID。全部失败时保留 Live。每轮只消耗一次 Growth 评估预算，实际候选更新步数为 `(3 + K) × candidate_steps`。

全父专家模式下，`metrics.jsonl` 的 `growth` 事件按父专家顺序保存 `parent_candidates`。其中 `passed` 表示符合接纳条件，`selected` 表示实际接纳。`gain_vs_live` 和 `gain_vs_best_fixed` 均为对照 MSE 减候选 MSE。接纳的收益基准保持为最佳 Fixed-K。全部失败时，单轮摘要展示损失最低的失败候选，`decision.selected_parent_expert_id` 为空。

在 `training.finetune.growth` 下可分别开启以下三个选项，旧配置和 checkpoint 默认均关闭。

- `hard_sample_training` 复用 Live 监测时选出的目标任务难例。按平方归一化残差降序固定探针位置，记录在 `proposal.hard_indices`，恢复待评估的提议时沿用这些位置。三个固定对照和每个分裂候选按相同顺序循环训练，步数由 `training.finetune.candidate_steps` 指定。优化完整 MoE 损失，`hard_training` 记录训练后联合预测与单个专家的误差。候选验证仍使用完整 Validation Probe。
- `independent_child_signature` 先在训练探针上检查两任务的预测和父子路由均分，再还原父专家的统计历史并清空子专家的权重、均值和 M2。按任务掩码和软路由权重更新子专家。未见任务的 Signature 保持未初始化，距离惩罚为零。接纳后恢复所有专家的联合更新。
- `require_live_improvement` 额外要求 Growing-K 的联合验证探针 MSE 严格低于 Live。未满足时记录 `no_live_improvement`。

`growth.mode: fixed` 保持固定 K；`monitor` 正常训练并记录探针，默认不提出候选；`evaluate` 在明确配置 plateau 和接纳阈值后比较 Router-only、Fixed-K Expert+Router、普通 Fixed-K Continued Training、Growing-K 四个独立候选。四者从同一个 Live checkpoint 出发，用同一固定 Training Probe、optimizer steps、样本预算、Validation 成员、Replay/蒸馏配置，并分别记录参数数、耗时和样本哈希。Fixed-K Continued 复制 Live optimizer 动量到独立 optimizer，其他候选用新 optimizer；四者互不修改 Live 状态。Growing-K 仅更新新增专家及其 Router 分支；已有专家和启用的 Shared Predictor 冻结。拆分时 Parent 与 Child Router mass 各减去 `log(2)`，Signature weight 与 M2 各平分，瞬时预测保持一致。

接纳需要目标任务相对所有 Fixed-K 对照达到预设最小效应量、配对样本支持、复杂度惩罚后仍占优，且已有任务、各产品及每个可用历史 manifest 的 Validation 退化不超阈值。非有限梯度或新专家无使用率则拒绝。历史阶段各自使用固定 Validation 面板，分别保存任务、产品和来源指标。候选训练只用 Training，Testing 只在选型后通过独立评估入口读取。拒绝保留 Live 模型、optimizer、Signature 和 RNG。接纳迁移旧参数与新分支 optimizer state，并保存持久 Expert ID、父子关系、证据、Cooldown 和监测状态。`max_experts`、`max_growth_evaluations` 和 `candidate_max_batches` 限制成本。观测和 Growing Simulation 的初始阈值列于下文，可用正式训练的候选记录评估其有效性。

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

## Simulation 固定划分与覆盖

| 产品 | 可映射有效 Training | 实际 Training | 固定 Validation | 保留位置 Training／Validation |
| --- | ---: | ---: | ---: | ---: |
| TEM Daily | 670,191,152 | 67,026,589（10.0011%） | 120,050（每位置最多 2 日） | 60,032／60,025 |
| TEM Monthly | 24,617,088 | 24,617,088 | 60,336（每位置 1 月） | 60,336／60,336 |
| MeMo Monthly | 2,279,951 | 2,279,951 | 11,943（每位置 1 月） | 11,943／11,943 |

三产品在各角色均覆盖全部可映射的合法位置。Training 和 Validation 使用各产品的不重叠年份，模拟阶段只创建这两个角色。清单按原生位置、时段与已转换标签发布，保存成员文件 SHA-256。seed 42 生成全池排列，每个 epoch 取互斥的 200 万成员，末轮取余数。批处理在轮内最多 64 批的块中将相邻的同年 Query 放在一起并打乱批序。已提交的检查点保留当前轮顺序 SHA-256、批游标、累计访问数量、优化器及 RNG。验证使用相同的固定成员和顺序。

| 产品 | 无映射 Training | 无映射 Validation |
| --- | ---: | ---: |
| TEM Daily | 2,416,528（3.48%） | 4,290（3.45%） |
| TEM Monthly | 875,976（3.44%） | 2,147（3.44%） |
| MeMo Monthly | 0 | 0 |

TEM Daily 和 TEM Monthly 的原生经纬度均表示西南边界，两轴各加 0.25° 得到 Query 格心。月文件的 90° 行是空填充。五个相隔多年的月份逐格对照后，两个产品的有效掩膜均一致。MeMo 原生轴已经是格心。独立 GDAL 投影和原始 GeoTIFF 掩膜复核覆盖 74,426 个合法矩形。

5 km NC 收录六项 SoilGrids 共同有效的像元。TEM Daily 无映射的 2,145 个位置中，28 个超出栅格，1,972 个六项均缺，133 个缺至少一项，12 个六项分别存在但无共同有效像元。TEM Monthly 无映射的位置有 2,147 个。两产品各有 2,137 个无映射位置位于 |纬度| ≥60°。尼加拉瓜两个内陆格主要缺 Bd。 [全球图](runs/simulation-coverage-performance-v2/audit/coverage-global.png) · [区域放大](runs/simulation-coverage-performance-v2/audit/coverage-regions.png)

TEM Daily 无映射 Training 标签有 181,039 条为正排放。最高值 132.7 mg CH₄ m⁻² day⁻¹，原训练集第 95 百分位为 614。获批排除后，Training 中位数由 42.2 增至 46.1，零值由 17.64% 降至 14.94%。正式清单有 93,923,628 Training 和 192,329 Validation，规划 47 轮、45,882 次 optimizer 更新。完整清单保留，筛选后的位置、时段和标签仍可追溯到原始成员。 [正式清单与统计](runs/simulation-nc-covered-v1/statistics.json) · [完整审计](runs/simulation-coverage-performance-v2/audit/coverage.json) · [排除位置](runs/simulation-nc-covered-v1/exclusions/audit-unmapped-locations.csv)

## 预聚合环境产品

统一入口为 `preprocessing.rectangular_environment`。在完整环境 NC 的可用日历上，按和 TEM、MeMo 相同的矩形范围计算空间聚合。ERA5 对相交的原生 0.25° 格点每变量、每天等权。SoilGrids 用相交的 5 km 原生像元逐变量取均值，粗静态类别按有效格点计比例。在紧凑 NC 覆盖之外所需的原生值只在这次预处理读取。网格索引为缺少有效 NC 映射的位置标记 `-1`。

产品位于 `/common/users/rd1281/methane_data/environment/` 下的 `environment_05deg_v1` 与 `environment_1deg_v1`。各目录保存位置优先的 `dynamic.npy`、60 列 `static.npy`、年度浓度、对应 validity mask、日期和网格索引。训练使用原 RawDrivers 计算 Current、History 1–7 和 History 8–90 的统计量。年度变量按可见的已结束自然年使用。AE 继续读取原 5 km 环境 NC 和原冻结权重。

| 分辨率 | Dynamic | Static | 年度浓度 | NPY 逻辑大小 |
| --- | ---: | ---: | ---: | ---: |
| 0.5° | 65,867 × 17,167 × 5 | 65,867 × 60 | 47 × 2 | 23.77 GB |
| 1° | 17,826 × 17,167 × 5 | 17,826 × 60 | 47 × 2 | 6.43 GB |

两套产品均覆盖 1979-01-01 至 2025-12-31。一次性预处理使用 NC 中的 245,724 个原生 ERA5 格点，并从原始文件读取额外 48,141 格。所有可用矩形的五项逐日动态均有至少一个有效原生格点。静态场保留缺测标志，例如 0.5°／1° 的 `clelev` 分别有 5,531／1,473 个位置缺失。两套产品累计预处理用时 23 分 36 秒。`metadata.json` 列出各文件大小、SHA-256 和逐变量覆盖。

```bash
./run_simulation.sh environment --workers 6
./run_simulation.sh environment --verify
```

预处理按时间块写入可恢复的顺序文件并校验，完成后按位置生成连续历史数组。中断后执行同一生成命令即可继续。正式 checkpoint 保存清单和预聚合环境产品身份。

### 预聚合后的验收

78 个真实产品 Query 和两个完整环境日历探针共比较 8,240 个特征值。Raw103D 最大绝对差为 3.58e-7，日尺度的有效掩膜和按 FP32 比较的空间均值一致。正式三产品面板包含跨年历史、闰日、长短月份、沿海、高纬和部分缺土像元。 [逐特征误差](runs/simulation-rectangular-environment-v1/consistency/raw-consistency.csv)

RTX 5000 Ada 上以 batch 2048、4 workers、prefetch 2、micro-batch 1024 测试。矩形 NPY 通过随机访问提示减少短窗口预读。12 批同成员的 Raw-only 为 4,724.8 样本/s，AE-only 为 880.6 样本/s，完整 135D 从原生读取的 252.9 提升至 720.5 样本/s。混合 Validation 达到 826.6 样本/s。完整路径的 Training DataLoader 平均等待为 2.38 秒，CPU 峰值 6.42 GiB，CUDA 峰值分配 2.27 GiB，GPU 利用率 16.2%。 [分阶段 Benchmark](runs/simulation-rectangular-environment-v1/benchmark-summary.csv)

各产品另用 8 批配对测试完整 135D。TEM Daily 从 254.6 提升至 764.9 样本/s，TEM Monthly 从 274.0 提升至 721.3，MeMo 从 307.2 提升至 793.9。混合面板的 5 km NC 读取仍占主要时间。NFS 计数按挂载统计，会随页缓存及共享 I/O 负载变化。固定同一批 32,768 个成员与 16 次 optimizer 更新时，8192 读取批得到 742.7 样本/s，2048 读取批为 720.8。CPU 峰值由 6.24 增至 8.35 GiB。正式配置使用 2048。

系统调用跟踪核对了 247 个原始环境文件，矩形训练诊断运行只读取预聚合环境和 5 km NC。三产品短跑的冻结 Encoder、Validation 状态、checkpoint 恢复及成员顺序均通过。全仓 CUDA 回归 165 项通过。按实测混合面板外推，每轮 200 万条约 46.3 分钟，完整 Validation 约 3.9 分钟，47 轮总计约 39.25 小时。 [文件访问核对](runs/simulation-rectangular-environment-v1/io-verification.json) · [GPU 短跑](runs/simulation-rectangular-environment-v1/gpu-smoke/correctness.json)

## 观测划分和 Replay

- `observation_split_mode: temporal` 在每一个 FLUXNET 站按日、每一个 Chamber 站按去重后的月对有效标签排序。同一个日期或月份的记录一起进入一组。有至少三个时段时站内按连续的约 60% / 20% / 20% 划分，按有效时段数取整并保证各集合都有时段。各站时间边界独立。默认 `observation_short_sites: train_only` 将一至两个有效时段的站点留在 Training。可选 `train_validation` 对两个时段各留一个训练和验证，或设为 `exclude`。可用 `observation_split_mode: spatial` 恢复按站点末次记录时间排序的 Site Split。
- 同一标签或精确 Query 的跨集合副本保留在最严格的留出集合。单站时间支持有重叠时数据审计报错。审计记录各集合站点数、重叠站点、最近大圆距离、共享空间块和研究编号。站内划分的相同站点最近距离可为零。
- `data.split_seed` 控制划分随机性，`training.common.training_seed` 控制训练随机性。默认 v3 清单在 `moe/runs/splits-v3`。启动时核对清单哈希、分区角色、成员数及相应源文件版本。v2 清单留在历史目录。
- 初始微调使用 `initial_observation.json`。新 cohort 设置 `training.continual.data.observation_cohort` 和数据范围。时间模式下同站新批次须晚于已冻结记录，空间模式下历史站点沿用原集合。两种模式都保护原 Testing 标签和 Query。Replay 监督来自冻结的历史 Training，历史 Validation 单独供 Growth 验收，Testing 保留在原清单。
- 离线审计按来源和划分报告原始量、有效量、正负零、缺测、过滤原因及分布。Simulation 统计记录原始槽位和缺测、逐年成员、位置覆盖、实际抽样比例、计划 steps 以及按产品和任务的精确 Training 矩。

## 配置和启动

在仓库根目录运行，需要项目的 `fm` 环境和 [encoding/requirements.txt](../encoding/requirements.txt) 中的依赖。

默认 [moe.yaml](configs/moe.yaml) 使用固定 K=4 的 monitor-only 训练，Batch 2048，四个 CPU reader，prefetch 2、pinned memory 和 Encoder micro-batch 1024。AdamW 的学习率为 `3e-4`，weight decay 为 `1e-4`，MoE 为 BF16，Encoder 为 FP32。ReduceLROnPlateau 的 factor 是 0.5，scheduler patience 为 2，Early Stopping patience 为 5，训练和采样 seed 均为 42。每轮完整评估固定 Validation，关闭持久化特征缓存、Replay 与 Distillation。

```bash
conda activate fm
./run_simulation.sh prepare
./run_simulation.sh coverage
mkdir -p log
nohup ./run_simulation.sh train > log/moe-simulation.log 2>&1 &
```

中断后恢复同一运行目录。

```bash
nohup ./run_simulation.sh resume >> log/moe-simulation.log 2>&1 &
```

`prepare` 打印原文件、输入统计、逐年计数和训练计划，同时更新 `statistics.json` 和 `statistics.csv`。预训练每 100 次成功的 optimizer 更新保存 `last.pt`，完整验证后保存指标及最佳权重。可在 `train` 或 `resume` 后传入相同的自定义运行目录。使用 `SIMULATION_CONFIG` 可指定配置，`coverage` 核对正式清单的覆盖报告。观测可独立运行 `python -m moe.train --config moe/configs/moe.yaml --stage finetune --prepare-data`。

### FLUXNET + Chamber 正式微调

使用固定 Temporal Manifest 和 Simulation 最佳 checkpoint 的完整权重、135D Provider 与标签归一化。最多 100 轮，每轮扫描完整 Validation。最低 Validation MSE 选出 `best.pt`，相对上一次显著改善的绝对降幅需大于 `min_delta=0.0001` 才清零早停计数。连续 5 轮未达到该幅度时结束。Growth 接纳沿用同一早停计数和当前 optimizer 学习率。完整 Validation 同时用于 ReduceLROnPlateau。

| Growth 参数 | 观测值 | 用途 |
| --- | ---: | --- |
| warm-up / 检查间隔 / plateau | 60 步 / 30 步 / 3 次 | 训练探针损失相对改善连续低于 1% 时评估 |
| cooldown / 专家上限 / 比较上限 | 100 步 / 8 / 4 | 控制候选频率和总预算 |
| 难例比例 / 每任务最小支持 | 25% / 128 | 用任务残差最大的成员提出候选 |
| 时间窗口 / 地点 / 环境离散比 / 残差同号率 | ≥3 / ≥3 / ≤1.25 / ≥60% | 要求难例跨时间和地点，且存在一致的误差方向 |
| Validation 与历史组最小支持 | 128 | 核对目标任务和受保护组的样本支持 |
| 最小 MSE 改善 / 每个新增参数惩罚 | 0.0001 / 1e-8 | Growing-K 的总体和目标任务 MSE 须优于最强的 Fixed-K 对照，且总体收益覆盖复杂度惩罚 |
| 历史及非目标组 MSE 增量上限 | 0.025 | 保护继承的 Simulation Validation 探针及当前 Validation 的分组表现 |
| 配对改善比例 / 新专家平均 Router 权重 | >20% / ≥0.005 | 要求总体和目标任务有足够样本改善，新专家在目标任务上确实获得路由 |
| 每候选更新 / 学习率 | 16 / 1e-4 | 四个对照使用相同的固定 Training 成员与更新预算 |

Growth 使用独立的固定 Validation Probe 比较候选。整体和目标任务配对胜率分别以各自 MSE 最小的 Fixed-K 为对照，记录中的 `comparator_id` 标明所用候选。候选从 Live optimizer step 继续温度日程，验证使用 Live 温度。Fixed-K Continued 复制 Live optimizer moments，四支共享配置的 Candidate LR。训练记录包含实际 LR、首末温度和 Signature 更新的专家 ID。继承 Simulation checkpoint 时，历史探针覆盖三个模拟产品。四候选共享本次在线编码的探针特征。`before-*.pt` 记录待评估的提议，`birth-*.pt` 记录已接纳的新拓扑。正式续训读取同一目录的 `last.pt`。

正式清单有 28,267 条 Training、9,229 条 Validation。真实 RTX 5000 Ada 短跑从同一清单抽取 48 条 Training、24 条 Validation，完成两轮完整面板验证和四候选评估。从第 1 步恢复后，第 3 步的模型、optimizer、scheduler 与 RNG 逐位复现。短跑采用较大的 min_delta 和 patience 1 验证早停，Validation 选出的 best 为第 2 轮。 [GPU 验收](runs/growth-gpu-2026-12-09/observation-panel/verification.json)

```bash
conda activate fm
mkdir -p log
nohup python -u -m moe.train --config moe/configs/moe.yaml --stage finetune \
  --checkpoint moe/runs/simulation-global-physics-nc-covered-v1/best.pt \
  > log/moe-observation-finetune.log 2>&1 &
```

中断后恢复。

```bash
nohup python -u -m moe.train --config moe/configs/moe.yaml --stage finetune \
  --resume moe/runs/observation-global-physics-growth-v1/last.pt \
  >> log/moe-observation-finetune.log 2>&1 &
```

训练结束后，以 Validation 选出的 checkpoint 评估 Testing。

```bash
python -m moe.evaluate --config moe/configs/moe.yaml --device cuda --batch-size 512 \
  --checkpoint moe/runs/observation-global-physics-growth-v1/best.pt
```

### Observation Raw103D 缓存与无预训练对照

每个 Observation epoch 使用 `training_seed + epoch` 生成独立的 Training 排列。DataLoader worker 使用自己的 generator，checkpoint 保存成员与排列摘要、轮次及已提交 batch 游标。旧 checkpoint 可在完成轮次后进入新的采样流程。旧版在轮内缺少可核验的排列，精确续训应从可信的边界开始。

Growth 的 Observation Probe 在每个产品内给每个站点分配样本，再按站点可用的成员数分配剩余预算。每站按年月和标签排序后在等份内抽样，固定使用 `training_seed + 1` 和 `training_seed + 2`。正式 Training Probe 保持 3,691 条，Validation Probe 保持 5,133 条。两者分别覆盖 FLUXNET 的全部 31 个站点，以及 Chamber 的 982 个 Training 站点和 379 个 Validation 站点。

在仓库根目录执行缓存命令。该命令直接运行现有 Online RawDrivers，将全部 Point Query 的 FP32 特征写入 `training.finetune.data.observation_raw_cache`。可重复执行以验证并复用已生成的缓存。缓存键包含经纬度、空间宽度及 UTC 起止时间，身份校验涵盖列顺序、归一化、环境源和精度。当前保存 45,742 行，净特征载荷 17.97 MiB，含 SQLite 索引和元数据共 26.71 MiB。

```bash
conda activate fm
python -m moe.train --config moe/configs/moe.yaml --stage finetune --build-cache
```

训练和 Testing 读取同一份 Raw103D。缓存未命中的 Query 使用在线 RawDrivers。将 `observation_raw_cache` 设为 `null` 可全程使用在线 RawDrivers，Testing 也支持 `--online-raw`。Point 和 Temporal 的冻结 Encoder 仍从 5 km NC 或原址 Point Fallback 准备输入，在 GPU 在线生成 embedding。正式配置每次拼接 Raw103D 与 Temporal Physics AE32D。切换冻结 Encoder 可以复用 Raw103D，已有 MoE checkpoint 仍要求匹配原 Encoder 导出及权重。新的 Testing 输出记录模型与 Encoder 的来源、权重身份、epoch、batch size 和精度。

在 RTX 5000 Ada 上，以同一初始权重和成员顺序完成一个 56 更新的真实 epoch，batch 512，4 个 persistent workers。两条路径的最终模型、optimizer、scheduler、RNG 和 Validation 分数逐位一致。缓存构建 289.26 秒，启动时校验源身份并装载缓存约 2.37 秒。

| 实测项目 | 在线 Raw103D | 缓存 Raw103D |
| --- | ---: | ---: |
| Training 秒 / 样本每秒 | 903.38 / 31.29 | 5.11 / 5,528.47 |
| Validation 秒 / 样本每秒 | 61.09 / 151.07 | 2.15 / 4,302.48 |
| 整轮入口墙钟，含初始化和保存 | 968.14 秒 | 13.76 秒 |
| AE 输入准备，Training / Validation 的 worker 累计 | 18.07 / 3.75 秒 | 16.99 / 4.18 秒 |
| AE 在线 GPU 编码，Training / Validation 的 CUDA 计时 | 0.378 / 0.055 秒 | 0.396 / 0.048 秒 |

缓存路径在 Training / Validation 的查键和拷贝分别累计 0.133 / 0.028 秒。两次完整扫描的 Point Fallback 使用已有像元年条目。正式尺寸的额外 Growth 试算中，3,691 条训练探针用时 3.55 秒，四支共 64 次候选更新与验证用时 37.82 秒，后者含 36.65 秒的当前和历史验证特征准备。历史验证中 6,144 条 Simulation 矩形使用预聚合 Raw，并在一次比较内共用编码结果。

新 MoE checkpoint 刷新固定 Anchors 上的专家响应。旧正式 `best.pt` 和 `last.pt` 对应的修正诊断包含 Anchors、mask、归一化响应、物理单位响应及源 checkpoint SHA-256。 [Best 指纹](runs/observation-task5-fingerprints/observation-best-fingerprints.npz) · [Last 指纹](runs/observation-task5-fingerprints/observation-last-fingerprints.npz)

#### Without Simulation Pretraining

这组对照随机初始化 K=4 的 MoE，沿用正式 Observation 的网络结构、划分、seed 42、batch 512、初始 LR `3e-4`、100 轮上限、早停及 Growth 阈值。输入为共享缓存的 FP32 Raw103D 和在线冻结 Temporal Physics AE32D。与原正式实验的流程差异包括确定的独立 epoch 排列、按站点分层的固定 Probe，以及对应修正后的增长对照。

`--label-normalization-manifest` 仅读取清单内由 Simulation Training 计算的两组标签尺度，也可通过 `training.finetune.label_normalization_manifest` 指定。MoE 和 Router 随机初始化，Signature 和 Fingerprint 从空状态开始。该清单只记为标签统计来源，Growth 的历史分区为空，非目标组保护应用于当前 Observation Validation。省略该参数可用 Observation Training 拟合尺度，此时两个任务的相对标准化 Loss 尺度会改变。恢复从 checkpoint 验证原先的归一化来源。

```bash
conda activate fm
run_dir=moe/runs/observation-global-physics-from-scratch-sim-scale-v1

python -u -m moe.train --config moe/configs/moe.yaml --stage finetune --from-scratch \
  --label-normalization-manifest moe/runs/simulation-nc-covered-v1/simulation.json \
  --output-dir "$run_dir"

python -u -m moe.train --config moe/configs/moe.yaml --stage finetune \
  --resume "$run_dir/last.pt"

python -m moe.evaluate --config moe/configs/moe.yaml --device cuda --batch-size 512 \
  --checkpoint "$run_dir/best.pt" > "$run_dir/testing.json"
```

#### 仅专家的观测 MoE

[独立配置](configs/observation_experts_only.yaml) 使用 `shared_enabled: false` 和 `expert_hidden_dims: [32]`。每个专家用 `Linear(135, 32) → GELU → Linear(32, 2)` 输出 Emission 和 Uptake。预测为 `Σ_k π_qk e_qk`。K=4 时专家共 17,672 个参数，两个任务的 Router 共 1,088 个参数。没有共享预测器参数，配置中的 `shared_hidden_dims` 不生效。

训练从随机权重开始。配置中的 `label_normalization_manifest` 只提供对照组使用的标签尺度。Growth 使用 `evaluate`，每次比较四个候选，每个候选更新 16 步。分裂时复制的专家输出与父专家相同，两者各获得原路由概率的一半。

```bash
conda activate fm
cfg=moe/configs/observation_experts_only.yaml
out=moe/runs/observation-global-physics-experts-only-v1
python -u -m moe.train --config "$cfg" --stage finetune --from-scratch --output-dir "$out"
python -m moe.evaluate --config "$cfg" --device cuda --batch-size 512 \
  --checkpoint "$out/best.pt" > "$out/testing.json"
```

本次 seed 42 的最佳轮为 34，第 39 轮早停。[完整测试](runs/observation-global-physics-experts-only-v1/testing.json) 的 FLUXNET 和 Chamber R² 分别为 0.7452 和 0.2823。[Growth 记录](runs/observation-global-physics-experts-only-v1/growth_history.json) 中 12 次平台期触发都未通过难例残差同号率门槛，最终 K=4。[训练与验证曲线](runs/observation-global-physics-experts-only-v1/loss_curves.png) 使用逐轮 `data_loss` 及分任务 `normalized_loss`。

### Growing Simulation 正式配置

独立的 `moe_simulation_growth.yaml` 使用现有 93,923,628 条 Training、192,329 条固定 Validation、135D 在线特征和标签尺度。主训练保持每轮 200 万条、batch 2048、seed 42 的无放回计划。Growth 检查发生在每轮 Training 完成后。接纳后的模型参加当轮的完整 Validation，由该结果驱动早停、scheduler 和 best checkpoint。

Growth 从每个冻结分区的全局 rank 独立均匀抽取 12,288 条，沿用同一成员和有界 locality 排序。Training 与 Validation 探针内均含三个产品。候选仅在 Training 探针训练，比较时保护完整任务和各产品的 Validation 探针指标。一次检查内在线编码的探针向量在内存中供四个候选共享。候选的读取、训练样本和更新单独记录。主训练 sampler 的轮序、成员哈希、已访问数量和批游标在增长前后都来自原主训练。

Simulation 的 warm-up 为 977 步，监测至少相隔 900 步，连续 3 次相对改善低于 0.5% 才评估。冷却为 1,954 步。专家上限为 8，最多进行 4 次比较，每个候选训练 12 步，学习率为 `1e-4`。Simulation 的残差同号率下限为 51%，分组 MSE 退化上限为 0.015。其余初始支持、结构、收益和使用率阈值与观测表相同。一次完整比较消耗 98,304 次候选训练样本访问和 48 个候选更新。探针规模、样本数、耗时和决策写入增长事件。

正式探针覆盖三个产品各自分区的全部年份。RTX 5000 Ada 复测单次训练探针耗时 35.7 秒，包含四候选完整比较为 70.8 秒，CUDA 峰值分配约 2.26 GiB。第 46 轮模型的排放难例同号率为 51.5%，满足 Simulation 的提议门槛，随后在 Validation 收益检查中拒绝。按每轮一次探针和最多四次比较外推，全程约增加 30 分钟，读取耗时随 NFS 状态变化。 [正式探针开销](runs/growth-gpu-2026-12-09/simulation/production-probe-cost.json)

另用三产品真实面板做了三轮短跑。诊断阈值下第 4 个主训练 step 接纳第 5 个专家。接纳前和出生 checkpoint 均可恢复相同模型、optimizer、scheduler、RNG 与采样游标。拒绝路径与 Fixed-K 对照逐位相同。全仓 CUDA 回归 176 项通过。 [三产品 GPU 验收](runs/growth-gpu-2026-12-09/simulation/verification.json)

```bash
conda activate fm
mkdir -p log
SIMULATION_CONFIG=moe/configs/moe_simulation_growth.yaml \
  nohup ./run_simulation.sh train moe/runs/simulation-global-physics-growing-v1 \
  > log/moe-simulation-growing.log 2>&1 &
```

中断后恢复。

```bash
SIMULATION_CONFIG=moe/configs/moe_simulation_growth.yaml \
  nohup ./run_simulation.sh resume moe/runs/simulation-global-physics-growing-v1 \
  >> log/moe-simulation-growing.log 2>&1 &
```

### 预聚合之前的 RTX 5000 Ada 验收

`fm` 的真实 CUDA 短跑使用三个产品的 96 条 Training、36 条 Validation，batch 24。第 1 步保存并恢复后的模型、optimizer 和轮内顺序与连续短跑逐位一致。Validation 前后模型、Router、Signature 一致，冻结 Encoder 的参数与 buffer 一致。短跑 MSE 为 Training 3.03112、Validation 0.149879，K 保持 4。检查点、每产品与任务指标及曲线见 [真实短跑](runs/simulation-global-physics-gpu-validation/continuous/metrics.jsonl)。

6 个真实观测点覆盖 NC、部分土壤缺失的原址 fallback 和全部土壤缺失的原址 fallback。在线 Raw 与历史 FP16 Raw Cache 的最大绝对差是 0.000962，在线 embedding 与对应观测下游缓存的差是 0.000280。13 个真实矩形的 Raw 与原生直读一致，embedding 与独立 `FrozenQueryEncoder` 的最大绝对差是 0.000385。该矩形面板涉及 1,677 个像元与 Query 的组合，实际只计算 1,254 个独立像元年，并从原 ERA5 文件读取紧凑 NC 索引之外的 9 个原生 ERA5 像元年。全仓 CUDA 回归 161 项通过。 [逐项验收](runs/simulation-global-physics-gpu-validation/correctness.json)

| Batch | TEM Daily 样本/s | TEM Monthly 样本/s | MeMo Monthly 样本/s |
| ---: | ---: | ---: | ---: |
| 512 | 23.14 | 23.85 | 19.44 |
| 1024 | 41.90 | 45.96 | 26.48 |
| 2048 | 72.12 | 65.87 | 42.52 |
| 4096 | 89.62 | 84.61 | 63.39 |

端到端结果包含两批有映射的真实成员，使用 4 个 reader、prefetch 1、pinned memory 和 1024 像元的 GRU micro-batch。CUDA 峰值分配为 1.94–3.38 GiB，峰值保留为 10.39–11.48 GiB，全部批量完成。环境读取和 DataLoader 等待占主要时间。首轮 2048 外推每 200 万条 Training 约 8.02 小时，按完整名义样本数计算 Validation 约 1.38 小时，遍历 Training Pool 约 16.24 天，计入 49 次 Validation 约 19.06 天。外推使用有映射面板的实测速率。 [历史分阶段 CSV](runs/simulation-global-physics-benchmark/benchmark.csv)

2048 的四批复测覆盖各产品的首末 Training 年份，分别包含 7,544、7,536、5,944 个不同矩形。三个面板都有含部分或全部土壤变量缺失的原生 5 km 像元，矩形本身均有可编码像元。三产品实测 Training 为 68.81、68.10、84.54 样本/s，Validation 为 131.16、78.85、48.62 样本/s。按完整名义计数外推，单轮 Training 约 8.06 小时，Validation 约 0.55 小时，遍历 Training Pool 加上 49 次 Validation 约 17.45 天。两次验证面板外推差异反映了年份、位置和并行读入造成的吞吐波动。 [复测 JSON](runs/simulation-global-physics-benchmark-2048-recheck/benchmark.json) · [分阶段 CSV](runs/simulation-global-physics-benchmark-2048-recheck/benchmark.csv)

预聚合前的在线路径利用覆盖审计生成的矩形像元索引，并合并 Raw 与 AE 的共同 ERA5 请求。相同 B2048 混合面板上，Raw 217.8、AE 692.8、完整 135D 206.1 样本/s，完整路径优化前为 104.7。DataLoader 主进程平均等待由 19.0 降至 9.4 秒。正式训练仍读取该空间索引，将其身份写入 checkpoint。 [优化前分解](runs/simulation-coverage-performance-v2/profile-before/benchmark.json) · [优化后分解](runs/simulation-coverage-performance-v2/profile-after/benchmark.json)

| 同成员的 2048 批量，样本/s | Training 优化前 → 后 | Validation 优化前 → 后 |
| --- | ---: | ---: |
| TEM Daily | 68.81 → 241.03 | 131.16 → 372.43 |
| TEM Monthly | 68.10 → 233.85 | 78.85 → 260.62 |
| MeMo | 84.54 → 260.48 | 48.62 → 171.62 |

12 批同成员混合面板上，4 个 reader、prefetch 1、2 和 4 分别达到 234.8、246.2 和 256.6 样本/s，8 个 reader、prefetch 1 为 115.2 样本/s。16 个 reader 在 570 秒内未完成。512、1024 和 2048 像元的 Encoder micro-batch 吞吐接近。推荐保留 optimizer batch 2048，使用 4 个 reader、prefetch 2、pinned memory 和 micro-batch 1024。混合 Validation 在该配置下实测为 305.8 样本/s。按假设筛后的计数外推，每轮 200 万条 Training 约 2.26 小时，Validation 约 10.5 分钟。47 轮约 4.76 天，实际速度随 NFS 负载变化。 [参数扫描和读放大统计](runs/simulation-coverage-performance-v2/benchmark-summary.csv)

优化版在三个产品的 13 个真实矩形上逐元素复现了旧 135D 特征，和独立 `FrozenQueryEncoder` 的最大差为 0.0003854。三个产品的真实 GPU 短跑中，模型、optimizer 和成员顺序在中断恢复后与连续训练逐位一致。校验了冻结 Encoder 和 Validation 状态。全仓 CUDA 回归 162 项通过。 [优化版验收](runs/simulation-coverage-performance-v2/gpu-smoke-check/correctness.json)

```bash
python -m moe.simulation_benchmark profile --config moe/configs/moe.yaml \
  --coverage-dir moe/runs/simulation-nc-covered-v1/coverage \
  --output-dir /tmp/methane-simulation-profile --workers 4 --prefetch 2 \
  --batch-sizes 2048 --batches 12 --optimize
```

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

其余三组将 `--model` 改为 `raw_mlp`、`raw_deep_mlp`、`parameter_matched_mlp`，使用相同产品与预算。同成员架构对照使用历史观测分区。独立 Testing 使用 `python -m moe.evaluate --config <feature-config> --checkpoint <run>/best.pt`。Growth 评估前须在配置中定标 `min_relative_improvement`、`min_effect_size`、`complexity_penalty`、`max_historical_degradation`、`min_improved_fraction` 及必要支持阈值；当前 `null` 值不会触发正式自主接纳。

### Embedding Cache

配置 `data.cache_path` 为目录，`data.cache_dtype` 默认 `float16`。 `data.cache_export` 独立控制离线推理，含 `batch_sizes`、`block_rows`、`block_rows_by_product`、`num_workers`、`prefetch_factor`、`pin_memory`、`precision` 及 reader cache 上限。构建与恢复使用同一个命令。

~~~bash
python -m moe.train --config <observation-feature-config> --stage finetune --build-cache
~~~

完成后设 `data.embedding_mode: cached` 开始相应阶段。构建只覆盖该阶段的固定 Training 和 Validation，可将多个阶段的 Query 存到同一兼容目录。不同历史池可在 `replay.simulation.data`、`replay.observation.data`、`growth_validation_data` 指定 `embedding_mode`、`cache_path`、`cache_dtype`。

按年分片的 SQLite 缓存仍可构建和续写。JEPA 模式的冻结推理继续复用 Daily Spatial Embedding；Raw 模式直接用 baseline 的提取器和原有 Raw Cache。历史观测 Raw Cache 用 `baseline_manifest_dir` 核对对应成员。

在 RTX 5000 Ada 节点上推荐 4 个专用 Cache reader、每 worker 预取 1 块与 32 MiB NetCDF chunk cache。默认推理 batch / 读取块分别为 TEM 日 512 / 1,024、TEM 月 128 / 256、MeMo 月 64 / 192、FLUXNET 256 / 256、Chamber 128 / 128。较小的月度读取块让预取 worker 更容易并行。默认用 FP32 计算后存为 FP16。真实样本上 FP16 单独量化的最大绝对误差约 0.00055，使用 BF16 计算约 0.019。每个完整 TEM 日序列上的跨批复用可把空间日编码从 4,505 次降到 455 次。

构建按 `cache_chunk_rows` 提交并记录游标。每个分片的唯一键数、显式空值数和内容校验和在同一 SQLite 事务更新。续建核对实际文件、SQLite `quick_check`、键结构、向量内容以及游标的分片记录。发现缺失、损坏或回退的年份时重建该年，损坏文件保留 `.damaged-*` 后缀，完整分片继续复用。实际权重、原生驱动、Gather、Collator、批量编码、运行库、推理设备和批大小设置都进入 provenance。新版本或影响数值的设置变化使用独立 Cache 目录。调整 reader worker、预取和 reader cache 上限可继续沿用原目录。

按全量 Training 和 Validation 的 902,238,273 个标签各存一个 64 维向量估算，FP32 为 231.0 GB，FP16 为 115.5 GB。三个真实分片面板测得含 SQLite 页面和 Query 键的空间约 215–246 B/标签，按产品数量加权约 195 GB，正式运行应为 SQLite 页增长和临时文件留空间。同一版本的相同 Query 可以去重。FP16 是存储精度，模型读入时转为 FP32。

按 TEM 日、TEM 月、MeMo 月的连续 8,306 / 4,104 / 4,133 条面板首轮实测 1,329 / 161 / 76 条/秒，单节点顺序构建外推约 10.3 天。其他年份和区域的小块首轮外推约 53 天，重复读取同范围的热页结果约 3.9 天。估算对 NFS 读状态和空间局部性敏感，按年构建时可根据实际进度重新估计。MeMo 首轮 54.2 秒中，等待准备 52.9 秒、GPU 三阶段约 0.85 秒、SQLite 写入 0.31 秒。`encoding.performance cache` 覆盖三个模拟源和两个观测源，分别测量推理批大小、并行预取、时间块、SQLite 写入与精度。

### 指标与专家记录

终端显示启动摘要、交互式进度和逐轮 Loss、各任务 Loss、学习率、计时及 best 状态。`metrics.jsonl` 保留所有详细指标和已启用的步级记录。Dense Router 的权重、覆盖和熵继续写入详细指标。梯度诊断由 `gradient_diagnostic_interval_steps` 控制。非有限 Loss 停止扫描，非有限梯度即时输出并跳过本次 optimizer、Signature 和 anchor 更新。

`metrics.json` 与 `metrics.csv` 保存完整 epoch 和增长记录。用 `moe.checkpoint.load_checkpoint` 与 `restore_model` 恢复拓扑，`restore_encoder` 核对冻结 Provider。专家的 ID、父 ID、出生 checkpoint 和增长结果见 `model.expert_records` 与 checkpoint 的 `growth`。固定 anchors、统计和 fingerprints 来自 `model.signatures`。

Task 4 可调用 `model.analyze(features, growth_history=(checkpoint.get("growth") or {}).get("history", []))`，分别返回 Emission/Uptake 的 dominant expert ID、routing weights、entropy、各专家的物理输出与实际加权贡献、shared base、最终预测、FP64 Signature、固定 reference anchors、归一化和物理单位 Response Fingerprint。共享分支关闭时，梯度日志中的 `shared_supervised_grad_norm_*` 只统计专家内由两任务共用的隐藏层。

### 历史 JEPA 短跑与性能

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

两个 Router 按 Emission、Uptake 的顺序分别输出。启用共享预测器时，任务 `q` 的归一化预测为 `b_q + Σ_k π_qk r_qk`。物理单位下的 base、单专家贡献和最终预测定义如下。

\[
B_q=\mu_q+\sigma_q b_q,\qquad
C_{qk}=\sigma_q\pi_{qk}r_{qk},\qquad
\hat Y_q=B_q+\sum_k C_{qk}.
\]

关闭共享预测器时，base 为零，每个专家的物理贡献为 `π_qk (μ_q + σ_q e_qk)`，各专家贡献之和等于最终通量。此时 `model.analyze` 以 `expert_output` 返回单专家物理通量，`infer_experts` 及导出的 `residual_normalized` 和 `residual_physical` 字段为兼容旧格式保留，值分别为归一化和物理单位的直接预测。

分析接口逐批检查贡献加和与模型单独反归一化的结果一致。`moe.analysis.infer_experts(model, X)` 返回两个任务的归一化与物理单位张量、持久 ID 和父 ID、权重、主导专家、原始及归一化熵和 checkpoint Signature。`model.analyze` 保留按任务组织的接口。权重、专家输出和贡献以 `[sample, task, expert]` 排列，base、峰值专家、熵和预测以 `[sample, task]` 排列。物理通量统一为 mg CH₄ m⁻² d⁻¹。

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
- **Anchors 与 Fingerprint** 由固定清单中的真实环境样本选择，按区域、季节及 Raw 主要驱动的样本秩覆盖，保存 Query、ID、seed、特征身份和数据版本。各专家评估完全相同的 Anchor。Fingerprint NPZ 的专家输出张量为 `[anchor, task, expert]`，距离为配对响应 RMS，相关性用 Pearson，权重与实际贡献相似性用余弦。常数响应的 Pearson 与零向量的余弦记为缺失。Signature 距离与响应函数相似性各自解释。
- **Drivers** 在每个 Anchor 上替换一个驱动的完整观测剖面。日驱动共同更换当前、前 1–7 日、前 8–90 日各自的均值和标准差，SOC 和 pH 只替换其各自的静态列。供体按季节、纬带、窗口长度、已有历史和空间支持匹配。CSV 含原始对照与经验分位数剖面的 base、专家输出、权重、加权贡献和最终预测。JSON 记录实际替换列、样本和供体 ID。无法构造合法对照时记录原因。这些结果用于解释模型敏感性。
- **Ablation** 对固定 Validation 逐产品、逐真实监督任务池化物理误差。直接移除为 `Y_full - C_k`。Router 重新归一化用其余概率除以剩余质量并重新组合专家输出。剩余质量为零时使用 base（无共享分支时为零），并报告样本数。CSV 中差值为移除后的 RMSE、MAE、R²、MSE 减去原模型。报告采用样本等权的物理输出，源校准属于训练损失配置。Signature、Anchors 与 Ablation 均支持 `--product`，Signature 和 Anchors 也支持 `--split train`。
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

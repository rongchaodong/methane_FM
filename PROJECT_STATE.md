# 项目状态

## Global + Local CL 难例训练与独立子专家 Signature（2026-12-17）

- 沿用全父专家配置，seed 42 从头训练。新增默认关闭的 `hard_sample_training`、`independent_child_signature`、`require_live_improvement`。本次均启用，候选预算从 16 步增至 128 步，其余训练设置不变。[实际配置](moe/runs/observation-experts-only-hard-signature-v1/global-local-cl/effective_config.json)
- [四次增长](moe/runs/observation-experts-only-hard-signature-v1/global-local-cl/growth_history.json) 均选 uptake，每轮固定 439 / 1,753 条难例。16 个分裂均降低难例上的完整 MoE 误差，但全部提高验证探针上的 uptake 及联合 MSE，8 个仅因未优于 Live 被拒。每轮验证最优分裂均来自 expert_0002。14 个候选的父子 Signature 距离超过当轮原专家对的中位数。[逐候选分析](moe/runs/observation-experts-only-hard-signature-v1/global-local-cl/candidate_analysis.xlsx)
- 主训练 1,680 步，候选另计 3,584 步，总计 193.856 秒。第 25 轮最佳，第 30 轮早停。最佳和最终均 K=4，模型、优化器、调度器与原固定 K=4 对照逐项相同。[完整测试](moe/runs/observation-experts-only-hard-signature-v1/global-local-cl/testing.json) FLUXNET / Chamber R² 为 0.75707 / 0.32361。

## Global + Local CL 全父专家比较（2026-12-17）

- `training.finetune.growth.parent_selection` 可选 `nearest`（默认）或 `all`。后者共用三个 Fixed-K 对照，逐个分裂全部 K 个父专家，只有通过原接纳条件且联合验证探针 MSE 最低的候选获得该轮新专家 ID。旧 checkpoint 默认使用最近 Signature。
- 由上一轮关闭初筛的 [Global + Local CL](moe/runs/observation-experts-only-unscreened-v1/global-local-cl/testing.json) 配置仅更改父专家选择和输出目录，seed 42 从头训练。[四轮记录](moe/runs/observation-experts-only-all-parents-v1/global-local-cl/growth_history.json) 均选 uptake。20 个分裂中 12 个通过，step 570 和 840 选 expert_0002，690 全部拒绝，990 选 expert_g000000。最佳和最终均为 K=7，三次增长都在 expert_0002 分支。
- [最佳第 25 轮完整测试](moe/runs/observation-experts-only-all-parents-v1/global-local-cl/testing.json) 的 FLUXNET / Chamber R² 为 0.75764 / 0.32381，最近父专家对照为 0.76046 / 0.32373。完整验证损失从 0.184537 降至 0.183413，测试联合归一化 MSE 从 0.219176 升至 0.219850。候选验证收益未带来一致的测试提升。

## 关闭 Observation MoE 候选结构初筛（2026-12-17）

- `training.finetune.growth.proposal_screening` 默认开启，旧 checkpoint 兼容。关闭后按任务取误差平方最大的 25% 难例，保留结构诊断，按难例 MSE 选任务。监测、完整 Training Probe、四候选预算和接纳规则不变。[三组结果与逐次比较](moe/runs/observation-experts-only-unscreened-v1/results.xlsx)
- 三组 seed 42 均用满 4 次比较，全部选择 uptake。[Physics AE](moe/runs/observation-experts-only-unscreened-v1/physics/growth_history.json) 和 [Global CL](moe/runs/observation-experts-only-unscreened-v1/global-cl/growth_history.json) 各拒绝 4 次，best 和 last 的模型及优化状态与对应旧实验逐项一致。
- [Global + Local CL](moe/runs/observation-experts-only-unscreened-v1/global-local-cl/growth_history.json) 在 step 570、810、930 接纳同一分支的 3 个专家，690 拒绝。最佳第 25 轮及最终均 K=7。[完整测试](moe/runs/observation-experts-only-unscreened-v1/global-local-cl/testing.json) FLUXNET / Chamber R² 从 0.75707 / 0.32361 变为 0.76046 / 0.32373，完整验证损失从 0.183422 升至 0.184537。三次接纳的联合探针 MSE 均优于最佳 Fixed-K，但略高于 Live。新专家在两任务的平均权重合计 9.56% / 12.20%，Top-1 合计 0.41% / 0%。

## 仅专家的 Observation MoE 与冻结 CL Encoder（2026-12-17）

- 以 `observation_experts_only.yaml` 为基准，沿用独立 MLP 的两个 Encoder。实际配置只变更了 Encoder 路径、相关指纹和输出目录。复用 Raw103D 缓存，在线计算 32D embedding。两组均从随机权重开始，seed 42，第 25 轮最佳，第 30 轮早停。
- 完整测试的 FLUXNET / Chamber R² 分别为 [Global CL](moe/runs/observation-global-physics-experts-only-global-cl-v1/testing.json) 0.7336 / 0.3088 和 [Global + Local CL](moe/runs/observation-global-physics-experts-only-global-local-cl-v1/testing.json) 0.7571 / 0.3236。后者比原 Physics AE 简化 MoE 提高 0.0119 / 0.0413。
- 原 Physics AE、Global CL 和 Global + Local CL 分别触发 12、8、9 次平台期，均保持 K=4。逐次核对 `metrics.jsonl`，58 条任务记录均只未通过 60% 残差同号率。离线逐次忽略该条件时，两任务都通过初筛，按难例均方残差均会选中 uptake。未实际比较候选，每组正式比较上限为 4 次。

## 仅专家的 Observation MoE（2026-12-16）

- [独立配置](moe/configs/observation_experts_only.yaml) 从随机权重训练，去掉共享预测器，专家改为 `135 → 32 → GELU → 2`。可训练参数由 130,058 降为 18,760。旧 checkpoint 默认启用共享分支。与已完成的 [无预训练对照](moe/runs/observation-global-physics-from-scratch-sim-scale-v1/testing.json) 逐字段比较，仅有两项架构设置和输出目录不同。两组均只从 Simulation Training 清单读取标签尺度。
- RTX 5000 Ada 上第 34 轮最佳，验证归一化 MSE 为 0.204666，第 39 轮早停。[完整测试](moe/runs/observation-global-physics-experts-only-v1/testing.json) 的 FLUXNET R² 从 0.6960 升至 0.7452，Chamber 从 0.3057 降至 0.2823。两项改动合并验证，seed 42。[训练曲线](moe/runs/observation-global-physics-experts-only-v1/loss_curves.png)
- Growth 为 `evaluate`，71 次监测中 12 次触发平台期，两个任务的难例残差同号率均未达到 60%，无候选进入训练，K 保持 4。最佳模型在 64 个固定锚点上逐一分裂每个专家，CUDA FP32 和 BF16 下归一化预测与父子路由质量的最大误差均为 1.19e-7。

## 已完成的 Simulation 预训练与微调

Task 4 的固定 K=4 Simulation 预训练及 FLUXNET + Chamber 正式微调均已完成。Simulation best 为第 46 轮，Observation best 为第 18 轮，Observation 在第 23 轮早停。当前特征仍为 Raw103D 加冻结 Temporal Physics AE32D。

## Task 5 独立 Review 修复与 Observation 缓存（2026-12-10）

- Observation 续训校验 epoch 排列和已提交批次。真实 28,267 个成员、batch 512、4 个 persistent workers 下，step 75、100 和 epoch 边界恢复逐条一致。旧版本轮内缺少可信排序记录。新 checkpoint 和分析接口用当前专家重新计算固定 Anchor 响应，正式 best/last 的修正指纹另存。正式 best 的完整 Testing 指标精确复现。
- Observation Probe 按站点、年月和标签分层。Training 仍为 3,691 条，FLUXNET 覆盖从 6/31 提升到 31/31，标签 P95 从 124.06 提高到 364.43，全量为 372.23。Chamber 覆盖从 299/982 提升到 982/982。Validation 仍为 5,133 条并覆盖全部站点。Simulation Probe 仍按冻结池等概率抽取，训练、验证各 12,288 条，覆盖各产品全部年份，MeMo 的空间代表性受较小样本量限制。
- Growth 分别以总体和目标任务最优的 Fixed-K 计算配对胜率。候选从 Live step 接续线性温度，Fixed-K Continued 复制 moments，四支使用相同 Candidate LR。每次比较共享当前及历史探针的冻结特征。Environmental AE 的 CL 统计、权重及选模口径沿用正式实验。
- 正式 Raw103D 缓存覆盖 45,742 个唯一 Query，构建 289 秒，总大小 26.71 MiB。Temporal Physics 与 Point Physics 共用缓存，Raw103D、135D 输入、预测、Loss、梯度及一步更新逐位一致。RTX 5000 Ada 同成员一轮墙钟从 968.14 秒降至 13.76 秒，完整模型与 optimizer 状态逐位一致。 [分阶段基准与修正指纹](moe/README.md#observation-raw103d-缓存与无预训练对照)
- Without Simulation Pretraining 已配置为随机 K=4，支持只读取正式 Simulation Training 标签尺度或拟合 Observation Training 尺度。标签统计来源与历史阶段分开保存。两轮 CUDA 验收中，从 step 75 和 100 恢复后与连续训练逐位一致，并完成 9,258 条 Testing。全仓 CUDA 回归 178 项通过。 [正式独立对照](moe/README.md#without-simulation-pretraining)

## Task 4 Observation 微调与 Expert Growth（2026-12-09）

- 固定 K=4 Simulation 完成 47 轮，完整 Validation 选中第 46 轮。默认观测微调继承该权重、135D Provider 和 Simulation 标签尺度，沿用 28,267 条 Training、9,229 条 Validation 的 Temporal Manifest。配置最多 100 轮、patience 5、min_delta 0.0001，启用四候选 Growth，并用固定历史 Simulation Validation 探针保护继承能力。 [微调配置与命令](moe/README.md#fluxnet--chamber-正式微调)
- Growing Simulation 在主训练轮末评估固定 Training 和 Validation 探针，各 12,288 条。四候选在一次比较内共用在线编码的探针，增加 48 次独立更新。接纳保留主训练游标、scheduler 学习率和早停状态，并保存待评估与接纳后的 checkpoint。固定 K 和 monitor-only 可通过原配置选择。 [独立配置与命令](moe/README.md#growing-simulation-正式配置)
- RTX 5000 Ada 观测面板验证了继承、四候选拒绝、完整面板选型、早停与续训。三产品 Simulation 短跑在诊断参数下真实接纳了第 5 个专家，接纳前后续训逐位复现，拒绝与 Fixed-K 对照一致。正式探针复测用时 35.7 秒，含四候选评估共 70.8 秒。全仓 CUDA 回归 176 项通过。正式训练和 Testing 由用户启动。 [观测验收](moe/runs/growth-gpu-2026-12-09/observation-panel/verification.json) · [Simulation 验收](moe/runs/growth-gpu-2026-12-09/simulation/verification.json) · [正式探针实测](moe/runs/growth-gpu-2026-12-09/simulation/production-probe-cost.json)

## Task 2 Temporal Physics Contrastive Learning（2026-12-09）

- Global 与 Local 默认关闭。两者按四种 Query 独立使用现有 embedding 和逐日 physics，分别做固定 2P/32N 与动态至多 2P/8N。Local 按原生 0.5° 网格半对角线归一化大圆距离。沿用原采样、GRU、原始 loss 和冻结 Encoder 接口。
- Research 用包含启用分支的 validation total loss 选型和早停。每个分支按 Query 记录 loss、有效 anchor、实际配对数、平均距离和 cosine。断点检查分支配置，缺少该配置的旧 checkpoint 可按默认关闭恢复。 [消融入口](README.md#temporal-physics-contrastive-learning)
- 在 `hypno.cs.rutgers.edu` 的 GPU 可见环境激活 `fm`，RTX 5000 Ada 上全仓回归 173 项通过。BF16 真实训练面板的 Global 与 Local 覆盖为 99.74% 和 93.61%。batch 2,048 时，Global 和双分支的 CL forward 分别为 3.98 和 5.52 ms，阶段显存峰值增量为 103.58 和 111.75 MiB。三个实验的完整更新峰值均约 2,886 MiB。 [实测口径](encoding/README.md#temporal-physics-contrastive-learning)

## Task 4 Simulation 数据与在线 MoE（2026-12-07–08）

- 映射审计复核了 74,426 个矩形，确认 3,292,504 条 Training、6,437 条 Validation 缺少 NC 覆盖。按用户批准排除这些位置后，正式清单有 93,923,628 Training、192,329 Validation，47 轮最多 45,882 次 optimizer 更新。保留了 seed 42 的原有采样结果、原完整清单和排除记录。训练标签统计只取正式 Training。 [正式统计](moe/runs/simulation-nc-covered-v1/statistics.json) · [原覆盖审计](moe/runs/simulation-coverage-performance-v2/audit/coverage.json)
- Raw103D 读取 `environment_05deg_v1` 和 `environment_1deg_v1` 的逐日原生空间均值、原位静态场和年度浓度，在线计算三个时间窗口。两套环境产品分别有 65,867、17,826 个可用位置，覆盖 NC 1979–2025 年的完整日历，构建与 Simulation 标签和模型权重无关。冻结 Temporal Physics AE 继续读取原 5 km NC 并按像元推理。 [预处理与启动](moe/README.md#预聚合环境产品)
- 两套产品逻辑大小合计 30.20 GB，累计预处理 23 分 36 秒，全部文件通过 SHA-256 校验。完整产品的 80 个 Query 对照中，Raw103D 最大绝对差为 3.58e-7。RTX 5000 Ada 同成员面板的完整 135D 由 252.9 升至 720.5 样本/s，验证为 826.6 样本/s。正常矩形训练路径读取两套 NPY 和原 5 km NC。全 CUDA 回归 165 项通过，三产品真实短跑与断点恢复通过。正式预训练仍为 K=4、monitor-only、每轮 200 万条、跨 epoch 不放回。长期训练由用户启动。 [基准](moe/runs/simulation-rectangular-environment-v1/benchmark-summary.csv)

## Task 3 全球冻结 Encoder 的观测下游实验（2026-12-05）

- FLUXNET 与 Chamber 沿用 Task 6C 的全部 46,754 条观测、固定 temporal split 和原标签尺度。原址点优先读 NC，缺少像元时按原坐标从 DriverRegistry 数据源读取并缓存像元年。Fallback 与 NC 共用 Task 2 的输入掩膜和归一化。Temporal 从 1 月 1 日开始，使用到 Query 结束的序列前缀。
- NC 路径覆盖 34,398 条观测，原址 fallback 覆盖 12,356 条。测试按六个土壤驱动全有效、部分缺失、全缺失分组。FLUXNET 计数为 5,732 / 1,462 / 788，Chamber 为 1,060 / 40 / 176。共享 Raw103D 对照复用 Task 6C 的原缓存和最佳权重，CPU 在两个完整测试集上复现了原 RMSE 与 R²。
- 自动入口为 `encoding/run_global_ae_downstream.sh`。每个 Encoder 和 seed 执行两个产品各两种输入，生成 `results.json` 和 `results.csv`。四组 Encoder 的真实 CPU 短跑覆盖两条读取路径、下游训练和结果复用。使用测试 Point Encoder 核对了完整清单上 46,754 条观测的有限 embedding，默认共用缓存已准备 217 份原址像元年。CPU 全仓回归 **154 passed、6 skipped**。 [任务入口与结果定义](README.md#task-3-全球冻结-encoder-的观测下游实验)

## Task 2 全球 5 km 环境 Autoencoder（2026-12-05）

- 新入口 `encoding.train_global_ae` 提供四组环境 X 预训练、轮内检查点与续跑、Frozen Encoder 导出与绘图。Temporal 每个 5 km 像元年只运行一次单向 GRU，四种固定 Query 做区间均值并重建区间内全部日期。Point 复用年度块，按年度 batch 的有效元素权重累积 micro-batch 梯度。Task 1 Physics 接口可显式选择 FP32，沿用原公式和 mask。
- Research 有 211,575,168 个有效训练成员，默认验证为 `soil_coverage`。三种清单成员数依次为 5,037,504、245,724、25,187,520。Full-data 有 236,762,688 个有效成员，自动遍历 119 轮，最后 762,688 条。两模式的归一化独立准备，Physics 各使用固定 32,768 条训练序列。默认 common storage 下的 `task2_global_ae_v1` 已备齐统计和三份清单。
- RTX 5000 Ada BF16 扫描年度 batch 128–4,096，默认 1,024。Point 默认 micro-batch 65,536，200 万条对应 1,954 次更新。32,768 条面板的首读外推单轮训练 3.7–3.9 分钟，默认验证另需约 1.5–1.8 分钟。100 轮 Research 约 8.68–9.45 小时，Full-data 约 8.18–8.61 小时。 [完整基准与入口](README.md#task-2-全球-5-km-环境-autoencoder)
- 四组真实 NC CUDA 短跑均完成。Temporal Physics 在第一步恢复后，权重、optimizer 和验证损失与连续短跑一致。Full-data 短跑通过 `encoder_last.pt` 导出，三种 Frozen Encoder 入口和曲线生成已验证。CUDA 全仓回归 **154 passed**。正式训练由用户启动。

## Task 1 全球 5 km 环境数据（2026-12-02–03）

- 5,045,863 个六驱动共同有效的 SoilGrids 像元构成环境样本空间，引用 245,724 个 ERA5 格和 65,018 个粗静态格。8,359 个有效土壤格心落在 IGH 定义域外，保留原生土壤值和明确的映射状态。历史 `clelev` 掩膜仅用于覆盖对照。
- Point 和 Temporal 共用一份 NetCDF4。ERA5 在原生格上保留 1979–2025 的 17,167 个 Gregorian 日，年度表保留 47 条原始记录并按已结束自然年读取。`clelev` 和年度气体的来源及 Registry 缺少单位标记，原值保留。Physics 接口沿用 baseline 的计算，并广播静态目标、逐日应用 SM。
- 真实布局面板在 12 组 chunk/压缩组合中选择 `[32, 366, 5]`、无压缩。生成支持时间块校验、暂停和恢复。可复现的构建、数据访问和基准命令见根 README。
- 正式文件已发布至 `/common/users/rd1281/methane_data/environment/global_environment_5km_v1.nc`，89.25 GB。实际预处理 26 分 43 秒，47 个时间块经历两次检查点恢复。manifest 含 247 份源文件身份与全部 17 个驱动统计。
- 审计通过 10,653 个像元日与原始 17 驱动的逐变量比对、47 块完整载荷校验、四条 IGH 分界线检查，以及 14,784 个像元日的 Point/Sequence 和逐日 Physics 一致性检查。仓库回归 140 项通过、2 项跳过。
- 正式 NetCDF 使用 4 个 worker、batch 128 的首次/复读吞吐为 Point 2,256/16,890 样本每秒、完整自然年 1,203/10,525 序列每秒、固定 365 天 1,160/10,270 序列每秒。完整配置、时间外推和对照保存在同目录 benchmark。

## 既有工作

- 已完成 ERA5 Daily 下载与单位转换脚本，属于数据准备的第一步；入口及命令见 README。下载器支持 `--variable` 指定单变量；仅在启动时检查完成状态，并发任务需按年份或变量错开。
- 关键约定：1979–2025、UTC 逐日，每次请求一个变量的一整年，顺序下载；`tp` 用 Sum，其余用 Mean。保留原始 0.25° 格点；PREC 仅乘 1000，VAPR 保持原 Magnus 公式。
- 验证：用户网页实测 cost 限额 400、两个变量 760；1979 年 t2m 已实际下载为 NetCDF4（365 天、721×1440），整场分块读取通过。下载器兼容直接 NetCDF 与 ZIP，按真实格式保存及归位。
- 当前（2026-11-14）：全部 235 个年份/变量任务通过完整日历、统一原始网格及首尾格点读取检查，处理 dry-run 全部通过；尚未生成 processed 文件。未逐格扫描全部数据。用户已停止 download2；重复下载留下的 `.part` 不影响有效原始文件。
- 当前（2026-11-20）：`ERA5_daily/processed/` 已有 1979–2025 的 5 个变量年度 NetCDF，真实配置读取 TAIR、VAPR、PREC、SOLR、SM。土壤改用 `Drivers/` 下 6 份原生 5,000 m SoilGrids GeoTIFF，按 Interrupted Goode Homolosine 网格读取窗口，保留原始值和缺测 mask。地形与分类仍用 0.5° NetCDF。全球 CH₄ 与 CO₂ 年度浓度使用最近完整年，并以公历年结束近似可用日期。
- 原版 128 维 JEPA 在整段历史上执行一次坐标条件 Cross Attention，支持旧版多 Horizon 目标。保留权重、原版模型和旧训练配置作为 baseline。两版都采用 UTC 左闭右开时间范围和原生空间支持。
- 原 `centers` 采样的四地点试验已验证 CPU 训练、恢复和 Encoder 加载，以及 CUDA FP32 训练。该 run 的第 4 轮验证 `jepa_loss` 最低，第 3 轮含方差惩罚的验证总 `loss` 最低。
- 2026-11-22 起默认按正面积相交读取各来源，矩形每轴完整宽度最多 2°，产品 token 预算为 5,120。在 `(40.5,-93.5)` 的 1° 区域，ERA5、粗静态和土壤分别选中 25、9 和 414 格，14 天 Context 有 773 个有效 tokens。第 4 轮 Encoder 已用真实数据验证日期线边缘像元及 2° 整月推理。新采样下的验证损失和下游精度待评估。
- `encoding/configs/environmental_jepa.yaml` 默认用 CUDA BF16 训练 4 轮本地示例。全球计划使用显式 `--plan-global`，全球训练使用显式 `--global`。训练目录包含 `last.pt`、`encoder.pt` 和 `train.log`。Git 忽略本地数据和训练产物。
- Task 2 的模拟、单阶段观测微调与候选适配全程冻结 Encoder。MoE 保留四个初始残差专家、独立 Dense Router 和有符号 Emission、Uptake 输出。历史 debug 配置指向 `soil_5km_trial_4/encoder.pt`。
- 2026-11-24 已生成 v2 模拟和初始观测清单 `moe/runs/splits-v2/`。正式模拟从 1979 年起读取全部有效标签，各产品末段整年验证，合计 Training 722,125,611、Validation 180,112,662。位图和原 NetCDF 分块支持完整 epoch 中断恢复。站内时间划分为 FLUXNET 23,954 / 7,982 / 7,982、Chamber 4,313 / 1,247 / 1,276。固定清单约束后续 cohort 与 Replay 的训练和留出角色。
- v2 当时对 TEM 日排放使用原纬度加半格，对月氧化使用原纬度减半格。Task 6A 已纠正月产品的配准。Chamber 直接读取已有月值并保留有效零。数据规则和重建命令见 `moe/README.md`。
- Task 1 全量位图约 399 MB。正式 batch size 8 下有约 9,027 万训练 batch 和 2,251 万验证 batch。
- 2026-11-24 Task 2 使用全量 Training 的流式矩。Emission 的 `mean=131.356484, std=324.594291`，Uptake 的 `mean=-0.595501, std=2.062101`。微调与 continual 继承标签尺度，默认分别关闭 Replay、蒸馏、源校准与正则。默认 MSE、两任务权重 1.0、固定温度 1.0。模型选择用固定 Validation 方案下的加权归一化 MSE，完整 epoch 仍报告全部 Validation。
- TEM 日排放占 96.15% Training 标签。batch size 8 的全量批次中，排放 86,794,659 批，Uptake 3,471,644 批。任务频率维持原序列，训练日志分别记录样本、optimizer 步数和共享梯度。TEM 月氧化的旧符号统计覆盖 1950–2020 全文件，v2 覆盖 1979–2020，已用原文件重算核对。
- Task 2 增加按年分片的 FP32 / FP16 Embedding Cache 与续写游标，固定 Query 允许跨标签版本复用。checkpoint v2 保存完整拓扑、归一化、有效配置、优化器、RNG 和入口 Teacher。旧 MoE checkpoint 需按当前 schema 起训，已有 JEPA 与 Task 1 清单可复用。
- 真实 JEPA 小规模验收覆盖 CPU、RTX 5000 Ada、观测微调和候选接纳。Task 1 位图上的 192 条 Training 和 96 条 Validation 小基准测得 CPU 在线约 114、缓存约 1,104 标签/秒，GPU 在线约 117、缓存约 851 标签/秒。基准缓存位于 `/tmp`。CUDA BF16 通过，FP16 在调试数据上跳过 3 次溢出更新。全量缓存的存储与吞吐仍需验证。本轮 Task 3 只实现可配置 Growth 门槛，正式数值仍待实验定标。

## Task 5（2026-11-27）

- 默认 Encoder 使用原生逐日 Cross Attention、独立滑动窗口 GRU 和当前 Query 内注意力读出，默认输出 64 维。正式 MoE 使用 `history_and_query_window`。JEPA 用日与连续 30 天 Context 预测之后的 1 天与连续 30 天 ERA5 latent。两者通过 EMA 分支独立运行 GRU。
- 全球计划基于本地陆地和原生 Driver mask，筛得 16,782 个有效 1° 粗格和 232,199 个有效子格，前四轮覆盖全部有效子格。动态环境训练分区为 1980–2020，验证为 2021–2025。20 轮规划约 126.3 万条序列、1.711 亿次 Daily Spatial Encoding、1.723 亿 GRU steps 和 152,051 次 optimizer updates。固定验证清单有 617 条 Query。
- 缓存与 MoE checkpoint 升至 v3。按年份分片并复用同批重叠日期的原始观测及 Daily Spatial Embedding。MoE 输入从导出自动取得维度，沿用 Task 1 标签清单和 Task 2 训练机制。64 维全量向量的理论存储为 FP16 115.5 GB、FP32 231.0 GB，另计 SQLite 页和索引。
- RTX 5000 Ada 的 48 步 BF16 本地训练与 42 步全球计划试跑通过，包括 EMA、独立时间验证和中途恢复。40 步首次读取基准中有 361 条序列，吞吐约 8.7 条/秒，主要耗时来自 I/O。真实 TEM 小批次用批内复用将 2,184 次空间日编码减到 294 次。已跑通 64 维 MoE 的在线训练、FP16 分片和缓存训练。
- 四站 32 条真实诊断 Query 上，完整输入的 1 天、30 天 latent MSE 为 0.2024、0.2167，Static-only 为 0.2033、0.2171。替换当天、90 天历史及调换事件顺序能改变 latent。动态增益仍需扩大独立验证。正式全球训练、全量 Cache 与正式 MoE 训练待启动。固定全球验证清单已准备，命令与基准入口见模块 README。

## Task 5C（2026-11-27）

- 正式验证使用 `validation_queries_v2.json` 的 64,662 条固定 Query，覆盖全部 16,782 个有效粗格。动态训练窗口止于 2021 年起点，验证窗口为 2021–2025，二者的动态日期交集为零。以 30、90、180、365 天历史做配对消融时，显式使用 54,082 条共同 Query。每轮完整验证按样本汇总并选 `best.pt`，另有分层指标、组等权指标、latent variance 和天气诊断。
- 全球训练按同支持和 Context 长度合并批次。RTX 5000 Ada 上以 4 倍训练批大小、独立 8 倍验证批大小、各 8 个 reader 起步。20 轮包含 1,262,536 条训练序列和 36,929 次计划更新。每轮含完整验证的短跑外推为 4 轮约 0.9–1.0 小时，20 轮约 4.3–4.9 小时。真实 CUDA 40 步中断并续至 42 步通过。
- Cache v3 支持产品级推理 batch、专用 reader 进程及按年和位置遍历冻结位图。完整 TEM location-year 的空间编码从 4,505 降至 455 次，FP32 与逐 Query 校验通过。冻结推理默认 FP32，缓存存储 FP16。真实连续面板的首轮外推约 10.3 天，其他地区小块约 53 天，主要限制来自 NFS NetCDF 读取。SQLite 空间按实测约 195 GB。正式全量产物待启动。

## Task 6A（2026-11-28）

- 第一次正式全球 JEPA 实际完成 4 轮并进入第 5 轮。旧 `best.pt` 为第 2 轮、第 3,733 步，`last.pt` 为第 5 轮、第 8,000 步，两份权重和原 v2 清单保留在 `encoding/model_save/environmental_jepa_global/`。
- GMT 独立高程、SoilGrids 与 ERA5 支持 TEM Daily、TEM Monthly 有效行及四个粗静态驱动采用原坐标各加 0.25° 的格心。月产品原始 90° 行在 1950–2020 为空。v3 全球清单固定 64,469 条验证 Query，覆盖 16,312 个粗格，前四轮覆盖 235,440 个有效子格。v3 模拟清单实测 Training 722,125,611、Validation 180,112,662，三产品原生位图哈希均与 v2 相同。观测成员和权重逐项与 v2 相同。
- `--epochs` 控制实际 JEPA 轮数。新全球目录 `environmental_jepa_global_v3/` 写入训练计划、固定验证和独立轮次 checkpoint。best 与 last 分别导出 Online Encoder 并记录权重身份。完成游标、epoch 批序哈希和 RNG 支持恢复。正式验证丢样本会阻止该轮选型。
- 全球训练成批后打乱 8 批一组的块，四轮原纬度相关约 0.99，打乱后绝对值最高 0.125。CPU FP32 真实面板热页吞吐约 19.47 与 19.25–19.53 条/秒。两种训练默认终端简报并写 `metrics.jsonl`，JEPA 同时记录批及总体方差惩罚、Norm 与协方差谱。
- MoE Signature FP64 写入 checkpoint v4。旧 v3 模型可加载现存统计量。正式训练校验成员和角色，微调继承模型及归一化，独立观测试验显式启用。TEM 月符号固定按原有有符号土壤汇解释，Chamber 保留重复 Query 和原始有效零，零值的生成谱系仍待确认。
- Cache v4 用 SQLite 年分片检测缺失、损坏及游标回退。真实 6 条 Query 的 CPU smoke 恢复了单个缺失年份并复用完整分片。真实 CPU JEPA 和 debug MoE 短跑通过。CPU 单线程确定性模式下，全球第 2 至第 3 步恢复后的模型和 optimizer 与连续运行逐位一致。本次主机无可用 CUDA，v3 正式全球 JEPA、全量 Cache 与正式 MoE 尚未运行。

## Task 6B（2026-11-28）

- 新增 `baseline.train` 的独立 prepare / cache / train / test / summarize 入口。原生 Raw 为 103 维。随机、历史 JEPA、Autoencoder 冻结表示和端到端共同使用现有 64 维 Recurrent Encoder。五组回归独立按产品训练，同一产品共用 Training 标签尺度和完整 Validation 选型。
- `baseline/runs/manifests-v1` 已发布。TEM Daily 从 62,177 个 Training 合法格中固定选 6,218 格，原生索引 SHA-256 为 `816d2fb08d94f60fb861e5f9cc90c580201fbe347e8b0025eadcb0c3689ea3b2`。主清单内容 SHA-256 为 `df44c6c062f2f4460d58e2e2d5f9c1790cbfbc6a3aa6ef4394f43fcaf603ec40`。TEM 月、MeMo 和观测保留全部原有合法标签。
- 默认历史 JEPA 使用已验证的 E2 权重，在修复后的 v3 统一环境输入上做推理。默认随机 Encoder 保存在 `baseline/runs/random-encoders-v1/seed-42/encoder.pt`。固定特征复用年分片 Cache v4，并按实验、权重、清单及推理和存储精度隔离。
- Environmental Autoencoder 复用 v3 全球环境计划和 64,469 条固定 Validation Query，只读取 Query 内及历史驱动。共享 Decoder 通过相对 metadata 和 64 维 Z 重建分层采样的静态、年度和逐日变量，附同像元时间差分损失。默认 4 轮，按完整 Validation 选择 best。保存 Encoder 单独导出以及四类验证对照。
- RTX 5000 Ada BF16 的真实小面板上，Autoencoder 12 轮 Training 重建损失由 3.643 降至 2.113，最低 Validation 损失 6.161。CPU FP32 的第 3 步续跑后，两套模型和 optimizer 与连续更新逐位一致。五组模型完成真实 TEM Daily 短跑，端到端另覆盖其余四个产品。正式全量实验及正式 Autoencoder 全球训练待启动。运行入口见根 README。
- 固定特征训练采用 0 个 worker，按产品从 batch 256 至 1,024 起步。端到端采用 4 个 worker，按产品从 batch 32 至 512 起步。8 个 reader 的全球 Autoencoder 实际批次基准外推四轮约 1.44 小时。25 组组合的真实面板、短程收敛、分阶段计时与磁盘预算保存在 `baseline/runs/performance-v1/rtx5000ada-task6b.json`。

## Task 6C（2026-11-30）

- `baseline.train pretrain-raw` 通过现有 103 维 Raw 缓存独立拟合各产品的 `103 → 128 → 64 → 128 → 103` Autoencoder。逐日气象、静态连续、类别、年度气体和 Query 元数据各自取 MSE，五组等权。完整 Validation 选中的 `best.pt` 只保存 64 维 Encoder 权重，所用缓存、各组 MSE 和协方差谱见 `reconstruction.json`。
- `raw_autoencoder` 使用冻结的最佳 Encoder 和原 64 维甲烷回归头。`raw_deep_mlp` 使用 `103 → 128 → 64 → 32 → 1` 联合拟合甲烷。RTX 5000 Ada 上完成 FLUXNET 和 Chamber 的两组新增实验，共用原 Temporal Manifest、Training 标签归一化与 CUDA BF16 回归预算。按已有 Raw MLP、Raw Autoencoder、Raw Deep MLP 的顺序，Testing RMSE 分别为 FLUXNET `85.9862 / 95.5111 / 79.9000`，Chamber `0.86397 / 0.88433 / 0.85868`。重建最佳轮为第 95 和 97 轮，Validation Embedding 的 Effective Rank 分别为 9.35 和 16.65。
- 14 项 Baseline 测试通过。重建续训与连续训练权重逐位一致，MeMo 的完整 Validation 缓存读取通过。当前 MeMo 已有 Raw 缓存，TEM Daily 与 TEM Monthly 的消融入口需要对应产品已有的完整缓存。运行命令见根 README。

## Task 2B / Task 3（2026-12-01）

- 本轮执行环境为 Conda `fm`，Python 路径 `/common/home/rd1281/anaconda3/envs/fm/bin/python`，PyTorch `2.14.1+cu126`。默认执行沙箱隔离了 GPU，因而其中的 `torch.cuda.device_count()` 为 0；在同一节点 `hypno.cs.rutgers.edu` 的 GPU 可见执行方式下为 1，设备是 NVIDIA RTX 5000 Ada Generation。此前将沙箱隔离误记为机器无 GPU，现已纠正。
- MoE 默认改用 baseline 原生 103 维 Raw Feature Provider；冻结 Random、JEPA、Autoencoder 和固定维度自定义缓存可选。特征定义、归一化、维度、权重、驱动与预处理哈希进入 checkpoint v5；不兼容 Provider 拒绝恢复。原 Task 1 全量清单保留。Task 6B 采样清单和既有 Raw Cache 可按产品读取，缓存与清单身份严格核对。旧 JEPA/debug 入口保留。
- 数学定义仍为按任务的 `b_q(X) + Σ_k π_qk(X) r_qk(X)`：共享预测器和残差专家库、Emission/Uptake 独立 Dense Router、初始 K=4、有符号输出、Training 任务尺度上的 MSE。Router 推理仅使用环境输入和已学习 Signature；Replay、蒸馏默认关闭。Signature 的责任度加权 weight/mean/M2 保持 FP64，默认原逐维距离，新增五组等权的 Raw 距离。Split 的 Router mass、Signature weight/M2 和瞬时预测保持。
- Normal Training 中可按 optimizer steps 做 warm-up、固定 Training Probe plateau 监测、四候选同成员/步数/样本预算适配，以及逐任务/产品和每个历史 manifest Validation 接纳。Fixed-K Continued 从 Live optimizer 复制动量到独立状态。Fixed-K、monitor-only、evaluate 三模式可在预训练、微调和 continual 阶段使用。Growth checkpoint 保存动态 K、Expert ID/lineage、optimizer、RNG、monitor/history/cooldown。拒绝不更改 Live 模型。Task 4 用 `model.analyze` 读取分任务权重、熵、物理单位贡献、Signature、anchors 和 Response Fingerprint。
- 当前 Growth 的相对改善、最小效应量、复杂度、遗忘和支持阈值未定标；默认 monitor-only。合成分段响应中，K=1 线性模型的真实同预算候选比较可接纳新增专家，而原响应已足够时拒绝；这只验证机制，不证明真实甲烷响应机制或自主增长有效性。
- 真实 Chamber Raw Cache 的五模型 CPU FP32 一轮同成员短跑（Training 4,313、Validation 1,247、Testing 1,276，9 updates，batch 512，seed 42）：Raw MLP、Raw Deep、Parameter-matched Dense、Fixed-K MoE、Growing-K monitor-only 的 Validation 归一化 MSE 为 0.806091/0.861039/0.791779/0.804578/0.804578，Testing 为 0.715857/0.777454/0.690021/0.717811/0.717811。Growing-K 未增专家。MoE 初始 109,322 参数，匹配 Dense 为 109,279。103 维最近 Signature 距离 legacy/group-balanced 的中位数为 0.503/0.568。
- Task 6B 采样模拟清单的 Training 计数为 TEM Daily 69,422,600、TEM Monthly 25,493,064、MeMo 2,279,951；batch 512 原生 shard 计划更新为 136,229/49,810/4,461，权重各为 1.0。未执行长期 Simulation 训练。RTX 5000 Ada 上已完成本轮 Chamber Raw Cache 的 Fixed-K/Growing-K BF16 短跑及完整 Testing：各 4,313 Training/9 updates、1,247 Validation、1,276 Testing；两者 Validation MSE 均为 0.804669、Testing MSE 均为 0.717904，Growing-K monitor-only 仍为 K=4。batch 512/1,024/2,048/4,096 的一轮实测吞吐和 Validation 见 moe/README。
- 本轮在 GPU 可见的 `fm` 环境运行完整 `encoding/tests moe/tests baseline/tests`：119 passed；真实缓存的 Fixed-K/Growing-K GPU 短跑及 Testing 均通过，结果仅是短程机制验收。

## Task 4 与 Task 3 Growth 真实验收（2026-12-01）

- Conda `fm` 与 RTX 5000 Ada 上完成 Chamber Raw Cache 的 CUDA BF16 实验。两个验收运行各处理 4,313 条 Training、17 次 Live 更新及 1,247 条 Validation。第 2 步在同一 256 条 Validation 上比较四候选，各 3 步、768 条相同 Training 成员。Growing-K 加权归一化 MSE 0.898598，最佳固定对照 0.900739。验收用零复杂度惩罚时接纳 K=4→5，0.021906 惩罚时拒绝。正式阈值待定标。
- 新增专家的最大梯度范数和参数变化为 0.052979、0.012020。已有专家、Router 分支和 Shared Predictor 在候选内冻结。拒绝时 Live 模型、optimizer、Signature、Expert ID 与 RNG 逐位一致。两个任务的父子路由质量误差最大 `5.96e-8`。接纳现在保存同一步的适配前快照及 birth checkpoint。从 birth 恢复到第 17 步与连续模型和 optimizer 逐位一致。
- `moe.analysis` 提供统一物理归因、分片地图、两种 Signature、固定锚点与响应指纹、实名驱动敏感性、两种专家移除和 Growth History。地图使用明确的空间与 UTC 窗口支持，时间聚合按有效真实日数。特征缓存按完整 Query 与预处理身份核对。固定 Validation 专家移除采用按产品和任务池化物理指标。
- 示例目录为 `moe/runs/task4-example`。Raw 地图的 48 格中有 27 格获得有效两个月预测。54 条精确键缓存复读与在线输出一致。MeMo 原生 Query 复用既有缓存并对有效缺键生成所需特征。96 个真实 Anchor 覆盖 22 个区域和四季。真实历史 JEPA 64 维冻结特征与 K=1 地图通过验收。Raw K=4、K=5 的 FP32 CPU/CUDA 最终预测最大差为 `1.53e-5` mg CH₄ m⁻² d⁻¹，CUDA BF16 验证过单批 4,096 条。完整回归 **134 passed**。命令、样例和解释边界见 `moe/README.md`。

## Physics-guided Environmental Embedding Ablation（2026-12-02）

- Task 6C Raw AE 可选 64→5 线性 Physics Head。五个 target 由同一 Query 的聚合驱动计算，独立 mask 由 Gather 提供。现有 FP16 Raw 缓存的五列反标准化在 FLUXNET 和 Chamber 的 46,754 条记录中全部通过舍入核对。两产品分别有 308 和 5 条因缓存舍入跨越物理边界而采用 Gather 值。预训练目标尺度只由对应产品的 Training 有效值计算。
- 两项损失等权。完整 Validation 的加权损失选出 Physics AE 的第 95 和 98 轮。FLUXNET、Chamber 最初的 Encoder 物理梯度范数分别为同期重建梯度的 10.90 和 12.73 倍，全程采样中位数为 2.59 和 1.74。验证 Effective Rank 从 Vanilla 的 9.35 和 16.65 降至 5.88 和 7.76。
- RTX 5000 Ada CUDA 短跑验证了全掩码 batch、Training-only 标准化、两路 Encoder 梯度、逐位一致的续训和冻结 embedding 提取。六种下游输入均通过短跑，完整回归 **138 passed**。MeMo 的 16 条真实缓存行通过 Query 键、Gather 和目标对齐检查。
- FLUXNET 和 Chamber 共 12 组正式 CUDA BF16 下游测试已完成。Raw MLP 和 Vanilla AE 指标精确复现 Task 6C。FLUXNET 的 embedding-only RMSE 从 95.511 降至 79.563，拼接 Raw 后从 82.915 降至 81.183。Chamber 的 embedding-only RMSE 为 0.88433 和 0.88372，拼接 Raw 后从 0.85484 降至 0.83523。直接拼接 Physics5D 的 RMSE 为 87.498 和 0.85704。独立配置、各轮日志、权重和完整指标见 `baseline/runs/physics-ablation-v1/`。

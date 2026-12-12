# methane_FM 第三次独立代码审查

审查日期为 2026-12-10，代码版本为 `3a67aac49f956ceb44d370d73e7e5dff52c4d6ec`。本报告的指标来自该工作区对应的真实运行目录。RMSE 和 MAE 使用各产品原始标签单位，R² 为无量纲。下文区分归档记录、独立数值复算和小规模机制试验。

## 结论与范围

未发现足以判定现有三组 AE、固定 K Simulation 或连续运行的 Observation 预测结果无效的 P0。发现四项 P1。Observation 在有持久 DataLoader worker 时不能精确续训，正式 Observation checkpoint 保存的专家响应 fingerprint 已过期，增长决策的目标任务配对胜率可能对错对照，CL 训练步与选模统计对有效 anchor 的加权不同。前两项有正式数据或 checkpoint 上的直接反例。后两项分别有真实候选记录和真实验证 batch 的数值证据。

固定 K 的 Simulation 完成了 47 轮。Observation 在第 23 轮停止，最佳为第 18 轮，两者均为 K=4。41 次监测均未触发提案。完整独立 Testing 入口加载该 best，按原 batch size 512 重算了 9,258 条观测，两个产品的指标均与留档逐项相同。另在小规模真实 Simulation 数据上复现了 K=4→5、拒绝、接受当轮验证和出生后续训。此证据支持增长机制可以工作，正式 Observation 没有提供增长改善泛化的证据。

审查先检查了 GPU 与进程，随后阅读 [README](README.md)、[项目状态](PROJECT_STATE.md)、[Encoding 文档](encoding/README.md)、[MoE 文档](moe/README.md) 和[第二轮报告](methane_fm_second_independent_review.md)。第二轮报告第 3 行指定了其受审版本 `d6321d6`，报告及修复进入 `8843723`。第一轮报告 `continual_moe_review.md` 未在当前检出和可达历史中找到，第二轮报告也记录了这一缺口。本轮以第二轮审查及修复为起点，追踪后续 Global AE 的接口，重点核对 `2c4ba06`、`fe28dd0`、`3a67aac`。使用 `fm` 环境和空闲的 RTX 5000 Ada，在隔离临时目录进行短测试。正式运行仅作读取。

## 按优先级排列的发现

### P1-1　Observation 中断续训会改变成员顺序，轮内恢复可产生重复和遗漏

- **位置与原因**　[moe/training.py 第 961–976 行](moe/training.py#L961) 创建 shuffled loader，[同文件第 388–400 行](moe/training.py#L388) 重设 generator 并跳到 batch 游标。[moe/growth_run.py 第 373–389、414–429 行](moe/growth_run.py#L373) 在 Observation 训练中调用此路径。RandomSampler 和 worker 基础种子共用 generator。连续运行到第二轮时会复用 persistent workers，恢复进程第一次创建 iterator 时会额外消耗一次随机数。相同 epoch seed 和游标由此对应不同排列。样本数断言无法识别该错误。
- **复现**　使用真实长度 28,267、正式 batch 512、4 个 persistent workers、初始种子 42、第二轮种子 43。第一轮为 56 步，正式配置每 25 步保存。在实际会保存的 **step 75**（第二轮已走 19 批）以全新 loader 跳过游标，拼接后仍有 28,267 行，却有 **6,388 个成员重复、6,388 个遗漏**。同法在 **step 100**（44 批）得到 4,591 个重复和同数遗漏。额外选 25 批游标作示例，仅有 21,230 个不同成员，连续运行的下一批以 `14918, 4114, 2902` 开始，恢复后为 `23153, 6521, 7680`。只在轮界恢复也会改变顺序。
- **影响与最小修复**　影响多 worker 的非流式 Observation 续训及其后可能发生的选模、增长。正式 23 轮记录为一次连续运行，此反例不要求重训该 run。单独生成每轮成员排列或把 sampler RNG 与 worker RNG 分开，checkpoint 保存成员顺序标识、轮次和已提交游标。验收应覆盖第二轮中途、真实 worker 数和 epoch 边界。已经中断且需要精确轨迹的研究运行须从可信边界按固定顺序重跑，重算 Testing 无法还原训练成员。

### P1-2　正式 Observation best 和 last 的专家 fingerprint 仍是 Simulation 的旧响应

- **位置与原因**　[moe/growth_run.py 第 379–381、430–463 行](moe/growth_run.py#L379) 只在新设 anchors 时刷新，常规 Observation 保存前跳过重算。继承的 anchors 已经存在。[moe/model.py 第 315–348 行](moe/model.py#L315) 的分析接口读取该 buffer。固定 K Simulation 的[诊断路径](moe/training.py#L653)和[接受新专家时的路径](moe/growth.py#L470)有刷新操作。
- **实证**　正式 Observation best 的 anchors、fingerprint 与 Simulation epoch 46 逐元素相等，signature weight 已改变。在每个任务的 32 个固定 anchors 上用各自保存的专家重算，best 的 emission/uptake 最大绝对偏差为 **4.03970 / 4.85161**，last 为 **4.10603 / 4.79770**。相同检验在 Simulation best/last 均 ≤1.44×10⁻⁶。
- **影响与最小修复**　用现有 Observation 文件研究专家响应变化会得到错误结果。普通预测和本次 growth proposal 使用的路由、环境 signature 不依赖这份旧响应。保存前按当前权重刷新，或在分析时从权重和保存的 anchors 重算。历史结果可另存更正的诊断，无须重训或更换正式权重。

### P1-3　增长接纳时，目标任务配对胜率可能使用较弱的 Fixed-K 对照

- **位置与原因**　[moe/growth_run.py 第 304–309 行](moe/growth_run.py#L304) 只挑整体最优 Fixed-K 调用[配对比较](moe/growth_run.py#L70)。[moe/growth.py 第 358–398 行](moe/growth.py#L358) 分别找整体及目标任务最小 MSE，却把前述唯一一组逐样本胜负同时用于两个门槛。目标任务的均值门槛本身正确。
- **证据**　[真实 Observation 小面板](moe/runs/growth-gpu-2026-12-09/observation-panel/continuous/metrics.jsonl)中整体最优是 continued（1.847821，fixed expert 为 1.875349），目标 uptake 最优却是 fixed expert（1.11724，continued 为 1.12434）。两者确实可能分离。可复现的平方误差例子为目标最优 `[0,0,0,0,10]`，整体最优在该任务为 `[1,1,1,1,8]`，Growing 为 `[0.2,0.2,0.2,0.2,4]`。Growing 任务均值优于二者，但配对胜率分别为 1/5 与 5/5，只有后者能通过严格大于 20% 的门槛。让每种误差出现于 32 个不同成员即可同时满足 128 条的任务支持下限，胜率不变。例中另一任务可使第二个对照整体最优。
- **影响与最小修复**　可能改变未来的接纳或拒绝。上述小面板实际已拒绝，正式 Observation 未进入比较，固定 K Simulation 无此决策。分别用整体最优和目标任务最优固定模型计算对应的配对改善，并记录两个 comparator ID。对已有增长研究可用候选预测重判，或从 before checkpoint 重放提案。若历史接纳决定改变，才需要从该处分支重训。

### P1-4　CL 每步梯度和 epoch 选模给有效 anchor 的相对权重不同

- **位置与原因**　[encoding/global_ae_contrastive.py 第 119–135、226–231 行](encoding/global_ae_contrastive.py#L119) 在一个 batch 内对每个 Query 的有效 anchor 求均值，再等权平均有样本的 Query。[encoding/train_global_ae.py 第 101–133、201–220 行](encoding/train_global_ae.py#L101) 则对同一 Query 跨 batch 汇总 loss sum 和有效个数，再平均 Query。[第 452–472 行](encoding/train_global_ae.py#L452) 用完整验证的后一个 total 选 best。只给每批训练梯度相同权重，不能实现跨批的有效 anchor 加权。原基础损失也有各组成项自己的有效数。
- **实证**　取正式 global-local best，在固定验证池中以等距起点选 16 个不重叠 batch，每批 1,024 条，对相同输出按两法计算。优化步等权 / epoch 口径的 total 为 **0.24669396 / 0.25225697**，Local 为 **0.97190136 / 0.99987910**，Global 为 **0.00419857 / 0.00419626**。各 batch/Query 的 Local 有效数为 535–1,024，Global 为 992–1,024。简单例子中两批各有 1、99 个有效 anchor，均值分别为 2、0，两法就会得到 1 和 0.02。
- **影响与最小修复**　两个 CL 实验都受此口径影响，Local 更敏感。正式 best 确实按含全部启用分支的完整验证 total 选出。现有日志可用于解释该选模定义，但不能当作平均训练步目标。先明确希望估计的量，同时记录两种均值和分母。如需按优化步口径选模，给 pass accumulator 增加对应 batch scalar，并统一空 Query/末批处理。仅修报告口径无须重训。若变更训练权重，需要重训。若改选模指标，需要重评可用中间权重，只有 best/last 和聚合日志时无法找回所有候选 epoch。

### P2-1　固定 Probe 的代表性和全局平台期门槛限制了增长结论

- **位置与原因**　[moe/training.py 第 692–720 行](moe/training.py#L692) 对 Observation 按段选择等距连续 batch，原 manifest 按站点、时间排列。Simulation 按总池均匀抽取 rank，配置中的每产品批数用于决定预算，不保证产品配额。[moe/growth_run.py 第 156–169、197–211 行](moe/growth_run.py#L156) 及[moe/growth.py 第 168–204、213–287 行](moe/growth.py#L168) 先在总损失上判断平台期，再找任务内高误差样本。若主导任务持续改善，少数产品或局部环境停滞可以一直没有提案。残差同号率也会淘汰双向非线性残差。
- **证据**　Observation 的 FLUXNET Training probe 只包含 31 站中的 **6 站**，标签第 95 分位 124.06，全训练为 372.23。正式计算共 41 次，最长 streak 为 2，触发所需为 3。Simulation 的固定训练 probe 有 8,698 条 TEM emission，却只有 325 条 MeMo。归档的 Simulation epoch 46 诊断中 emission 的两个残差方向为 1,055 和 1,120，同号率 0.51494。uptake 约 0.50891。0.51 与 0.60 两个门槛可以给出不同的支持结论。
- **影响与最小修复**　这限制正式 Observation“没有增长”和未来 Simulation 成长实验的解释，未发现由此污染正式预测。先记录固定 probe 的产品、站点、年份和标签覆盖，并做固定预算分层抽样敏感性分析。若科学目标包含局部停滞，需事先约定产品级触发和残差双向机制，分开验证其误触发率。已训练模型可做诊断。改触发算法后的增长效果须用未来受控实验验证。

### P2-2　Continued Training 对照的 LR 来自候选配置，线性 router 温度从 step 0 重启

- **位置与原因**　[moe/growth_run.py 第 257–282 行](moe/growth_run.py#L257) 复制 continued 的 live optimizer moments，但四支均用 candidate LR，并且未向候选 `run_epoch` 传 live step offset。[moe/training.py 第 421–429、501 行](moe/training.py#L421) 按当前 step 设置温度。候选验证前再恢复 live 温度。每个候选训练时还会按[第 574–579 行](moe/training.py#L574)更新允许的 signature 统计，这些统计进入[路由距离](moe/model.py#L294)。
- **复现及影响**　线性 1→0.4、历时 100 steps 时，live 在 step 90 的温度为 0.46，候选第一步为 1.0。正式设置为常温 1，故没有温度重启误差。相同候选 LR 适合比较同预算适应能力，但 continued 的 LR 可不同于 live 当前 0.0003、0.00015 或 0.000075。该对照不能直接衡量“照原优化轨迹再走几步”。Router-only 只限制可训练参数，旧专家的统计 signature 仍可更新。正式 Observation 没有执行候选。
- **最小修复及重跑要求**　给候选传入实时 step 或显式冻结比较时的温度，在比较记录中保存 live/candidate LR、温度和 signature 更新范围。若实际要评估原优化器继续训练，应定义该对照的 LR/scheduler 继承方式。现有正式实验无须重训，使用线性温度的候选需重做比较。

### P2-3　Observation 重复读取点位 Raw103D，是实测主要耗时

- **位置与原因**　[moe/global_features.py 第 501–536、569–608 行](moe/global_features.py#L501) 对点位重新 gather 原始驱动，[第 313–321、349–351 行](moe/global_features.py#L313) 和 [encoding/sources.py 第 223 行](encoding/sources.py#L223) 访问底层环境文件。同一冻结 Query 的完整 135D 没有跨 epoch 持久复用。[moe/growth_run.py 第 123–136、197–205、285–303 行](moe/growth_run.py#L123) 在一次比较内共享特征，下一次监测会再取。
- **实测**　真实 Training 中每产品随机取 64 条，合计 128 条，35 条属于点位 fallback。首次 / 同进程重复的 collate 为 **32.142 / 25.030 秒**，其中 raw gather **31.083 / 24.996 秒**，native weather 文件打开计数为 **474 / 458**。NC prepare 为 1.021 / 0.010 秒，设备传输及冻结编码 0.193 / 0.011 秒，MoE forward 0.036 / 0.001 秒。该面板 fallback 复用磁盘条目，实测 29 次命中、0 次 native 年度重读。正式第一轮 56 步，还没到第一次监测，训练 / 验证已达 888.70 / 100.22 秒。正式全程没有候选比较或历史 Simulation validation 特征计算。
- **影响与最小修复**　主要影响吞吐和将来的比较成本。详见文末缓存核对。建议先独立物化并抽查固定 manifest 的 FP32 135D，记录 provider 指纹和行映射，之后再做等成员 A/B benchmark。本轮无须重训。该短测未独立分解 NFS 服务端时延、DataLoader 排队和页缓存占比。

### P3-1　导出及独立 Testing 的产物缺少足够的独立溯源字段

- **位置与证据**　[encoding/train_global_ae.py 第 227–242 行](encoding/train_global_ae.py#L227) 的独立 encoder export 没有 CL 模式、来源 epoch 或 best checkpoint 哈希。[moe/global_features.py 第 87–106 行](moe/global_features.py#L87) 接受同架构的 temporal 32D encoder。仅看张量结构无法区分变体。当前实际加载的文件、缓存 SHA 和 best 权重已核对正确。[moe/evaluate.py 第 18–30、63–72 行](moe/evaluate.py#L18) 的 Testing 记录给出 checkpoint 路径，但缺少其哈希、epoch 和实际 batch size。CLI 默认 2048 与正式评估的 512 在 BF16 下产生可测的小差异。
- **影响与最小修复**　影响脱离运行目录后的结果辨认、重现和 CSV 合并，当前指标可用。向新 export 增加来源、CL 配置和 epoch，向 Testing 输出增加权重 SHA、精度、设备和 batch size，兼容旧产物。可以为现有产物生成旁路索引。无须重训。

## Environmental Embedding 与 Contrastive Learning

### 同一 GRU forward、时间支持和旧模型兼容

所需的三个 CLI 模式分别设置 global、local 两个 enabled 标志，底层配置允许逐分支启停和设权。旧 checkpoint 没有 CL 字段时两个分支均默认关闭，resume 会比对两支实际配置。与 `2c4ba06` 的源码逐文件比较，`encoding/global_ae.py` 和 `encoding/global_ae_data.py` 在本次 CL 修改前后没有差异。[训练入口与配置兼容](encoding/train_global_ae.py#L293)、[CLI 映射](encoding/train_global_ae.py#L503)。

每个像元年只运行一次单向 GRU，按同一组 offsets 和长度构造 1、7、30 天及 annual 四个 Query，对 Query 内的有效 hidden state 池化，再经共享投影得到四个 32D embedding。解码器与 CL 使用这次调用返回的同一批 embedding。三个短窗起点由年、像元、固定 seed 生成，与是否开启 CL 无关。短窗可使用当年 1 月 1 日至窗末的前缀状态，窗口外的前缀不进入该窗的目标均值。annual 从 offset 0 开始，覆盖当年实际 365 或 366 天。各 Query 取同一时间片的物理值和有效掩码，padding 被屏蔽。年尺度外生输入取已完成年度的可用值，缺年用掩码。整年 embedding 只适用于整年 Query。实现见 [encoding/global_ae.py 第 47–116、195–227 行](encoding/global_ae.py#L47)、[encoding/global_ae_data.py 第 71–76、171–193 行](encoding/global_ae_data.py#L71) 和[环境产品年度构造](preprocessing/global_environment.py#L431)。

在正式权重和 256 条真实序列上，hook 计数显示三个模式每个 forward 都只调用一次 GRU。在同一模型状态、数据和 RNG 下对照 `2c4ba06` 的原 `process_batch`，off 的 BF16 前向、反向和一次 AdamW 更新逐元素一致。单独反传 CL 时，global 的 GRU/投影梯度范数分别为 0.57380/0.59856，global-local 为 0.59938/0.62415。修改短窗结束后的输入，已结束的 Query 输出最大变化为 0。逐 Query 导出编码与训练端最大差 7.16×10⁻⁷。旧 off 运行的 last 和 best 在临时目录中按当前正式入口恢复并重新导出，权重逐元素相同。该旧 run 已早停，恢复验证覆盖状态装载、结束条件和导出。后续训练步由前述独立一步对照覆盖。

另外取 2023、2024 年各两条真实像元年，在年首、闰日附近及两种年长的最后合法起点指定短窗。对 4 条序列 × 4 个 Query × 3 个时变字段（dynamic、annual、physics）独立从原始日数组按半开区间切片，按训练统计标准化并重建掩码。48 组目标最大误差为 0，掩码全部一致。分别截断到每个 Query 的结束日再运行 GRU、只平均该窗并投影，和一次年度 forward 得到的相应 embedding 最大差 7.16×10⁻⁷。该测试也覆盖了平年 annual 在混合 batch 中的第 366 个 padding 槽。

### Pair selection 和数值公式

两项代理量分别是 Query 内有效、已标准化的 Gas Diffusivity Factor 与 Coarse Pore Factor 均值，每项有各自的有效计数。缺任一项或缺 coarse-grid 映射的 anchor / 候选均排除。Global 在 batch 内跨 0.5° grid 选择，物理平方距离为两个均值之差的平方和。必须有至少 34 个不同的合格 5 km 像元。先选最近 2 个像元的观测，再排除这两个像元所有年份，选最远 32 个。Global 的候选可以互处于同一个 coarse grid，但须与 anchor 异格。

Local 只在同 coarse grid、不同 5 km 像元间比较，允许跨年。距离为 `sqrt(物理平方距离 + (大圆距离 / grid 半对角线)²)`。经纬度转弧度后使用 haversine，地球半径 6,371.0088 km。分母用 coarse 中心纬度处的局部半对角线近似 `27.8 × sqrt(1 + cos²φ)` km，高纬经向长度随纬度缩短。该局部近似与编码文档一致。设合格唯一像元数 C≥2，P=min(2,C−1)，N=min(8,C−P)，否则跳过。批内重复像元的最近和最远年份分别按该 anchor 的距离选择，去重槽不固定代表观测。已作 positive 的像元不会再次作 negative。padding 槽没有 loss 或统计贡献。精确并列时近端取较小列号、远端取较大列号，给定 batch 顺序可复现。[距离、排序和 mask 实现](encoding/global_ae_contrastive.py#L45)、[元数据和两条分支](encoding/global_ae_contrastive.py#L150)。

独立 reference 逐 anchor 枚举合格像元、逐年比较，再按浮点距离和列号排序，未调用生产版的打包排序和 scatter。构造 55 个不同像元加 6 条重复记录，包含同像元跨年物理状态变化、单像元格、跨日期变更线、高纬 89.75°、等距、无映射、缺失和候选不足。CPU 与 CUDA 上两分支所有有效正负索引均与 reference 一致。此检验覆盖配对语义，未穷举全球所有坐标。

对 anchor a 的每个 positive p，令 s 为 L2 归一化 embedding 的内积，实际计算

$$
L_a=\frac{1}{|P_a|}\sum_{p\in P_a}\log\left(1+\sum_{n\in N_a}\exp((s_{an}-s_{ap})/T)\right).
$$

每个 positive 单独与同一组 negatives 构成分母，其他 positives 不进入该分母。每个有效 anchor 先平均其 positives，再按 Query reduction（见 P1-4）。selector 保证有效行同时有正负例。无可用配对的行置零并绕开全负无穷的 logsumexp，空分支产生有限零贡献。独立 backward 中没有物理目标梯度，GRU 和投影收到非零梯度。物理均值、排序在 no-grad 中运行，余弦、距离、temperature、logsumexp 用 FP32，外层 BF16 不改变此路径。[InfoNCE](encoding/global_ae_contrastive.py#L105)、[精度与梯度边界](encoding/global_ae_contrastive.py#L191)。

用 FP64 逐 anchor、逐 positive 直接实现上式，在同一面板放入两个正例、单个正例和整行无效的情况。相对生产 FP32 实现，loss sum 最大差 2.19×10⁻⁷，所有相似度梯度的最大差 9.32×10⁻⁷，无效行梯度为零。

当两个基础分量均有效，原目标为 `L₀ = 0.5 R + 0.5 P`，沿用已有层级和有效项归一化。off 优化 L₀，global 优化 `L₀ + 0.2 G`，global-local 优化 `L₀ + 0.2 G + 0.2 L`，两分支 T 均为 0.1。启用项为空时其贡献为零，其他分支权重不重新缩放。比较三组时应采用同名分项和下游指标。[基础 loss](encoding/global_ae.py#L261)、[附加分支权重](encoding/global_ae_contrastive.py#L226)。

### 三个正式 AE 的成员、结果和捷径诊断

核对了 `environment/task2_global_ae_v1/research/` 下三个指定目录的 metrics.jsonl、checkpoint 有效配置及 encoder_best.pt。三组采用同一训练资格池 211,575,168 条（1979–2020），同一固定 Validation 5,037,504 条（2021–2025），归一化 SHA-256 为 `1c91e55e9fee25357af3fa543c6da3d121464498450312700389c18d7f568641`，验证成员 SHA-256 为 `d8afae74ba0abbb23f78cd4aed4f34ad1197050c9a89caba631c1be7e42edc64`。共同设置为单层 GRU hidden 64、latent 32、seed 42、AdamW LR 0.001、weight decay 0.0001、Train/Validation batch 2048/1024、每轮 200 万、BF16 和 FP32 物理计算。有效配置差异对应 CL 开关。公共的前 12 轮年度和成员访问计数相同。早停后实际训练量为 5,800 万、2,400 万和 7,200 万，不能把各自的 best 当作相同训练预算。

| 模式 | best / 停止轮 | best Train R / P / total | 完整 Val R | 完整 Val P | Val L₀ | Val G | Val L | Val total | encoder_best SHA-256 前缀 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| off | 24 / 29 | 0.052471 / 0.045654 / 0.049063 | 0.053778 | 0.040098 | 0.046938 | — | — | 0.046938 | 4df2da43 |
| global | 7 / 12 | 0.055871 / 0.045598 / 0.051294 | 0.061392 | 0.042457 | 0.051925 | 0.057603 | — | 0.063446 | 2d16f1a7 |
| global-local | 31 / 36 | 0.048777 / 0.038863 / 0.222210 | 0.062657 | 0.038136 | 0.050396 | 0.006309 | 1.064241 | 0.264506 | f0190846 |

各组 best epoch、日志最小完整 Val total 与各自的导出权重一致。等预算比较第 7 轮的 Val R/P，off 为 0.057577/0.042474，global 为 0.061392/0.042457，global-local 为 0.074113/0.042654。各自 best 的 reconstruction 均以 off 最好，双分支的 aggregate physics 最好，但不是每个物理量都改善。例如 Gas Diffusivity 三组约为 0.0629/0.0661/0.0599，CH₄ concentration 为 0.0066/0.0356/0.0729。

下表为各自 best epoch 的全部 Query 汇总。P/N 表示每个有效 anchor 的实际平均个数。距离及余弦均按实际选中配对统计。

| 模式、分支 | 集合 | Anchor coverage | P / N | Positive / Negative 距离 | Positive / Negative cosine | 分支 loss |
|---|---|---:|---|---|---|---:|
| global，G | Train | 0.99608 | 2 / 32 | 0.04636 / 3.51772 | 0.86591 / −0.40986 | 0.002796 |
| global，G | Val | 0.99640 | 2 / 32 | 0.05711 / 2.98518 | 0.92631 / −0.11139 | 0.057603 |
| global-local，G | Train | 0.99602 | 2 / 32 | 0.04660 / 3.52436 | 0.90406 / −0.32617 | 0.001996 |
| global-local，G | Val | 0.99640 | 2 / 32 | 0.05711 / 2.98518 | 0.92724 / −0.25503 | 0.006309 |
| global-local，L | Train | 0.79846 | 1.82886 / 3.42666 | 0.56914 / 1.05545 | 0.87074 / 0.68080 | 0.889953 |
| global-local，L | Val | 0.94420 | 1.93271 / 4.78045 | 0.46121 / 0.96485 | 0.90479 / 0.71469 | 1.064241 |

完整验证含 20,150,016 个 Query-anchor，Global 有效 20,077,547，Local 有效 19,025,714，Local 选中 36,771,184 个正配对和 90,951,506 个负配对。四种 Query 的 Local coverage 依次为 0.9388、0.9438、0.9462、0.9481，loss 为 0.98926、0.99802、1.03236、1.23732。验证对 Local 的覆盖及每 anchor 的负例数高于训练，batch 的地理组成也是比较 loss 时的条件。

四 Query 的 Val 有效秩依次为 off 8.57/8.14/8.01/7.57，global 6.41/6.25/6.21/6.00，global-local 8.48/8.43/8.49/8.50。未见常量塌缩，global-only 的有效维数确有下降。另取五个确定起点的真实验证 batch，各 256 条，保留原物理配对，仅替换输入或 embedding 做反事实对照。结果为平均分支 loss，较低较好。

| 输入或替代向量 | global-only G | global-local G | global-local L |
|---|---:|---:|---:|
| 完整冻结模型 | 0.33161 | 0.01550 | 0.70111 |
| 遮去动态与年度输入，只留静态 | 2.21707 | 1.96930 | 0.98091 |
| 将 embedding 在行间打乱 | 4.92636 | 6.63228 | 2.99831 |
| 只用球面位置单位向量 | 3.34346 | 3.34346 | 1.12491 |
| 只用标准化 sand 和常数维 | 2.44651 | 2.44651 | 1.02362 |
| 只用 Query 起始日的周期编码 | 8.59278 | 8.59278 | 4.48614 |

这五个面板上，完整输入优于单一地理、日历和 sand 替代，静态信息对 Local 仍有相当解释力。遮掩改变输入分布，坐标也可被其他变量间接编码。该试验没有排除混合捷径，不能替代空间外推或多随机种子结论。

### Frozen MLP 下游结果

三组下游均已完成。[run_global_ae_cl_down.sh 第 11–33 行](run_global_ae_cl_down.sh#L11) 为两组 CL 分别传入各自的 encoder_best.pt 和输出目录。既有 off 基线使用其自己的 export。[下游缓存和成员检查](encoding/global_ae_downstream.py#L76)核对 encoder 文件 SHA、manifest、计算身份及保存向量校验和。两产品六份缓存内容 SHA 前缀分别为 FLUXNET 的 93f93ca7/a1bed9f1/84779af4 和 Chamber 的 c2444f5f/94644e9e/53fdfc12（off/global/global-local）。对每个 Query 用保存的 key 恢复行映射，正式权重和缓存均有区分，没有发现三组共用同一 embedding。

三组使用同一 temporal manifest `df44c6c062f2f4460d58e2e2d5f9c1790cbfbc6a3aa6ef4394f43fcaf603ec40`，分别训练每产品的 MLP，seed 42，同产品配置一致。冻结 AE32 使用相同输入归一化方案，Raw103 使用既有驱动归一化和存储精度，拼接顺序为 Raw103 在前、AE32 在后，没有每组各拟合一次的拼接后 scaler。监督标签以各产品训练集拟合尺度。MLP 是输入→32→GELU→1，输入维数由 32 或 135 决定。见[特征汇合和运行身份](encoding/global_ae_downstream.py#L313)和[基线网络](baseline/features.py#L251)。

下表取自三份正式 results.csv。用保存的 12 个 MLP best 和特征缓存独立重算 Testing，整体和三个缺失分组共 12×4×3 个数值与归档的最大绝对差为 5.69×10⁻¹⁴。Validation 表列归档结果。

| 产品 | Encoder | 输入 | best / 实际轮数 | Validation RMSE / MAE / R² | Testing RMSE / MAE / R² |
|---|---|---|---:|---|---|
| fluxnet | off | AE32 | 100 / 100 | 62.15058 / 38.90093 / 0.72395 | 88.84172 / 51.99172 / 0.70444 |
| fluxnet | off | Raw103 + AE32 | 58 / 63 | 54.37076 / 32.40515 / 0.78873 | 80.42181 / 44.64738 / 0.75781 |
| fluxnet | global | AE32 | 80 / 85 | 65.57773 / 41.79296 / 0.69266 | 93.80230 / 55.95291 / 0.67052 |
| fluxnet | global | Raw103 + AE32 | 36 / 41 | 55.96638 / 32.80311 / 0.77615 | 83.40486 / 46.02730 / 0.73951 |
| fluxnet | global-local | AE32 | 53 / 58 | 66.96499 / 43.08985 / 0.67952 | 96.14348 / 58.24497 / 0.65387 |
| fluxnet | global-local | Raw103 + AE32 | 34 / 39 | 55.57018 / 30.89040 / 0.77931 | 84.66755 / 46.35049 / 0.73157 |
| chamber | off | AE32 | 100 / 100 | 0.95507 / 0.67410 / 0.22879 | 0.89628 / 0.67808 / 0.21694 |
| chamber | off | Raw103 + AE32 | 99 / 100 | 0.88365 / 0.61098 / 0.33981 | 0.86451 / 0.63348 / 0.27146 |
| chamber | global | AE32 | 100 / 100 | 0.94928 / 0.67331 / 0.23811 | 0.88866 / 0.66767 / 0.23019 |
| chamber | global | Raw103 + AE32 | 100 / 100 | 0.88536 / 0.61279 / 0.33726 | 0.85303 / 0.61977 / 0.29069 |
| chamber | global-local | AE32 | 99 / 100 | 0.92460 / 0.65348 / 0.27721 | 0.90217 / 0.68315 / 0.20662 |
| chamber | global-local | Raw103 + AE32 | 97 / 100 | 0.83222 / 0.57406 / 0.41443 | 0.83375 / 0.59698 / 0.32239 |

同一 Raw103 基线的完整 Testing 分数（RMSE / MAE / R²）为 fluxnet 85.98616 / 47.24520 / 0.72314，chamber 0.86397 / 0.63834 / 0.27237。以下为 Testing 土壤缺失分组，单元格顺序同上。FLUXNET 三组各有 5,732 / 1,462 / 788 条，Chamber 各有 1,060 / 40 / 176 条。

| 产品 | 输入与 Encoder | 全有效 | 部分缺失 | 全缺失 |
|---|---|---|---|---|
| fluxnet | Raw103 | 76.16894 / 39.83646 / 0.62801 | 48.80783 / 33.56270 / 0.86370 | 168.14042 / 126.52278 / 0.72808 |
| fluxnet | AE32，off | 83.14013 / 49.04294 / 0.55680 | 59.00273 / 35.38065 / 0.80082 | 152.34982 / 104.26045 / 0.77676 |
| fluxnet | Raw103 + AE32，off | 74.69218 / 39.49490 / 0.64229 | 44.00244 / 29.94398 / 0.88922 | 146.08162 / 109.40679 / 0.79475 |
| fluxnet | AE32，global | 83.79207 / 50.89728 / 0.54982 | 63.88853 / 40.75497 / 0.76647 | 174.59188 / 120.92528 / 0.70681 |
| fluxnet | Raw103 + AE32，global | 74.41650 / 40.09351 / 0.64493 | 49.93795 / 30.66491 / 0.85732 | 159.85818 / 117.69265 / 0.75421 |
| fluxnet | AE32，global-local | 87.15055 / 54.75424 / 0.51301 | 65.73625 / 39.46667 / 0.75276 | 174.25952 / 118.47690 / 0.70793 |
| fluxnet | Raw103 + AE32，global-local | 78.49402 / 41.15363 / 0.60495 | 46.58387 / 29.60816 / 0.87584 | 154.17397 / 115.21560 / 0.77138 |
| chamber | Raw103 | 0.90296 / 0.67745 / 0.26253 | 0.75760 / 0.55109 / 0.21626 | 0.60888 / 0.42266 / 0.24529 |
| chamber | AE32，off | 0.93427 / 0.71576 / 0.21050 | 0.81838 / 0.51628 / 0.08546 | 0.64408 / 0.48789 / 0.15553 |
| chamber | Raw103 + AE32，off | 0.90594 / 0.67791 / 0.25765 | 0.71848 / 0.50391 / 0.29510 | 0.59843 / 0.39535 / 0.27098 |
| chamber | AE32，global | 0.92718 / 0.70568 / 0.22244 | 0.83748 / 0.57626 / 0.04228 | 0.62330 / 0.45955 / 0.20913 |
| chamber | Raw103 + AE32，global | 0.89263 / 0.65810 / 0.27931 | 0.69086 / 0.49775 / 0.34826 | 0.60674 / 0.41666 / 0.25059 |
| chamber | AE32，global-local | 0.93140 / 0.70932 / 0.21535 | 0.80461 / 0.52071 / 0.11598 | 0.72729 / 0.56248 / -0.07676 |
| chamber | Raw103 + AE32，global-local | 0.86634 / 0.62339 / 0.32115 | 0.72457 / 0.50175 / 0.28310 | 0.63258 / 0.45955 / 0.18540 |

拼接特征后，FLUXNET Testing RMSE 从 off 的 80.42181 升至 global 的 83.40486 和 global-local 的 84.66755。Chamber 则从 0.86451 降至 0.85303 和 0.83375。全缺失和部分缺失应分别看，尤其 Chamber 部分缺失仅 40 条。单次 seed 的两个产品方向相反，无法据此给出普遍改善或普遍退化的结论。

## Simulation Pretraining

### 原生标签、矩形和特征顺序

按产品、Train/Validation 各取 32 个不同真实成员，共 192 个，从源 NetCDF 坐标、标签及日历独立还原位置、时间区间和 `mg CH₄ m⁻² day⁻¹` 标签。TEM 两个产品按原生经纬度各加一次 0.25° 修正格心，月产品的空间维顺序是 longitude、latitude。MeMo 用原始 1° 格心。日 Query 终点为次日，月 Query 终点为下月首日，均为半开区间。TEM 日排除无效日槽、缺测和负 emission，保留 0。TEM 月本身就是日均，保留原符号和有效零值。MeMo 负原始 uptake amount 不入池，对有效月总量取负、除以实际日数。抽样包含 28、29、30、31 天。相对独立读取的标签最大绝对差为 TEM 两项 0、MeMo 2.23×10⁻¹⁶。适配、格心和时间定位见 [moe/data.py 第 27–45、103–120、178–213、239–265 行](moe/data.py#L27)，成员发布见 [moe/simulation.py 第 249–340、393–415 行](moe/simulation.py#L249)。

正式清单为[覆盖过滤后的 simulation.json](moe/runs/simulation-nc-covered-v1/simulation.json)。[既有覆盖审计](moe/runs/simulation-coverage-performance-v2/audit/coverage.json)复核了 74,426 个合法矩形，TEM daily、TEM monthly 和 MeMo 各有 2,145、2,147、0 个位置无有效 5 km NC 映射，合计从原清单排除 3,292,504 个 Train 和 6,437 个 Validation 成员。[发布过滤](moe/simulation_coverage.py#L444)和[运行时矩形读取](moe/global_features.py#L519)均按矩形索引处理，仅点位允许 fallback。对三产品各取 3 个真实矩形，将预聚合 0.5°/1° NPY 与原生 Raw103 逐列比较。NPY 对每个时间步先在原生支持上求有效空间统计，Raw 路径随后在当前 Query、历史 1–7 天及 8–90 天分别做时间统计。与逐 Query 原生 gather 相比最大绝对差 **2.3842×10⁻⁷**。此前 78 条产品 Query 和 2 条全日历探针的归档审计最大差约 3.58×10⁻⁷。

AE32 仍在各自的 5 km 像元上独立编码后做空间汇合。上述 9 个 Query 分别涉及 459、294、240、116、144、152、108、140、130 个像元，独立逐像元编码再聚合与正式批处理的最大差 **0.00032151**，无矩形 fallback。最终 135 列顺序为 Raw103 然后 AE32。Simulation 与 Observation 的 provider 指纹均为 `12fb17e443d249454ce603a7d9c32a6b52949ad16c2fd5661332b8102d2136be`，指向同一 off encoder、驱动列定义、归一化及声明的环境来源。分别见 [preprocessing/rectangular_environment.py 第 197–206 行](preprocessing/rectangular_environment.py#L197)、[moe/rectangular_raw.py 第 73–115 行](moe/rectangular_raw.py#L73)、[baseline/features.py 第 50–114 行](baseline/features.py#L50)、[moe/global_features.py](moe/global_features.py#L60)。

### 固定 K 的完整运行与采样

| 产品 | Training | Validation | Train 年份 | Val 年份 |
|---|---:|---:|---|---|
| TEM daily emission | 67,026,589 | 120,050 | 1979–2010 | 2011–2018 |
| TEM monthly uptake | 24,617,088 | 60,336 | 1979–2012 | 2013–2020 |
| MeMo monthly uptake | 2,279,951 | 11,943 | 1990–2005 | 2006–2009 |
| 合计 | **93,923,628** | **192,329** | | |

每产品内角色年份分离，位置可重用。不同产品可以覆盖相同年份，不应将其解释为所有产品统一的留出年代。既有成员审计报告角色内无重复、同产品训练验证相交为零。本次抽样核对上述成员与时间条件，没有重扫 9,392 万行。[SimulationEpochSampler](moe/simulation.py#L625) 只对全池建立一次 seed 42 的排列，取互斥的 epoch 切片，再在不跨越该切片的局部块（最多 64 批）内重排。恢复校验成员身份、轮内顺序摘要和已提交游标。[训练状态保存与续训](moe/training.py#L769)。

[正式 metrics.jsonl](moe/runs/simulation-global-physics-nc-covered-v1/metrics.jsonl) 的 47 个连续 epoch 均已核对。前 46 轮各 2,000,000 条和 977 个更新，末轮 1,923,628 条和 940 个更新，共 45,882 步。累计成员数 93,923,628、覆盖率 1.0。完整 Validation 每轮 192,329 条，共 9,039,463 次验证访问。没有跳过非有限梯度的步。日志字段 cumulative_unique_samples 由计划/游标计数，本身不能独立证明无重复，本结论还使用了互斥切片逻辑、原成员审计和小面板的顺序复算。训练选择准则是全成员加权 normalized MSE。首轮 Train/Val 为 0.404384/0.388552，best 第 46 轮为 0.178482/0.238122713（step 44,942），last 第 47 轮为 0.179360/0.239572321。两个 checkpoint 实际均为 K=4，last 记录的 best_epoch 仍为 46。

| 完整 Validation 产品 | epoch 46 RMSE / MAE / R² | epoch 47 RMSE / MAE / R² |
|---|---|---|
| TEM emission | 114.03470 / 37.17857 / 0.895730 | 113.50383 / 37.25182 / 0.896698 |
| TEM uptake | 1.48130 / 0.37955 / 0.596649 | 1.49620 / 0.37747 / 0.588489 |
| MeMo uptake | 0.55084 / 0.24227 / 0.001076 | 0.47816 / 0.23905 / 0.247297 |

| 轮、任务 | 4 个专家的平均 router weight，依序 | 4 个专家的 argmax utilization，依序 |
|---|---|---|
| 46 emission | .24282 / .24652 / .24973 / .26093 | .22360 / .29155 / .20847 / .27638 |
| 46 uptake | .35595 / .05017 / .46607 / .12780 | .35312 / .01361 / .58397 / .04930 |
| 47 emission | .2440 / .2469 / .2495 / .2596 | .22494 / .29156 / .20880 / .27470 |
| 47 uptake | .35578 / .04868 / .46870 / .12684 | .35256 / .01208 / .58739 / .04797 |

第 46 轮 emission / uptake 的 router entropy 为 0.92466 / 0.87775，对应有效专家数 2.5210 / 2.4055。uptake 的赢家明显集中，比平均 soft weight 看起来更集中。未取得任何单一专家一定负责 MeMo 的证据。

### MeMo 低 R² 的诊断

- **独立复算**　读取全部 11,943 个固定 MeMo 验证标签，均值 −0.80521403、总体标准差 0.55113424，按 `1 − (RMSE / σ)²` 复算 epoch 46 得 0.00107607。在真实 MeMo 验证池以 seed 728 无放回抽 512 条，用正式 best 和 last 分别前向，独立反归一化后用 NumPy 计算。best 的 RMSE/MAE/R² 为 0.39748342/0.24554838/0.47866457，与项目 accumulator 的差小于 3×10⁻⁹。last 为 0.38887526/0.24155675/0.50100083。此子集只说明评价实现的一致性，完整集指标以上表为准。
- **波动来源**　全验证 R² 的最低值为 epoch 4 的 −4.55468，最高为 epoch 29 的 0.29050。512 条样本中，误差最大的 5 条分别贡献 best/last 平方误差总量的 33.8%/32.5%。较小的标签方差和少数大误差都会放大 R² 的波动。
- **优化目标**　MeMo 只占 Training 的 2.43%、Validation 的 6.21%。模型共用 uptake head 和训练池 uptake 的均值 −0.606591、标准差 2.080654。emission 分别为 136.096510、329.496064。Simulation 的 sample-equal reduction 将三产品的标准化误差按成员汇合，选模也不单独最大化 MeMo R²。共享表示和区域差异可能限制 MeMo，模型没有单独的 MeMo 输出头。已检查标签符号、月长、空间支持、读入和度量，未见足以解释差距的实现错误。当前记录不足以把余下差距定因于容量。没有依据因这项 R² 直接更改模型或重训。

## Growing MoE

### 触发、预算与提案支持

| 设置 | Simulation evaluate | Observation evaluate |
|---|---:|---:|
| 检查时点 | 主训练 epoch 边界 | 主优化器成功更新步 |
| warm-up / 最小间隔，步 | 977 / 900 | 60 / 30 |
| 连续低改善次数 / 相对改善下限 | 3 / 0.5% | 3 / 1% |
| cooldown，步 | 1,954 | 100 |
| 最大专家数 / 完整比较预算 | 8 / 4 | 8 / 4 |
| 目标残差最小同号率 | 0.51 | 0.60 |
| 单支候选训练步 / LR | 12 / 0.0001 | 16 / 0.0001 |
| 历史分组允许的 normalized MSE 增量 | 0.015 | 0.025 |

Simulation 主训练先完成一个 epoch，再运行增长检查、完整验证和选模。Observation 在达到设定的成功优化步时检查。第一次监测建立 baseline，以后比较相邻两次固定 Training probe 的总 data loss，用 `(前值−当前值)/max(|前值|,1e−12)`。改善达到阈值时 streak 清零，连续 3 次低于阈值才可触发。监测间隔是下限，Simulation 不会为了精确凑 900 步切开 epoch。Warm-up、cooldown、专家数、预算分别有检查。完成一次四支比较即消耗一次预算，拒绝同样消耗。单次比较不是四次预算。触发后因环境结构或支持不足被跳过，不消耗比较次数，但会重置 streak、进入 cooldown。预算耗尽后停止 evaluate 检查，因此最多四次被拒就会耗尽机会。[监测和提案](moe/growth.py#L168)、[预算和检查调度](moe/growth_run.py#L180)、[Simulation 配置](moe/configs/moe_simulation_growth.yaml#L104)。

每个任务取标准化残差平方最大的约 25%（至少 128 个），用硬样本环境质心与该任务已初始化的专家 signature 比较，选方差尺度下最近的 parent。以硬样本内离散度除以任务全部样本的背景离散度，阈值 1.25。支持条件为至少 3 个时间期（月）及 3 个不同上下文，单边符号支持用较多一侧的样本数除以硬样本总数。满足条件的任务中选平均平方残差最大的。该流程不在任务内部另做多峰聚类，支持样本可能来自多个不同模式，亦可能因为正负两侧接近而被拒。属于算法与定标限制，见 P2-1。[候选构造](moe/growth.py#L213)。

### 固定 Probe 的实际覆盖

按正式 Simulation 配置的 seed 43/44 独立重建了训练/验证各 12,288 条的有序抽样成员。三个产品均覆盖各自角色的所有年份。区域数按 30° 纬度 × 60° 经度分箱，高纬按 |纬度|≥60°。该表衡量覆盖范围，不代表每个细格或长尾标签都有足够样本。

| 产品 | Train / Val 条数 | Train / Val 占据区域数 | Train / Val 高纬条数 | Train / Val 标签中位数 |
|---|---|---|---|---|
| TEM emission | 8,698 / 7,640 | 28 / 27 | 1,992 / 1,718 | 44.7 / 49.1 |
| TEM uptake | 3,265 / 3,923 | 28 / 27 | 692 / 914 | −0.0804 / −0.0852 |
| MeMo uptake | 325 / 725 | 22 / 26 | 70 / 151 | −0.8502 / −0.8768 |

Observation Training probe 的 FLUXNET 为 1,938/23,954 条、6/31 站。Chamber 为 1,753/4,313 条、299/982 站。Chamber 标签第 5 分位为 −2.8189，全训练为 −3.3917，第 95 分位均为零。Validation probe 的 FLUXNET 为 3,886/7,982 条、24/31 站，Chamber 包含全部 1,247 条、379 站。增长比较用固定 probe，正式 Observation 每轮早停和 best 用全部 9,229 条 Validation。

### 四支候选、保护条件与接纳后的状态

| 候选 | 开放梯度的参数 | 候选 optimizer 起点 |
|---|---|---|
| Router-only | router | 新建 |
| Fixed-K Expert + Router | 全部专家和 router | 新建 |
| Fixed-K Continued | live 原来可训练的全部模型参数 | 独立复制 live 参数 moments，使用候选 LR |
| Growing-K | 复制 parent 得到的新专家和其 router 分支 | 新建 |

四支均从同一 live 深拷贝，使用同一固定 Training probe、顺序、步数上限和每支重置的候选 RNG。候选 criterion 为独立的冻结副本。原专家没有在 Growing-K 内被反向更新。新 router 分支可为两个任务学习路由，Growing-K 仅刷新新专家的环境 signature。对照组 signature 更新和温度语义见 P2-2。正式配置候选之间无主 scheduler 步进，历史 Validation 只在评估态前向，无标签梯度进入候选。实际接纳还校验候选成员摘要、样本与成功更新数。[参数隔离](moe/growth.py#L21)、[候选轮训与公平性记录](moe/growth_run.py#L249)。

Split 复制 parent expert、router 和环境 signature，将父子路由质量分半。共享 trunk 不变。独立检查拆分瞬间预测最大变化 1.79×10⁻⁷，父子路由权重和相对原 parent 的最大变化 1.20×10⁻⁷。接纳要求整体 MSE 优于最强 Fixed-K、目标任务 MSE 优于该任务最强 Fixed-K，均需超过 0.0001。整体增益还要大于 `1e−8 × 新增参数数`。全体和目标样本的配对改善比例分别须严格大于 0.20（P1-3 指出基准问题），目标任务的新专家平均软权重至少 0.005。并逐项检查相对 live 的历史及其阶段、当前非目标组退化和支持数。拒绝保留 live，接受时记录唯一 expert ID、parent、出生阶段和 before/birth checkpoint，刷新 fingerprint。迁移时原参数继承 live moments，新训练分支继承 candidate moments，恢复 live 的 optimizer group 设置和 scheduler 状态。模型状态中保存动态拓扑。[split](moe/model.py#L350)、[判决与保护](moe/growth.py#L299)、[状态迁移](moe/growth_run.py#L97)。

### Simulation 真实小面板、接纳及恢复

正式配置的输出目录 `moe/runs/simulation-global-physics-growing-v1/` 在本次审查时不存在。固定 K 的 47 轮运行是 monitor 模式。下面的接纳/拒绝证据来自真实数据和归档的限额实验，不提供全池正式增长的性能估计。

在[归档面板](moe/runs/growth-gpu-2026-12-09/simulation/verification.json)之外独立重建 seed 17 的六组产品/角色 rank，六个 SHA 均匹配。Train 192 条（144/36/12），Val 120 条（72/30/18）。从 before checkpoint 在临时目录调用真实训练入口的拟合路径，重放接受、拒绝和出生后续训，独立运行用 0 worker。在 step 4 的四支候选各见 **256 条、8 次更新**，成员摘要均为 `ae1e16f92741…`。四支合计 1,024 条、32 次更新，未推进主训练游标。

| 同一验证面板 | Live K=4 | Router-only | Fixed-K Expert + Router | Fixed-K Continued | Growing-K |
|---|---:|---:|---:|---:|---:|
| normalized MSE | 0.474945 | 0.452776 | 0.416681 | 0.491347 | 0.355820 |

放宽的小面板阈值下接纳 `expert_g000000`，整体相对最强固定模型改善 0.060861，目标任务改善 0.119723。epoch 2 **接纳后**对全部 120 条验证，score 0.355819786、K=5，epoch 3 为 0.353177989。改用拒绝条件时原因为 `effect_size` 和 `target_task_effect_size`，epoch 2 / 3 为 0.474944532 / 0.468088679，均为 K=4。重放接受和从 birth 恢复的最终张量与各自归档逐元素一致。拒绝结果与无增长 fixed control 的最终状态逐元素一致。比较项目包括模型、optimizer、scheduler、scaler、RNG、expert IDs 和主训练 epoch 顺序与游标。接纳试验使用了诊断用候选 LR 0.025 和放宽的决策门槛。

另从本次隔离 run 在 step 4 **刚拒绝而尚未进入当轮验证**时保存的状态、step 5 **下一轮主训练中途**保存的状态分别恢复。两次到达末轮后，模型、optimizer、scheduler、scaler、RNG、expert IDs、主池顺序与游标、候选费用、已比较次数和主 optimizer 步数均与不中断运行完全一致。连同从 before 和 birth 的重放，覆盖了接受、拒绝、出生边界及一般轮内中断。没有中断任何正式进程来模拟这些情形。

另据[归档正式规模 probe 试算](moe/runs/growth-gpu-2026-12-09/simulation/production-probe-cost.json)，从固定 K epoch 46 出发，四支各 12 次更新，共另外访问 98,304 条、48 个候选步，Train/Val probe 各 12,288 条。该次对照因整体 effect、目标 effect 和复杂度惩罚被拒。初次训练 probe 35.72 秒、比较 35.12 秒。正式主池不放回限定的是主训练的成员与计数，已接纳专家可以额外从重复访问的 probe 中学习，这部分成本另计。

## Observation Fine-tuning 与独立 Testing

### 继承、成员与训练定义

实际 parent 为固定 K 的 Simulation 第 46 轮 best。读取权重文件计算 SHA-256 为 `f835b4be1cbbb245e6db473de4b1134b8a2ad58741969e620230720dbf81f8ee`，与 Observation 的 lineage 相同。核对了冻结 encoder 张量和继承的两个 label normalization 记录。Observation 继承专家及 router，再用自己的训练成员微调。135D provider 冻结。归档真实小面板也记录了起始 MoE 权重、标签尺度及冻结 encoder 与 parent 一致。[Observation 有效配置](moe/runs/observation-global-physics-growth-v1/effective_config.json)、[面板继承核对](moe/runs/growth-gpu-2026-12-09/observation-panel/verification.json)。

逐行核对 [Observation snapshot](moe/runs/splits-v3/initial_observation.json) 与 [MLP temporal manifest](baseline/runs/manifests-v1/baseline-temporal-v1.json)，六个产品/角色组合的成员、顺序、标签和权重相同。三种跨集合配对的完全相同 Query 交集均为 0。逐站点核对训练、验证、测试的时间区间，无跨角色时序倒置或重叠。Shared sites 符合 temporal split 定义，此测试衡量同类站点上的未来时间泛化。

| 产品 | Training 标签 / 不同 Query | Validation 标签 / 不同 Query | Testing 标签 / 不同 Query |
|---|---|---|---|
| FLUXNET | 23,954 / 23,954 | 7,982 / 7,982 | 7,982 / 7,982 |
| Chamber | 4,313 / 3,690 | 1,247 / 1,061 | 1,276 / 1,073 |
| 总标签 | **28,267** | **9,229** | **9,258** |

同一集合内 Chamber 可在相同空间时间支持上保留不同观测标签。这些记录在 MLP 和 MoE 中均按原成员计入。Evaluation 的单位是标签，特征可以按唯一 Query 复用。没有发现跨集合重复标签进入训练或选模的证据。

Observation 的任务权重均为 1，每个 batch 先在各 source/task 内对有效标签的标准化误差取均值，再相加。Validation 累积完整集合后做相同的分组加总。第 18 轮恰为 `0.0333569069 + 0.1452906113 = 0.1786475182`。有效配置的 validation_weighting 为 sample_equal，指组内按观测标签计权。此阶段的总分是两个组均值之和。Simulation 另开 sample_equal_loss，按全池成员求均值。[MoELoss.grouped_risk](moe/model.py#L477)、[EpochMetrics.result](moe/training.py#L219)、[阶段设置](moe/training.py#L1178)。

### 早停、增长事件与最终指标

[正式日志](moe/runs/observation-global-physics-growth-v1/metrics.jsonl)有 1 次 startup、23 个完整 epoch、41 个 growth_monitor。每轮 56 个成功更新。最大轮数 100，第 18 轮 best（step 1,008，score 0.1786475182）。第 23 轮 last（step 1,288，score 0.1863128527）。实际读取两份 checkpoint 均有 4 个专家。每轮评估全部 9,229 条 Validation。best 取严格更低的完整分数。early stopping 按相对上次满足改善门槛的分数计算，要求绝对改善超过 0.0001，patience 5。第 19–23 轮 stale 依次为 1–5。ReduceLROnPlateau 用同一 score、自己独立的阈值和 patience，epoch 14 后学习率从 0.0003 到 0.00015，epoch 21 后到 0.000075。增长分支接纳后仍要用完整 Validation 更新 stale，没有无条件清零。[完整验证、scheduler 和保存顺序](moe/growth_run.py#L433)、[早停实现](moe/training.py#L727)。

从 step 60 至 1,260 每 30 步检查一次。首末 probe loss 为 0.224045 和 0.103511。41 次均记录 `plateau_window`，streak=0 有 23 次，streak=1 有 14 次，streak=2 仅在 480、870、960、1,140 四步出现，其后均恢复改善。**触发 0、提案 0、接纳 0、拒绝 0，比较预算使用 0/4**。没有任何一次进入残差同号率筛选，不能将该门槛解释为本次正式运行保持 K=4 的直接原因。旧的 Observation 小面板另有一次拒绝，其原因是 `complexity_penalty`、`effect_size`、`target_task_effect_size`，不计入正式运行。

| 模型、数据 | FLUXNET RMSE / MAE / R² | Chamber RMSE / MAE / R² |
|---|---|---|
| Observation MoE best，Validation | 60.17874 / 30.82279 / 0.741184 | 0.79308 / 0.55024 / 0.468209 |
| Observation MoE last，Validation | 65.13976 / 32.56009 / 0.696753 | 0.79836 / 0.56095 / 0.461112 |
| Observation MoE best，Testing | **106.71089 / 53.13374 / 0.573595** | **0.79478 / 0.57300 / 0.384255** |
| 原 Raw103 + off AE32 + MLP，Validation | 54.37076 / 32.40515 / 0.788731 | 0.88365 / 0.61098 / 0.339815 |
| 原 Raw103 + off AE32 + MLP，Testing | 80.42181 / 44.64738 / 0.757812 | 0.86451 / 0.63348 / 0.271465 |

相同 Testing 成员上，MoE 的 FLUXNET 三项指标均较拼接 MLP 差，Chamber 三项均较好。两者在预训练、联合或分产品拟合、标签尺度、模型和训练预算上均有差异，这个比较不能估计增长单独带来的效应。

### 独立 Testing 的真实入口

本次实际加载的 Observation best 文件 SHA-256 为 `24749ec403177209920ce3fe03a5e73206b0a1092c30d3cd1235ca2cff8240c0`。同目录 last 的文件 SHA-256 为 `41aef30600b90c0ab3020ddf32dc6e1814743041f1f4a38389b889957afdfc33`，二者可独立区分。

[moe/evaluate.py 第 41–50 行](moe/evaluate.py#L41) 已正确解包 `ref, manifest = _read_snapshot(...)` 后调用 `loader_partitions([(ref, manifest)], ..., roles=("testing",))`。使用正式的 `initial_observation` snapshot，实际命中了原 tuple 问题所在分支。在 GPU 空闲时，独立进程从项目根目录运行下列命令，标准输出写入本轮临时目录。训练/项目目录中的 testing.json 仅用于事后对照。

```bash
python -m moe.evaluate --config moe/configs/moe.yaml \
  --checkpoint moe/runs/observation-global-physics-growth-v1/best.pt \
  --device cuda --batch-size 512
```

运行读到 7,982 条 FLUXNET 和 1,276 条 Chamber，共 19 批。两个产品的原始输出指标与[留档 Testing](moe/runs/observation-global-physics-growth-v1/testing.json)逐项精确相等。另按入口默认 2048（5 批）运行，同样覆盖全部成员，FLUXNET RMSE/MAE/R² 为 106.72127/53.13461/0.573512，Chamber 为 0.79484/0.57308/0.384163。前向批形状在 BF16 路径引入微小数值差，见 P3-1。命令显式选定 best，训练及 growth 仅读取 Train、Validation 和历史 Validation。未发现本次 Testing 参与参数更新、早停、增长阈值选择或 best selection 的路径。同一 Testing 成员已用于过去的 MLP 研究，也不构成一个全新外部验证队列。

## 性能与现有缓存

正式第一轮 Training/Validation 为 888.70/100.22 秒，23 轮中位数为 805.67/57.66 秒。startup 至末条 epoch 的墙钟约 22,678.7 秒，逐轮 train+val 计时合计 20,098.2 秒。差额包括监测及其他阶段开销，现存记录不足以把它全部分解为 I/O 或 worker 等待。41 次固定 Train probe 共涉及 3,691×41 = 151,331 次额外成员表示访问。没有候选比较，因此正式耗时中不存在反复对历史 Simulation Validation 编码的候选开销。若未来触发，单次检查可为 live 和四个候选共用同一份 probe 特征，跨检查仍重新计算。

下游保存了每产品唯一 Query 的 **Raw103 FP16** SQLite 和每 encoder 的 **AE32 FP32** 缓存。FLUXNET 39,918 个、Chamber 5,824 个，共 45,742 个。拼接为 135D 发生在进程内。将 FP16 列读入 FP32 无法恢复原始精度。[Raw 缓存](baseline/raw_ablation.py#L86)、[下游拼接](encoding/global_ae_downstream.py#L345)。用 P2-3 的同样 128 条比较，在线 Raw 与离线解码的最大绝对差 0.00139380，在线 Raw 转 FP16 后逐位相同。AE32 最大差 0.00032419。未找到能同时保证这次在线列值和精度的、现成的持久 FP32 135D 成品。

因此可直接复用原缓存来复现离线 MLP。要保持当前 Observation 在线语义，建议从已验证 provider 一次产生 FP32 135D 并按唯一 Query 对齐。45,742×135×4 约 **23.56 MiB**，按 46,754 个标签逐行存储约 **24.08 MiB**，均未含索引。缓存身份至少含完整空间时间 Query、encoder 权重、特征列序与归一化、原生环境产品版本、精度和行映射。重复标签应共享特征而保留各自 label/weight。先复核 NC/fallback 和三个 split 的列值、再计时。现有结果支持优先处理 Raw 点位重复读取，对更换 DataLoader 或 NFS 的收益尚无独立定量估计。

## 验证边界与研究结论

| 模块 | 本轮独立验证 | 静态审查、归档证据及尚未验证的范围 |
|---|---|---|
| Environmental Embedding | 真实序列三模式 forward、同一 GRU 调用、off 一步梯度与参数更新、短窗未来扰动、四 Query 导出、旧 checkpoint 恢复和重导出 | 完整训练成员按计划与记录核对，未重新训练三个 AE。短窗因果实测与年度可见性源码相符 |
| Global / Local CL | CPU 循环 reference 与 CPU/CUDA 输出逐 anchor 一致，遮罩与空行梯度、GRU/投影反传、正式 best、真实 batch reduction、有效秩与五个替代输入面板 | 完整 503 万条 Validation 的数值读正式记录，未独立重跑全部 AE 验证。局部混合 shortcut 和跨 seed 泛化仍未确定。P1-4 影响目标解释 |
| Simulation Pretraining | 原始标签和格心 192 条、9 个矩形 Raw/像元级 AE 数值、MeMo 两个真实 checkpoint 前向、完整 MeMo 验证标签和 R² 分母 | 核对全部 47 轮日志、best/last、原始成员审计及 sampler。未重新扫描全池、物化环境产品或重跑训练 |
| Growing MoE | 真实 Simulation 小面板实际出生、拒绝、接受当轮完整验证、before/birth/拒绝后/轮内恢复，路由质量与参数状态核对 | 正式规模的 probe 对照有归档，完整 Simulation growing run 缺失。全局 gate、代表性及 P1-3 限制接纳结论。正式 Observation 从未增加专家 |
| Observation Fine-tuning | 父 checkpoint 字节 SHA、冻结权重、标签统计、全成员交集及时间边界、两份 checkpoint 的 K 和 fingerprint、多 worker 续训反例 | 正式 23 轮及早停从归档核对，并用受控回归覆盖早停与恢复。连续训练的预测可用，受影响的响应诊断与中断续训见 P1-1/2 |
| Independent Testing | 从正式 best 和真实 snapshot 完整运行入口两次，原 batch 精确复现两个产品分数。12 个下游 MLP 的完整 Testing 及土壤分组由权重重算 | 同一面板上的比较有相同观测成员。未实施额外外部留出、多 seed 或新长期训练 |
| 性能与复现性 | 真实点位冷/热重复、在线与缓存逐列数值及缓存身份。主训练与候选分账在小面板重放 | 未做 NFS 服务端 profiling，未实现新缓存。单次短测不直接外推整轮加速比 |

还需区分监督标签独立与气候年代的独立。按 Observation manifest 起始年计数，FLUXNET Testing 的 7,982/7,982 条（2010–2018）和 Chamber 的 1,148/1,276 条落在 research AE 的 1979–2020 环境预训练年代，余下 128 条落在环境验证年代。此处核对的是年份重叠，没有证明是同一像元训练成员。三组冻结表示使用相同的环境时间划分。当前结果可以称为按站点时间切分的观测标签测试。要支持“在这些测试年代之前完成所有预训练”的外推主张，需要另建带统一时间截点的研究设计。

辅助执行的定向回归为 17 passed、1 skipped、30 deselected。裁决依据还包括独立 reference、真实源数据、正式权重复算和隔离恢复实验。原始下游记录可查 [off](data/methane_data/environment/task2_global_ae_v1/research/temporal_physics_bs2048/downstream/results.csv)、[global](data/methane_data/environment/task2_global_ae_v1/research/temporal_physics_global_bs2048/downstream/results.csv)、[global-local](data/methane_data/environment/task2_global_ae_v1/research/temporal_physics_global-local_bs2048/downstream/results.csv)。本次交付仅为审查报告。当前最值得先修的是 Observation 续训成员顺序，以及在使用正式 checkpoint 做专家响应分析前重算 fingerprint。已有连续正式预测没有整体重训要求。

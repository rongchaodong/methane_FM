# 项目状态

当前入口和数据版本见文末 Task 6A。较早条目记录当时的实现和结果。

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
- 真实 JEPA 小规模验收覆盖 CPU、RTX 5000 Ada、观测微调和候选接纳。Task 1 位图上的 192 条 Training 和 96 条 Validation 小基准测得 CPU 在线约 114、缓存约 1,104 标签/秒，GPU 在线约 117、缓存约 851 标签/秒。基准缓存位于 `/tmp`。CUDA BF16 通过，FP16 在调试数据上跳过 3 次溢出更新。全量缓存的存储与吞吐仍需验证。Growth 阈值待 Task 3 按归一化尺度标定。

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

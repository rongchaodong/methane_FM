# 甲烷预测分布分析

从仓库根目录运行，使用已有的 `fm` 环境和归档文件。

```bash
conda activate fm
python -B -m analysis.prediction_distribution
```

## 模型与数据

两个产品各自使用 [temporal.yaml](../baseline/configs/temporal.yaml) 对应的独立 `raw` 基线 `MethaneMLP`（103 → 32 → GELU → 1，seed 42）。同一产品的三个划分共用验证集选出的 `best.pt`。

| 产品 | Training | Validation | Testing | 轮次 | Checkpoint |
|---|---:|---:|---:|---:|---|
| Chamber 月尺度吸收 | 4,313 | 1,247 | 1,276 | 99 | [best.pt](../baseline/runs/temporal-v1/raw/chamber/native/seed-42/best.pt) |
| FLUXNET 日尺度排放 | 23,954 | 7,982 | 7,982 | 58 | [best.pt](../baseline/runs/temporal-v1/raw/fluxnet/native/seed-42/best.pt) |

直接读取 [冻结清单](../baseline/runs/manifests-v1/baseline-temporal-v1.json) 的站内时间划分，保留原有短序列、零值和重复 Query 的处理。All Samples 合并三个划分，Test Only 只取其中的 Testing。按完整 Query 只读 `baseline/runs/features-v1/raw/<product>/` 下的 FP16 输入缓存，在 CPU 上以原 BF16 混合精度推理。标签已是 mg CH₄ m⁻² day⁻¹，预测用该产品 Training 的 `prediction × std + mean` 还原到相同单位。Chamber 保留通量符号，负值越小表示吸收越强。

## 17 个环境驱动

按 [原始定义](../encoding/environment.py) 和 [DriverRegistry](../encoding/configs/environmental_jepa.yaml)，从与样本对齐的 [RawDrivers](../baseline/features.py) 缓存按列名取值。

| 类型 | 驱动 | 每个样本的取值 |
|---|---|---|
| 动态 | TAIR、VAPR、PREC、SOLR、SM | 当前日或当月的有效日均值 |
| 静态连续 | Bd、Clay、Ph、SOC、Sand、Silt、clelev | 原生像元均值 |
| 年度 | CH4_concentration、CO2_concentration | 最近已结束自然年的大气浓度 |
| 静态类别 | climatetype、cltveg、vegetation_type_11 | 沿用 4、36、13 类的类别占比编码 |

连续缺失值沿用原缓存的固定尺度零填充，缺失类别组全零。每个产品仅在 Training 上拟合 14 个连续量的标准化，再拼接类别编码，仅在 Training 上拟合 K-means（K=5，seed 42，n_init=10）。所有划分共用对应产品的变换与中心。聚类不含通量标签、预测、坐标、时间元数据、历史窗口或 embedding。簇编号只在同一产品内有效。

## 输出

[Chamber](outputs/chamber/) 和 [FLUXNET](outputs/fluxnet/) 各有三张图及一份缓存。

- `overall_distribution.png` 叠加真实值与预测值的高斯 KDE。
- `prediction_scatter.png` 以相同的横纵轴尺度绘制全部样本和对角线。
- `cluster_distribution.png` 按环境簇分五行，左列为全部样本，右列为测试集。少于 20 条时仅标注样本不足。
- `predictions.npz` 按清单顺序保存真实值、预测值、划分和簇编号。再次运行会校验归档身份并复用缓存，删除对应缓存可重新推理。

每行 KDE 用该行训练集真实值按 Scott 规则确定同一个物理带宽，左右两图共享坐标范围。FLUXNET 纵轴采用平方根刻度以显示稀疏长尾，刻度标注原密度。所有通量轴均为线性。高斯核会在观测范围外延伸，实际取值范围可对照散点图。

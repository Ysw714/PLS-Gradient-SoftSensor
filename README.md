# PLS-Gradient-SoftSensor

PLS subspace-guided gradient regularization for soft sensing under unseen operating conditions.

本仓库提供论文《PLS子空间引导梯度约束的未见工况软测量建模》的配套实现，包括 TCN 预测器、PLS 子空间构建、方向梯度约束、源侧模型选择、主要对照及已保存实验结果的核验脚本。

PLS 根据源输入与质量标签的关联构建保护子空间；训练时惩罚输入梯度在正交补空间中的分量，并在源验证误差预算内选择模型。部署只使用训练后的 TCN。

## 快速开始

建议使用 Python 3.12。Windows PowerShell 下，在仓库根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/verify.py
.\.venv\Scripts\python.exe scripts/replay_sensitivity.py
```

这两个核验命令使用包内已训练检查点、合成输入和保存结果，不下载原始数据，不训练模型。报告写入 `output/`，包括 `verification.json` 和 `sensitivity_replay.json`。

只重新汇总主实验保存结果时，可执行：

```powershell
.\.venv\Scripts\python.exe scripts/replay_results.py
```

下面其他命令中的 `python` 均指装好依赖的 Python；未激活虚拟环境时，可替换为上述 `.venv` 中的完整路径。

参考环境为 Python 3.12、PyTorch 2.9.1、NumPy 2.3.3、SciPy 1.16.3、scikit-learn 1.7.2。论文实验使用 CPU、2 线程。当前发布整理的验证范围与运行限制见 [VALIDATION.md](VALIDATION.md)。

## 阅读代码

| 内容 | 文件 |
|---|---|
| TCN 模型 | [src/model.py](src/model.py) |
| 补空间梯度正则 | [src/regularization.py](src/regularization.py) |
| 训练和源侧模型选择 | [src/pipeline.py](src/pipeline.py) |
| 外部方法适配 | [src/external.py](src/external.py) |
| 终稿 5 图、5 表与结果文件对应关系 | [docs/PAPER_MAP.md](docs/PAPER_MAP.md) |
| 历史实验与绘图源码索引 | [historical_source/README.md](historical_source/README.md) |

`configs/main.json` 记录固定实验设置。当前入口中的相关设置是代码常量，修改 JSON 不会自动改变训练参数。

## 数据与实验设置

数据源：Rieth et al., *Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation*, [Harvard Dataverse](https://doi.org/10.7910/DVN/6C3JR1)。原始数据需从提供方获取，并遵循其使用条件。

- 输入：XMEAS1–22 和 XMV1–11，共 33 个变量；预测目标为 XMEAS35。
- 数据接口窗口为 32 步；TCN 的有效感受野为末 7 步，方向约束作用于末 7×33=231 维输入。
- 源工况：正常、Fault1、Fault10。源训练 Runs1–25；源验证 Runs26–32。
- 主评价：Runs221–230；后续记录评价：Runs231–240。每批覆盖 21 类工况。两批记录均已用于论文分析，不是新的盲测集。
- 训练种子：43–49。原 PLS 维数候选为 1、2、4、8；主实验约束系数候选为 0、0.1、1、10。
- 参数敏感性另包含 r=2/4/16、λ=10，以及 r=8、λ=100；保存结果与历史训练源码位于 `results/revision/` 和 `historical_source/revision_20261026/`。

包内 `results/` 保存逐轨迹 MSE、源侧选模记录和统计汇总。`fixtures/` 保存方向基、一个原模型检查点和 12 个合成输入窗口；`results/revision/models/` 另保存 28 个参数实验检查点。原始 TEP 训练/测试轨迹、真实逐窗口预测序列不随包分发。

## 数据准备与主方法训练

以下命令会准备真实数据并启动新训练；快速核验不需要执行这些命令。

把 `TEP_FaultFree_Training.RData` 与 `TEP_Faulty_Training.RData` 放在自己的数据目录。读取器会将 RData 文件载入内存，需要足够内存。

```sh
python -m pip install -r requirements-data.txt
python scripts/prepare_source.py --rdata-dir /path/to/data --output work/source.npz
python scripts/train.py --data work/source.npz --output work/pls_s43 --seed 43 --kind pls
```

对种子 43–49 分别执行训练。`--kind` 可选 `pls`、`pca`、`global`，每次包含 λ=0 的 ERM 候选。请为每次训练指定新的输出目录。每个候选先按源验证 MSE 选择检查点，再按源误差预算与敏感度选取最终模型；评价数据不用于选模。

固定训练设置：Adam，学习率 0.0005，weight decay 0.0001，梯度裁剪 1，最多 30 轮，patience=10；每源工况每批 42 个窗口，其中 6 个窗口用于梯度正则。

## 冻结模型评价

准备 `TEP_FaultFree_Testing.RData` 与 `TEP_Faulty_Testing.RData` 后执行：

```sh
python scripts/extract_target.py --rdata-dir /path/to/data --batch main --output work/main_raw.npz
python scripts/evaluate.py --selection work/pls_s43/selection.json --source-data work/source.npz --raw-target work/main_raw.npz --output work/pls43_main.npz
```

`--batch later` 对应 Runs231–240。评价入口接收原始物理单位数据：`x` 形状为 `(N,960,33)`，`y` 为 `(N,960)`，`fault`、`run` 为 `(N,)`。

评价输出为源标准化标签尺度下的逐轨迹 MSE。七种子统计先分别汇总各种子的 MSE 并开方，再计算 RMSE 的均值和样本标准差。源工况组成比较另使用共同 16 类未见工况及物理尺度，详见结果映射。

## 主要对照

```sh
python scripts/train_external.py --data work/source.npz --output work/gdro_s43 --seed 43 --family gdro
python scripts/train_external.py --data work/source.npz --output work/qr_s43 --seed 43 --family qr
```

评价沿用 `scripts/evaluate.py`。GDRO 与 QR-SAE 是本文任务下的适配实现。便携 GDRO 入口训练全部 9 个候选；历史调度曾复用 T=1、η=0.01 的候选。这是调度安排差异。第三方方法及库的引用见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 结果回放与复现范围

- `scripts/replay_results.py`：从保存的误差和记录重新汇总主批、后批、源组成及选模/标签配对结果，包含 95 项核对。
- `scripts/verify.py`：检查原检查点在合成输入上的预测、感受野、投影恒等式、梯度、主要对照公式及文件完整性。
- `scripts/replay_sensitivity.py`：核对参数实验的 16 个配置汇总、32 个配对区间、7 个扩展候选选择，以及 28 个新增检查点的合成输入预测。
- [results/matching](results/matching/README.md)：补齐终稿匹配分析的后续种子记录，包括未匹配候选和反向结果。

便携训练入口覆盖主源设置的本文方法与主要对照。源组成、错配方向和新增参数实验的完整训练流程仍通过历史源码追溯，依赖原实验目录及缓存。图 2(b) 的真实轨迹和最终全部图形没有统一的一键重绘入口。

原始 RData → 全部模型从头训练 → 全部论文图表这一完整链路尚未在发布包中重新执行。历史验证与本次验证分开记录在 [VALIDATION.md](VALIDATION.md) 中。

## 版本与许可

本发布副本基于 2026-11-12 修订代码包整理，文档映射对齐当前 5 图、5 表终稿。整理不改变模型计算、超参数、检查点或保存的实验数值，也未新增训练。

**当前尚未指定开源许可证，待作者确认。** 本包准备为 GitHub 仓库使用，但暂不声明 MIT、GPL 或其他许可。第三方依赖与数据仍遵循各自的许可。公开与正式开源前需补充最终许可说明。

`SOURCE_MANIFEST.json` 记录历史源码来源；`FILES_SHA256.json` 记录本发布副本的文件哈希。确认修改内容后，运行 `python scripts/update_manifest.py` 更新清单，再运行离线核验。清单覆盖项目代码、文档、结果及许可证，排除环境和运行输出；它不替代修改审查。不要把私有原始数据、环境目录和运行缓存提交到仓库。

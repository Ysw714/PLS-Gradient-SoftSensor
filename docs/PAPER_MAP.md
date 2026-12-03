# 论文与代码、结果的对应关系

本表对应《PLS子空间引导梯度约束的未见工况软测量建模》当前终稿的 5 图、5 表。历史文件名和历史脚本中的图表编号沿用实验记录；查找终稿内容时，以本页为准。

## 方法实现

| 内容 | 文件 |
|---|---|
| TCN 预测器 | [src/model.py](../src/model.py) |
| PLS 保护子空间及补空间梯度惩罚 | [src/regularization.py](../src/regularization.py)、[数据准备](../scripts/prepare_source.py) |
| 训练、源验证误差预算与敏感度选模 | [src/pipeline.py](../src/pipeline.py)、[训练入口](../scripts/train.py) |
| GDRO、QR-SAE 对照 | [src/external.py](../src/external.py)、[训练入口](../scripts/train_external.py) |
| 冻结模型评价 | [scripts/evaluate.py](../scripts/evaluate.py) |

`configs/main.json` 记录主实验设置。当前便携脚本采用代码内常量，修改该 JSON 不会自动改变训练参数。

## 终稿图表

以下路径相对于仓库根目录。

| 终稿内容 | 代码或保存记录 | 当前支持范围 |
|---|---|---|
| 图 1：方法流程 | `src/model.py`、`src/regularization.py`、`src/pipeline.py` | 对应方法实现；流程示意图不属于统计回放输出。 |
| 图 2(a)：逐工况误差变化 | `results/main_mse.npz`；`scripts/replay_results.py`；历史绘图源码 | 保留七种子逐工况、逐 Run MSE，可汇总工况误差。 |
| 图 2(b)：典型工况预测轨迹 | 历史绘图源码 | 原始真实轨迹及逐窗口预测序列未随包分发，现包不能直接重绘该子图。 |
| 图 3：PLS 候选的源误差与补空间敏感度 | `results/revision/source_records.json`、`results/selection_summary.json` | 图中使用 r=8、λ∈{0,0.1,1,10} 的 28 个原候选；不包含 λ=100。 |
| 图 4：子空间响应保留率 | `results/response.json` | 保存七种子、四类方法的源验证响应记录。 |
| 图 5：真实 PLS 相对错配方向的预测收益 | `results/pairing_summary.json` | 两批记录的七种子汇总使用 `batches/main/groups/all7` 和 `batches/later/groups/all7`。 |
| 表 1：实验数据划分 | `configs/main.json`、`scripts/prepare_source.py`、`scripts/extract_target.py` | 记录与实现主源设置的数据划分；原始 TEP 轨迹需另行获取。 |
| 表 2：主评价与后续记录总体结果 | `results/main_mse.npz`、`results/later_mse.npz`、`results/linear_reference.json`、`results/external_summary.json`；`scripts/replay_results.py` | 回放保存的总体结果；直接线性 PLS 为单次确定性结果。 |
| 表 3(a)：源侧选模规则对照 | `results/selection_summary.json`；`scripts/replay_results.py` | 使用 `groups/all7` 七种子记录。 |
| 表 3(b)：PLS 维数与约束系数敏感性 | `results/revision/`；`scripts/replay_sensitivity.py` | 回放两批参数配置、预算通过数和扩展候选选择，检查 28 个新增检查点的合成输入预测。 |
| 表 4(a)：源侧近似匹配 | `results/matching/seeds45_49_details.json`、`results/pairing_summary.json` | 合并种子 45–49 与 43/44 的保存匹配记录，覆盖 14 组方向对照，其中 4 组有效；见[匹配记录说明](../results/matching/README.md)。 |
| 表 4(b)：源标签配对总体结果 | `results/pairing_summary.json`；`scripts/replay_results.py` | 使用主批 `groups/all7`；三组错配方向均保留。 |
| 表 5：不同源工况组成 | `results/composition_mse.npz`、`results/composition_summary.json`；`scripts/replay_results.py` | 按共同 16 类未见工况、物理尺度汇总；各源设置沿用各自基线。 |

第 3.3 节的原 PLS 成分选择记录在 `results/revision/pls_rank_selection.json`；扩展至 r=16 的记录在 `results/revision/basis_results.json`。这部分在早期稿件中曾编号为表 1，现已纳入正文。

第 4.4.3 节的源侧匹配补充分析使用上述两份匹配记录：21 组错配方向比较中有 11 组有效，两批均有 10 组收益为正；种子 48、错配方向 q1 的反向结果保留在记录中。

## 参数敏感性材料

- `results/revision/main_mse.npz` 与 `later_mse.npz` 各保存 56 个误差数组：28 个原主实验候选，以及 28 个新增配置。
- 新增配置为 r=2、4、16 时 λ=10，以及 r=8 时 λ=100；训练种子均为 43–49。
- `source_records.json` 保存对应源验证记录；`expanded_grid_source_choices.json` 保存扩展候选集的源侧选择。
- `models/` 保存 28 个新增检查点和训练曲线；`synthetic_predictions.npz` 保存合成窗口上的参考预测。
- 原训练、汇总和独立核验源码位于 `historical_source/revision_20261026/`，其运行依赖见该部分说明。

## 核验与边界

主批为 Runs221–230，后批为 Runs231–240；两批均已用于论文分析。主要结果在源标准化标签尺度上汇总，源组成比较按论文约定采用物理尺度。对随机方法，先在每个种子内汇总 MSE 并开方，再计算七种子 RMSE 的均值与样本标准差。

`verify.py`、`replay_results.py` 和 `replay_sensitivity.py` 使用包内保存记录及合成测试输入，不进行完整训练。历史匹配记录的计数核对也不重新预测或评分。现有检查不等于“从原始 RData 到所有模型训练、全部终稿图表”的完整流程已经在新环境重跑；部分历史脚本仍依赖原研究目录。详见 [VALIDATION.md](../VALIDATION.md) 和 [历史源码索引](../historical_source/README.md)。

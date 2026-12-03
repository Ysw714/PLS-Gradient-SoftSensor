# 历史源码阅读索引

这里保存原投稿包的 72 份历史实验及绘图脚本，并补入 3 份参数实验脚本，用于核对实现来源和实验过程。文件按原实验阶段存放，因此同名的 `train.py`、`evaluate.py` 和 `verify.py` 分属不同实验，不是重复入口。

运行本文主方法请使用上一级 [README](../README.md) 中的 `scripts/` 入口；本目录用于追溯历史实现。

## 建议阅读顺序

1. 先读便携实现：[模型](../src/model.py)、[梯度约束](../src/regularization.py)、[训练与选模](../src/pipeline.py)。
2. 核对论文结果时，先看 [README 的结果映射](../README.md#论文结果映射) 和 `results/` 中的保存记录。
3. 需要追溯历史实现时，再按下表打开相应实验目录；最终七种子汇总优先看“七种子补齐与最终汇总”。

## 目录与依赖

- 保留原目录名及历史计算逻辑。此次仅从 source_composition_20260919/report.py 的报告文字中删去与实验方法无关的工具工作流说明，不改变计算或实验结果。分发副本中的机器路径已在 V1 打包时替换为占位符。
- 部分脚本引用未随包分发的历史缓存、检查点、`common` 模块或早期实验目录；原运行环境还可能包含时间、哈希和执行阶段检查。重建相应历史流程时，需要结合这些依赖与阶段设置。
- 绘图脚本记录相应图形的数据读取和绘制过程。
- 来源及原文件哈希见 [SOURCE_MANIFEST.json](../SOURCE_MANIFEST.json)；当前分发文件哈希见 [FILES_SHA256.json](../FILES_SHA256.json)。

## 分类与逐文件索引

### 主方法与基础对照

| 目录 | 用途 | 文件数 |
|---|---|---:|
| `experiment_robust_tcn_v1` | 基础 TCN、ERM/稳健目标及核验 | 5 |
| `experiment_directional_a_v1` | 方向估计、梯度约束与早期主实验 | 6 |
| `experiment_erm_pls_factor_v1` | ERM 与 PLS 约束组合对照 | 3 |
| `experiment_pca_control_v1` | PCA 方向对照与评价 | 5 |
| `experiment_directional_strength_v1` | 约束强度分析 | 6 |
| `experiment_directional_selection_v1` | 源侧预算与模型选择 | 3 |

**基础 TCN、ERM/稳健目标及核验**（`experiment_robust_tcn_v1`）

- [check_objectives.py](experiment_robust_tcn_v1/check_objectives.py)
- [evaluate.py](experiment_robust_tcn_v1/evaluate.py)
- [objectives.py](experiment_robust_tcn_v1/objectives.py)
- [train.py](experiment_robust_tcn_v1/train.py)
- [verify.py](experiment_robust_tcn_v1/verify.py)

**方向估计、梯度约束与早期主实验**（`experiment_directional_a_v1`）

- [check.py](experiment_directional_a_v1/check.py)
- [common_a.py](experiment_directional_a_v1/common_a.py)
- [evaluate.py](experiment_directional_a_v1/evaluate.py)
- [prepare.py](experiment_directional_a_v1/prepare.py)
- [train.py](experiment_directional_a_v1/train.py)
- [verify.py](experiment_directional_a_v1/verify.py)

**ERM 与 PLS 约束组合对照**（`experiment_erm_pls_factor_v1`）

- [evaluate.py](experiment_erm_pls_factor_v1/evaluate.py)
- [train.py](experiment_erm_pls_factor_v1/train.py)
- [verify.py](experiment_erm_pls_factor_v1/verify.py)

**PCA 方向对照与评价**（`experiment_pca_control_v1`）

- [common_pca.py](experiment_pca_control_v1/common_pca.py)
- [init.py](experiment_pca_control_v1/init.py)
- [select_evaluate.py](experiment_pca_control_v1/select_evaluate.py)
- [train.py](experiment_pca_control_v1/train.py)
- [verify.py](experiment_pca_control_v1/verify.py)

**约束强度分析**（`experiment_directional_strength_v1`）

- [analyze.py](experiment_directional_strength_v1/analyze.py)
- [common_strength.py](experiment_directional_strength_v1/common_strength.py)
- [evaluate.py](experiment_directional_strength_v1/evaluate.py)
- [init.py](experiment_directional_strength_v1/init.py)
- [train.py](experiment_directional_strength_v1/train.py)
- [verify.py](experiment_directional_strength_v1/verify.py)

**源侧预算与模型选择**（`experiment_directional_selection_v1`）

- [evaluate.py](experiment_directional_selection_v1/evaluate.py)
- [source_select.py](experiment_directional_selection_v1/source_select.py)
- [verify.py](experiment_directional_selection_v1/verify.py)

### 方向诊断与源组成

| 目录 | 用途 | 文件数 |
|---|---|---:|
| `tcn_pls_attribution_20260919` | 源侧响应与补充归因诊断 | 3 |
| `direction_pairing_validation_20260922` | 匹配和错配方向比较 | 4 |
| `方向证据盘点_20260922/run_pairing_precheck` | 方向配对前置检查 | 1 |
| `source_composition_20260919` | 源组成设置、训练与评价 | 9 |

**源侧响应与补充归因诊断**（`tcn_pls_attribution_20260919`）

- [evaluate_supplement.py](tcn_pls_attribution_20260919/evaluate_supplement.py)
- [source_audit.py](tcn_pls_attribution_20260919/source_audit.py)
- [verify_supplement.py](tcn_pls_attribution_20260919/verify_supplement.py)

**匹配和错配方向比较**（`direction_pairing_validation_20260922`）

- [evaluate.py](direction_pairing_validation_20260922/evaluate.py)
- [source_select.py](direction_pairing_validation_20260922/source_select.py)
- [train.py](direction_pairing_validation_20260922/train.py)
- [verify.py](direction_pairing_validation_20260922/verify.py)

**方向配对前置检查**（`方向证据盘点_20260922/run_pairing_precheck`）

- [run_precheck.py](方向证据盘点_20260922/run_pairing_precheck/run_precheck.py)

**源组成设置、训练与评价**（`source_composition_20260919`）

- [check_preparation.py](source_composition_20260919/check_preparation.py)
- [common.py](source_composition_20260919/common.py)
- [evaluate.py](source_composition_20260919/evaluate.py)
- [extract_sources.py](source_composition_20260919/extract_sources.py)
- [prepare.py](source_composition_20260919/prepare.py)
- [report.py](source_composition_20260919/report.py)
- [source_gate.py](source_composition_20260919/source_gate.py)
- [train.py](source_composition_20260919/train.py)
- [verify.py](source_composition_20260919/verify.py)

### 七种子补齐与最终汇总

| 目录 | 用途 | 文件数 |
|---|---|---:|
| `review_validation_20260928/seed_extension` | 种子扩展、主批与后批评价及汇总 | 6 |
| `review_validation_20260928/seed_extension_43_44` | 种子 43/44 补齐及中断恢复脚本 | 6 |
| `review_validation_20260928/selection_all7` | 七种子选模比较 | 1 |
| `review_validation_20260928/source_composition_all7` | 七种子源组成比较与图 9 | 5 |
| `review_validation_20260928/external_comparison_v1` | GDRO/QR-SAE 外部对照与汇总 | 4 |

**种子扩展、主批与后批评价及汇总**（`review_validation_20260928/seed_extension`）

- [complete_old_later.py](review_validation_20260928/seed_extension/complete_old_later.py)
- [evaluate_extension.py](review_validation_20260928/seed_extension/evaluate_extension.py)
- [select_extension.py](review_validation_20260928/seed_extension/select_extension.py)
- [summarize.py](review_validation_20260928/seed_extension/summarize.py)
- [train_extension.py](review_validation_20260928/seed_extension/train_extension.py)
- [verify_extension.py](review_validation_20260928/seed_extension/verify_extension.py)

**种子 43/44 补齐及中断恢复脚本**（`review_validation_20260928/seed_extension_43_44`）

- [evaluate_extension.py](review_validation_20260928/seed_extension_43_44/evaluate_extension.py)
- [select_extension.py](review_validation_20260928/seed_extension_43_44/select_extension.py)
- [summarize.py](review_validation_20260928/seed_extension_43_44/summarize.py)
- [train_extension.py](review_validation_20260928/seed_extension_43_44/train_extension.py)
- [train_extension_recovery.py](review_validation_20260928/seed_extension_43_44/train_extension_recovery.py)
- [verify_extension.py](review_validation_20260928/seed_extension_43_44/verify_extension.py)

**七种子选模比较**（`review_validation_20260928/selection_all7`）

- [evaluate_saved.py](review_validation_20260928/selection_all7/evaluate_saved.py)

**七种子源组成比较与图 9**（`review_validation_20260928/source_composition_all7`）

- [draw_figure9.py](review_validation_20260928/source_composition_all7/draw_figure9.py)
- [evaluate.py](review_validation_20260928/source_composition_all7/evaluate.py)
- [run_extension.py](review_validation_20260928/source_composition_all7/run_extension.py)
- [summarize.py](review_validation_20260928/source_composition_all7/summarize.py)
- [verify.py](review_validation_20260928/source_composition_all7/verify.py)

**GDRO/QR-SAE 外部对照与汇总**（`review_validation_20260928/external_comparison_v1`）

- [evaluate.py](review_validation_20260928/external_comparison_v1/evaluate.py)
- [run_experiment.py](review_validation_20260928/external_comparison_v1/run_experiment.py)
- [summarize.py](review_validation_20260928/external_comparison_v1/summarize.py)
- [verify.py](review_validation_20260928/external_comparison_v1/verify.py)

### 论文绘图记录

| 目录 | 用途 | 文件数 |
|---|---|---:|
| `review_validation_20260928/4.2_图3重绘` | 图 3 | 1 |
| `review_validation_20260928/4.3_图4重绘` | 图 4 | 1 |
| `review_validation_20260928/4.4_图6图7重绘` | 图 6、图 7 | 2 |
| `review_validation_20260928/4.4_图8重绘` | 图 8 | 1 |

**图 3**（`review_validation_20260928/4.2_图3重绘`）

- [draw_figure3.py](review_validation_20260928/4.2_图3重绘/draw_figure3.py)

**图 4**（`review_validation_20260928/4.3_图4重绘`）

- [draw_figure4.py](review_validation_20260928/4.3_图4重绘/draw_figure4.py)

**图 6、图 7**（`review_validation_20260928/4.4_图6图7重绘`）

- [draw_fig6_scatter.py](review_validation_20260928/4.4_图6图7重绘/draw_fig6_scatter.py)
- [draw_figures.py](review_validation_20260928/4.4_图6图7重绘/draw_figures.py)

**图 8**（`review_validation_20260928/4.4_图8重绘`）

- [draw_figure8.py](review_validation_20260928/4.4_图8重绘/draw_figure8.py)

### 本轮参数敏感性实验

revision_20261026/新增3份原始脚本：run_revision_experiments.py、summarize_revision_experiments.py、verify_revision_replay.py。
实验网格、数据说明及保存结果见[参数实验说明](../results/revision/README.md)。无需原研究目录的结果核验入口为scripts/replay_sensitivity.py。
这些历史脚本依赖原研究目录，保留用于核对训练与统计实现。

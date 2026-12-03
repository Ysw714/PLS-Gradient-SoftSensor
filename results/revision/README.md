# 参数敏感性实验

本目录对应终稿表 3(b) 参数敏感性分析。原 PLS 成分选择记录位于正文第 3.3 节；本目录保存随后开展的单因素参数分析结果。

- 固定λ=10比较r=2、4、8、16；固定r=8比较λ=0、0.1、1、10、100。
- 主批Runs221—230，后批Runs231—240；全部配置均报告七个训练种子的结果。
- 两批记录均已用于历史分析，不作为新的独立盲测。未根据目标误差重新选择主表模型。

## 文件

main_mse.npz和later_mse.npz各有56个数组，键为r{rank}_s{seed}_l{lambda}，每个数组形状为21工况×10个Run，数值为源标准化标签尺度的逐Run MSE。
source_records.json包含28个原主实验候选和28个新增配置的源验证记录。
models/保存28个新增检查点及训练曲线；synthetic_predictions.npz保存这些模型在包内12个合成窗口上的参考预测。
basis_r2/4/16.npz只含方向基与旋转矩阵，8维方向沿用fixtures/basis.npz。
sensitivity_summary.json/csv、per_seed_results.csv和paired_contrasts.csv是原实验保存的统计结果。
protocol.json记录固定实验网格、随机性、源数据边界与预算。historical_*.json是2026-10-26已完成核查的记录，不代表此次重新执行训练。

## 核验

在包根目录运行python scripts/replay_sensitivity.py，重新汇总两批全部16个配置结果，核对RMSE均值、样本标准差、收益、已见代价、预算通过数及配对区间，并检查28个模型的合成输入预测。
运行输出写入output/sensitivity_replay.json和output/sensitivity_table.csv。

## 原始训练实现

historical_source/revision_20261026/保留原训练、汇总和独立回放脚本，供检查实现。脚本引用原研究目录中的源数据缓存、模型及实验模块，不能在仅解压本包后直接执行。
原始TEP轨迹和逐窗口真实预测序列未随本包分发；原始数据获取方式见主README。

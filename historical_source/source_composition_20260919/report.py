# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common import *

def main():
    r=read(O/'results.json');v=read(O/'verification.json');assert v['passed']
    labels={'S0':'正常＋Fault1＋Fault10（旧）','S1':'正常＋Fault1＋Fault11','S2':'正常＋Fault2＋Fault10'}
    main_table=[];secondary=[];choices=[]
    for name in ['S0','S1','S2']:
        a=r['means'][name];c=r['comparisons'][name]
        main_table.append(f"| {name} | {a['erm']['common16']:.6f} | {a['pls']['common16']:.6f} | {a['pca']['common16']:.6f} | {c['erm']['common16_gain_pct']:+.3f}% | {c['pca']['common16_gain_pct']:+.3f}% | {c['erm']['own_known_cost_pct']:+.4f}% |")
        for method in ['erm','pls','pca']:
            b=a[method];secondary.append(f"| {name} | {method} | {b['own_known']:.6f} | {b['own_unseen']:.6f} | {b['normal']:.6f} |")
        if name!='S0':
            for ch in read(O/name/'source_frozen.json')['choices']:
                choices.append(f"| {name} | {ch['seed']} | {ch['kind']} | {ch['strength']:g} | {ch['minimum_key']} |")
    details=[]
    for name in ['S0','S1','S2']:
        for ctrl in ['erm','pca']:
            c=r['comparisons'][name][ctrl];lo,hi=c['common16_gain_ci95']
            details.append(f"| {name} | {ctrl} | {lo:+.3f}% — {hi:+.3f}% | {', '.join(f'{g:+.3f}%' for g in c['per_seed_gain_pct'])} | {c['positive_seed_count']}/3 |")
    positive=[n for n in ['S0','S1','S2'] if r['comparisons'][n]['erm']['common16_gain_pct']>0]
    text=f'''# 源背景组成敏感性结果

已完成S1、S2全部42次新增拟合，三个种子全部保留；S0复用旧模型预测。未运行S3、未删组合、未追加参数。PLS相对各自ERM在共同16类未见故障上的均值改善为正的设置：{', '.join(positive) if positive else '无'}。这是一组固定源设置的敏感性证据，不是所有源组合的保证。

本轮具体判断：S1相对ERM平均改善4.209%，三个seed均正，但轨迹条件区间[−0.019%,8.338%]略跨0；S2平均改善仅0.783%，seed47退化8.310%。S2的区间[0.110%,1.650%]为固定三个已训练模型的Run波动，不与单个训练seed退化矛盾，不能据此声称跨训练随机性稳定。三个设置PLS对PCA的区间均跨0，S2均值仅改善0.009%。因此，本轮补强了源组成依赖的评价，但没有证明PLS对PCA具有稳定独有优势。

共同16类上S2的ERM绝对误差也显著大于S0/S1，说明源替换改变了基础任务难度；不能将全部性能变化归因为PLS模块，更不能从单次组成替换证明Fault1具有必需的物理因果作用。

## 1. 主比较：相同16类未见故障

S0={labels['S0']}；S1={labels['S1']}；S2={labels['S2']}。共同目标剔除所有设置源故障并集{{1,2,10,11}}，保留其余16类，固定已暴露Testing Runs221—230。各seed先求RMSE再平均。

| 设置 | ERM RMSE | PLS RMSE | PCA RMSE | PLS对ERM改善 | PLS对PCA改善 | PLS对自身ERM已见代价 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(main_table)}

单位为记录XMEAS35原始成分百分点（按保存scaler逆变换），不同于旧主论文的源标准化坐标。不能将本表绝对值直接接到旧标准化表中。源预处理仍分别估计，单位换算只用于统一评价。未见收益与已见代价分开判断；不因某设置均值正向就称全部精度目标通过。

## 2. 种子与轨迹条件不确定性

| 设置 | PLS参照 | 共同16类改善的描述性95%区间 | seed45/46/47改善 | 正向种子 |
|---|---|---|---|---|
{chr(10).join(details)}

2000次整Run配对重采样，保留固定背景与已训练seed，未作多重比较校正；不能把窗口当独立重复，也不能把三个源组合当三个独立过程。各自已见代价区间保存在results.json。S0本轮共同16类不是旧主结果18类，百分比变化来自评价集合变化，不是重训或覆盖原结果。

## 3. 各自评价集合：仅作补充

| 设置 | 方法 | 各自已见3背景 | 各自未见18背景 | 共同正常背景 |
|---|---|---:|---:|---:|
{chr(10).join(secondary)}

不同设置的已见3类与未见18类不同，不能用其绝对误差直接断言某个源组合更优。可在设置内比较方法，共同16类与共同正常背景才有相同目标支持。

## 4. 源选择记录

两个设置均按各自源验证在1/2/4/8中选得PLS rank8，PCA同rank。各方法共用同seed初始化、监督/正则抽样、优化器与epoch规则；每个设置21次拟合。新设置没有沿用S0的子空间或拟合统计量。

| 设置 | seed | 方向 | 预算选择λ | 最小源MSE选择（仅记录） |
|---|---:|---|---:|---|
{chr(10).join(choices)}

## 5. 对论文与审稿回复的用法

原S0可解释为一个有限源背景场景，不是最优或全面代表性的故障集合。S1只替换随机温度扰动位置，S2只替换组成阶跃对象，使源数量和样本量保持一致。结果应按本表的正负、种子一致性与区间陈述，不能把“三设置都做过”写成“三设置都验证成功”。

即使均值改善在多个设置重复，也只增强本任务的源组合适用性，不补齐跨过程成功，不认证因果方向；如果有退化，则明确方法依赖源组成，不能用删除该设置或再选S3掩盖。本轮所有组合依据故障定义设计，但属于看过既有研究结果后追加的敏感性分析，不冒充最初事前规划。

保留原主表，新增一张源组成敏感性表即可。无需因此改主方法、换主源集合或重跑历史实验。各结果的准确写作结论应同时查看种子、已见代价和PLS/PCA比较，不只看PLS对ERM均值。

## 6. 核验与限制

原Training文件仅提取0/1/2/10/11的Runs1—32；原Testing缓存逆变换用于评分，浮点精度遵循已有缓存，不声称重新生成仿真。原作者代码/模型数据不变。

preparation_verification.json独立核对72个原始窗口、源scaler、划分与二阶反传；verification.json核对42个源模型、源选择、108项目标指标、全部配对区间和S0单位换算。没有在源选择前计算新模型的目标成绩。

模型历史、最佳/末轮状态、源预测位于S1/S2；主原始预测为predictions.npz，逐轨迹误差为trajectory_mse.npz。
'''
    (O/'结果与论文用法.md').write_text(text,encoding='utf-8')
    print('\n'.join(main_table));print('\n'.join(details))

if __name__=='__main__':main()

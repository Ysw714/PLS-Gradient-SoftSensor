# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Unified seven-seed fixed/tuned GDRO and QR-SAE comparison."""
from pathlib import Path
import json
import numpy as np

O = Path(__file__).resolve().parent
W = O.parents[1]


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def table(headers, rows):
    return '\n'.join(['|' + '|'.join(headers) + '|', '|' + '|'.join(['---'] * len(headers)) + '|'] +
                     ['|' + '|'.join(map(str, r)) + '|' for r in rows]) + '\n'


seeds = [43, 44, 45, 46, 47, 48, 49]
historical_order = [45, 46, 47, 48, 49, 43, 44]
perm = [historical_order.index(s) for s in seeds]
known = np.isin(np.arange(21), [0, 1, 10])
draws = np.random.default_rng(2026092803).integers(0, 10, (2000, 10))
names = {'erm': 'TCN-ERM', 'pls': '本文PLS', 'gdro_fixed': '固定TCN-2D-GDRO', 'gdro_tuned': '源侧选择TCN-2D-GDRO',
         'qr_sae': '历史输入适配QR-SAE', 'pca': 'PCA内部对照', 'global': '全方向内部对照'}
allresults = {}
doc = ['# QR-SAE与源侧选择2D-GDRO：七种子统一比较\n',
       '方法配置与适配边界见实验协议与原文对应.md；不称原作者完整复现或充分全局调参。'
       '源侧选择全部冻结后才访问两批目标记录。本文与历史对照未重训，Word未修改。\n',
       '单位：逆既有标签MinMax后的源标准化y尺度。先各seed汇总MSE开方，再平均；±为7seed样本标准差。'
       '条件95%区间固定训练模型/工况、2000次整Run配对抽样，不包含重训总体变异。\n']
for batch, title in [('main', '主批221–230'), ('later', '后批231–240')]:
    with np.load(W / 'review_validation_20260928/seed_extension_43_44' / batch / 'combined7_cubes.npz') as z:
        policies = {k: z[k][perm] for k in ['erm', 'pls', 'pca', 'global']}
        policies['gdro_fixed'] = z['gdro'][perm]
    res = read(O / batch / 'results.json')
    with np.load(O / batch / 'trajectory_mse.npz') as z:
        for family, label in [('qr', 'qr_sae'), ('gdro', 'gdro_tuned')]:
            policies[label] = np.stack([z[res['method_keys'][family][str(seed)]] for seed in seeds])
    np.savez_compressed(O / batch / 'comparison_cubes.npz', **policies)
    metrics, boot = {}, {}
    for method, c in policies.items():
        assert c.shape == (7, 21, 10)
        metrics[method], boot[method] = {}, {}
        for group, mask in [('known', known), ('unseen', ~known)]:
            val = np.sqrt(c[:, mask].mean((1, 2)))
            metrics[method][group] = {'mean': float(val.mean()), 'sd': float(val.std(ddof=1)), 'per_seed': val.tolist()}
            boot[method][group] = np.sqrt(c[:, mask].mean(1)[:, draws].mean(2)).mean(0)
    contrasts = {}
    for a, b in [('pls', k) for k in ['erm', 'gdro_fixed', 'gdro_tuned', 'qr_sae', 'pca', 'global']] + [('gdro_tuned', 'gdro_fixed'), ('qr_sae', 'erm')]:
        gains = 100 * (1 - np.array(metrics[a]['unseen']['per_seed']) / np.array(metrics[b]['unseen']['per_seed']))
        contrasts[a + '_vs_' + b] = {'gain_pct': 100 * (1 - metrics[a]['unseen']['mean'] / metrics[b]['unseen']['mean']),
            'known_cost_pct': 100 * (metrics[a]['known']['mean'] / metrics[b]['known']['mean'] - 1),
            'per_seed_gain_pct': gains.tolist(), 'positive_seed_count': int((gains > 0).sum()),
            'ci95': np.quantile(100 * (1 - boot[a]['unseen'] / boot[b]['unseen']), [.025, .975]).tolist()}
    faults = {method: np.sqrt(c.mean(2)).mean(0).tolist() for method, c in policies.items()}
    allresults[batch] = {'metrics': metrics, 'contrasts': contrasts, 'fault_mean_rmse': faults}
    doc.append('## ' + title + '\n')
    doc.append(table(['方法', '已见RMSE ± SD', '未见RMSE ± SD'],
        [[names[k], f"{metrics[k]['known']['mean']:.6f} ± {metrics[k]['known']['sd']:.6f}",
          f"{metrics[k]['unseen']['mean']:.6f} ± {metrics[k]['unseen']['sd']:.6f}"] for k in names]))
    doc.append(table(['比较（前者对后者）', '未见收益/%', '条件95%区间/%', '已见代价/%', '获益seed数'],
        [[k, f"{v['gain_pct']:+.3f}", f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]", f"{v['known_cost_pct']:+.4f}", f"{v['positive_seed_count']}/7"] for k, v in contrasts.items()]))
    doc.append('### 全部种子的外部比较\n')
    doc.append(table(['seed', 'PLS对源选GDRO收益/%', 'PLS对QR-SAE收益/%', '源选GDRO对固定GDRO收益/%'],
        [[seed] + [f"{contrasts[k]['per_seed_gain_pct'][i]:+.3f}" for k in ['pls_vs_gdro_tuned', 'pls_vs_qr_sae', 'gdro_tuned_vs_gdro_fixed']]
         for i, seed in enumerate(seeds)]))
    doc.append('### 逐工况（含全部已见/未见）\n')
    doc.append(table(['工况', '组别', 'ERM', '本文PLS', '固定GDRO', '源选GDRO', 'QR-SAE'],
        [[f, '已见' if known[f] else '未见'] + [f'{faults[k][f]:.6f}' for k in ['erm', 'pls', 'gdro_fixed', 'gdro_tuned', 'qr_sae']] for f in range(21)]))
frozen = read(O / 'source_frozen.json')
rows = {r['key']: r for r in frozen['records']}
doc.append('## 全部源侧选择\n')
doc.append(table(['方法', 'seed', '参数', '最佳epoch', '实际epoch', '源验证MSE'],
    [[r['family'], r['seed'], f"alpha={r['alpha']}, lr={r['lr']}" if r['family'] == 'qr' else f"T={r['temperature']}, eta={r['eta']}",
      r['best_epoch'], r['epochs_run'], f"{r['source_mse']:.10f}"] for r in [rows[c['key']] for c in frozen['choices']]]))
qr = [r for r in frozen['records'] if r['family'] == 'qr']
gdro = [r for r in frozen['records'] if r['family'] == 'gdro' and not r['reused']]
cost = {'qr_finetune_candidates': len(qr), 'qr_failed': sum(r['status'] == 'failed' for r in qr),
        'qr_finetune_epochs': sum(r['epochs_run'] for r in qr), 'qr_pretraining_layer_epochs': 1008,
        'gdro_new_fits': len(gdro), 'gdro_new_epochs': sum(r['epochs_run'] for r in gdro), 'gdro_reused': 7,
        'qr_selected_best_in_last50': [r['seed'] for r in [rows[c['key']] for c in frozen['choices'] if c['family'] == 'qr'] if r['best_in_last50']]}
doc.append('\n执行成本与收敛边界：\n\n```json\n' + json.dumps(cost, ensure_ascii=False, indent=2) + '\n```\n')
doc.append('靠近上限的最佳epoch只说明固定预算内选到末段，不能声称充分收敛或全局最优；不根据目标结果追加训练。'
           'QR-SAE和TCN是不同架构/预处理/训练过程的完整方法比较，不能将差异全部归因于正则位置。'
           '调参后GDRO若变化或反向也保留，不能只展示固定版本。\n')
(O / 'summary.json').write_text(json.dumps({'seed_order': seeds, 'batches': allresults, 'cost': cost}, ensure_ascii=False, indent=2), encoding='utf-8')
(O / '外部对比结果与明细.md').write_text('\n'.join(doc), encoding='utf-8')
for b, r in allresults.items():
    print(b, {k: round(r['contrasts'][k]['gain_pct'], 4) for k in ['pls_vs_gdro_tuned', 'pls_vs_qr_sae', 'gdro_tuned_vs_gdro_fixed']}, flush=True)

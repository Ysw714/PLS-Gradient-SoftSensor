# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Report all fixed seed cohorts, without selection using target performance."""
from pathlib import Path
import json
import numpy as np

O = Path(__file__).resolve().parent
OLD = O.parent / 'seed_extension'


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def table(headers, rows):
    return '\n'.join(['|' + '|'.join(headers) + '|', '|' + '|'.join(['---'] * len(headers)) + '|'] +
                     ['|' + '|'.join(map(str, r)) + '|' for r in rows]) + '\n'


s = read(O / 'source_frozen.json')
known = np.isin(np.arange(21), [0, 1, 10])
seeds = [45, 46, 47, 48, 49, 43, 44]
draws = np.random.default_rng(2026092803).integers(0, 10, (2000, 10))
allresults = {}
names = {'erm': 'ERM', 'pls': 'PLS', 'pca': 'PCA', 'global': '全方向', 'gdro': '固定GDRO',
         'q1': '错配q1', 'q2': '错配q2', 'q3': '错配q3'}
doc = ['# 43、44追加结果与七种子汇总\n',
       '本轮为见到原五seed结果后的固定追加敏感性分析。43/44曾用于早期GDRO方向开发，'
       '不能称全新独立种子确认。保留原45–49，新增43/44不取代任一原seed。'
       '两批均已暴露；未修改Word。直接线性PLS仍为原单拟合，不伪造新增重复。\n',
       'RMSE是逆MinMax后的源标准化y尺度。先每seed汇总MSE开方，再平均seed；±为seed样本标准差。'
       '收益正值有利于PLS；条件区间采用2000次整Run配对重采样，不包括训练总体不确定性。\n']
for batch, title in [('main', '主批221–230'), ('later', '后批231–240')]:
    with np.load(OLD / batch / 'combined5_cubes.npz') as z:
        policies = {k: z[k] for k in z.files}
    with np.load(O / batch / 'trajectory_mse.npz') as z:
        for method in policies:
            policies[method] = np.concatenate([policies[method], np.stack([z[s['policies'][method][str(seed)]] for seed in [43, 44]])])
    assert all(c.shape == (7, 21, 10) for c in policies.values())
    np.savez_compressed(O / batch / 'combined7_cubes.npz', **policies)
    groups = {}
    doc.append('## ' + title + '\n')
    for label, ids in [('original5', list(range(5))), ('added2', [5, 6]), ('all7', list(range(7)))]:
        metrics, boot = {}, {}
        for name, cube in policies.items():
            c = cube[ids]
            metrics[name], boot[name] = {}, {}
            for group, mask in [('known', known), ('unseen', ~known)]:
                values = np.sqrt(c[:, mask].mean((1, 2)))
                metrics[name][group] = {'mean': float(values.mean()), 'sd': float(values.std(ddof=1)), 'per_seed': values.tolist()}
                boot[name][group] = np.sqrt(c[:, mask].mean(1)[:, draws].mean(2)).mean(0)
        contrasts = {}
        for ctrl in policies:
            if ctrl == 'pls':
                continue
            a, b = metrics['pls'], metrics[ctrl]
            gains = 100 * (1 - np.array(a['unseen']['per_seed']) / np.array(b['unseen']['per_seed']))
            contrasts[ctrl] = {'unseen_gain_pct': 100 * (1 - a['unseen']['mean'] / b['unseen']['mean']),
                'known_cost_pct': 100 * (a['known']['mean'] / b['known']['mean'] - 1),
                'per_seed_unseen_gain_pct': gains.tolist(), 'positive_seed_count': int((gains > 0).sum()),
                'unseen_gain_ci95': np.quantile(100 * (1 - boot['pls']['unseen'] / boot[ctrl]['unseen']), [.025, .975]).tolist(),
                'known_cost_ci95': np.quantile(100 * (boot['pls']['known'] / boot[ctrl]['known'] - 1), [.025, .975]).tolist()}
        faultstats = {}
        for ctrl in policies:
            if ctrl == 'pls':
                continue
            a = np.sqrt(policies['pls'][ids].mean(2))
            b = np.sqrt(policies[ctrl][ids].mean(2))
            g = 100 * (1 - a.mean(0) / b.mean(0))
            faultstats[ctrl] = {'all21_gain_pct': g.tolist(), 'unseen_positive_count': int((g[~known] > 0).sum()),
                               'per_seed_unseen_positive_counts': ((b[:, ~known] - a[:, ~known]) > 0).sum(1).tolist(),
                               'per_seed_all21_gain_pct': (100 * (1 - a / b)).tolist()}
        groups[label] = {'seeds': [seeds[i] for i in ids], 'metrics': metrics, 'PLS_vs': contrasts, 'faults': faultstats}
        doc.append('### ' + {'original5': '原五种子45–49', 'added2': '追加43、44', 'all7': '合并七种子'}[label] + '\n')
        doc.append(table(['方法', '已见RMSE ± SD', '未见RMSE ± SD'],
            [[names[k], f"{v['known']['mean']:.6f} ± {v['known']['sd']:.6f}", f"{v['unseen']['mean']:.6f} ± {v['unseen']['sd']:.6f}"] for k, v in metrics.items()]))
        doc.append(table(['PLS相对对照', '未见收益/%', 'Run条件95%区间/%', '已见代价/%', '未见总体胜出seed数', '获益工况数/18'],
            [[names[k], f"{v['unseen_gain_pct']:+.3f}", f"[{v['unseen_gain_ci95'][0]:+.3f}, {v['unseen_gain_ci95'][1]:+.3f}]",
              f"{v['known_cost_pct']:+.4f}", f"{v['positive_seed_count']}/{len(ids)}", faultstats[k]['unseen_positive_count']] for k, v in contrasts.items()]))
    scopes = []
    for removed in [[], [17], [17, 6]]:
        mask = (~known) & (~np.isin(np.arange(21), removed))
        a, b = policies['pls'][:, mask], policies['erm'][:, mask]
        av, bv = np.sqrt(a.mean((1, 2))).mean(), np.sqrt(b.mean((1, 2))).mean()
        ab, bb = np.sqrt(a.mean(1)[:, draws].mean(2)).mean(0), np.sqrt(b.mean(1)[:, draws].mean(2)).mean(0)
        scopes.append({'removed': removed, 'gain_pct': float(100 * (1 - av / bv)),
                       'ci95': np.quantile(100 * (1 - ab / bb), [.025, .975]).tolist()})
    doc.append('### 七seed逐工况与收益集中性\n')
    gs = groups['all7']['faults']['erm']
    doc.append(table(['工况', '45', '46', '47', '48', '49', '43', '44', '七seed收益/%'],
        [[f] + [f'{row[f]:+.3f}' for row in gs['per_seed_all21_gain_pct']] + [f"{gs['all21_gain_pct'][f]:+.3f}"] for f in range(21) if not known[f]]))
    doc.append(table(['移除工况（事后敏感性）', '对ERM收益/%', 'Run条件95%区间/%'],
        [[str(r['removed']), f"{r['gain_pct']:+.3f}", f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"] for r in scopes]))
    allresults[batch] = {'groups': groups, 'scopes': scopes, 'matched_pairs': read(O / batch / 'results.json')['pairs']}
    doc.append('### 新增源匹配结果\n')
    doc.append(table(['seed', '对照', '匹配模型', '未见收益/%'],
        [[p['seed'], p['kind'], p['matched'] or '无匹配', f"{p['target_comparison']['gain_pct']:+.3f}" if p['matched'] else '—']
         for p in allresults[batch]['matched_pairs']]))
doc.append('## 源侧选择\n')
doc.append(table(['seed', '方向', '预算所选λ'], [[c['seed'], c['kind'], c['selected_lambda']] for c in s['choices']]))
doc.append('\n原始五seed结论和本次追加结果均保留。不能依据新增成绩排除旧seed，不能将胜出工况数量替代原总体RMSE指标。'
           '新增仅回答当前冻结流程在两个指定初始化下的表现，不能修复几何机制证据或保证普遍PLS方向优势。\n')
(O / 'summary.json').write_text(json.dumps({'complete': True, 'seed_order': seeds, 'new_fits': 38, 'reused_fits': 2, 'batches': allresults}, ensure_ascii=False, indent=2), encoding='utf-8')
(O / '43_44追加结果与结论.md').write_text('\n'.join(doc), encoding='utf-8')
for batch, r in allresults.items():
    for group, g in r['groups'].items():
        print(batch, group, 'PLS_vs_ERM', g['PLS_vs']['erm']['unseen_gain_pct'], 'wins', g['faults']['erm']['unseen_positive_count'], flush=True)

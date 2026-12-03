# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Seven-seed fault-level means and paired Run intervals; all21 faults."""
from pathlib import Path
import sys
import json
import hashlib
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

O = Path(__file__).resolve().parent
ROOT = O.parent
paths = [ROOT / 'external_comparison_v1/main/comparison_cubes.npz',
         ROOT / 'external_comparison_v1/summary.json', ROOT / '4.3_修改规划/数值核对.json']
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
hashes = {str(p.relative_to(ROOT)): sha(p) for p in paths}
summary = json.loads(paths[1].read_text(encoding='utf-8'))
expected = json.loads(paths[2].read_text(encoding='utf-8'))
assert summary['seed_order'] == [43, 44, 45, 46, 47, 48, 49]
with np.load(paths[0]) as z:
    cubes = {k: z[k] for k in ['pls', 'erm', 'pca']}
assert all(c.shape == (7, 21, 10) and np.isfinite(c).all() and (c >= 0).all() for c in cubes.values())
draws = np.random.default_rng(2026092803).integers(0, 10, (2000, 10))
rmse = {k: np.sqrt(c.mean(2)) for k, c in cubes.items()}
boot = {k: np.sqrt(c[:, :, draws].mean(3)).mean(0) for k, c in cubes.items()}
data = {}
for ref in ['erm', 'pca']:
    gain = 100 * (1 - rmse['pls'].mean(0) / rmse[ref].mean(0))
    ci = np.quantile(100 * (1 - boot['pls'] / boot[ref]), [.025, .975], axis=1).T
    # Separate scalar-Run resampling loop to verify the vectorized axes.
    alternate = np.array([100 * (1 - np.sqrt(cubes['pls'][:, :, ids].mean(2)).mean(0) /
                                     np.sqrt(cubes[ref][:, :, ids].mean(2)).mean(0)) for ids in draws])
    np.testing.assert_allclose(ci, np.quantile(alternate, [.025, .975], axis=0).T, rtol=0, atol=1e-10)
    np.testing.assert_allclose(gain, expected[ref.upper() + '_all21_gain_pct'], rtol=0, atol=1e-10)
    assert np.all(ci[:, 0] <= gain) and np.all(gain <= ci[:, 1])
    data[ref] = {'mean_gain_pct': gain.tolist(), 'ci95': ci.tolist(),
                 'per_seed_gain_pct': (100 * (1 - rmse['pls'] / rmse[ref])).tolist()}
known = np.isin(np.arange(21), [0, 1, 10])
assert int((np.array(data['erm']['mean_gain_pct'])[~known] > 0).sum()) == 8
assert int((np.array(data['pca']['mean_gain_pct'])[~known] > 0).sum()) == 12

sys.path.insert(0, '<LOCAL_PATH>')
from audit_panel_alignment import require_matplotlib_panel_alignment, audit_layout_manifest, exit_code, write_json_report
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei', 'DejaVu Sans'],
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'axes.linewidth': .65, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.unicode_minus': False, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
    'savefig.facecolor': 'white', 'legend.frameon': False})
teal, brown, ink = '#167F74', '#A27458', '#34444D'
fig, axes = plt.subplots(1, 2, figsize=(7.2047244094, 5.8267716535), dpi=300)  # 183 x148 mm
fig.subplots_adjust(left=.108, right=.985, bottom=.115, top=.900, wspace=.32)
panel_labels = []
for ax, ref, tag, title in zip(axes, ['erm', 'pca'], ['a', 'b'], ['相对ERM', '相对PCA']):
    ax.set_xlim(-20, 65)
    ax.set_ylim(20.65, -.75)
    ax.set_xticks([-20, 0, 20, 40, 60])
    ax.set_yticks(np.arange(21), ['正常*' if f == 0 else f'F{f}' + ('*' if known[f] else '') for f in range(21)])
    ax.tick_params(axis='y', length=0, pad=6, colors=ink)
    ax.tick_params(axis='x', length=3, pad=5, colors=ink)
    ax.spines['left'].set_visible(False)
    for f in range(21):
        if known[f]:
            ax.axhspan(f - .45, f + .45, color='#F0F3F5', linewidth=0, zorder=0)
        ax.axhline(f + .5, color='#EDF0F2', lw=.45, zorder=0)
    ax.axvline(0, color='#ABB7BE', lw=.75, ls=(0, (3, 3)), zorder=1)
    for f, (gain, ci) in enumerate(zip(data[ref]['mean_gain_pct'], data[ref]['ci95'])):
        low, high = ci
        assert low > -20 and high < 50
        color = teal if gain >= 0 else brown
        ax.errorbar(gain, f, xerr=[[gain - low], [high - gain]], fmt='D', color=color,
                    ecolor=color, markersize=3.5, elinewidth=.85, capsize=1.9, capthick=.7, zorder=3)
        ax.text(63.1, f, f'{gain:+.2f}', fontsize=7.4, color=color, va='center', ha='right')
    ax.set_title(title, fontsize=9, pad=14, color=ink)
    ax.set_xlabel('RMSE相对改善 / %', labelpad=9)
    panel_labels.append(ax.text(-.185, 1.035, f'({tag})', transform=ax.transAxes, fontsize=10,
                               fontweight='bold', ha='left', va='bottom', color=ink))
fig.canvas.draw()
alignment = require_matplotlib_panel_alignment(fig, strict=True, panel_ids=['a', 'b'])
layout = alignment['layout']
for panel, artist in zip(layout['panels'], panel_labels):
    pt = fig.dpi_scale_trans.inverted().transform(artist.get_transform().transform(artist.get_position())) * 72
    panel['panel_label'] = artist.get_text().strip('()')
    panel['panel_label_anchor_pt'] = pt.tolist()
alignment = audit_layout_manifest(layout, require_panel_labels=True)
write_json_report(alignment, O / 'alignment.json')
assert exit_code(alignment, strict=True) == 0
prefix = O / '图4_逐工况误差变化_七种子'
fig.savefig(prefix.with_suffix('.pdf'))
fig.savefig(prefix.with_suffix('.svg'))
fig.savefig(prefix.with_suffix('.png'), dpi=600)
fig.savefig(O / 'preview.png', dpi=300)
for tag, ax in zip(['a', 'b'], axes):
    bbox = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted()).expanded(1.03, 1.04)
    fig.savefig(O / f'preview_{tag}.png', dpi=300, bbox_inches=bbox)
assert all(sha(ROOT / p) == h for p, h in hashes.items())
(O / 'figure_data_and_verification.json').write_text(json.dumps({'source_hashes': hashes,
    'seed_order': summary['seed_order'], 'comparisons': data, 'known_faults': [0, 1, 10],
    'observations_per_method': '7 seeds x21 faults x10 Runs; all used',
    'all42_means_and_intervals_verified': True, 'all21_faults_retained_in_each_panel': True,
    'unseen_positive_count': {'erm': 8, 'pca': 12}, 'source_files_unchanged': True,
    'bootstrap_draws': 2000, 'bootstrap_seed': 2026092803, 'common_xlim': [-20, 65],
    'dimensions_mm': [183, 148], 'new_training': 0, 'new_inference': 0}, ensure_ascii=False, indent=2), encoding='utf-8')
print('Figure4 exported;42 paired point estimates and intervals verified;all21 faults retained.')

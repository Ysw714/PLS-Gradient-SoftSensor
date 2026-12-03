# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Seven-seed manuscript Fig.3: mean tradeoff and paired uncertainty."""
from pathlib import Path
import sys
import json
import hashlib
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

O = Path(__file__).resolve().parent
DATA = O.parent / 'external_comparison_v1'
SKILL = Path('<LOCAL_PATH>')
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment, audit_layout_manifest, exit_code, write_json_report

paths = [DATA / 'summary.json', DATA / 'main/comparison_cubes.npz']
hashes = {str(p.relative_to(O.parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
summary = json.loads(paths[0].read_text(encoding='utf-8'))
stats = summary['batches']['main']
assert summary['seed_order'] == [43, 44, 45, 46, 47, 48, 49]
known = np.isin(np.arange(21), [0, 1, 10])
draws = np.random.default_rng(2026092803).integers(0, 10, (2000, 10))
with np.load(paths[1]) as z:
    cubes = {k: z[k] for k in ['erm', 'pls', 'gdro_tuned', 'pca', 'global']}
means, boot = {}, {}
for method, cube in cubes.items():
    assert cube.shape == (7, 21, 10) and np.isfinite(cube).all() and (cube >= 0).all()
    means[method] = {}
    for group, mask in [('known', known), ('unseen', ~known)]:
        values = np.sqrt(cube[:, mask].mean((1, 2)))
        np.testing.assert_allclose(values, stats['metrics'][method][group]['per_seed'], rtol=0, atol=1e-12)
        means[method][group] = float(values.mean())
    boot[method] = np.sqrt(cube[:, ~known].mean(1)[:, draws].mean(2)).mean(0)
contrasts = {}
for method in ['erm', 'gdro_tuned', 'pca', 'global']:
    r = stats['contrasts']['pls_vs_' + method]
    ci = np.quantile(100 * (1 - boot['pls'] / boot[method]), [.025, .975])
    np.testing.assert_allclose(ci, r['ci95'], rtol=0, atol=1e-10)
    a = np.sqrt(cubes['pls'][:, ~known].mean((1, 2)))
    b = np.sqrt(cubes[method][:, ~known].mean((1, 2)))
    gains = 100 * (1 - a / b)
    np.testing.assert_allclose(gains, r['per_seed_gain_pct'], rtol=0, atol=1e-10)
    contrasts[method] = {'mean': r['gain_pct'], 'ci95': ci.tolist(), 'per_seed': gains.tolist()}

mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei', 'DejaVu Sans'],
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 8,
    'axes.linewidth': .65, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.unicode_minus': False, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
    'savefig.facecolor': 'white', 'legend.frameon': False,
})
teal = '#167F74'
ink = '#34444D'
grey = '#8D989F'
colors = {'erm': ink, 'gdro_tuned': '#596F7C', 'pca': '#8A8193', 'global': '#8498A1', 'pls': teal}
markers = {'erm': 'X', 'gdro_tuned': 'v', 'pca': 's', 'global': 'o', 'pls': 'D'}
labels = {'erm': 'ERM', 'gdro_tuned': '2D-GDRO', 'pca': 'PCA', 'global': '全方向', 'pls': '本文方法'}
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2047244094, 3.4645669291), dpi=300)  # 183 x 88 mm
fig.subplots_adjust(left=.098, right=.984, bottom=.205, top=.815, wspace=.55)

ax.set_xlim(-.16, 1.18)
ax.set_ylim(-1.65, 8.05)
ax.set_xticks([0, .2, .4, .6, .8, 1.0])
ax.set_yticks([0, 2, 4, 6, 8])
ax.tick_params(length=3, pad=4, colors=ink)
ax.axhline(0, color='#C8CED1', lw=.7, ls=(0, (3, 3)), zorder=0)
ax.axvline(0, color='#C8CED1', lw=.7, ls=(0, (3, 3)), zorder=0)
offsets = {'erm': (12, 6, 'left'), 'gdro_tuned': (16, -16, 'left'),
           'pca': (-9, 10, 'right'), 'global': (12, -2, 'left'), 'pls': (13, 10, 'left')}
tradeoff = {}
for method in ['erm', 'gdro_tuned', 'global', 'pca', 'pls']:
    x = 100 * (means[method]['known'] / means['erm']['known'] - 1)
    y = 100 * (1 - means[method]['unseen'] / means['erm']['unseen'])
    tradeoff[method] = {'known_change_pct': x, 'unseen_gain_pct': y}
    ax.scatter([x], [y], s=45 if method == 'pls' else 30, marker=markers[method],
               facecolor=colors[method], edgecolor='white', linewidth=.6, zorder=4)
    dx, dy, ha = offsets[method]
    ax.annotate(labels[method], (x, y), xytext=(dx, dy), textcoords='offset points',
                ha=ha, va='center', fontsize=9 if method == 'pls' else 8,
                fontweight='bold' if method == 'pls' else 'normal', color=colors[method])
ax.set_xlabel('已见RMSE变化 / %', labelpad=9)
ax.set_ylabel('未见RMSE改善 / %', labelpad=7)
ax.set_title('平均精度权衡', fontsize=9, color=ink, pad=16)

order = ['erm', 'gdro_tuned', 'pca', 'global']
bx.set_xlim(-13.5, 17.3)
bx.set_ylim(-.55, 3.6)
bx.set_xticks([-10, -5, 0, 5, 10, 15])
bx.set_yticks([3, 2, 1, 0], [labels[k] for k in order])
bx.tick_params(axis='x', length=3, pad=4, colors=ink)
bx.tick_params(axis='y', length=0, pad=7, colors=ink)
bx.spines['left'].set_visible(False)
bx.axvline(0, color='#B9C2C7', lw=.8, ls=(0, (3, 3)), zorder=0)
for y in [2.5, 1.5, .5]:
    bx.axhline(y, color='#E9EDEF', lw=.6, zorder=0)
seed_markers = ['o', 's', '^', 'v', 'D', 'P', 'X']
offset = np.linspace(-.32, .04, 7)
for i, method in enumerate(order):
    y = 3 - i
    r = contrasts[method]
    for j, value in enumerate(r['per_seed']):
        bx.scatter(value, y + offset[j], marker=seed_markers[j], s=20,
                   facecolor='white', edgecolor=grey, linewidth=.75, zorder=3)
    low, high = r['ci95']
    bx.errorbar(r['mean'], y + .18, xerr=[[r['mean'] - low], [high - r['mean']]],
                fmt='D', color=teal, ecolor=teal, markersize=4.6, elinewidth=1.25,
                capsize=2.5, capthick=.85, zorder=4)
    bx.text(16.7, y + .18, f"{r['mean']:+.2f}", fontsize=8, ha='right', va='center', color=teal)
bx.set_xlabel('本文相对对照的未见RMSE改善 / %', labelpad=9)
bx.set_title('未见预测配对收益', fontsize=9, color=ink, pad=16)
panel_labels = []
for panel, axis in zip(['a', 'b'], [ax, bx]):
    panel_labels.append(axis.text(-.19, 1.095, f'({panel})', transform=axis.transAxes, fontsize=10,
                                 fontweight='bold', color=ink, ha='left', va='bottom'))

fig.canvas.draw()
alignment = require_matplotlib_panel_alignment(fig, strict=True, panel_ids=['a', 'b'])
# The automatic label parser accepts bare letters only. Measure the actual
# parenthesized labels explicitly and apply the same strict physical checks.
layout = alignment['layout']
for panel, artist in zip(layout['panels'], panel_labels):
    position = artist.get_transform().transform(artist.get_position())
    anchor = fig.dpi_scale_trans.inverted().transform(position) * 72
    panel['panel_label'] = artist.get_text().strip('()')
    panel['panel_label_anchor_pt'] = anchor.tolist()
alignment = audit_layout_manifest(layout, require_panel_labels=True)
write_json_report(alignment, O / 'alignment.json')
assert exit_code(alignment, strict=True) == 0
prefix = O / '图3_总体精度权衡与配对收益'
fig.savefig(prefix.with_suffix('.pdf'))
fig.savefig(prefix.with_suffix('.svg'))
fig.savefig(prefix.with_suffix('.png'), dpi=600)
fig.savefig(O / 'preview.png', dpi=300)
for panel, axis in [('a', ax), ('b', bx)]:
    box = axis.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted()).expanded(1.04, 1.08)
    fig.savefig(O / f'preview_{panel}.png', dpi=300, bbox_inches=box)
assert all(hashlib.sha256((O.parent / k).read_bytes()).hexdigest() == v for k, v in hashes.items())
(O / 'figure_data_and_verification.json').write_text(json.dumps({
    'source_hashes': hashes, 'seed_order': summary['seed_order'], 'panel_a': tradeoff, 'panel_b': contrasts,
    'source_arrays_metrics_and_CIs_recomputed': True, 'all_28_seed_points_retained': True,
    'no_01_threshold': True, 'panel_a_uncertainty': 'Means only per agreed tradeoff design; paired variability is shown in b.',
    'seed_marker_order': seed_markers, 'width_mm': 183, 'height_mm': 88,
    'source_files_unchanged': True}, ensure_ascii=False, indent=2), encoding='utf-8')
print('Figure exported: PNG600dpi, PDF, SVG; all data checks passed.')

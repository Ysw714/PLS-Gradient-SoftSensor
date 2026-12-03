# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Independent saved-error arithmetic and source-selection checks."""
from run_experiment import *

p = read(O / 'protocol.json')
s = read(O / 'source_frozen.json')
summary = read(O / 'summary.json')
checks = 0
assert all(sha(f) == h for f, h in p['hashes'].items())
assert all(sha(O / f) == h for f, h in read(O / 'downstream_code_frozen.json').items())
assert sha(O / 'protocol.json') == s['protocol_sha256']
rows = {r['key']: r for r in s['records']}
assert len(rows) == 105 and len(s['choices']) == 14
_, train_y, _, vx, vy, _, _, _ = load_source()
qx, qy, qv, qvy = qr_source()
assert np.array_equal(vy, qvy)
epochs = {'qr': 0, 'gdro': 0}
for r in rows.values():
    folder = Path(r['folder'])
    if r.get('status') == 'failed':
        assert r['failure']
        epochs['qr'] += r['epochs_run']
        continue
    assert sha(folder / 'mean.pt') == r['checkpoint_sha256']
    hist = read(folder / 'history.json')
    assert len(hist) == r['epochs_run']
    assert min(hist, key=lambda v: v['val_mse'])['epoch'] == r['best_epoch']
    assert len(hist) <= (500 if r['family'] == 'qr' else 30)
    if not r.get('reused'):
        with np.load(folder / 'source_predictions.npz') as z:
            error = z['prediction'].astype(float) - vy.astype(float)
        np.testing.assert_allclose(np.linalg.norm(error) ** 2 / len(error), r['source_mse'], rtol=0, atol=1e-12)
        epochs[r['family']] += len(hist)
    checks += 1
assert epochs['qr'] <= 21000 and epochs['gdro'] <= 1680
for c in s['choices']:
    options = [r for r in s['records'] if r['seed'] == c['seed'] and r['family'] == c['family'] and r.get('status') != 'failed']
    assert min(options, key=lambda r: r['source_mse'])['key'] == c['key']
    checks += 1
# Verify saved rho for selected stacks using scipy's paired statistic and stored encoders.
layer_epochs = 0
for folder in O.glob('qr_pre_s*'):
    r = read(folder / 'result.json')
    assert sha(folder / 'encoders.pt') == r['checkpoint_sha256']
    h = read(folder / 'history.json')
    assert len(h) == 48 and all(sum(v['layer'] == j for v in h) == 12 for j in range(4))
    layer_epochs += len(h)
assert layer_epochs == 1008
for c in [c for c in s['choices'] if c['family'] == 'qr']:
    row = rows[c['key']]
    folder = O / f"qr_pre_s{row['seed']}_a{row['alpha']:g}"
    states = torch.load(folder / 'encoders.pt', weights_only=True, map_location='cpu')
    current = qx
    with np.load(folder / 'rho.npz') as z:
        for layer, (din, dout) in enumerate(zip(WIDTHS[:-1], WIDTHS[1:])):
            for j in sorted(set([0, din // 2, din - 1])):
                xx = current[:, j].numpy()
                expected = 0. if np.ptp(xx) == 0 else float(spearmanr(xx, qy.numpy()).statistic)
                assert abs(expected - float(z[f'layer{layer}'][j])) < 1e-6
                checks += 1
            enc = nn.Linear(din, dout)
            enc.load_state_dict(states[layer])
            with torch.no_grad():
                current = torch.cat([torch.sigmoid(enc(current[i:i + 2048])) for i in range(0, len(current), 2048)])
known = np.isin(np.arange(21), [0, 1, 10])
draws = np.random.default_rng(2026092803).integers(0, 10, (2000, 10))
for batch in ['main', 'later']:
    out = O / batch
    res = read(out / 'results.json')
    assert res['source_frozen_sha256'] == sha(O / 'source_frozen.json')
    with np.load(out / 'identity.npz') as z:
        y = z['y'].astype(float)
    with np.load(out / 'trajectory_mse.npz') as z:
        errors = {k: z[k] for k in z.files}
    assert set(errors) == {c['key'] for c in s['choices']}
    for key, cube in errors.items():
        with np.load(out / f'{key}_prediction.npz') as z:
            err = (z['prediction'].astype(float) - y).reshape(21, 10, 929)
        np.testing.assert_allclose(np.linalg.norm(err, axis=2) ** 2 / 929, cube, rtol=1e-10, atol=1e-12)
        checks += 1
    with np.load(out / 'comparison_cubes.npz') as z:
        cubes = {k: z[k] for k in z.files}
    stats = summary['batches'][batch]
    boots = {}
    for method, cube in cubes.items():
        boots[method] = {}
        for group, mask in [('known', known), ('unseen', ~known)]:
            vals = np.array([(float(c[mask].sum()) / (mask.sum() * 10)) ** .5 for c in cube])
            saved = stats['metrics'][method][group]
            np.testing.assert_allclose(vals, saved['per_seed'], rtol=0, atol=1e-12)
            assert abs(vals.mean() - saved['mean']) < 1e-12
            assert abs(vals.std(ddof=1) - saved['sd']) < 1e-12
            boots[method][group] = np.array([np.sqrt(cube[:, mask][:, :, ids].mean((1, 2))).mean() for ids in draws])
            checks += 1
        np.testing.assert_allclose(np.sqrt(cube.mean(2)).mean(0), stats['fault_mean_rmse'][method], rtol=0, atol=1e-12)
    for key, r in stats['contrasts'].items():
        a, b = key.split('_vs_')
        np.testing.assert_allclose(np.quantile(100 * (1 - boots[a]['unseen'] / boots[b]['unseen']), [.025, .975]), r['ci95'], rtol=0, atol=1e-10)
        av, bv = stats['metrics'][a], stats['metrics'][b]
        assert abs(100 * (1 - av['unseen']['mean'] / bv['unseen']['mean']) - r['gain_pct']) < 1e-10
        checks += 1
    old = read(W / 'review_validation_20260928/seed_extension_43_44/summary.json')['batches'][batch]['groups']['all7']['metrics']
    for method in ['erm', 'pls', 'pca', 'global']:
        for group in ['known', 'unseen']:
            assert abs(stats['metrics'][method][group]['mean'] - old[method][group]['mean']) < 1e-12
    for group in ['known', 'unseen']:
        assert abs(stats['metrics']['gdro_fixed'][group]['mean'] - old['gdro'][group]['mean']) < 1e-12
assert all(sha(f) == h for f, h in p['hashes'].items())
save(O / 'verification.json', {'passed': True, 'check_groups': checks, 'source_candidate_records': 105,
    'source_choices_verified': 14, 'target_models_per_batch': 14, 'qr_finetune_epochs': epochs['qr'],
    'qr_pretraining_layer_epochs': layer_epochs, 'gdro_new_epochs': epochs['gdro'],
    'old_files_unchanged': True, 'both_batches_error_norms_verified': True,
    'metrics_and_Run_conditioned_intervals_verified': True, 'selected_QR_rho_spotchecks_verified': True,
    'scope': 'Source replay executed in selection; this verifier independently checks saved errors, rankings, representative rho, summaries, intervals and hashes.'})
print('VERIFIED', checks, epochs, flush=True)

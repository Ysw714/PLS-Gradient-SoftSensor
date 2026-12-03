# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Score source-frozen external methods only; no target-driven selection."""
from run_experiment import *


def main(batch):
    assert batch in ['main', 'later']
    check_protocol()
    frozen = read(O / 'source_frozen.json')
    frozen_sha = sha(O / 'source_frozen.json')
    rows = {r['key']: r for r in frozen['records']}
    out = O / batch
    out.mkdir(exist_ok=True)
    assert not (out / 'results.json').exists()
    root = W / ('final_erm_221_230_v1' if batch == 'main' else 'mamba_direction_transfer_20260918/completion_package/heldout231_240')
    with np.load(root / 'rows.npz') as z:
        raw = z['x']
        identity = {k: z[k][:, 31:].ravel() for k in ['y', 'fault', 'run', 'sample']}
    assert raw.shape[0] == 210 and identity['y'].shape == (195090,)
    assert np.array_equal(identity['fault'].reshape(21, 10, 929)[:, 0, 0], np.arange(21))
    assert set(np.unique(identity['run'])) == set(range(221 if batch == 'main' else 231, 231 if batch == 'main' else 241))
    with np.load(W / 'experiment_robust_tcn_v1/normal_minmax.npz') as z:
        lo, span, yl, ys = z['x_low'], z['x_range'], float(z['y_low']), float(z['y_range'])
    with np.load(O / 'qr_input_scaler.npz') as z:
        qlo, qspan = z['low'], z['span']
    reference = seed_model('tcn7', 45)
    reference.load_state_dict(torch.load(W / 'experiment_erm_pls_factor_v1/erm_45_lambda0/mean.pt', weights_only=True, map_location='cpu'))
    first = np.lib.stride_tricks.sliding_window_view((raw[0] - lo) / span, 32, axis=0).transpose(0, 2, 1).copy()
    pred = infer(reference, torch.tensor(first)) * ys + yl
    with np.load(root / 'predictions.npz') as z:
        np.testing.assert_allclose(pred, z['s45_baseline' if batch == 'main' else 'tcn_erm_s45'][:929], rtol=0, atol=4e-6)
    cubes = {}
    start = time.time()
    for choice in frozen['choices']:
        r = rows[choice['key']]
        assert sha(Path(r['folder']) / 'mean.pt') == r['checkpoint_sha256']
        model = QRModel() if r['family'] == 'qr' else seed_model('tcn7', r['seed'])
        model.load_state_dict(torch.load(Path(r['folder']) / 'mean.pt', weights_only=True, map_location='cpu'))
        parts = []
        for a in raw:
            win = np.lib.stride_tricks.sliding_window_view((a - lo) / span, 32, axis=0).transpose(0, 2, 1).copy()
            if r['family'] == 'qr':
                q = (win[:, -7:].reshape(len(win), 231) - qlo) / qspan
                yhat = qr_infer(model, torch.tensor(q))
            else:
                yhat = infer(model, torch.tensor(win))
            parts.append(yhat * ys + yl)
        pred = np.concatenate(parts)
        assert np.isfinite(pred).all()
        np.savez_compressed(out / f"{r['key']}_prediction.npz", prediction=pred)
        error = pred.astype(float) - identity['y'].astype(float)
        cubes[r['key']] = error.reshape(21, 10, 929).__pow__(2).mean(2)
        np.savez_compressed(out / 'partial_cubes.npz', **cubes)
        print('SCORED', batch, r['key'], round(time.time() - start, 1), flush=True)
    np.savez_compressed(out / 'trajectory_mse.npz', **cubes)
    np.savez_compressed(out / 'identity.npz', **identity)
    assert sha(O / 'source_frozen.json') == frozen_sha
    assert all(sha(f) == h for f, h in read(O / 'protocol.json')['hashes'].items())
    save(out / 'results.json', {'complete': True, 'models_scored': len(cubes), 'batch': batch,
         'source_frozen_sha256': frozen_sha, 'method_keys': {f: {str(c['seed']): c['key'] for c in frozen['choices'] if c['family'] == f} for f in ['qr', 'gdro']}})


if __name__ == '__main__':
    main(sys.argv[1])

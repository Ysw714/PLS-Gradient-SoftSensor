# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Frozen source-only QR-SAE adaptation and finite TCN-2D-GDRO search."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import json
import time
import random
import hashlib
import numpy as np
import torch
from torch import nn
from scipy.stats import rankdata, spearmanr

O = Path(__file__).resolve().parent
W = O.parents[1]
sys.path.insert(0, str(W / 'experiment_backbone_fit_v1'))
from run import load_source, seed_model, state_hash, infer, mse, sha
from objectives import robust_loss

SEEDS = [43, 44, 45, 46, 47, 48, 49]
WIDTHS = [231, 64, 32, 16, 8]
ALPHAS = [.01, .11, 1.]
LRS = [.03, .3]
TEMPERATURES = [.01, .1, 1.]
ETAS = [.001, .01, .1]
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def save(p, obj):
    p = Path(p)
    temp = p.with_suffix(p.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(p)


def seed_rng(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def check_protocol():
    p = read(O / 'protocol.json')
    assert torch.__version__ == p['runtime']['torch'] and np.__version__ == p['runtime']['numpy']
    assert all(sha(f) == h for f, h in p['hashes'].items())
    assert time.time() - p['started_unix'] < p['wall_cap_seconds'], 'Frozen wall-clock budget exceeded'
    return p


def correlations(x, y):
    """Signed Spearman rho with average ranks for ties; constants get rho=0."""
    a = rankdata(x, axis=0).astype(float)
    b = rankdata(y).astype(float)
    a -= a.mean(0)
    b -= b.mean()
    den = np.sqrt((a * a).sum(0) * np.dot(b, b))
    return np.divide(a.T @ b, den, out=np.zeros(a.shape[1]), where=den > 0).clip(-1, 1).astype('float32')


class QRModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(a, b) for a, b in zip(WIDTHS[:-1], WIDTHS[1:])])
        self.head = nn.Linear(WIDTHS[-1], 1)
        for layer in list(self.layers) + [self.head]:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        for layer in self.layers:
            x = torch.tanh(layer(x))
        return self.head(x).ravel()


def qr_penalty(weight, rho, alpha):
    # Torch Linear weight is [hidden,input], transpose of paper's indexing.
    return alpha / 2 * ((1 - rho)[None, :] * weight.square()).sum()


def gdro_loss(errors, groups, log_alpha, temperature, eta):
    risks = torch.stack([(errors[groups == k].detach() / temperature).softmax(0).dot(errors[groups == k]) for k in range(3)])
    updated = (log_alpha + eta * (risks.detach() + torch.full((3,), 11725.).rsqrt())).log_softmax(0)
    return updated.exp().detach().dot(risks), updated.detach()


def qr_source():
    x, y, groups, vx, vy, vg, ys, _ = load_source()
    with np.load(O / 'qr_input_scaler.npz') as z:
        lo, span = torch.tensor(z['low']), torch.tensor(z['span'])
    qx = (x[:, -7:].reshape(len(x), 231) - lo) / span
    qv = (vx[:, -7:].reshape(len(vx), 231) - lo) / span
    return qx.contiguous(), y, qv.contiguous(), vy


def qr_infer(model, x):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(x[i:i + 2048]).numpy() for i in range(0, len(x), 2048)])


def old_gdro(seed):
    if seed in [43, 44]:
        return W / 'review_validation_20260928/seed_extension_43_44' / f'gdro_s{seed}_l0'
    if seed in [48, 49]:
        return W / 'review_validation_20260928/seed_extension' / f'gdro_s{seed}_l0'
    return W / 'experiment_gdro_kl_budget_v1' / f'baseline_{seed}'


def prepare():
    assert not (O / 'protocol.json').exists()
    # Finite-dimensional unit checks, not source/target performance tuning.
    x = np.array([[1, 2, 7], [2, 2, 7], [4, 1, 7], [3, 3, 7]], dtype=float)
    y = np.array([4, 3, 1, 2])
    rho = correlations(x, y)
    for j in range(2):
        assert abs(float(rho[j]) - float(spearmanr(x[:, j], y).statistic)) < 1e-6
    assert rho[2] == 0 and rho[0] < 0
    weight = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    rho_t = torch.tensor(rho, dtype=torch.float64)
    loss = qr_penalty(weight, rho_t, .11)
    grad = torch.autograd.grad(loss, weight)[0]
    torch.testing.assert_close(grad, .11 * (1 - rho_t)[None, :] * weight)
    torch.autograd.gradcheck(lambda v: qr_penalty(v, rho_t, .11), (weight,))
    errors = torch.linspace(.01, .8, 126, requires_grad=True)
    groups = torch.arange(3).repeat_interleave(42)
    a = torch.full((3,), -np.log(3))
    ours, oa = gdro_loss(errors, groups, a, 1., .01)
    ref, ra, _, _ = robust_loss(errors, groups, a, '2D_GDRO', .01, torch.full((3,), 11725.))
    torch.testing.assert_close(ours, ref)
    torch.testing.assert_close(oa, ra)
    torch.testing.assert_close(torch.autograd.grad(ours, errors, retain_graph=True)[0], torch.autograd.grad(ref, errors)[0])
    source_x, source_y, _, source_v, source_vy, _, _, _ = load_source()
    flat = source_x[:, -7:].reshape(len(source_x), 231).numpy()
    low, high = flat.min(0), flat.max(0)
    span = high - low
    span[span == 0] = 1
    np.savez_compressed(O / 'qr_input_scaler.npz', low=low, span=span)
    assert np.isfinite(flat).all() and source_x.shape == (35175, 32, 33)
    seed_rng(43)
    model = QRModel()
    pred = model(torch.randn(5, 231))
    assert pred.shape == (5,)
    pred.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    old = []
    for seed in SEEDS:
        folder = old_gdro(seed)
        rec = read(folder / 'result.json')
        m = seed_model('tcn7', seed)
        assert state_hash(m) == rec['initial_hash']
        m.load_state_dict(torch.load(folder / 'mean.pt', weights_only=True, map_location='cpu'))
        z = infer(m, source_v)
        assert abs(mse(z, source_vy) - rec['source_mse']) < 1e-8
        old.append({'seed': seed, 'family': 'gdro', 'key': f'gdro_s{seed}_T1_eta0.01',
                    'folder': str(folder), 'temperature': 1., 'eta': .01,
                    'source_mse': mse(z, source_vy), 'historical_source_mse': rec['source_mse'],
                    'checkpoint_sha256': sha(folder / 'mean.pt'), 'initial_hash': rec['initial_hash'],
                    'best_epoch': rec['best_epoch'], 'epochs_run': rec['epochs_run'], 'reused': True})
    paths = [Path(__file__), O / 'qr_input_scaler.npz', W / 'experiment_backbone_fit_v1/run.py',
             W / 'experiment_backbone_fit_v1/backbones.py', W / 'experiment_robust_tcn_v1/objectives.py',
             W / 'experiment_robust_tcn_v1/normal_minmax.npz',
             Path('<LOCAL_PATH>'),
             W / 'review_validation_20260928/seed_extension_43_44/summary.json']
    paths += [old_gdro(seed) / n for seed in SEEDS for n in ['mean.pt', 'result.json', 'history.json']]
    paths += [W / 'review_validation_20260928/seed_extension_43_44' / b / 'combined7_cubes.npz' for b in ['main', 'later']]
    save(O / 'protocol.json', {
        'seeds': SEEDS, 'qr_widths': WIDTHS, 'qr_alphas': ALPHAS, 'qr_finetune_lrs': LRS,
        'qr_pretrain_epochs_per_layer': 12, 'qr_pretrain_lr': .03, 'qr_finetune_max_epochs': 500,
        'qr_finetune_min_epochs': 100, 'qr_finetune_patience': 50, 'qr_momentum': .9,
        'qr_gradient_clip': 5., 'qr_new_finetunes': 42, 'qr_pretrained_stacks': 21,
        'qr_pretraining_layer_epochs_cap': 1008, 'qr_finetuning_epoch_cap': 21000,
        'qr_mapping': 'Paper eq7 signed Spearman encoder penalty in greedy sigmoid AE pretraining only; eq11 half-MSE finetuning with tanh hidden and linear output. Full-batch gradients accumulated in blocks; no validation labels in correlations.',
        'qr_adaptations': '7x33 flattened history; 231-64-32-16-8-1 four hidden layers, similar order predictor parameter count to TCN; Xavier Gaussian init; source-train feature MinMax no clipping; existing y coordinate; full-batch SGD momentum. Widths, pretrain lr, momentum, linear output, clipping and source stopping explicitly task adaptations, not author code reproduction.',
        'qr_parameters': sum(p.numel() for p in model.parameters()),
        'tcn_parameters': sum(p.numel() for p in seed_model('tcn7', 43).parameters()),
        'gdro_temperatures': TEMPERATURES, 'gdro_etas': ETAS, 'gdro_C': 1.,
        'gdro_new_fits': 56, 'gdro_reused_fits': 7, 'gdro_max_epochs': 30, 'gdro_patience': 10,
        'gdro_new_epoch_cap': 1680, 'gdro_optimizer': 'original Adam lr0.0005 wd0.0001 clip1; original42/group shuffles; C/sqrt(group_size) cancels because groups equal',
        'source_selection': 'Each candidate checkpoint min pooled source-validation MSE; per seed QR min over6(alpha,lr), GDRO min over9(T,eta), ties in fixed declared candidate order. No target selection. GDRO includes old fixed baseline.',
        'target_evaluation': 'Only selected7 QR and7 tunedGDRO plus reused historical comparisons. Both exposed221-230 and231-240. Same929 endpoints perRun, same33 channels/history availability, output inverseMinMax to source-standardized y. No target tuning or candidate-wide scoring.',
        'failure_policy': 'Nonfinite QR candidate recorded failed and excluded by source numerical validity; no retry/new candidate. All failed within seed blocks source selection. No training continuation beyond frozen caps based on target.',
        'runtime': {'python': sys.version.split()[0], 'torch': torch.__version__, 'numpy': np.__version__, 'threads': 2, 'device': 'cpu'},
        'started_unix': time.time(), 'wall_cap_seconds': 28800,
        'hashes': {str(p): sha(p) for p in paths}, 'reused_gdro': old,
        'preflight': {'signed_spearman_and_constant_handling': True, 'qr_penalty_gradcheck': True,
                      'gdro_value_weight_gradient_match': True, 'source_checkpoint_replay': True, 'target_accessed': False}})
    print('FROZEN: QR42 finetunes +21 stacks; GDRO56 new +7 reused', flush=True)


def pretrain(seed, alpha, x, y):
    folder = O / f'qr_pre_s{seed}_a{alpha:g}'
    assert not folder.exists()
    folder.mkdir()
    current = x
    states, history, rhos = [], [], []
    for layer, (din, dout) in enumerate(zip(WIDTHS[:-1], WIDTHS[1:])):
        rho = torch.tensor(correlations(current.numpy(), y.numpy()))
        rhos.append(rho.numpy())
        seed_rng(seed * 1000 + layer)
        enc, dec = nn.Linear(din, dout), nn.Linear(dout, din)
        for module in [enc, dec]:
            nn.init.xavier_normal_(module.weight)
            nn.init.zeros_(module.bias)
        opt = torch.optim.SGD(list(enc.parameters()) + list(dec.parameters()), lr=.03, momentum=.9)
        for epoch in range(1, 13):
            check_clock()
            opt.zero_grad(set_to_none=True)
            recsum = 0.
            for i in range(0, len(current), 2048):
                batch = current[i:i + 2048]
                recon = torch.sigmoid(dec(torch.sigmoid(enc(batch))))
                loss = (recon - batch).square().sum() / (2 * len(current))
                loss.backward()
                recsum += float(loss.detach())
            penalty = qr_penalty(enc.weight, rho, alpha)
            penalty.backward()
            assert np.isfinite(recsum) and torch.isfinite(penalty)
            nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec.parameters()), 5.)
            opt.step()
            history.append({'layer': layer, 'epoch': epoch, 'reconstruction_half_mse_sumfeatures': recsum,
                            'qr_penalty': float(penalty.detach())})
        states.append({k: v.detach().clone() for k, v in enc.state_dict().items()})
        with torch.no_grad():
            current = torch.cat([torch.sigmoid(enc(current[i:i + 2048])) for i in range(0, len(current), 2048)])
    torch.save(states, folder / 'encoders.pt')
    np.savez_compressed(folder / 'rho.npz', **{f'layer{i}': r for i, r in enumerate(rhos)})
    save(folder / 'history.json', history)
    save(folder / 'result.json', {'seed': seed, 'alpha': alpha, 'layer_epochs': len(history),
          'checkpoint_sha256': sha(folder / 'encoders.pt'), 'source_train_only': True})
    return states


def check_clock():
    p = read(O / 'protocol.json')
    assert time.time() - p['started_unix'] < p['wall_cap_seconds'], 'Frozen wall-clock budget exceeded'


def train_qr(seed):
    check_protocol()
    assert seed in SEEDS and not (O / f'qr_completed_{seed}.json').exists()
    x, y, vx, vy = qr_source()
    records = []
    for alpha in ALPHAS:
        states = pretrain(seed, alpha, x, y)
        for lr in LRS:
            key = f'qr_s{seed}_a{alpha:g}_lr{lr:g}'
            folder = O / key
            assert not folder.exists()
            folder.mkdir()
            seed_rng(seed * 1000 + 100)
            model = QRModel()
            for layer, state in zip(model.layers, states):
                layer.load_state_dict(state)
            initial = state_hash(model)
            opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=.9)
            best, best_epoch, bad = float('inf'), 0, 0
            history = []
            started = time.time()
            failure = None
            for epoch in range(1, 501):
                check_clock()
                model.train()
                opt.zero_grad(set_to_none=True)
                trainloss = 0.
                for i in range(0, len(x), 2048):
                    loss = (model(x[i:i + 2048]) - y[i:i + 2048]).square().sum() / (2 * len(x))
                    if not torch.isfinite(loss):
                        failure = 'nonfinite training loss'
                        break
                    loss.backward()
                    trainloss += float(loss.detach())
                if failure:
                    break
                norm = nn.utils.clip_grad_norm_(model.parameters(), 5.)
                if not torch.isfinite(norm):
                    failure = 'nonfinite gradient'
                    break
                opt.step()
                pred = qr_infer(model, vx)
                if not np.isfinite(pred).all():
                    failure = 'nonfinite validation prediction'
                    break
                val = mse(pred, vy)
                history.append({'epoch': epoch, 'train_half_mse': trainloss, 'val_mse': val,
                                'seconds': time.time() - started})
                if val < best:
                    best, best_epoch, bad = val, epoch, 0
                    torch.save(model.state_dict(), folder / 'mean.pt')
                else:
                    bad += 1
                save(folder / 'history.json', history)
                if epoch % 50 == 0:
                    print('QR_PROGRESS', seed, alpha, lr, epoch, flush=True)
                if epoch >= 100 and bad >= 50:
                    break
            record = {'family': 'qr', 'seed': seed, 'alpha': alpha, 'lr': lr, 'key': key,
                      'folder': str(folder), 'epochs_run': len(history), 'initial_hash': initial,
                      'pretrain_sha256': sha(O / f'qr_pre_s{seed}_a{alpha:g}' / 'encoders.pt'),
                      'status': 'failed' if failure else 'complete', 'failure': failure}
            if not failure:
                model.load_state_dict(torch.load(folder / 'mean.pt', weights_only=True, map_location='cpu'))
                pred = qr_infer(model, vx)
                assert abs(mse(pred, vy) - best) < 1e-12
                np.savez_compressed(folder / 'source_predictions.npz', prediction=pred)
                record.update({'source_mse': best, 'best_epoch': best_epoch, 'checkpoint_sha256': sha(folder / 'mean.pt'),
                               'best_in_last50': best_epoch > len(history) - 50})
            save(folder / 'result.json', record)
            records.append(record)
            print('QR_FIT_DONE', seed, alpha, lr, record['status'], len(history), flush=True)
    save(O / f'qr_completed_{seed}.json', {'records': records, 'target_accessed': False})


def train_gdro(seed):
    p = check_protocol()
    assert seed in SEEDS and not (O / f'gdro_completed_{seed}.json').exists()
    x, y, bg, vx, vy, vg, _, _ = load_source()
    records = [r for r in p['reused_gdro'] if r['seed'] == seed]
    for temperature in TEMPERATURES:
        for eta in ETAS:
            if temperature == 1 and eta == .01:
                continue
            key = f'gdro_s{seed}_T{temperature:g}_eta{eta:g}'
            folder = O / key
            assert not folder.exists()
            folder.mkdir()
            model = seed_model('tcn7', seed)
            initial = state_hash(model)
            assert initial == records[0]['initial_hash']
            opt = torch.optim.Adam(model.parameters(), lr=.0005, weight_decay=.0001)
            alpha = torch.full((3,), -np.log(3))
            best, bad, history = float('inf'), 0, []
            started = time.time()
            for epoch in range(1, 31):
                check_clock()
                model.train()
                rng = np.random.default_rng(seed * 1000 + epoch)
                orders = [rng.permutation(np.flatnonzero(bg == k)) for k in range(3)]
                sse = 0.
                for i in range(0, 11725, 42):
                    idx = np.concatenate([a[i:i + 42] for a in orders])
                    opt.zero_grad(set_to_none=True)
                    errors = (model(x[idx]).ravel() - y[idx]).square()
                    loss, alpha = gdro_loss(errors, torch.tensor(bg[idx]), alpha, temperature, eta)
                    assert torch.isfinite(loss)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1)
                    opt.step()
                    sse += float(errors.detach().sum())
                pred = infer(model, vx)
                val = float(np.mean([mse(pred[vg == k], vy[vg == k]) for k in range(3)]))
                history.append({'epoch': epoch, 'train_mse': sse / len(x), 'val_mse': val,
                                'seconds': time.time() - started})
                if val < best:
                    best, best_epoch, bad = val, epoch, 0
                    torch.save(model.state_dict(), folder / 'mean.pt')
                else:
                    bad += 1
                save(folder / 'history.json', history)
                if epoch % 10 == 0:
                    print('GDRO_PROGRESS', seed, temperature, eta, epoch, flush=True)
                if bad >= 10:
                    break
            model.load_state_dict(torch.load(folder / 'mean.pt', weights_only=True, map_location='cpu'))
            pred = infer(model, vx)
            assert abs(mse(pred, vy) - best) < 1e-12
            np.savez_compressed(folder / 'source_predictions.npz', prediction=pred)
            record = {'family': 'gdro', 'seed': seed, 'temperature': temperature, 'eta': eta,
                      'key': key, 'folder': str(folder), 'source_mse': best, 'best_epoch': best_epoch,
                      'epochs_run': len(history), 'checkpoint_sha256': sha(folder / 'mean.pt'),
                      'initial_hash': initial, 'reused': False}
            records.append(record)
            save(folder / 'result.json', record)
            print('GDRO_FIT_DONE', seed, temperature, eta, len(history), flush=True)
    save(O / f'gdro_completed_{seed}.json', {'records': records, 'target_accessed': False})


def select():
    check_protocol()
    assert not (O / 'source_frozen.json').exists()
    rows, choices = [], []
    _, _, _, vx, vy, _, _, _ = load_source()
    qx, qy, qv, qvy = qr_source()
    for family in ['qr', 'gdro']:
        for seed in SEEDS:
            candidates = read(O / f'{family}_completed_{seed}.json')['records']
            assert len(candidates) == (6 if family == 'qr' else 9)
            for r in candidates:
                if r.get('status') == 'failed':
                    rows.append(r)
                    continue
                folder = Path(r['folder'])
                assert sha(folder / 'mean.pt') == r['checkpoint_sha256']
                hist = read(folder / 'history.json')
                assert min(hist, key=lambda v: v['val_mse'])['epoch'] == r['best_epoch']
                model = QRModel() if family == 'qr' else seed_model('tcn7', seed)
                model.load_state_dict(torch.load(folder / 'mean.pt', weights_only=True, map_location='cpu'))
                pred = qr_infer(model, qv) if family == 'qr' else infer(model, vx)
                assert abs(mse(pred, vy) - r['source_mse']) < 1e-12
                if not r.get('reused'):
                    with np.load(folder / 'source_predictions.npz') as z:
                        np.testing.assert_allclose(pred, z['prediction'], rtol=0, atol=1e-7)
                rows.append(r)
            good = [r for r in candidates if r.get('status') != 'failed']
            assert good, f'No valid source candidate: {family} seed{seed}'
            best = min(good, key=lambda r: r['source_mse'])
            choices.append({'family': family, 'seed': seed, 'key': best['key'], 'source_mse': best['source_mse']})
    save(O / 'source_frozen.json', {'records': rows, 'choices': choices, 'target_accessed': False,
                                    'protocol_sha256': sha(O / 'protocol.json'), 'frozen_unix': time.time()})
    print('SOURCE_FROZEN', len(rows), 'candidates', len(choices), 'selected', flush=True)


if __name__ == '__main__':
    action = sys.argv[1]
    if action == 'prepare':
        prepare()
    elif action == 'select':
        select()
    else:
        assert action in ['qr', 'gdro']
        for seed in map(int, sys.argv[2:]):
            (train_qr if action == 'qr' else train_gdro)(seed)

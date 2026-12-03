"""External adaptations extracted from the original experiment.
Only orchestration changed: no historical time/hash binding, all 9 GDRO fits trained explicitly.
Full fitting not executed in packaging verification.
"""

from pathlib import Path
import json, time, random, hashlib
import numpy as np
import torch
from torch import nn
from scipy.stats import rankdata
from .pipeline import model as _model, infer, mse

SEEDS = list(range(43, 50))
WIDTHS = [231, 64, 32, 16, 8]
ALPHAS = [0.01, 0.11, 1.0]
LRS = [0.03, 0.3]
# GDRO 的 3×3 候选在便携入口中全部训练；历史执行曾复用其中一个候选。
TEMPERATURES = [0.01, 0.1, 1.0]
ETAS = [0.001, 0.01, 0.1]
O = None
SOURCE = None
START = None


def seed_rng(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_model(kind, seed):
    assert kind == "tcn7"
    return _model(seed)


def state_hash(model):
    return hashlib.sha256(
        b"".join(v.detach().numpy().tobytes() for v in model.state_dict().values())
    ).hexdigest()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def check_clock():
    assert (
        time.time() - START < 172800
    ), "48-hour execution cap exceeded; preserve partial results."


def check_protocol():
    check_clock()
    return {"reused_gdro": []}


def load_source():
    with np.load(SOURCE) as z:
        return (
            torch.tensor(z["train_x"]),
            torch.tensor(z["train_y"]),
            z["train_group"],
            torch.tensor(z["val_x"]),
            z["val_y"],
            z["val_group"],
            float(z["y_range"]),
            float(z["y_scale"][0]),
        )


def correlations(x, y):
    """Signed Spearman rho with average ranks for ties; constants get rho=0."""
    a = rankdata(x, axis=0).astype(float)
    b = rankdata(y).astype(float)
    a -= a.mean(0)
    b -= b.mean()
    den = np.sqrt((a * a).sum(0) * np.dot(b, b))
    return (
        np.divide(a.T @ b, den, out=np.zeros(a.shape[1]), where=den > 0)
        .clip(-1, 1)
        .astype("float32")
    )


class QRModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(a, b) for a, b in zip(WIDTHS[:-1], WIDTHS[1:])]
        )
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
    risks = torch.stack(
        [
            (errors[groups == k].detach() / temperature)
            .softmax(0)
            .dot(errors[groups == k])
            for k in range(3)
        ]
    )
    updated = (
        log_alpha + eta * (risks.detach() + torch.full((3,), 11725.0).rsqrt())
    ).log_softmax(0)
    return updated.exp().detach().dot(risks), updated.detach()


def qr_source():
    x, y, groups, vx, vy, vg, ys, _ = load_source()
    with np.load(O / "qr_input_scaler.npz") as z:
        lo, span = torch.tensor(z["low"]), torch.tensor(z["span"])
    qx = (x[:, -7:].reshape(len(x), 231) - lo) / span
    qv = (vx[:, -7:].reshape(len(vx), 231) - lo) / span
    return qx.contiguous(), y, qv.contiguous(), vy


def qr_infer(model, x):
    model.eval()
    with torch.inference_mode():
        return np.concatenate(
            [model(x[i : i + 2048]).numpy() for i in range(0, len(x), 2048)]
        )


def pretrain(seed, alpha, x, y):
    folder = O / f"qr_pre_s{seed}_a{alpha:g}"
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
        opt = torch.optim.SGD(
            list(enc.parameters()) + list(dec.parameters()), lr=0.03, momentum=0.9
        )
        for epoch in range(1, 13):
            check_clock()
            opt.zero_grad(set_to_none=True)
            recsum = 0.0
            for i in range(0, len(current), 2048):
                batch = current[i : i + 2048]
                recon = torch.sigmoid(dec(torch.sigmoid(enc(batch))))
                loss = (recon - batch).square().sum() / (2 * len(current))
                loss.backward()
                recsum += float(loss.detach())
            penalty = qr_penalty(enc.weight, rho, alpha)
            penalty.backward()
            assert np.isfinite(recsum) and torch.isfinite(penalty)
            nn.utils.clip_grad_norm_(
                list(enc.parameters()) + list(dec.parameters()), 5.0
            )
            opt.step()
            history.append(
                {
                    "layer": layer,
                    "epoch": epoch,
                    "reconstruction_half_mse_sumfeatures": recsum,
                    "qr_penalty": float(penalty.detach()),
                }
            )
        states.append({k: v.detach().clone() for k, v in enc.state_dict().items()})
        with torch.no_grad():
            current = torch.cat(
                [
                    torch.sigmoid(enc(current[i : i + 2048]))
                    for i in range(0, len(current), 2048)
                ]
            )
    torch.save(states, folder / "encoders.pt")
    np.savez_compressed(
        folder / "rho.npz", **{f"layer{i}": r for i, r in enumerate(rhos)}
    )
    save(folder / "history.json", history)
    save(
        folder / "result.json",
        {
            "seed": seed,
            "alpha": alpha,
            "layer_epochs": len(history),
            "checkpoint_sha256": sha(folder / "encoders.pt"),
            "source_train_only": True,
        },
    )
    return states


def train_qr(seed):
    check_protocol()
    assert seed in SEEDS and not (O / f"qr_completed_{seed}.json").exists()
    x, y, vx, vy = qr_source()
    records = []
    for alpha in ALPHAS:
        states = pretrain(seed, alpha, x, y)
        for lr in LRS:
            key = f"qr_s{seed}_a{alpha:g}_lr{lr:g}"
            folder = O / key
            assert not folder.exists()
            folder.mkdir()
            seed_rng(seed * 1000 + 100)
            model = QRModel()
            for layer, state in zip(model.layers, states):
                layer.load_state_dict(state)
            initial = state_hash(model)
            opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
            best, best_epoch, bad = float("inf"), 0, 0
            history = []
            started = time.time()
            failure = None
            for epoch in range(1, 501):
                check_clock()
                model.train()
                opt.zero_grad(set_to_none=True)
                trainloss = 0.0
                for i in range(0, len(x), 2048):
                    loss = (model(x[i : i + 2048]) - y[i : i + 2048]).square().sum() / (
                        2 * len(x)
                    )
                    if not torch.isfinite(loss):
                        failure = "nonfinite training loss"
                        break
                    loss.backward()
                    trainloss += float(loss.detach())
                if failure:
                    break
                norm = nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                if not torch.isfinite(norm):
                    failure = "nonfinite gradient"
                    break
                opt.step()
                pred = qr_infer(model, vx)
                if not np.isfinite(pred).all():
                    failure = "nonfinite validation prediction"
                    break
                val = mse(pred, vy)
                history.append(
                    {
                        "epoch": epoch,
                        "train_half_mse": trainloss,
                        "val_mse": val,
                        "seconds": time.time() - started,
                    }
                )
                if val < best:
                    best, best_epoch, bad = val, epoch, 0
                    torch.save(model.state_dict(), folder / "mean.pt")
                else:
                    bad += 1
                save(folder / "history.json", history)
                if epoch % 50 == 0:
                    print("QR_PROGRESS", seed, alpha, lr, epoch, flush=True)
                if epoch >= 100 and bad >= 50:
                    break
            record = {
                "family": "qr",
                "seed": seed,
                "alpha": alpha,
                "lr": lr,
                "key": key,
                "folder": str(folder),
                "epochs_run": len(history),
                "initial_hash": initial,
                "pretrain_sha256": sha(
                    O / f"qr_pre_s{seed}_a{alpha:g}" / "encoders.pt"
                ),
                "status": "failed" if failure else "complete",
                "failure": failure,
            }
            if not failure:
                model.load_state_dict(
                    torch.load(
                        folder / "mean.pt", weights_only=True, map_location="cpu"
                    )
                )
                pred = qr_infer(model, vx)
                assert abs(mse(pred, vy) - best) < 1e-12
                np.savez_compressed(folder / "source_predictions.npz", prediction=pred)
                record.update(
                    {
                        "source_mse": best,
                        "best_epoch": best_epoch,
                        "checkpoint_sha256": sha(folder / "mean.pt"),
                        "best_in_last50": best_epoch > len(history) - 50,
                    }
                )
            save(folder / "result.json", record)
            records.append(record)
            print(
                "QR_FIT_DONE",
                seed,
                alpha,
                lr,
                record["status"],
                len(history),
                flush=True,
            )
    save(
        O / f"qr_completed_{seed}.json", {"records": records, "target_accessed": False}
    )


def train_gdro(seed):
    p = check_protocol()
    assert seed in SEEDS and not (O / f"gdro_completed_{seed}.json").exists()
    x, y, bg, vx, vy, vg, _, _ = load_source()
    records = [r for r in p["reused_gdro"] if r["seed"] == seed]
    for temperature in TEMPERATURES:
        for eta in ETAS:
            key = f"gdro_s{seed}_T{temperature:g}_eta{eta:g}"
            folder = O / key
            assert not folder.exists()
            folder.mkdir()
            model = seed_model("tcn7", seed)
            initial = state_hash(model)
            opt = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=0.0001)
            alpha = torch.full((3,), -np.log(3))
            best, bad, history = float("inf"), 0, []
            started = time.time()
            for epoch in range(1, 31):
                check_clock()
                model.train()
                rng = np.random.default_rng(seed * 1000 + epoch)
                orders = [rng.permutation(np.flatnonzero(bg == k)) for k in range(3)]
                sse = 0.0
                for i in range(0, 11725, 42):
                    idx = np.concatenate([a[i : i + 42] for a in orders])
                    opt.zero_grad(set_to_none=True)
                    errors = (model(x[idx]).ravel() - y[idx]).square()
                    loss, alpha = gdro_loss(
                        errors, torch.tensor(bg[idx]), alpha, temperature, eta
                    )
                    assert torch.isfinite(loss)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1)
                    opt.step()
                    sse += float(errors.detach().sum())
                pred = infer(model, vx)
                val = float(
                    np.mean([mse(pred[vg == k], vy[vg == k]) for k in range(3)])
                )
                history.append(
                    {
                        "epoch": epoch,
                        "train_mse": sse / len(x),
                        "val_mse": val,
                        "seconds": time.time() - started,
                    }
                )
                if val < best:
                    best, best_epoch, bad = val, epoch, 0
                    torch.save(model.state_dict(), folder / "mean.pt")
                else:
                    bad += 1
                save(folder / "history.json", history)
                if epoch % 10 == 0:
                    print("GDRO_PROGRESS", seed, temperature, eta, epoch, flush=True)
                if bad >= 10:
                    break
            model.load_state_dict(
                torch.load(folder / "mean.pt", weights_only=True, map_location="cpu")
            )
            pred = infer(model, vx)
            assert abs(mse(pred, vy) - best) < 1e-12
            np.savez_compressed(folder / "source_predictions.npz", prediction=pred)
            record = {
                "family": "gdro",
                "seed": seed,
                "temperature": temperature,
                "eta": eta,
                "key": key,
                "folder": str(folder),
                "source_mse": best,
                "best_epoch": best_epoch,
                "epochs_run": len(history),
                "checkpoint_sha256": sha(folder / "mean.pt"),
                "initial_hash": initial,
                "reused": False,
            }
            records.append(record)
            save(folder / "result.json", record)
            print("GDRO_FIT_DONE", seed, temperature, eta, len(history), flush=True)
    save(
        O / f"gdro_completed_{seed}.json",
        {"records": records, "target_accessed": False},
    )

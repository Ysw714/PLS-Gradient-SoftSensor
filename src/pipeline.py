"""Portable main-method training and source-only selection (CPU)."""

import json, random
from pathlib import Path
import numpy as np
import torch
from .model import TCN_Baseline
from .regularization import sensitivity
from .objectives import robust_loss


def model(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return TCN_Baseline(input_dim=33, hidden_dim=64)


def infer(m, x):
    m.eval()
    with torch.inference_mode():
        return np.concatenate(
            [m(x[i : i + 256]).numpy().ravel() for i in range(0, len(x), 256)]
        )


def mse(a, b):
    return float(
        np.mean((np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) ** 2)
    )


def train_candidates(data, output, seed, kind):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with np.load(data) as z:
        x = torch.tensor(z["train_x"])
        y = torch.tensor(z["train_y"])
        groups = z["train_group"]
        vx = torch.tensor(z["val_x"])
        vy = z["val_y"]
        vg = z["val_group"]
        vr = z["val_run"]
        q = None if kind == "global" else torch.tensor(z[kind])
    assert x.shape == (35175, 32, 33) and vx.shape == (9849, 32, 33)
    assert np.array_equal(np.bincount(groups), [11725] * 3)
    records = []
    # 各候选使用同一种子初始化；lambda=0 对应 ERM 基线。
    for strength in [0.0, 0.1, 1.0, 10.0]:
        m = model(seed)
        opt = torch.optim.Adam(m.parameters(), lr=0.0005, weight_decay=0.0001)
        alpha = torch.full((3,), -np.log(3))
        sizes = torch.full((3,), 11725.0)
        best = float("inf")
        bad = 0
        history = []
        checkpoint = output / f"lambda_{strength:g}.pt"
        for epoch in range(1, 31):
            m.train()
            rng = np.random.default_rng(seed * 1000 + epoch)
            rrng = np.random.default_rng(seed * 1000 + 20000 + epoch)
            orders = [rng.permutation(np.flatnonzero(groups == k)) for k in range(3)]
            for i in range(0, 11725, 42):
                ids = [a[i : i + 42] for a in orders]
                idx = np.concatenate(ids)
                opt.zero_grad(set_to_none=True)
                errors = (m(x[idx]).ravel() - y[idx]).square()
                loss, alpha, *_ = robust_loss(
                    errors, torch.tensor(groups[idx]), alpha, "ERM", 0.01, sizes
                )
                # 每个源工况抽取 6 个当前批次样本计算梯度约束。
                if strength:
                    ri = np.concatenate([rrng.choice(a, 6, replace=False) for a in ids])
                    loss = loss + strength * sensitivity(
                        m, x[ri].detach().clone().requires_grad_(True), q
                    )
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1)
                opt.step()
            pred = infer(m, vx)
            val = float(np.mean([mse(pred[vg == k], vy[vg == k]) for k in range(3)]))
            history.append({"epoch": epoch, "validation_mse": val})
            if val < best:
                best = val
                bad = 0
                best_epoch = epoch
                torch.save(m.state_dict(), checkpoint)
            else:
                bad += 1
            print(seed, kind, strength, epoch, val, flush=True)
            if bad >= 10:
                break
        m.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        pred = infer(m, vx)
        # Energy is evaluated over all source-validation windows, with equal-size batches weighted by length.
        total = 0.0
        for start in range(0, len(vx), 128):
            xx = vx[start : start + 128].detach().clone().requires_grad_(True)
            total += float(sensitivity(m, xx, q).detach()) * len(xx)
        records.append(
            {
                "lambda": strength,
                "checkpoint": checkpoint.name,
                "mse": mse(pred, vy),
                "run_mse": [
                    mse(pred[vr == r], vy[vr == r]) for r in sorted(np.unique(vr))
                ],
                "sensitivity": total / len(vx),
                "best_epoch": best_epoch,
            }
        )
        (output / f"history_{strength:g}.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
    # 用源验证 Run 的标准误设定预算，再在可行候选中最小化敏感度。
    # 整个选择过程不读取目标工况标签。
    baseline = records[0]
    bound = baseline["mse"] + float(np.std(baseline["run_mse"], ddof=1) / np.sqrt(7))
    feasible = [r for r in records if r["mse"] <= bound + 1e-15]
    selected = min(feasible, key=lambda r: (r["sensitivity"], r["mse"], r["lambda"]))
    minimum = min(records, key=lambda r: (r["mse"], r["lambda"]))
    report = {
        "seed": seed,
        "kind": kind,
        "budget": bound,
        "records": records,
        "selected": selected,
        "minimum_mse_selected": minimum,
        "target_data_used": False,
    }
    (output / "selection.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report

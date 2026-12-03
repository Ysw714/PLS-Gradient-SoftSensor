"""Bounded revision experiment. Historical files read-only; no target-based selection."""

from pathlib import Path
import sys, json, time, hashlib, subprocess, concurrent.futures, os

sys.dont_write_bytecode = True
O = Path(__file__).resolve().parent / "experiments_20261026"
W = O.parents[1]
sys.path.insert(0, str(W / "experiment_backbone_fit_v1"))
from run import torch, np, read, sha, seed_model, state_hash, load_source, infer, mse
from objectives import robust_loss

sys.path.insert(0, str(W / "experiment_directional_a_v1"))
from common_a import sensitivity
from sklearn.cross_decomposition import PLSRegression
from threadpoolctl import threadpool_limits


def save(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def oldrecords():
    return read(W / "Chinese_revision_20261026/steps12/candidate_inventory.json")


def oldkey(r):
    return f"r8_s{r['seed']}_l{r['lambda_value']:g}"


def qload(rank):
    p = (
        W / "experiment_directional_a_v1/basis.npz"
        if rank == 8
        else O / f"basis_r{rank}.npz"
    )
    with np.load(p, allow_pickle=False) as z:
        return torch.tensor(z["quality"])


def check_frozen():
    p = read(O / "protocol.json")
    for f, h in p["hashes"].items():
        assert sha(f) == h, f
    return p


def prepare():
    assert not (O / "protocol.json").exists(), "Do not overwrite frozen experiment"
    O.mkdir(exist_ok=True)
    historical = read(W / "experiment_erm_pls_factor_v1/protocol.json")
    assert (
        torch.__version__ == historical["runtime"]["torch"]
        and np.__version__ == historical["runtime"]["numpy"]
    )
    files = [
        Path(__file__),
        W / "experiment_backbone_fit_v1/run.py",
        W / "experiment_backbone_fit_v1/backbones.py",
        W / "experiment_robust_tcn_v1/objectives.py",
        W / "experiment_directional_a_v1/common_a.py",
        W / "experiment_directional_a_v1/basis.npz",
        W / "experiment_robust_tcn_v1/normal_minmax.npz",
        Path("<DATA_ROOT>/revision_20260909/online_input_v1/te_online33.npz"),
        W / "Chinese_revision_20261026/steps12/candidate_inventory.json",
    ]
    for r in oldrecords():
        files.append(Path(r["checkpoint"]))
    configs = [
        {"seed": s, "rank": r, "lambda": l, "key": f"r{r}_s{s}_l{l:g}"}
        for s in range(43, 50)
        for r, l in [(2, 10.0), (4, 10.0), (16, 10.0), (8, 100.0)]
    ]
    p = {
        "date": "2026-10-26",
        "authorization": "User explicitly requested execution of preceding steps12 plan",
        "source_faults": [0, 1, 10],
        "train_runs": [1, 25],
        "val_runs": [26, 32],
        "seeds": list(range(43, 50)),
        "new_configs": configs,
        "new_tcn_fits": 28,
        "new_pls_fits": 3,
        "rank_sensitivity": {"lambda": 10, "ranks": [2, 4, 8, 16]},
        "lambda_sensitivity": {"rank": 8, "lambdas": [0, 0.1, 1, 10, 100]},
        "max_epochs": 30,
        "patience": 10,
        "epoch_cap": 840,
        "max_training_seconds_per_fit": 3600,
        "max_training_wall_seconds": 28800,
        "cpu_threads_per_worker": 2,
        "max_parallel_workers": 4,
        "checkpoint": "Minimum pooled source validation MSE, strict improvement; identical to original equal-sized three source groups",
        "source_budget": "Each seed historical ERM mean+SEM over seven Run identifiers; record feasibility, do not reseat main-table model",
        "target_batches": {"main": [221, 230], "later": [231, 240]},
        "target_scope": "Previously exposed fixed-run evaluation, not fresh independent validation",
        "target_use": "Diagnostics only; no target-driven rank/lambda/epoch/seed selection; report every config including adverse results",
        "stop": "Stop after exact preregistered grid; no automatic expansion if optimum at boundary; fail nonfinite run and investigate code, never retune to rescue results",
        "sampling": "Original seed*1000+epoch point batches and seed*1000+20000+epoch penalty sampling",
        "runtime": historical["runtime"],
        "initial_hashes": {
            str(s): state_hash(seed_model("tcn7", s)) for s in range(43, 50)
        },
        "hashes": {str(f): sha(f) for f in files},
    }
    save(O / "protocol.json", p)
    x, y, bg, vx, vy, vg, ys, physical = load_source()
    assert x.shape == (35175, 32, 33) and vx.shape == (9849, 32, 33)
    # Source-only basis fits; original rank8 is reused exactly.
    xx = x[:, -7:].reshape(-1, 231).numpy().astype(float)
    vv = vx[:, -7:].reshape(-1, 231).numpy().astype(float)
    basis_results = []
    with threadpool_limits(limits=2):
        for rank in [2, 4, 16]:
            m = PLSRegression(
                n_components=rank, scale=False, max_iter=500, tol=1e-8
            ).fit(xx, y.numpy())
            q = np.linalg.qr(m.x_rotations_)[0][:, :rank]
            np.testing.assert_allclose(q.T @ q, np.eye(rank), atol=1e-10)
            np.savez_compressed(
                O / f"basis_r{rank}.npz",
                quality=q.astype("float32"),
                rotations=m.x_rotations_,
                validation_prediction=m.predict(vv).ravel(),
            )
            basis_results.append(
                {
                    "rank": rank,
                    "source_val_mse": mse(m.predict(vv).ravel(), vy),
                    "basis_sha256": sha(O / f"basis_r{rank}.npz"),
                }
            )
    save(O / "basis_results.json", basis_results)
    # Reproduce saved source scores for the seven anchor models; no optimizer update.
    checks = []
    for r in oldrecords():
        if r["lambda_value"] != 10:
            continue
        m = seed_model("tcn7", r["seed"])
        assert state_hash(m) == p["initial_hashes"][str(r["seed"])]
        m.load_state_dict(
            torch.load(r["checkpoint"], map_location="cpu", weights_only=True)
        )
        score = mse(infer(m, vx), vy)
        assert abs(score - r["source_mse"]) < 1e-10
        checks.append(
            {"seed": r["seed"], "source_mse_difference": score - r["source_mse"]}
        )
    for rank in [2, 4, 8, 16]:
        q = qload(rank)
        torch.testing.assert_close(q.T @ q, torch.eye(rank), rtol=1e-5, atol=1e-6)
        m = seed_model("tcn7", 43)
        z = x[:6].clone().requires_grad_(True)
        g = torch.autograd.grad(m(z).sum(), z, create_graph=True)[0][:, -7:].reshape(
            6, 231
        )
        val = ((g - (g @ q) @ q.T).square().sum(1) / (231 - rank)).mean()
        val2 = sensitivity(m, z, q)
        torch.testing.assert_close(val, val2)
        assert torch.isfinite(torch.autograd.grad(val, next(m.parameters()))[0]).all()
    save(
        O / "preflight.json",
        {
            "passed": True,
            "anchor_source_replays": checks,
            "source_only_basis_fits": basis_results,
            "normalization_and_second_order_gradient_checks": True,
            "new_tcn_fits": 0,
        },
    )
    print("PREFLIGHT_OK", flush=True)


def train_seed(seed):
    p = check_frozen()
    assert read(O / "preflight.json")["passed"]
    x, y, bg, vx, vy, vg, ys, physical = load_source()
    for cfg in [c for c in p["new_configs"] if c["seed"] == seed]:
        folder = O / "models" / cfg["key"]
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "result.json").exists():
            r = read(folder / "result.json")
            assert sha(folder / "mean.pt") == r["checkpoint_sha256"]
            continue
        assert not (
            folder / "history.json"
        ).exists(), "Interrupted fit requires explicit recovery review"
        q = qload(cfg["rank"])
        m = seed_model("tcn7", seed)
        assert state_hash(m) == p["initial_hashes"][str(seed)]
        opt = torch.optim.Adam(m.parameters(), lr=0.0005, weight_decay=0.0001)
        alpha = torch.full((3,), -np.log(3))
        sizes = torch.full((3,), 11725.0)
        best, bad, history, start = float("inf"), 0, [], time.time()
        for epoch in range(1, 31):
            assert time.time() - start < p["max_training_seconds_per_fit"]
            m.train()
            rng = np.random.default_rng(seed * 1000 + epoch)
            rrng = np.random.default_rng(seed * 1000 + 20000 + epoch)
            orders = [rng.permutation(np.flatnonzero(bg == k)) for k in range(3)]
            sse = 0.0
            regsum = 0.0
            for i in range(0, 11725, 42):
                ids = [a[i : i + 42] for a in orders]
                idx = np.concatenate(ids)
                opt.zero_grad(set_to_none=True)
                errors = (m(x[idx]).ravel() - y[idx]).square()
                loss, alpha, *_ = robust_loss(
                    errors, torch.tensor(bg[idx]), alpha, "ERM", 0.01, sizes
                )
                ri = np.concatenate([rrng.choice(a, 6, replace=False) for a in ids])
                penalty = sensitivity(m, x[ri].detach().clone().requires_grad_(True), q)
                total = loss + cfg["lambda"] * penalty
                assert torch.isfinite(total)
                total.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1)
                opt.step()
                sse += float(errors.detach().sum())
                regsum += float(penalty.detach())
            pred = infer(m, vx)
            val = float(np.mean([mse(pred[vg == k], vy[vg == k]) for k in range(3)]))
            history.append(
                {
                    "epoch": epoch,
                    "val_mse": val,
                    "train_mse": sse / len(x),
                    "penalty": regsum / 280,
                    "seconds": time.time() - start,
                }
            )
            if val < best:
                best, best_epoch, bad = val, epoch, 0
                torch.save(m.state_dict(), folder / "mean.pt")
            else:
                bad += 1
            save(folder / "history.json", history)
            if epoch % 10 == 0:
                print("EPOCH", cfg["key"], epoch, val, flush=True)
            if bad >= 10:
                break
        m.load_state_dict(
            torch.load(folder / "mean.pt", weights_only=True, map_location="cpu")
        )
        pred = infer(m, vx)
        assert abs(mse(pred, vy) - best) < 1e-12
        np.savez_compressed(folder / "source_predictions.npz", prediction=pred)
        es = []
        for i in range(0, len(vx), 128):
            z = vx[i : i + 128].clone().requires_grad_(True)
            g = torch.autograd.grad(m(z).sum(), z)[0][:, -7:].reshape(len(z), 231)
            es.append(
                ((g - (g @ q) @ q.T).square().sum(1) / (231 - cfg["rank"]))
                .detach()
                .numpy()
            )
        base = next(
            r for r in oldrecords() if r["seed"] == seed and r["lambda_value"] == 0
        )
        r = {
            **cfg,
            "source_mse": best,
            "source_sensitivity": float(np.concatenate(es).mean()),
            "source_budget": base["budget"],
            "eligible": best <= base["budget"],
            "source_mse_cost_pct": 100 * (best / base["source_mse"] - 1),
            "best_epoch": best_epoch,
            "epochs_run": len(history),
            "checkpoint_sha256": sha(folder / "mean.pt"),
            "initial_hash": p["initial_hashes"][str(seed)],
            "seconds": time.time() - start,
            "target_access_during_fit": False,
        }
        save(folder / "result.json", r)
        print("FIT_COMPLETE", cfg["key"], r["seconds"], flush=True)


def freeze_models():
    p = check_frozen()
    rr = []
    for cfg in p["new_configs"]:
        r = read(O / "models" / cfg["key"] / "result.json")
        assert sha(O / "models" / cfg["key"] / "mean.pt") == r["checkpoint_sha256"]
        rr.append(r)
    assert len(rr) == 28 and sum(r["epochs_run"] for r in rr) <= 840
    save(
        O / "source_frozen.json",
        {
            "records": rr,
            "new_fits": 28,
            "epochs": sum(r["epochs_run"] for r in rr),
            "protocol_sha256": sha(O / "protocol.json"),
            "all_new_models_frozen_before_target_evaluation": True,
        },
    )


def evaluate(batch, which):
    assert batch in ["main", "later"] and which in ["old", "new"]
    p = check_frozen()
    out = O / "evaluation" / batch
    out.mkdir(parents=True, exist_ok=True)
    records = []
    if which == "old":
        for r in oldrecords():
            records.append(
                {
                    "key": oldkey(r),
                    "seed": r["seed"],
                    "checkpoint": r["checkpoint"],
                    "source_mse": r["source_mse"],
                    "checkpoint_sha256": sha(r["checkpoint"]),
                    "cache": r[batch + "_cache"],
                }
            )
    else:
        for r in read(O / "source_frozen.json")["records"]:
            records.append(
                {
                    **r,
                    "checkpoint": str(O / "models" / r["key"] / "mean.pt"),
                    "cache": "",
                }
            )
    # Read target batch only here, after source checkpoint choices have been recorded.
    root = W / (
        "final_erm_221_230_v1"
        if batch == "main"
        else "mamba_direction_transfer_20260918/completion_package/heldout231_240"
    )
    with np.load(root / "rows.npz", allow_pickle=False) as z:
        raw = z["x"]
        truth = z["y"][:, 31:].ravel().astype(float)
        fault = z["fault"][:, 31:]
        runs = z["run"][:, 31:]
    assert raw.shape == (210, 960, 33) and np.array_equal(
        fault[:, 0].reshape(21, 10)[:, 0], np.arange(21)
    )
    assert set(np.unique(runs)) == set(
        range(221 if batch == "main" else 231, 231 if batch == "main" else 241)
    )
    with np.load(W / "experiment_robust_tcn_v1/normal_minmax.npz") as z:
        lo, span, yl, ys = (
            z["x_low"],
            z["x_range"],
            float(z["y_low"]),
            float(z["y_range"]),
        )
    _, _, _, vx, vy, _, _, _ = load_source()
    for r in records:
        dest = out / (r["key"] + ".npz")
        if dest.exists():
            continue
        cube = None
        pred = None
        origin = None
        if r["cache"]:
            for item in r["cache"].split("; "):
                file, sep, k = item.partition("::")
                path = W / file
                if not path.exists():
                    continue
                old = next(a for a in oldrecords() if oldkey(a) == r["key"])
                with np.load(path, allow_pickle=False) as z:
                    key = (
                        k
                        if sep
                        else (
                            old["key"]
                            if old["key"] in z.files
                            else (
                                "prediction"
                                if "prediction" in z.files
                                and path.name == old["key"] + "_prediction.npz"
                                else None
                            )
                        )
                    )
                    if key is None:
                        continue
                    a = z[key]
                    if a.shape == (21, 10):
                        cube = a.astype(float)
                    elif a.size == 195090:
                        pred = a.ravel().astype(float)
                        cube = ((pred - truth).reshape(21, 10, 929) ** 2).mean(2)
                    else:
                        continue
                    origin = str(path) + "::" + key
                    break
            assert cube is not None, ("Cache advertised but unreadable", r)
        else:
            assert sha(r["checkpoint"]) == r["checkpoint_sha256"]
            m = seed_model("tcn7", r["seed"])
            m.load_state_dict(
                torch.load(r["checkpoint"], map_location="cpu", weights_only=True)
            )
            assert abs(mse(infer(m, vx), vy) - r["source_mse"]) < 1e-10
            parts = []
            for a in raw:
                win = (
                    np.lib.stride_tricks.sliding_window_view(
                        (a - lo) / span, 32, axis=0
                    )
                    .transpose(0, 2, 1)
                    .copy()
                )
                parts.append(infer(m, torch.tensor(win)) * ys + yl)
            pred = np.concatenate(parts).astype(float)
            errors = (pred - truth).reshape(21, 10, 929)
            cube = (errors**2).mean(2)
            np.testing.assert_allclose(
                cube, np.linalg.norm(errors, axis=2) ** 2 / 929, rtol=1e-10, atol=1e-12
            )
            origin = "new_forward_evaluation"
        assert cube.shape == (21, 10) and np.isfinite(cube).all() and (cube >= 0).all()
        if pred is not None:
            np.savez_compressed(dest, cube=cube, prediction=pred)
        else:
            np.savez_compressed(dest, cube=cube)
        save(
            out / (r["key"] + ".json"),
            {
                "origin": origin,
                "checkpoint_sha256": r["checkpoint_sha256"],
                "source_mse": r["source_mse"],
                "new_training": 0,
                "new_model_inference": origin == "new_forward_evaluation",
                "batch": batch,
            },
        )
        print("SCORE_COMPLETE", batch, r["key"], origin, flush=True)


def orchestrate():
    assert (O / "preflight.json").exists()
    start = time.time()
    # Complete the pre-existing grid without fitting any new predictor.
    for batch in ["main", "later"]:
        evaluate(batch, "old")

    def worker(seed):
        log = O / f"train_seed{seed}.log"
        with log.open("a", encoding="utf-8") as f:
            r = subprocess.run(
                [sys.executable, str(Path(__file__)), "train", str(seed)],
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        if r.returncode:
            raise RuntimeError(f"Train failed seed={seed}; inspect {log}")
        return seed

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, s) for s in range(43, 50)]
        for f in concurrent.futures.as_completed(futures):
            print("SEED_COMPLETE", f.result(), flush=True)
            assert time.time() - start < 28800
    freeze_models()
    for batch in ["main", "later"]:
        evaluate(batch, "new")
    check_frozen()
    save(
        O / "execution_complete.json",
        {
            "complete": True,
            "new_tcn_fits": 28,
            "new_pls_fits": 3,
            "target_evaluations_per_batch": 56,
            "seconds": time.time() - start,
        },
    )
    print("EXECUTION_COMPLETE", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare()
    elif cmd == "train":
        train_seed(int(sys.argv[2]))
    elif cmd == "run":
        orchestrate()
    elif cmd == "evaluate":
        evaluate(sys.argv[2], sys.argv[3])

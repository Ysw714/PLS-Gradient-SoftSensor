"""Independent point replay and artifact checks; no fitting or parameter selection."""

from pathlib import Path
import sys, json, hashlib, platform

sys.dont_write_bytecode = True
O = Path(__file__).resolve().parent / "experiments_20261026"
W = O.parents[1]
sys.path.insert(0, str(W / "experiment_backbone_fit_v1"))
from run import torch, np, read, sha, seed_model, state_hash, load_source

assert read(O / "execution_complete.json")["complete"]
frozen = read(O / "source_frozen.json")
p = read(O / "protocol.json")
assert sha(O / "protocol.json") == frozen["protocol_sha256"]
assert all(sha(k) == h for k, h in p["hashes"].items())
prior_basis = read(W / "experiment_directional_a_v1/basis_result.json")
for r in read(O / "basis_results.json"):
    assert sha(O / f"basis_r{r['rank']}.npz") == r["basis_sha256"]
    if r["rank"] in [2, 4]:
        assert (
            abs(
                r["source_val_mse"]
                - next(
                    a["source_val_mse"]
                    for a in prior_basis["ranks"]
                    if a["rank"] == r["rank"]
                )
            )
            < 1e-12
        )
orig = []
for f in [
    "tcn_pls_attribution_20260919/source_frozen.json",
    "review_validation_20260928/seed_extension/source_frozen.json",
    "review_validation_20260928/seed_extension_43_44/source_frozen.json",
]:
    orig.extend(read(W / f)["records"])
for s in range(43, 50):
    rr = [r for r in orig if r["seed"] == s]
    assert all(r["initial_hash"] == p["initial_hashes"][str(s)] for r in rr)
_, _, _, vx, vy, _, _, _ = load_source()
with np.load(W / "experiment_robust_tcn_v1/normal_minmax.npz") as z:
    lo, span, yl, ys = z["x_low"], z["x_range"], float(z["y_low"]), float(z["y_range"])
points = [(0, 31), (22, 400), (179, 959)]
target = {}
for batch, rel in [
    ("main", "final_erm_221_230_v1/rows.npz"),
    (
        "later",
        "mamba_direction_transfer_20260918/completion_package/heldout231_240/rows.npz",
    ),
]:
    with np.load(W / rel) as z:
        raw = z["x"]
    target[batch] = torch.tensor(
        np.stack([((raw[i, t - 31 : t + 1] - lo) / span) for i, t in points])
    )
checks = []
for r in frozen["records"]:
    folder = O / "models" / r["key"]
    assert sha(folder / "mean.pt") == r["checkpoint_sha256"]
    model = seed_model("tcn7", r["seed"])
    assert state_hash(model) == r["initial_hash"]
    model.load_state_dict(
        torch.load(folder / "mean.pt", weights_only=True, map_location="cpu")
    )
    model.eval()
    with np.load(folder / "source_predictions.npz") as z:
        saved = z["prediction"]
    assert (
        abs(
            float(np.square(saved.astype(float) - vy.astype(float)).mean())
            - r["source_mse"]
        )
        < 1e-10
    )
    ids = np.array([0, 468, 469, 3283, 9848])
    with torch.inference_mode():
        actual = model(vx[ids]).numpy().ravel()
    np.testing.assert_allclose(actual, saved[ids], atol=2e-6, rtol=0)
    for batch in ["main", "later"]:
        with torch.inference_mode():
            pred = (model(target[batch]).numpy().ravel() * ys + yl).astype(float)
        with np.load(O / "evaluation" / batch / (r["key"] + ".npz")) as z:
            selected = z["prediction"][[i * 929 + t - 31 for i, t in points]]
        np.testing.assert_allclose(pred, selected, atol=4e-6, rtol=0)
        checks.append(
            {
                "key": r["key"],
                "batch": batch,
                "max_point_difference": float(np.max(np.abs(pred - selected))),
            }
        )
assert all(sha(k) == h for k, h in p["hashes"].items())
out = {
    "passed": True,
    "new_fits": 0,
    "original_initialization_hashes_matched": True,
    "source_saved_mse_checks": 28,
    "source_prediction_spot_checks": 140,
    "target_prediction_spot_checks": 168,
    "target_replay_checks": checks,
    "original_files_unchanged": True,
    "python": platform.python_version(),
    "torch": torch.__version__,
    "numpy": np.__version__,
}
(O / "independent_replay_verification.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("INDEPENDENT_REPLAY_PASSED", max(c["max_point_difference"] for c in checks))

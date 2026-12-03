"""Replay the revision sensitivity results without fitting a model."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import infer, model


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replay(output):
    data = ROOT / "results/revision"
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    expected = read(data / "sensitivity_summary.json")
    pls_selection = read(data / "pls_rank_selection.json")
    chosen = min(
        pls_selection["ranks"], key=lambda item: (item["source_val_mse"], item["rank"])
    )
    assert chosen["rank"] == pls_selection["chosen_rank"] == 8
    sources = {record["key"]: record for record in read(data / "source_records.json")}
    assert len(sources) == 56
    known = np.isin(np.arange(21), [0, 1, 10])
    draws = np.random.default_rng(2026092803).integers(0, 10, (2000, 10))
    arrays = {}
    rows = []
    for saved in expected["rows"]:
        batch, rank, strength = saved["batch"], saved["rank"], saved["lambda"]
        keys = [f"r{rank}_s{seed}_l{strength:g}" for seed in range(43, 50)]
        with np.load(data / f"{batch}_mse.npz", allow_pickle=False) as archive:
            cube = np.stack([archive[key] for key in keys])
        assert cube.shape == (7, 21, 10)
        assert np.isfinite(cube).all() and (cube >= 0).all()
        arrays[batch, rank, strength] = cube
        seen = np.sqrt(cube[:, known].mean((1, 2)))
        unseen = np.sqrt(cube[:, ~known].mean((1, 2)))
        row = {
            "batch": batch,
            "rank": rank,
            "lambda": strength,
            "seen_rmse_mean": float(seen.mean()),
            "seen_rmse_sd": float(seen.std(ddof=1)),
            "unseen_rmse_mean": float(unseen.mean()),
            "unseen_rmse_sd": float(unseen.std(ddof=1)),
            "source_mse_mean": float(
                np.mean([sources[key]["source_mse"] for key in keys])
            ),
            "source_sensitivity_mean": float(
                np.mean([sources[key]["sensitivity"] for key in keys])
            ),
            "budget_eligible_seeds": sum(
                sources[key]["source_mse"] <= sources[key]["budget"] for key in keys
            ),
        }
        for field in row:
            if field not in ["batch", "rank", "lambda"]:
                np.testing.assert_allclose(row[field], saved[field], atol=1e-12, rtol=0)
        rows.append(row)

    for row in rows:
        baseline = next(
            item
            for item in rows
            if item["batch"] == row["batch"] and item["lambda"] == 0
        )
        row["unseen_gain_vs_erm_pct"] = 100 * (
            1 - row["unseen_rmse_mean"] / baseline["unseen_rmse_mean"]
        )
        row["seen_cost_vs_erm_pct"] = 100 * (
            row["seen_rmse_mean"] / baseline["seen_rmse_mean"] - 1
        )
        saved = next(
            item
            for item in expected["rows"]
            if all(item[key] == row[key] for key in ["batch", "rank", "lambda"])
        )
        for field in ["unseen_gain_vs_erm_pct", "seen_cost_vs_erm_pct"]:
            np.testing.assert_allclose(row[field], saved[field], atol=1e-12, rtol=0)

    for contrast in expected["contrasts"]:
        batch, rank, strength = contrast["batch"], contrast["rank"], contrast["lambda"]
        reference = 0 if contrast["reference"] == "r8_l0" else 10
        a, b = arrays[batch, rank, strength], arrays[batch, 8, reference]
        sample_a = np.sqrt(a[:, ~known].mean(1)[:, draws].mean(2)).mean(0)
        sample_b = np.sqrt(b[:, ~known].mean(1)[:, draws].mean(2)).mean(0)
        interval = np.quantile(100 * (1 - sample_a / sample_b), [0.025, 0.975])
        np.testing.assert_allclose(
            interval, [contrast["ci_low"], contrast["ci_high"]], atol=1e-10, rtol=0
        )

    choices = read(data / "expanded_grid_source_choices.json")["choices"]
    for saved in choices:
        candidates = [
            record
            for record in sources.values()
            if record["rank"] == 8
            and record["seed"] == saved["seed"]
            and record["source_mse"] <= record["budget"]
        ]
        selected = min(
            candidates,
            key=lambda item: (item["sensitivity"], item["source_mse"], item["lambda"]),
        )
        assert selected["lambda"] == saved["selected_lambda_in_expanded_grid"]

    torch.set_num_threads(2)
    with np.load(ROOT / "fixtures/replay.npz", allow_pickle=False) as archive:
        x = torch.tensor(archive["x"])
    max_difference = 0.0
    with np.load(data / "synthetic_predictions.npz", allow_pickle=False) as predictions:
        assert len(predictions.files) == 28
        for key in predictions.files:
            folder = data / "models" / key
            record = read(folder / "result.json")
            checkpoint = folder / "mean.pt"
            assert (
                hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                == record["checkpoint_sha256"]
            )
            history = read(folder / "history.json")
            best = min(history, key=lambda item: item["val_mse"])
            assert best["epoch"] == record["best_epoch"]
            assert best["val_mse"] == record["source_mse"]
            fitted = model(record["seed"])
            fitted.load_state_dict(
                torch.load(checkpoint, map_location="cpu", weights_only=True)
            )
            actual = infer(fitted, x)
            np.testing.assert_allclose(actual, predictions[key], atol=1e-6, rtol=0)
            max_difference = max(
                max_difference, float(np.max(np.abs(actual - predictions[key])))
            )
    for rank in [2, 4, 16]:
        with np.load(data / f"basis_r{rank}.npz", allow_pickle=False) as archive:
            q = archive["quality"]
        assert q.shape == (231, rank)
        np.testing.assert_allclose(q.T @ q, np.eye(rank), atol=1e-6, rtol=0)

    with (output / "sensitivity_table.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "passed": True,
        "summary_rows": len(rows),
        "error_cubes": 112,
        "paired_intervals": len(expected["contrasts"]),
        "expanded_source_choices": len(choices),
        "checkpoint_replays": 28,
        "pls_rank_selection_records": len(pls_selection["ranks"]),
        "max_prediction_abs_difference": max_difference,
        "optimizer_steps": 0,
        "new_training_runs": 0,
    }
    (output / "sensitivity_replay.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    args = parser.parse_args()
    replay(args.output)

"""Report all preregistered sensitivity cells; verify from saved errors, no fitting."""

from pathlib import Path
import json, csv, hashlib
import numpy as np

O = Path(__file__).resolve().parent / "experiments_20261026"
W = O.parents[1]
read = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(name, x):
    (O / name).write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding="utf-8")


def csvout(name, rows):
    with (O / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


assert read(O / "execution_complete.json")["complete"]
p = read(O / "protocol.json")
assert all(sha(f) == h for f, h in p["hashes"].items())
old = read(W / "Chinese_revision_20261026/steps12/candidate_inventory.json")
new = read(O / "source_frozen.json")["records"]
sources = {
    f"r8_s{r['seed']}_l{r['lambda_value']:g}": {
        "source_mse": r["source_mse"],
        "source_sensitivity": r["sensitivity"],
        "eligible": r["eligible"],
        "source_mse_cost_pct": r["mse_increase_pct"],
        "best_epoch": r["best_epoch"],
        "epochs_run": r["epochs_run"],
    }
    for r in old
}
checks = []
for r in new:
    folder = O / "models" / r["key"]
    assert sha(folder / "mean.pt") == r["checkpoint_sha256"]
    hist = read(folder / "history.json")
    best = min(hist, key=lambda h: h["val_mse"])
    assert best["epoch"] == r["best_epoch"] and best["val_mse"] == r["source_mse"]
    assert len(hist) == r["epochs_run"] <= 30
    if len(hist) < 30:
        assert len(hist) - r["best_epoch"] == 10
    sources[r["key"]] = r
    checks.append(r["key"])
expanded_choices = []
for s in range(43, 50):
    candidates = [(l, sources[f"r8_s{s}_l{l:g}"]) for l in [0, 0.1, 1, 10, 100]]
    feasible = [(l, r) for l, r in candidates if r["eligible"]]
    l, r = min(
        feasible,
        key=lambda item: (
            item[1]["source_sensitivity"],
            item[1]["source_mse"],
            item[0],
        ),
    )
    expanded_choices.append(
        {
            "seed": s,
            "selected_lambda_in_expanded_grid": l,
            "source_mse": r["source_mse"],
            "source_sensitivity": r["source_sensitivity"],
        }
    )
save(
    "expanded_grid_source_choices.json",
    {
        "scope": "Diagnostic application of the original source-only rule to the expanded lambda grid; original main-table selections are not overwritten. Not selected using target results.",
        "choices": expanded_choices,
    },
)
cells = [(8, 0), (8, 0.1), (8, 1), (8, 10), (8, 100), (2, 10), (4, 10), (16, 10)]
mask = np.isin(np.arange(21), [0, 1, 10])
seeds = list(range(43, 50))
draws = np.random.default_rng(2026092803).integers(0, 10, size=(2000, 10))
cube_by = {}
metrics = {}
rows = []
individual = []
contrasts = []
for batch in ["main", "later"]:
    for rank, lam in cells:
        name = f"r{rank}_l{lam:g}"
        pack = []
        for seed in seeds:
            key = f"r{rank}_s{seed}_l{lam:g}"
            file = O / "evaluation" / batch / (key + ".npz")
            with np.load(file, allow_pickle=False) as z:
                c = z["cube"]
                assert c.shape == (21, 10) and np.isfinite(c).all()
                pack.append(c)
            s = sources[key]
            individual.append(
                {
                    "batch": batch,
                    "rank": rank,
                    "lambda": lam,
                    "seed": seed,
                    "seen_rmse": float(np.sqrt(c[mask].mean())),
                    "unseen_rmse": float(np.sqrt(c[~mask].mean())),
                    "source_mse": s["source_mse"],
                    "source_sensitivity": s["source_sensitivity"],
                    "budget_eligible": s["eligible"],
                    "best_epoch": s["best_epoch"],
                }
            )
        cube = np.stack(pack)
        cube_by[batch, name] = cube
        a = np.sqrt(cube[:, mask].mean((1, 2)))
        b = np.sqrt(cube[:, ~mask].mean((1, 2)))
        ss = [sources[f"r{rank}_s{s}_l{lam:g}"] for s in seeds]
        row = {
            "batch": batch,
            "rank": rank,
            "lambda": lam,
            "seen_rmse_mean": float(a.mean()),
            "seen_rmse_sd": float(a.std(ddof=1)),
            "unseen_rmse_mean": float(b.mean()),
            "unseen_rmse_sd": float(b.std(ddof=1)),
            "source_mse_mean": float(np.mean([s["source_mse"] for s in ss])),
            "source_sensitivity_mean": float(
                np.mean([s["source_sensitivity"] for s in ss])
            ),
            "budget_eligible_seeds": sum(bool(s["eligible"]) for s in ss),
        }
        metrics[batch, name] = row
        rows.append(row)
    for rank, lam in cells:
        name = f"r{rank}_l{lam:g}"
        a = cube_by[batch, name]
        for ctrl in ["r8_l0", "r8_l10"]:
            b = cube_by[batch, ctrl]
            au = np.sqrt(a[:, ~mask].mean((1, 2)))
            bu = np.sqrt(b[:, ~mask].mean((1, 2)))
            ak = np.sqrt(a[:, mask].mean((1, 2)))
            bk = np.sqrt(b[:, mask].mean((1, 2)))
            bs_a = np.sqrt(a[:, ~mask].mean(1)[:, draws].mean(2)).mean(0)
            bs_b = np.sqrt(b[:, ~mask].mean(1)[:, draws].mean(2)).mean(0)
            interval = np.quantile(100 * (1 - bs_a / bs_b), [0.025, 0.975])
            gain = 100 * (1 - au.mean() / bu.mean())
            # Alternate direct block indexing for the first 12 resamples.
            for j, rr in enumerate(draws[:12]):
                direct = 100 * (
                    1
                    - np.sqrt(a[:, ~mask][:, :, rr].mean((1, 2))).mean()
                    / np.sqrt(b[:, ~mask][:, :, rr].mean((1, 2))).mean()
                )
                assert abs(direct - 100 * (1 - bs_a[j] / bs_b[j])) < 1e-10
            contrasts.append(
                {
                    "batch": batch,
                    "rank": rank,
                    "lambda": lam,
                    "reference": ctrl,
                    "unseen_gain_pct": float(gain),
                    "seen_cost_pct": float(100 * (ak.mean() / bk.mean() - 1)),
                    "ci_low": float(interval[0]),
                    "ci_high": float(interval[1]),
                    "positive_seeds": int((au < bu).sum()),
                    "per_seed_gain_pct": (100 * (1 - au / bu)).tolist(),
                }
            )
            if ctrl == "r8_l0":
                metrics[batch, name].update(
                    {
                        "unseen_gain_vs_erm_pct": float(gain),
                        "seen_cost_vs_erm_pct": float(
                            100 * (ak.mean() / bk.mean() - 1)
                        ),
                    }
                )
reference = read(W / "review_validation_20260928/external_comparison_v1/summary.json")
for batch in ["main", "later"]:
    for key, method in [("r8_l0", "erm"), ("r8_l10", "pls")]:
        for group, field in [
            ("known", "seen_rmse_mean"),
            ("unseen", "unseen_rmse_mean"),
        ]:
            assert (
                abs(
                    metrics[batch, key][field]
                    - reference["batches"][batch]["metrics"][method][group]["mean"]
                )
                < 1e-10
            )
csvout("sensitivity_summary.csv", rows)
csvout("per_seed_results.csv", individual)
csvout(
    "paired_contrasts.csv",
    [{k: v for k, v in r.items() if k != "per_seed_gain_pct"} for r in contrasts],
)
save(
    "sensitivity_summary.json",
    {
        "rows": rows,
        "contrasts": contrasts,
        "interval_scope": "Run-block bootstrap conditional on fixed seven trained seeds and fault set; no multiple-comparison correction",
        "draw_seed": 2026092803,
        "draws": 2000,
    },
)
save(
    "verification.json",
    {
        "passed": True,
        "new_model_checkpoint_and_best_epoch_checks": len(checks),
        "original_main_table_reproduced": True,
        "all_112_error_cubes_shape_checked": True,
        "run_bootstrap_independently_checked_first12_each_contrast": True,
        "historical_files_hash_unchanged": True,
        "new_fit_count": len(new),
        "new_epochs": sum(r["epochs_run"] for r in new),
        "all_cells_reported": len(rows),
        "per_seed_rows": len(individual),
    },
)
lines = [
    "修回参数敏感性结果（全部预定配置）",
    "单位：源标准化标签尺度；均值±样本标准差，七seed。",
    "主表保持原r8/λ10；参数分析不替代源侧选择规则。",
    "",
]
for batch in ["main", "later"]:
    lines.append("主批221—230" if batch == "main" else "后批231—240")
    for row in [r for r in rows if r["batch"] == batch]:
        lines.append(
            f"r={row['rank']:2d}, λ={row['lambda']:5g}: 已见 {row['seen_rmse_mean']:.6f}±{row['seen_rmse_sd']:.6f}; 未见 {row['unseen_rmse_mean']:.6f}±{row['unseen_rmse_sd']:.6f}; 相对ERM收益 {row['unseen_gain_vs_erm_pct']:+.3f}%; 已见代价 {row['seen_cost_vs_erm_pct']:+.3f}%; 源预算可行 {row['budget_eligible_seeds']}/7"
        )
    lines.append("")
(O / "结果表.txt").write_text("\n".join(lines), encoding="utf-8")

# Diagnostic figure, not final journal pagination.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)
fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
for row, (xx, cc, label) in enumerate(
    [
        (
            [2, 4, 8, 16],
            [(r, 10) for r in [2, 4, 8, 16]],
            "PLS dimension (lambda = 10)",
        ),
        (
            [0, 0.1, 1, 10, 100],
            [(8, l) for l in [0, 0.1, 1, 10, 100]],
            "Lambda (PLS dimension = 8)",
        ),
    ]
):
    for col, (field, title) in enumerate(
        [
            ("unseen_rmse_mean", "Unseen-condition RMSE"),
            ("seen_rmse_mean", "Seen-condition RMSE"),
            ("unseen_gain_vs_erm_pct", "Unseen RMSE reduction vs ERM (%)"),
        ]
    ):
        ax = axes[row, col]
        for batch, color, marker in [
            ("main", "#167F74", "o"),
            ("later", "#B25B35", "s"),
        ]:
            yy = [metrics[batch, f"r{r}_l{l:g}"][field] for r, l in cc]
            ax.plot(
                range(len(xx)),
                yy,
                marker=marker,
                color=color,
                label="Runs 221–230" if batch == "main" else "Runs 231–240",
            )
        ax.set_xticks(range(len(xx)), [str(x) for x in xx])
        ax.set_xlabel(label)
        ax.set_title(title)
        ax.grid(alpha=0.2)
        if col == 2:
            ax.axhline(0, color="gray", lw=0.7)
axes[0, 0].legend()
for ext in ["png", "pdf", "svg"]:
    fig.savefig(O / f"sensitivity_overview.{ext}", dpi=240)
print("\n".join(lines))

"""Recompute paper aggregates from saved trajectory errors; NOT retraining."""

from pathlib import Path
import argparse, json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def replay(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    expected = json.loads(
        (ROOT / "results/external_summary.json").read_text(encoding="utf-8")
    )
    known = np.isin(np.arange(21), [0, 1, 10])
    report = {}
    checks = 0
    for batch in ["main", "later"]:
        rows = []
        values = {}
        boot = {}
        draws = np.random.default_rng(2026092803).integers(0, 10, (2000, 10))
        with np.load(ROOT / f"results/{batch}_mse.npz") as z:
            for method in z.files:
                c = z[method]
                assert c.shape == (7, 21, 10)
                values[method] = {}
                boot[method] = {}
                for group, mask in [("known", known), ("unseen", ~known)]:
                    # 每个训练种子先汇总 MSE 再开方，最后对种子求均值和 SD。
                    s = np.sqrt(c[:, mask].mean((1, 2)))
                    values[method][group] = {
                        "mean": float(s.mean()),
                        "sd": float(s.std(ddof=1)),
                    }
                    boot[method][group] = np.sqrt(
                        c[:, mask].mean(1)[:, draws].mean(2)
                    ).mean(0)
                    for key in ["mean", "sd"]:
                        np.testing.assert_allclose(
                            values[method][group][key],
                            expected["batches"][batch]["metrics"][method][group][key],
                            rtol=0,
                            atol=1e-12,
                        )
                        checks += 1
                rows.append(
                    [
                        method,
                        values[method]["known"]["mean"],
                        values[method]["known"]["sd"],
                        values[method]["unseen"]["mean"],
                        values[method]["unseen"]["sd"],
                    ]
                )
        contrasts = {}
        # 相同 Run 重采样用于两方法的配对比较；模型与工况集合保持固定。
        for b in ["erm", "gdro_tuned", "qr_sae", "pca", "global"]:
            gain = 100 * (
                1 - values["pls"]["unseen"]["mean"] / values[b]["unseen"]["mean"]
            )
            ci = np.quantile(
                100 * (1 - boot["pls"]["unseen"] / boot[b]["unseen"]), [0.025, 0.975]
            ).tolist()
            ref = expected["batches"][batch]["contrasts"]["pls_vs_" + b]
            np.testing.assert_allclose(
                [gain] + ci, [ref["gain_pct"]] + ref["ci95"], atol=1e-10, rtol=0
            )
            checks += 1
            contrasts[b] = {"gain_pct": gain, "ci95": ci}
        lines = ["method,known_mean,known_sd,unseen_mean,unseen_sd"] + [
            ",".join(map(str, r)) for r in rows
        ]
        (output / f"{batch}_table.csv").write_text("\n".join(lines), encoding="utf-8")
        report[batch] = {"metrics": values, "contrasts": contrasts}
    comp = json.loads(
        (ROOT / "results/composition_summary.json").read_text(encoding="utf-8")
    )["groups"]["all7"]["means"]
    common = ~np.isin(np.arange(21), [0, 1, 2, 10, 11])
    composition = []
    with np.load(ROOT / "results/composition_mse.npz") as z:
        for setting in ["S0", "S1", "S2"]:
            row = [setting]
            for m in ["erm", "pls", "pca"]:
                value = float(
                    np.mean(
                        [
                            np.sqrt(z[f"{setting}_{m}_{seed}"][common].mean())
                            for seed in range(43, 50)
                        ]
                    )
                )
                np.testing.assert_allclose(
                    value, comp[setting][m]["common16"], atol=1e-12, rtol=0
                )
                checks += 1
                row.append(value)
            composition.append(row)
    (output / "composition_table.csv").write_text(
        "setting,erm,pls,pca\n" + "\n".join(",".join(map(str, r)) for r in composition)
    )
    for filename, group_path, outfile in [
        ("selection_summary.json", ["groups", "all7"], "selection_table.csv"),
        (
            "pairing_summary.json",
            ["batches", "main", "groups", "all7"],
            "pairing_table.csv",
        ),
    ]:
        group = json.loads((ROOT / "results" / filename).read_text(encoding="utf-8"))
        for key in group_path:
            group = group[key]
        lines = ["method,known_mean,unseen_mean"]
        for method, metrics in group["metrics"].items():
            if outfile == "pairing_table.csv" and method not in [
                "pls",
                "q1",
                "q2",
                "q3",
            ]:
                continue
            vals = []
            for subset in ["known", "unseen"]:
                value = float(np.mean(metrics[subset]["per_seed"]))
                np.testing.assert_allclose(
                    value, metrics[subset]["mean"], atol=1e-12, rtol=0
                )
                checks += 1
                vals.append(value)
            lines.append(",".join(map(str, [method] + vals)))
        (output / outfile).write_text("\n".join(lines), encoding="utf-8")
    report["checks"] = checks
    report["passed"] = True
    report["scope"] = (
        "Saved-error aggregate replay; no model fitting or new target predictions."
    )
    (output / "replay.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"passed": True, "checks": checks, "output": str(output)}))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT / "output")
    a = p.parse_args()
    replay(a.output)

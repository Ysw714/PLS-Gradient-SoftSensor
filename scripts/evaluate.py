"""Score a source-selected model on RAW physical-unit trajectories."""

import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import model, infer

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--source-data", required=True)
    p.add_argument("--raw-target", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit("Output exists.")
    torch.set_num_threads(2)
    r = json.loads(a.selection.read_text())
    is_qr = r.get("family") == "qr"
    if is_qr:
        from src.external import QRModel, qr_infer

        m = QRModel()
        with np.load(a.selection.parent / "qr_input_scaler.npz") as z:
            qlo = z["low"]
            qspan = z["span"]
    else:
        m = model(r["seed"])
    m.load_state_dict(
        torch.load(
            a.selection.parent / r["selected"]["checkpoint"],
            weights_only=True,
            map_location="cpu",
        )
    )
    with np.load(a.source_data) as z:
        sc = {
            k: z[k]
            for k in [
                "x_mean",
                "x_scale",
                "y_mean",
                "y_scale",
                "x_low",
                "x_range",
                "y_low",
                "y_range",
            ]
        }
    # 输入必须是原始物理尺度轨迹，不能直接传入已标准化缓存。
    with np.load(a.raw_target) as z:
        raw = z["x"]
        truth = z["y"]
        fault = z["fault"]
        runs = z["run"]
    errors = []
    for x, y in zip(raw, truth):
        xs = ((x - sc["x_mean"]) / sc["x_scale"]).astype("float32")
        w = (
            np.lib.stride_tricks.sliding_window_view(xs, 32, axis=0)
            .transpose(0, 2, 1)
            .copy()
        )
        normalized = (w - sc["x_low"]) / sc["x_range"]
        if is_qr:
            prediction = qr_infer(
                m, torch.tensor((normalized[:, -7:].reshape(len(w), 231) - qlo) / qspan)
            )
        else:
            prediction = infer(m, torch.tensor(normalized))
        # 撤销正常源范围缩放，输出误差仍处于源标准化的标签尺度。
        pred = prediction * sc["y_range"] + sc["y_low"]
        actual = ((y - sc["y_mean"]) / sc["y_scale"]).astype("float32")[31:]
        errors.append(float(np.mean((pred.astype(float) - actual.astype(float)) ** 2)))
    e = np.array(errors)
    known = np.isin(fault, [0, 1, 10])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.output, trajectory_mse=e, fault=fault, run=runs)
    print(
        json.dumps(
            {
                "units": "source-standardized target",
                "known_rmse": float(np.sqrt(e[known].mean())),
                "unseen_rmse": float(np.sqrt(e[~known].mean())),
            },
            indent=2,
        )
    )

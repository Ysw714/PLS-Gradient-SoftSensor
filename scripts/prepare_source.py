"""Construct primary source data from public TEP Training.RData files."""

import argparse, json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from threadpoolctl import threadpool_limits


def prepare(raw_x, raw_y, fault, run, output):
    # 缩放统计量只来自源工况 0/1/10 的训练 Runs 1—25。
    fit = np.isin(fault, [0, 1, 10]) & (run <= 25)
    sx = StandardScaler().fit(raw_x[fit].reshape(-1, 33))
    sy = StandardScaler().fit(raw_y[fit].reshape(-1, 1))
    xs = sx.transform(raw_x.reshape(-1, 33)).reshape(raw_x.shape).astype("float32")
    ys = sy.transform(raw_y.reshape(-1, 1)).reshape(raw_y.shape).astype("float32")
    # 依次执行源训练集标准化和正常源工况范围缩放，与历史流程一致。
    normal = fit & (fault == 0)
    low = xs[normal].min((0, 1))
    span = np.ptp(xs[normal], axis=(0, 1))
    yl = ys[normal, 31:].min()
    yr = np.ptp(ys[normal, 31:])
    assert np.all(span > 0) and yr > 0
    pack = {}
    for split, mask in [
        ("train", fit),
        ("val", np.isin(fault, [0, 1, 10]) & (run >= 26) & (run <= 32)),
    ]:
        ids = sorted(np.flatnonzero(mask), key=lambda i: (int(fault[i]), int(run[i])))
        xx = []
        yy = []
        gg = []
        rr = []
        for i in ids:
            win = (
                np.lib.stride_tricks.sliding_window_view(xs[i], 32, axis=0)
                .transpose(0, 2, 1)
                .copy()
            )
            xx.append((win - low) / span)
            yy.append((ys[i, 31:] - yl) / yr)
            gg.append(np.full(len(win), [0, 1, 10].index(int(fault[i]))))
            rr.append(np.full(len(win), run[i]))
        for k, v in [("x", xx), ("y", yy), ("group", gg), ("run", rr)]:
            pack[split + "_" + k] = np.concatenate(v)
    # 方向估计使用最后 7 步；PLS 秩仅按源验证误差选择。
    x = pack["train_x"][:, -7:].reshape(-1, 231).astype(float)
    v = pack["val_x"][:, -7:].reshape(-1, 231).astype(float)
    scores = []
    models = []
    with threadpool_limits(limits=2):
        for r in [1, 2, 4, 8]:
            m = PLSRegression(n_components=r, scale=False, max_iter=500, tol=1e-8).fit(
                x, pack["train_y"].astype(float)
            )
            scores.append(float(np.mean((m.predict(v).ravel() - pack["val_y"]) ** 2)))
            models.append(m)
        winner = int(np.argmin(scores))
        rank = [1, 2, 4, 8][winner]
        pack["pls"] = np.linalg.qr(models[winner].x_rotations_)[0][:, :rank].astype(
            "float32"
        )
        # PCA 使用与选中 PLS 相同的秩，便于直接比较约束方向。
        c = x - x.mean(0)
        _, e = np.linalg.eigh(c.T @ c / (len(x) - 1))
        pack["pca"] = e[:, -rank:].astype("float32")
    pack.update(
        x_mean=sx.mean_,
        x_scale=sx.scale_,
        y_mean=sy.mean_,
        y_scale=sy.scale_,
        x_low=low,
        x_range=span,
        y_low=yl,
        y_range=yr,
    )
    assert pack["train_x"].shape == (35175, 32, 33) and pack["val_x"].shape == (
        9849,
        32,
        33,
    )
    np.savez_compressed(output, **pack)
    Path(str(output) + ".json").write_text(
        json.dumps(
            {"rank": rank, "rank_validation_mse": scores, "source_only": True}, indent=2
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rdata-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit("Output already exists; choose a new name.")
    import pyreadr

    xx = []
    yy = []
    ff = []
    rr = []
    columns = [f"xmeas_{i}" for i in range(1, 23)] + [f"xmv_{i}" for i in range(1, 12)]
    for suffix, key in [
        ("FaultFree", "fault_free_training"),
        ("Faulty", "faulty_training"),
    ]:
        frame = pyreadr.read_r(str(a.rdata_dir / f"TEP_{suffix}_Training.RData"))[key]
        frame = frame[frame.faultNumber.isin([0, 1, 10]) & (frame.simulationRun <= 32)]
        for (f, r), g in frame.groupby(["faultNumber", "simulationRun"], sort=True):
            g = g.sort_values("sample")
            assert np.array_equal(g["sample"], np.arange(1, 501))
            xx.append(g[columns].to_numpy(float))
            yy.append(g["xmeas_35"].to_numpy(float))
            ff.append(int(f))
            rr.append(int(r))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    prepare(np.array(xx), np.array(yy), np.array(ff), np.array(rr), a.output)

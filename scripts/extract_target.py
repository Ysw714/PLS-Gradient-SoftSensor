"""Extract the two specified TEP evaluation batches in raw physical units."""

import argparse
from pathlib import Path
import numpy as np

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rdata-dir", type=Path, required=True)
    p.add_argument("--batch", choices=["main", "later"], required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit("Output already exists.")
    import pyreadr

    # 两批数据均已用于论文分析；这里只提取预先规定的 Run 范围。
    lo = 221 if a.batch == "main" else 231
    cols = [f"xmeas_{i}" for i in range(1, 23)] + [f"xmv_{i}" for i in range(1, 12)]
    records = []
    for suffix, key in [
        ("FaultFree", "fault_free_testing"),
        ("Faulty", "faulty_testing"),
    ]:
        frame = pyreadr.read_r(str(a.rdata_dir / f"TEP_{suffix}_Testing.RData"))[key]
        frame = frame[
            frame.simulationRun.between(lo, lo + 9) & frame.faultNumber.between(0, 20)
        ]
        for (f, r), g in frame.groupby(["faultNumber", "simulationRun"], sort=True):
            g = g.sort_values("sample")
            assert np.array_equal(g["sample"], np.arange(1, 961))
            records.append(
                (int(f), int(r), g[cols].to_numpy(float), g["xmeas_35"].to_numpy(float))
            )
    records.sort(key=lambda v: (v[0], v[1]))
    assert len(records) == 210
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.output,
        x=np.stack([v[2] for v in records]),
        y=np.stack([v[3] for v in records]),
        fault=np.array([v[0] for v in records]),
        run=np.array([v[1] for v in records]),
    )

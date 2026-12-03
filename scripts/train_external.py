import argparse, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import external as e

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=range(43, 50), required=True)
    p.add_argument("--family", choices=["qr", "gdro"], required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    e.O = a.output
    e.SOURCE = a.data
    e.START = time.time()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if a.family == "qr":
        x, *_ = e.load_source()
        flat = x[:, -7:].reshape(len(x), 231).numpy()
        low = flat.min(0)
        span = flat.max(0) - low
        span[span == 0] = 1
        np.savez_compressed(a.output / "qr_input_scaler.npz", low=low, span=span)
        e.train_qr(a.seed)
    else:
        e.train_gdro(a.seed)
    records = e.read(a.output / f"{a.family}_completed_{a.seed}.json")["records"]
    valid = [r for r in records if r.get("status") != "failed"]
    assert valid
    chosen = min(valid, key=lambda r: r["source_mse"])
    e.save(
        a.output / "selection.json",
        {
            "seed": a.seed,
            "family": a.family,
            "selected": {"checkpoint": chosen["key"] + "/mean.pt"},
            "source_mse": chosen["source_mse"],
            "target_data_used": False,
        },
    )

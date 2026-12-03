import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import train_candidates

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Explicitly train a new candidate grid. Never used by verification."
    )
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, choices=range(43, 50), required=True)
    p.add_argument("--kind", choices=["pls", "pca", "global"], default="pls")
    a = p.parse_args()
    train_candidates(a.data, a.output, a.seed, a.kind)

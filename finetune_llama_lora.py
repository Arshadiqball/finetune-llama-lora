"""Check a LoRA fine-tune configuration."""
from __future__ import annotations
from pathlib import PurePosixPath

def config(rank: int, alpha: int, dataset: str, learning_rate: float) -> dict:
    path = dataset.strip()
    if rank not in {4, 8, 16} or alpha < rank:
        raise ValueError("rank must be 4, 8, or 16 and alpha must cover it")
    if not path or path.startswith("/") or ".." in PurePosixPath(path).parts:
        raise ValueError("relative dataset path required")
    if not 0 < learning_rate <= 0.001:
        raise ValueError("learning rate must be in (0, 0.001]")
    return {"rank": rank, "alpha": alpha, "dataset": path, "learning_rate": learning_rate}

def main() -> None:
    print(config(8, 16, "data/train.jsonl", 0.0002))

if __name__ == "__main__":
    main()

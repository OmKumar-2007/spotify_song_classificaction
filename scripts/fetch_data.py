"""Fetch the dataset into data/raw/dataset.csv.

Tries the Hugging Face Hub first (identical to `load_dataset` in the
notebooks); if the Hub is unreachable/rate-limited, falls back to the
original Kaggle source of the same file via kagglehub (no credentials
needed for public datasets).
"""
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

# keep every cache inside the project folder
os.environ.setdefault("KAGGLEHUB_CACHE", str(PROJECT / ".kagglehub_cache"))
os.environ.setdefault("HF_HOME", str(PROJECT / ".hf_cache"))

from src import settings  # noqa: E402


def main() -> None:
    out = settings.LOCAL_RAW_CSV
    if out.exists():
        print(f"already present: {out}")
        return

    # 1) Hugging Face Hub (the canonical route used in the notebooks)
    try:
        from datasets import load_dataset

        ds = load_dataset(settings.DATASET_NAME)
        df = ds["train"].to_pandas()
        df.to_csv(out, index=False)
        print(f"downloaded from Hugging Face -> {out} {df.shape}")
        return
    except Exception as exc:  # noqa: BLE001
        print(f"Hugging Face failed ({type(exc).__name__}); falling back to Kaggle...")

    # 2) Kaggle fallback (same author, same dataset.csv)
    import kagglehub
    import pandas as pd

    path = kagglehub.dataset_download("maharshipandya/-spotify-tracks-dataset")
    csv = next(Path(path).rglob("*.csv"))
    df = pd.read_csv(csv)
    df.to_csv(out, index=False)
    print(f"downloaded from Kaggle -> {out} {df.shape}")


if __name__ == "__main__":
    main()

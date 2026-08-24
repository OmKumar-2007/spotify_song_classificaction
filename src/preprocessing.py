"""Data loading, schema inspection, cleaning and feature selection.

This module owns the reproducible X_raw -> cleaning -> feature selection ->
StandardScaler -> X_scaled pipeline described in the project README.

Design decisions (all evidenced in notebooks/01_eda.ipynb):
    * identifiers / text metadata never enter the feature matrix
    * ``track_genre`` is treated as *hidden* reference information and is
      used exclusively for post-hoc evaluation (never for clustering)
    * ``popularity`` is an engagement metric, not an intrinsic audio
      characteristic -> excluded from clustering, analysed afterwards
    * ``key`` / ``mode`` / ``time_signature`` / ``explicit`` are categorical
      musical attributes -> excluded from the primary Euclidean clustering
      (treated as ordinal/binary categories, not perceptual continua)
    * ``duration_ms`` is structural (song length), heavily right-skewed and
      unrelated to timbre -> excluded from the primary experiment
    * the 9 continuous perceptual audio features form X_raw
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src import settings


# --------------------------------------------------------------------------- load
def load_raw_data(local_csv: Optional[str] = None) -> pd.DataFrame:
    """Load the Spotify Tracks dataset.

    Order of preference:
        1. an explicit ``local_csv`` path (offline runs / cached copy)
        2. ``data/raw/dataset.csv`` inside the project (see scripts/fetch_data.py)
        3. the Hugging Face Hub via ``datasets.load_dataset`` (Colab default)
    """
    local = local_csv or str(settings.LOCAL_RAW_CSV)
    try:
        return pd.read_csv(local)
    except FileNotFoundError:
        pass

    from datasets import load_dataset  # deferred: only needed when offline copy is absent

    ds = load_dataset(settings.DATASET_NAME)
    df = ds["train"].to_pandas()
    settings.DATA_RAW.mkdir(parents=True, exist_ok=True)
    df.to_csv(settings.LOCAL_RAW_CSV, index=False)  # cache for reproducible reruns
    return df


# ----------------------------------------------------------------------- inspect
@dataclass
class DatasetReport:
    """Structured summary of the raw dataset (populated by ``inspect_dataframe``)."""

    shape: Tuple[int, int] = (0, 0)
    n_missing_total: int = 0
    missing_by_column: Dict[str, int] = field(default_factory=dict)
    n_duplicate_rows: int = 0
    n_duplicate_track_ids: int = 0
    n_unique_track_ids: int = 0
    nunique: Dict[str, int] = field(default_factory=dict)
    dtypes: Dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> Dict:
        return {
            "shape": list(self.shape),
            "n_missing_total": self.n_missing_total,
            "missing_by_column": self.missing_by_column,
            "n_duplicate_rows": self.n_duplicate_rows,
            "n_duplicate_track_ids": self.n_duplicate_track_ids,
            "n_unique_track_ids": self.n_unique_track_ids,
            "nunique": self.nunique,
            "dtypes": self.dtypes,
        }


def inspect_dataframe(df: pd.DataFrame) -> DatasetReport:
    """Compute the dataset-level facts without mutating anything."""
    rep = DatasetReport()
    rep.shape = df.shape
    miss = df.isna().sum()
    rep.missing_by_column = {k: int(v) for k, v in miss[miss > 0].items()}
    rep.n_missing_total = int(df.isna().any(axis=1).sum())
    rep.n_duplicate_rows = int(df.duplicated().sum())
    if "track_id" in df.columns:
        rep.n_duplicate_track_ids = int(df["track_id"].duplicated().sum())
        rep.n_unique_track_ids = int(df["track_id"].nunique())
    rep.nunique = {c: int(df[c].nunique()) for c in df.columns}
    rep.dtypes = {c: str(t) for c, t in df.dtypes.items()}
    return rep


def derive_column_roles(df: pd.DataFrame) -> pd.DataFrame:
    """Classify every actual column into an analytical role using schema rules.

    The classification is derived from the observed dataframe (dtype, unique
    count, value ranges) - nothing is assumed in advance. It produces the
    USE / POST-HOC / EXCLUDE policy table shown in the EDA notebook.
    """
    n = len(df)
    rows = []
    for col in df.columns:
        s = df[col]
        nuniq = s.nunique()
        dtype = str(s.dtype)

        if re.match(r"^Unnamed", col):
            role = "index artifact"
            use = "DO NOT USE"
            reason = "Row counter leaked into the CSV; carries zero information."
        elif col == "track_id":
            role = "identifier"
            use = "DO NOT USE"
            reason = "Unique Spotify id; used for de-duplication only."
        elif col in settings.METADATA_COLS:
            role = "metadata (text)"
            use = "DO NOT USE"
            reason = "Free text; cannot be a numeric clustering feature (kept for reporting)."
        elif "genre" in col.lower():
            role = "reference label (hidden)"
            use = "USE ONLY FOR POST-HOC ANALYSIS"
            reason = "Curated category label; hidden during clustering to keep the task unsupervised."
        elif col == "popularity":
            role = "engagement metric"
            use = "USE ONLY FOR POST-HOC ANALYSIS"
            reason = "Measures streams/recency, not how a song sounds."
        elif col == "duration_ms":
            role = "structural attribute"
            use = "DO NOT USE (primary run)"
            reason = "Song length is not a timbral quality and is extremely skewed; see sensitivity notes."
        elif col in settings.CATEGORICAL_AUDIO_COLS:
            role = "categorical musical attribute"
            use = "DO NOT USE (primary run)"
            reason = "Discrete categories (pitch class, major/minor, meter, explicit flag); Euclidean geometry is not meaningful."
        elif col in settings.CLUSTERING_FEATURES:
            role = "numerical audio feature"
            use = "USE"
            reason = "Continuous perceptual audio characteristic; core of the feature matrix."
        elif pd.api.types.is_numeric_dtype(s):
            role = "other numeric"
            use = "DO NOT USE"
            reason = "Not identified as a perceptual audio feature by the schema inspection."
        else:
            role = "other"
            use = "DO NOT USE"
            reason = "Unclassified column; excluded for safety."
        rows.append(
            {"column": col, "dtype": dtype, "n_unique": nuniq, "role": role,
             "decision": use, "reason": reason, "example": str(s.iloc[0])[:38]}
        )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------- clean
@dataclass
class CleaningReport:
    """Audit trail of every mutation performed by ``clean_dataframe``."""

    n_rows_in: int = 0
    dropped_artifact_cols: List[str] = field(default_factory=list)
    rows_dropped_missing: int = 0
    rows_dropped_duplicate_id: int = 0
    rows_dropped_bad_duration: int = 0
    rows_dropped_bad_tempo: int = 0
    rows_dropped_out_of_range: int = 0
    n_rows_out: int = 0
    n_unique_track_ids_out: int = 0
    loudness_positive_kept: int = 0

    def as_dict(self) -> Dict:
        return self.__dict__.copy()


def clean_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningReport]:
    """Return a cleaned copy of the dataset plus a full audit report.

    Policy (each step is justified in the EDA notebook):
        1. drop ``Unnamed: *`` index-artifact columns
        2. drop rows missing critical metadata/audio values (exactly 1 row)
        3. de-duplicate on ``track_id`` (the same song appears once per genre;
           duplicates would double-count songs in distance computations).
           The first occurrence is kept and this choice is flagged as a
           limitation for the post-hoc genre analysis.
        4. drop structurally impossible values: ``duration_ms <= 0`` and
           ``tempo <= 0`` (real data errors - a song cannot be 0 ms long or
           have 0 BPM).
        5. verify the bounded [0,1] audio features contain no out-of-range
           values; drop any that do (count is reported).
        6. keep extreme-but-legitimate values (very long tracks, near-silent
           loudness) - see the outlier discussion; we do NOT blindly trim.
    """
    rep = CleaningReport(n_rows_in=len(df))
    df = df.copy()

    artifact_cols = [c for c in df.columns if re.match(r"^Unnamed", c)]
    df = df.drop(columns=artifact_cols)
    rep.dropped_artifact_cols = artifact_cols

    critical = [c for c in settings.CRITICAL_COLS if c in df.columns]
    before = len(df)
    df = df.dropna(subset=critical)
    rep.rows_dropped_missing = before - len(df)

    if "track_id" in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset="track_id", keep="first")
        rep.rows_dropped_duplicate_id = before - len(df)

    if "duration_ms" in df.columns:
        bad = df["duration_ms"] <= 0
        rep.rows_dropped_bad_duration = int(bad.sum())
        df = df.loc[~bad]

    if "tempo" in df.columns:
        bad = df["tempo"] <= 0
        rep.rows_dropped_bad_tempo = int(bad.sum())
        df = df.loc[~bad]

    bounded = [f for f in settings.CLUSTERING_FEATURES
               if f not in ("loudness", "tempo")]
    bad_rows = pd.Series(False, index=df.index)
    for f in bounded:
        if f in df.columns:
            bad_rows |= ~df[f].between(0, 1)
    rep.rows_dropped_out_of_range = int(bad_rows.sum())
    df = df.loc[~bad_rows]

    if "loudness" in df.columns:
        rep.loudness_positive_kept = int((df["loudness"] > 0).sum())

    df = df.reset_index(drop=True)
    rep.n_rows_out = len(df)
    rep.n_unique_track_ids_out = int(df["track_id"].nunique()) if "track_id" in df.columns else len(df)
    return df, rep


def outlier_summary(df: pd.DataFrame, features: Optional[List[str]] = None) -> pd.DataFrame:
    """IQR-based outlier census used to *discuss* extremes (not to remove them).

    A value is flagged when it lies beyond Q1 - 1.5*IQR or Q3 + 1.5*IQR.
    Skewness is included because it predicts which features dominate
    Euclidean distances even after standardisation.
    """
    features = features or settings.CLUSTERING_FEATURES
    rows = []
    for f in features:
        s = df[f].astype(float)
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s < lo) | (s > hi)).sum())
        rows.append({
            "feature": f,
            "min": s.min(), "q1": q1, "median": s.median(), "q3": q3,
            "max": s.max(), "iqr_lower_fence": lo, "iqr_upper_fence": hi,
            "n_outliers_iqr": n_out, "pct_outliers_iqr": 100 * n_out / len(s),
            "skew": float(s.skew()),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------- feature matrix
def build_feature_matrix(
    df: pd.DataFrame, features: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, np.ndarray, StandardScaler, List[str]]:
    """Select the clustering features and standardise them.

    Returns
    -------
    X_raw : pd.DataFrame   unscaled feature matrix (for interpretability)
    X_scaled : np.ndarray  z-scored matrix that enters PCA / clustering
    scaler : StandardScaler fitted object (reused by the app & recommender)
    features : list of feature names actually used
    """
    features = list(features or settings.CLUSTERING_FEATURES)
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(
            f"Feature columns missing from dataframe: {missing}. "
            f"Available columns: {list(df.columns)}"
        )
    X_raw = df[features].astype(float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    return X_raw, X_scaled, scaler, features


def descriptive_stats(df: pd.DataFrame, features: Optional[List[str]] = None) -> pd.DataFrame:
    """Univariate statistics table (mean/median/std/min/max/skew) for the EDA."""
    features = features or settings.CLUSTERING_FEATURES + ["duration_ms", "popularity"]
    cols = [c for c in features if c in df.columns]
    stats = df[cols].describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
    stats["skew"] = df[cols].skew()
    return stats.round(4)

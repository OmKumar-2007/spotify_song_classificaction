"""Central, reproducible project settings.

Every stochastic step in the project (train/test-free sampling, K-Means init,
t-SNE, silhouette subsampling) draws its randomness through SEED so that the
whole pipeline is deterministic given the same dataset and library versions.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- reproducibility
SEED = 42

# ---------------------------------------------------------------- dataset
DATASET_NAME = "maharshipandya/spotify-tracks-dataset"  # Hugging Face id
LOCAL_RAW_CSV = Path(__file__).resolve().parents[1] / "data" / "raw" / "dataset.csv"

# ---------------------------------------------------------------- feature policy
# Decided AFTER inspecting the actual schema (see notebooks/01_eda.ipynb).
# The 9 continuous perceptual audio features Spotify exposes for every track.
# All are ratio-scaled and physically meaningful dimensions of "sound".
CLUSTERING_FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]

# Column roles discovered from the actual schema.
ID_COLS = ["track_id"]                                   # unique song identifier
METADATA_COLS = ["artists", "album_name", "track_name"]  # descriptive text
CATEGORICAL_AUDIO_COLS = ["key", "mode", "time_signature", "explicit"]
REFERENCE_LABEL_COL = "track_genre"   # hidden information -> post-hoc only
SECONDARY_COL = "popularity"          # engagement metric -> secondary analysis
STRUCTURAL_COL = "duration_ms"        # length, not timbre -> post-hoc only

# Columns that must be free of missing values after cleaning.
CRITICAL_COLS = (
    ID_COLS + METADATA_COLS + [REFERENCE_LABEL_COL] + CLUSTERING_FEATURES
)

# ---------------------------------------------------------------- model choices
# FINAL_K is the number of K-Means clusters chosen from the K-search evidence
# in notebooks/03_clustering.ipynb (silhouette + elbow + interpretability).
# Evidence (reports/metrics.json): silhouette is globally maximal at K=2
# (0.256) but that is the trivial loud-vs-acoustic split; among interpretable
# K >= 4 the silhouette has a local maximum at K=7 (0.197), the inertia
# elbow lands at K=7 (marginal gain drops 37.5k -> 21.1k after K=7), and the
# PCA-space search agrees (0.213 at K=7). FINAL_K = 7.
FINAL_K = 7

K_SEARCH_RANGE = range(2, 11)          # K = 2 ... 10
SILHOUETTE_SAMPLE = 10_000             # fixed subsample for silhouette scores
DBSCAN_SWEEP_SAMPLE = 20_000           # subsample for the eps/min_samples sweep
AGGLO_SAMPLE = 15_000                  # subsample for Agglomerative clustering
DENDRO_SAMPLE = 2_000                  # subsample for the dendrogram
TSNE_SAMPLE = 5_000                    # subsample for t-SNE visualisation
TSNE_PERPLEXITY = 40
PCA_VARIANCE_THRESHOLD = 0.90          # components needed for >=90% variance

# ---------------------------------------------------------------- cluster palette
# One stable colour per cluster id across every figure and the dashboard.
CLUSTER_PALETTE = {
    0: "#4c78a8",  # blue
    1: "#f58518",  # orange
    2: "#54a24b",  # green
    3: "#e45756",  # red
    4: "#72b7b2",  # teal
    5: "#b279a2",  # purple
    6: "#9d755d",  # brown
    7: "#ff9da6",  # pink
    8: "#79706e",  # grey
    9: "#d67195",  # magenta
}

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

for _d in (DATA_RAW, DATA_PROCESSED, MODELS_DIR, REPORTS_DIR, FIGURES_DIR, TABLES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

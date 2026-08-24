"""Clustering algorithms, model selection and post-hoc evaluation.

Contains:
    * K-Means K-search with inertia + silhouette on a FIXED subsample
    * DBSCAN with a k-distance based eps investigation and a parameter sweep
    * Agglomerative clustering (Ward) on a subsample
    * cluster profiling / z-profiling / distinctive-feature ranking
    * post-hoc validation against the hidden genre labels (ARI, NMI, purity)
    * per-cluster popularity analysis
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_samples, silhouette_score
from sklearn.neighbors import NearestNeighbors

from src import settings


def fixed_sample(n_rows: int, size: int, seed: int = settings.SEED) -> np.ndarray:
    """Reproducible row indices for silhouette / expensive computations."""
    rng = np.random.default_rng(seed)
    size = min(size, n_rows)
    return np.sort(rng.choice(n_rows, size=size, replace=False))


# ------------------------------------------------------------------ K-Means
def run_kmeans_search(
    X: np.ndarray,
    k_range: Optional[range] = None,
    silhouette_sample_size: int = settings.SILHOUETTE_SAMPLE,
    seed: int = settings.SEED,
) -> Tuple[pd.DataFrame, Dict[int, KMeans], np.ndarray]:
    """Fit K-Means for every K in ``k_range`` on the FULL matrix.

    Silhouette is computed on a fixed random subsample (identical rows for
    every K) because the exact O(n^2) computation on ~90k songs is neither
    tractable nor necessary for model comparison. Inertia comes from the
    full fit.
    """
    k_range = k_range or settings.K_SEARCH_RANGE
    idx = fixed_sample(len(X), silhouette_sample_size, seed)
    rows, models = [], {}
    for k in k_range:
        t0 = time.perf_counter()
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed)
        km.fit(X)
        fit_s = time.perf_counter() - t0
        sil = float(silhouette_score(X[idx], km.labels_[idx], random_state=seed))
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil,
                     "n_iter": km.n_iter_, "fit_seconds": round(fit_s, 2)})
        models[k] = km
        print(f"  K={k:>2}  inertia={km.inertia_:>12,.0f}  silhouette={sil:.4f}  ({fit_s:.1f}s)")
    return pd.DataFrame(rows).set_index("k"), models, idx


def fit_final_kmeans(X: np.ndarray, k: int = settings.FINAL_K, seed: int = settings.SEED) -> KMeans:
    return KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed).fit(X)


def per_cluster_silhouette(
    X: np.ndarray, labels: np.ndarray, sample_size: int = settings.SILHOUETTE_SAMPLE,
    seed: int = settings.SEED,
) -> pd.DataFrame:
    """Mean silhouette per cluster on a fixed subsample (cluster-quality table)."""
    idx = fixed_sample(len(X), sample_size, seed)
    s = silhouette_samples(X[idx], labels[idx])
    return (pd.DataFrame({"cluster": labels[idx], "silhouette": s})
            .groupby("cluster")["silhouette"]
            .agg(["mean", "count"])
            .round(4))


# ------------------------------------------------------------------ DBSCAN
def k_distance_curve(X: np.ndarray, min_samples: int = 10) -> np.ndarray:
    """Sorted k-th nearest-neighbour distances for choosing ``eps``.

    The knee of this curve marks the density scale where points stop having
    close neighbours; eps slightly above the knee is the classic heuristic.
    """
    nn = NearestNeighbors(n_neighbors=min_samples).fit(X)
    dists, _ = nn.kneighbors(X)
    return np.sort(dists[:, -1])


def dbscan_sweep(
    X: np.ndarray,
    eps_grid: List[float],
    min_samples_grid: List[int],
    seed: int = settings.SEED,
    silhouette_cap: int = 5_000,
) -> pd.DataFrame:
    """Fit DBSCAN for every (eps, min_samples) combination on a subsample.

    Silhouette is computed on at most ``silhouette_cap`` non-noise points
    (fixed subsample) so the sweep stays tractable; cluster/noise statistics
    always use the full input.
    """
    rows = []
    for eps in eps_grid:
        for ms in min_samples_grid:
            labels = DBSCAN(eps=eps, min_samples=ms, n_jobs=-1).fit_predict(X)
            noise = int((labels == -1).sum())
            n_cl = int(len(set(labels) - {-1}))
            sil = np.nan
            if n_cl >= 2 and noise < len(labels):
                idx_ok = np.where(labels != -1)[0]
                if len(idx_ok) > n_cl:
                    sil_idx = fixed_sample(len(idx_ok), min(silhouette_cap, len(idx_ok)), seed)
                    use = idx_ok[sil_idx]
                    sil = float(silhouette_score(X[use], labels[use], random_state=seed))
                    if not np.isfinite(sil):
                        sil = np.nan
            rows.append({
                "eps": eps, "min_samples": ms, "n_clusters": n_cl,
                "noise_pct": round(100 * noise / len(labels), 2),
                "largest_cluster_pct": round(100 * pd.Series(labels[labels >= 0]).value_counts(normalize=True).iloc[0], 2)
                if n_cl >= 1 else np.nan,
                "silhouette_no_noise": sil,
            })
            print(f"  eps={eps:>4}  min_samples={ms:>2}  clusters={n_cl:>4}  noise={rows[-1]['noise_pct']:>6}%  "
                  f"largest={rows[-1]['largest_cluster_pct']}%  sil={sil}")
    return pd.DataFrame(rows)


def fit_dbscan(X: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    return DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(X)


def dbscan_summary(labels: np.ndarray) -> Dict:
    counts = pd.Series(labels).value_counts()
    noise = int((labels == -1).sum())
    return {
        "n_clusters": int(len(counts) - (1 if -1 in counts.index else 0)),
        "noise_count": noise,
        "noise_pct": round(100 * noise / len(labels), 2),
        "largest_cluster_pct": round(100 * counts.iloc[0] / len(labels), 2),
        "cluster_sizes": {int(k): int(v) for k, v in counts.items() if k != -1},
    }


# -------------------------------------------------------------- Agglomerative
def fit_agglomerative(X: np.ndarray, k: int, linkage: str = "ward") -> np.ndarray:
    """Ward agglomerative clustering (O(n^2) memory/time -> subsample usage)."""
    return AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(X)


# ------------------------------------------------------------------ profiling
def cluster_profiles(
    df: pd.DataFrame, labels_col: str = "cluster", features: Optional[List[str]] = None
) -> pd.DataFrame:
    """Per-cluster means in ORIGINAL units + size/share (human-readable table)."""
    features = features or settings.CLUSTERING_FEATURES
    prof = df.groupby(labels_col)[features].mean()
    prof.insert(0, "n_songs", df.groupby(labels_col).size())
    prof["share_pct"] = 100 * prof["n_songs"] / len(df)
    return prof.round(4)


def cluster_zprofiles(
    df: pd.DataFrame, labels_col: str = "cluster", features: Optional[List[str]] = None
) -> pd.DataFrame:
    """Cluster means expressed in GLOBAL standard deviations.

    z = (cluster mean - dataset mean) / dataset std per feature. |z| > ~0.5
    marks a genuinely distinctive trait, which is how the cluster names in
    the README were derived (no interpretation was invented).
    """
    features = features or settings.CLUSTERING_FEATURES
    means = df.groupby(labels_col)[features].mean()
    return (means - df[features].mean()) / df[features].std()


def distinctive_features(zprof: pd.DataFrame, top: int = 3) -> pd.DataFrame:
    """Rank each cluster's most distinctive features by |z| (objective naming support)."""
    rows = []
    for cluster, row in zprof.iterrows():
        ranked = row.reindex(row.abs().sort_values(ascending=False).index)
        rows.append({
            "cluster": cluster,
            "most_distinctive": ", ".join(
                f"{feat} ({val:+.2f}σ)" for feat, val in ranked.head(top).items()
            ),
        })
    return pd.DataFrame(rows).set_index("cluster")


def representative_songs(
    df: pd.DataFrame,
    X_scaled: np.ndarray,
    labels: np.ndarray,
    k: Optional[int] = None,
    n_centroid: int = 5,
) -> pd.DataFrame:
    """Songs closest to each centroid + the most popular songs per cluster."""
    k = k or int(labels.max()) + 1
    out = []
    for c in range(k):
        mask = labels == c
        rows_c = np.where(mask)[0]
        centroid = X_scaled[mask].mean(axis=0)
        d = np.linalg.norm(X_scaled[rows_c] - centroid, axis=1)
        core_idx = rows_c[np.argsort(d)[:n_centroid]]
        sub = df.iloc[core_idx][["track_name", "artists", "track_genre"]].copy()
        sub["distance_to_centroid"] = np.round(d[np.argsort(d)[:n_centroid]], 3)
        sub["cluster"] = c
        sub["type"] = "centroid-typical"
        out.append(sub)
        pop_idx = df.iloc[rows_c].sort_values("popularity", ascending=False).head(n_centroid).index
        sub2 = df.loc[pop_idx][["track_name", "artists", "track_genre"]].copy()
        sub2["distance_to_centroid"] = np.nan
        sub2["cluster"] = c
        sub2["type"] = "most-popular"
        out.append(sub2)
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------- post-hoc validation
def posthoc_vs_genre(labels: np.ndarray, genres: pd.Series) -> Dict[str, float]:
    """ARI / NMI / weighted purity between clusters and the HIDDEN genre labels.

    These metrics are computed ONLY after clustering as an external sanity
    check; the algorithms never saw ``track_genre``.
    """
    ari = float(adjusted_rand_score(genres, labels))
    nmi = float(normalized_mutual_info_score(genres, labels))
    ct = pd.crosstab(pd.Series(labels, name="cluster"), genres)
    purity = float(ct.max(axis=1).sum() / ct.values.sum())
    return {"adjusted_rand_index": round(ari, 4),
            "normalized_mutual_info": round(nmi, 4),
            "weighted_purity": round(purity, 4)}


def genre_distribution(
    df: pd.DataFrame, labels_col: str = "cluster", genre_col: str = settings.REFERENCE_LABEL_COL,
    top_n: int = 5,
) -> pd.DataFrame:
    """For every cluster: top-n genres with their within-cluster share."""
    frames = []
    for c, sub in df.groupby(labels_col):
        vc = sub[genre_col].value_counts(normalize=True).head(top_n) * 100
        for genre, pct in vc.items():
            frames.append({"cluster": c, "genre": genre, "share_pct": round(pct, 1)})
    return pd.DataFrame(frames)


def popularity_by_cluster(df: pd.DataFrame, labels_col: str = "cluster") -> Tuple[pd.DataFrame, Dict]:
    """Descriptive popularity stats per cluster + Kruskal-Wallis test.

    Kruskal-Wallis (non-parametric, distribution-free) tests whether at least
    one cluster's popularity distribution differs. Any difference is
    observational - popularity was never used to build the clusters.
    """
    desc = df.groupby(labels_col)["popularity"].agg(
        n="count", mean="mean", median="median", std="std",
        q1=lambda s: s.quantile(0.25), q3=lambda s: s.quantile(0.75),
    ).round(2)
    groups = [g["popularity"].values for _, g in df.groupby(labels_col)]
    h, p = sps.kruskal(*groups)
    k = len(groups)
    eps_sq = (h - k + 1) / (len(df) - k)  # epsilon-squared effect size
    return desc, {"kruskal_h": round(float(h), 2), "p_value": float(p),
                  "epsilon_squared": round(float(eps_sq), 4)}

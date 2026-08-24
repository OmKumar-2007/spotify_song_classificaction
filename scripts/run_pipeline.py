"""End-to-end pipeline: raw CSV -> cleaned data -> models -> reports.

Organised as checkpointed stages so it can be resumed/re-run piecewise:

    python scripts/run_pipeline.py --from 1 --to 9

Stage map
    1  load + clean + EDA tables
    2  feature matrix + standardisation + PCA
    3  K-Means search (both spaces) + final fit + space agreement
    4  DBSCAN (k-distance, sweep, full fit)
    5  Agglomerative (Ward) + dendrogram material
    6  cluster profiles / distinctive features / representative songs
    7  post-hoc genre validation + popularity analysis
    8  t-SNE embedding + neighbourhood-preservation metrics
    9  final artefacts (tracks_clustered.csv, metrics.json)

Every stochastic step flows through settings.SEED.
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from scipy.cluster import hierarchy  # noqa: E402
from sklearn.manifold import TSNE, trustworthiness  # noqa: E402
from sklearn.metrics import adjusted_rand_score, silhouette_score  # noqa: E402

from src import settings  # noqa: E402
from src import clustering as cl  # noqa: E402
from src import dimensionality_reduction as dr  # noqa: E402
from src import preprocessing as pp  # noqa: E402

T0 = time.perf_counter()
METRICS_PATH = settings.MODELS_DIR / "metrics.json"


def load_metrics() -> dict:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return {"seed": settings.SEED, "final_k": settings.FINAL_K}


def save_metrics(m: dict) -> None:
    METRICS_PATH.write_text(json.dumps(m, indent=2, default=float))


def save_model(obj, name: str) -> None:
    with open(settings.MODELS_DIR / name, "wb") as f:
        pickle.dump(obj, f)


def step(msg: str) -> None:
    print(f"\n=== {msg}  (t+{time.perf_counter() - T0:6.1f}s) ===", flush=True)


# ---------------------------------------------------------------- stage 1
def stage1(m: dict) -> None:
    step("1. Load and clean")
    df_raw = pp.load_raw_data()
    m["raw"] = pp.inspect_dataframe(df_raw).as_dict()

    dfc, crep = pp.clean_dataframe(df_raw)
    m["cleaning"] = crep.as_dict()
    print(f"raw {df_raw.shape} -> clean {dfc.shape}")
    dfc.to_parquet(settings.DATA_PROCESSED / "tracks_clean.parquet", index=False)

    stats = pp.descriptive_stats(dfc)
    stats.to_csv(settings.TABLES_DIR / "descriptive_stats.csv")
    m["descriptive_stats"] = stats.reset_index().rename(columns={"index": "feature"}).to_dict("records")

    cols = settings.CLUSTERING_FEATURES + ["duration_ms", "popularity"]
    corr = dfc[cols].corr().round(3)
    corr.to_csv(settings.TABLES_DIR / "correlations.csv")
    pairs = [("energy", "loudness"), ("energy", "acousticness"), ("danceability", "valence"),
             ("tempo", "danceability"), ("valence", "energy"), ("loudness", "acousticness"),
             ("instrumentalness", "loudness"), ("energy", "popularity"), ("acousticness", "popularity")]
    m["correlations"] = {f"{a}~{b}": float(corr.loc[a, b]) for a, b in pairs}
    m["skew"] = dfc[cols].skew().round(3).to_dict()

    pp.outlier_summary(dfc).to_csv(settings.TABLES_DIR / "outlier_census.csv", index=False)
    pp.derive_column_roles(df_raw).to_csv(settings.TABLES_DIR / "column_roles.csv", index=False)
    m["explicit_counts"] = {str(k): int(v) for k, v in dfc["explicit"].value_counts().items()}
    m["time_signature_counts"] = {str(k): int(v) for k, v in dfc["time_signature"].value_counts().items()}
    m["mode_counts"] = {str(k): int(v) for k, v in dfc["mode"].value_counts().items()}
    m["key_counts"] = {str(k): int(v) for k, v in dfc["key"].value_counts().sort_index().items()}
    m["n_genres"] = int(dfc["track_genre"].nunique())


# ---------------------------------------------------------------- stage 2
def stage2(m: dict) -> None:
    step("2. Feature matrix + standardisation + PCA")
    dfc = pd.read_parquet(settings.DATA_PROCESSED / "tracks_clean.parquet")
    X_raw, X_scaled, scaler, feats = pp.build_feature_matrix(dfc)
    np.save(settings.MODELS_DIR / "X_scaled.npy", X_scaled)
    save_model(scaler, "scaler.pkl")
    m["feature_matrix"] = {"n_rows": int(X_scaled.shape[0]), "n_features": int(X_scaled.shape[1]),
                           "features": feats}

    pca = dr.fit_pca(X_scaled)
    dr.variance_table(pca).to_csv(settings.TABLES_DIR / "pca_variance.csv", index=False)
    n90 = dr.n_components_for_variance(pca, 0.90)
    n95 = dr.n_components_for_variance(pca, 0.95)
    loads = dr.loadings_table(pca, feats)
    loads.round(3).to_csv(settings.TABLES_DIR / "pca_loadings.csv")
    Z90 = dr.project(pca, X_scaled, n90)
    np.save(settings.MODELS_DIR / "X_pca90.npy", Z90)
    pcs2 = dr.project(pca, X_scaled, 2)
    np.save(settings.MODELS_DIR / "pcs2d.npy", pcs2)
    save_model(pca, "pca.pkl")
    m["pca"] = {
        "explained_variance_ratio": [round(float(v), 5) for v in pca.explained_variance_ratio_],
        "cumulative": [round(float(v), 5) for v in np.cumsum(pca.explained_variance_ratio_)],
        "n_for_90": n90, "n_for_95": n95,
        "top_loadings": {pc: {f: round(float(loads.loc[pc, f]), 3)
                              for f in loads.columns[np.argsort(-np.abs(loads.loc[pc].values))[:3]]}
                         for pc in ["PC1", "PC2", "PC3"]},
    }
    print(f"PC1-3 explain {100 * pca.explained_variance_ratio_[:3].sum():.1f}% | {n90} PCs for 90%")


# ---------------------------------------------------------------- stage 3
def stage3(m: dict) -> None:
    step("3. K-Means search (original space)")
    X = np.load(settings.MODELS_DIR / "X_scaled.npy")
    Z90 = np.load(settings.MODELS_DIR / "X_pca90.npy")
    kres, _, sil_idx = cl.run_kmeans_search(X)
    kres.to_csv(settings.TABLES_DIR / "kmeans_search.csv")
    m["kmeans_search"] = kres.reset_index().to_dict("records")
    np.save(settings.MODELS_DIR / "sil_idx.npy", sil_idx)

    step("3b. K-Means search (PCA space, robustness check)")
    kres_pca, _, _ = cl.run_kmeans_search(Z90)
    kres_pca.to_csv(settings.TABLES_DIR / "kmeans_search_pca_space.csv")
    m["kmeans_search_pca_space"] = kres_pca.reset_index().to_dict("records")

    step("3c. Final K-Means fit")
    km = cl.fit_final_kmeans(X, settings.FINAL_K)
    labels = km.labels_
    save_model(km, "kmeans.pkl")
    np.save(settings.MODELS_DIR / "labels.npy", labels)
    m["final_kmeans"] = {"k": settings.FINAL_K,
                         "silhouette_full_sample": float(kres.loc[settings.FINAL_K, "silhouette"]),
                         "inertia": float(km.inertia_), "iterations": int(km.n_iter_)}
    m["per_cluster_silhouette"] = cl.per_cluster_silhouette(X, labels).reset_index().to_dict("records")

    step("3d. Space agreement (original vs PCA-space clustering)")
    km_pca = cl.fit_final_kmeans(Z90, settings.FINAL_K)
    ari = float(adjusted_rand_score(labels, km_pca.labels_))
    sil_pca = float(silhouette_score(Z90[sil_idx], km_pca.labels_[sil_idx], random_state=settings.SEED))
    m["space_agreement"] = {"ari_original_vs_pca_space": round(ari, 4),
                            "silhouette_pca_space_final_k": round(sil_pca, 4)}
    print(f"ARI(original, PCA-space) = {ari:.4f}")


# ---------------------------------------------------------------- stage 4
def stage4(m: dict) -> None:
    step("4. DBSCAN: k-distance + sweep on subsample")
    X = np.load(settings.MODELS_DIR / "X_scaled.npy")
    idx_db = cl.fixed_sample(len(X), settings.DBSCAN_SWEEP_SAMPLE)
    X_db = X[idx_db]
    kdist = cl.k_distance_curve(X_db, min_samples=10)
    np.save(settings.MODELS_DIR / "kdist_curve_20k.npy", kdist)
    pct = {str(p): round(float(np.percentile(kdist, p)), 3) for p in (50, 75, 90, 95, 97.5, 99)}
    m["dbscan_kdistance_percentiles"] = pct
    print("k-distance percentiles:", pct)

    sweep = cl.dbscan_sweep(X_db, eps_grid=[0.5, 0.8, 1.0, 1.3, 1.8, 2.5],
                            min_samples_grid=[10, 20])
    sweep.to_csv(settings.TABLES_DIR / "dbscan_sweep.csv", index=False)
    m["dbscan_sweep"] = sweep.to_dict("records")
    valid = sweep[(sweep["n_clusters"] >= 2) & (sweep["noise_pct"] <= 50)]
    best = (valid.sort_values("silhouette_no_noise", ascending=False).iloc[0]
            if len(valid) else sweep.sort_values("noise_pct").iloc[0])
    eps_best, ms_best = float(best["eps"]), int(best["min_samples"])
    m["dbscan_chosen"] = {"eps": eps_best, "min_samples": ms_best,
                          "selection_rule": ("max silhouette (noise excluded) among configs with "
                                             ">=2 clusters and <=50% noise on the 20k subsample"),
                          "subsample_metrics": best.to_dict()}
    print(f"chosen eps={eps_best}, min_samples={ms_best}")

    step("4b. DBSCAN full-data fit")
    db_labels = cl.fit_dbscan(X, eps_best, ms_best)
    np.save(settings.MODELS_DIR / "dbscan_labels.npy", db_labels)
    m["dbscan_full"] = cl.dbscan_summary(db_labels)
    print(m["dbscan_full"])


# ---------------------------------------------------------------- stage 5
def stage5(m: dict) -> None:
    step("5. Agglomerative (Ward) on 15k subsample")
    X = np.load(settings.MODELS_DIR / "X_scaled.npy")
    labels = np.load(settings.MODELS_DIR / "labels.npy")
    idx_agg = cl.fixed_sample(len(X), settings.AGGLO_SAMPLE)
    agg_labels = cl.fit_agglomerative(X[idx_agg], settings.FINAL_K)
    ari = float(adjusted_rand_score(labels[idx_agg], agg_labels))
    m["agglomerative"] = {
        "sample_size": int(len(idx_agg)), "k": settings.FINAL_K, "linkage": "ward",
        "ari_vs_kmeans_on_sample": round(ari, 4),
        "cluster_sizes": {str(k): int(v) for k, v in pd.Series(agg_labels).value_counts().sort_index().items()},
    }
    idx_dend = idx_agg[cl.fixed_sample(len(idx_agg), settings.DENDRO_SAMPLE, seed=settings.SEED + 1)]
    np.save(settings.MODELS_DIR / "dendro_linkage_2k.npy", hierarchy.linkage(X[idx_dend], method="ward"))
    np.save(settings.MODELS_DIR / "dendro_indices_2k.npy", idx_dend)
    print(f"ARI(Agglomerative, KMeans) on 15k sample = {ari:.4f}")


# ---------------------------------------------------------------- stage 6
def stage6(m: dict) -> None:
    step("6. Cluster profiles / naming support / representative songs")
    X = np.load(settings.MODELS_DIR / "X_scaled.npy")
    labels = np.load(settings.MODELS_DIR / "labels.npy")
    dfc = pd.read_parquet(settings.DATA_PROCESSED / "tracks_clean.parquet")
    dfc["cluster"] = labels
    pcs = np.load(settings.MODELS_DIR / "pcs2d.npy")
    dfc["pc1"], dfc["pc2"] = pcs[:, 0], pcs[:, 1]
    dfc.to_parquet(settings.DATA_PROCESSED / "tracks_labeled.parquet", index=False)

    cl.cluster_profiles(dfc).to_csv(settings.TABLES_DIR / "cluster_profiles.csv")
    zprof = cl.cluster_zprofiles(dfc)
    zprof.round(3).to_csv(settings.TABLES_DIR / "cluster_zprofiles.csv")
    cl.distinctive_features(zprof).to_csv(settings.TABLES_DIR / "cluster_distinctive_features.csv")
    cl.representative_songs(dfc, X, labels, settings.FINAL_K).to_csv(
        settings.TABLES_DIR / "representative_songs.csv", index=False)
    m["cluster_profiles"] = pd.read_csv(settings.TABLES_DIR / "cluster_profiles.csv").to_dict("records")
    m["cluster_zprofiles"] = zprof.round(3).reset_index().to_dict("records")
    m["cluster_distinctive"] = pd.read_csv(settings.TABLES_DIR / "cluster_distinctive_features.csv").to_dict("records")


# ---------------------------------------------------------------- stage 7
def stage7(m: dict) -> None:
    step("7. Post-hoc validation vs hidden genre labels + popularity")
    dfc = pd.read_parquet(settings.DATA_PROCESSED / "tracks_labeled.parquet")
    m["posthoc_genre"] = cl.posthoc_vs_genre(dfc["cluster"].values, dfc["track_genre"])
    gdist = cl.genre_distribution(dfc)
    gdist.to_csv(settings.TABLES_DIR / "cluster_genre_distribution.csv", index=False)
    m["cluster_top_genres"] = {str(c): gdist[gdist["cluster"] == c][["genre", "share_pct"]].values.tolist()
                               for c in sorted(gdist["cluster"].unique())}
    pd.crosstab(dfc["cluster"], dfc["track_genre"], normalize="index").to_csv(
        settings.TABLES_DIR / "cluster_genre_crosstab_pct.csv")

    pop_desc, pop_test = cl.popularity_by_cluster(dfc)
    pop_desc.to_csv(settings.TABLES_DIR / "popularity_by_cluster.csv")
    m["popularity"] = {"by_cluster": pop_desc.reset_index().to_dict("records"), "test": pop_test}
    print(m["posthoc_genre"], "\n", pop_test)


# ---------------------------------------------------------------- stage 8
def stage8(m: dict) -> None:
    step("8. t-SNE on fixed 5k sample (PCA-reduced input)")
    X90 = np.load(settings.MODELS_DIR / "X_pca90.npy")
    pcs = np.load(settings.MODELS_DIR / "pcs2d.npy")
    labels = np.load(settings.MODELS_DIR / "labels.npy")
    dfc = pd.read_parquet(settings.DATA_PROCESSED / "tracks_labeled.parquet")

    idx_tsne = cl.fixed_sample(len(X90), settings.TSNE_SAMPLE)
    Xin = X90[idx_tsne]
    tsne = TSNE(n_components=2, perplexity=settings.TSNE_PERPLEXITY, init="pca",
                learning_rate="auto", random_state=settings.SEED)
    emb = tsne.fit_transform(Xin)
    m["tsne"] = {
        "sample_size": int(len(idx_tsne)), "perplexity": settings.TSNE_PERPLEXITY,
        "input": f"PCA-reduced ({m['pca']['n_for_90']} comps)",
        "kl_divergence": float(tsne.kl_divergence_),
        "trustworthiness_k5": round(float(trustworthiness(Xin, emb, n_neighbors=5)), 4),
        "silhouette_of_clusters_in_2d_tsne": round(float(
            silhouette_score(emb, labels[idx_tsne], random_state=settings.SEED)), 4),
        "silhouette_of_clusters_in_2d_pca": round(float(
            silhouette_score(pcs[idx_tsne], labels[idx_tsne], random_state=settings.SEED)), 4),
    }
    pd.DataFrame({
        "row_index": idx_tsne, "tsne_x": emb[:, 0], "tsne_y": emb[:, 1],
        "cluster": labels[idx_tsne],
        "track_genre": dfc["track_genre"].values[idx_tsne],
        "popularity": dfc["popularity"].values[idx_tsne],
        "energy": dfc["energy"].values[idx_tsne],
        "acousticness": dfc["acousticness"].values[idx_tsne],
    }).to_csv(settings.DATA_PROCESSED / "tsne_coords.csv", index=False)
    print(m["tsne"])


# ---------------------------------------------------------------- stage 9
def stage9(m: dict) -> None:
    step("9. Final artefacts")
    dfc = pd.read_parquet(settings.DATA_PROCESSED / "tracks_labeled.parquet")
    db = np.load(settings.MODELS_DIR / "dbscan_labels.npy")
    dfc["dbscan_noise"] = db == -1
    tsne_idx = pd.read_csv(settings.DATA_PROCESSED / "tsne_coords.csv")["row_index"].values
    dfc["in_tsne_sample"] = False
    dfc.loc[tsne_idx, "in_tsne_sample"] = True
    dfc.to_csv(settings.DATA_PROCESSED / "tracks_clustered.csv", index=False)
    save_metrics(m)
    print(f"saved tracks_clustered.csv {dfc.shape} + metrics.json")


STAGES = {1: stage1, 2: stage2, 3: stage3, 4: stage4, 5: stage5,
          6: stage6, 7: stage7, 8: stage8, 9: stage9}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="frm", type=int, default=1)
    ap.add_argument("--to", type=int, default=9)
    args = ap.parse_args()
    m = load_metrics()
    for i in range(args.frm, args.to + 1):
        STAGES[i](m)
        save_metrics(m)  # checkpoint after every stage
    print(f"\nDONE stages {args.frm}-{args.to} in {time.perf_counter() - T0:.1f}s")


if __name__ == "__main__":
    main()

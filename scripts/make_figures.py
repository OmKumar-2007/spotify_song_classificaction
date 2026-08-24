"""Generate every project figure from the artefacts produced by run_pipeline.py.

All figures are derived from the real dataset - no synthetic numbers. Saved
to reports/figures/*.png at 150 dpi for the README and dashboards.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy.cluster import hierarchy  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src import settings  # noqa: E402

FIG = settings.FIGURES_DIR
TAB = settings.TABLES_DIR
FIG.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 9.5})
PAL = settings.CLUSTER_PALETTE
SCATTER_N = 20_000
rng = np.random.default_rng(settings.SEED)

metrics = json.loads((settings.MODELS_DIR / "metrics.json").read_text())
df = pd.read_csv(settings.DATA_PROCESSED / "tracks_clustered.csv")
feats = settings.CLUSTERING_FEATURES
short = {"danceability": "Danceability", "energy": "Energy", "loudness": "Loudness (dB)",
         "speechiness": "Speechiness", "acousticness": "Acousticness",
         "instrumentalness": "Instrumentalness", "liveness": "Liveness",
         "valence": "Valence", "tempo": "Tempo (BPM)"}


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("figure ->", name)


# ------------------------------------------------ 1. feature distributions
fig, axes = plt.subplots(3, 3, figsize=(11.5, 8), constrained_layout=True)
for ax, f in zip(axes.flat, feats):
    sns.histplot(df[f], bins=50, ax=ax, color="#4c78a8", kde=True, stat="density")
    ax.set_title(short[f], fontsize=10)
    ax.set_xlabel(""); ax.set_ylabel("density")
    ax.axvline(df[f].mean(), color="#e45756", lw=1.2, ls="--", label="mean")
    ax.axvline(df[f].median(), color="#54a24b", lw=1.2, ls=":", label="median")
    if f == feats[0]:
        ax.legend(fontsize=7)
save(fig, "fig01_feature_distributions.png")

# ------------------------------------------------ 2. boxplots / outliers
fig, axes = plt.subplots(3, 3, figsize=(11.5, 8), constrained_layout=True)
for ax, f in zip(axes.flat, feats):
    sns.boxplot(x=df[f], ax=ax, color="#f58518", fliersize=1.2, width=0.5)
    ax.set_title(short[f], fontsize=10)
    ax.set_xlabel("")
save(fig, "fig02_boxplots_outliers.png")

# ------------------------------------------------ 3. correlation heatmap
cols = feats + ["duration_ms", "popularity"]
corr = df[cols].corr()
fig, ax = plt.subplots(figsize=(9.2, 7.6), constrained_layout=True)
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1,
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax,
            annot_kws={"size": 7.5})
ax.set_title("Correlation matrix - 9 audio features + duration + popularity")
save(fig, "fig03_correlation_heatmap.png")

# ------------------------------------------------ 4. key relationships
pairs = [("energy", "loudness"), ("energy", "acousticness"),
         ("danceability", "valence"), ("tempo", "danceability")]
fig, axes = plt.subplots(2, 2, figsize=(10.5, 8), constrained_layout=True)
idx = rng.choice(len(df), size=min(SCATTER_N, len(df)), replace=False)
sub = df.iloc[idx]
for ax, (a, b) in zip(axes.flat, pairs):
    ax.scatter(sub[b], sub[a], s=2.5, alpha=0.12, color="#4c78a8", edgecolors="none")
    m, c = np.polyfit(sub[b], sub[a], 1)
    xs = np.linspace(sub[b].min(), sub[b].max(), 50)
    ax.plot(xs, m * xs + c, color="#e45756", lw=1.8)
    r = float(corr.loc[a, b])
    ax.set_title(f"{short[a]} vs {short[b]}   (r = {r:+.2f})", fontsize=10)
    ax.set_xlabel(short[b]); ax.set_ylabel(short[a])
save(fig, "fig04_key_relationships.png")

# ------------------------------------------------ 5. categorical overview
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), constrained_layout=True)
top_genres = df["track_genre"].value_counts().head(15)[::-1]
axes[0, 0].barh(top_genres.index, top_genres.values, color="#4c78a8")
axes[0, 0].set_title("Top-15 of 114 genres (perfectly balanced at 1,000/genre raw)")
axes[0, 0].set_xlabel("songs (after de-duplication)")
vc = df["explicit"].value_counts()
axes[0, 1].bar(["not explicit", "explicit"], vc.values, color=["#4c78a8", "#e45756"])
axes[0, 1].set_title(f"explicit  ({100 * vc.get(True, 0) / len(df):.1f}% of songs)")
axes[0, 1].set_ylabel("songs")
vc = df["mode"].value_counts().sort_index()
axes[1, 0].bar(["minor (0)", "major (1)"], vc.values, color="#72b7b2")
axes[1, 0].set_title("mode (tonality)")
vc = df["time_signature"].value_counts().sort_index()
axes[1, 1].bar(vc.index.astype(str), vc.values, color="#b279a2")
axes[1, 1].set_yscale("log")
axes[1, 1].set_title("time_signature (log scale) - 4/4 dominates")
for ax in axes.flat:
    ax.tick_params(axis="x", labelrotation=0)
save(fig, "fig05_categorical_overview.png")

# ------------------------------------------------ 6. PCA scree + cumulative
vt = pd.DataFrame(metrics["pca"]["explained_variance_ratio"], columns=["evr"])
cum = vt["evr"].cumsum()
fig, ax = plt.subplots(figsize=(8.6, 5), constrained_layout=True)
xs = np.arange(1, len(vt) + 1)
ax.bar(xs, vt["evr"] * 100, color="#4c78a8", alpha=0.8, label="explained variance")
ax2 = ax.twinx()
ax2.plot(xs, cum * 100, "o-", color="#e45756", lw=2, ms=5, label="cumulative")
ax2.axhline(90, ls="--", color="grey", lw=1)
ax2.text(len(vt) - 0.4, 91.3, "90% threshold", color="grey", fontsize=8)
n90 = metrics["pca"]["n_for_90"]
ax2.annotate(f"{n90} PCs >= 90%", xy=(n90, cum.iloc[n90 - 1] * 100),
             xytext=(n90 - 2.6, 65), arrowprops=dict(arrowstyle="->", color="#e45756"), color="#e45756")
ax.set_xlabel("principal component"); ax.set_ylabel("explained variance (%)")
ax2.set_ylabel("cumulative explained variance (%)")
ax.set_xticks(xs)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8)
save(fig, "fig06_scree_cumulative.png")

# ------------------------------------------------ 7. PCA loadings heatmap
loads = pd.read_csv(TAB / "pca_loadings.csv", index_col=0).iloc[:4]
fig, ax = plt.subplots(figsize=(9.5, 4.2), constrained_layout=True)
sns.heatmap(loads, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax,
            linewidths=0.5, cbar_kws={"shrink": 0.9}, annot_kws={"size": 8})
ax.set_title("PCA loadings - first 4 principal components (standardised features)")
ax.set_ylabel("")
save(fig, "fig07_pca_loadings.png")

# ------------------------------------------------ 8. PCA 2D by cluster
K = metrics["final_k"]
idx = rng.choice(len(df), size=SCATTER_N, replace=False)
sub = df.iloc[idx]
fig, ax = plt.subplots(figsize=(8.6, 6.8), constrained_layout=True)
for c in range(K):
    s = sub[sub["cluster"] == c]
    ax.scatter(s["pc1"], s["pc2"], s=2.2, alpha=0.30, color=PAL[c],
               edgecolors="none", label=f"cluster {c} (n={int((df['cluster']==c).sum()):,})")
evr = metrics["pca"]["explained_variance_ratio"]
ax.set_xlabel(f"PC1 ({100*evr[0]:.1f}% var.)")
ax.set_ylabel(f"PC2 ({100*evr[1]:.1f}% var.)")
ax.set_title(f"K-Means (K={K}) clusters in the PCA plane - {SCATTER_N:,}-song sample")
ax.legend(fontsize=7.5, markerscale=3, loc="upper right")
save(fig, "fig08_pca_2d_clusters.png")

# ------------------------------------------------ 9. elbow + 10. silhouette
kres = pd.DataFrame(metrics["kmeans_search"]).set_index("k") if isinstance(
    metrics["kmeans_search"], list) else pd.read_csv(TAB / "kmeans_search.csv", index_col=0)
fig, ax = plt.subplots(figsize=(8.6, 5), constrained_layout=True)
ax.plot(kres.index, kres["inertia"], "o-", color="#4c78a8", lw=2)
ax.axvline(K, ls="--", color="#e45756", lw=1.2)
ax.annotate(f"chosen K = {K}", xy=(K, kres.loc[K, "inertia"]),
            xytext=(K + 0.25, kres.loc[K, "inertia"] + 40000),
            arrowprops=dict(arrowstyle="->", color="#e45756"), color="#e45756")
ax.set_xlabel("K (number of clusters)"); ax.set_ylabel("inertia (WCSS)")
ax.set_title(f"Elbow plot - inertia vs K (n = {metrics['feature_matrix']['n_rows']:,} songs)")
ax.set_xticks(list(kres.index))
save(fig, "fig09_elbow.png")

kres_pca = pd.read_csv(TAB / "kmeans_search_pca_space.csv", index_col=0)
fig, ax = plt.subplots(figsize=(8.6, 5), constrained_layout=True)
ax.plot(kres.index, kres["silhouette"], "o-", color="#4c78a8", lw=2, label="original 9-D space")
ax.plot(kres_pca.index, kres_pca["silhouette"], "s--", color="#f58518", lw=1.6,
        label=f"PCA space ({metrics['pca']['n_for_90']} comps, 90% var.)")
ax.axvline(K, ls="--", color="#e45756", lw=1.2)
ax.annotate("global max: trivial\nloud-vs-acoustic split", xy=(2, kres.loc[2, "silhouette"]),
            xytext=(2.4, kres.loc[2, "silhouette"] + 0.012), fontsize=8,
            arrowprops=dict(arrowstyle="->", color="grey"))
ax.annotate(f"local max + elbow -> K = {K}", xy=(K, kres.loc[K, "silhouette"]),
            xytext=(K - 3.6, kres.loc[K, "silhouette"] + 0.045), fontsize=9, color="#e45756",
            arrowprops=dict(arrowstyle="->", color="#e45756"))
ax.set_xlabel("K (number of clusters)")
ax.set_ylabel(f"silhouette score (fixed {metrics['feature_matrix']['n_rows'] and 10_000:,}-song sample)")
ax.set_title("Silhouette score vs K - both search spaces")
ax.set_xticks(list(kres.index)); ax.legend(fontsize=8)
save(fig, "fig10_silhouette.png")

# ------------------------------------------------ 11. k-distance curve
kdist = np.load(settings.MODELS_DIR / "kdist_curve_20k.npy")
eps = metrics["dbscan_chosen"]["eps"]
fig, ax = plt.subplots(figsize=(8.6, 5), constrained_layout=True)
ax.plot(np.arange(len(kdist)), kdist, color="#4c78a8", lw=1.8)
ax.axhline(eps, ls="--", color="#e45756")
ax.text(len(kdist) * 0.02, eps + 0.15, f"chosen eps = {eps}", color="#e45756")
pct = metrics["dbscan_kdistance_percentiles"]
for p_name, frac in [("p90", 0.90), ("p95", 0.95)]:
    ax.axvline(len(kdist) * frac, ls=":", color="grey", lw=1)
    ax.text(len(kdist) * frac + 200, 4.2, p_name, color="grey", fontsize=8, rotation=90)
ax.set_xlabel("points sorted by distance to their 10th nearest neighbour")
ax.set_ylabel("k-distance (std. units)")
ax.set_title("k-distance curve (20k-song sample) - knee guides the DBSCAN eps choice")
save(fig, "fig11_kdistance.png")

# ------------------------------------------------ 12. DBSCAN in PCA plane
db_noise_pct = metrics["dbscan_full"]["noise_pct"]
fig, ax = plt.subplots(figsize=(8.6, 6.8), constrained_layout=True)
noise = sub[sub["dbscan_noise"]]
ax.scatter(noise["pc1"], noise["pc2"], s=2.5, alpha=0.5, color="#bbbbbb",
           edgecolors="none", label=f"noise ({db_noise_pct:.1f}%)")
sizes = df.loc[~df["dbscan_noise"], "cluster"]  # not used; DBSCAN ids differ
lab = df["dbscan_noise"].values[idx]
core_clusters = pd.Series(lab[lab != -1] if False else None)  # placeholder
# colour DBSCAN core points by their DBSCAN cluster id (top-6 by size)
db_labels_all = df["dbscan_noise"]
# reconstruct full dbscan labels from saved artefact if present
lab_path = settings.MODELS_DIR / "dbscan_labels.npy"
if lab_path.exists():
    full_lab = np.load(lab_path)[idx]
    order = pd.Series(full_lab[full_lab >= 0]).value_counts()
    top_ids = list(order.head(6).index)
    for j, cid in enumerate(top_ids):
        s = sub[full_lab == cid]
        ax.scatter(s["pc1"], s["pc2"], s=2.5, alpha=0.35, color=PAL[j % len(PAL)],
                   edgecolors="none", label=f"DBSCAN cluster {cid} ({order[cid]:,})")
    small_n = int(order.iloc[6:].sum()) if len(order) > 6 else 0
    if small_n:
        s = sub[np.isin(full_lab, list(order.iloc[6:].index))]
        ax.scatter(s["pc1"], s["pc2"], s=2.5, alpha=0.30, color="#9d755d",
                   edgecolors="none", label=f"smaller clusters ({small_n:,} pts)")
else:
    core = sub[~sub["dbscan_noise"]]
    ax.scatter(core["pc1"], core["pc2"], s=2.5, alpha=0.35, color="#4c78a8",
               edgecolors="none", label="core/border points")
ax.set_xlabel(f"PC1 ({100*evr[0]:.1f}%)"); ax.set_ylabel(f"PC2 ({100*evr[1]:.1f}%)")
ax.set_title("DBSCAN result projected on the PCA plane - one dominant density + noise")
ax.legend(fontsize=7.5, markerscale=3, loc="upper right")
save(fig, "fig12_dbscan_pca2d.png")

# ------------------------------------------------ 13. dendrogram
Z = np.load(settings.MODELS_DIR / "dendro_linkage_2k.npy")
fig, ax = plt.subplots(figsize=(11, 4.6), constrained_layout=True)
hierarchy.set_link_color_palette([PAL[i % len(PAL)] for i in range(8)])
hierarchy.dendrogram(Z, truncate_mode="lastp", p=30, ax=ax, leaf_rotation=90,
                     above_threshold_color="#888888")
ax.set_title("Ward dendrogram (2,000-song subsample, truncated to last 30 merges)")
ax.set_ylabel("merge distance")
save(fig, "fig13_dendrogram.png")

# ------------------------------------------------ 14. z-profile heatmap
zp = pd.DataFrame(metrics["cluster_zprofiles"]).set_index("cluster")
zp.columns = [short[c] for c in zp.columns]
fig, ax = plt.subplots(figsize=(10.2, 4.6), constrained_layout=True)
sns.heatmap(zp, annot=True, fmt="+.2f", cmap="vlag", center=0, ax=ax,
            linewidths=0.6, cbar_kws={"shrink": 0.85, "label": "cluster mean (global σ)"},
            annot_kws={"size": 8.5})
ax.set_title(f"Cluster fingerprints - feature means in global standard deviations (K = {K})")
save(fig, "fig14_cluster_zprofiles.png")

# ------------------------------------------------ 15. cluster small multiples
fig, axes = plt.subplots(2, 4, figsize=(14.5, 6.6), constrained_layout=True)
for c in range(K):
    ax = axes.flat[c]
    vals = zp.loc[c]
    colors = ["#e45756" if v > 0 else "#4c78a8" for v in vals]
    ax.barh(range(len(vals)), vals.values, color=colors)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(list(zp.columns), fontsize=7.5)
    ax.axvline(0, color="k", lw=0.8)
    n = int((df["cluster"] == c).sum())
    ax.set_title(f"cluster {c}  (n = {n:,}; {100*n/len(df):.1f}%)", fontsize=9.5)
    ax.set_xlim(-1.9, 1.9)
axes.flat[K].axis("off")
fig.suptitle("Per-cluster feature fingerprints (global z-scores)", y=1.02)
save(fig, "fig15_cluster_small_multiples.png")

# ------------------------------------------------ 16/17. t-SNE
tsne = pd.read_csv(settings.DATA_PROCESSED / "tsne_coords.csv")
fig, ax = plt.subplots(figsize=(8.8, 7), constrained_layout=True)
for c in range(K):
    s = tsne[tsne["cluster"] == c]
    ax.scatter(s["tsne_x"], s["tsne_y"], s=4, alpha=0.45, color=PAL[c],
               edgecolors="none", label=f"cluster {c}")
ax.set_title(f"t-SNE of {len(tsne):,} songs (PCA{metrics['pca']['n_for_90']} input, "
             f"perplexity {metrics['tsne']['perplexity']}) coloured by K-Means cluster")
ax.set_xlabel("t-SNE dim 1"); ax.set_ylabel("t-SNE dim 2")
ax.legend(fontsize=7.5, markerscale=2.5, loc="upper right")
save(fig, "fig16_tsne_clusters.png")

idx_t = tsne["row_index"].values
pca_pts = df.iloc[idx_t].reset_index(drop=True)
clusters_t = tsne["cluster"].values
fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), constrained_layout=True)
for c in range(K):
    m = clusters_t == c
    axes[0].scatter(pca_pts["pc1"][m], pca_pts["pc2"][m], s=4, alpha=0.45,
                    color=PAL[c], edgecolors="none", label=f"c{c}")
    axes[1].scatter(tsne["tsne_x"][m], tsne["tsne_y"][m], s=4, alpha=0.45,
                    color=PAL[c], edgecolors="none")
axes[0].set_title(f"PCA plane (2 dims, linear) - silhouette in 2D = "
                  f"{metrics['tsne']['silhouette_of_clusters_in_2d_pca']:.3f}")
axes[1].set_title(f"t-SNE plane (nonlinear) - silhouette in 2D = "
                  f"{metrics['tsne']['silhouette_of_clusters_in_2d_tsne']:.3f}")
for ax in axes:
    ax.set_xlabel("dim 1"); ax.set_ylabel("dim 2")
axes[0].legend(fontsize=7, markerscale=2.5, loc="upper right")
save(fig, "fig17_pca_vs_tsne.png")

# ------------------------------------------------ 18. genre mix per cluster
ct = pd.read_csv(TAB / "cluster_genre_crosstab_pct.csv", index_col=0)
top_overall = df["track_genre"].value_counts().head(6).index.tolist()
fig, ax = plt.subplots(figsize=(10.5, 5.4), constrained_layout=True)
bottom = np.zeros(K)
palette6 = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2"]
for g, col in zip(top_overall, palette6):
    vals = ct[g].values if g in ct.columns else np.zeros(K)
    ax.barh(range(K), vals, left=bottom, color=col, label=g)
    bottom += vals
ax.set_yticks(range(K)); ax.set_yticklabels([f"cluster {c}" for c in range(K)])
ax.set_xlabel("share of cluster (%)")
ax.set_title("Top-6 genres overall - within-cluster share (post-hoc, hidden during clustering)")
ax.legend(fontsize=8, ncol=3, loc="lower right")
save(fig, "fig18_genre_mix.png")

# ------------------------------------------------ 19. popularity boxplots
fig, ax = plt.subplots(figsize=(9.5, 5), constrained_layout=True)
order = list(range(K))
data = [df.loc[df["cluster"] == c, "popularity"] for c in order]
bp = ax.boxplot(data, labels=[f"c{c}" for c in order], patch_artist=True,
                showfliers=False, widths=0.55, medianprops=dict(color="black"))
for patch, c in zip(bp["boxes"], order):
    patch.set_facecolor(PAL[c]); patch.set_alpha(0.8)
ax.axhline(df["popularity"].median(), ls="--", color="grey", lw=1)
ax.text(0.55, df["popularity"].median() + 1, "dataset median", color="grey", fontsize=8)
ax.set_ylabel("popularity (0-100)")
ax.set_title(f"Popularity by cluster - Kruskal-Wallis H = {metrics['popularity']['test']['kruskal_h']:.0f}, "
             f"p = {metrics['popularity']['test']['p_value']:.2g} (post-hoc, not a clustering feature)")
save(fig, "fig19_popularity_box.png")

print("\nAll figures written to", FIG)

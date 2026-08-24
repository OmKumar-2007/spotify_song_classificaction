"""Streamlit dashboard for the Spotify song-clustering project.

Run from the project root:
    streamlit run app/streamlit_app.py

The dashboard reads the artefacts produced by scripts/run_pipeline.py
(data/processed/*.csv, models/metrics.json) - it never recomputes the
clustering, so it starts in seconds and always shows the reference run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import settings  # noqa: E402
from src.recommendation import SongRecommender  # noqa: E402

st.set_page_config(page_title="Spotify Song Clustering", page_icon="🎵",
                   layout="wide", initial_sidebar_state="expanded")

# ---------------------------------------------------------------- cluster names
# Analyst labels derived from the measured z-profile fingerprints
# (see reports/tables/cluster_zprofiles.csv - nothing invented).
CLUSTER_NAMES = {
    0: "Upbeat dance & feel-good grooves",
    1: "Soft acoustic / unplugged",
    2: "Electronic instrumental / beat-focused",
    3: "Spoken-word / live comedy",
    4: "Loud & fast electric energy",
    5: "Quiet instrumental / ambient",
    6: "Live recordings / concert feel",
}
FEATURE_LABELS = {
    "danceability": "Danceability", "energy": "Energy", "loudness": "Loudness (dB)",
    "speechiness": "Speechiness", "acousticness": "Acousticness",
    "instrumentalness": "Instrumentalness", "liveness": "Liveness",
    "valence": "Valence", "tempo": "Tempo (BPM)",
}
PAL = settings.CLUSTER_PALETTE
CLUSTER_COLORS = [PAL.get(i, "#999999") for i in range(10)]
FEATS = settings.CLUSTERING_FEATURES


# ------------------------------------------------------------------- data load
@st.cache_data(show_spinner="Loading dataset…")
def load_tracks() -> pd.DataFrame:
    dtypes = {"track_id": str, "explicit": bool, "in_tsne_sample": bool,
              "dbscan_noise": bool, "cluster": int}
    return pd.read_csv(PROJECT_ROOT / "data" / "processed" / "tracks_clustered.csv",
                       dtype=dtypes)


@st.cache_data(show_spinner="Loading metrics…")
def load_metrics() -> dict:
    return json.loads((PROJECT_ROOT / "models" / "metrics.json").read_text())


@st.cache_data(show_spinner="Loading tables…")
def load_tables() -> dict:
    t = {}
    for name in ["cluster_profiles", "cluster_zprofiles", "cluster_distinctive_features",
                 "representative_songs", "cluster_genre_distribution", "popularity_by_cluster",
                 "pca_loadings", "pca_variance", "kmeans_search", "kmeans_search_pca_space"]:
        p = PROJECT_ROOT / "reports" / "tables" / f"{name}.csv"
        if p.exists():
            t[name] = pd.read_csv(p)
    return t


@st.cache_data(show_spinner="Loading t-SNE embedding…")
def load_tsne() -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / "data" / "processed" / "tsne_coords.csv")


@st.cache_resource(show_spinner="Building similarity index…")
def build_recommender() -> SongRecommender:
    df = load_tracks()
    return SongRecommender().fit(df)


df = load_tracks()
METRICS = load_metrics()
TABLES = load_tables()
TSNE = load_tsne()
K = int(df["cluster"].nunique())

NICE = {c: f"{c} · {CLUSTER_NAMES.get(c, '')}" for c in sorted(df["cluster"].unique())}

with st.sidebar:
    st.title("🎵 Spotify Song Clustering")
    st.caption("Unsupervised discovery of musical archetypes from audio features")
    page = st.radio(
        "Navigate",
        ["Overview", "EDA", "PCA", "Clustering", "t-SNE", "Cluster Explorer", "Song Explorer"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown(
        f"**{len(df):,}** unique songs · **{len(FEATS)}** audio features  \n"
        f"K-Means · **K = {K}**  \n"
        f"seed {settings.SEED} · genre & popularity were **never** used for clustering"
    )
    st.caption("Rebuild artefacts: `python scripts/run_pipeline.py`")

px.defaults.template = "plotly_white"


def cluster_scatter_2d(x, y, labels, xlabel, ylabel, title, sample=20000, size=4, opacity=0.5):
    rng = np.random.default_rng(settings.SEED)
    idx = rng.choice(len(x), size=min(sample, len(x)), replace=False)
    d = pd.DataFrame({"x": np.asarray(x)[idx], "y": np.asarray(y)[idx],
                      "cluster": np.asarray(labels)[idx]})
    d["cluster_name"] = d["cluster"].map(NICE)
    fig = px.scatter(d, x="x", y="y", color="cluster_name",
                     color_discrete_sequence=CLUSTER_COLORS,
                     category_orders={"cluster_name": [NICE[c] for c in sorted(NICE)]},
                     labels={"x": xlabel, "y": ylabel}, title=title)
    fig.update_traces(marker=dict(size=size, opacity=opacity), marker_line_width=0)
    fig.update_layout(legend_font_size=11)
    return fig


# ==================================================================== OVERVIEW
if page == "Overview":
    st.header("Project Overview")
    st.markdown(
        """**Research question:** *Can we discover meaningful groups of songs using only their
        audio features - without genre labels or any other target information?*
        The pipeline standardises 9 perceptual audio features, explores the space with PCA,
        partitions it with K-Means, cross-checks with DBSCAN and Ward clustering, and validates
        against the **hidden** genre labels and popularity only *after* clustering."""
    )
    fm = METRICS["feature_matrix"]
    ph = METRICS["posthoc_genre"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Songs (cleaned)", f"{fm['n_rows']:,}")
    c2.metric("Audio features", fm["n_features"])
    c3.metric("Algorithm", f"K-Means (k-means++)")
    c4.metric("Clusters (K)", K)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Silhouette (10k sample)", f"{METRICS['final_kmeans']['silhouette_full_sample']:.3f}")
    c2.metric("Inertia", f"{METRICS['final_kmeans']['inertia']:,.0f}")
    c3.metric("ARI vs genres (post-hoc)", f"{ph['adjusted_rand_index']:.3f}")
    c4.metric("NMI vs genres (post-hoc)", f"{ph['normalized_mutual_info']:.3f}")

    st.subheader("The seven discovered archetypes")
    prof = TABLES["cluster_profiles"].set_index("cluster")
    zprof = TABLES["cluster_zprofiles"].set_index("cluster")
    order = zprof.abs().max(axis=1).sort_values(ascending=False).index
    for c in sorted(CLUSTER_NAMES):
        n = int(prof.loc[c, "n_songs"]); share = prof.loc[c, "share_pct"]
        zp = zprof.loc[c]
        top = ", ".join(f"{FEATURE_LABELS[f]} {v:+.2f}σ" for f, v in
                        zp.reindex(zp.abs().sort_values(ascending=False).index)[:3].items())
        st.markdown(
            f"**Cluster {c} — {CLUSTER_NAMES[c]}**  \n"
            f"{n:,} songs ({share:.1f}%) · fingerprint: {top}"
        )
    st.caption("Names compress the measured z-fingerprints; σ = global standard deviations.")

    st.subheader("Cleaning audit (raw → modelling dataset)")
    cr = METRICS["cleaning"]
    st.table(pd.DataFrame({
        "step": ["missing critical fields", "duplicate track_id (multi-genre listings)",
                 "impossible duration/tempo (≤ 0)", "final dataset"],
        "rows": [cr["rows_dropped_missing"], cr["rows_dropped_duplicate_id"],
                 cr["rows_dropped_bad_duration"] + cr["rows_dropped_bad_tempo"],
                 cr["n_rows_out"]],
    }))

# ======================================================================== EDA
elif page == "EDA":
    st.header("Exploratory Data Analysis")
    tab1, tab2, tab3 = st.tabs(["Feature distributions", "Correlations", "Summary statistics"])

    with tab1:
        sel = st.multiselect("Features", FEATS, default=["energy", "acousticness", "danceability"])
        if sel:
            fig = make_subplots(rows=1, cols=len(sel), subplot_titles=sel)
            for i, f in enumerate(sel):
                fig.add_trace(go.Histogram(x=df[f], nbinsx=60, marker_color="#4c78a8",
                                           showlegend=False), row=1, col=i + 1)
            fig.update_layout(height=380, title_text="Feature distributions (all cleaned songs)")
            st.plotly_chart(fig, width="stretch")
        st.markdown(
            """Right-skewed (`speechiness`, `instrumentalness`, `liveness`) = niche repertoires
            (rap/spoken-word, instrumental, live) kept on purpose: they are real music, not errors.
            Only *impossible* values (0 BPM, 0 ms) were removed."""
        )

    with tab2:
        cols = FEATS + ["duration_ms", "popularity"]
        corr = df[cols].corr().round(2)
        corr.columns = [FEATURE_LABELS.get(c, c) for c in corr.columns]
        corr.index = list(corr.columns)
        fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu",
                        aspect="auto", title="Correlation matrix (Pearson)")
        fig.update_layout(height=560)
        st.plotly_chart(fig, width="stretch")
        c = METRICS["correlations"]
        st.markdown(
            f"""**Headline correlations (computed, not assumed):** energy↔loudness
            **{c['energy~loudness']:+.2f}**, energy↔acousticness **{c['energy~acousticness']:+.2f}**,
            danceability↔valence **{c['danceability~valence']:+.2f}**, while tempo↔danceability is
            **{c['tempo~danceability']:+.2f}** — fast does not mean danceable in this dataset."""
        )

    with tab3:
        st.dataframe(TABLES.get("descriptive_stats", df[FEATS].describe()))

# ======================================================================== PCA
elif page == "PCA":
    st.header("Principal Component Analysis")
    vt = TABLES["pca_variance"]
    evr = METRICS["pca"]["explained_variance_ratio"]
    cum = np.cumsum(evr)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=vt["component"], y=100 * vt["explained_variance_ratio"],
                name="explained variance", marker_color="#4c78a8")
    fig.add_scatter(x=vt["component"], y=100 * cum, name="cumulative",
                    mode="lines+markers", line=dict(color="#e45756", width=2.5),
                    secondary_y=True)
    fig.add_hline(y=90, line=dict(dash="dash", color="grey"), secondary_y=True)
    fig.update_layout(title=f"Scree plot — {METRICS['pca']['n_for_90']} components reach 90% variance",
                      height=440)
    fig.update_yaxes(title_text="explained variance (%)", secondary_y=False)
    fig.update_yaxes(title_text="cumulative (%)", range=[0, 105], secondary_y=True)
    st.plotly_chart(fig, width="stretch")

    left, right = st.columns([3, 2])
    with left:
        loads = TABLES["pca_loadings"].set_index("Unnamed: 0" if "Unnamed: 0"
                                                 in TABLES["pca_loadings"].columns
                                                 else TABLES["pca_loadings"].columns[0])
        loads.index = [i if str(i).startswith("PC") else f"PC{int(i) + 1}" for i in loads.index]
        loads = loads.iloc[:4]
        loads.columns = [FEATURE_LABELS.get(c_, c_) for c_ in loads.columns]
        figl = px.imshow(loads, text_auto=".2f", zmin=-0.8, zmax=0.8,
                         color_continuous_scale="RdBu", aspect="auto",
                         title="Loadings of the first 4 components")
        figl.update_layout(height=360)
        st.plotly_chart(figl, width="stretch")
    with right:
        tl = METRICS["pca"]["top_loadings"]
        st.markdown(
            f"""**What the components mean** (from the loadings):

* **PC1 — production intensity** ({100*evr[0]:.1f}%): loudness {tl['PC1']['loudness']:+.2f},
  energy {tl['PC1']['energy']:+.2f}, acousticness {tl['PC1']['acousticness']:+.2f}
* **PC2 — rhythmic positivity** ({100*evr[1]:.1f}%): danceability {tl['PC2']['danceability']:+.2f},
  valence {tl['PC2']['valence']:+.2f}
* **PC3 — human presence** ({100*evr[2]:.1f}%): liveness {tl['PC3']['liveness']:+.2f},
  speechiness {tl['PC3']['speechiness']:+.2f}

**PCA's role here:** visualisation + noise-filtered input for t-SNE + a robustness check.
The primary clustering ran on the original 9-D standardised space (ARI between the two
clusterings: **{METRICS['space_agreement']['ari_original_vs_pca_space']}**)."""
        )

# ================================================================== CLUSTERING
elif page == "Clustering":
    st.header("K-Means Model Selection & Diagnostics")
    ks = TABLES["kmeans_search"]
    ksp = TABLES["kmeans_search_pca_space"]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_scatter(x=ks["k"], y=ks["inertia"], mode="lines+markers",
                    name="inertia", line=dict(color="#4c78a8", width=2.5))
    fig.add_vline(x=K, line=dict(dash="dash", color="#e45756"))
    fig.add_annotation(x=K, y=ks["inertia"].min(), text=f"chosen K = {K}",
                       showarrow=True, arrowcolor="#e45756", font=dict(color="#e45756"))
    fig.update_layout(title="Elbow plot — inertia vs K", height=400)
    fig.update_xaxes(title_text="K", dtick=1)
    fig.update_yaxes(title_text="inertia (WCSS)")
    st.plotly_chart(fig, width="stretch")

    fig = go.Figure()
    fig.add_scatter(x=ks["k"], y=ks["silhouette"], mode="lines+markers", name="original 9-D space",
                    line=dict(color="#4c78a8", width=2.5))
    fig.add_scatter(x=ksp["k"], y=ksp["silhouette"], mode="lines+markers", name="PCA space (7 comps)",
                    line=dict(color="#f58518", width=2, dash="dash"))
    fig.add_vline(x=K, line=dict(dash="dash", color="#e45756"))
    fig.update_layout(title="Silhouette vs K — K=2 is the trivial loud/quiet split; K=7 is the "
                            "interpretable optimum", height=400)
    fig.update_xaxes(title_text="K", dtick=1)
    fig.update_yaxes(title_text="silhouette (fixed 10k sample)")
    st.plotly_chart(fig, width="stretch")

    st.markdown(
        f"""**Why K = {K}:** silhouette local maximum among interpretable K
        ({ks.loc[ks['k'] == K, 'silhouette'].iloc[0]:.3f}), the inertia elbow (marginal gain
        collapses after K=7), the PCA-space search agrees
        ({ksp.loc[ksp['k'] == K, 'silhouette'].iloc[0]:.3f}), and the seven groups have crisp
        musical identities (see Cluster Explorer)."""
    )

    st.subheader("Cluster fingerprints (z-scores vs the whole dataset)")
    zp = TABLES["cluster_zprofiles"].set_index("cluster")
    zp.columns = [FEATURE_LABELS.get(c_, c_) for c_ in zp.columns]
    figz = px.imshow(zp, text_auto="+.2f", color_continuous_scale="RdBu", zmin=-3, zmax=3,
                     aspect="auto", title="Positive = above average, negative = below")
    figz.update_layout(height=420)
    st.plotly_chart(figz, width="stretch")

    st.subheader("Clusters in the PCA plane")
    st.plotly_chart(cluster_scatter_2d(df["pc1"], df["pc2"], df["cluster"],
                                       f"PC1 ({100*evr0:.1f}% var.)" if (evr0 := METRICS['pca']['explained_variance_ratio'][0]) else "PC1",
                                       f"PC2 ({100*METRICS['pca']['explained_variance_ratio'][1]:.1f}% var.)",
                                       "K-Means clusters projected on the first two principal components"),
                   width="stretch")

# ======================================================================= TSNE
elif page == "t-SNE":
    st.header("t-SNE Visualisation")
    st.markdown(
        f"""{len(TSNE):,}-song fixed sample · input = 7-component PCA · perplexity
        {METRICS['tsne']['perplexity']} · seed {settings.SEED}.
        **Trustworthiness (k=5): {METRICS['tsne']['trustworthiness_k5']}** — local neighbourhoods
        are preserved almost perfectly. t-SNE is used strictly for visualisation here; the
        clustering itself ran on the original standardised space."""
    )
    color_by = st.radio("Colour by", ["cluster", "track_genre", "energy"], horizontal=True)
    plot_df = TSNE.copy()
    if color_by == "cluster":
        plot_df["cluster_name"] = plot_df["cluster"].map(NICE)
        color_col = "cluster_name"
    else:
        color_col = color_by
    fig = px.scatter(plot_df, x="tsne_x", y="tsne_y", color=color_col,
                     color_discrete_sequence=CLUSTER_COLORS if color_by == "cluster"
                     else px.colors.qualitative.Light24,
                     labels={"tsne_x": "t-SNE dim 1", "tsne_y": "t-SNE dim 2"},
                     opacity=0.6, title=f"t-SNE map coloured by {color_by}")
    fig.update_traces(marker=dict(size=5), marker_line_width=0)
    fig.update_layout(height=650, legend_font_size=10)
    st.plotly_chart(fig, width="stretch")
    if color_by == "cluster":
        st.markdown(
            f"""**Reading:** the spoken-word (3) and quiet-ambient (5) pockets detach as islands;
            the four large mainstream clusters form contiguous gradient regions — the visual
            counterpart of DBSCAN's finding that the music cloud is a continuum.
            2-D silhouette of the true labels: t-SNE
            {METRICS['tsne']['silhouette_of_clusters_in_2d_tsne']} vs PCA plane
            {METRICS['tsne']['silhouette_of_clusters_in_2d_pca']}."""
        )

# ============================================================ CLUSTER EXPLORER
elif page == "Cluster Explorer":
    st.header("Cluster Explorer")
    csel = st.selectbox("Cluster", sorted(CLUSTER_NAMES),
                        format_func=lambda c: f"{c} · {CLUSTER_NAMES[c]}")
    sub = df[df["cluster"] == csel]
    prof = TABLES["cluster_profiles"].set_index("cluster").loc[csel]
    zp = TABLES["cluster_zprofiles"].set_index("cluster").loc[csel]
    pop = TABLES["popularity_by_cluster"].set_index("cluster").loc[csel]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Songs", f"{int(prof['n_songs']):,}")
    m2.metric("Share of dataset", f"{prof['share_pct']:.1f}%")
    m3.metric("Mean popularity", f"{pop['mean']:.1f}")
    m4.metric("Median popularity", f"{pop['median']:.0f}")
    m5.metric("Silhouette (cluster mean)",
              f"{[r for r in METRICS['per_cluster_silhouette'] if r['cluster'] == csel][0]['mean']:.3f}")

    left, right = st.columns([1, 1])
    with left:
        s = TABLES["cluster_zprofiles"].set_index("cluster").loc[csel]
        zd = pd.DataFrame({"feature": [FEATURE_LABELS.get(f, f) for f in s.index],
                           "z": s.values})
        zd["color"] = np.where(zd["z"] >= 0, "above average", "below average")
        figb = px.bar(zd, x="z", y="feature", orientation="h", color="color",
                      color_discrete_map={"above average": "#e45756", "below average": "#4c78a8"},
                      title="Feature fingerprint (global z-scores)",
                      labels={"z": "cluster mean (σ)"})
        figb.update_layout(height=420, yaxis=dict(categoryorder="total ascending"))
        st.plotly_chart(figb, width="stretch")
    with right:
        gd = TABLES["cluster_genre_distribution"]
        gd = gd[gd["cluster"] == csel].sort_values("share_pct", ascending=True).tail(10)
        figg = px.bar(gd, x="share_pct", y="genre", orientation="h",
                      title="Top genres inside this cluster (post-hoc)",
                      labels={"share_pct": "% of cluster"})
        figg.update_traces(marker_color=PAL.get(csel, "#4c78a8"))
        figg.update_layout(height=420)
        st.plotly_chart(figg, width="stretch")

    st.subheader("Songs that define this cluster")
    reps = TABLES["representative_songs"]
    reps = reps[reps["cluster"] == csel]
    t1, t2 = st.tabs(["Most typical (closest to centroid)", "Most popular"])
    with t1:
        st.dataframe(t1r := reps[reps["type"] == "centroid-typical"][
            ["track_name", "artists", "track_genre", "distance_to_centroid"]].reset_index(drop=True),
                     width="stretch")
    with t2:
        st.dataframe(reps[reps["type"] == "most-popular"][
            ["track_name", "artists", "track_genre"]].reset_index(drop=True),
                     width="stretch")

# ============================================================== SONG EXPLORER
elif page == "Song Explorer":
    st.header("Song Explorer & Similar Songs")
    st.markdown(
        """Pick any song: see its cluster, how its audio features compare with the dataset, and the
        **10 most similar songs** by Euclidean distance in the same standardised 9-feature space the
        clustering uses. This is a content-based lookup — not a production recommender (no listening
        history, no context, no popularity logic)."""
    )
    rec = build_recommender()
    q = st.text_input("Search by track name or artist", value="Comedy", key="song_query")
    hits = rec.search(q, limit=25) if q else pd.DataFrame()
    if len(hits):
        options = {f"{r.track_name} — {r.artists} ({r.track_genre}, pop {r.popularity})": i
                   for i, r in hits.iterrows()}
        pick = st.selectbox("Matches", list(options.keys()))
        rid = options[pick]
        song = rec.df.iloc[rid]

        m1, m2, m3 = st.columns(3)
        m1.metric("Cluster", f"{song['cluster']} · {CLUSTER_NAMES.get(int(song['cluster']), '')[:34]}")
        m2.metric("Popularity", f"{int(song['popularity'])}")
        m3.metric("Cluster share in dataset", f"{100 * (df['cluster'] == song['cluster']).mean():.1f}%")

        left, right = st.columns([1, 1])
        with left:
            profz = rec.feature_zprofile(rid)
            profz["feature"] = profz["feature"].map(lambda f: FEATURE_LABELS.get(f, f))
            figp = px.bar(profz, x="z_vs_dataset", y="feature", orientation="h",
                          title="This song vs the whole dataset (z-scores)",
                          labels={"z_vs_dataset": "standard deviations"})
            figp.update_traces(marker_color="#4c78a8")
            figp.update_layout(height=400, yaxis=dict(categoryorder="total ascending"))
            st.plotly_chart(figp, width="stretch")
        with right:
            st.subheader("Audio features (raw)")
            raw = pd.DataFrame({"feature": [FEATURE_LABELS.get(f, f) for f in FEATS],
                                "value": [song[f] for f in FEATS]}).set_index("feature")
            st.table(raw.style.format("{:.3f}"))

        st.subheader(f"10 songs most similar to “{song['track_name']}”")
        sim = rec.recommend(rid, n=10)
        st.dataframe(sim[["track_name", "artists", "track_genre", "popularity",
                          "euclidean_distance", "cluster", "same_cluster"]],
                     width="stretch", hide_index=True)
        st.caption("Same-cluster songs share the discovered archetype; occasional cross-cluster "
                   "neighbours are boundary songs living between two archetypes.")
    else:
        st.info("Type a track name or artist to search the catalogue.")

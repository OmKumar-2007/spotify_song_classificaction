"""Content-based song similarity / recommendation.

Given a query song we retrieve its standardised feature vector and return the
nearest songs in Euclidean distance - the same geometry K-Means optimises, so
the recommender is consistent with the clustering story.

Explicitly NOT a production recommender:
    * audio features only (no collaborative filtering, no listening history,
      no context/sequencing, no freshness or popularity logic)
    * works only for songs inside this dataset (no out-of-sample transform
      for new tracks without fetching their Spotify audio features)
    * brute-force exact search (fine at ~90k rows; use FAISS/HNSW at scale)
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src import settings


class SongRecommender:
    """K-nearest-neighbour lookup in the standardised audio-feature space."""

    def __init__(self, features: Optional[List[str]] = None, n_neighbors: int = 51):
        self.features = list(features or settings.CLUSTERING_FEATURES)
        self.n_neighbors = n_neighbors
        self.scaler: Optional[StandardScaler] = None
        self.X: Optional[np.ndarray] = None
        self.nn: Optional[NearestNeighbors] = None
        self.df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame, labels_col: str = "cluster") -> "SongRecommender":
        """Standardise the audio features and build the neighbour index."""
        self.df = df.reset_index(drop=True).copy()
        self.scaler = StandardScaler().fit(self.df[self.features])
        self.X = self.scaler.transform(self.df[self.features])
        self.nn = NearestNeighbors(n_neighbors=min(self.n_neighbors, len(self.df)),
                                   metric="euclidean", algorithm="brute")
        self.nn.fit(self.X)
        self._labels_col = labels_col if labels_col in self.df.columns else None
        return self

    # --------------------------------------------------------------- search
    def search(self, query: str, limit: int = 15) -> pd.DataFrame:
        """Case-insensitive substring search over track name and artist."""
        q = query.lower().strip()
        mask = (
            self.df["track_name"].str.lower().str.contains(q, na=False)
            | self.df["artists"].str.lower().str.contains(q, na=False)
        )
        hits = self.df.loc[mask, ["track_name", "artists", "album_name",
                                  "track_genre", "popularity"]].head(limit)
        hits.index.name = "row_index"
        return hits

    # ------------------------------------------------------------ recommend
    def recommend(self, row_index: int, n: int = 10) -> pd.DataFrame:
        """Top-n most similar songs to ``df.iloc[row_index]`` (self excluded)."""
        dist, idx = self.nn.kneighbors(self.X[row_index:row_index + 1], n_neighbors=n + 1)
        dist, idx = dist[0], idx[0]
        keep = idx != row_index
        dist, idx = dist[keep][:n], idx[keep][:n]
        out = self.df.iloc[idx][
            ["track_name", "artists", "album_name", "track_genre", "popularity"]
        ].copy()
        out["euclidean_distance"] = np.round(dist, 3)
        out["similarity"] = np.round(1 / (1 + dist), 3)
        if self._labels_col:
            out["cluster"] = self.df.iloc[idx][self._labels_col].values
            out["same_cluster"] = out["cluster"] == self.df.iloc[row_index][self._labels_col]
        out.index.name = "row_index"
        return out.reset_index(drop=True)

    # -------------------------------------------------------------- profile
    def feature_zprofile(self, row_index: int) -> pd.DataFrame:
        """Song's features as z-scores vs the whole dataset + vs its cluster mean."""
        row = self.X[row_index]
        global_mean = np.zeros(len(self.features))
        global_std = np.ones(len(self.features))
        prof = pd.DataFrame({
            "feature": self.features,
            "z_vs_dataset": np.round((row - global_mean) / global_std, 3),
        })
        if self._labels_col:
            c = self.df.iloc[row_index][self._labels_col]
            cmask = self.df[self._labels_col] == c
            cluster_mean = self.X[cmask.values].mean(axis=0)
            cluster_std = self.X[cmask.values].std(axis=0)
            prof["z_vs_cluster"] = np.round((row - cluster_mean) / np.where(cluster_std == 0, 1, cluster_std), 3)
        return prof

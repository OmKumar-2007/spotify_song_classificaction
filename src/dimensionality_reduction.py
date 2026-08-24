"""PCA helpers: fitting, variance accounting, loadings and projections.

PCA is used here for three distinct purposes which we keep separate:
    1. noise reduction / compact representation (keep enough components to
       explain a chosen share of variance),
    2. 2-D visualisation of the clustering,
    3. as a *comparison* clustering space - we explicitly test whether
       K-Means in the PCA space differs from K-Means in the original space
       instead of assuming one is better.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src import settings


def fit_pca(
    X_scaled: np.ndarray,
    n_components: Optional[int] = None,
    seed: int = settings.SEED,
) -> PCA:
    """Fit PCA on standardised data.

    ``n_components=None`` keeps all components (= number of features) so the
    scree plot shows the full eigenvalue spectrum.
    """
    pca = PCA(n_components=n_components, random_state=seed, svd_solver="full")
    pca.fit(X_scaled)
    return pca


def variance_table(pca: PCA) -> pd.DataFrame:
    """Per-component eigenvalues, explained variance ratio and cumulative share."""
    evr = pca.explained_variance_ratio_
    return pd.DataFrame({
        "component": [f"PC{i + 1}" for i in range(len(evr))],
        "eigenvalue": pca.explained_variance_,
        "explained_variance_ratio": evr,
        "cumulative_explained_variance": np.cumsum(evr),
    })


def n_components_for_variance(pca: PCA, threshold: float = settings.PCA_VARIANCE_THRESHOLD) -> int:
    """Smallest number of components whose cumulative variance >= threshold."""
    cum = np.cumsum(pca.explained_variance_ratio_)
    return int(np.searchsorted(cum, threshold) + 1)


def loadings_table(pca: PCA, feature_names: List[str]) -> pd.DataFrame:
    """Eigenvector coefficients: how each original feature loads on each PC.

    Rows are principal components, columns are the original standardised
    features. Large |value| = the feature strongly defines that direction.
    """
    loadings = pca.components_.T  # shape: (n_features, n_components)
    return pd.DataFrame(
        loadings.T,
        index=[f"PC{i + 1}" for i in range(loadings.shape[1])],
        columns=feature_names,
    )


def project(pca: PCA, X_scaled: np.ndarray, n_components: Optional[int] = None) -> np.ndarray:
    """Project data into the first ``n_components`` PCA dimensions."""
    Z = pca.transform(X_scaled)
    return Z if n_components is None else Z[:, :n_components]


def top_loadings(loadings: pd.DataFrame, pc: str, k: int = 3) -> pd.Series:
    """The k original features with the largest absolute loading on a PC."""
    return loadings.loc[pc].reindex(loadings.loc[pc].abs().sort_values(ascending=False).index)[:k]

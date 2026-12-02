"""Temporary one-hot representation for mixed-table nearest-neighbor filling."""

import hashlib

import numpy as np
from sklearn.impute import KNNImputer


class _MixedKNNInitializer:
    """Return original-width data after neighbor voting in one-hot space.

    Numerical differences are squared; a categorical mismatch contributes one.
    Distances average over shared original variables, rather than dummy columns.
    Only originally observed values are donors. Tied votes use a row-local seed,
    so transform is repeatable and independent of batching and row ordering.
    """

    def __init__(self, categorical_columns=(), n_neighbors=1, random_state=0, device="cpu"):
        self.categorical_columns = tuple(sorted(categorical_columns))
        self.n_neighbors = n_neighbors
        self.random_state = random_state
        self.device = device

    def fit_transform(self, X):
        self.X_ = X.copy()
        self.observed_ = ~np.isnan(X)
        self.support_ = {j: np.unique(X[self.observed_[:, j], j]) for j in self.categorical_columns}
        if not self.categorical_columns and self.device == "cpu":
            self.numeric_ = KNNImputer(n_neighbors=self.n_neighbors, keep_empty_features=True).fit(
                X
            )
            return self.numeric_.transform(X)
        self.embedded_, self.available_ = self._encode(X)
        return self.transform(X)

    def _encode(self, X):
        blocks = []
        available = ~np.isnan(X)
        for j in range(X.shape[1]):
            if j in self.support_:
                support = self.support_[j]
                # Unknown observed labels cannot act as known levels in distance
                # comparisons. The original observed value is still preserved.
                available[:, j] &= np.isin(X[:, j], support)
                block = (X[:, j, None] == support[None, :]).astype(float)
                block /= np.sqrt(2.0)
                block[~available[:, j]] = np.nan
            else:
                block = X[:, j, None]
            blocks.append(block)
        return np.concatenate(blocks, axis=1), available

    def transform(self, X):
        if self.device.startswith("cuda"):
            from ._rapids import transform_gpu

            return transform_gpu(self, X)
        if not self.categorical_columns:
            return self.numeric_.transform(X)
        output = X.copy()
        embedded, available = self._encode(X)
        train_valid = (~np.isnan(self.embedded_)).astype(float)
        train_zero = np.nan_to_num(self.embedded_, nan=0.0)
        train_squared = train_zero**2
        # Bound distance storage independently of the number of query rows.
        for start in range(0, len(X), 256):
            stop = min(start + 256, len(X))
            query = embedded[start:stop]
            query_valid = (~np.isnan(query)).astype(float)
            query_zero = np.nan_to_num(query, nan=0.0)
            squared = (
                (query_zero**2) @ train_valid.T
                + query_valid @ train_squared.T
                - 2 * query_zero @ train_zero.T
            )
            shared = available[start:stop].astype(float) @ self.available_.astype(float).T
            distances = np.full(squared.shape, np.inf)
            np.divide(np.maximum(squared, 0), shared, out=distances, where=shared > 0)
            # Ignore FP64 cancellation noise when genuinely equal distances
            # are computed through different CPU/GPU matrix multiplication.
            np.round(distances, decimals=14, out=distances)
            for offset, row in enumerate(range(start, stop)):
                key = np.asarray(X[row], dtype="<f8").tobytes()
                seed = int.from_bytes(hashlib.sha256(key).digest()[:4], "little")
                rng = np.random.RandomState((seed + self.random_state) % (2**32))
                for j in np.flatnonzero(np.isnan(X[row])):
                    donors = np.flatnonzero(self.observed_[:, j])
                    if not len(donors):
                        output[row, j] = 0.0
                        continue
                    finite = donors[np.isfinite(distances[offset, donors])]
                    if len(finite):
                        # Stable sorting gives the same neighbors to all dummies
                        # in a block, including ties in neighbor distance.
                        order = np.argsort(distances[offset, finite], kind="stable")
                        donors = finite[order[: self.n_neighbors]]
                    # No shared observations: use all observed donors, yielding
                    # the numerical mean or empirical category frequencies.
                    values = self.X_[donors, j]
                    if j in self.support_:
                        support = self.support_[j]
                        votes = (values[:, None] == support[None, :]).mean(axis=0)
                        tied = np.flatnonzero(np.isclose(votes, votes.max(), rtol=1e-7, atol=1e-12))
                        output[row, j] = support[rng.choice(tied)]
                    else:
                        output[row, j] = values.mean()
        return output

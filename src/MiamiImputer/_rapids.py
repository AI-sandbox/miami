"""Lazy RAPIDS initialization backend; CPU installations do not import CUDA."""

import hashlib

import numpy as np


def _load_rapids(device):
    try:
        import cupy as cp
        from cuml import using_output_type
        from cuml.metrics import nan_euclidean_distances
    except (ImportError, OSError) as exc:
        raise ImportError(
            f"device={device!r} requires RAPIDS cuML and CuPy for GPU initialization. "
            "Install CUDA-compatible packages using https://docs.rapids.ai/install/ "
            "or select device='cpu'."
        ) from exc
    ordinal = int(device.partition(":")[2] or 0)
    try:
        count = cp.cuda.runtime.getDeviceCount()
        if ordinal >= count:
            raise RuntimeError(f"GPU ordinal {ordinal} requested, but {count} GPUs are visible")
        with cp.cuda.Device(ordinal):
            cp.zeros(1)
    except Exception as exc:
        raise RuntimeError(f"Cannot initialize requested device={device!r}: {exc}") from exc
    return cp, using_output_type, nan_euclidean_distances, ordinal


def transform_gpu(initializer, X):
    """Compute missing-aware distances, select donors and aggregate on the GPU.

    The host stores fitted observations for portable pickling. Each transform
    transfers them once, processes bounded query batches, and returns NumPy data.
    Only categorical vote decoding and seeded tie breaking happen on the CPU.
    """
    cp, using_output_type, nan_euclidean_distances, ordinal = _load_rapids(initializer.device)
    output = X.copy()
    embedded, available = initializer._encode(X)
    with cp.cuda.Device(ordinal), using_output_type("cupy"):
        train = cp.asarray(initializer.embedded_, dtype=cp.float64)
        train_valid = (~cp.isnan(train)).astype(cp.float64)
        train_available = cp.asarray(initializer.available_, dtype=cp.float64)
        train_values = cp.asarray(initializer.X_, dtype=cp.float64)
        # Avoid an n_query x n_training allocation. Allow ~32 MiB for each
        # distance-sized temporary; the backend needs several such buffers.
        batch_size = max(1, min(256, (32 * 1024**2) // max(8 * len(train), 1)))
        for start in range(0, len(X), batch_size):
            stop = min(start + batch_size, len(X))
            if not np.isnan(X[start:stop]).any():
                continue
            query = cp.asarray(embedded[start:stop], dtype=cp.float64)
            distances = cp.asarray(nan_euclidean_distances(query, train, squared=True))
            shared = cp.asarray(available[start:stop], dtype=cp.float64) @ train_available.T
            if initializer.categorical_columns:
                # cuML scales by expanded dimensions / shared dummy columns.
                # Undo that and normalize by shared original variables instead.
                expanded_shared = (~cp.isnan(query)).astype(cp.float64) @ train_valid.T
                distances *= expanded_shared / train.shape[1]
                distances /= cp.maximum(shared, 1)
            else:
                distances /= train.shape[1]
            distances = cp.where((shared > 0) & cp.isfinite(distances), distances, cp.inf)
            distances = cp.round(distances, decimals=14)
            # Keep RNG streams identical to the CPU path: one stream per row,
            # consumed in original feature order only for categorical fills.
            row_rngs = []
            for row in range(start, stop):
                key = np.asarray(X[row], dtype="<f8").tobytes()
                seed = int.from_bytes(hashlib.sha256(key).digest()[:4], "little")
                row_rngs.append(np.random.RandomState((seed + initializer.random_state) % (2**32)))
            for j in range(X.shape[1]):
                rows = np.flatnonzero(np.isnan(X[start:stop, j]))
                if not len(rows):
                    continue
                donors = np.flatnonzero(initializer.observed_[:, j])
                if not len(donors):
                    output[start + rows, j] = 0.0
                    continue
                gpu_rows = cp.asarray(rows)
                gpu_donors = cp.asarray(donors)
                subset = distances[gpu_rows[:, None], gpu_donors[None, :]]
                k = min(initializer.n_neighbors, len(donors))
                order = cp.argsort(subset, axis=1, kind="stable")[:, :k]
                valid = cp.isfinite(cp.take_along_axis(subset, order, axis=1))
                values = train_values[gpu_donors[order], j]
                counts = valid.sum(axis=1)
                if j in initializer.support_:
                    support = initializer.support_[j]
                    gpu_support = cp.asarray(support)
                    codes = cp.searchsorted(gpu_support, values)
                    votes = cp.zeros((len(rows), len(support)), dtype=cp.float64)
                    cp.add.at(votes, (cp.arange(len(rows))[:, None], codes), valid)
                    fallback = cp.bincount(
                        cp.searchsorted(gpu_support, train_values[gpu_donors, j]),
                        minlength=len(support),
                    )
                    votes = cp.where(
                        counts[:, None] > 0,
                        votes / cp.maximum(counts[:, None], 1),
                        fallback[None, :] / len(donors),
                    )
                    for offset, vote in zip(rows, cp.asnumpy(votes)):
                        tied = np.flatnonzero(np.isclose(vote, vote.max(), rtol=1e-7, atol=1e-12))
                        output[start + offset, j] = support[row_rngs[offset].choice(tied)]
                else:
                    means = cp.where(valid, values, 0).sum(axis=1) / cp.maximum(counts, 1)
                    means = cp.where(counts > 0, means, train_values[gpu_donors, j].mean())
                    output[start + rows, j] = cp.asnumpy(means)
    return output

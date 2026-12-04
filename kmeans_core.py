import numpy as np


def assign_and_partial_sums(chunk, centers):
    """Assign each point of `chunk` to its nearest center.
    Returns (sums (k,d), counts (k,) int64, inertia float)."""
    chunk = np.asarray(chunk, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    k, d = centers.shape
    # squared distances: |x|^2 - 2 x.c + |c|^2  -> (m, k)
    d2 = (
        (chunk ** 2).sum(axis=1)[:, None]
        - 2.0 * chunk @ centers.T
        + (centers ** 2).sum(axis=1)[None, :]
    )
    np.maximum(d2, 0.0, out=d2)
    labels = d2.argmin(axis=1)
    inertia = float(d2[np.arange(len(chunk)), labels].sum())
    counts = np.bincount(labels, minlength=k).astype(np.int64)
    sums = np.empty((k, d), dtype=np.float64)
    for j in range(d):
        sums[:, j] = np.bincount(labels, weights=chunk[:, j], minlength=k)
    return sums, counts, inertia


def combine_partials(partials):
    """Sum partials IN THE GIVEN ORDER (order = chunk order, so all modes
    add floats in the same order and get identical results)."""
    sums, counts, inertia = None, None, 0.0
    for s, c, i in partials:
        if sums is None:
            sums, counts = s.copy(), c.copy()
        else:
            sums += s
            counts += c
        inertia += i
    return sums, counts, inertia


def update_centers(partials, old_centers):
    """New centers from the partials of one iteration.
    Empty cluster -> keeps its old center. Returns (new_centers, inertia, counts)."""
    sums, counts, inertia = combine_partials(partials)
    new = old_centers.copy()
    nz = counts > 0
    new[nz] = sums[nz] / counts[nz][:, None]
    return new, inertia, counts


def has_converged(old, new, tol):
    """Stop rule used in all modes: total squared center shift <= tol."""
    return float(((new - old) ** 2).sum()) <= tol

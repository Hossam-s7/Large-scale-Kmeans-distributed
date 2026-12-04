"""Initial centers (Person 1). The SAME centers must be given to all 3 modes."""
import numpy as np


def init_random(X, k, seed=0):
    """k distinct random points of X."""
    if k > len(X):
        raise ValueError("k cannot exceed number of points")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=k, replace=False)
    return X[idx].astype(np.float64, copy=True)


def init_kmeanspp(X, k, seed=0):
    """k-means++ seeding (written by us, no sklearn)."""
    if k > len(X):
        raise ValueError("k cannot exceed number of points")
    rng = np.random.default_rng(seed)
    n = len(X)
    centers = np.empty((k, X.shape[1]), dtype=np.float64)
    centers[0] = X[rng.integers(n)]
    d2 = ((X - centers[0]) ** 2).sum(axis=1)
    for i in range(1, k):
        total = d2.sum()
        if total <= 0:  # all remaining points coincide with chosen centers
            centers[i] = X[rng.integers(n)]
        else:
            centers[i] = X[rng.choice(n, p=d2 / total)]
        d2 = np.minimum(d2, ((X - centers[i]) ** 2).sum(axis=1))
    return centers


def get_init_centers(X, k, method="random", seed=0):
    if method == "random":
        return init_random(X, k, seed)
    if method in ("kmeans++", "kmeanspp"):
        return init_kmeanspp(X, k, seed)
    raise ValueError(f"unknown init method: {method}")

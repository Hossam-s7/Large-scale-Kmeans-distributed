"""Dataset generation / loading (Person 1). All arrays are float64."""
import numpy as np

SIZES = {"10K": 10_000, "100K": 100_000, "1M": 1_000_000}


def generate_blobs(n, k=5, d=2, seed=42, cluster_std=1.0, center_box=(-10.0, 10.0)):
    """Synthetic Gaussian blobs, fully determined by `seed`.
    Returns X of shape (n, d), dtype float64."""
    if n < 1:
        raise ValueError("n must be >= 1")
    rng = np.random.default_rng(seed)
    true_centers = rng.uniform(center_box[0], center_box[1], size=(k, d))
    labels = rng.integers(0, k, size=n)
    X = true_centers[labels] + rng.normal(0.0, cluster_std, size=(n, d))
    return np.ascontiguousarray(X, dtype=np.float64)


def load_csv(path, delimiter=",", skip_header=None):
    """Load numeric CSV (rows = points). Header row is auto-skipped if non-numeric."""
    if skip_header is None:
        with open(path) as f:
            first = f.readline().strip().split(delimiter)
        try:
            [float(v) for v in first]
            skip_header = 0
        except ValueError:
            skip_header = 1
    X = np.loadtxt(path, delimiter=delimiter, skiprows=skip_header, dtype=np.float64, ndmin=2)
    if not np.isfinite(X).all():
        raise ValueError("CSV contains NaN/inf values")
    return np.ascontiguousarray(X)


def save_csv(X, path):
    np.savetxt(path, X, delimiter=",")

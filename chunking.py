"""Split data into chunks (Person 1). Last chunk may be smaller."""
import numpy as np


def chunk_ranges(n, chunk_size):
    """List of (start, end) covering [0, n) exactly once, in order."""
    if n < 0:
        raise ValueError("n must be >= 0")
    if chunk_size is None or chunk_size <= 0 or chunk_size >= n:
        return [(0, n)] if n > 0 else []
    return [(s, min(s + chunk_size, n)) for s in range(0, n, chunk_size)]


def split_chunks(X, chunk_size):
    """Chunks as views (no copy) of X, in order."""
    return [X[s:e] for s, e in chunk_ranges(len(X), chunk_size)]

"""Sequential K-Means: one process, no parallelism (reference result)."""
import time
import numpy as np
from chunking import chunk_ranges
from kmeans_core import assign_and_partial_sums, update_centers, has_converged


def run_kmeans(X, init_centers, k, max_iter=100, tol=1e-8,
               n_workers=1, chunk_size=None, scheduling="static"):
    """Team-agreed signature. n_workers/scheduling are ignored here.
    chunk_size is used only so partial sums are added in the same order
    as the parallel modes (-> identical results)."""
    X = np.asarray(X, dtype=np.float64)
    centers = np.asarray(init_centers, dtype=np.float64).copy()
    if centers.shape[0] != k:
        raise ValueError("init_centers must have k rows")
    ranges = chunk_ranges(len(X), chunk_size)

    tasks, iteration_times = [], []
    t0 = time.perf_counter()
    iterations, inertia = 0, 0.0
    for it in range(1, max_iter + 1):
        ti = time.perf_counter()
        partials = []
        for c, (s, e) in enumerate(ranges):
            ts = time.perf_counter()
            partials.append(assign_and_partial_sums(X[s:e], centers))
            tasks.append({"task_id": f"it{it}_c{c}", "worker_id": 0,
                          "start": ts - t0, "end": time.perf_counter() - t0,
                          "status": "done"})
        new_centers, inertia, _ = update_centers(partials, centers)
        done = has_converged(centers, new_centers, tol)
        centers = new_centers
        iterations = it
        iteration_times.append(time.perf_counter() - ti)
        if done:
            break
    return {"centers": centers, "iterations": iterations, "inertia": inertia,
            "total_time": time.perf_counter() - t0,
            "iteration_times": iteration_times, "tasks": tasks}

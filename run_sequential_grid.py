"""Sequential experiment grid: sizes x K, 3 repetitions -> sequential_results.csv"""
import csv, os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from data import generate_blobs, SIZES
from init import get_init_centers
from sequential import run_kmeans

SEED, REPS, CHUNK = 42, 3, 10_000
rows = []
for name, n in SIZES.items():
    X = generate_blobs(n, k=10, seed=SEED)
    for k in (3, 5, 10):
        init = get_init_centers(X, k, "random", SEED)
        for rep in range(REPS):
            r = run_kmeans(X, init, k, max_iter=100, tol=1e-8, chunk_size=CHUNK)
            rows.append(dict(mode="sequential", size=name, n=n, k=k, rep=rep,
                             workers=1, chunk_size=CHUNK, time=r["total_time"],
                             iterations=r["iterations"], inertia=r["inertia"]))
            print(rows[-1])
with open("sequential_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

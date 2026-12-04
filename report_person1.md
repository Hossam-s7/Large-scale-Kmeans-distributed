# Person 1 – Report sections

## 2. Introduction
K-Means partitions N numerical points into K clusters by minimizing the sum of squared distances
to the cluster centers. With up to 1,000,000 points and many iterations, the distance computation
(N x K per iteration) dominates the run time. Each point is assigned independently of the others,
so the work can be split into chunks and processed in parallel, which motivates the multi-core
and distributed implementations.

## 3.1 Algorithm and work division (Sequential reference)
1. Generate/load data (float64); choose K initial centers (random or k-means++, fixed seed) —
   the same centers are given to all three modes.
2. For each chunk: compute squared distances to all centers, assign each point to the nearest
   center, and return partial results: per-cluster sum of points, per-cluster count, and the
   chunk inertia (`assign_and_partial_sums`).
3. Combine the partials in chunk order (`update_centers`): new center = sum / count.
   An empty cluster keeps its previous center.
4. Stop when the total squared center shift <= `tol` or after `max_iter` iterations.

Data is cut into consecutive chunks of `chunk_size` points; the last chunk may be smaller, and
every point belongs to exactly one chunk. Partial sums are always added in chunk order, so all
modes perform the same floating-point operations in the same order and give identical results.
The reported inertia is the one measured during the last assignment step.

## Tests (Person 1)
| Test | Result |
|---|---|
| Final centers/inertia match sklearn KMeans (same init), 3 configs | Pass |
| Chunk size not dividing N: no point lost or duplicated (counts sum to N) | Pass |
| Chunked run == unchunked run (centers, iterations) | Pass |
| Smallest (10K) and largest (1M) dataset; tiny dataset (3 points) | Pass |
| Empty cluster keeps old center | Pass |
| Seeded data/init reproducible; CSV round trip | Pass |

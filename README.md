# Large-Scale K-Means Clustering (Sequential, Multi-Core & Distributed)

A Python application that implements K-Means clustering from scratch and compares three execution modes (Sequential, Multi-core via multiprocessing, and Distributed via Dask) on datasets up to 1,000,000 points.

## Project Structure
* data.py – Synthetic dataset generation (10K, 100K, 1M) and CSV loading/saving (float64).
* init.py – Deterministic initial center selection (random and k-means++).
* chunking.py – Memory-view data chunking utilities.
* kmeans_core.py – Shared distance computation, partial sums aggregation, and center updates.
* sequential.py – Single-process reference implementation (run_kmeans).
* run_sequential_grid.py – Benchmark runner for the sequential baseline (sequential_results.csv).
* test_person1.py – Unit tests verifying correctness against scikit-learn and edge cases.
* multicore.py – *(Person 2)* Multi-core implementation (static / dynamic scheduling).
* distributed_dask.py – *(Person 3)* Distributed Dask implementation with fault tolerance.
* monitor.py / metrics.py / charts.py / export.py – *(Person 4)* Performance monitoring, metrics, and visualization.
* gui/ & main.py – *(Person 5)* Desktop GUI and application entry point.

## Setup
`bash
pip install numpy scikit-learn dask distributed psutil matplotlib

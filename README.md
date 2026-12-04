# Large-Scale K-Means Clustering

Distributed Processing final project.

## About the Project

This project implements the **K-Means clustering algorithm from scratch** (NumPy only) and runs it on datasets
of up to **1,000,000 points** in three execution modes:

1. **Sequential**: one process, no parallelism. This is the reference result.
2. **Multi-core**: the data is split into chunks processed by several CPU processes (`multiprocessing`).
3. **Distributed**: the chunks are processed by workers using Dask Distributed.

The application measures execution time, speedup, efficiency, CPU/RAM usage and chunk-size effects,
compares the three modes with charts, and exports the results as CSV.

**How K-Means works here:**

1. Generate or load the points and choose K initial centers (the same centers for all modes).
2. Split the data into chunks. For each chunk, assign every point to its nearest center and return
   partial results (sum of points and count per cluster).
3. Combine the partial results (in chunk order) to compute the new centers.
4. Repeat until the centers stop changing or the maximum number of iterations is reached.

## Project Structure

```
.
├── data.py                 # Generate synthetic data or load a CSV
├── init.py                 # Initial centers (random / k-means++)
├── chunking.py             # Split the data into chunks
├── kmeans_core.py          # Shared K-Means maths (used by all modes)
├── sequential.py           # Sequential mode (reference result)
├── run_sequential_grid.py  # Sequential experiments -> sequential_results.csv
├── test_person1.py         # Tests for the parts above
├── requirements.txt        # Python libraries
├── .gitignore
└── README.md
```

Other modules (multi-core, Dask, monitoring, charts, GUI) are added by their owners.

## Team

| Member | Role |
|---|---|
| 1 Hossam | Algorithm, data and sequential mode |
| 2 Marwan | Multi-core, scheduling and load balancing |
| 3 Ahmed Nabil| Distributed (Dask) and fault tolerance |
| 4 Ahmed Elsayed | Monitoring, metrics and charts |
| 5 Zyad | GUI, integration and delivery |

## Setup in VS Code

1. **Open the project**: `File > Open Folder` and choose the project folder.
2. **Open the terminal**: `Terminal > New Terminal`.
3. **(Optional) Create a virtual environment**:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
   Then select it with `Ctrl+Shift+P` > `Python: Select Interpreter`.
4. **Install the libraries**:
   ```
   py -m pip install -r requirements.txt
   ```
   If `py` is not recognized, use `python` instead.
5. **Run the tests**:
   ```
   py test_person1.py
   ```
   The output should end with `OK`.
6. **Run the sequential experiments**:
   ```
   py run_sequential_grid.py
   ```
   Results are saved in `sequential_results.csv`.

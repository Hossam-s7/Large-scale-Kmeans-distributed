import os, tempfile, unittest
import numpy as np
from data import generate_blobs, load_csv, save_csv
from init import get_init_centers
from chunking import chunk_ranges, split_chunks
from kmeans_core import assign_and_partial_sums, update_centers
from sequential import run_kmeans


class T(unittest.TestCase):
    def test_sklearn_match(self):
        from sklearn.cluster import KMeans
        for n, k in [(10_000, 3), (100_000, 5), (100_000, 10)]:
            X = generate_blobs(n, k=k, seed=1)
            init = get_init_centers(X, k, "random", seed=7)
            r = run_kmeans(X, init, k, max_iter=300, tol=1e-12, chunk_size=10_000)
            sk = KMeans(n_clusters=k, init=init, n_init=1, max_iter=300,
                        tol=0, algorithm="lloyd").fit(X)
            np.testing.assert_allclose(r["centers"], sk.cluster_centers_, rtol=1e-6, atol=1e-6)
            self.assertAlmostEqual(r["inertia"] / sk.inertia_, 1.0, places=6)
            self.assertLessEqual(abs(r["iterations"] - sk.n_iter_), 2)

    def test_uneven_chunks_no_loss_no_dup(self):
        for n, cs in [(10, 3), (1000, 7), (10_000, 100), (5, 1000), (1, 1), (100, 100)]:
            r = chunk_ranges(n, cs)
            idx = np.concatenate([np.arange(s, e) for s, e in r])
            np.testing.assert_array_equal(idx, np.arange(n))
            self.assertEqual(sum(len(c) for c in split_chunks(np.zeros((n, 2)), cs)), n)

    def test_counts_sum_to_n(self):
        X = generate_blobs(10_007, k=4, seed=3)
        init = get_init_centers(X, 4, "kmeans++", 3)
        parts = [assign_and_partial_sums(X[s:e], init) for s, e in chunk_ranges(len(X), 333)]
        self.assertEqual(sum(p[1].sum() for p in parts), len(X))

    def test_chunked_equals_unchunked(self):
        X = generate_blobs(50_001, k=5, seed=5)
        init = get_init_centers(X, 5, "random", 5)
        a = run_kmeans(X, init, 5, chunk_size=None)
        b = run_kmeans(X, init, 5, chunk_size=1_000)
        np.testing.assert_allclose(a["centers"], b["centers"], rtol=1e-9)
        self.assertEqual(a["iterations"], b["iterations"])

    def test_smallest_and_largest(self):
        for n in (10_000, 1_000_000):
            X = generate_blobs(n, k=3, seed=0)
            init = get_init_centers(X, 3, "random", 0)
            r = run_kmeans(X, init, 3, max_iter=50, chunk_size=50_000)
            self.assertEqual(r["centers"].shape, (3, 2))
            self.assertTrue(np.isfinite(r["inertia"]))

    def test_tiny(self):
        X = generate_blobs(3, k=3, seed=0)
        r = run_kmeans(X, X.copy(), 3)
        self.assertEqual(r["iterations"], 1)

    def test_empty_cluster_keeps_old_center(self):
        X = np.array([[0., 0.], [0.1, 0.], [0., 0.1]])
        init = np.array([[0., 0.], [100., 100.]])
        new, _, counts = update_centers([assign_and_partial_sums(X, init)], init)
        self.assertEqual(counts[1], 0)
        np.testing.assert_array_equal(new[1], init[1])

    def test_reproducible(self):
        np.testing.assert_array_equal(generate_blobs(1000, seed=9), generate_blobs(1000, seed=9))
        X = generate_blobs(1000, seed=9)
        for m in ("random", "kmeans++"):
            np.testing.assert_array_equal(get_init_centers(X, 4, m, 1), get_init_centers(X, 4, m, 1))

    def test_csv_roundtrip(self):
        X = generate_blobs(100, d=3, seed=2)
        p = os.path.join(tempfile.mkdtemp(), "x.csv")
        save_csv(X, p)
        np.testing.assert_allclose(load_csv(p), X)


if __name__ == "__main__":
    unittest.main(verbosity=2)

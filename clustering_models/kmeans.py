"""K-means clustering implemented with NumPy only."""

from __future__ import annotations

import numpy as np


class KMeansNumpy:
    """Lloyd/EM-style K-means estimator with repeated random initialization."""

    def __init__(
        self,
        n_clusters: int,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | None = None,
        n_init: int = 10,
    ) -> None:
        if n_clusters <= 0 or max_iter <= 0 or n_init <= 0 or tol < 0:
            raise ValueError("invalid K-means parameter")
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.n_init = n_init

    @staticmethod
    def _validate_X(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) == 0 or not np.all(np.isfinite(X)):
            raise ValueError("X must be a non-empty finite 2-D array")
        return X

    @staticmethod
    def _squared_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
        return np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)

    def _updated_centers(
        self, X: np.ndarray, labels: np.ndarray, distances: np.ndarray
    ) -> np.ndarray:
        centers = np.empty((self.n_clusters, X.shape[1]), dtype=float)
        empty_clusters: list[int] = []
        for cluster in range(self.n_clusters):
            points = X[labels == cluster]
            if len(points):
                centers[cluster] = points.mean(axis=0)
            else:
                empty_clusters.append(cluster)

        if empty_clusters:
            closest_distance = distances[np.arange(len(X)), labels]
            candidates = np.argsort(closest_distance)[::-1]
            used: set[int] = set()
            for cluster in empty_clusters:
                point_index = next(index for index in candidates if int(index) not in used)
                used.add(int(point_index))
                centers[cluster] = X[point_index]
        return centers

    def _run_single(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, float, list[float]]:
        indexes = rng.choice(len(X), size=self.n_clusters, replace=False)
        centers = X[indexes].copy()
        history: list[float] = []

        for _ in range(self.max_iter):
            distances = self._squared_distances(X, centers)
            labels = np.argmin(distances, axis=1)
            updated_centers = self._updated_centers(X, labels, distances)
            updated_distances = self._squared_distances(X, updated_centers)
            updated_labels = np.argmin(updated_distances, axis=1)
            inertia = float(updated_distances[np.arange(len(X)), updated_labels].sum())
            history.append(inertia)
            shift = float(np.linalg.norm(updated_centers - centers))
            centers = updated_centers
            if shift <= self.tol or (
                len(history) > 1 and abs(history[-2] - history[-1]) <= self.tol
            ):
                break

        distances = self._squared_distances(X, centers)
        labels = np.argmin(distances, axis=1)
        inertia = float(distances[np.arange(len(X)), labels].sum())
        history[-1] = inertia
        return centers, labels, inertia, history

    def fit(self, X: np.ndarray) -> "KMeansNumpy":
        X = self._validate_X(X)
        if len(X) < self.n_clusters:
            raise ValueError("n_clusters cannot exceed number of samples")
        rng = np.random.default_rng(self.random_state)
        runs = [self._run_single(X, rng) for _ in range(self.n_init)]
        centers, labels, inertia, history = min(runs, key=lambda result: result[2])
        self.cluster_centers_ = centers
        self.labels_ = labels
        self.inertia_ = inertia
        self.inertia_history_ = np.asarray(history)
        self.n_iter_ = len(history)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("fit must be called before predict")
        X = self._validate_X(X)
        return np.argmin(self._squared_distances(X, self.cluster_centers_), axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_

"""Synthetic datasets used in the clustering assignments."""

from __future__ import annotations

import numpy as np


MEANS = np.array([[2.0, 2.0], [8.0, 3.0], [3.0, 6.0]])
IDENTITY_COV = np.eye(2)


def generate_gaussian_dataset(
    means: np.ndarray,
    covariances: np.ndarray,
    sizes: np.ndarray | list[int],
    random_state: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate labeled points from several multivariate Gaussian clusters."""
    means = np.asarray(means, dtype=float)
    covariances = np.asarray(covariances, dtype=float)
    sizes = np.asarray(sizes, dtype=int)
    if means.ndim != 2 or covariances.shape != (
        len(means),
        means.shape[1],
        means.shape[1],
    ):
        raise ValueError("means and covariances must describe matching clusters")
    if sizes.shape != (len(means),) or np.any(sizes <= 0):
        raise ValueError("sizes must contain a positive size for every cluster")

    rng = np.random.default_rng(random_state)
    samples = [
        rng.multivariate_normal(mean, covariance, size=size)
        for mean, covariance, size in zip(means, covariances, sizes)
    ]
    labels = [np.full(size, index, dtype=int) for index, size in enumerate(sizes)]
    return np.vstack(samples), np.concatenate(labels)


def generate_assignment_datasets(
    random_state: int | None = 42,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return the three datasets specified for the K-means assignments.

    Assignment 2 uses the agreed interpretation: cluster sizes 1200/200/1000,
    for a total of 2400 observations.
    """
    seeds = np.random.default_rng(random_state).integers(0, 2**32 - 1, size=3)
    identity_covariances = np.repeat(IDENTITY_COV[None, :, :], 3, axis=0)
    stretched_covariances = identity_covariances.copy()
    stretched_covariances[2] = np.diag([10.0, 1.0])

    return {
        "A1": generate_gaussian_dataset(
            MEANS, identity_covariances, [200, 200, 200], int(seeds[0])
        ),
        "A2": generate_gaussian_dataset(
            MEANS, identity_covariances, [1200, 200, 1000], int(seeds[1])
        ),
        "A3": generate_gaussian_dataset(
            MEANS, stretched_covariances, [200, 200, 200], int(seeds[2])
        ),
    }

"""Plotting helpers for the notebook report."""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Ellipse


def plot_clusters(
    X: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray | None = None,
    ax: plt.Axes | None = None,
    title: str | None = None,
) -> plt.Axes:
    """Draw a two-dimensional labeled scatter plot and optional centers."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=10, alpha=0.6)
    if centers is not None:
        ax.scatter(
            centers[:, 0],
            centers[:, 1],
            marker="X",
            c="crimson",
            s=130,
            edgecolor="white",
            linewidth=1,
            label="Tam cum",
        )
        ax.legend()
    ax.set_title(title or "Phan cum")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    return ax


def plot_convergence(
    values: np.ndarray | list[float],
    ylabel: str,
    ax: plt.Axes | None = None,
    title: str = "Qua trinh hoi tu",
) -> plt.Axes:
    """Plot an iterative objective history."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 3))
    iterations = np.arange(1, len(values) + 1)
    ax.plot(iterations, values, marker="o", linewidth=1.5)
    ax.set_title(title)
    ax.set_xlabel("Vong lap")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    return ax


def plot_seed_inertias(
    seeds: list[int], inertias: list[float], ax: plt.Axes | None = None
) -> plt.Axes:
    """Show final K-means inertia across initial random seeds."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3))
    ax.bar([str(seed) for seed in seeds], inertias, color="steelblue")
    ax.set_title("Anh huong cua khoi tao ngau nhien")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Inertia cuoi")
    return ax


def add_covariance_ellipses(
    means: np.ndarray,
    covariances: np.ndarray,
    ax: plt.Axes,
    n_std: float = 2.0,
) -> plt.Axes:
    """Overlay Gaussian covariance ellipses on a two-dimensional plot."""
    for mean, covariance in zip(means, covariances):
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]
        angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
        ellipse = Ellipse(
            xy=mean,
            width=2 * n_std * np.sqrt(eigenvalues[0]),
            height=2 * n_std * np.sqrt(eigenvalues[1]),
            angle=angle,
            fill=False,
            edgecolor="crimson",
            linewidth=2,
        )
        ax.add_patch(ellipse)
    return ax

from pathlib import Path

import numpy as np

from clustering_models import (
    GaussianMixtureNumpy,
    KMeansNumpy,
    generate_assignment_datasets,
    remove_background_gmm,
)
from clustering_models.datasets import MEANS, generate_gaussian_dataset


def test_assignment_datasets_have_expected_sizes_and_labels():
    datasets = generate_assignment_datasets(random_state=42)
    expected_counts = {
        "A1": [200, 200, 200],
        "A2": [1200, 200, 1000],
        "A3": [200, 200, 200],
    }
    for name, counts in expected_counts.items():
        X, y = datasets[name]
        assert X.shape == (sum(counts), 2)
        assert np.array_equal(np.bincount(y), counts)


def test_stretched_assignment_covariance_is_reflected_in_sample():
    covariance = np.array([np.eye(2), np.eye(2), np.diag([10.0, 1.0])])
    X, y = generate_gaussian_dataset(MEANS, covariance, [4000, 4000, 4000], 10)
    variances = np.var(X[y == 2], axis=0)
    assert variances[0] > 7 * variances[1]


def test_kmeans_converges_reproducibly_and_handles_empty_clusters():
    X = np.vstack([np.zeros((12, 2)), np.ones((12, 2))])
    first = KMeansNumpy(3, random_state=7, n_init=2).fit(X)
    second = KMeansNumpy(3, random_state=7, n_init=2).fit(X)
    assert np.all(np.diff(first.inertia_history_) <= 1e-10)
    assert np.isfinite(first.cluster_centers_).all()
    assert np.isclose(first.inertia_, second.inertia_)
    assert np.array_equal(first.labels_, second.labels_)


def test_gmm_responsibilities_and_likelihood_are_valid():
    X, _ = generate_assignment_datasets(5)["A1"]
    model = GaussianMixtureNumpy(
        n_components=3, random_state=8, n_init=2, max_iter=100
    ).fit(X)
    responsibility = model.predict_proba(X)
    assert np.allclose(responsibility.sum(axis=1), 1.0)
    assert np.isclose(model.weights_.sum(), 1.0)
    assert np.isfinite(model.covariances_).all()
    assert np.all(np.linalg.det(model.covariances_) > 0)
    assert np.all(np.diff(model.log_likelihood_history_) >= -1e-7)


def test_cow_segmentation_writes_foreground_outputs(tmp_path):
    image_path = Path(__file__).parents[1] / "data" / "cow.jpg"
    result = remove_background_gmm(
        image_path, output_dir=tmp_path, sample_size=4000, random_state=2
    )
    assert result["mask"].shape == (196, 300)
    assert result["foreground_rgba"].shape == (196, 300, 4)
    assert 0 < np.count_nonzero(result["mask"]) < result["mask"].size
    assert (tmp_path / "cow_mask.png").exists()
    assert (tmp_path / "cow_foreground.png").exists()

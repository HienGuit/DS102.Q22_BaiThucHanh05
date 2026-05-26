"""Gaussian mixture model trained by expectation-maximization using NumPy."""

from __future__ import annotations

import numpy as np


class GaussianMixtureNumpy:
    """Full-covariance Gaussian mixture with stable log-domain E steps."""

    def __init__(
        self,
        n_components: int,
        max_iter: int = 200,
        tol: float = 1e-4,
        reg_covar: float = 1e-6,
        random_state: int | None = None,
        n_init: int = 1,
    ) -> None:
        if (
            n_components <= 0
            or max_iter <= 0
            or n_init <= 0
            or tol < 0
            or reg_covar <= 0
        ):
            raise ValueError("invalid Gaussian mixture parameter")
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state
        self.n_init = n_init

    @staticmethod
    def _validate_X(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) == 0 or not np.all(np.isfinite(X)):
            raise ValueError("X must be a non-empty finite 2-D array")
        return X

    @staticmethod
    def _logsumexp(values: np.ndarray, axis: int = 1) -> np.ndarray:
        maximum = np.max(values, axis=axis, keepdims=True)
        return np.squeeze(
            maximum + np.log(np.sum(np.exp(values - maximum), axis=axis, keepdims=True)),
            axis=axis,
        )

    def _initialize(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        means = X[rng.choice(len(X), self.n_components, replace=False)].copy()
        covariance = np.atleast_2d(np.cov(X, rowvar=False))
        covariance = covariance + self.reg_covar * np.eye(X.shape[1])
        covariances = np.repeat(covariance[None, :, :], self.n_components, axis=0)
        weights = np.full(self.n_components, 1.0 / self.n_components)
        return weights, means, covariances

    def _estimate_log_gaussian_prob(
        self, X: np.ndarray, means: np.ndarray, covariances: np.ndarray
    ) -> np.ndarray:
        n_features = X.shape[1]
        probabilities = np.empty((len(X), self.n_components))
        constant = n_features * np.log(2.0 * np.pi)
        for index, (mean, covariance) in enumerate(zip(means, covariances)):
            sign, log_determinant = np.linalg.slogdet(covariance)
            if sign <= 0:
                raise np.linalg.LinAlgError("covariance is not positive definite")
            difference = X - mean
            precision = np.linalg.inv(covariance)
            quadratic = np.einsum("ij,jk,ik->i", difference, precision, difference)
            probabilities[:, index] = -0.5 * (constant + log_determinant + quadratic)
        return probabilities

    def _e_step(
        self,
        X: np.ndarray,
        weights: np.ndarray,
        means: np.ndarray,
        covariances: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        weighted_log_prob = self._estimate_log_gaussian_prob(X, means, covariances)
        weighted_log_prob += np.log(np.maximum(weights, np.finfo(float).tiny))
        log_prob_norm = self._logsumexp(weighted_log_prob)
        responsibilities = np.exp(weighted_log_prob - log_prob_norm[:, None])
        return float(log_prob_norm.sum()), responsibilities

    def _m_step(
        self, X: np.ndarray, responsibilities: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        effective_counts = responsibilities.sum(axis=0) + 10.0 * np.finfo(float).eps
        weights = effective_counts / len(X)
        weights /= weights.sum()
        means = (responsibilities.T @ X) / effective_counts[:, None]
        covariances = np.empty((self.n_components, X.shape[1], X.shape[1]))
        for index in range(self.n_components):
            difference = X - means[index]
            weighted_difference = responsibilities[:, index, None] * difference
            covariance = weighted_difference.T @ difference / effective_counts[index]
            covariances[index] = covariance + self.reg_covar * np.eye(X.shape[1])
        return weights, means, covariances

    def _run_single(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
        weights, means, covariances = self._initialize(X, rng)
        history: list[float] = []
        for _ in range(self.max_iter):
            _, responsibilities = self._e_step(X, weights, means, covariances)
            weights, means, covariances = self._m_step(X, responsibilities)
            likelihood, _ = self._e_step(X, weights, means, covariances)
            history.append(likelihood)
            if len(history) > 1 and abs(history[-1] - history[-2]) <= self.tol:
                break
        return weights, means, covariances, history

    def fit(self, X: np.ndarray) -> "GaussianMixtureNumpy":
        X = self._validate_X(X)
        if len(X) < self.n_components:
            raise ValueError("n_components cannot exceed number of samples")
        rng = np.random.default_rng(self.random_state)
        runs = [self._run_single(X, rng) for _ in range(self.n_init)]
        weights, means, covariances, history = max(
            runs, key=lambda result: result[3][-1]
        )
        self.weights_ = weights
        self.means_ = means
        self.covariances_ = covariances
        self.log_likelihood_history_ = np.asarray(history)
        self.n_iter_ = len(history)
        self.lower_bound_ = history[-1]
        self.labels_ = self.predict(X)
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "weights_"):
            raise RuntimeError("fit must be called before score_samples")
        X = self._validate_X(X)
        weighted_log_prob = self._estimate_log_gaussian_prob(
            X, self.means_, self.covariances_
        ) + np.log(np.maximum(self.weights_, np.finfo(float).tiny))
        return self._logsumexp(weighted_log_prob)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "weights_"):
            raise RuntimeError("fit must be called before predict_proba")
        X = self._validate_X(X)
        _, responsibilities = self._e_step(
            X, self.weights_, self.means_, self.covariances_
        )
        return responsibilities

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

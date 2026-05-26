"""Background filtering for cow.jpg with a color Gaussian mixture model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .gmm import GaussianMixtureNumpy


def _border_pixels(labels: np.ndarray, width: int) -> np.ndarray:
    border_mask = np.zeros(labels.shape, dtype=bool)
    border_mask[:width, :] = True
    border_mask[-width:, :] = True
    border_mask[:, :width] = True
    border_mask[:, -width:] = True
    return labels[border_mask]


def remove_background_gmm(
    image_path: str | Path,
    output_dir: str | Path = "outputs",
    n_components: int = 4,
    border_width: int = 5,
    min_border_fraction: float = 0.05,
    sample_size: int | None = 15000,
    random_state: int | None = 42,
) -> dict[str, object]:
    """Remove green border-connected color components using GMM predictions."""
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    pixels = rgb.reshape(-1, 3).astype(float) / 255.0

    rng = np.random.default_rng(random_state)
    if sample_size is not None and sample_size < len(pixels):
        training_pixels = pixels[
            rng.choice(len(pixels), size=sample_size, replace=False)
        ]
    else:
        training_pixels = pixels
    model = GaussianMixtureNumpy(
        n_components=n_components,
        max_iter=100,
        tol=1e-3,
        reg_covar=1e-5,
        n_init=2,
        random_state=random_state,
    ).fit(training_pixels)

    labels = model.predict(pixels).reshape(rgb.shape[:2])
    border = _border_pixels(labels, border_width)
    border_fractions = np.bincount(border, minlength=n_components) / len(border)
    green_components = (model.means_[:, 1] > model.means_[:, 0]) & (
        model.means_[:, 1] > model.means_[:, 2]
    )
    background_components = np.flatnonzero(
        green_components & (border_fractions >= min_border_fraction)
    )
    if len(background_components) == 0:
        background_components = np.array([int(np.argmax(border_fractions))])

    foreground_mask = ~np.isin(labels, background_components)
    mask = (foreground_mask.astype(np.uint8) * 255)
    rgba = np.dstack((rgb, mask))
    preview = rgb.copy()
    preview[~foreground_mask] = 255

    output_dir.mkdir(parents=True, exist_ok=True)
    mask_path = output_dir / "cow_mask.png"
    foreground_path = output_dir / "cow_foreground.png"
    preview_path = output_dir / "cow_foreground_preview.png"
    Image.fromarray(mask).save(mask_path)
    Image.fromarray(rgba).save(foreground_path)
    Image.fromarray(preview).save(preview_path)
    return {
        "image": rgb,
        "mask": mask,
        "foreground_rgba": rgba,
        "preview": preview,
        "labels": labels,
        "model": model,
        "background_components": background_components,
        "border_fractions": border_fractions,
        "mask_path": mask_path,
        "foreground_path": foreground_path,
        "preview_path": preview_path,
    }

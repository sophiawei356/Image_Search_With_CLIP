"""Matplotlib visualization utilities for dataset samples, search results, and confusion matrices."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
from PIL import Image

from src.search import SearchResult


def _finalize_figure(figure: Any, output_path: str | Path | None, show: bool) -> Any:
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(figure)
    return figure


def plot_sample_grid(
    sample_records: Sequence[tuple[int, Image.Image, int]],
    class_descriptions: Sequence[str],
    output_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """Plot a horizontal grid of sample dataset images with class labels."""
    if not sample_records:
        raise ValueError("sample_records must not be empty")

    count = len(sample_records)
    figure, axes = plt.subplots(1, count, figsize=(3.2 * count, 3.5), squeeze=False)
    for axis, (sample_index, image, label) in zip(axes.ravel(), sample_records):
        axis.imshow(image)
        axis.set_title(f"{label}: {class_descriptions[label]}", fontsize=9)
        axis.set_xlabel(f"dataset index {sample_index}")
        axis.axis("off")

    figure.suptitle(f"Tiny-ImageNet validation samples from {count} classes")
    figure.tight_layout()
    return _finalize_figure(figure, output_path=output_path, show=show)


def plot_search_results(
    results: Sequence[SearchResult | dict[str, Any]],
    title: str,
    query_image: Image.Image | None = None,
    output_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """Plot ranked image search results with optional query image panel."""
    if not results:
        raise ValueError("results must not be empty")
    if query_image is not None and not isinstance(query_image, Image.Image):
        raise TypeError("query_image must be a PIL image or None")

    panel_count = len(results) + int(query_image is not None)
    figure, axes = plt.subplots(1, panel_count, figsize=(3.4 * panel_count, 3.8), squeeze=False)
    flat_axes = axes.ravel()
    result_offset = 0

    if query_image is not None:
        flat_axes[0].imshow(query_image.convert("RGB"))
        flat_axes[0].set_title("Query image")
        flat_axes[0].axis("off")
        result_offset = 1

    for rank, result in enumerate(results, start=1):
        axis = flat_axes[result_offset + rank - 1]
        image = result.image if isinstance(result, SearchResult) else result["image"]
        class_name = result.class_name if isinstance(result, SearchResult) else result["class_name"]
        score = result.score if isinstance(result, SearchResult) else result["score"]
        axis.imshow(image)
        axis.set_title(f"#{rank} {class_name}\ncosine similarity: {score:.3f}", fontsize=9)
        axis.axis("off")

    figure.suptitle(title)
    figure.tight_layout()
    return _finalize_figure(figure, output_path=output_path, show=show)


def plot_confusion_matrix(
    normalized_confusion_matrix: Any,
    output_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """Plot a row-normalized zero-shot confusion matrix heatmap."""
    matrix = (
        normalized_confusion_matrix.detach().cpu().numpy()
        if hasattr(normalized_confusion_matrix, "detach")
        else normalized_confusion_matrix
    )
    figure, axis = plt.subplots(figsize=(9, 8))
    confusion_image = axis.imshow(matrix, cmap="magma", vmin=0, vmax=1)
    axis.set_title("Row-normalized zero-shot confusion matrix")
    axis.set_xlabel("Predicted class index")
    axis.set_ylabel("True class index")
    figure.colorbar(confusion_image, ax=axis, label="Fraction of class images")
    figure.tight_layout()
    return _finalize_figure(figure, output_path=output_path, show=show)

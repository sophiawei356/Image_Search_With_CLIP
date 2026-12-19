"""Text-to-image and image-to-image retrieval engine over CLIP embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
from PIL import Image

from src.data import as_rgb_pil
from src.model import CLIPEncoder


@dataclass(frozen=True)
class SearchResult:
    """Single ranked image search hit."""

    index: int
    score: float
    image: Image.Image
    label: int
    class_name: str

    def to_dict(self) -> dict[str, Any]:
        """Convert to a plain dictionary representation."""
        return {
            "index": self.index,
            "score": self.score,
            "image": self.image,
            "label": self.label,
            "class_name": self.class_name,
        }


class ImageSearchEngine:
    """Cosine-similarity image retrieval engine backed by pre-extracted CLIP embeddings."""

    def __init__(
        self,
        dataset: Sequence[tuple[Any, int]],
        image_embeddings: torch.Tensor,
        image_labels: torch.Tensor,
        class_descriptions: Sequence[str],
        encoder: CLIPEncoder,
    ) -> None:
        if len(image_embeddings) != len(dataset) or len(image_labels) != len(dataset):
            raise RuntimeError(
                "The embedding index does not match the dataset size "
                f"(dataset={len(dataset)}, embeddings={len(image_embeddings)}, labels={len(image_labels)})."
            )
        self.dataset = dataset
        self.image_embeddings = image_embeddings.cpu()
        self.image_labels = image_labels.cpu()
        self.class_descriptions = list(class_descriptions)
        self.encoder = encoder

    def validate_top_k(self, top_k: int) -> int:
        """Validate the requested number of ranked search results.

        Args:
            top_k: Number of results to return from the image index.

        Returns:
            int: The validated ``top_k`` value.

        Raises:
            TypeError: If ``top_k`` is not an integer or is a boolean.
            ValueError: If ``top_k`` is outside the indexed-image range.
        """
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an integer")
        if not 1 <= top_k <= len(self.image_embeddings):
            raise ValueError(f"top_k must be between 1 and {len(self.image_embeddings)}")
        return top_k

    def build_results(self, scores: torch.Tensor, top_k: int) -> list[SearchResult]:
        """Convert per-image similarity scores into ranked ``SearchResult`` objects."""
        top_k = self.validate_top_k(top_k)
        if scores.ndim != 1 or len(scores) != len(self.image_embeddings):
            raise ValueError("scores must contain one value per indexed image")

        top_scores, top_indices = torch.topk(scores.cpu(), k=top_k)
        results: list[SearchResult] = []
        for score, index in zip(top_scores, top_indices):
            dataset_index = int(index.item())
            image, _ = self.dataset[dataset_index]
            label = int(self.image_labels[dataset_index].item())
            results.append(
                SearchResult(
                    index=dataset_index,
                    score=float(score.item()),
                    image=as_rgb_pil(image),
                    label=label,
                    class_name=self.class_descriptions[label],
                )
            )
        return results

    def search_by_text(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Retrieve indexed images that best match a natural-language query."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("query must not be empty")
        top_k = self.validate_top_k(top_k)

        query_embedding = self.encoder.encode_texts([cleaned], batch_size=1)
        scores = (self.image_embeddings @ query_embedding.T).squeeze(1)
        return self.build_results(scores, top_k)

    def search_by_image(self, query_image: Image.Image, top_k: int = 5) -> list[SearchResult]:
        """Retrieve indexed images that are visually similar to a query image."""
        if not isinstance(query_image, Image.Image):
            raise TypeError("query_image must be a PIL image")
        top_k = self.validate_top_k(top_k)

        query_embedding = self.encoder.encode_image(query_image)
        scores = (self.image_embeddings @ query_embedding.T).squeeze(1)
        return self.build_results(scores, top_k)


def summarize_results(results: Sequence[SearchResult | dict[str, Any]]) -> str:
    """Create a concise textual summary of ranked search results."""
    if not results:
        return "No results were returned."

    def _get(item: SearchResult | dict[str, Any], key: str) -> Any:
        return getattr(item, key) if isinstance(item, SearchResult) else item[key]

    class_names = ", ".join(_get(item, "class_name") for item in results)
    scores = [float(_get(item, "score")) for item in results]
    return (
        f"Retrieved classes: {class_names}. "
        f"Similarity range: {min(scores):.3f} to {max(scores):.3f}."
    )

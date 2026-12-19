"""CLIP model loading, feature extraction, prompt ensembling, and index persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F
from PIL import Image

from src.config import (
    SearchConfig,
    V1_PROMPT_TEMPLATES,
    V2_ALIAS_PROMPT_TEMPLATES,
    V2_PROMPT_TEMPLATES,
)
from src.data import as_rgb_pil


def resolve_device(preferred: str | torch.device | None = None) -> torch.device:
    """Select the PyTorch execution device (CUDA -> MPS -> CPU by default).

    Args:
        preferred: Optional explicit device string or ``torch.device``.

    Returns:
        torch.device: The resolved device.
    """
    if preferred is not None:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _extract_feature_tensor(output: Any) -> torch.Tensor:
    """Normalize Hugging Face CLIP outputs across transformers versions."""
    if isinstance(output, torch.Tensor):
        return output
    return output.pooler_output


def build_class_prompts(
    class_descriptions: Sequence[str],
    class_aliases: Sequence[Sequence[str]] | None = None,
    use_prompt_ensemble: bool = True,
    prompt_templates: Sequence[str] = V2_PROMPT_TEMPLATES,
    alias_prompt_templates: Sequence[str] = V2_ALIAS_PROMPT_TEMPLATES,
) -> tuple[list[str], list[int], list[int]]:
    """Build text prompts and class-ID mappings for zero-shot classification.

    When ``use_prompt_ensemble`` is ``False`` (V1 baseline behavior), generates one
    prompt per class using ``prompt_templates[0]`` and the full class description.
    When ``True`` (V2 behavior), generates primary-name prompts with ``prompt_templates``
    plus secondary alias prompts with ``alias_prompt_templates``.

    Returns:
        tuple[list[str], list[int], list[int]]:
            ``(class_prompts, prompt_class_ids, class_prompt_counts)``.
    """
    if not class_descriptions:
        raise ValueError("class_descriptions must not be empty")
    if not prompt_templates:
        raise ValueError("prompt_templates must not be empty")

    class_prompts: list[str] = []
    prompt_class_ids: list[int] = []
    class_prompt_counts: list[int] = []

    if not use_prompt_ensemble:
        template = prompt_templates[0] if prompt_templates else V1_PROMPT_TEMPLATES[0]
        for class_id, description in enumerate(class_descriptions):
            class_prompts.append(template.format(description))
            prompt_class_ids.append(class_id)
            class_prompt_counts.append(1)
        return class_prompts, prompt_class_ids, class_prompt_counts

    for class_id, description in enumerate(class_descriptions):
        if class_aliases is not None and class_id < len(class_aliases) and class_aliases[class_id]:
            aliases = [str(a).strip(" ,") for a in class_aliases[class_id] if str(a).strip(" ,")]
        else:
            aliases = [alias.strip() for alias in description.split(",") if alias.strip()]
        if not aliases:
            aliases = [description.strip()]

        prompts_for_class = [template.format(aliases[0]) for template in prompt_templates]
        for alias in aliases[1:]:
            prompts_for_class.extend(template.format(alias) for template in alias_prompt_templates)

        class_prompts.extend(prompts_for_class)
        prompt_class_ids.extend([class_id] * len(prompts_for_class))
        class_prompt_counts.append(len(prompts_for_class))

    return class_prompts, prompt_class_ids, class_prompt_counts


class CLIPEncoder:
    """Wrapper around a Hugging Face CLIP model and processor for image/text encoding."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        device: torch.device,
        model_name: str = "custom",
        use_horizontal_flip_tta: bool = True,
    ) -> None:
        self.model = model
        self.processor = processor
        self.device = torch.device(device)
        self.model_name = model_name
        self.use_horizontal_flip_tta = bool(use_horizontal_flip_tta)

    @classmethod
    def from_config(cls, config: SearchConfig) -> "CLIPEncoder":
        """Load a pre-trained CLIP model and processor using a ``SearchConfig``."""
        from transformers import CLIPModel, CLIPProcessor

        torch.manual_seed(config.seed)
        device = resolve_device(config.device)
        processor = CLIPProcessor.from_pretrained(config.model_name)
        model = CLIPModel.from_pretrained(config.model_name).to(device)
        model.eval()
        return cls(
            model=model,
            processor=processor,
            device=device,
            model_name=config.model_name,
            use_horizontal_flip_tta=config.use_horizontal_flip_tta,
        )

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.model.parameters())

    @property
    def projection_dim(self) -> int | None:
        config = getattr(self.model, "config", None)
        return getattr(config, "projection_dim", None)

    def extract_image_embeddings(
        self,
        dataset: Sequence[tuple[Any, int]],
        batch_size: int = 32,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract L2-normalized CLIP image features in memory-efficient batches.

        Args:
            dataset: Indexable dataset whose items are ``(image, label)`` pairs.
            batch_size: Positive integer number of dataset images per batch.
            progress_callback: Optional callback invoked as ``(processed, total)``.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Normalized CPU embeddings ``(N, D)``
                and integer CPU labels ``(N,)``.

        Raises:
            TypeError: If ``batch_size`` is not an integer or is a boolean.
            ValueError: If ``batch_size`` is not positive or ``dataset`` is empty.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an integer")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        dataset_size = len(dataset)
        if dataset_size == 0:
            raise ValueError("dataset must contain at least one image")

        embedding_batches: list[torch.Tensor] = []
        label_batches: list[torch.Tensor] = []
        view_count = 2 if self.use_horizontal_flip_tta else 1

        for start in range(0, dataset_size, batch_size):
            stop = min(start + batch_size, dataset_size)
            batch_samples = [dataset[index] for index in range(start, stop)]
            batch_images = [as_rgb_pil(image) for image, _ in batch_samples]
            batch_labels = torch.tensor(
                [int(label) for _, label in batch_samples], dtype=torch.long
            )

            batch_views: list[Image.Image] = []
            for image in batch_images:
                batch_views.append(image)
                if self.use_horizontal_flip_tta:
                    batch_views.append(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))

            inputs = self.processor(images=batch_views, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.device)
            with torch.inference_mode():
                batch_embeddings = _extract_feature_tensor(
                    self.model.get_image_features(pixel_values=pixel_values)
                )
            batch_embeddings = F.normalize(batch_embeddings, p=2, dim=-1)
            batch_embeddings = batch_embeddings.reshape(len(batch_images), view_count, -1).mean(dim=1)
            batch_embeddings = F.normalize(batch_embeddings, p=2, dim=-1)

            embedding_batches.append(batch_embeddings.cpu())
            label_batches.append(batch_labels)

            if progress_callback is not None:
                progress_callback(stop, dataset_size)

        embeddings = torch.cat(embedding_batches, dim=0)
        labels = torch.cat(label_batches, dim=0)
        return embeddings, labels

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """Encode a single PIL image into a ``(1, D)`` L2-normalized CPU tensor.

        Applies horizontal-flip TTA when ``use_horizontal_flip_tta`` is enabled.
        """
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL image")
        rgb_image = image.convert("RGB")
        views = [rgb_image]
        if self.use_horizontal_flip_tta:
            views.append(rgb_image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))

        inputs = self.processor(images=views, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        with torch.inference_mode():
            embedding = _extract_feature_tensor(
                self.model.get_image_features(pixel_values=pixel_values)
            )
        embedding = F.normalize(embedding, p=2, dim=-1)
        embedding = embedding.reshape(1, len(views), -1).mean(dim=1)
        embedding = F.normalize(embedding, p=2, dim=-1).cpu()
        return embedding

    def encode_texts(self, texts: Sequence[str], batch_size: int = 256) -> torch.Tensor:
        """Encode a sequence of text strings into L2-normalized CPU embeddings ``(M, D)``."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an integer")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not texts:
            raise ValueError("texts must not be empty")

        batches: list[torch.Tensor] = []
        for start in range(0, len(texts), batch_size):
            text_batch = list(texts[start : start + batch_size])
            text_inputs = self.processor(
                text=text_batch, padding=True, truncation=True, return_tensors="pt"
            )
            text_inputs = {name: tensor.to(self.device) for name, tensor in text_inputs.items()}
            with torch.inference_mode():
                batch_embeddings = _extract_feature_tensor(
                    self.model.get_text_features(**text_inputs)
                )
            batches.append(F.normalize(batch_embeddings, p=2, dim=-1).cpu())
        return torch.cat(batches, dim=0)

    def encode_class_prompts(
        self,
        class_descriptions: Sequence[str],
        class_aliases: Sequence[Sequence[str]] | None = None,
        use_prompt_ensemble: bool = True,
        prompt_templates: Sequence[str] = V2_PROMPT_TEMPLATES,
        alias_prompt_templates: Sequence[str] = V2_ALIAS_PROMPT_TEMPLATES,
        text_batch_size: int = 256,
    ) -> tuple[torch.Tensor, list[str]]:
        """Encode and ensemble text prompts per class into ``(num_classes, D)`` CPU embeddings."""
        num_classes = len(class_descriptions)
        class_prompts, prompt_class_ids, _ = build_class_prompts(
            class_descriptions=class_descriptions,
            class_aliases=class_aliases,
            use_prompt_ensemble=use_prompt_ensemble,
            prompt_templates=prompt_templates,
            alias_prompt_templates=alias_prompt_templates,
        )
        prompt_embeddings = self.encode_texts(class_prompts, batch_size=text_batch_size)
        class_id_tensor = torch.tensor(prompt_class_ids, dtype=torch.long)

        text_embeddings = torch.zeros(
            (num_classes, prompt_embeddings.shape[1]), dtype=prompt_embeddings.dtype
        )
        text_embeddings.index_add_(0, class_id_tensor, prompt_embeddings)
        prompt_counts = torch.bincount(class_id_tensor, minlength=num_classes).unsqueeze(1)
        text_embeddings = text_embeddings / prompt_counts.clamp_min(1)
        text_embeddings = F.normalize(text_embeddings, p=2, dim=-1)
        return text_embeddings, class_prompts


def save_embeddings(
    path: str | Path,
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    model_name: str,
    use_horizontal_flip_tta: bool,
) -> Path:
    """Persist extracted embeddings, labels, and metadata to a ``.pt`` checkpoint."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": model_name,
            "use_horizontal_flip_tta": bool(use_horizontal_flip_tta),
            "embeddings": embeddings.cpu(),
            "labels": labels.cpu(),
        },
        output_path,
    )
    return output_path


def load_embeddings(path: str | Path) -> dict[str, Any]:
    """Load saved embeddings and metadata from a ``.pt`` checkpoint."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Embeddings file not found: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "embeddings" not in payload or "labels" not in payload:
        raise ValueError(f"Invalid embeddings checkpoint at {checkpoint_path}")
    return payload

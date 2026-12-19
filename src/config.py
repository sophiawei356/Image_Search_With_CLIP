"""Configuration presets and default queries for CLIP image search."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

V2_PROMPT_TEMPLATES: tuple[str, ...] = (
    "a photo of a {}.",
    "a close-up photo of a {}.",
    "a cropped photo of a {}.",
    "a clear photo of a {}.",
    "a bright photo of a {}.",
    "a dark photo of a {}.",
    "a low-resolution photo of a {}.",
    "an image of a {}.",
)

V2_ALIAS_PROMPT_TEMPLATES: tuple[str, ...] = (
    "a photo of a {}.",
    "an image of a {}.",
)

V1_PROMPT_TEMPLATES: tuple[str, ...] = ("a photo of a {}",)

DEFAULT_TEXT_QUERIES: tuple[str, ...] = (
    "a goldfish swimming underwater",
    "a yellow school bus",
    "a monarch butterfly on a flower",
    "a tabby cat looking at the camera",
    "a suspension bridge over water",
)

DEFAULT_IMAGE_QUERIES: dict[str, str] = {
    "Labrador dog": "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg",
    "city bus": "https://raw.githubusercontent.com/ultralytics/assets/main/im/bus.jpg",
    "soccer players": (
        "https://commons.wikimedia.org/wiki/Special:Redirect/file/"
        "Football_player_on_field.jpg?width=960"
    ),
    "portrait": "https://storage.googleapis.com/download.tensorflow.org/example_images/grace_hopper.jpg",
    "red sunflower": "https://storage.googleapis.com/download.tensorflow.org/example_images/592px-Red_sunflower.jpg",
}


@dataclass(frozen=True)
class SearchConfig:
    """Configuration for CLIP feature extraction, zero-shot evaluation, and search.

    Attributes:
        preset: Preset identifier (``"v2"`` or ``"v1"``).
        model_name: Hugging Face CLIP checkpoint identifier.
        batch_size: Image batch size for feature extraction.
        text_batch_size: Text prompt batch size for zero-shot encoding.
        use_horizontal_flip_tta: Whether to average original and flipped image views.
        use_prompt_ensemble: Whether to ensemble multi-template and alias prompts.
        prompt_templates: Primary prompt templates formatted with the class name.
        alias_prompt_templates: Secondary prompt templates formatted with class aliases.
        seed: Random seed for PyTorch reproducibility.
        data_root: Directory where Tiny-ImageNet data is stored or downloaded.
        embeddings_path: Optional explicit path for saving/loading the embedding index.
        device: Optional explicit PyTorch device string (e.g., ``"cuda"``, ``"mps"``, ``"cpu"``).
        request_timeout: Timeout in seconds for downloading web query images.
    """

    preset: str = "v2"
    model_name: str = "openai/clip-vit-base-patch16"
    batch_size: int = 32
    text_batch_size: int = 256
    use_horizontal_flip_tta: bool = True
    use_prompt_ensemble: bool = True
    prompt_templates: tuple[str, ...] = field(default_factory=lambda: V2_PROMPT_TEMPLATES)
    alias_prompt_templates: tuple[str, ...] = field(default_factory=lambda: V2_ALIAS_PROMPT_TEMPLATES)
    seed: int = 0
    data_root: Path = field(default_factory=lambda: Path.home() / ".torchvision" / "tinyimagenet")
    embeddings_path: Path | None = None
    device: str | None = None
    request_timeout: float = 15.0

    def __post_init__(self) -> None:
        if self.preset not in {"v1", "v2"}:
            raise ValueError(f"preset must be 'v1' or 'v2', got {self.preset!r}")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if (
            isinstance(self.text_batch_size, bool)
            or not isinstance(self.text_batch_size, int)
            or self.text_batch_size <= 0
        ):
            raise ValueError("text_batch_size must be a positive integer")
        if self.request_timeout <= 0:
            raise ValueError("request_timeout must be positive")
        if not self.prompt_templates:
            raise ValueError("prompt_templates must not be empty")

    @property
    def model_slug(self) -> str:
        """Return a filesystem-safe short name derived from ``model_name``."""
        return self.model_name.rsplit("/", maxsplit=1)[-1]

    @property
    def resolved_embeddings_path(self) -> Path:
        """Return the configured embeddings path or a default path for this model."""
        if self.embeddings_path is not None:
            return Path(self.embeddings_path)
        suffix = "_tta" if self.use_horizontal_flip_tta else ""
        return Path("artifacts") / f"tinyimagenet_val_{self.model_slug}{suffix}_embeddings.pt"

    @classmethod
    def from_preset(cls, preset: str = "v2", **overrides) -> "SearchConfig":
        """Create a ``SearchConfig`` from a named preset with optional overrides.

        Args:
            preset: Either ``"v2"`` (ViT-B/16, prompt ensembling, horizontal-flip TTA)
                or ``"v1"`` (ViT-B/32 baseline, single prompt per class, no TTA).
            **overrides: Keyword arguments overriding any preset field.

        Returns:
            SearchConfig: The constructed configuration instance.

        Raises:
            ValueError: If ``preset`` is unknown or any field validation fails.
        """
        normalized = preset.lower().strip()
        if normalized == "v2":
            base = dict(
                preset="v2",
                model_name="openai/clip-vit-base-patch16",
                batch_size=32,
                text_batch_size=256,
                use_horizontal_flip_tta=True,
                use_prompt_ensemble=True,
                prompt_templates=V2_PROMPT_TEMPLATES,
                alias_prompt_templates=V2_ALIAS_PROMPT_TEMPLATES,
            )
        elif normalized == "v1":
            base = dict(
                preset="v1",
                model_name="openai/clip-vit-base-patch32",
                batch_size=128,
                text_batch_size=256,
                use_horizontal_flip_tta=False,
                use_prompt_ensemble=False,
                prompt_templates=V1_PROMPT_TEMPLATES,
                alias_prompt_templates=(),
            )
        else:
            raise ValueError(f"Unknown preset {preset!r}. Expected 'v1' or 'v2'.")

        filtered_overrides = {k: v for k, v in overrides.items() if v is not None}
        base.update(filtered_overrides)
        return cls(**base)

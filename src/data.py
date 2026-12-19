"""Dataset loading, class metadata parsing, and image I/O utilities."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Sequence

import requests
from PIL import Image, UnidentifiedImageError
from torchvision.transforms.functional import to_pil_image


@dataclass(frozen=True)
class TinyImageNetBundle:
    """Loaded Tiny-ImageNet split along with human-readable class metadata."""

    dataset: Any
    class_descriptions: list[str]
    class_aliases: list[list[str]]
    data_root: Path

    @property
    def num_classes(self) -> int:
        return len(self.class_descriptions)


def as_rgb_pil(image: Any) -> Image.Image:
    """Convert a supported image value to an RGB PIL image.

    Args:
        image: A PIL image or a tensor/NumPy value supported by
            ``torchvision.transforms.functional.to_pil_image``.

    Returns:
        PIL.Image.Image: A three-channel RGB image.

    Raises:
        TypeError: If the value cannot be converted to a PIL image.
    """
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    try:
        return to_pil_image(image).convert("RGB")
    except (TypeError, ValueError) as error:
        raise TypeError(
            "dataset images must be PIL images, NumPy arrays, or PyTorch tensors"
        ) from error


def parse_class_metadata(idx_to_words: Sequence[Any] | dict[int, Any]) -> tuple[list[str], list[list[str]]]:
    """Parse Tiny-ImageNet ``idx_to_words`` into full descriptions and per-class aliases.

    Args:
        idx_to_words: Mapping or sequence from integer class ID to word strings or sequences.

    Returns:
        tuple[list[str], list[list[str]]]: ``(class_descriptions, class_aliases)``.
    """
    num_classes = len(idx_to_words)
    class_descriptions: list[str] = []
    class_aliases: list[list[str]] = []

    for class_id in range(num_classes):
        words = idx_to_words[class_id]
        if isinstance(words, (list, tuple)):
            description = ", ".join(str(w) for w in words)
            aliases = [str(alias).strip(" ,") for alias in words if str(alias).strip(" ,")]
        else:
            description = str(words)
            aliases = [alias.strip() for alias in description.split(",") if alias.strip()]
        if not aliases:
            aliases = [description.strip()]
        class_descriptions.append(description)
        class_aliases.append(aliases)

    return class_descriptions, class_aliases


def load_tinyimagenet_val(data_root: str | Path) -> TinyImageNetBundle:
    """Load the Tiny-ImageNet validation dataset and parse its class metadata.

    Args:
        data_root: Directory where Tiny-ImageNet files are stored or downloaded.

    Returns:
        TinyImageNetBundle: Validation dataset and parsed class descriptions/aliases.
    """
    from tinyimagenet import TinyImageNet

    root = Path(data_root).expanduser()
    val_dataset = TinyImageNet(root, split="val")
    class_descriptions, class_aliases = parse_class_metadata(val_dataset.idx_to_words)
    return TinyImageNetBundle(
        dataset=val_dataset,
        class_descriptions=class_descriptions,
        class_aliases=class_aliases,
        data_root=root,
    )


def collect_distinct_samples(dataset: Sequence[tuple[Any, int]], count: int = 5) -> list[tuple[int, Image.Image, int]]:
    """Collect ``count`` samples from distinct classes in ``dataset``.

    Args:
        dataset: Indexable dataset yielding ``(image, label)`` pairs.
        count: Number of distinct-class samples to collect.

    Returns:
        list[tuple[int, PIL.Image.Image, int]]: Tuples of ``(dataset_index, rgb_image, label)``.

    Raises:
        ValueError: If ``count`` is not a positive integer.
        RuntimeError: If the dataset contains fewer than ``count`` distinct classes.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("count must be a positive integer")

    sample_records: list[tuple[int, Image.Image, int]] = []
    seen_labels: set[int] = set()
    for sample_index in range(len(dataset)):
        image, label = dataset[sample_index]
        label_int = int(label)
        if label_int not in seen_labels:
            sample_records.append((sample_index, as_rgb_pil(image), label_int))
            seen_labels.add(label_int)
        if len(sample_records) == count:
            break

    if len(sample_records) < count:
        raise RuntimeError(
            f"The dataset contains fewer than {count} distinct classes (found {len(sample_records)})."
        )
    return sample_records


def load_web_image(url: str, timeout: float = 15.0) -> Image.Image:
    """Download an HTTP(S) image and return a fully loaded RGB PIL copy.

    Args:
        url: HTTP or HTTPS location of an image resource.
        timeout: Positive request timeout in seconds.

    Returns:
        PIL.Image.Image: A detached, fully loaded RGB image.

    Raises:
        ValueError: If ``url`` has an unsupported scheme or ``timeout`` is not positive.
        requests.RequestException: If the request or HTTP-status check fails.
        PIL.UnidentifiedImageError: If the response is not a recognized image.
        OSError: If Pillow cannot decode or load the image data.
    """
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        raise ValueError("url must be an HTTP or HTTPS URL")
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    with Image.open(BytesIO(response.content)) as downloaded_image:
        image = downloaded_image.convert("RGB")
        image.load()
    return image


def load_query_image(source: str | Path, timeout: float = 15.0) -> Image.Image:
    """Load a query image from either an HTTP(S) URL or a local file path.

    Args:
        source: URL starting with ``http://``/``https://`` or a path to a local image file.
        timeout: Request timeout in seconds when ``source`` is a URL.

    Returns:
        PIL.Image.Image: A detached, fully loaded RGB image.
    """
    source_str = str(source)
    if source_str.startswith(("http://", "https://")):
        return load_web_image(source_str, timeout=timeout)
    path = Path(source_str).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Query image file not found: {path}")
    try:
        with Image.open(path) as local_image:
            image = local_image.convert("RGB")
            image.load()
        return image
    except UnidentifiedImageError:
        raise

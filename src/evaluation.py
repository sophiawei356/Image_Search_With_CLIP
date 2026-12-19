"""Zero-shot classification evaluation and confusion analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass(frozen=True)
class ClassAccuracyRecord:
    """Accuracy summary for a single class."""

    class_id: int
    class_name: str
    accuracy: float


@dataclass(frozen=True)
class ConfusionRecord:
    """Off-diagonal confusion rate from a true class to a predicted class."""

    true_class_id: int
    true_class_name: str
    predicted_class_id: int
    predicted_class_name: str
    rate: float


@dataclass(frozen=True)
class ZeroShotMetrics:
    """Complete zero-shot classification evaluation results."""

    top1_accuracy: float
    top5_accuracy: float
    class_accuracy: torch.Tensor
    worst_classes: list[ClassAccuracyRecord]
    confusion_matrix: torch.Tensor
    normalized_confusion_matrix: torch.Tensor
    top_confusions: list[ConfusionRecord]

    def to_summary_dict(self) -> dict:
        """Return a JSON-serializable dictionary of scalar and list metrics."""
        return {
            "top1_accuracy": self.top1_accuracy,
            "top5_accuracy": self.top5_accuracy,
            "worst_classes": [
                {
                    "class_id": rec.class_id,
                    "class_name": rec.class_name,
                    "accuracy": rec.accuracy,
                }
                for rec in self.worst_classes
            ],
            "top_confusions": [
                {
                    "true_class_id": rec.true_class_id,
                    "true_class_name": rec.true_class_name,
                    "predicted_class_id": rec.predicted_class_id,
                    "predicted_class_name": rec.predicted_class_name,
                    "rate": rec.rate,
                }
                for rec in self.top_confusions
            ],
        }


def evaluate_zero_shot(
    image_embeddings: torch.Tensor,
    image_labels: torch.Tensor,
    text_embeddings: torch.Tensor,
    class_descriptions: Sequence[str],
    top_n_worst: int = 10,
    top_n_confusions: int = 10,
) -> ZeroShotMetrics:
    """Evaluate zero-shot classification accuracy and per-class confusion structure.

    Args:
        image_embeddings: Normalized image embeddings of shape ``(N, D)``.
        image_labels: Ground-truth integer class labels of shape ``(N,)``.
        text_embeddings: Normalized class text embeddings of shape ``(C, D)``.
        class_descriptions: Human-readable description for each of the ``C`` classes.
        top_n_worst: Number of lowest-accuracy classes to record.
        top_n_confusions: Number of strongest off-diagonal confusions to record.

    Returns:
        ZeroShotMetrics: Top-1/top-5 accuracy, per-class accuracies, and confusion matrices.
    """
    num_classes = len(class_descriptions)
    if num_classes == 0:
        raise ValueError("class_descriptions must not be empty")
    if image_embeddings.ndim != 2 or text_embeddings.ndim != 2:
        raise ValueError("image_embeddings and text_embeddings must be 2D tensors")
    if len(image_embeddings) != len(image_labels):
        raise ValueError("image_embeddings and image_labels must have the same length")
    if len(text_embeddings) != num_classes:
        raise ValueError("text_embeddings length must match class_descriptions length")

    with torch.inference_mode():
        zero_shot_scores = image_embeddings @ text_embeddings.T

    top_k_classes = min(5, num_classes)
    top5_predictions = zero_shot_scores.topk(k=top_k_classes, dim=1).indices
    top1_predictions = top5_predictions[:, 0]

    labels = image_labels.long()
    top1_accuracy = top1_predictions.eq(labels).float().mean().item()
    top5_accuracy = top5_predictions.eq(labels.unsqueeze(1)).any(dim=1).float().mean().item()

    class_totals = torch.bincount(labels, minlength=num_classes)
    class_correct = torch.bincount(
        labels, weights=top1_predictions.eq(labels).float(), minlength=num_classes
    )
    class_accuracy = class_correct / class_totals.clamp_min(1)

    worst_count = min(top_n_worst, num_classes)
    worst_class_indices = torch.argsort(class_accuracy)[:worst_count]
    worst_classes = [
        ClassAccuracyRecord(
            class_id=class_id,
            class_name=class_descriptions[class_id],
            accuracy=float(class_accuracy[class_id].item()),
        )
        for class_id in worst_class_indices.tolist()
    ]

    confusion_ids = labels * num_classes + top1_predictions
    confusion_matrix = torch.bincount(
        confusion_ids, minlength=num_classes * num_classes
    ).reshape(num_classes, num_classes)
    normalized_confusion_matrix = confusion_matrix.float() / class_totals.clamp_min(1).unsqueeze(1)

    off_diagonal = normalized_confusion_matrix.clone()
    off_diagonal.fill_diagonal_(0)
    confusion_count = min(top_n_confusions, off_diagonal.numel())
    confusion_values, confusion_indices = off_diagonal.flatten().topk(confusion_count)

    top_confusions: list[ConfusionRecord] = []
    for value, flat_index in zip(confusion_values.tolist(), confusion_indices.tolist()):
        true_class, predicted_class = divmod(flat_index, num_classes)
        top_confusions.append(
            ConfusionRecord(
                true_class_id=true_class,
                true_class_name=class_descriptions[true_class],
                predicted_class_id=predicted_class,
                predicted_class_name=class_descriptions[predicted_class],
                rate=float(value),
            )
        )

    return ZeroShotMetrics(
        top1_accuracy=top1_accuracy,
        top5_accuracy=top5_accuracy,
        class_accuracy=class_accuracy,
        worst_classes=worst_classes,
        confusion_matrix=confusion_matrix,
        normalized_confusion_matrix=normalized_confusion_matrix,
        top_confusions=top_confusions,
    )


def format_evaluation_report(metrics: ZeroShotMetrics) -> str:
    """Format a human-readable multi-line evaluation report."""
    lines = [
        f"Zero-shot top-1 accuracy: {metrics.top1_accuracy:.2%}",
        f"Zero-shot top-5 accuracy: {metrics.top5_accuracy:.2%}",
        "",
        f"Lowest {len(metrics.worst_classes)} per-class top-1 accuracies:",
    ]
    for record in metrics.worst_classes:
        lines.append(f"  {record.class_id:3d}: {record.accuracy:6.2%}  {record.class_name}")

    lines.append("")
    lines.append("Strongest off-diagonal confusions (true -> predicted):")
    for record in metrics.top_confusions:
        lines.append(
            f"  {record.true_class_name} -> {record.predicted_class_name}: {record.rate:.2%}"
        )
    return "\n".join(lines)

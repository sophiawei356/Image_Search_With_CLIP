"""Unit tests for data loading, CLIP encoding, evaluation, search, and visualization."""

from __future__ import annotations

import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HAS_ML_DEPS = all(
    importlib.util.find_spec(pkg) is not None
    for pkg in ("torch", "torchvision", "PIL", "matplotlib", "requests")
)

if HAS_ML_DEPS:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from PIL import Image

    from src.data import (
        as_rgb_pil,
        collect_distinct_samples,
        load_query_image,
        load_web_image,
        parse_class_metadata,
    )
    from src.evaluation import evaluate_zero_shot, format_evaluation_report
    from src.model import (
        CLIPEncoder,
        build_class_prompts,
        load_embeddings,
        save_embeddings,
    )
    from src.search import ImageSearchEngine, summarize_results
    from src.visualization import (
        plot_confusion_matrix,
        plot_sample_grid,
        plot_search_results,
    )


class FakeProcessor:
    def __init__(self) -> None:
        self.last_images = None
        self.last_texts = None

    def __call__(self, *, images=None, text=None, **kwargs):
        if images is not None:
            self.last_images = list(images)
            values = torch.tensor([[1.0, 0.0]]).repeat(len(images), 1)
            return {"pixel_values": values}
        self.last_texts = list(text)
        values = torch.tensor([[1.0, 0.0]]).repeat(len(text), 1)
        return {"input_ids": values}


class FakeModel:
    def get_image_features(self, **kwargs):
        values = kwargs["pixel_values"]
        return torch.stack((values[:, 0], values[:, 1]), dim=1)

    def get_text_features(self, **kwargs):
        values = kwargs["input_ids"]
        return torch.stack((values[:, 0], torch.zeros_like(values[:, 0])), dim=1)


@unittest.skipUnless(HAS_ML_DEPS, "ML dependencies (torch, torchvision, pillow, matplotlib, requests) not installed")
class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.images = [Image.new("RGB", (4, 4), color) for color in ("red", "blue")]
        self.dataset = list(zip(self.images, [0, 1]))
        self.class_descriptions = ["red object, crimson", "blue object"]
        self.class_aliases = [["red object", "crimson"], ["blue object"]]
        self.processor = FakeProcessor()
        self.model = FakeModel()
        self.encoder = CLIPEncoder(
            model=self.model,
            processor=self.processor,
            device=torch.device("cpu"),
            model_name="fake-clip",
            use_horizontal_flip_tta=True,
        )

    def test_parse_class_metadata_and_collect_samples(self):
        descriptions, aliases = parse_class_metadata({0: ["goldfish", "Carassius"], 1: "school bus, bus"})
        self.assertEqual(descriptions, ["goldfish, Carassius", "school bus, bus"])
        self.assertEqual(aliases, [["goldfish", "Carassius"], ["school bus", "bus"]])

        samples = collect_distinct_samples(self.dataset, count=2)
        self.assertEqual(len(samples), 2)
        self.assertEqual([s[2] for s in samples], [0, 1])

    def test_as_rgb_pil_handles_tensors_and_rejects_invalid(self):
        tensor_img = torch.full((3, 4, 4), 128, dtype=torch.uint8)
        converted = as_rgb_pil(tensor_img)
        self.assertIsInstance(converted, Image.Image)
        self.assertEqual(converted.mode, "RGB")
        with self.assertRaises(TypeError):
            as_rgb_pil("not an image")

    def test_extract_image_embeddings_with_tta_and_persistence(self):
        embeddings, labels = self.encoder.extract_image_embeddings(self.dataset, batch_size=2)
        self.assertEqual(tuple(embeddings.shape), (2, 2))
        self.assertTrue(torch.allclose(embeddings.norm(dim=1), torch.ones(2)))
        self.assertEqual(labels.tolist(), [0, 1])
        # With horizontal-flip TTA enabled, 2 images produce 4 views.
        self.assertEqual(len(self.processor.last_images), 4)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_path = save_embeddings(
                Path(tmpdir) / "emb.pt",
                embeddings=embeddings,
                labels=labels,
                model_name="fake-clip",
                use_horizontal_flip_tta=True,
            )
            payload = load_embeddings(saved_path)
            self.assertTrue(torch.allclose(payload["embeddings"], embeddings))
            self.assertEqual(payload["labels"].tolist(), [0, 1])

        with self.assertRaises(ValueError):
            self.encoder.extract_image_embeddings([], batch_size=1)
        with self.assertRaises(TypeError):
            self.encoder.extract_image_embeddings(self.dataset, batch_size=True)
        with self.assertRaises(ValueError):
            self.encoder.extract_image_embeddings(self.dataset, batch_size=0)

    def test_prompt_building_and_ensembling(self):
        v1_prompts, v1_ids, _ = build_class_prompts(
            self.class_descriptions, use_prompt_ensemble=False
        )
        self.assertEqual(len(v1_prompts), 2)
        self.assertEqual(v1_ids, [0, 1])

        v2_prompts, v2_ids, v2_counts = build_class_prompts(
            self.class_descriptions,
            class_aliases=self.class_aliases,
            use_prompt_ensemble=True,
        )
        self.assertEqual(v2_counts, [10, 8])
        self.assertEqual(len(v2_prompts), 18)
        self.assertEqual(len(v2_ids), 18)

        text_embeddings, _ = self.encoder.encode_class_prompts(
            self.class_descriptions,
            class_aliases=self.class_aliases,
            use_prompt_ensemble=True,
            text_batch_size=5,
        )
        self.assertEqual(tuple(text_embeddings.shape), (2, 2))
        self.assertTrue(torch.allclose(text_embeddings.norm(dim=1), torch.ones(2)))

    def test_zero_shot_evaluation_and_report(self):
        image_embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        image_labels = torch.tensor([0, 1])
        text_embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

        metrics = evaluate_zero_shot(
            image_embeddings, image_labels, text_embeddings, self.class_descriptions
        )
        self.assertAlmostEqual(metrics.top1_accuracy, 1.0)
        self.assertAlmostEqual(metrics.top5_accuracy, 1.0)
        self.assertEqual(tuple(metrics.confusion_matrix.shape), (2, 2))
        report = format_evaluation_report(metrics)
        self.assertIn("100.00%", report)

    def test_search_engine_text_image_and_validation(self):
        engine = ImageSearchEngine(
            dataset=self.dataset,
            image_embeddings=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            image_labels=torch.tensor([0, 1]),
            class_descriptions=self.class_descriptions,
            encoder=self.encoder,
        )
        text_results = engine.search_by_text("red", top_k=1)
        self.assertEqual(text_results[0].index, 0)
        self.assertIn("red object", summarize_results(text_results))

        image_results = engine.search_by_image(Image.new("RGB", (4, 4)), top_k=1)
        self.assertEqual(image_results[0].index, 0)

        for invalid in (0, 3, True, 1.5):
            with self.assertRaises((TypeError, ValueError)):
                engine.validate_top_k(invalid)
        with self.assertRaises(ValueError):
            engine.search_by_text("   ")
        with self.assertRaises(TypeError):
            engine.search_by_image("not an image")

    def test_load_web_and_local_query_image(self):
        buffer = io.BytesIO()
        Image.new("RGB", (3, 2), "green").save(buffer, format="PNG")

        class FakeResponse:
            content = buffer.getvalue()

            def raise_for_status(self):
                return None

        with mock.patch("src.data.requests.get", return_value=FakeResponse()):
            web_img = load_web_image("https://example.test/image.png")
        self.assertEqual(web_img.mode, "RGB")
        self.assertEqual(web_img.size, (3, 2))

        with tempfile.TemporaryDirectory() as tmpdir:
            local_path = Path(tmpdir) / "sample.png"
            Image.new("RGB", (5, 4), "purple").save(local_path)
            local_img = load_query_image(local_path)
            self.assertEqual(local_img.size, (5, 4))

    def test_visualizations_save_files(self):
        engine = ImageSearchEngine(
            dataset=self.dataset,
            image_embeddings=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            image_labels=torch.tensor([0, 1]),
            class_descriptions=self.class_descriptions,
            encoder=self.encoder,
        )
        results = engine.search_by_text("red", top_k=1)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            plot_sample_grid(
                collect_distinct_samples(self.dataset, count=2),
                self.class_descriptions,
                output_path=tmp / "samples.png",
            )
            plot_search_results(
                results,
                title="demo",
                query_image=self.images[0],
                output_path=tmp / "search.png",
            )
            plot_confusion_matrix(torch.eye(2), output_path=tmp / "cm.png")
            self.assertTrue((tmp / "samples.png").is_file())
            self.assertTrue((tmp / "search.png").is_file())
            self.assertTrue((tmp / "cm.png").is_file())


if __name__ == "__main__":
    unittest.main()

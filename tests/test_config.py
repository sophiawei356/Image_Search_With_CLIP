"""Unit tests for configuration presets and CLI argument parsing."""

from __future__ import annotations

import unittest
from pathlib import Path

from src.cli import build_parser, config_from_args
from src.config import (
    DEFAULT_IMAGE_QUERIES,
    DEFAULT_TEXT_QUERIES,
    SearchConfig,
    V1_PROMPT_TEMPLATES,
    V2_ALIAS_PROMPT_TEMPLATES,
    V2_PROMPT_TEMPLATES,
)


class ConfigPresetTests(unittest.TestCase):
    def test_v2_preset_defaults(self):
        cfg = SearchConfig.from_preset("v2")
        self.assertEqual(cfg.preset, "v2")
        self.assertEqual(cfg.model_name, "openai/clip-vit-base-patch16")
        self.assertEqual(cfg.batch_size, 32)
        self.assertEqual(cfg.text_batch_size, 256)
        self.assertTrue(cfg.use_horizontal_flip_tta)
        self.assertTrue(cfg.use_prompt_ensemble)
        self.assertEqual(cfg.prompt_templates, V2_PROMPT_TEMPLATES)
        self.assertEqual(cfg.alias_prompt_templates, V2_ALIAS_PROMPT_TEMPLATES)
        self.assertEqual(cfg.model_slug, "clip-vit-base-patch16")
        self.assertEqual(
            cfg.resolved_embeddings_path,
            Path("artifacts/tinyimagenet_val_clip-vit-base-patch16_tta_embeddings.pt"),
        )

    def test_v1_preset_defaults(self):
        cfg = SearchConfig.from_preset("v1")
        self.assertEqual(cfg.preset, "v1")
        self.assertEqual(cfg.model_name, "openai/clip-vit-base-patch32")
        self.assertEqual(cfg.batch_size, 128)
        self.assertFalse(cfg.use_horizontal_flip_tta)
        self.assertFalse(cfg.use_prompt_ensemble)
        self.assertEqual(cfg.prompt_templates, V1_PROMPT_TEMPLATES)
        self.assertEqual(cfg.alias_prompt_templates, ())
        self.assertEqual(
            cfg.resolved_embeddings_path,
            Path("artifacts/tinyimagenet_val_clip-vit-base-patch32_embeddings.pt"),
        )

    def test_overrides_and_validation(self):
        cfg = SearchConfig.from_preset(
            "v2",
            batch_size=64,
            use_horizontal_flip_tta=False,
            embeddings_path=Path("custom/index.pt"),
        )
        self.assertEqual(cfg.batch_size, 64)
        self.assertFalse(cfg.use_horizontal_flip_tta)
        self.assertEqual(cfg.resolved_embeddings_path, Path("custom/index.pt"))

        with self.assertRaises(ValueError):
            SearchConfig.from_preset("v3")
        with self.assertRaises(ValueError):
            SearchConfig.from_preset("v2", batch_size=0)
        with self.assertRaises(ValueError):
            SearchConfig.from_preset("v2", batch_size=True)
        with self.assertRaises(ValueError):
            SearchConfig.from_preset("v2", text_batch_size=-1)
        with self.assertRaises(ValueError):
            SearchConfig.from_preset("v2", request_timeout=0)

    def test_default_queries_are_populated(self):
        self.assertEqual(len(DEFAULT_TEXT_QUERIES), 5)
        self.assertEqual(len(DEFAULT_IMAGE_QUERIES), 5)


class CLIParserTests(unittest.TestCase):
    def test_extract_args_default_to_v2(self):
        parser = build_parser()
        args = parser.parse_args(["extract"])
        cfg = config_from_args(args)
        self.assertEqual(args.command, "extract")
        self.assertEqual(cfg.preset, "v2")
        self.assertTrue(cfg.use_horizontal_flip_tta)
        self.assertTrue(cfg.use_prompt_ensemble)

    def test_evaluate_args_with_v1_preset_and_overrides(self):
        parser = build_parser()
        args = parser.parse_args(
            [
                "evaluate",
                "--preset",
                "v1",
                "--batch-size",
                "64",
                "--tta",
                "--device",
                "cpu",
                "--output-dir",
                "my_outputs",
            ]
        )
        cfg = config_from_args(args)
        self.assertEqual(cfg.preset, "v1")
        self.assertEqual(cfg.model_name, "openai/clip-vit-base-patch32")
        self.assertEqual(cfg.batch_size, 64)
        self.assertTrue(cfg.use_horizontal_flip_tta)
        self.assertFalse(cfg.use_prompt_ensemble)
        self.assertEqual(cfg.device, "cpu")
        self.assertEqual(args.output_dir, Path("my_outputs"))

    def test_search_text_and_image_subcommands(self):
        parser = build_parser()
        text_args = parser.parse_args(["search-text", "a yellow school bus", "--top-k", "3", "--no-tta"])
        self.assertEqual(text_args.command, "search-text")
        self.assertEqual(text_args.query, "a yellow school bus")
        self.assertEqual(text_args.top_k, 3)
        self.assertFalse(config_from_args(text_args).use_horizontal_flip_tta)

        image_args = parser.parse_args(["search-image", "https://example.com/dog.jpg", "--top-k", "7"])
        self.assertEqual(image_args.command, "search-image")
        self.assertEqual(image_args.source, "https://example.com/dog.jpg")
        self.assertEqual(image_args.top_k, 7)


if __name__ == "__main__":
    unittest.main()

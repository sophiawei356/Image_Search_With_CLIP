"""Command-line interface for CLIP image search and zero-shot evaluation."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Sequence

from src.config import (
    DEFAULT_IMAGE_QUERIES,
    DEFAULT_TEXT_QUERIES,
    SearchConfig,
)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return slug or "query"


def _add_shared_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--preset",
        choices=("v2", "v1"),
        default="v2",
        help="Configuration preset: 'v2' (ViT-B/16 + prompt ensemble + TTA) or 'v1' (ViT-B/32 baseline).",
    )
    parser.add_argument("--model-name", default=None, help="Override Hugging Face CLIP model name.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override image extraction batch size.")
    parser.add_argument("--text-batch-size", type=int, default=None, help="Override text prompt batch size.")
    parser.add_argument(
        "--tta",
        dest="use_horizontal_flip_tta",
        action="store_true",
        default=None,
        help="Enable horizontal-flip test-time augmentation.",
    )
    parser.add_argument(
        "--no-tta",
        dest="use_horizontal_flip_tta",
        action="store_false",
        default=None,
        help="Disable horizontal-flip test-time augmentation.",
    )
    parser.add_argument(
        "--prompt-ensemble",
        dest="use_prompt_ensemble",
        action="store_true",
        default=None,
        help="Enable multi-template + alias prompt ensembling.",
    )
    parser.add_argument(
        "--no-prompt-ensemble",
        dest="use_prompt_ensemble",
        action="store_false",
        default=None,
        help="Use a single prompt per class (V1 baseline).",
    )
    parser.add_argument("--device", default=None, help="Explicit PyTorch device (cuda, mps, cpu).")
    parser.add_argument("--data-root", type=Path, default=None, help="Tiny-ImageNet data directory.")
    parser.add_argument(
        "--embeddings-path",
        type=Path,
        default=None,
        help="Path to save/load extracted image embeddings (.pt).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for PyTorch.")


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level argument parser for ``clip-search``."""
    parser = argparse.ArgumentParser(
        prog="clip-search",
        description="Multimodal image search engine and zero-shot classifier using CLIP on Tiny-ImageNet.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract_parser = subparsers.add_parser(
        "extract", help="Extract and save CLIP embeddings for Tiny-ImageNet validation images."
    )
    _add_shared_config_args(extract_parser)
    extract_parser.add_argument(
        "--samples-plot",
        type=Path,
        default=None,
        help="Optional path to save a 5-class dataset sample grid image.",
    )

    eval_parser = subparsers.add_parser(
        "evaluate", help="Run zero-shot classification evaluation on Tiny-ImageNet validation."
    )
    _add_shared_config_args(eval_parser)
    eval_parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Re-extract image embeddings even if a cached checkpoint exists.",
    )
    eval_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for saving metrics JSON and confusion matrix plot.",
    )
    eval_parser.add_argument("--show", action="store_true", help="Display plots interactively.")

    text_parser = subparsers.add_parser(
        "search-text", help="Search Tiny-ImageNet validation images with a text query."
    )
    _add_shared_config_args(text_parser)
    text_parser.add_argument("query", help="Natural-language text query.")
    text_parser.add_argument("--top-k", type=int, default=5, help="Number of matches to return.")
    text_parser.add_argument("--force-extract", action="store_true", help="Re-extract embeddings.")
    text_parser.add_argument("--save-plot", type=Path, default=None, help="Optional PNG path for results plot.")
    text_parser.add_argument("--show", action="store_true", help="Display results plot interactively.")

    image_parser = subparsers.add_parser(
        "search-image", help="Search Tiny-ImageNet validation images with a local or web image."
    )
    _add_shared_config_args(image_parser)
    image_parser.add_argument("source", help="Local image file path or HTTP/HTTPS image URL.")
    image_parser.add_argument("--top-k", type=int, default=5, help="Number of matches to return.")
    image_parser.add_argument("--force-extract", action="store_true", help="Re-extract embeddings.")
    image_parser.add_argument("--save-plot", type=Path, default=None, help="Optional PNG path for results plot.")
    image_parser.add_argument("--show", action="store_true", help="Display results plot interactively.")

    demo_parser = subparsers.add_parser(
        "demo",
        help="Run the full end-to-end workflow: extract/load index, evaluate, and run default text & image queries.",
    )
    _add_shared_config_args(demo_parser)
    demo_parser.add_argument("--top-k", type=int, default=5, help="Number of matches per query.")
    demo_parser.add_argument("--force-extract", action="store_true", help="Re-extract embeddings.")
    demo_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where plots and metrics JSON will be written.",
    )
    demo_parser.add_argument("--show", action="store_true", help="Display plots interactively.")

    return parser


def config_from_args(args: argparse.Namespace) -> SearchConfig:
    """Build a ``SearchConfig`` from parsed CLI arguments."""
    return SearchConfig.from_preset(
        preset=args.preset,
        model_name=args.model_name,
        batch_size=args.batch_size,
        text_batch_size=args.text_batch_size,
        use_horizontal_flip_tta=args.use_horizontal_flip_tta,
        use_prompt_ensemble=args.use_prompt_ensemble,
        device=args.device,
        data_root=args.data_root,
        embeddings_path=args.embeddings_path,
        seed=args.seed,
    )


def _load_or_extract_index(config: SearchConfig, bundle, encoder, force_extract: bool = False):
    from src.model import load_embeddings, save_embeddings

    cache_path = config.resolved_embeddings_path
    if not force_extract and cache_path.is_file():
        payload = load_embeddings(cache_path)
        embeddings = payload["embeddings"]
        labels = payload["labels"]
        if len(embeddings) == len(bundle.dataset) and len(labels) == len(bundle.dataset):
            print(f"Loaded cached embeddings {tuple(embeddings.shape)} from {cache_path}")
            return embeddings, labels
        print(f"Cached embeddings at {cache_path} do not match dataset size; re-extracting.")

    def _progress(done: int, total: int) -> None:
        print(f"Processed {done:,}/{total:,} images", end="\r")

    embeddings, labels = encoder.extract_image_embeddings(
        bundle.dataset, batch_size=config.batch_size, progress_callback=_progress
    )
    print()
    saved = save_embeddings(
        cache_path,
        embeddings=embeddings,
        labels=labels,
        model_name=config.model_name,
        use_horizontal_flip_tta=config.use_horizontal_flip_tta,
    )
    print(f"Saved {tuple(embeddings.shape)} embeddings to {saved.resolve()}")
    return embeddings, labels


def _print_model_summary(config: SearchConfig, encoder) -> None:
    print(f"Preset: {config.preset}")
    print(f"Model: {config.model_name}")
    print(f"Device: {encoder.device}")
    print(f"Parameters: {encoder.parameter_count:,}")
    if encoder.projection_dim is not None:
        print(f"Embedding dimension: {encoder.projection_dim}")
    print(f"Image batch size: {config.batch_size}")
    print(f"Text batch size: {config.text_batch_size}")
    print(f"Horizontal-flip TTA: {config.use_horizontal_flip_tta}")
    print(f"Prompt ensembling: {config.use_prompt_ensemble}")


def run_command(args: argparse.Namespace) -> int:
    """Execute the parsed CLI command."""
    from src.data import (
        collect_distinct_samples,
        load_query_image,
        load_tinyimagenet_val,
    )
    from src.evaluation import evaluate_zero_shot, format_evaluation_report
    from src.model import CLIPEncoder
    from src.search import ImageSearchEngine, summarize_results
    from src.visualization import (
        plot_confusion_matrix,
        plot_sample_grid,
        plot_search_results,
    )

    config = config_from_args(args)
    bundle = load_tinyimagenet_val(config.data_root)
    print(
        f"Loaded Tiny-ImageNet val: {len(bundle.dataset):,} images, "
        f"{bundle.num_classes} classes from {bundle.data_root.resolve()}"
    )

    encoder = CLIPEncoder.from_config(config)
    _print_model_summary(config, encoder)

    if args.command == "extract":
        _load_or_extract_index(config, bundle, encoder, force_extract=True)
        if args.samples_plot is not None:
            samples = collect_distinct_samples(bundle.dataset, count=5)
            plot_sample_grid(samples, bundle.class_descriptions, output_path=args.samples_plot)
            print(f"Saved sample grid to {args.samples_plot}")
        return 0

    embeddings, labels = _load_or_extract_index(
        config, bundle, encoder, force_extract=getattr(args, "force_extract", False)
    )

    if args.command == "evaluate":
        text_embeddings, class_prompts = encoder.encode_class_prompts(
            class_descriptions=bundle.class_descriptions,
            class_aliases=bundle.class_aliases,
            use_prompt_ensemble=config.use_prompt_ensemble,
            prompt_templates=config.prompt_templates,
            alias_prompt_templates=config.alias_prompt_templates,
            text_batch_size=config.text_batch_size,
        )
        print(f"Encoded {len(class_prompts)} prompts for {bundle.num_classes} classes")
        metrics = evaluate_zero_shot(
            embeddings, labels, text_embeddings, bundle.class_descriptions
        )
        print(format_evaluation_report(metrics))

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = output_dir / f"metrics_{config.preset}_{config.model_slug}.json"
        metrics_path.write_text(json.dumps(metrics.to_summary_dict(), indent=2), encoding="utf-8")
        cm_path = output_dir / f"confusion_matrix_{config.preset}_{config.model_slug}.png"
        plot_confusion_matrix(
            metrics.normalized_confusion_matrix, output_path=cm_path, show=args.show
        )
        print(f"Saved metrics to {metrics_path} and confusion matrix to {cm_path}")
        return 0

    engine = ImageSearchEngine(
        dataset=bundle.dataset,
        image_embeddings=embeddings,
        image_labels=labels,
        class_descriptions=bundle.class_descriptions,
        encoder=encoder,
    )

    if args.command == "search-text":
        results = engine.search_by_text(args.query, top_k=args.top_k)
        print(f"Text query: {args.query!r}")
        print(summarize_results(results))
        if args.save_plot is not None or args.show:
            plot_search_results(
                results,
                title=f"Text search: {args.query}",
                output_path=args.save_plot,
                show=args.show,
            )
        return 0

    if args.command == "search-image":
        query_image = load_query_image(args.source, timeout=config.request_timeout)
        results = engine.search_by_image(query_image, top_k=args.top_k)
        print(f"Image query: {args.source}")
        print(summarize_results(results))
        if args.save_plot is not None or args.show:
            plot_search_results(
                results,
                title=f"Image search: {args.source}",
                query_image=query_image,
                output_path=args.save_plot,
                show=args.show,
            )
        return 0

    if args.command == "demo":
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        samples = collect_distinct_samples(bundle.dataset, count=5)
        plot_sample_grid(
            samples,
            bundle.class_descriptions,
            output_path=output_dir / "dataset_samples.png",
            show=args.show,
        )

        text_embeddings, class_prompts = encoder.encode_class_prompts(
            class_descriptions=bundle.class_descriptions,
            class_aliases=bundle.class_aliases,
            use_prompt_ensemble=config.use_prompt_ensemble,
            prompt_templates=config.prompt_templates,
            alias_prompt_templates=config.alias_prompt_templates,
            text_batch_size=config.text_batch_size,
        )
        print(f"Encoded {len(class_prompts)} prompts for {bundle.num_classes} classes")
        metrics = evaluate_zero_shot(
            embeddings, labels, text_embeddings, bundle.class_descriptions
        )
        print(format_evaluation_report(metrics))
        (output_dir / f"metrics_{config.preset}_{config.model_slug}.json").write_text(
            json.dumps(metrics.to_summary_dict(), indent=2), encoding="utf-8"
        )
        plot_confusion_matrix(
            metrics.normalized_confusion_matrix,
            output_path=output_dir / f"confusion_matrix_{config.preset}_{config.model_slug}.png",
            show=args.show,
        )

        for query in DEFAULT_TEXT_QUERIES:
            results = engine.search_by_text(query, top_k=args.top_k)
            print(f"\nText query: {query!r}")
            print(summarize_results(results))
            plot_search_results(
                results,
                title=f"Text search: {query}",
                output_path=output_dir / f"text_{_slugify(query)}.png",
                show=args.show,
            )

        for query_name, image_url in DEFAULT_IMAGE_QUERIES.items():
            try:
                query_image = load_query_image(image_url, timeout=config.request_timeout)
                results = engine.search_by_image(query_image, top_k=args.top_k)
            except Exception as error:
                print(f"\nCould not process {query_name!r}: {error}")
                continue
            print(f"\nImage query: {query_name!r} ({image_url})")
            print(summarize_results(results))
            plot_search_results(
                results,
                title=f"Image search: {query_name}",
                query_image=query_image,
                output_path=output_dir / f"image_{_slugify(query_name)}.png",
                show=args.show,
            )
        print(f"\nDemo outputs saved to {output_dir.resolve()}")
        return 0

    raise ValueError(f"Unsupported command: {args.command}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``clip-search`` and ``python -m src``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_command(args)


if __name__ == "__main__":
    raise SystemExit(main())

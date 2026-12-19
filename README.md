# CLIP Image Search Engine (Tiny-ImageNet)

A modular Python machine learning project implementing a **multimodal image search engine** (text-to-image and image-to-image) and **zero-shot classifier** using OpenAI CLIP on the Tiny-ImageNet validation dataset.

Converted from the Jupyter notebooks in [`HW3/`](HW3/) (which remain intact as reference).

## Project Structure

```text
.
├── pyproject.toml                   # Package metadata, dependencies, and `clip-search` CLI entrypoint
├── requirements.txt                 # Pip dependency list
├── src/
│   ├── config.py                    # SearchConfig dataclass + V2 (default) and V1 presets
│   ├── data.py                      # Tiny-ImageNet loading, class metadata, RGB conversion, web/local image loading
│   ├── model.py                     # CLIPEncoder (batched extraction, horizontal-flip TTA, prompt ensembling, checkpoint I/O)
│   ├── evaluation.py                # Zero-shot top-1/top-5 accuracy, per-class accuracy, confusion matrix analysis
│   ├── search.py                    # ImageSearchEngine (text-to-image, image-to-image, ranking & summaries)
│   ├── visualization.py             # Sample grids, search result panels, and confusion matrix plots
│   ├── cli.py                       # CLI subcommands: extract, evaluate, search-text, search-image, demo
│   └── __main__.py                  # Supports `python -m src`
├── tests/
│   ├── test_config.py               # Config preset, validation, and CLI parsing tests
│   └── test_pipeline.py             # Mocked end-to-end tests for data, encoder, evaluation, search, and plots
└── HW3/                             # Original homework notebooks and notebook tests
```

## Presets

| Preset | Backbone | Image Batch | Horizontal-Flip TTA | Class Prompting |
| :--- | :--- | :---: | :---: | :--- |
| **`v2`** *(default)* | `openai/clip-vit-base-patch16` | `32` | Enabled | 8 primary templates + 2 alias templates (ensembled & renormalized) |
| **`v1`** *(baseline)* | `openai/clip-vit-base-patch32` | `128` | Disabled | Single `"a photo of a {description}"` prompt per class |

Any preset option can be overridden individually via CLI flags (`--model-name`, `--batch-size`, `--text-batch-size`, `--tta` / `--no-tta`, `--prompt-ensemble` / `--no-prompt-ensemble`, `--device`).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## CLI Usage

You can invoke the CLI either via `clip-search` (after `pip install -e .`) or `python3 -m src`:

```bash
# 1. Extract and cache Tiny-ImageNet validation embeddings (V2 default)
clip-search extract --samples-plot outputs/dataset_samples.png

# 2. Run zero-shot evaluation (saves metrics JSON and confusion matrix PNG to outputs/)
clip-search evaluate

# Run the V1 baseline for comparison
clip-search evaluate --preset v1

# 3. Text-to-image search
clip-search search-text "a yellow school bus" --top-k 5 --save-plot outputs/school_bus.png

# 4. Image-to-image search (supports local paths or HTTP/HTTPS URLs)
clip-search search-image https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg --top-k 5 --save-plot outputs/dog.png

# 5. Run the full end-to-end demo (index, evaluation, 5 text queries, 5 web-image queries)
clip-search demo --output-dir outputs
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

Or with `pytest` (when installed):

```bash
pytest -v
```

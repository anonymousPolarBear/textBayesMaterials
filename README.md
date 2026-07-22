# textbayes

Reference implementation and experiment code for the paper **"Bayes-Error Bounds for Text Classification via Language-Model Perplexity"**.

The repository estimates the Bayes error of a text-classification task with class-conditional language models. Per-class held-out perplexity feeds an empirical KL proxy, Pinsker's inequality turns that into a total-variation radius (the two-sided certificate), and the fitted generative classifier yields the plug-in floor estimate beta_Q:

```text
per-class perplexity -> empirical KL proxy -> Pinsker radius -> two-sided certificate
class-conditional LMs -> generative classifier -> plug-in floor beta_Q (+ bootstrap CIs)
```

At realistic document lengths the assumption-light entropy plug-in saturates the certificate, so the two-sided interval clips to the vacuous `[0, 1]`; the paper analyses exactly when the certificate is informative. The operative empirical output is therefore the plug-in floor beta_Q with bootstrap confidence intervals, reported alongside the certificate components (per-class perplexity, empirical KL proxy, prior-weighted radius). The implementation clips negative empirical KL values to zero because finite samples and smoothed models can otherwise make the plug-in expression numerically negative.

## What this repository reproduces

Two estimator families sit behind one `LanguageModel` interface (`src/textbayes/language_models.py`):

- an add-alpha smoothed n-gram model with a word or character tokeniser (in `src/textbayes/language_models.py`) — fast, used for the tests and the controlled ablations;
- a class-conditional GPT-2 fine-tuning path (`src/textbayes/transformer_lm.py`) — the reference implementation behind the paper's headline floor table.

The paper's headline floors and every ablation table are recomputed end to end from this repository on four public Hugging Face datasets (AG News, IMDB, Emotion, Amazon Reviews Full) with seeded, committed configurations. The full four-dataset reference run (17 class-conditional fine-tunes plus all evaluations, including the 1,000-resample bootstrap) completes in about 1.5 GPU-hours on a single consumer GPU (16 GB, bf16); measured per-run costs are committed as `costs.csv` files.

**Scope caveat.** The Stack Overflow and HDFS per-class perplexities quoted in the paper come from the original submission's runs and are not reproducible from this repository; the paper reports no floor estimates for them and labels them accordingly.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,hf,transformer]"
```

The `hf` extra is needed to load datasets through Hugging Face. The `transformer` extra (torch, transformers, sentence-transformers) is needed for the GPT-2 reference runs and the embedding-based 1-NN baseline; the n-gram pipeline and tests run without it. Tested with Python 3.14, torch 2.13.0 (CUDA), transformers 5.14.1, datasets 5.0.0, sentence-transformers 5.6.0.

## Reproducing the paper's tables

Each experiment directory contains a seeded runner and a committed `summary.csv` holding the exact numbers reported in the paper (GPU runs also commit `costs.csv`). Hyperparameters for the transformer runs are the committed configs (`configs/ag_news_gpt2.yaml`, `imdb_gpt2.yaml`, `emotion_gpt2.yaml`, `amazon_gpt2.yaml`, plus `ag_news_distilgpt2.yaml` / `ag_news_gpt2medium.yaml` for the scale ladder); all runs use seed 7.

| Paper result | Directory | Runner |
|---|---|---|
| Headline floors: AG News, IMDB | `experiments/gpt2_reference/` | `run_gpt2_reference.py` |
| Headline floors: Emotion, Amazon | `experiments/gpt2_more_datasets/` | `run_gpt2_more_datasets.py` |
| Model-strength ablation | `experiments/gpt2_scaling/` | `run_gpt2_scaling.py` |
| Tokenisation ablation | `experiments/tokenisation/` | `run_tokenisation.py` |
| Sample-size ablation (n-gram) | `experiments/samplesize_ngram/` | `run_samplesize.py` |
| Sample-size sweep (GPT-2) | `experiments/gpt2_samplesize/` | `run_gpt2_samplesize.py` |
| Label-noise robustness | `experiments/noise/` | `run_noise_sweep.py` |
| Bootstrap confidence intervals | `experiments/bootstrap/` | `run_bootstrap.py` |
| Embedding-mediated 1-NN (Cover–Hart) baseline | `experiments/knn_baseline/` | `run_knn_baseline.py` |

Run any of them from the repository root, e.g.:

```bash
python3 experiments/gpt2_reference/run_gpt2_reference.py
```

## Run a Local Dataset

Prepare a CSV or JSONL file with text and label columns, then edit a config such as `configs/example.yaml`:

```yaml
dataset:
  source: local
  path: data/raw/my_dataset.csv
  text_column: text
  label_column: label
split:
  test_size: 0.2
  seed: 7
model:
  kind: ngram
  order: 3
  tokenizer: word
  alpha: 0.1
output: results/runs/my_dataset
```

Run:

```bash
textbayes run --config configs/example.yaml
```

## Run a Hugging Face Dataset

Install the optional `hf` dependency and use a config such as `configs/ag_news_ngram.yaml`:

```bash
textbayes run --config configs/ag_news_ngram.yaml
```

## Outputs

Each `textbayes run` invocation writes to the config's `output` directory:

- `class_metrics.csv`: class priors, token counts, perplexity, empirical KL proxy, and Pinsker radius.
- `summary.json`: plug-in floor estimate and the (typically vacuous) two-sided certificate endpoints.
- `predictions.csv`: held-out predictions and posterior probabilities.

Paper-style figures:

```bash
textbayes plot-paper --input results/runs/ag_news_ngram/class_metrics.csv
```

## Development

```bash
# Run tests
make test

# Lint
make lint
```

## Results

Committed experiment outputs live next to their runners under `experiments/*/summary.csv` (and `costs.csv` for GPU runs); raw run artefacts under `results/runs/` are not tracked.

## License

See [LICENSE](LICENSE).

# LoRA Fine-Tuning for OADS-URL Classification

Code for fine-tuning LLMs with LoRA to classify URLs of open access datasets and software (OADS-URLs) in scholarly documents. The task and class taxonomy follow [Context-Based URL Classification for Open Access Datasets and Software in Scholarly Documents](https://scholar.google.com/citations?view_op=view_citation&hl=en&user=7TC5ZCEAAAAJ&citation_for_view=7TC5ZCEAAAAJ:LkGwnXOMwfcC).

## Task

Given a URL and its surrounding sentences, classify the URL into one of six classes: `author-provided-dataset`, `author-provided-software`, `third-party-dataset`, `third-party-software`, `project`, and `general-url`. See the paper for the class definitions.

## Data

We use OADS-1K, which contains 1,154 annotated URLs.

| Class | Train | Test |
|---|---|---|
| third-party-software | 222 | 45 |
| third-party-dataset | 207 | 50 |
| author-provided-software | 160 | 44 |
| general-url | 146 | 29 |
| author-provided-dataset | 129 | 38 |
| project | 60 | 24 |
| Total | 924 | 230 |

The data is available from the authors on request. Each CSV file has four columns.

| Column | Content |
|---|---|
| `preceding` | Sentence before the target sentence |
| `target` | Sentence that contains the URL |
| `trailing` | Sentence after the target sentence |
| `label` | Class label |

## Method

Each model is loaded with a linear classification head on the last token. The pretrained weights are frozen, and LoRA adapters (rank 16, alpha 32, dropout 0.05) are trained on all attention and MLP projections together with the head. The input is the preceding, target, and trailing sentences, truncated to 384 tokens.

We train for 4 epochs with a learning rate of 1e-4 and an effective batch size of 16 (batch size 8 with 2 accumulation steps, or 4 with 4 for Qwen3-32B). All models are trained in 16-bit precision. We hold out 10% of the training set for validation and keep the epoch with the best validation macro-F1. Each model is trained with three seeds and evaluated on the same test set.

## Results

Accuracy and macro-F1 on the test set (230 URLs), as mean and standard deviation over three seeds (42, 1, and 2).

| Model | Accuracy (%) | Macro-F1 (%) |
|---|---|---|
| Mistral-7B-v0.3 | 78.84 ± 1.65 | 78.71 ± 1.19 |
| Qwen3-14B | 78.41 ± 3.90 | 78.57 ± 3.61 |
| Qwen3-4B | 77.54 ± 3.75 | 77.39 ± 4.33 |
| Qwen3-32B | 71.88 ± 0.66 | 72.86 ± 0.65 |

Mean F1 (%) per class over the three seeds.

| Class | Mistral-7B | Qwen3-4B | Qwen3-14B | Qwen3-32B |
|---|---|---|---|---|
| author-provided-dataset | 77.18 | 79.22 | 79.18 | 70.92 |
| author-provided-software | 76.24 | 79.00 | 79.86 | 76.76 |
| third-party-dataset | 83.43 | 80.71 | 79.33 | 65.65 |
| third-party-software | 78.45 | 73.35 | 74.65 | 70.44 |
| project | 81.38 | 80.19 | 82.11 | 86.99 |
| general-url | 75.59 | 71.86 | 76.32 | 66.37 |

Mistral-7B and Qwen3-14B reach the highest macro-F1. The difference between them (0.14 points) is smaller than the variation across seeds, and Mistral-7B varies less across seeds. Qwen3-32B is about 6 points below the other models. Results for each run are in `results/test_results.csv` and `results/per_class.csv`.

## Usage

Install the dependencies.

```bash
pip install -r requirements.txt
```

Train and evaluate a model.

```bash
python train_lora_oads.py \
    --train_file OADS_Train.csv \
    --test_file OADS_Test.csv \
    --label_col label \
    --text_cols preceding target trailing \
    --model Qwen/Qwen3-4B \
    --max_len 384 \
    --epochs 4 \
    --seed 42 \
    --out runs/qwen3-4b
```

Add `--qlora` to load the base model in 4-bit. To run 5-fold cross-validation on a single file, pass `--data <file> --folds 5` in place of `--train_file` and `--test_file`. Example Slurm scripts are in `scripts/`.

Each run saves its arguments, test metrics, test predictions, and LoRA adapter under `runs/<name>/`. To summarize all runs:

```bash
python collect_results.py --runs runs --out results
```

## Citation

If you use this code, please cite [Context-Based URL Classification for Open Access Datasets and Software in Scholarly Documents](https://scholar.google.com/citations?view_op=view_citation&hl=en&user=7TC5ZCEAAAAJ&citation_for_view=7TC5ZCEAAAAJ:LkGwnXOMwfcC).

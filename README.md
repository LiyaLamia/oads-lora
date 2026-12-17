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

We train with a learning rate of 1e-4 and an effective batch size of 16 (batch size 8 with 2 accumulation steps, or 4 with 4 for Qwen3-32B), in 16-bit precision. We hold out 10% of the training set for validation, evaluate after every epoch, and keep the epoch with the best validation macro-F1. Training runs for up to 20 epochs and stops early when validation macro-F1 has not improved for 4 consecutive epochs. Each model is trained with three seeds and evaluated on the same test set.

## Results

Accuracy and macro-F1 on the test set (230 URLs), as mean and standard deviation over three seeds (42, 1, and 2).

| Model | Accuracy (%) | Macro-F1 (%) |
|---|---|---|
| Mistral-7B-v0.3 | 82.17 ± 1.90 | 82.61 ± 1.71 |
| Qwen3-4B | 81.88 ± 1.40 | 81.99 ± 1.44 |
| Qwen3-14B | 81.30 ± 2.30 | 81.00 ± 2.24 |
| Qwen3-32B | 77.83 ± 3.86 | 78.44 ± 3.62 |

Mistral-7B-v0.3 and Qwen3-4B give the highest macro-F1, and the gap between them is smaller than the variation across seeds. Model size does not predict accuracy here: the 4B model matches the 14B and 32B models, and Qwen3-32B is the weakest of the four. With 924 training examples, scaling the model past a few billion parameters brings no benefit on this task.

We also measured the effect of the training budget. An earlier set of runs capped training at 4 epochs, which is 208 optimizer steps at an effective batch size of 16. Raising the cap to 20 epochs with early stopping improved every model.

| Model | 4 epochs | Up to 20 epochs | Difference |
|---|---|---|---|
| Mistral-7B-v0.3 | 78.71 ± 1.19 | 82.61 ± 1.71 | +3.90 |
| Qwen3-4B | 77.39 ± 4.33 | 81.99 ± 1.44 | +4.60 |
| Qwen3-14B | 78.57 ± 3.61 | 81.00 ± 2.24 | +2.43 |
| Qwen3-32B | 72.86 ± 0.65 | 78.44 ± 3.62 | +5.58 |

Qwen3-32B gained the most, which indicates that the 4-epoch budget had left the larger model undertrained rather than that it was unsuited to the task. Seed-to-seed variation also fell for Qwen3-4B and Qwen3-14B under the longer schedule.

Results for every run are in `results/test_results.csv` and `results/per_class.csv`.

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
    --epochs 20 \
    --patience 4 \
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

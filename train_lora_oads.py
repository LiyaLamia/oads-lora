#!/usr/bin/env python
"""Fine-tune a decoder LLM with LoRA as a sequence classifier for OADS-URLs.

Train/test mode:
    python train_lora_oads.py --train_file OADS_Train.csv --test_file OADS_Test.csv \
        --label_col label --text_cols preceding target trailing \
        --model Qwen/Qwen3-4B --max_len 384 --epochs 4 --out runs/qwen3-4b

Cross-validation mode:
    python train_lora_oads.py --data OADS_All.csv --folds 5 ...

Add --qlora to load the base model in 4-bit.
"""
import argparse
import inspect
import json
import os
import random

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

# transformers v5 dropped warmup_ratio; warmup_steps now takes a ratio in [0, 1)
WARMUP = ({"warmup_ratio": 0.05}
          if "warmup_ratio" in inspect.signature(TrainingArguments.__init__).parameters
          else {"warmup_steps": 0.05})

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", help="One file for k-fold cross-validation (CSV, TSV, JSON, JSONL, XLSX)")
    p.add_argument("--train_file", help="Training file (use with --test_file instead of --data)")
    p.add_argument("--test_file", help="Held-out test file")
    p.add_argument("--label_col", required=True)
    p.add_argument("--text_cols", nargs="+", required=True,
                   help="Columns joined into the model input, e.g. url sentence")
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--out", required=True)
    p.add_argument("--qlora", action="store_true", help="Load base model in 4-bit (use for 7-8B on V100)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--val_frac", type=float, default=0.1, help="Part of each training fold used for early stopping")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--class_weights", action="store_true", help="Weight the loss by inverse class frequency")
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--only_fold", type=int, default=None, help="Run a single fold (0-based), e.g. as a Slurm array task")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".tsv":
        return pd.read_csv(path, sep="\t")
    if ext == ".jsonl":
        return pd.read_json(path, lines=True)
    if ext == ".json":
        return pd.read_json(path)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file type: {ext}")


def build_text(row, cols):
    # "preceding: ...\ntarget: ...\ntrailing: ..."
    return "\n".join(f"{c}: {'' if pd.isna(row[c]) else str(row[c]).strip()}" for c in cols)


class WeightedTrainer(Trainer):
    def __init__(self, *a, class_weights=None, **kw):
        super().__init__(*a, **kw)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits.float()
        w = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss = torch.nn.functional.cross_entropy(logits, labels, weight=w)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
    }


def make_model(args, n_labels, id2label, label2id, tokenizer, use_bf16):
    if not torch.cuda.is_available():
        dtype = torch.float32  # CPU, for testing
    else:
        dtype = torch.bfloat16 if use_bf16 else torch.float16
    kw = dict(num_labels=n_labels, id2label=id2label, label2id=label2id,
              dtype=dtype, attn_implementation="sdpa")
    if args.qlora:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        kw["device_map"] = {"": 0}
    model = AutoModelForSequenceClassification.from_pretrained(args.model, **kw)
    model.config.pad_token_id = tokenizer.pad_token_id

    if args.qlora:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,  # also trains the score head
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=LORA_TARGETS, bias="none",
    )
    model = get_peft_model(model, lora_cfg)

    # keep trainable weights in fp32 for mixed-precision training
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()
    return model


def run_fold(fold, train_df, test_df, args, labels, tokenizer, use_bf16):
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}
    fold_dir = os.path.join(args.out, f"fold{fold}")
    os.makedirs(fold_dir, exist_ok=True)

    tr_df, va_df = train_test_split(train_df, test_size=args.val_frac,
                                    stratify=train_df["label_id"], random_state=args.seed)

    def to_ds(df):
        ds = Dataset.from_pandas(df[["text", "label_id"]].rename(columns={"label_id": "labels"}),
                                 preserve_index=False)
        return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=args.max_len),
                      batched=True, remove_columns=["text"])

    ds_tr, ds_va, ds_te = to_ds(tr_df), to_ds(va_df), to_ds(test_df)

    model = make_model(args, len(labels), id2label, label2id, tokenizer, use_bf16)

    cw = None
    if args.class_weights:
        counts = np.bincount(tr_df["label_id"], minlength=len(labels)).astype(float)
        cw = torch.tensor(counts.sum() / (len(labels) * np.maximum(counts, 1)), dtype=torch.float)

    targs = TrainingArguments(
        output_dir=fold_dir,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch * 2,
        gradient_accumulation_steps=args.grad_accum,
        **WARMUP,
        lr_scheduler_type="cosine",
        weight_decay=0.0,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=10,
        bf16=use_bf16,
        fp16=torch.cuda.is_available() and not use_bf16,
        optim="paged_adamw_8bit" if args.qlora else "adamw_torch",
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=2,
    )

    trainer = WeightedTrainer(
        model=model, args=targs,
        train_dataset=ds_tr, eval_dataset=ds_va,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
        class_weights=cw,
    )
    trainer.train()

    # evaluate on the held-out set
    pred = trainer.predict(ds_te)
    y_pred = pred.predictions.argmax(-1)
    y_true = test_df["label_id"].to_numpy()
    probs = torch.softmax(torch.tensor(pred.predictions, dtype=torch.float), dim=-1).numpy()

    out = test_df.drop(columns=["label_id"]).copy()
    out["pred"] = [id2label[i] for i in y_pred]
    out["confidence"] = probs.max(1)
    out.to_csv(os.path.join(fold_dir, "test_predictions.csv"), index=False)

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(len(labels)), zero_division=0)
    res = {
        "fold": fold,
        "n_test": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {labels[i]: {"precision": float(p[i]), "recall": float(r[i]),
                                  "f1": float(f[i]), "support": int(s[i])} for i in range(len(labels))},
    }
    with open(os.path.join(fold_dir, "metrics.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(classification_report(y_true, y_pred, labels=range(len(labels)),
                                target_names=[str(l) for l in labels], zero_division=0))

    trainer.save_model(os.path.join(fold_dir, "best_adapter"))
    del trainer, model
    torch.cuda.empty_cache()
    return res


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    # V100 (CC 7.0) reports emulated bf16 support, so check the compute capability
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'} | "
          f"precision: {'bf16' if use_bf16 else 'fp16'} | qlora: {args.qlora}")

    split_mode = bool(args.train_file and args.test_file)
    if not split_mode and not args.data:
        raise SystemExit("Give either --data (cross-validation) or both --train_file and --test_file")

    def prep(path):
        d = load_table(path)
        missing = [c for c in [args.label_col, *args.text_cols] if c not in d.columns]
        if missing:
            raise SystemExit(f"{path}: columns not found: {missing}. Available: {list(d.columns)}")
        d = d.dropna(subset=[args.label_col]).reset_index(drop=True)
        d["text"] = d.apply(lambda r: build_text(r, args.text_cols), axis=1)
        return d

    if split_mode:
        train_df, test_df = prep(args.train_file), prep(args.test_file)
        all_labels = pd.concat([train_df[args.label_col], test_df[args.label_col]])
    else:
        df = prep(args.data)
        all_labels = df[args.label_col]

    labels = sorted(all_labels.astype(str).unique())
    label2id = {l: i for i, l in enumerate(labels)}
    for d in ([train_df, test_df] if split_mode else [df]):
        d["label_id"] = d[args.label_col].astype(str).map(label2id)
    if split_mode:
        print(f"train: {len(train_df)} {train_df[args.label_col].value_counts().to_dict()}")
        print(f"test:  {len(test_df)} {test_df[args.label_col].value_counts().to_dict()}")
    else:
        print(f"{len(df)} samples, {len(labels)} classes: {df[args.label_col].value_counts().to_dict()}")
    with open(os.path.join(args.out, "config.json"), "w") as fh:
        json.dump({**vars(args), "labels": labels, "precision": "bf16" if use_bf16 else "fp16"}, fh, indent=2)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if split_mode:
        print("\n===== Train/test split =====")
        res = run_fold("_test", train_df, test_df, args, labels, tokenizer, use_bf16)
        print(f"\nTest results: accuracy={res['accuracy']:.4f} macro_f1={res['macro_f1']:.4f}")
        return

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    results = []
    for fold, (tr_idx, te_idx) in enumerate(skf.split(df, df["label_id"])):
        if args.only_fold is not None and fold != args.only_fold:
            continue
        print(f"\n===== Fold {fold + 1}/{args.folds} =====")
        results.append(run_fold(fold, df.iloc[tr_idx], df.iloc[te_idx], args, labels, tokenizer, use_bf16))

    if len(results) > 1:
        summary = {k: {"mean": float(np.mean([r[k] for r in results])),
                       "std": float(np.std([r[k] for r in results]))}
                   for k in ("accuracy", "macro_f1", "weighted_f1")}
        summary["folds"] = results
        with open(os.path.join(args.out, "cv_summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2)
        print("\nCV summary:", {k: summary[k] for k in ("accuracy", "macro_f1", "weighted_f1")})


if __name__ == "__main__":
    main()

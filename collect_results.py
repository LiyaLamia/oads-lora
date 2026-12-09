#!/usr/bin/env python
"""Collect test metrics from runs/ into results/.

Writes
    results/test_results.csv   one row per run
    results/per_class.csv      per-class precision, recall, and F1 for each run
    results/summary.md         mean and standard deviation over seeds for each model
    results/runs/<run>/        config.json and metrics.json of each run

Usage
    python collect_results.py --runs runs --out results
"""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    runs_dir, out_dir = Path(args.runs), Path(args.out)
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)

    rows, class_rows = [], []
    for metrics_path in sorted(runs_dir.glob("*/fold_test/metrics.json")):
        run_dir = metrics_path.parent.parent
        cfg = json.loads((run_dir / "config.json").read_text())
        m = json.loads(metrics_path.read_text())

        rows.append({
            "run": run_dir.name,
            "model": cfg["model"],
            "qlora": cfg.get("qlora", False),
            "precision": cfg.get("precision"),
            "epochs": cfg.get("epochs"),
            "seed": cfg.get("seed"),
            "n_test": m["n_test"],
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"],
        })
        for label, v in m["per_class"].items():
            class_rows.append({"run": run_dir.name, "model": cfg["model"], "seed": cfg.get("seed"),
                               "label": label, **v})

        dest = out_dir / "runs" / run_dir.name
        dest.mkdir(exist_ok=True)
        shutil.copy(run_dir / "config.json", dest / "config.json")
        shutil.copy(metrics_path, dest / "metrics.json")

    if not rows:
        raise SystemExit(f"No runs found under {runs_dir}/*/fold_test/metrics.json")

    df = pd.DataFrame(rows).sort_values(["model", "qlora", "epochs", "seed"])
    df.to_csv(out_dir / "test_results.csv", index=False)
    pd.DataFrame(class_rows).to_csv(out_dir / "per_class.csv", index=False)

    grp = df.groupby(["model", "qlora", "epochs"])
    summary = grp.agg(
        seeds=("seed", "count"),
        acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
        f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
    ).reset_index()

    def pct(mean, std, n):
        return f"{100 * mean:.2f}" if n < 2 else f"{100 * mean:.2f} ± {100 * std:.2f}"

    lines = [
        "| Model | 4-bit | Epochs | Seeds | Accuracy (%) | Macro-F1 (%) |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in summary.iterrows():
        lines.append(f"| {r['model']} | {'yes' if r['qlora'] else 'no'} | {r['epochs']} | {r['seeds']} | "
                     f"{pct(r['acc_mean'], r['acc_std'], r['seeds'])} | "
                     f"{pct(r['f1_mean'], r['f1_std'], r['seeds'])} |")

    lines += ["", "| Run | Seed | Accuracy (%) | Macro-F1 (%) |", "|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {r['run']} | {r['seed']} | {100 * r['accuracy']:.2f} | {100 * r['macro_f1']:.2f} |")

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

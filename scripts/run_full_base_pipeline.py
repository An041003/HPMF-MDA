from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = ROOT / "outputs" / "summary"
LOG_DIR = ROOT / "outputs" / "logs"
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


METRIC_COLS = ["auc", "aupr", "f1", "accuracy", "precision", "recall", "specificity"]


def run_step(name: str, command: list[str]) -> None:
    print(f"\n===== {name} =====", flush=True)
    start = time.time()
    log_path = LOG_DIR / f"{name}.log"
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log_file.write(line)
        rc = proc.wait()
    minutes = (time.time() - start) / 60.0
    if rc != 0:
        raise RuntimeError(f"{name} failed with exit code {rc}. See {log_path}")
    print(f"===== {name} done in {minutes:.2f} minutes =====", flush=True)


def read_mean_std(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, header=[0, 1], index_col=0)
    rows = []
    for model in raw.index:
        row = {"model": model}
        for metric in METRIC_COLS:
            row[metric] = float(raw.loc[model, (metric, "mean")])
            if (metric, "std") in raw.columns:
                row[f"{metric}_std"] = float(raw.loc[model, (metric, "std")])
        rows.append(row)
    return pd.DataFrame(rows)


def prediction_confusion(metrics_dir: Path, model: str) -> dict[str, int]:
    frames = []
    for path in metrics_dir.glob("predictions_*_fold_*.csv"):
        df = pd.read_csv(path)
        if "model" in df.columns and model in set(df["model"].astype(str)):
            frames.append(df[df["model"].astype(str) == model])
    if not frames:
        return {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    pred = pd.concat(frames, ignore_index=True)
    y_true = pred["label"].astype(int).to_numpy()
    y_pred = (pred["score"].astype(float).to_numpy() >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)}


def summarize() -> None:
    pcac_dir = ROOT / "outputs" / "pcacfmda_fair_protocol" / "metrics"
    hpmf_dir = ROOT / "outputs" / "pcacfmda_data" / "metrics"

    pcac = read_mean_std(pcac_dir / "mean_std_results.csv")
    hpmf = read_mean_std(hpmf_dir / "mean_std_results.csv")
    comparison = pd.concat([pcac, hpmf], ignore_index=True)

    comparison["protocol"] = np.where(
        comparison["model"].eq("PCACFMDA-no-leak"),
        "PCACFMDA no-leak baseline",
        "HPMF-MDA base no-leak",
    )
    ordered_cols = ["protocol", "model"] + [c for c in comparison.columns if c not in {"protocol", "model"}]
    comparison = comparison[ordered_cols]
    comparison.to_csv(SUMMARY_DIR / "full_base_comparison.csv", index=False)

    hard = pd.concat(
        [
            pd.read_csv(pcac_dir / "hard_case_results.csv"),
            pd.read_csv(hpmf_dir / "hard_case_results.csv"),
        ],
        ignore_index=True,
    )
    hard_summary = (
        hard.groupby(["model", "case"], as_index=False)[METRIC_COLS]
        .mean(numeric_only=True)
        .sort_values(["case", "model"])
    )
    hard_summary.to_csv(SUMMARY_DIR / "hard_case_comparison.csv", index=False)

    conf_rows = []
    for metrics_dir, model in [
        (pcac_dir, "PCACFMDA-no-leak"),
        (hpmf_dir, "Baseline-Feature"),
        (hpmf_dir, "+ Graph"),
        (hpmf_dir, "+ PairGate"),
        (hpmf_dir, "Full HPMF-MDA"),
    ]:
        row = {"model": model}
        row.update(prediction_confusion(metrics_dir, model))
        conf_rows.append(row)
    pd.DataFrame(conf_rows).to_csv(SUMMARY_DIR / "confusion_matrix_comparison.csv", index=False)

    pcac_row = comparison[comparison["model"] == "PCACFMDA-no-leak"].iloc[0]
    full_row = comparison[comparison["model"] == "Full HPMF-MDA"].iloc[0]
    deltas = {metric: full_row[metric] - pcac_row[metric] for metric in METRIC_COLS}

    report = [
        "# Full Base Run Report",
        "",
        "## Files Generated",
        "",
        "- `outputs/pcacfmda_fair_protocol/metrics/`: PCACFMDA no-leak run.",
        "- `outputs/pcacfmda_data/metrics/`: HPMF-MDA base ablation run.",
        "- `outputs/pcacfmda_data/checkpoints/`: trained HPMF-MDA model checkpoints.",
        "- `outputs/summary/full_base_comparison.csv`: main metric comparison.",
        "- `outputs/summary/hard_case_comparison.csv`: low-degree hard-case comparison.",
        "- `outputs/summary/confusion_matrix_comparison.csv`: aggregate threshold-0.5 confusion matrix.",
        "",
        "## Main Result",
        "",
        "| Model | AUC | AUPR | F1 | Accuracy | Precision | Recall | Specificity |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in comparison.iterrows():
        report.append(
            f"| {row['model']} | {row['auc']:.4f} | {row['aupr']:.4f} | {row['f1']:.4f} | "
            f"{row['accuracy']:.4f} | {row['precision']:.4f} | {row['recall']:.4f} | {row['specificity']:.4f} |"
        )

    report.extend(
        [
            "",
            "## Full HPMF-MDA vs PCACFMDA no-leak",
            "",
            f"- AUC delta: {deltas['auc']:+.4f}",
            f"- AUPR delta: {deltas['aupr']:+.4f}",
            f"- F1 delta: {deltas['f1']:+.4f}",
            f"- Recall delta: {deltas['recall']:+.4f}",
            f"- Precision delta: {deltas['precision']:+.4f}",
            f"- Specificity delta: {deltas['specificity']:+.4f}",
            "",
            "## Correct Interpretation",
            "",
            "This package reruns the fair no-leak PCACFMDA baseline and the HPMF-MDA base ablations.",
            "The intended claim is not that the base beats the original PCACFMDA paper-style result.",
            "The intended claim is that Full HPMF-MDA improves over PCACFMDA-no-leak, especially in recall and low-degree hard cases.",
            "",
        ]
    )
    (SUMMARY_DIR / "FULL_BASE_RUN_REPORT.md").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    required = [
        ROOT / "baselines" / "PCACFMDA" / "datasets495" / "interaction.txt",
        ROOT / "notebooks" / "HPMF_MDA_local_gpu.ipynb",
        ROOT / "scripts" / "run_pcacfmda_fair_protocol.py",
        ROOT / "scripts" / "run_hpmf_pcacfmda_data.py",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required package files:\n" + "\n".join(missing))

    py = sys.executable
    run_step("01_pcacfmda_no_leak", [py, "scripts/run_pcacfmda_fair_protocol.py"])
    run_step("02_hpmf_mda_base", [py, "scripts/run_hpmf_pcacfmda_data.py"])
    summarize()
    print("\nDONE. Open outputs/summary/FULL_BASE_RUN_REPORT.md for the final summary.")


if __name__ == "__main__":
    main()

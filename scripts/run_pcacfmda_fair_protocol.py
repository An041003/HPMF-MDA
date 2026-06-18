from __future__ import annotations

import ast
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, RandomForestClassifier, StackingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "baselines" / "PCACFMDA" / "datasets495"
OUT_DIR = ROOT / "outputs" / "pcacfmda_fair_protocol"
METRICS_DIR = OUT_DIR / "metrics"
for path in [METRICS_DIR]:
    path.mkdir(parents=True, exist_ok=True)

SEED = 42
FOLDS = 5
NEGATIVE_RATIO = 1
PCA_VARIANCE = 0.95
PROGRESS_LOG = METRICS_DIR / "progress.log"


def log(message: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    with PROGRESS_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def clean_name(value: object) -> str:
    text = str(value).strip()
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list) and parsed:
            return str(parsed[0])
        return str(parsed)
    except Exception:
        return text.strip("\"'")


def clean_similarity(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    x = 0.5 * (x + x.T)
    x = np.clip(x, 0.0, 1.0)
    np.fill_diagonal(x, 1.0)
    return x


def gip_similarity(profile: np.ndarray) -> np.ndarray:
    profile = profile.astype(np.float32)
    sq_norm = np.sum(profile * profile, axis=1)
    gamma = 1.0 / (np.mean(sq_norm) + 1e-8)
    dist2 = sq_norm[:, None] + sq_norm[None, :] - 2.0 * (profile @ profile.T)
    sim = np.exp(-gamma * np.maximum(dist2, 0.0)).astype(np.float32)
    np.fill_diagonal(sim, 1.0)
    return sim


def pcacfmda_integrated_similarity(static_sim: np.ndarray, gip_sim: np.ndarray) -> np.ndarray:
    out = np.where(static_sim == 0.0, gip_sim, 0.5 * (static_sim + gip_sim))
    np.fill_diagonal(out, 1.0)
    return out.astype(np.float32)


def build_pcacfmda_features(pairs: np.ndarray, A_train: np.ndarray, im: np.ndarray, id_: np.ndarray) -> np.ndarray:
    m = pairs[:, 0]
    d = pairs[:, 1]
    return np.concatenate(
        [
            im[m],
            A_train[:, d].T,
            A_train[m],
            id_[d],
        ],
        axis=1,
    ).astype(np.float32)


def sample_negatives(rng: np.random.Generator, unknown_pairs: np.ndarray, count: int) -> np.ndarray:
    idx = rng.choice(len(unknown_pairs), size=count, replace=len(unknown_pairs) < count)
    return unknown_pairs[idx]


def metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    y_pred = (y_score >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "auc": roc_auc_score(y_true, y_score),
        "aupr": average_precision_score(y_true, y_score),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / max(tn + fp, 1),
    }


def build_classifier() -> StackingClassifier:
    estimators = [
        ("rf1", RandomForestClassifier(n_estimators=50, random_state=1, n_jobs=-1, class_weight="balanced_subsample")),
        ("rf2", RandomForestClassifier(n_estimators=50, random_state=2, n_jobs=-1, class_weight="balanced_subsample")),
        ("extra", ExtraTreesClassifier(n_estimators=50, random_state=3, n_jobs=-1, class_weight="balanced")),
        ("ada", AdaBoostClassifier(n_estimators=50, random_state=4)),
    ]
    final_estimator = SVC(random_state=1, probability=True, kernel="poly", cache_size=1024)
    return StackingClassifier(
        estimators=estimators,
        final_estimator=final_estimator,
        stack_method="predict_proba",
        passthrough=True,
        cv=5,
        n_jobs=-1,
    )


def run() -> None:
    PROGRESS_LOG.write_text("", encoding="utf-8")
    A_full = np.loadtxt(DATA_DIR / "interaction.txt", dtype=np.float32, delimiter=" ")
    m_fsm = clean_similarity(np.loadtxt(DATA_DIR / "M_FSM.txt", dtype=np.float32))
    d_ssm = clean_similarity(
        (
            np.loadtxt(DATA_DIR / "D_SSM1.txt", dtype=np.float32)
            + np.loadtxt(DATA_DIR / "D_SSM2.txt", dtype=np.float32)
        )
        / 2.0
    )

    mirna_df = pd.read_csv(DATA_DIR / "miRNA_name.csv")
    disease_df = pd.read_csv(DATA_DIR / "disease_name.csv")
    mirnas = mirna_df["miRNA"].astype(str).tolist()
    diseases = [clean_name(v) for v in disease_df["disease"].tolist()]

    positive_pairs = np.argwhere(A_full == 1).astype(np.int64)
    unknown_pairs = np.argwhere(A_full == 0).astype(np.int64)
    log(
        f"PCACFMDA fair protocol start A={A_full.shape} positives={len(positive_pairs)} "
        f"unknown={len(unknown_pairs)} folds={FOLDS}"
    )

    kf = KFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    fold_rows = []
    hard_rows = []

    for fold_id, (train_idx, test_idx) in enumerate(kf.split(positive_pairs), start=1):
        rng = np.random.default_rng(SEED + fold_id)
        train_pos = positive_pairs[train_idx]
        test_pos = positive_pairs[test_idx]

        A_train = A_full.copy()
        A_train[test_pos[:, 0], test_pos[:, 1]] = 0.0

        m_gip = gip_similarity(A_train)
        d_gip = gip_similarity(A_train.T)
        im = pcacfmda_integrated_similarity(m_fsm, m_gip)
        id_ = pcacfmda_integrated_similarity(d_ssm, d_gip)

        train_neg = sample_negatives(rng, unknown_pairs, len(train_pos) * NEGATIVE_RATIO)
        test_neg = sample_negatives(rng, unknown_pairs, len(test_pos))

        train_pairs = np.concatenate([train_pos, train_neg], axis=0)
        y_train = np.concatenate([np.ones(len(train_pos)), np.zeros(len(train_neg))]).astype(int)
        test_pairs = np.concatenate([test_pos, test_neg], axis=0)
        y_test = np.concatenate([np.ones(len(test_pos)), np.zeros(len(test_neg))]).astype(int)

        order = rng.permutation(len(train_pairs))
        train_pairs = train_pairs[order]
        y_train = y_train[order]

        x_train_raw = build_pcacfmda_features(train_pairs, A_train, im, id_)
        x_test_raw = build_pcacfmda_features(test_pairs, A_train, im, id_)

        pca = PCA(n_components=PCA_VARIANCE, svd_solver="full", random_state=SEED)
        x_train = pca.fit_transform(x_train_raw)
        x_test = pca.transform(x_test_raw)

        log(
            f"fold={fold_id} train={x_train.shape} test={x_test.shape} "
            f"pca_components={x_train.shape[1]}"
        )
        clf = build_classifier()
        t0 = time.time()
        clf.fit(x_train, y_train)
        y_score = clf.predict_proba(x_test)[:, 1]
        row = metrics(y_test, y_score)
        row.update({"model": "PCACFMDA-no-leak", "fold": fold_id, "pca_components": x_train.shape[1]})
        fold_rows.append(row)

        deg_m = A_train.sum(axis=1)
        deg_d = A_train.sum(axis=0)
        thr_m = np.percentile(deg_m, 20)
        thr_d = np.percentile(deg_d, 20)
        masks = {
            "low_miRNA": deg_m[test_pairs[:, 0]] <= thr_m,
            "low_disease": deg_d[test_pairs[:, 1]] <= thr_d,
        }
        masks["low_pair"] = masks["low_miRNA"] | masks["low_disease"]
        for case, mask in masks.items():
            if mask.sum() and len(np.unique(y_test[mask])) == 2:
                hard = metrics(y_test[mask], y_score[mask])
            else:
                hard = {k: np.nan for k in ["auc", "aupr", "f1", "accuracy", "precision", "recall", "specificity"]}
            hard.update({"model": "PCACFMDA-no-leak", "fold": fold_id, "case": case, "n": int(mask.sum())})
            hard_rows.append(hard)

        pred = pd.DataFrame(
            {
                "model": "PCACFMDA-no-leak",
                "fold": fold_id,
                "miRNA_idx": test_pairs[:, 0],
                "disease_idx": test_pairs[:, 1],
                "miRNA": [mirnas[i] for i in test_pairs[:, 0]],
                "disease": [diseases[i] for i in test_pairs[:, 1]],
                "label": y_test,
                "score": y_score,
            }
        )
        pred.to_csv(METRICS_DIR / f"predictions_PCACFMDA_no_leak_fold_{fold_id}.csv", index=False)

        pd.DataFrame(fold_rows).to_csv(METRICS_DIR / "fold_results.csv", index=False)
        pd.DataFrame(hard_rows).to_csv(METRICS_DIR / "hard_case_results.csv", index=False)
        log(
            f"DONE fold={fold_id} auc={row['auc']:.5f} aupr={row['aupr']:.5f} "
            f"f1={row['f1']:.5f} precision={row['precision']:.5f} recall={row['recall']:.5f} "
            f"seconds={time.time() - t0:.1f}"
        )

    fold_df = pd.DataFrame(fold_rows)
    mean_std = fold_df.groupby("model")[
        ["auc", "aupr", "f1", "accuracy", "precision", "recall", "specificity"]
    ].agg(["mean", "std"])
    mean_std.to_csv(METRICS_DIR / "mean_std_results.csv")
    log("PCACFMDA fair protocol done")
    print(mean_std)


if __name__ == "__main__":
    run()

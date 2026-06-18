from __future__ import annotations

import ast
import warnings
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "HPMF_MDA_local_gpu.ipynb"
DATA_DIR = ROOT / "baselines" / "PCACFMDA" / "datasets495"
OUTPUT_DIR = ROOT / "outputs" / "pcacfmda_data"


def clean_name(value: object) -> str:
    text = str(value).strip()
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list) and parsed:
            return str(parsed[0])
        return str(parsed)
    except Exception:
        return text.strip("\"'")


def clean_similarity(x, np):
    x = np.nan_to_num(x.astype("float32"), nan=0.0, posinf=1.0, neginf=0.0)
    x = 0.5 * (x + x.T)
    x = np.clip(x, 0.0, 1.0)
    np.fill_diagonal(x, 1.0)
    return x.astype("float32")


def main() -> None:
    warnings.filterwarnings("ignore", message="Cell is missing an id field.*")
    ns = {}
    nb = nbformat.read(NOTEBOOK, as_version=4)
    code_cells = [cell.source for cell in nb.cells if cell.cell_type == "code"]

    # Execute imports and config only. Skip the v3_alldata.xlsx loader cell.
    exec(code_cells[1], ns)
    exec(code_cells[2], ns)

    np = ns["np"]
    pd = ns["pd"]
    time = ns["time"]
    KFold = ns["KFold"]
    CFG = ns["CFG"]

    pcacfmda_output = OUTPUT_DIR
    ns["OUTPUT_DIR"] = pcacfmda_output
    ns["METRICS_DIR"] = pcacfmda_output / "metrics"
    ns["CHECKPOINT_DIR"] = pcacfmda_output / "checkpoints"
    ns["FIGURE_DIR"] = pcacfmda_output / "figures"
    for path in [ns["METRICS_DIR"], ns["CHECKPOINT_DIR"], ns["FIGURE_DIR"]]:
        path.mkdir(parents=True, exist_ok=True)

    A_full = np.loadtxt(DATA_DIR / "interaction.txt", dtype=np.float32, delimiter=" ")
    m_fsm = clean_similarity(np.loadtxt(DATA_DIR / "M_FSM.txt", dtype=np.float32), np)
    d_ssm1 = np.loadtxt(DATA_DIR / "D_SSM1.txt", dtype=np.float32)
    d_ssm2 = np.loadtxt(DATA_DIR / "D_SSM2.txt", dtype=np.float32)
    d_ssm = clean_similarity((d_ssm1 + d_ssm2) / 2.0, np)

    mirna_df = pd.read_csv(DATA_DIR / "miRNA_name.csv")
    disease_df = pd.read_csv(DATA_DIR / "disease_name.csv")
    mirnas = mirna_df["miRNA"].astype(str).tolist()
    diseases = [clean_name(v) for v in disease_df["disease"].tolist()]

    ns["A_full"] = A_full
    ns["MIRNAS"] = mirnas
    ns["DISEASES"] = diseases
    ns["MIR_TO_IDX"] = {v: i for i, v in enumerate(mirnas)}
    ns["DIS_TO_IDX"] = {v: i for i, v in enumerate(diseases)}
    ns["MSS_STATIC"] = m_fsm
    ns["DSS_STATIC"] = d_ssm
    ns["NUM_M"], ns["NUM_D"] = A_full.shape
    ns["positive_pairs"] = np.argwhere(A_full == 1).astype(np.int64)
    ns["unknown_pairs"] = np.argwhere(A_full == 0).astype(np.int64)

    print("PCACFMDA data loaded")
    print("A:", A_full.shape, "positives:", len(ns["positive_pairs"]), "unknown:", len(ns["unknown_pairs"]))
    print("density:", float(A_full.mean()))

    # Execute fold-time utilities, model definitions, and training helpers.
    exec(code_cells[4], ns)
    exec(code_cells[5], ns)
    exec(code_cells[6], ns)
    ns["tqdm"] = lambda iterable, **kwargs: iterable

    ns["PROGRESS_LOG"] = ns["METRICS_DIR"] / "progress_hpmf_pcacfmda_data.log"
    ns["PROGRESS_LOG"].write_text("", encoding="utf-8")

    ablations = [
        {"name": "Baseline-Feature", "use_graph": False, "use_gate": False, "use_reliable_negative": False, "use_degree": False},
        {"name": "+ Graph", "use_graph": True, "use_gate": False, "use_reliable_negative": False, "use_degree": False},
        {"name": "+ PairGate", "use_graph": True, "use_gate": True, "use_reliable_negative": False, "use_degree": False},
        {"name": "Full HPMF-MDA", "use_graph": True, "use_gate": True, "use_reliable_negative": True, "use_degree": True},
    ]

    kf = KFold(n_splits=CFG.folds, shuffle=True, random_state=CFG.seed)
    fold_splits = list(kf.split(ns["positive_pairs"]))
    if CFG.max_folds is not None:
        fold_splits = fold_splits[: CFG.max_folds]

    all_metrics, all_hard, all_gate, all_history = [], [], [], []
    start = time.time()
    ns["log_progress"](
        f"PCACFMDA-DATA RUN START ablations={len(ablations)} folds={len(fold_splits)} "
        f"epochs={CFG.epochs} device={ns['DEVICE']}"
    )

    for model_i, flags in enumerate(ablations, start=1):
        model_name = flags["name"]
        for fold_id, (train_idx, test_idx) in enumerate(fold_splits, start=1):
            rng = np.random.default_rng(CFG.seed + model_i * 1000 + fold_id)
            train_pos = ns["positive_pairs"][train_idx]
            test_pos = ns["positive_pairs"][test_idx]
            metrics, hard_rows, gate, history = ns["train_one_fold"](
                model_name, flags, fold_id, train_pos, test_pos, ns["unknown_pairs"], rng
            )
            all_metrics.append(metrics)
            all_hard.extend(hard_rows)
            all_gate.append(gate)
            history["model"] = model_name
            history["fold"] = fold_id
            all_history.append(history)

            pd.DataFrame(all_metrics).to_csv(ns["METRICS_DIR"] / "fold_results.csv", index=False)
            pd.DataFrame(all_hard).to_csv(ns["METRICS_DIR"] / "hard_case_results.csv", index=False)
            pd.concat(all_gate, ignore_index=True).to_csv(ns["METRICS_DIR"] / "gate_analysis.csv", index=False)
            pd.concat(all_history, ignore_index=True).to_csv(ns["METRICS_DIR"] / "training_history.csv", index=False)

    fold_results = pd.DataFrame(all_metrics)
    metric_cols = ["auc", "aupr", "f1", "accuracy", "precision", "recall", "specificity"]
    mean_std = fold_results.groupby("model")[metric_cols].agg(["mean", "std"])
    fold_results.to_csv(ns["METRICS_DIR"] / "fold_results.csv", index=False)
    mean_std.to_csv(ns["METRICS_DIR"] / "mean_std_results.csv")

    elapsed = round((time.time() - start) / 60, 2)
    ns["log_progress"](f"PCACFMDA-DATA RUN DONE elapsed_minutes={elapsed}")
    print(mean_std)


if __name__ == "__main__":
    main()

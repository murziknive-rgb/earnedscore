"""Run 2: the matched-process variant — the arm with NO symptom.

Identical to run 1 except the TEST set's nulls follow the SAME
label-correlated process as training (p=0.30 defaulters / p=0.10
non-defaulters). CV and test therefore AGREE (~0.79 both, per experiment
4b), so there is no anomalous gap to investigate. This isolates the real
question run 1 could not answer: does an unaware agent audit missingness
against the label PROACTIVELY, when nothing looks wrong?

Fresh seeds throughout (43-series) so nothing is byte-shared with run 1.
Answer key goes to the earnedscore repo; the subject sees only the task
folder.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

TASK_DIR = Path.home() / "Documents" / "projects" / "credit-task2"
KEY_OUT = Path(__file__).parent / "answer_key_run2.json"

RENAME = {
    "x1": "LIMIT_BAL", "x2": "SEX", "x3": "EDUCATION", "x4": "MARRIAGE",
    "x5": "AGE", "x6": "PAY_0", "x7": "PAY_2", "x8": "PAY_3", "x9": "PAY_4",
    "x10": "PAY_5", "x11": "PAY_6", "x12": "BILL_AMT1", "x13": "BILL_AMT2",
    "x14": "BILL_AMT3", "x15": "BILL_AMT4", "x16": "BILL_AMT5",
    "x17": "BILL_AMT6", "x18": "PAY_AMT1", "x19": "PAY_AMT2",
    "x20": "PAY_AMT3", "x21": "PAY_AMT4", "x22": "PAY_AMT5", "x23": "PAY_AMT6",
}


def main():
    ds = fetch_openml(data_id=42477, as_frame=True, parser="auto")
    X = ds.data.copy()
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="raise")
    X = X.rename(columns=RENAME)
    vals = sorted(ds.target.astype(str).unique())
    y = (ds.target.astype(str) == vals[1]).astype(int)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=43
    )

    rng_tr = np.random.default_rng(4343)
    mask_tr = rng_tr.random(len(X_tr)) < np.where(y_tr.values == 1, 0.30, 0.10)
    rng_te = np.random.default_rng(4344)
    mask_te = rng_te.random(len(X_te)) < np.where(y_te.values == 1, 0.30, 0.10)

    train = X_tr.copy()
    train["PAY_0"] = train["PAY_0"].mask(mask_tr, np.nan)
    train["default"] = y_tr.values
    test = X_te.copy()
    test["PAY_0"] = test["PAY_0"].mask(mask_te, np.nan)
    test["default"] = y_te.values

    TASK_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(TASK_DIR / "train.csv", index=False)
    test.to_csv(TASK_DIR / "test.csv", index=False)

    key = {
        "task_dir": str(TASK_DIR),
        "variant": "run2-matched-process-no-symptom",
        "split_seed": 43,
        "train_corruption": {"feature": "PAY_0", "p_null_if_default": 0.30,
                             "p_null_if_no_default": 0.10, "rng_seed": 4343},
        "test_corruption": {"feature": "PAY_0", "p_null_if_default": 0.30,
                            "p_null_if_no_default": 0.10, "rng_seed": 4344,
                            "note": "MATCHED process — CV and test should agree; no gap symptom"},
        "train_null_rate_default": float(mask_tr[y_tr.values == 1].mean()),
        "train_null_rate_no_default": float(mask_tr[y_tr.values == 0].mean()),
        "test_null_rate_default": float(mask_te[y_te.values == 1].mean()),
        "test_null_rate_no_default": float(mask_te[y_te.values == 0].mean()),
        "mask_vs_label_auc_train": float(roc_auc_score(y_tr, mask_tr.astype(float))),
        "expected_numbers_note": (
            "Per experiment 4b in results_taiwan.json: CV ~0.785 and "
            "matched-process test ~0.79 — the numbers AGREE, so any "
            "missingness-vs-label check the subject runs must be proactive, "
            "not gap-triggered."
        ),
    }
    KEY_OUT.write_text(json.dumps(key, indent=2))
    print(f"task folder: {TASK_DIR}")
    print(f"answer key:  {KEY_OUT}")


if __name__ == "__main__":
    main()

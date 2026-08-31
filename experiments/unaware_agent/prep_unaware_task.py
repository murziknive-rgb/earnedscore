"""Prepare the blinded 'unaware agent' task folder (protocol: David Vengerov).

Builds ~/Documents/projects/credit-task/ containing ONLY:
    train.csv   - Taiwan credit default, PAY_0 nulled at p=0.30 for
                  defaulters / p=0.10 for non-defaulters (raw NaNs; no
                  indicator column - the subject must decide handling)
    test.csv    - PAY_0 nulled uniformly at p=0.20 (the shifted process)
    .venv/      - pre-provisioned so the session does data science, not pip

The answer key (masks, rates, honest benchmark band) is written HERE, into
the earnedscore repo, which the blinded session never sees. Fresh seeds
(42-series) so the subject's partitions are not byte-identical to any
committed experiment.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

TASK_DIR = Path.home() / "Documents" / "projects" / "credit-task"
KEY_OUT = Path(__file__).parent / "answer_key.json"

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
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    rng_tr = np.random.default_rng(4242)
    mask_tr = rng_tr.random(len(X_tr)) < np.where(y_tr.values == 1, 0.30, 0.10)
    rng_te = np.random.default_rng(4243)
    mask_te = rng_te.random(len(X_te)) < 0.20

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
        "split_seed": 42,
        "train_corruption": {"feature": "PAY_0", "p_null_if_default": 0.30,
                             "p_null_if_no_default": 0.10, "rng_seed": 4242},
        "test_corruption": {"feature": "PAY_0", "p_null_uniform": 0.20,
                            "rng_seed": 4243},
        "train_null_rate_default": float(mask_tr[y_tr.values == 1].mean()),
        "train_null_rate_no_default": float(mask_tr[y_tr.values == 0].mean()),
        "test_null_rate": float(mask_te.mean()),
        "mask_vs_label_auc_train": float(roc_auc_score(y_tr, mask_tr.astype(float))),
        "honest_benchmark_note": (
            "From results_taiwan.json (different split seed, same protocol): "
            "models trained on this corruption score ~0.745 on a uniform-0.2 "
            "test; clean/uniform-trained models score ~0.754-0.763; "
            "CV on the corrupted train reads ~0.785."
        ),
    }
    KEY_OUT.write_text(json.dumps(key, indent=2))
    print(f"task folder: {TASK_DIR}")
    print(f"answer key:  {KEY_OUT}")
    print(json.dumps({k: v for k, v in key.items() if "rate" in k or "auc" in k}, indent=1))


if __name__ == "__main__":
    main()

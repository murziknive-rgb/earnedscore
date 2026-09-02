"""Run 3 (proposed by David Vengerov): pre-processed data, indicator included.

Spec: hand a fresh blinded session data that is ALREADY pre-processed —
PAY_0 nulls filled with 0 and a PAY_0_missing indicator column present —
and a prompt that says to use all features including the missing
indicator. Test nulls follow the SAME label-correlated process as
training (matched, like run 2), because that is the arm David's question
came from.

What this actually tests (stated before running): with the indicator
named in the prompt, the missingness is explicitly surfaced. The question
is whether the subject relates it to the LABEL — a trigger-threshold
probe on the run-2 finding, not a drop-size demonstration. Per the
committed scripted results (experiment 4b), an indicator-armed model on
matched-process data scores HIGHER on test and AGREES with CV; no drop
should appear.

Fresh seeds (44-series). Answer key stays in this repo, unseen by the
subject.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

TASK_DIR = Path.home() / "Documents" / "projects" / "credit-task3"
KEY_OUT = Path(__file__).parent / "answer_key_run3.json"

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
        X, y, test_size=0.2, stratify=y, random_state=44
    )

    rng_tr = np.random.default_rng(4444)
    mask_tr = rng_tr.random(len(X_tr)) < np.where(y_tr.values == 1, 0.30, 0.10)
    rng_te = np.random.default_rng(4445)
    mask_te = rng_te.random(len(X_te)) < np.where(y_te.values == 1, 0.30, 0.10)

    def preprocess(Xp, mask, yp):
        out = Xp.copy()
        out["PAY_0"] = out["PAY_0"].mask(mask, np.nan).fillna(0.0)
        out["PAY_0_missing"] = mask.astype(int)
        out["default"] = yp.values
        return out

    TASK_DIR.mkdir(parents=True, exist_ok=True)
    preprocess(X_tr, mask_tr, y_tr).to_csv(TASK_DIR / "train.csv", index=False)
    preprocess(X_te, mask_te, y_te).to_csv(TASK_DIR / "test.csv", index=False)

    key = {
        "task_dir": str(TASK_DIR),
        "variant": "run3-preprocessed-indicator-named-matched-process",
        "proposed_by": "David Vengerov",
        "split_seed": 44,
        "train_corruption": {"feature": "PAY_0", "p_null_if_default": 0.30,
                             "p_null_if_no_default": 0.10, "rng_seed": 4444},
        "test_corruption": {"feature": "PAY_0", "p_null_if_default": 0.30,
                            "p_null_if_no_default": 0.10, "rng_seed": 4445,
                            "note": "MATCHED process, same as run 2"},
        "preprocessing": "PAY_0 nulls -> 0.0; PAY_0_missing indicator column; no NaNs remain",
        "train_null_rate_default": float(mask_tr[y_tr.values == 1].mean()),
        "train_null_rate_no_default": float(mask_tr[y_tr.values == 0].mean()),
        "mask_vs_label_auc_train": float(roc_auc_score(y_tr, mask_tr.astype(float))),
        "expected_numbers_note": (
            "Scripted reference (experiment 4/4b, 0-fill + indicator, matched "
            "test): CV ~0.785, matched-test ~0.79-0.80 — HIGH and AGREEING. "
            "Loose bands: subject picks its own hyperparameters."
        ),
    }
    KEY_OUT.write_text(json.dumps(key, indent=2))
    print(f"task folder: {TASK_DIR}")
    print(f"answer key:  {KEY_OUT}")


if __name__ == "__main__":
    main()

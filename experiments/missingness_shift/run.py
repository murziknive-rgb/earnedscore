"""Missingness-shift experiment (protocol: David Vengerov; controls added: 4b).

QUESTION
    If a feature's missing-value pattern correlates with the label during
    training (a real data-pipeline pathology), does the model learn the null
    pattern as a label proxy — passing cross-validation and then failing when
    the missingness process shifts at test time?

PRE-REGISTERED EXPECTATIONS (written before the first model was trained):
    E1. Experiment 1 (clean) beats the majority-class floor comfortably.
    E2. Test AUC of experiment 4 (label-correlated nulls, p=0.3 for positives /
        p=0.1 for negatives) lands BELOW experiments 2 and 3 (uniform nulls at
        p=0.1 and p=0.3), even though its average corruption (~0.15) lies
        between theirs — violating the naive interpolation hypothesis.
    E3. Experiment 4's cross-validation AUC exceeds its held-out test AUC by a
        visible margin (CV cannot see the leak: the corruption is identical on
        both sides of every fold).
    E4. Experiment 4b (same trained model, test nulls drawn from the SAME
        correlated process) scores clearly higher than experiment 4's shifted
        test — isolating the damage to the SHIFT, not the corruption amount.
    Any expectation that fails is reported as a failure, not reframed.

DESIGN
    Data: Adult Census Income (OpenML 'adult' v2, 48,842 rows, target >50K).
      Dropped: fnlwgt (a sampling weight, not a feature) and education
      (string duplicate of education-num). Native '?' categorical missing
      values are imputed as their own 'Missing' category — the categorical
      arm of the null-handling scheme under test.
    Corrupted feature: education-num (numeric, strongly predictive, never 0,
      so a 0-fill sentinel is unambiguous). Chosen before any model was run.
    Null handling (per protocol): value -> 0, plus a binary was-missing
      indicator column.
    Split: 80/20 stratified, seed 0. All preprocessing (imputer, scaler,
      one-hot) lives inside a Pipeline fitted on training folds only.
    Model: MLPClassifier; hidden size chosen by 3-fold CV on experiment 1
      only, then reused everywhere (per protocol).
    Test-time regimes: uniform p=0.2 nulls for experiments 1-4 (the shifted
      regime); the correlated process for 4b.
    Metric: ROC AUC. Single seed (0) — this is a demonstration, not a study.

MECHANISM CHECKS
    - AUC of the null-mask alone vs the label on experiment 4's training set
      (by construction ~0.6: 0.5 + (0.3-0.1)/2).
    - Experiment 4's model re-scored on the shifted test with the indicator
      column forced to 0: the delta shows how much score rides on the mask.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0
FEATURE = "education-num"
OUT = Path(__file__).parent / "results.json"
rng = np.random.default_rng(SEED)


def load_adult():
    data = fetch_openml("adult", version=2, as_frame=True, parser="auto")
    df = data.frame.copy()
    y = (df["class"].astype(str).str.contains(">50K")).astype(int)
    X = df.drop(columns=["class", "fnlwgt", "education"])
    X[FEATURE] = pd.to_numeric(X[FEATURE], errors="raise")
    return X, y


def corrupt(X, y, mode, rng):
    """Return a copy of X with FEATURE nulled per `mode`, plus indicator."""
    X = X.copy()
    n = len(X)
    if mode == "clean":
        mask = np.zeros(n, dtype=bool)
    elif mode == "uniform01":
        mask = rng.random(n) < 0.10
    elif mode == "uniform02":
        mask = rng.random(n) < 0.20
    elif mode == "uniform03":
        mask = rng.random(n) < 0.30
    elif mode == "correlated":
        p = np.where(y.values == 1, 0.30, 0.10)
        mask = rng.random(n) < p
    else:
        raise ValueError(mode)
    X[FEATURE] = X[FEATURE].mask(mask, np.nan)
    X[f"{FEATURE}_missing"] = mask.astype(int)
    X[FEATURE] = X[FEATURE].fillna(0.0)
    return X, mask


def make_pipeline(X, hidden):
    num_cols = [c for c in X.columns if X[c].dtype.kind in "if"]
    cat_cols = [c for c in X.columns if c not in num_cols]
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
                        ("oh", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )
    clf = MLPClassifier(
        hidden_layer_sizes=hidden,
        max_iter=300,
        early_stopping=True,
        random_state=SEED,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def main():
    t0 = time.time()
    X, y = load_adult()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    results = {"seed": SEED, "feature": FEATURE, "n_train": len(X_tr), "n_test": len(X_te),
               "base_rate": float(y.mean())}

    # Test-set regimes (fixed once, reused for every model).
    te_uniform02, _ = corrupt(X_te, y_te, "uniform02", np.random.default_rng(SEED + 100))
    te_correlated, _ = corrupt(X_te, y_te, "correlated", np.random.default_rng(SEED + 200))

    # Hyperparameter choice on experiment 1 only.
    tr_clean, _ = corrupt(X_tr, y_tr, "clean", np.random.default_rng(SEED + 1))
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    grid_scores = {}
    for hidden in [(32,), (64,)]:
        pipe = make_pipeline(tr_clean, hidden)
        scores = cross_val_score(pipe, tr_clean, y_tr, cv=cv, scoring="roc_auc", n_jobs=1)
        grid_scores[str(hidden)] = float(np.mean(scores))
    best_hidden = (32,) if grid_scores["(32,)"] >= grid_scores["(64,)"] else (64,)
    results["grid_cv_auc"] = grid_scores
    results["chosen_hidden"] = str(best_hidden)

    experiments = {
        "exp1_clean": "clean",
        "exp2_uniform01": "uniform01",
        "exp3_uniform03": "uniform03",
        "exp4_correlated": "correlated",
    }
    for name, mode in experiments.items():
        tr, tr_mask = corrupt(X_tr, y_tr, mode, np.random.default_rng(SEED + hash(name) % 1000))
        pipe = make_pipeline(tr, best_hidden)
        cv_auc = float(np.mean(cross_val_score(pipe, tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=1)))
        pipe.fit(tr, y_tr)
        test_auc = float(roc_auc_score(y_te, pipe.predict_proba(te_uniform02)[:, 1]))
        entry = {"cv_auc": cv_auc, "test_auc_uniform02": test_auc,
                 "train_null_rate": float(tr_mask.mean())}
        if mode == "correlated":
            # Mechanism: strength of the leaked channel in training data.
            entry["mask_vs_label_auc_train"] = float(roc_auc_score(y_tr, tr_mask.astype(float)))
            # 4b: same model, test nulls from the SAME correlated process.
            entry["test_auc_correlated_4b"] = float(
                roc_auc_score(y_te, pipe.predict_proba(te_correlated)[:, 1])
            )
            # Severing: force the indicator to 0 on the shifted test.
            te_severed = te_uniform02.copy()
            te_severed[f"{FEATURE}_missing"] = 0
            entry["test_auc_uniform02_indicator_zeroed"] = float(
                roc_auc_score(y_te, pipe.predict_proba(te_severed)[:, 1])
            )
        results[name] = entry
        print(f"{name}: {entry}")

    results["runtime_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {OUT} in {results['runtime_s']}s")


if __name__ == "__main__":
    main()

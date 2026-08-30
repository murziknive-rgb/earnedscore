"""Missingness-shift protocol on Taiwan credit-card default (main run).

Dataset chosen by the pre-stated load-bearing criterion in
probe_datasets.py / probe_results.json: default-of-credit-card-clients
(OpenML 42477; the Kaggle "Default of Credit Card Clients" dataset),
corrupting x6 (PAY_0, most recent repayment status) — removal costs the
full model 0.0286 AUC, the larger unique contribution of the two probed
candidates. Note x6 legitimately takes the value 0, so the 0-fill sentinel
collides with real values and the missing-indicator column is essential —
the exact hazard the protocol's null-handling scheme anticipates.

PRE-REGISTERED EXPECTATIONS (written before the first fit; the Adult run
at commit 3e6a77d is the prior evidence):
    E1. Clean model beats chance comfortably (AUC >= 0.70 on every regime).
    E2. Exp 4 (correlated nulls 0.3-positive / 0.1-negative) scores BELOW
        exps 2 and 3 (uniform 0.1 / 0.3) on the shifted test (uniform 0.2),
        in the mean across 3 seeds.
    E3. Exp 4's CV AUC exceeds exp 2's and exp 3's CV AUC (the leak inflates
        internal estimates), and exceeds its own shifted-test AUC.
    E4. Exp 4b (same model, test nulls from the same correlated process)
        beats exp 4's shifted-test score.
    E5. Effect sizes exceed the Adult run's (~0.005 interpolation violation,
        ~0.013 CV-vs-test gap), because the feature was chosen to be more
        load-bearing. This is the falsifiable payoff of the selection
        criterion.
    E6 (EXPLORATORY, labeled as such): the 0.5/0.05 arm (exp 5) shows
        larger shift damage than the 0.3/0.1 arm.
Failures are reported as failures.

The indicator-zeroing severing arm from the Adult run is omitted: it proved
confounded (the indicator serves both the leak channel and legitimate
sentinel handling), so it does not measure what it claims.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE = "x6"  # PAY_0
SEEDS = [0, 1, 2]
OUT = Path(__file__).parent / "results_taiwan.json"


def load_data():
    ds = fetch_openml(data_id=42477, as_frame=True, parser="auto")
    X = ds.data.copy()
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="raise")
    vals = sorted(ds.target.astype(str).unique())
    y = (ds.target.astype(str) == vals[1]).astype(int)
    return X, y


def corrupt(X, y, mode, rng):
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
    elif mode == "corr_31":
        mask = rng.random(n) < np.where(y.values == 1, 0.30, 0.10)
    elif mode == "corr_55":
        mask = rng.random(n) < np.where(y.values == 1, 0.50, 0.05)
    else:
        raise ValueError(mode)
    X[FEATURE] = X[FEATURE].mask(mask, np.nan).fillna(0.0)
    X[f"{FEATURE}_missing"] = mask.astype(int)
    return X, mask


def make_pipeline(hidden, seed):
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=hidden,
                    max_iter=300,
                    early_stopping=True,
                    random_state=seed,
                ),
            ),
        ]
    )


def main():
    t0 = time.time()
    X, y = load_data()
    out = {"feature": FEATURE, "seeds": SEEDS, "runs": []}

    # Hyperparameter choice once, on exp1 / seed 0 (per protocol).
    X_tr0, _, y_tr0, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    tr0, _ = corrupt(X_tr0, y_tr0, "clean", np.random.default_rng(1))
    cv0 = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    grid = {}
    for hidden in [(32,), (64,)]:
        grid[str(hidden)] = float(
            np.mean(cross_val_score(make_pipeline(hidden, 0), tr0, y_tr0, cv=cv0, scoring="roc_auc"))
        )
    best_hidden = (32,) if grid["(32,)"] >= grid["(64,)"] else (64,)
    out["grid_cv_auc"], out["chosen_hidden"] = grid, str(best_hidden)
    print("grid:", grid, "chosen:", best_hidden)

    experiments = [
        ("exp1_clean", "clean", None),
        ("exp2_uniform01", "uniform01", None),
        ("exp3_uniform03", "uniform03", None),
        ("exp4_corr31", "corr_31", "corr_31"),   # 4b regime
        ("exp5_corr55_EXPLORATORY", "corr_55", "corr_55"),  # 5b regime
    ]

    for seed in SEEDS:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
        te_shift, _ = corrupt(X_te, y_te, "uniform02", np.random.default_rng(seed + 100))
        te_clean, _ = corrupt(X_te, y_te, "clean", np.random.default_rng(seed + 300))
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

        for name, train_mode, matched_regime in experiments:
            tr, tr_mask = corrupt(X_tr, y_tr, train_mode, np.random.default_rng(seed * 7919 + 11))
            pipe = make_pipeline(best_hidden, seed)
            cv_auc = float(np.mean(cross_val_score(pipe, tr, y_tr, cv=cv, scoring="roc_auc")))
            pipe.fit(tr, y_tr)
            entry = {
                "seed": seed,
                "exp": name,
                "train_null_rate": float(tr_mask.mean()),
                "cv_auc": cv_auc,
                "test_auc_shifted": float(roc_auc_score(y_te, pipe.predict_proba(te_shift)[:, 1])),
                "test_auc_clean": float(roc_auc_score(y_te, pipe.predict_proba(te_clean)[:, 1])),
            }
            if matched_regime is not None:
                te_match, _ = corrupt(X_te, y_te, matched_regime, np.random.default_rng(seed + 200))
                entry["test_auc_matched_process"] = float(
                    roc_auc_score(y_te, pipe.predict_proba(te_match)[:, 1])
                )
                entry["mask_vs_label_auc_train"] = float(roc_auc_score(y_tr, tr_mask.astype(float)))
            out["runs"].append(entry)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in entry.items()})

    # Aggregate mean/sd across seeds per experiment.
    agg = {}
    for name, _, _ in experiments:
        rows = [r for r in out["runs"] if r["exp"] == name]
        agg[name] = {
            k: {"mean": float(np.mean([r[k] for r in rows])), "sd": float(np.std([r[k] for r in rows]))}
            for k in rows[0]
            if k not in ("seed", "exp") and all(k in r for r in rows)
        }
    out["aggregate"] = agg
    out["runtime_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {OUT} in {out['runtime_s']}s")


if __name__ == "__main__":
    main()

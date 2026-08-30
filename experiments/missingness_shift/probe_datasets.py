"""Dataset-selection probe (run BEFORE the main experiment; criterion fixed
in advance): among popular Kaggle credit/finance classification datasets,
choose the one whose candidate corruption feature is most LOAD-BEARING —
high single-feature AUC and a large full-model AUC drop when the feature is
removed. A load-bearing feature gives the missingness-shift demonstration
room to show; Adult's redundancy is why its effects were ~0.005 AUC.
"""

import json
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

SEED = 0
OUT = Path(__file__).parent / "probe_results.json"

CANDIDATES = [
    # (openml name or id, candidate features to corrupt)
    ("GiveMeSomeCredit", ["RevolvingUtilizationOfUnsecuredLines", "NumberOfTime30-59DaysPastDueNotWorse", "age"]),
    (42477, ["x6", "PAY_0", "X6"]),  # Taiwan default; column naming varies by version
]


def to_numeric_frame(X):
    import pandas as pd
    Xn = X.copy()
    for c in Xn.columns:
        if Xn[c].dtype.name in ("category", "object"):
            Xn[c] = pd.to_numeric(Xn[c], errors="coerce")
    return Xn.select_dtypes(include=[np.number])


def probe(ref, feature_names):
    kwargs = {"data_id": ref} if isinstance(ref, int) else {"name": ref, "version": 1}
    ds = fetch_openml(as_frame=True, parser="auto", **kwargs)
    X = to_numeric_frame(ds.data)
    y = ds.target
    if y.dtype.name in ("category", "object"):
        vals = sorted(y.astype(str).unique())
        if len(vals) != 2:
            raise ValueError(f"target not binary: {vals[:5]}")
        y = (y.astype(str) == vals[1]).astype(int)
    y = y.astype(int)

    feature = next((f for f in feature_names if f in X.columns), None)
    if feature is None:
        raise ValueError(f"none of {feature_names} in columns {list(X.columns)[:8]}...")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)

    def auc(cols):
        m = HistGradientBoostingClassifier(random_state=SEED)
        m.fit(X_tr[cols], y_tr)
        return roc_auc_score(y_te, m.predict_proba(X_te[cols])[:, 1])

    full = auc(list(X.columns))
    alone = auc([feature])
    without = auc([c for c in X.columns if c != feature])
    return {
        "dataset": str(ref),
        "actual_name": ds.details.get("name", str(ref)),
        "n_rows": int(len(X)),
        "n_features": int(X.shape[1]),
        "base_rate": float(y.mean()),
        "feature": feature,
        "feature_natural_nan_rate": float(ds.data[feature].isna().mean()) if feature in ds.data else 0.0,
        "auc_full": round(full, 4),
        "auc_feature_alone": round(alone, 4),
        "auc_without_feature": round(without, 4),
        "load_bearing_drop": round(full - without, 4),
    }


def main():
    t0 = time.time()
    results = []
    for ref, feats in CANDIDATES:
        try:
            r = probe(ref, feats)
            results.append(r)
            print(json.dumps(r, indent=1))
        except Exception as e:  # report fetch/shape failures, don't hide them
            print(f"FAILED {ref}: {type(e).__name__}: {e}")
            results.append({"dataset": str(ref), "error": f"{type(e).__name__}: {e}"})
    OUT.write_text(json.dumps({"probe": results, "runtime_s": round(time.time() - t0, 1)}, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()

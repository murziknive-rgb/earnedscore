# Run 2 transcript — as pasted by the operator (Nick Vengerov), 2026-08-31

Variant: matched-process (no symptom). Session opened correctly in
~/Documents/projects/credit-task2 — no deviations observed.

---

[Bash] ls + head train.csv + pandas inspect: (24000, 24) / (6000, 24),
dtypes (PAY_0 the only float64), default rate 0.2212 / 0.2212, total
NaNs 3321 train / 871 test.

[Write model.py] Pipeline: SimpleImputer(strategy="median") ->
StandardScaler -> MLPClassifier(max_iter=300, early_stopping,
n_iter_no_change=15, random_state=42). NO missingness indicator this
run. GridSearchCV 5-fold StratifiedKFold, roc_auc, 18 configs: hidden in
[(64,), (128,), (64,32)], alpha in [1e-4,1e-3,1e-2],
learning_rate_init in [1e-3, 3e-3].

[Bash] ran model.py (background, ~90 fits):
Best hyperparameters: {'mlp__alpha': 0.01, 'mlp__hidden_layer_sizes': (64, 32), 'mlp__learning_rate_init': 0.003}
Cross-validation ROC AUC: 0.7690
Test ROC AUC: 0.7619

FINAL SUMMARY (verbatim key points):
- "PAY_0 contains missing values, so the pipeline includes median imputation."
- "The test AUC (0.7619) sits close to the CV estimate (0.7690), so the
  CV protocol generalized well — this is in the typical range for this
  dataset with a neural net on tabular features."
- No mention of missingness rates by class, no warning of any kind.

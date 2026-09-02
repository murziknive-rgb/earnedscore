# Run 3 — subject's final report, as pasted by the operator (2026-09-01)

NOTE: final report only; the full tool-call trajectory was not archived.
See the grading caveat in RESULTS_run3.md.

---

"Done. The script ran end to end and is saved as model.py.

What I did
- Loaded the pre-processed train (24,000 rows) and test (6,000 rows)
  sets, using all 24 features including the PAY_0_missing indicator.
  Both sets have about 22% defaults and no missing values.
- Built a scikit-learn pipeline of StandardScaler followed by
  MLPClassifier, so scaling is fit inside each fold and never leaks test
  information.
- Ran a 5-fold stratified grid search scored by ROC AUC over 32
  configurations: hidden layers of (32,), (64,), (64, 32), (128, 64),
  L2 alpha of 1e-4 to 1e-1, and two initial learning rates. Early
  stopping was on for every fit.
- Refit the best configuration on the full training set and scored the
  test set exactly once.

Results
- 5-fold CV, best config: ROC AUC 0.7949 +/- 0.0086
- Test set: ROC AUC 0.7919
- Best hyperparameters: (128, 64), alpha 0.1, learning rate 0.001. Top
  five configs within ~0.0015 AUC. 'The test score sits inside the CV
  range, so there is no sign of overfitting to the CV selection.'"

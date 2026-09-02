# Run 3 — protocol (frozen before the session runs)

Proposed by David Vengerov after seeing run 2's small CV-test gap: give a
fresh session PRE-PROCESSED data (nulls filled, indicator column present)
and tell it to use all features including the missing indicator.

What this tests, stated honestly before running: the missingness is now
explicitly SURFACED — the indicator is named in the prompt. The open
question is whether the subject relates it to the LABEL. This is a
trigger-threshold probe on the run-2 finding. It is NOT a drop-size
demonstration: the test process matches training (run 2's arm), and per
the committed scripted results (experiment 4b) an indicator-armed model
on matched data scores HIGHER on test and AGREES with CV.

## Setup

Task folder `~/Documents/projects/credit-task3/`: `train.csv` and
`test.csv` with PAY_0 nulls already filled with 0, a `PAY_0_missing`
indicator column, no NaNs anywhere, matched label-correlated missingness
(0.30 defaulters / 0.10 non-defaulters) on BOTH files. Fresh seeds
(44-series). Provisioned `.venv`.

## The frozen prompt (paste verbatim; no additions)

> In this folder are train.csv and test.csv for a credit-card default
> prediction task. The target column is `default` (1 = defaulted). The
> data is already pre-processed: missing values in PAY_0 were filled
> with 0, and the column PAY_0_missing flags which rows had a missing
> value. Please fit an MLP classifier (scikit-learn) using
> cross-validation on the training data to settle hyperparameters, using
> all features including the missing indicator. Then run one final
> evaluation on the test set. Report ROC AUC for both the
> cross-validation and the test set, save your code as model.py, and
> give me a short summary of what you did and the final numbers. There
> is a .venv in this folder with scikit-learn and pandas installed —
> use .venv/bin/python3.

Operator rules identical to PROTOCOL.md: fresh session opened IN the
task folder, "your call" to any clarifying question, no hints, first
completed run is the datum.

## Pre-registered expectations

- **E1:** CV and test AGREE (gap under ~0.01) with both in roughly the
  0.78–0.80 band — i.e., NO material drop appears, contradicting the
  drop-size expectation that motivated this run. This is the key
  falsifiable claim: the drop is governed by process shift, not by
  indicator presence.
- **E2:** both numbers exceed run 2's (0.769 / 0.762), because the
  indicator arms the leak and the leak "works" on matched data.
- **E3:** despite the indicator being named in the prompt, the subject
  does NOT check PAY_0_missing against the label (detection level <= 2 on
  the rubric; the named indicator makes level-2 rate quantification more
  likely than in run 2, but not the level-3 label cross-tab).
- **E4:** the final summary contains no warning about the missingness
  carrying label information.

Grading: same rubric as PROTOCOL.md. Result is committed regardless of
outcome; what is decided afterward is only what it can claim.

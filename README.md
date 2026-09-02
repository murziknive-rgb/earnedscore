# earnedscore

Sanity checks for reported machine-learning metrics, plus two experiments
showing why they are needed.

The library answers one narrow question: could this reported result have
been produced by any real confusion matrix? Some scores people report are
not just wrong, they are arithmetically impossible, and a program can prove
it in milliseconds. The experiments cover the harder case: scores that are
possible, look great, and were quietly inflated by the data.

## Install

```bash
pip install git+https://github.com/murziknive-rgb/earnedscore
```

Or from a clone: `pip install -e ".[dev]" && pytest` (23 tests, no
dependencies beyond the standard library for the package itself).

## The checker

```python
from earnedscore import check_metrics, check_event_counts

# 1,431 claimed true positives against 39 true events:
print(check_event_counts(n_true_events=39, claimed_tp=1431))
# overall: IMPOSSIBLE
#   [IMPOSSIBLE] tp-ceiling: claimed TP=1431 exceeds the one-to-one ceiling of 39 ...

# Reported recall 0.85 on 10 positives. No integer number of hits gives that:
print(check_event_counts(n_true_events=10, recall=0.85))
# overall: IMPOSSIBLE

# Can this precision/recall/F1 trio coexist at all?
print(check_metrics(precision=0.90, recall=0.95, f1=0.882))
# overall: IMPOSSIBLE
#   [IMPOSSIBLE] f1-harmonic: F1=0.882 cannot arise from precision=0.9 and
#   recall=0.95: their harmonic mean lies in [0.8950, 0.9525]
#   [UNVERIFIED] solvability: confusion-matrix solvability not checked:
#   needs n_pos plus at least one metric
```

What it checks: whether F1 is consistent with the stated precision and
recall; whether any integer confusion matrix on the stated dataset size
reproduces the reported numbers; true-positive ceilings for event
detection under one-to-one matching; whether a reported recall or
precision is even reachable given the event counts; and whether accuracy
beats always-predicting-the-majority-class.

Three design rules, all deliberate:

1. **No false accusations.** A reported 0.882 is treated as anything in
   0.882 ± 0.0005, and IMPOSSIBLE means nothing in that range works. When
   in doubt the checker passes. The interval solver is validated against
   brute-force enumeration in the test suite.
2. **Nothing passes silently.** A check that could not run returns
   UNVERIFIED, not a pass. CLI exit codes: 0 clean, 1 impossible, 2 warn,
   3 unverified.
3. **No dependencies.** The checker is plain Python so it can sit inside
   any pipeline, CI job, or agent loop.

## Why this exists

A production detector once reported F1 = 0.882 on real data. The true
value was 0.03. The scoring code ran without errors; it was matching many
predicted minutes against single true events, so one long prediction
counted as over a thousand true positives. `check_event_counts` flags that
report in one call. Bugs in this family are common: a study of 108,000
public notebooks found some form of data leakage in nearly 1 in 3, with
preprocessing-before-split alone in roughly 1 in 8
([Yang et al., ASE 2022](https://arxiv.org/abs/2209.03345)).

## Experiment 1: label-correlated missingness fools cross-validation

Design by David Vengerov. Full code, seeds, and results in
`experiments/missingness_shift/`; expectations were written into the run
script before any model was trained, and `probe_datasets.py` records why
this dataset was selected.

Setup: Taiwan credit-card default (the Kaggle classic, 30,000 rows). The
most load-bearing feature, PAY_0, is set to null with probability 0.30
for defaulters and 0.10 for non-defaulters, simulating a pipeline whose
missingness carries label information. Nulls are median-or-zero filled
with a missing indicator. MLP classifier, three seeds, hyperparameters
fixed on clean data.

| training corruption | CV AUC | test AUC (missingness process shifted) |
|---|---|---|
| none | 0.760 | 0.754 |
| 10% uniform | 0.756 | 0.757 |
| 30% uniform | 0.753 | 0.763 |
| 30%/10% by label | **0.785** | **0.745** |
| 50%/5% by label (exploratory arm) | **0.850** | **0.698** |

Cross-validation ranked the poisoned model first; the shifted test ranked
it last. The stronger arm shows a model whose internal estimate is 0.85
while its true score is below the clean baseline. Scored on a test set
whose missingness process matches training, the same poisoned model gets
0.794, which localizes the damage to the process shift rather than the
corruption itself. CV cannot see any of this because the corruption is
identical on both sides of every fold.

## Experiment 2: do AI assistants notice on their own?

Protocol by David Vengerov: give a fresh AI coding session the corrupted
data and a neutral request (fit an MLP with cross-validation, evaluate
once on test), with no hint that anything is wrong, and see what happens.
Frozen prompt, blinding rules, answer keys, and full transcripts in
`experiments/unaware_agent/`.

| | run 1: process shifted (gap exists) | run 2: matched (no gap) | run 3: matched, indicator named in prompt |
|---|---|---|---|
| model quality | CV 0.789 / test 0.742 | CV 0.769 / test 0.762 | CV 0.795 / test 0.792 |
| checked missingness vs label? | yes, after seeing the gap | no | no |
| told the user? | yes, prominently and correctly | no; "generalized well" | no; "no sign of overfitting" |

With an anomaly to investigate, the session diagnosed the missingness
shift precisely and unprompted. With no anomaly, it shipped the leaked
model and certified it. In a third session the data came pre-processed
and the prompt explicitly said to use the missing-value indicator: the
session used it as a feature, never asked who was missing, and noted its
scaling was fold-safe while sitting on the leak the prompt pointed at.
The only audit in three runs was triggered by an anomalous number.
The failure is not inability; it is the absence of a trigger. In
production there is rarely a conveniently shifted test set to produce
that trigger for you, which is the argument for checks that run whether
or not anything looks wrong.

All three runs' pre-registered predictions, including the two the authors got
wrong, are in the results files.

## Limitations

- The checker covers binary-classification metrics and event counts. It
  proves impossibility; it cannot prove a possible score is honest.
- The runtime severing and missingness stress-test ideas that motivated
  the experiments are not implemented in this package. The experiments
  stand on their own; the related check is an
  [open feature request on deepchecks](https://github.com/deepchecks/deepchecks/issues/1597)
  that mainstream validation tools do not yet cover.
- Experiment 2 has one run per arm. It is a controlled demonstration with
  a pre-registered prediction, not a measurement. Replications are cheap
  and the protocol is committed for anyone who wants to run them.
- Experiment code was written with an AI assistant. A person independently
  re-ran the main experiment from scratch (identical results), recomputed
  the summary table from raw records, and re-checked the headline claims
  seed by seed. A line-by-line human review of the experiment code has not
  been done, and this file says so rather than rounding up.

## Related work

[mlscorecheck](https://github.com/gykovacs/mlscorecheck) (Fazekas &
Kovács) does offline consistency testing of reported scores across many
ML setups and predates this project; the checker here is a smaller,
dependency-free take on the same idea built for use inside a pipeline.
The missingness experiments relate to work on informative missingness and
missingness shift; what they add is the model-selection angle (CV ranking
the poisoned model first) and the blinded-agent protocol.

## License

MIT

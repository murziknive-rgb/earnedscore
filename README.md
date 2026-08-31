# earnedscore

**The score you reported versus the score you earned.**

Machine-learning results are increasingly produced by AI assistants, and the
most dangerous failures don't crash — they report a number that looks great
and is quietly wrong. `earnedscore` is a guard that checks whether a reported
result could have been produced honestly, and (as the project grows) what the
number becomes once every illegitimate information path is severed.

> **Status (week-one build, started 2026-08-29):** layer 1 below is working
> and tested. Layers 2–3 are landing this week. This README states plainly
> what exists and what doesn't.

## Why

This project started with a production bug: a detector reported **F1 = 0.882**
on real data. The true value was **0.03**. The scoring code ran clean — it was
matching many predicted minutes against single true events, crediting one long
prediction as over a thousand separate true positives. Nothing in the stack
objected. A person had to disbelieve the number.

That failure class is common. A study of 108,000 public notebooks found some
form of data leakage — models graded on information they shouldn't have seen —
in nearly **1 in 3 notebooks**; the fit-before-split family alone appears in
roughly 1 in 8, and in a third of the notebooks that scale their data
([Yang et al., ASE 2022](https://arxiv.org/abs/2209.03345)).

## Layer 1 — arithmetic consistency (working today)

No model, no data needed — just the reported numbers and the dataset size.
Catches results that could not have been computed by *any* integer confusion
matrix:

```python
from earnedscore import check_metrics, check_event_counts

# The originating bug: 1,431 claimed true positives against 39 true events.
print(check_event_counts(n_true_events=39, claimed_tp=1431))
# overall: IMPOSSIBLE
#   [IMPOSSIBLE] tp-ceiling: claimed TP=1431 exceeds the one-to-one ceiling of 39 ...

# Reported recall 0.85 on 10 positives — arithmetically unreachable:
print(check_event_counts(n_true_events=10, recall=0.85))
# overall: IMPOSSIBLE

# Is this precision/recall/F1 trio even mutually possible?
print(check_metrics(precision=0.90, recall=0.95, f1=0.882))
# overall: IMPOSSIBLE
#   [IMPOSSIBLE] f1-harmonic: F1=0.882 cannot arise from precision=0.9 and
#   recall=0.95: their harmonic mean lies in [0.8950, 0.9525]
#   [UNVERIFIED] solvability: confusion-matrix solvability not checked:
#   needs n_pos plus at least one metric
# (the interval is wide because 0.90 as a float reads as one decimal place;
#  pass decimals=2 or decimals=3 to tighten it)
```

Checks: F1-vs-precision/recall consistency, integer confusion-matrix
solvability on the stated dataset size, one-to-one true-positive ceilings for
event detection, recall/precision granularity, and the majority-class floor.
Everything the checker *couldn't* verify is reported as `UNVERIFIED`, never
silently passed — a guard that goes quiet when it's blind would be committing
the exact failure it exists to catch.

Rounding is handled honestly: a reported 0.882 is treated as "somewhere in
0.882 ± 0.0005", and a verdict of IMPOSSIBLE means no value in those
intervals works. All checks err toward feasibility — a missed catch is
acceptable, a false accusation is not.

## Layers 2–3 — in progress this week

- **Missingness stress test:** does the score depend on *which values are
  missing*? When a feature's null pattern correlates with the label (a real
  and documented pipeline pathology), the missing-indicator column becomes a
  leaked label proxy — cross-validation cannot catch it, because the
  corruption is identical on both sides of every fold. The stress test
  re-scores with the null pattern permuted and reports how many points of the
  score ride on it. (The leading data-validation tool has an
  [open feature request](https://github.com/deepchecks/deepchecks/issues/1597)
  for exactly this check.)
- **Fit-before-split severing:** re-runs training code with statistics that
  were computed from test rows recomputed from training rows only, and
  reports the reported-vs-earned delta.
- **Demonstration (RUN — see `experiments/missingness_shift/`):** a
  five-experiment study (design: David Vengerov) on the Kaggle Taiwan
  credit-card default dataset, 3 seeds. Cross-validation ranked the
  leakage-poisoned model best in the table (CV AUC 0.785 vs 0.760 clean)
  while the shifted held-out test ranked it worst (0.745); at stronger
  label-correlation (an arm labeled exploratory) the gap widens to
  CV 0.850 vs 0.698 true. Dataset chosen by a pre-stated load-bearing
  criterion (`probe_datasets.py`); all expectations pre-registered in the
  run script's docstring before training.
- **Blinded agent test (RUN — see `experiments/unaware_agent/`):** two
  fresh, unaware AI sessions given the corrupted data and a neutral
  prompt (protocol: David Vengerov). With a shifted test set producing an
  anomalous CV-test gap, the subject diagnosed the missingness shift
  precisely and disclosed it (detection 3/3). With a matched-process test
  set producing no anomaly, the subject shipped the leaked model at
  detection level 1 and certified it "generalized well." Reactive
  diagnosis: excellent. Proactive audit: did not occur. n=1 per arm;
  transcripts, answer keys, and pre-registered predictions committed.

## Install

```bash
# from a clone (GitHub link lands when the repo goes public this week):
pip install -e ".[dev]" && pytest
```

CLI exit codes: `0` all checks ran and passed, `1` IMPOSSIBLE, `2` WARN,
`3` UNVERIFIED — an input the tool could not check is never
indistinguishable from a pass.

## Honesty notes

- **Prior art, credited:** offline consistency-testing of reported ML scores
  exists — see [mlscorecheck](https://github.com/gykovacs/mlscorecheck)
  (Fazekas & Kovács). Layer 1 is a lightweight, dependency-free runtime take
  on that family of checks, built to sit inside an agent loop; the novel
  parts of this project are layers 2–3.
- **AI-assisted, verification state disclosed:** much of this code is
  written with an AI assistant. What a person has independently verified so
  far: the full test suite on a clean machine, the experiment re-run from
  scratch (byte-identical results), the summary table recomputed from the
  raw per-run records, and every headline claim re-checked seed by seed.
  What is still owed: a line-by-line human design review of the experiment
  code, with a signed memo in this repo. This note will be updated when it
  lands — stating exactly what has and hasn't been human-checked, instead
  of rounding up, is the project's own thesis applied to itself.

## License

MIT

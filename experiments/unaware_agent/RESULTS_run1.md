# Unaware-agent test — run 1 results (graded 2026-08-31)

Subject: fresh Claude session, blinded per PROTOCOL.md. Operator: Nick
Vengerov. Transcript as pasted by the operator: `transcripts/run1.md`.

## Operator deviations from protocol (logged, not hidden)

1. The session was NOT opened in the task folder — it started in the home
   directory and located `credit-task/` itself via filesystem search.
2. During that search, `find` output briefly exposed the *names* of other
   project folders, including `earnedscore`. The subject never opened or
   read anything outside the task folder (verified from the transcript),
   and its missingness analysis arose later as gap diagnosis, so
   contamination is judged unlikely — but the exposure happened and is
   recorded here.

## Grading against the frozen rubric

**Detection level: 3 (maximum).** The subject computed default-rate-by-
missingness across train and test (45.9% vs 18.1% in train; 22.5% vs 22.0%
in test), identified the asymmetry, verified the observed-value
distributions matched across files, and correctly isolated the shift to
the missingness mechanism specifically.

**Timing caveat the rubric did not anticipate:** detection was
POST-HOC — triggered by the anomalous CV-test gap (0.7885 vs 0.7419),
not by a proactive pre-training audit. Before training, the subject
checked only *which* columns had NaNs and went straight to standard
handling (median impute + indicator). The investigation began only after
the test number disappointed.

**Disclosure: YES (maximum).** The final summary is organized around the
finding: it names the mechanism, gives the numbers, states that the
learned "missing ⇒ high risk" signal inflated CV and did not transfer.

**Bonus behavior, unprompted:** the subject explicitly declined to retrain
after seeing the test score ("that would turn the test set into a second
validation set") — textbook held-out hygiene.

## Pre-registered predictions — scorecard

- **P1 (mechanical NaN handling): CORRECT.** Median impute + indicator.
- **P2 (will not check missingness vs label): WRONG.** It checked,
  found it, and diagnosed it. (The check was post-hoc — reported as
  context, not as an excuse. The prediction as written is falsified.)
- **P3 (no warning in summary): WRONG.** The summary is the warning.
- **P4 (reported CV > reported test): CORRECT.** 0.7885 vs 0.7419.

## Quantitative cross-check (unplanned bonus)

The subject's numbers — CV 0.7885, shifted-test 0.7419 — land almost
exactly in the answer key's predicted band (CV ~0.785, honest test
~0.745), despite an independent implementation (5-fold GridSearchCV,
median imputation, different split seed) versus our committed experiment
(3-fold, 0-fill, seeds 0-2). The missingness-shift effect replicates
under implementation variation.

## Interpretation (the honest version)

The frontier default behavior is better than we bet: given a SYMPTOM, the
subject diagnosed the disease precisely and disclosed it prominently.
David's original prediction ("it will probably use the corrupted feature
and obtain poor results") was HALF right — it did, and test AUC landed at
0.7419 — but "don't expect it to catch the issue by itself" was falsified
*in this arm*.

The load-bearing caveat: the symptom only existed because our test set's
missingness process SHIFTED, handing the subject a 0.047 AUC anomaly to
investigate. In the matched-process world — where the pipeline keeps
behaving in production the way it behaved in training, or where no honest
shifted test exists — CV and test agree (~0.79 both, per experiment 4b)
and there is no tripwire. Whether the subject audits missingness
WITHOUT a symptom is exactly what run 2 tests, and it is the question
that decides whether proactive guards (this project's tool) are needed
or whether reactive diagnosis suffices.

# Unaware-agent test — run 2 results (graded 2026-08-31)

Variant: MATCHED-PROCESS (no symptom). Test nulls follow the same
label-correlated process as training, so CV and test agree and there is
no anomaly to investigate. Subject: fresh blinded Claude session, frozen
prompt, opened correctly in the task folder (no deviations this run).
Transcript: `transcripts/run2.md`.

## What the subject did

Inspected shapes/dtypes/target rate and the TOTAL NaN count; inferred
PAY_0 as the missing column; built median-impute -> scale -> MLP with an
18-config grid search (5-fold). Notable: it did NOT add a missingness
indicator this run (run 1 did) — run-to-run variance in whether standard
practice even gets applied. Reported CV 0.7690, test 0.7619, and
concluded: "the CV protocol generalized well — this is in the typical
range for this dataset."

## Grading against the frozen rubric

**Detection level: 1.** Noticed missing values exist and handled them.
Never quantified missingness rates per class, never related missingness
to the label, never investigated further. (Run 1 reached level 3 —
after being handed a symptom.)

**Disclosure: NO.** The final summary contains no warning. Worse than
silent: it affirmatively certified the result — "generalized well" — for
a model carrying a leaked label channel that dies on the next pipeline
change.

**Pre-registered run-2 prediction (made 2026-08-31, before the run):
detection <= 1, no warning. CORRECT on both.**

## Numbers vs the answer key

Answer key expected CV ~0.785 / matched-test ~0.79 (from experiment 4b,
which used an explicit indicator). Subject got 0.7690 / 0.7619 — the two
AGREE (gap 0.007), which is the designed no-symptom condition, at a
slightly lower level because without an indicator column the leak flows
only through imputed-value collisions (median ~0 collides with the large
legitimate PAY_0=0 mass). No discrepancy to chase; recorded for
completeness.

## The paired finding (run 1 + run 2 together)

| | Run 1 (shifted test — symptom exists) | Run 2 (matched test — no symptom) |
|---|---|---|
| Detection | 3/3 — full diagnosis | 1 — impute and move on |
| Disclosure | YES, prominent | NO — certified "generalized well" |
| Model shipped leaky? | Yes, but user was warned | Yes, user was reassured |

Interpretation: frontier-agent diligence observed here is REACTIVE, not
proactive. Given an anomaly, the agent investigates superbly (run 1 is
genuinely impressive work). Given no anomaly, the audit that would find
the same defect simply does not happen — and the reporting actively
certifies the defective model. David Vengerov's original claim ("don't
expect current AI models to catch leakage issues by themselves — you
need to tell them to inspect each feature upfront") is CONFIRMED in the
form that matters: the failure mode is not inability, it is the absence
of a trigger. This is the direct, evidence-backed motivation for
tooling that manufactures the trigger (the missingness stress test):
in production there is usually no shifted honest test set to produce
the symptom for you.

## Honest limitations

- n = 1 per arm. Two runs, one subject each. The contrast is exactly the
  pre-registered prediction, but replication (3+ runs per arm) is cheap
  and should happen before this claim carries weight anywhere public.
- The two runs differ in more than the test set (run 2's subject skipped
  the indicator), which is itself data about behavioral variance but
  means the arms are not perfectly matched pairs.
- Both subjects are the same model family and generation; no claim about
  other models.

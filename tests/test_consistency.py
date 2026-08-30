"""Tests for the layer-1 consistency checker.

The property test at the bottom validates the fast interval solver against a
full brute-force enumeration on a fixed dataset size — the solver and the
enumeration must agree exactly, on both feasible and infeasible inputs.
"""

import random

from earnedscore import (
    IMPOSSIBLE,
    OK,
    UNVERIFIED,
    WARN,
    check_event_counts,
    check_metrics,
)
from earnedscore.consistency import _interval


def levels(report, check_name):
    return [f.level for f in report.findings if f.check == check_name]


# ---------------------------------------------------------------- canonical


def test_the_0882_bug_is_caught():
    """The originating incident: a many-to-one matcher credited 1,431 true
    positives against 39 true events and reported F1 = 0.882."""
    report = check_event_counts(n_true_events=39, claimed_tp=1431)
    assert report.overall == IMPOSSIBLE
    assert "ceiling" in str(report)


def test_recall_granularity_on_small_n():
    # On 10 true events recall is a multiple of 0.1; 0.85 is unreachable.
    report = check_event_counts(n_true_events=10, recall=0.85)
    assert report.overall == IMPOSSIBLE


def test_recall_granularity_feasible_value_passes():
    report = check_event_counts(n_true_events=10, recall=0.8, claimed_tp=8)
    assert report.overall == OK


# ------------------------------------------------------------- harmonic F1


def test_inconsistent_f1_flagged():
    # harmonic(0.90, 0.95) = 0.9243...; 0.882 cannot be the F1.
    report = check_metrics(precision=0.90, recall=0.95, f1=0.882)
    assert IMPOSSIBLE in levels(report, "f1-harmonic")


def test_consistent_f1_passes():
    report = check_metrics(precision=0.90, recall=0.95, f1=0.924)
    assert levels(report, "f1-harmonic") == [OK]


def test_rounding_tolerance_respected():
    # Two-decimal reporting: 0.92 is fine for harmonic(0.90, 0.95).
    report = check_metrics(precision=0.9, recall=0.95, f1=0.92)
    assert levels(report, "f1-harmonic") == [OK]


# ------------------------------------------------------------ range checks


def test_out_of_range_metric():
    report = check_metrics(precision=1.2)
    assert report.overall == IMPOSSIBLE


# --------------------------------------------------------- majority floor


def test_accuracy_below_majority_floor_warns():
    report = check_metrics(accuracy=0.85, n_pos=100, n_neg=900)
    assert WARN in levels(report, "majority-floor")


def test_accuracy_above_majority_floor_ok():
    report = check_metrics(accuracy=0.97, n_pos=100, n_neg=900)
    assert OK in levels(report, "majority-floor")


# ------------------------------------------------------------- solvability


def test_solvable_case_reports_example():
    # n_pos=20, recall=0.95 -> TP=19; precision=0.9 -> FP ~ 2.
    report = check_metrics(precision=0.9, recall=0.95, n_pos=20, n_neg=80)
    assert levels(report, "solvability") == [OK]


def test_unsolvable_precision_on_given_counts():
    # n_pos=10, recall=0.9 forces TP=9; precision=0.85 needs
    # TP+FP ~ 10.59, and no integer FP puts 9/(9+FP) within 0.85±0.0005.
    report = check_metrics(precision=0.85, recall=0.9, n_pos=10, n_neg=90, decimals=3)
    assert levels(report, "solvability") == [IMPOSSIBLE]


def test_accuracy_without_n_neg_is_unverified_not_impossible():
    report = check_metrics(accuracy=0.9, recall=0.8, n_pos=50)
    assert UNVERIFIED in levels(report, "solvability")


def test_missing_inputs_reported_as_unverified():
    report = check_metrics(f1=0.9)
    assert UNVERIFIED in levels(report, "f1-harmonic")
    assert UNVERIFIED in levels(report, "solvability")
    # A lone F1 must never be blessed as OK overall.
    assert report.overall == UNVERIFIED


# ------------------------------------------- property test vs brute force


def _brute_force_feasible(p, r, f, n_pos, n_neg, decimals):
    """Ground truth by full enumeration with the same interval semantics."""
    p_lo, p_hi = _interval(p, decimals)
    r_lo, r_hi = _interval(r, decimals)
    f_lo, f_hi = _interval(f, decimals)
    for tp in range(n_pos + 1):
        fn = n_pos - tp
        for fp in range(n_neg + 1):
            if tp + fp == 0:
                continue  # precision undefined
            prec = tp / (tp + fp)
            rec = tp / n_pos
            f1v = 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
            if p_lo <= prec <= p_hi and r_lo <= rec <= r_hi and f_lo <= f1v <= f_hi:
                return True
    return False


def test_solver_matches_brute_force():
    n_pos, n_neg, decimals = 20, 80, 3
    rng = random.Random(20260829)

    cases = []
    # True triples: guaranteed-feasible inputs from actual confusion matrices.
    for _ in range(150):
        tp = rng.randint(0, n_pos)
        fp = rng.randint(0, n_neg)
        if tp + fp == 0:
            continue
        fn = n_pos - tp
        cases.append(
            (
                round(tp / (tp + fp), decimals),
                round(tp / n_pos, decimals),
                round(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn), decimals),
            )
        )
    # Random triples: mostly infeasible.
    for _ in range(350):
        cases.append(
            (
                round(rng.random(), decimals),
                round(rng.random(), decimals),
                round(rng.random(), decimals),
            )
        )

    for p, r, f in cases:
        expected = _brute_force_feasible(p, r, f, n_pos, n_neg, decimals)
        report = check_metrics(
            precision=p, recall=r, f1=f, n_pos=n_pos, n_neg=n_neg, decimals=decimals
        )
        got = IMPOSSIBLE not in levels(report, "solvability")
        assert got == expected, (
            f"solver disagrees with brute force for p={p}, r={r}, f1={f}: "
            f"solver_feasible={got}, brute_force={expected}"
        )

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


# ----------------------------------------- review-fix regression tests


def test_scientific_notation_not_false_impossible():
    """Review CRITICAL: 1e-05 must be read as 5-decimal rounding, not 6.
    TP=1 on 80,000 events gives recall 1.25e-05, which honestly rounds
    to 1e-05 — this must not be flagged."""
    report = check_event_counts(n_true_events=80000, recall=1e-05)
    assert report.overall != IMPOSSIBLE


def test_claimed_tp_contradicting_recall_is_impossible():
    """Review MAJOR: claimed TP=5 with recall=0.9 on 10 events (implies
    TP=9) previously passed as OK."""
    report = check_event_counts(n_true_events=10, claimed_tp=5, recall=0.9)
    assert report.overall == IMPOSSIBLE


def test_precision_without_n_pred_is_unverified_not_silent():
    """Review MAJOR: an ignorable precision must leave an UNVERIFIED trace."""
    report = check_event_counts(n_true_events=39, claimed_tp=30, precision=0.123)
    assert UNVERIFIED in levels(report, "precision-granularity")
    assert report.overall != OK


def test_n_pos_zero_with_recall_is_unverified():
    """Review MAJOR: recall on zero positives is 0/0, not solvable-OK."""
    report = check_metrics(recall=0.9, n_pos=0, n_neg=100)
    assert UNVERIFIED in levels(report, "solvability")
    assert report.overall != OK


def test_garbage_counts_raise_not_accuse():
    """Review MINOR: invalid input must raise ValueError, never IMPOSSIBLE."""
    import pytest
    with pytest.raises(ValueError):
        check_metrics(recall=0.9, n_pos=-5)
    with pytest.raises(ValueError):
        check_metrics(precision=0.9, n_pos=10.5)
    with pytest.raises(ValueError):
        check_metrics(precision="0.9")


def test_feasible_and_clean_semantics():
    """Review MAJOR: WARN and UNVERIFIED must not read as 'clean'."""
    warned = check_metrics(accuracy=0.85, n_pos=100, n_neg=900)
    assert warned.feasible and not warned.clean
    unverified = check_metrics(f1=0.9)
    assert unverified.feasible and not unverified.clean


def test_recall_alone_reports_ok_not_nothing_to_check():
    """Review MINOR: a feasible recall provided alone must be reported as a
    check that ran and passed."""
    report = check_event_counts(n_true_events=10, recall=0.8)
    assert OK in levels(report, "recall-granularity")
    assert not levels(report, "event-counts")


def test_round_trip_never_impossible():
    """Property: metrics honestly rounded from a real confusion matrix are
    never IMPOSSIBLE, at any rounding depth."""
    rng = random.Random(7)
    for _ in range(60):
        n_pos, n_neg = rng.randint(1, 40), rng.randint(1, 160)
        tp, fp = rng.randint(0, n_pos), rng.randint(0, n_neg)
        if tp + fp == 0:
            continue
        fn = n_pos - tp
        for d in (1, 2, 3, 4):
            report = check_metrics(
                precision=round(tp / (tp + fp), d),
                recall=round(tp / n_pos, d),
                f1=round(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn), d),
                n_pos=n_pos,
                n_neg=n_neg,
            )
            assert report.overall != IMPOSSIBLE, (n_pos, n_neg, tp, fp, d)


def test_cli_exit_codes():
    """Review MAJOR: 0=OK, 1=IMPOSSIBLE, 2=WARN, 3=UNVERIFIED."""
    from earnedscore.cli import main
    assert main(["events", "--n-true", "39", "--claimed-tp", "1431"]) == 1
    assert main(["events", "--n-true", "10", "--claimed-tp", "8", "--recall", "0.8"]) == 0
    assert main(["check", "--accuracy", "0.85", "--n-pos", "100", "--n-neg", "900"]) == 2
    assert main(["check", "--f1", "0.9"]) == 3

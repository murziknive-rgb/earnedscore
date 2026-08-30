"""Layer 1: arithmetic consistency checks for reported classification metrics.

The question these checks answer is narrow and mechanical: could the reported
numbers have been produced by ANY integer confusion matrix on a dataset of the
stated size?  No model, no data, no judgment about intent — just arithmetic.

Every reported value is treated as a rounded observation: a value of 0.882 is
taken to mean "the true value lies within 0.882 ± 0.0005".  All checks err
toward feasibility — a metric is only ever declared IMPOSSIBLE when no
combination of true values inside those rounding intervals could produce it.
False accusations are worse than misses; that bias is deliberate.

Prior art: mlscorecheck (Fazekas & Kovacs) does offline consistency-testing of
reported scores across many ML setups.  This module is a small, dependency-free
runtime take on the same family of checks, built to sit inside an agent loop.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

IMPOSSIBLE = "IMPOSSIBLE"
WARN = "WARN"
OK = "OK"
UNVERIFIED = "UNVERIFIED"

_LEVEL_ORDER = {OK: 0, UNVERIFIED: 1, WARN: 2, IMPOSSIBLE: 3}

# Numeric slack for float arithmetic only (not a statistical tolerance).
_EPS = 1e-9


@dataclass
class Finding:
    level: str
    check: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.level}] {self.check}: {self.detail}"


@dataclass
class Report:
    findings: List[Finding] = field(default_factory=list)

    @property
    def overall(self) -> str:
        if not self.findings:
            return UNVERIFIED
        return max((f.level for f in self.findings), key=lambda l: _LEVEL_ORDER[l])

    @property
    def ok(self) -> bool:
        return self.overall in (OK, WARN)

    def add(self, level: str, check: str, detail: str) -> None:
        self.findings.append(Finding(level, check, detail))

    def __str__(self) -> str:
        lines = [f"overall: {self.overall}"]
        lines += [f"  {f}" for f in self.findings]
        return "\n".join(lines)


def _decimals_of(value: float) -> int:
    """Infer how many decimal places a reported value was rounded to."""
    text = repr(float(value))
    if "e" in text or "E" in text:
        return 6
    if "." not in text:
        return 0
    return min(len(text.split(".")[1]), 6)


def _interval(value: float, decimals: Optional[int]) -> Tuple[float, float]:
    """Closed interval of true values that could round to `value`.

    Slightly generous on both ends so that any common rounding convention
    (half-up, half-even) is covered.  Generosity can only cause a missed
    catch, never a false IMPOSSIBLE.
    """
    d = _decimals_of(value) if decimals is None else decimals
    eps = 0.5 * 10 ** (-d) + _EPS
    return (value - eps, value + eps)


def _harmonic(p: float, r: float) -> float:
    if p + r == 0:
        return 0.0
    return 2.0 * p * r / (p + r)


def check_metrics(
    precision: Optional[float] = None,
    recall: Optional[float] = None,
    f1: Optional[float] = None,
    accuracy: Optional[float] = None,
    n_pos: Optional[int] = None,
    n_neg: Optional[int] = None,
    decimals: Optional[int] = None,
) -> Report:
    """Check whether a set of reported binary-classification metrics is
    arithmetically achievable.

    Pass whatever is known; every check that its inputs allow will run, and
    every check that could not run is reported as UNVERIFIED rather than
    silently skipped.
    """
    report = Report()
    named = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }

    # -- Range checks ------------------------------------------------------
    for name, value in named.items():
        if value is None:
            continue
        if not (0.0 <= value <= 1.0):
            report.add(IMPOSSIBLE, "range", f"{name}={value} is outside [0, 1]")
    if report.overall == IMPOSSIBLE:
        return report

    # -- Precision/recall/F1 mutual consistency (no counts needed) ---------
    if precision is not None and recall is not None and f1 is not None:
        p_lo, p_hi = _interval(precision, decimals)
        r_lo, r_hi = _interval(recall, decimals)
        f_lo, f_hi = _interval(f1, decimals)
        # Harmonic mean is monotone increasing in both arguments.
        h_lo = _harmonic(max(p_lo, 0.0), max(r_lo, 0.0))
        h_hi = _harmonic(min(p_hi, 1.0), min(r_hi, 1.0))
        if h_hi < f_lo - _EPS or h_lo > f_hi + _EPS:
            report.add(
                IMPOSSIBLE,
                "f1-harmonic",
                f"F1={f1} cannot arise from precision={precision} and "
                f"recall={recall}: their harmonic mean lies in "
                f"[{h_lo:.4f}, {h_hi:.4f}]",
            )
        else:
            report.add(OK, "f1-harmonic", "F1 is consistent with precision and recall")
    elif f1 is not None and (precision is None or recall is None):
        report.add(
            UNVERIFIED,
            "f1-harmonic",
            "cannot cross-check F1: needs both precision and recall",
        )

    # -- Majority-class floor ----------------------------------------------
    if accuracy is not None and n_pos is not None and n_neg is not None and n_pos + n_neg > 0:
        floor = max(n_pos, n_neg) / (n_pos + n_neg)
        a_lo, a_hi = _interval(accuracy, decimals)
        if a_hi < floor - _EPS:
            report.add(
                WARN,
                "majority-floor",
                f"accuracy={accuracy} is BELOW always-predict-majority "
                f"({floor:.4f}) — the model underperforms doing nothing",
            )
        elif a_lo <= floor + _EPS:
            report.add(
                WARN,
                "majority-floor",
                f"accuracy={accuracy} does not clearly beat "
                f"always-predict-majority ({floor:.4f})",
            )
        else:
            report.add(
                OK,
                "majority-floor",
                f"accuracy beats the majority-class floor ({floor:.4f})",
            )
    elif accuracy is not None:
        report.add(
            UNVERIFIED,
            "majority-floor",
            "cannot compare accuracy to the majority-class floor: needs n_pos and n_neg",
        )

    # -- Integer confusion-matrix solvability ------------------------------
    if n_pos is not None and any(v is not None for v in (precision, recall, f1, accuracy)):
        solvable, example, note = _solve_confusion(
            precision, recall, f1, accuracy, n_pos, n_neg, decimals
        )
        if note is not None:
            report.add(UNVERIFIED, "solvability", note)
        elif solvable:
            tp, fp = example  # type: ignore[misc]
            fn = n_pos - tp
            detail = f"e.g. TP={tp}, FP={fp}, FN={fn}"
            if n_neg is not None:
                detail += f", TN={n_neg - fp}"
            report.add(OK, "solvability", f"an integer confusion matrix exists ({detail})")
        else:
            report.add(
                IMPOSSIBLE,
                "solvability",
                f"no integer confusion matrix on n_pos={n_pos}"
                + (f", n_neg={n_neg}" if n_neg is not None else "")
                + " reproduces these numbers",
            )
    else:
        report.add(
            UNVERIFIED,
            "solvability",
            "confusion-matrix solvability not checked: needs n_pos plus at least one metric",
        )

    return report


def _solve_confusion(
    precision: Optional[float],
    recall: Optional[float],
    f1: Optional[float],
    accuracy: Optional[float],
    n_pos: int,
    n_neg: Optional[int],
    decimals: Optional[int],
) -> Tuple[bool, Optional[Tuple[int, int]], Optional[str]]:
    """Search for integer (TP, FP) reproducing all reported metrics.

    Returns (solvable, example_or_None, unverified_note_or_None).
    For each candidate TP the feasible FP values form an interval because
    precision, F1 and accuracy are all monotone in FP at fixed TP — so no
    inner loop is needed.
    """
    if accuracy is not None and n_neg is None:
        return False, None, "accuracy given but n_neg unknown; solvability not checked"

    # Candidate TP range from recall, else all of [0, n_pos].
    if recall is not None:
        r_lo, r_hi = _interval(recall, decimals)
        tp_min = max(0, _ceil(r_lo * n_pos))
        tp_max = min(n_pos, _floor(r_hi * n_pos))
    else:
        tp_min, tp_max = 0, n_pos

    if tp_max - tp_min > 2_000_000:
        return False, None, (
            f"TP search space too large ({tp_max - tp_min} candidates); "
            "provide recall to narrow it"
        )

    fp_cap = n_neg if n_neg is not None else 10**12

    for tp in range(tp_min, tp_max + 1):
        fn = n_pos - tp
        fp_lo, fp_hi = 0.0, float(fp_cap)

        if precision is not None:
            p_lo, p_hi = _interval(precision, decimals)
            p_lo, p_hi = max(p_lo, 0.0), min(p_hi, 1.0)
            if tp == 0:
                # Precision is TP/(TP+FP): zero when FP>0, undefined when FP=0.
                if p_lo > 0.0 + _EPS:
                    continue
                fp_lo = max(fp_lo, 1.0)
            else:
                if p_hi <= 0.0:
                    continue
                fp_lo = max(fp_lo, tp / p_hi - tp)
                if p_lo > 0.0:
                    fp_hi = min(fp_hi, tp / p_lo - tp)

        if f1 is not None:
            f_lo, f_hi = _interval(f1, decimals)
            f_lo, f_hi = max(f_lo, 0.0), min(f_hi, 1.0)
            if tp == 0:
                # F1 is zero whenever TP is zero (any FP, FN).
                if f_lo > 0.0 + _EPS:
                    continue
            else:
                if f_hi <= 0.0:
                    continue
                # F1 = 2TP / (2TP + FP + FN), monotone decreasing in FP.
                fp_lo = max(fp_lo, 2.0 * tp / f_hi - 2.0 * tp - fn)
                if f_lo > 0.0:
                    fp_hi = min(fp_hi, 2.0 * tp / f_lo - 2.0 * tp - fn)

        if accuracy is not None:
            a_lo, a_hi = _interval(accuracy, decimals)
            total = n_pos + n_neg  # type: ignore[operator]
            # correct = TP + TN = TP + n_neg - FP, monotone decreasing in FP.
            fp_lo = max(fp_lo, tp + n_neg - a_hi * total)  # type: ignore[operator]
            fp_hi = min(fp_hi, tp + n_neg - a_lo * total)  # type: ignore[operator]

        lo = max(0, _ceil(fp_lo))
        hi = min(fp_cap, _floor(fp_hi))
        if lo <= hi:
            return True, (tp, lo), None

    return False, None, None


def check_event_counts(
    n_true_events: int,
    n_predicted_events: Optional[int] = None,
    claimed_tp: Optional[int] = None,
    precision: Optional[float] = None,
    recall: Optional[float] = None,
    decimals: Optional[int] = None,
) -> Report:
    """Ceiling checks for event-detection results under one-to-one matching.

    A true positive consumes one true event and one predicted event, so
    TP <= min(n_true_events, n_predicted_events).  Scorers that match
    many-to-one (many predictions credited against one event, or one long
    prediction credited many times) violate these ceilings — which is
    exactly how a strict-match metric can report F1 = 0.882 when the
    one-to-one value is 0.03.
    """
    report = Report()

    ceiling = n_true_events
    if n_predicted_events is not None:
        ceiling = min(ceiling, n_predicted_events)

    if claimed_tp is not None:
        if claimed_tp > ceiling:
            report.add(
                IMPOSSIBLE,
                "tp-ceiling",
                f"claimed TP={claimed_tp} exceeds the one-to-one ceiling of "
                f"{ceiling} (n_true={n_true_events}"
                + (f", n_pred={n_predicted_events}" if n_predicted_events is not None else "")
                + ") — the matching cannot be one-to-one",
            )
        else:
            report.add(OK, "tp-ceiling", f"claimed TP={claimed_tp} is within the ceiling of {ceiling}")

    implied_tp_r: Optional[Tuple[float, float]] = None
    if recall is not None:
        r_lo, r_hi = _interval(recall, decimals)
        implied_tp_r = (r_lo * n_true_events, r_hi * n_true_events)
        if _ceil(implied_tp_r[0]) > _floor(implied_tp_r[1]):
            report.add(
                IMPOSSIBLE,
                "recall-granularity",
                f"recall={recall} is unreachable on {n_true_events} true events: "
                f"no integer TP lies in [{implied_tp_r[0]:.3f}, {implied_tp_r[1]:.3f}]",
            )

    if precision is not None and n_predicted_events is not None:
        p_lo, p_hi = _interval(precision, decimals)
        implied_tp_p = (p_lo * n_predicted_events, p_hi * n_predicted_events)
        if _ceil(implied_tp_p[0]) > _floor(implied_tp_p[1]):
            report.add(
                IMPOSSIBLE,
                "precision-granularity",
                f"precision={precision} is unreachable on {n_predicted_events} "
                f"predicted events",
            )
        if implied_tp_r is not None:
            lo = max(_ceil(implied_tp_r[0]), _ceil(implied_tp_p[0]), 0)
            hi = min(_floor(implied_tp_r[1]), _floor(implied_tp_p[1]), ceiling)
            if lo > hi:
                report.add(
                    IMPOSSIBLE,
                    "tp-reconciliation",
                    f"no single integer TP satisfies recall={recall} on "
                    f"{n_true_events} true events AND precision={precision} on "
                    f"{n_predicted_events} predictions",
                )
            else:
                report.add(OK, "tp-reconciliation", f"TP={lo} satisfies both reported metrics")

    if not report.findings:
        report.add(
            UNVERIFIED,
            "event-counts",
            "nothing to check: provide claimed_tp, recall, or precision+n_predicted_events",
        )
    return report


def _ceil(x: float) -> int:
    import math

    return math.ceil(x - _EPS)


def _floor(x: float) -> int:
    import math

    return math.floor(x + _EPS)

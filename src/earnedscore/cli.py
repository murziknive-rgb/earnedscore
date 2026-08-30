"""Command-line entry point: earnedscore check / earnedscore events."""

import argparse
import sys

from earnedscore.consistency import IMPOSSIBLE, check_event_counts, check_metrics


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="earnedscore",
        description="Check whether reported ML metrics could have been earned.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    m = sub.add_parser("check", help="consistency of precision/recall/F1/accuracy")
    m.add_argument("--precision", type=float)
    m.add_argument("--recall", type=float)
    m.add_argument("--f1", type=float)
    m.add_argument("--accuracy", type=float)
    m.add_argument("--n-pos", type=int, help="number of positive examples")
    m.add_argument("--n-neg", type=int, help="number of negative examples")
    m.add_argument("--decimals", type=int, help="decimal places the metrics were rounded to")

    e = sub.add_parser("events", help="one-to-one ceiling checks for event detection")
    e.add_argument("--n-true", type=int, required=True, help="number of true events")
    e.add_argument("--n-pred", type=int, help="number of predicted events")
    e.add_argument("--claimed-tp", type=int, help="claimed true-positive count")
    e.add_argument("--precision", type=float)
    e.add_argument("--recall", type=float)
    e.add_argument("--decimals", type=int)

    args = parser.parse_args(argv)

    if args.command == "check" and all(
        v is None for v in (args.precision, args.recall, args.f1, args.accuracy)
    ):
        parser.error("provide at least one of --precision --recall --f1 --accuracy")

    if args.command == "check":
        report = check_metrics(
            precision=args.precision,
            recall=args.recall,
            f1=args.f1,
            accuracy=args.accuracy,
            n_pos=args.n_pos,
            n_neg=args.n_neg,
            decimals=args.decimals,
        )
    else:
        report = check_event_counts(
            n_true_events=args.n_true,
            n_predicted_events=args.n_pred,
            claimed_tp=args.claimed_tp,
            precision=args.precision,
            recall=args.recall,
            decimals=args.decimals,
        )

    print(report)
    # Exit codes: 0=OK (all checks ran and passed), 1=IMPOSSIBLE,
    # 2=WARN, 3=UNVERIFIED. Anything nonzero deserves a human look;
    # an uncheckable input must never be indistinguishable from a pass.
    from earnedscore.consistency import OK, UNVERIFIED, WARN

    return {OK: 0, IMPOSSIBLE: 1, WARN: 2, UNVERIFIED: 3}[report.overall]


if __name__ == "__main__":
    sys.exit(main())

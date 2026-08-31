"""earnedscore — sanity checks for reported ML metrics.

Answers one question: could this reported result have been produced by
any real confusion matrix? See the repository's experiments/ directory
for the two studies that motivated it.
"""

from earnedscore.consistency import (
    IMPOSSIBLE,
    OK,
    UNVERIFIED,
    WARN,
    Finding,
    Report,
    check_event_counts,
    check_metrics,
)

__version__ = "1.0.0"

__all__ = [
    "check_metrics",
    "check_event_counts",
    "Report",
    "Finding",
    "IMPOSSIBLE",
    "WARN",
    "OK",
    "UNVERIFIED",
    "__version__",
]

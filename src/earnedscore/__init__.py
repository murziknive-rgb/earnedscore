"""earnedscore — checks whether a reported ML score could have been earned.

Layer 1 (this release): arithmetic consistency of reported metrics.
Layers 2-3 (in progress): missingness-shift stress testing and
counterfactual re-execution of leaky pipelines.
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

__version__ = "0.1.0"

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

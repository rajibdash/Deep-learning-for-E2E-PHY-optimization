"""Analysis of experiment results: paper-claim checks, figures and reports."""

from e2e_phy.analysis.claims import ClaimResult, compare_curves, evaluate_claims, range_verdict, summarize_claims
from e2e_phy.analysis.report import make_figures, render_report, write_report

__all__ = [
    "ClaimResult",
    "compare_curves",
    "evaluate_claims",
    "make_figures",
    "range_verdict",
    "render_report",
    "summarize_claims",
    "write_report",
]

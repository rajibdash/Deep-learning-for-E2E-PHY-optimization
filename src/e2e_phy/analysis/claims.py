"""Checks of the paper's quantitative statements against a simulated experiment.

A comparison between two curves at one Eb/N0 is decided by the 95 % intervals:
``lower`` or ``higher`` when they do not overlap, ``tie`` otherwise. A claim
over a range of Eb/N0 values is then

* ``supported``            - it holds at every point,
* ``partially_supported``  - it holds at some points and ties or fails at others,
* ``contradicted``         - it holds nowhere and fails at one point or more,
* ``inconclusive``         - the data cannot separate the curves,
* ``not_applicable``       - the experiment is not the configuration the claim is about.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import Any, Callable

from e2e_phy.results import ExperimentResults
from e2e_phy.simulation.metrics import Curve, PointResult, required_ebn0_db

VERDICTS = ("supported", "partially_supported", "contradicted", "inconclusive", "not_applicable")


@dataclass(frozen=True)
class ClaimResult:
    claim_id: str
    source: str
    statement: str
    verdict: str
    evidence: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def relation(a: PointResult, b: PointResult, metric: str = "ber") -> str:
    """Whether ``a`` is ``lower``, ``higher`` or statistically tied with ``b``."""
    a_lo, a_hi = a.interval(metric)
    b_lo, b_hi = b.interval(metric)
    if a_hi < b_lo:
        return "lower"
    if a_lo > b_hi:
        return "higher"
    return "tie"


def compare_curves(a: Curve, b: Curve, metric: str, lo: float, hi: float) -> list[dict[str, Any]]:
    """Point-wise relation of ``a`` to ``b`` at the common Eb/N0 values in ``[lo, hi]``."""
    rows = []
    for point in a.points:
        other = b.at(point.ebn0_db)
        if other is None or not lo <= point.ebn0_db <= hi:
            continue
        if point.value(metric) is None or other.value(metric) is None:
            continue
        rows.append(
            {
                "ebn0_db": point.ebn0_db,
                "a": point.value(metric),
                "b": other.value(metric),
                "relation": relation(point, other, metric),
            }
        )
    return rows


def range_verdict(rows: list[dict[str, Any]], expected: str) -> tuple[str, str]:
    """Verdict and evidence for the claim that ``a`` is ``expected`` relative to ``b`` on all rows."""
    if not rows:
        return "inconclusive", "no common Eb/N0 points in the claimed range"
    opposite = "higher" if expected == "lower" else "lower"
    holds = [r for r in rows if r["relation"] == expected]
    fails = [r for r in rows if r["relation"] == opposite]
    ties = [r for r in rows if r["relation"] == "tie"]

    def points(selection: list[dict[str, Any]]) -> str:
        return ", ".join(f"{r['ebn0_db']:g} dB ({r['a']:.2e} vs {r['b']:.2e})" for r in selection)

    parts = []
    if holds:
        parts.append(f"holds at {points(holds)}")
    if ties:
        parts.append(f"statistically tied at {points(ties)}")
    if fails:
        parts.append(f"reversed at {points(fails)}")
    evidence = "; ".join(parts)
    if holds and not fails and not ties:
        return "supported", evidence
    if holds:
        return "partially_supported", evidence
    if fails:
        return "contradicted", evidence
    return "inconclusive", evidence


def _is_figure5_configuration(results: ExperimentResults) -> bool:
    system = results.config.system
    return (
        system.model_type == "low_complexity"
        and system.k == 8
        and system.code_rate == Fraction(1, 2)
        and system.modulation_order == 16
    )


def _is_bpsk_baseline(results: ExperimentResults, k: int, rate: Fraction | None = None) -> bool:
    system = results.config.system
    return (
        system.model_type == "baseline"
        and system.modulation_order == 2
        and system.k == k
        and (rate is None or system.code_rate == rate)
    )


def _not_applicable(claim_id: str, source: str, statement: str, reason: str) -> ClaimResult:
    return ClaimResult(claim_id, source, statement, "not_applicable", reason)


def _range_claim(
    results: ExperimentResults,
    claim_id: str,
    source: str,
    statement: str,
    applicable: bool,
    other: str,
    metric: str,
    lo: float,
    hi: float,
    expected: str,
) -> ClaimResult:
    if not applicable:
        return _not_applicable(claim_id, source, statement, "stated for a different configuration")
    curve = results.conventional.get(other)
    if curve is None:
        return ClaimResult(claim_id, source, statement, "inconclusive", f"curve '{other}' was not simulated")
    rows = compare_curves(results.autoencoder, curve, metric, lo, hi)
    verdict, evidence = range_verdict(rows, expected)
    return ClaimResult(claim_id, source, statement, verdict, evidence, {"points": rows, "metric": metric})


def _parameter_claim(results: ExperimentResults) -> ClaimResult:
    claim_id, source = "parameters_776_vs_267528", "Sec. III-C"
    statement = (
        "For M=256, R=1/2, Mmod=16 the original autoencoder has 267,528 learnable parameters and input "
        "dimension 256; the new autoencoder has 776 parameters and input dimension 8."
    )
    if not _is_figure5_configuration(results) or not results.complexity:
        return _not_applicable(claim_id, source, statement, "stated for M=256, R=1/2, Mmod=16")
    comparison = results.complexity["parameter_comparison"]
    measured = (
        comparison["baseline"]["parameters"],
        comparison["baseline"]["input_dim"],
        comparison["low_complexity"]["parameters"],
        comparison["low_complexity"]["input_dim"],
    )
    verdict = "supported" if measured == (267528, 256, 776, 8) else "contradicted"
    evidence = (
        f"baseline layout: {measured[0]} parameters, input dimension {measured[1]}; "
        f"low-complexity layout: {measured[2]} parameters, input dimension {measured[3]}"
    )
    return ClaimResult(claim_id, source, statement, verdict, evidence, {"comparison": comparison})


def _mer_claim(results: ExperimentResults) -> ClaimResult:
    claim_id, source = "mer_below_1e-4_at_10db", "Sec. III-B, Fig. 7"
    statement = "The autoencoder has a message error rate below 1e-4 at 10 dB."
    if not _is_figure5_configuration(results):
        return _not_applicable(claim_id, source, statement, "stated for M=256, R=1/2, Mmod=16")
    point = results.autoencoder.at(10.0)
    if point is None or point.mer is None:
        return ClaimResult(claim_id, source, statement, "inconclusive", "10 dB was not evaluated")
    lo, hi = point.mer_ci
    if hi < 1e-4:
        verdict = "supported"
    elif lo > 1e-4:
        verdict = "contradicted"
    else:
        verdict = "inconclusive"
    evidence = f"MER = {point.mer:.2e} at 10 dB (95% interval {lo:.2e} to {hi:.2e}, {point.messages} messages)"
    return ClaimResult(claim_id, source, statement, verdict, evidence, {"mer": point.mer, "interval": [lo, hi]})


def _complexity_claim(results: ExperimentResults) -> ClaimResult:
    claim_id, source = "complexity_same_range_as_viterbi", "Sec. III-C, Table IV"
    statement = (
        "Without parallel processing, the autoencoder and the Viterbi decoder are in the same range of "
        "processing complexity."
    )
    if not _is_figure5_configuration(results) or not results.complexity:
        return _not_applicable(claim_id, source, statement, "stated for M=256, R=1/2, Mmod=16")
    operations = results.complexity["operations"]
    ratio = operations["autoencoder_to_viterbi_ratio"]
    verdict = "supported" if 0.1 <= ratio <= 10.0 else "contradicted"
    evidence = (
        f"per {results.config.conventional.info_block_length}-bit block: autoencoder (transmitter and receiver) "
        f"{operations['autoencoder_per_block']} operations, Viterbi decoder {operations['viterbi_per_block']} "
        f"(4RN2^m), ratio {ratio:.2f}"
    )
    return ClaimResult(claim_id, source, statement, verdict, evidence, {"ratio": ratio})


def _m2_overlap_claim(results: ExperimentResults) -> ClaimResult:
    claim_id, source = "m2_overlaps_uncoded_bpsk", "Sec. III-A, Figs. 3-4"
    statement = "The BER curve of the M=2 autoencoder overlaps with that of uncoded BPSK."
    if not _is_bpsk_baseline(results, k=1):
        return _not_applicable(claim_id, source, statement, "stated for the M=2 baseline autoencoder")
    curve = results.conventional.get("uncoded")
    if curve is None:
        return ClaimResult(claim_id, source, statement, "inconclusive", "uncoded reference missing")
    rows = compare_curves(results.autoencoder, curve, "ber", -1e9, 1e9)
    apart = [r for r in rows if r["relation"] != "tie"]
    worst = max((abs(r["a"] / r["b"] - 1.0) for r in rows if r["b"] > 0), default=float("nan"))
    if not rows:
        return ClaimResult(claim_id, source, statement, "inconclusive", "no common Eb/N0 points")
    verdict = "supported" if not apart else "contradicted"
    evidence = (
        f"{len(rows) - len(apart)} of {len(rows)} points within the 95% interval of uncoded BPSK; "
        f"largest relative deviation {worst:.1%}"
    )
    return ClaimResult(claim_id, source, statement, verdict, evidence, {"points": rows})


def _gap_claim(results: ExperimentResults) -> ClaimResult:
    claim_id, source = "m256_bpsk_gap_about_1db_at_1e-5", "Sec. III-A, Fig. 3"
    statement = "For R=1/2 the M=256 autoencoder is only around 1 dB worse than hard-decision CC at a BER of 1e-5."
    if not _is_bpsk_baseline(results, k=8, rate=Fraction(1, 2)):
        return _not_applicable(claim_id, source, statement, "stated for the M=256, R=1/2 baseline autoencoder")
    hard = results.conventional.get("cc_hard")
    needed_ae = required_ebn0_db(results.autoencoder, 1e-5)
    needed_hard = required_ebn0_db(hard, 1e-5) if hard is not None else None
    if needed_ae is None or needed_hard is None:
        return ClaimResult(
            claim_id, source, statement, "inconclusive", "a curve does not reach BER 1e-5 with non-zero error counts"
        )
    gap = needed_ae - needed_hard
    verdict = "supported" if gap <= 1.5 else "contradicted"
    evidence = (
        f"BER 1e-5 at {needed_ae:.2f} dB (autoencoder) and {needed_hard:.2f} dB (hard-decision CC): gap {gap:+.2f} dB"
    )
    return ClaimResult(claim_id, source, statement, verdict, evidence, {"gap_db": gap})


def evaluate_claims(results: ExperimentResults) -> list[ClaimResult]:
    """Evaluate every known claim; claims about other configurations are ``not_applicable``."""
    figure5 = _is_figure5_configuration(results)
    checks: list[Callable[[], ClaimResult]] = [
        lambda: _parameter_claim(results),
        lambda: _range_claim(
            results,
            "ber_better_than_hard_cc_0_to_10db",
            "Abstract; Sec. III-B, Fig. 5",
            "The autoencoder has a better BER than half-rate 16-QAM with hard-decision decoding over the "
            "full 0-10 dB range.",
            figure5,
            "cc_hard",
            "ber",
            0.0,
            10.0,
            "lower",
        ),
        lambda: _range_claim(
            results,
            "ber_better_than_soft_cc_0_to_4db",
            "Abstract; Sec. III-B, Fig. 5",
            "The autoencoder has a better BER than soft-decision decoding in the 0-4 dB range.",
            figure5,
            "cc_soft",
            "ber",
            0.0,
            4.0,
            "lower",
        ),
        lambda: _range_claim(
            results,
            "ber_better_than_uncoded_16qam_0_to_4db",
            "Sec. III-B, Fig. 5",
            "The autoencoder is better than uncoded 16-QAM in the 0-4 dB range.",
            figure5,
            "uncoded",
            "ber",
            0.0,
            4.0,
            "lower",
        ),
        lambda: _range_claim(
            results,
            "bler_inferior_to_baseline",
            "Sec. III-B, Fig. 6",
            "The autoencoder has an inferior BLER than the (soft-decision) baseline.",
            figure5,
            "cc_soft",
            "bler",
            0.0,
            10.0,
            "higher",
        ),
        lambda: _mer_claim(results),
        lambda: _complexity_claim(results),
        lambda: _m2_overlap_claim(results),
        lambda: _range_claim(
            results,
            "m256_bpsk_better_than_hard_cc_0_to_5db",
            "Sec. III-A, Fig. 3",
            "For R=1/2 the M=256 autoencoder outperforms hard-decision CC in the 0-5 dB range.",
            _is_bpsk_baseline(results, k=8, rate=Fraction(1, 2)),
            "cc_hard",
            "ber",
            0.0,
            5.0,
            "lower",
        ),
        lambda: _gap_claim(results),
    ]
    return [check() for check in checks]


def summarize_claims(claims: list[ClaimResult]) -> dict[str, int]:
    """Number of claims per verdict."""
    return {verdict: sum(1 for claim in claims if claim.verdict == verdict) for verdict in VERDICTS}

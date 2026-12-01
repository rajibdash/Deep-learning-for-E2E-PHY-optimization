import json

import pytest

from e2e_phy.analysis import evaluate_claims, range_verdict, render_report, write_report
from e2e_phy.analysis.claims import compare_curves, relation, summarize_claims
from e2e_phy.complexity import complexity_report
from e2e_phy.config import build_config
from e2e_phy.mlops.gates import DEFAULT_GATES, GateError, evaluate_gates, load_gates, validate_gates
from e2e_phy.results import ExperimentResults
from e2e_phy.simulation.metrics import Curve, PointResult, theory_curve
from helpers import CONFIGS


def simulated(name, rates, *, spread=0.05, bler=None, mer=None):
    """A simulation curve at 0, 1, ... dB with intervals of +-``spread`` around each rate."""
    points = []
    for index, rate in enumerate(rates):
        extra = {}
        if bler is not None:
            extra.update(bler=bler[index], bler_ci=(bler[index] * (1 - spread), min(1.0, bler[index] * (1 + spread))))
        if mer is not None:
            extra.update(mer=mer[index], mer_ci=(mer[index] * (1 - spread), mer[index] * (1 + spread)), messages=10**6)
        points.append(
            PointResult(ebn0_db=float(index), ber=rate, ber_ci=(rate * (1 - spread), rate * (1 + spread)), **extra)
        )
    return Curve(name, name, "simulation", tuple(points))


def figure5_results(ae, hard, soft, *, ae_bler=None, soft_bler=None, ae_mer=None, system=None):
    config = build_config({"name": "claims", "system": system or {}})
    grid = [float(i) for i in range(len(ae))]
    return ExperimentResults(
        config=config,
        autoencoder=simulated("autoencoder", ae, bler=ae_bler, mer=ae_mer),
        conventional={
            "cc_hard": simulated("cc_hard", hard),
            "cc_soft": simulated("cc_soft", soft, bler=soft_bler),
            "uncoded": theory_curve("uncoded", "uncoded", grid, [0.2] * len(grid)),
        },
        complexity=complexity_report(config.system, config.conventional),
    )


def verdicts(results):
    return {claim.claim_id: claim.verdict for claim in evaluate_claims(results)}


# ---------------------------------------------------------------------------------------- claims
def test_relation_uses_the_confidence_intervals():
    low = PointResult(0.0, ber=1e-3, ber_ci=(0.9e-3, 1.1e-3))
    high = PointResult(0.0, ber=2e-3, ber_ci=(1.8e-3, 2.2e-3))
    overlapping = PointResult(0.0, ber=1.15e-3, ber_ci=(1.0e-3, 1.3e-3))
    assert relation(low, high) == "lower" and relation(high, low) == "higher"
    assert relation(low, overlapping) == "tie"


@pytest.mark.parametrize(
    ("relations", "expected"),
    [
        (["lower", "lower"], "supported"),
        (["lower", "tie"], "partially_supported"),
        (["lower", "higher"], "partially_supported"),
        (["higher", "tie"], "contradicted"),
        (["tie", "tie"], "inconclusive"),
        ([], "inconclusive"),
    ],
)
def test_range_verdict(relations, expected):
    rows = [{"ebn0_db": float(i), "a": 1.0, "b": 2.0, "relation": r} for i, r in enumerate(relations)]
    assert range_verdict(rows, "lower")[0] == expected


def test_claims_supported_when_the_autoencoder_behaves_as_in_the_paper():
    eleven = [10.0 ** (-1 - 0.4 * i) for i in range(11)]
    results = figure5_results(
        ae=eleven,
        hard=[10 * rate for rate in eleven],
        soft=[10 * rate if i <= 4 else 0.01 * rate for i, rate in enumerate(eleven)],
        ae_bler=[min(1.0, 80 * rate) for rate in eleven],
        soft_bler=[min(1.0, 8 * rate) for rate in eleven],
        ae_mer=[min(1.0, 7 * rate) for rate in eleven],
    )
    outcome = verdicts(results)
    assert outcome["parameters_776_vs_267528"] == "supported"
    assert outcome["ber_better_than_hard_cc_0_to_10db"] == "supported"
    assert outcome["ber_better_than_soft_cc_0_to_4db"] == "supported"
    assert outcome["ber_better_than_uncoded_16qam_0_to_4db"] == "supported"
    assert outcome["mer_below_1e-4_at_10db"] == "supported"  # 7e-5 with an upper limit of 7.35e-5
    assert outcome["complexity_same_range_as_viterbi"] == "supported"
    assert outcome["bler_inferior_to_baseline"] in ("supported", "partially_supported")
    assert outcome["m2_overlaps_uncoded_bpsk"] == "not_applicable"
    counts = summarize_claims(evaluate_claims(results))
    assert counts["not_applicable"] == 3 and counts["contradicted"] == 0


def test_claims_report_where_a_statement_fails():
    eleven = [10.0 ** (-1 - 0.4 * i) for i in range(11)]
    hard = [10 * rate for rate in eleven]
    hard[10] = 0.1 * eleven[10]  # the coded system overtakes the autoencoder at 10 dB
    results = figure5_results(ae=eleven, hard=hard, soft=[0.1 * rate for rate in eleven], ae_mer=[1e-3] * 11)
    claims = {claim.claim_id: claim for claim in evaluate_claims(results)}
    partial = claims["ber_better_than_hard_cc_0_to_10db"]
    assert partial.verdict == "partially_supported" and "reversed at 10 dB" in partial.evidence
    assert claims["ber_better_than_soft_cc_0_to_4db"].verdict == "contradicted"
    assert claims["mer_below_1e-4_at_10db"].verdict == "contradicted"


def test_claims_about_figure_5_do_not_apply_to_other_systems():
    results = figure5_results(ae=[1e-2] * 3, hard=[1e-1] * 3, soft=[1e-1] * 3, system={"k": 4, "modulation_order": 4})
    outcome = verdicts(results)
    assert set(outcome.values()) == {"not_applicable"}


def test_compare_curves_only_uses_common_points_in_range():
    a = simulated("a", [1e-1, 1e-2, 1e-3])
    b = theory_curve("b", "b", [1.0, 2.0, 7.0], [1.0, 1.0, 1.0])
    rows = compare_curves(a, b, "ber", 0.0, 1.5)
    assert [row["ebn0_db"] for row in rows] == [1.0] and rows[0]["relation"] == "lower"


# ----------------------------------------------------------------------------------------- gates
METRICS = {"ae.ber@8": 2e-4, "ae.ber_hi@10": 8e-6, "uncoded.ber@4": 6e-2, "ae.ber@4": 1.3e-2, "params.total": 776.0}


@pytest.mark.parametrize(
    ("gate", "passed"),
    [
        ({"type": "max", "metric": "ae.ber_hi@10", "threshold": 2e-5}, True),
        ({"type": "max", "metric": "ae.ber_hi@10", "threshold": 5e-6}, False),
        ({"type": "min", "metric": "params.total", "threshold": 1}, True),
        ({"type": "equals", "metric": "params.total", "value": 776}, True),
        ({"type": "equals", "metric": "params.total", "value": 777}, False),
        ({"type": "equals", "metric": "params.total", "value": 777, "tolerance": 1}, True),
        ({"type": "max_ratio", "metric": "ae.ber@4", "reference_metric": "uncoded.ber@4", "threshold": 1.0}, True),
        ({"type": "max_ratio", "metric": "uncoded.ber@4", "reference_metric": "ae.ber@4", "threshold": 1.0}, False),
        ({"type": "max", "metric": "ae.ber@99", "threshold": 1.0}, False),
        ({"type": "max", "metric": "ae.ber@99", "threshold": 1.0, "optional": True}, True),
    ],
)
def test_gate_types(gate, passed):
    outcome = evaluate_gates([{"name": "g", **gate}], METRICS)
    assert outcome["passed"] is passed and outcome["gates"][0]["passed"] is passed
    json.dumps(outcome)


def test_no_regression_gate_compares_with_the_reference_model():
    gate = [{"name": "nr", "type": "no_regression", "metric": "ae.ber@8", "tolerance": 1.25}]
    assert evaluate_gates(gate, METRICS)["passed"]  # nothing to compare with
    assert evaluate_gates(gate, METRICS, {"ae.ber@8": 1.7e-4})["passed"]  # 2e-4 <= 1.25 * 1.7e-4
    assert not evaluate_gates(gate, METRICS, {"ae.ber@8": 1.0e-4})["passed"]


def test_all_gates_must_pass():
    gates = [
        {"name": "a", "type": "min", "metric": "params.total", "threshold": 1},
        {"name": "b", "type": "max", "metric": "params.total", "threshold": 1},
    ]
    outcome = evaluate_gates(gates, METRICS)
    assert not outcome["passed"] and [g["passed"] for g in outcome["gates"]] == [True, False]
    assert evaluate_gates([], METRICS) == {"passed": True, "gates": []}


@pytest.mark.parametrize(
    "gates",
    [
        "not a list",
        [{"name": "a", "type": "median", "metric": "m"}],
        [{"name": "a", "type": "max", "metric": "m"}],  # threshold missing
        [{"name": "a", "type": "max", "metric": "m", "threshold": 1, "limit": 2}],
        [{"type": "max", "metric": "m", "threshold": 1}],
        [{"name": "a", "type": "min", "metric": "m", "threshold": 1}] * 2,
    ],
)
def test_malformed_gates_are_rejected(gates):
    with pytest.raises(GateError):
        validate_gates(gates)


@pytest.mark.parametrize("path", sorted((CONFIGS / "gates").glob("*.yaml")), ids=lambda p: p.stem)
def test_shipped_gate_files_are_valid(path):
    assert load_gates(path)


def test_default_gate_file_mirrors_the_built_in_defaults():
    assert load_gates(CONFIGS / "gates" / "default.yaml") == [dict(gate) for gate in DEFAULT_GATES]


def test_missing_gate_file_is_reported(tmp_path):
    with pytest.raises(GateError, match="not found"):
        load_gates(tmp_path / "none.yaml")


# ---------------------------------------------------------------------------------------- report
def test_report_contains_results_claims_gates_and_figures(tmp_path, antipodal_runtime):
    eleven = [10.0 ** (-1 - 0.4 * i) for i in range(11)]
    results = figure5_results(
        ae=eleven, hard=[10 * r for r in eleven], soft=[10 * r for r in eleven], ae_mer=[5 * r for r in eleven]
    )
    gates = evaluate_gates(
        [{"name": "params", "type": "equals", "metric": "params.total", "value": 776}], results.metrics()
    )
    path = write_report(results, tmp_path / "report", runtime=antipodal_runtime, gates=gates)
    text = path.read_text()
    for heading in (
        "## System",
        "## Model layout and complexity",
        "## Error rates",
        "## Paper claims",
        "## Quality gates",
    ):
        assert heading in text
    assert "| Dense-Sigmoid | 8 | 136 |" in text and "**776**" in text
    assert "**supported**" in text and "| params | pass |" in text
    for figure in ("ber.png", "mer.png", "constellation.png"):
        assert (tmp_path / "report" / figure).stat().st_size > 1000 and f"({figure})" in text
    assert "## Training" not in render_report(results)  # no training record in this result


def test_results_metrics_and_json_round_trip(tmp_path):
    results = figure5_results(ae=[1e-1, 1e-2, 1e-3], hard=[1.0, 1e-1, 1e-2], soft=[1.0, 1e-1, 1e-4])
    metrics = results.metrics()
    assert metrics["ae.ber@2"] == 1e-3 and metrics["cc_hard.ber@1"] == 1e-1 and metrics["params.total"] == 776
    assert metrics["ae.ber_hi@0"] == pytest.approx(0.105)
    assert metrics["ae.ebn0_for_ber_1e-02"] == pytest.approx(1.0)
    assert metrics["ops.autoencoder_per_block"] == 155_200
    restored = ExperimentResults.load(results.save(tmp_path / "results.json"))
    assert restored.metrics() == metrics and restored.config == results.config

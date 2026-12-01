"""Markdown report of one experiment: setup, results, claim checks and figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from e2e_phy.analysis.claims import ClaimResult, evaluate_claims
from e2e_phy.analysis.plots import plot_constellation, plot_error_rates, plot_training_history
from e2e_phy.models.runtime import AutoencoderRuntime
from e2e_phy.results import ExperimentResults
from e2e_phy.simulation.metrics import Curve

_VERDICT_MARK = {
    "supported": "supported",
    "partially_supported": "partially supported",
    "contradicted": "contradicted",
    "inconclusive": "inconclusive",
}


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _rate(value: float | None) -> str:
    if value is None:
        return "-"
    return "0" if value == 0 else f"{value:.2e}"


def _error_rate_table(curves: Sequence[Curve], metric: str) -> str:
    curves = [c for c in curves if any(p.value(metric) is not None for p in c.points)]
    grid = sorted({p.ebn0_db for c in curves for p in c.points})
    rows = []
    for value in grid:
        row: list[Any] = [f"{value:g}"]
        for curve in curves:
            point = curve.at(value)
            row.append(_rate(point.value(metric)) if point is not None else "-")
        rows.append(row)
    return _table(["Eb/N0 (dB)", *[c.label for c in curves]], rows)


def make_figures(
    results: ExperimentResults, runtime: AutoencoderRuntime | None, directory: str | Path
) -> dict[str, str]:
    """Write the figures of an experiment and return ``{figure name: file name}``."""
    directory = Path(directory)
    curves = results.curves()
    system = results.config.system
    rate = f"{system.code_rate.numerator}/{system.code_rate.denominator}"
    setting = f"R={rate}, Mmod={system.modulation_order}"
    figures: dict[str, str] = {}
    for metric, title in (("ber", "BER"), ("bler", "BLER"), ("mer", "MER")):
        selected = [c for c in curves if any(p.value(metric) is not None for p in c.points)]
        path = plot_error_rates(selected, metric, f"{title}, {setting}", directory / f"{metric}.png")
        if path is not None:
            figures[metric] = path.name
    if runtime is not None:
        figures["constellation"] = plot_constellation(runtime, directory / "constellation.png").name
    history = results.training.get("history") if results.training else None
    if history:
        path = plot_training_history(history, results.config.training.ebn0_db, directory / "training.png")
        figures["training"] = path.name
    return figures


def render_report(
    results: ExperimentResults,
    claims: Sequence[ClaimResult] | None = None,
    gates: dict[str, Any] | None = None,
    figures: dict[str, str] | None = None,
) -> str:
    config = results.config
    system = config.system
    claims = list(claims) if claims is not None else evaluate_claims(results)
    rate = f"{system.code_rate.numerator}/{system.code_rate.denominator}"
    out: list[str] = [f"# Experiment report: {config.name}", ""]
    if config.description:
        out += [config.description.strip(), ""]
    out += [f"Configuration digest: `{config.digest()[:16]}`", ""]

    out += ["## System", ""]
    out.append(
        _table(
            ["Model", "M", "k", "R", "Mmod", "n_coded", "n", "2n", "bits per channel use"],
            [
                [
                    system.model_type,
                    system.M,
                    system.k,
                    rate,
                    system.modulation_order,
                    system.n_coded,
                    system.n,
                    system.real_dims,
                    f"{float(system.bits_per_channel_use):g}",
                ]
            ],
        )
    )
    out.append("")

    if results.complexity:
        complexity = results.complexity
        out += ["## Model layout and complexity", ""]
        out.append(
            _table(
                ["Layer", "Output dimension", "Parameters"],
                [[row["layer"], row["output_dim"], row["parameters"]] for row in complexity["layers"]],
            )
        )
        comparison = complexity["parameter_comparison"]
        operations = complexity["operations"]
        out += [
            "",
            f"Learnable parameters: **{complexity['parameters']['total']}** "
            f"(transmitter {complexity['parameters']['transmitter']}, "
            f"receiver {complexity['parameters']['receiver']}).",
            f"For the same (k, R, Mmod): baseline layout {comparison['baseline']['parameters']}, "
            f"low-complexity layout {comparison['low_complexity']['parameters']} "
            f"(factor {comparison['reduction_factor']:.1f}).",
            "",
            _table(
                ["Layer", "Multiplications", "Additions", "Transfer functions"],
                [
                    [row["layer"], row["multiplications"], row["additions"], row["transfer_functions"]]
                    for row in operations["per_layer"]
                ],
            ),
            "",
            f"Operations per message: {operations['per_message']['total']}; per "
            f"{config.conventional.info_block_length}-bit block ({operations['messages_per_block']} messages): "
            f"{operations['autoencoder_per_block']}. Viterbi decoder (4RN2^m, "
            f"N={operations['viterbi_coded_block_length']}, m={operations['viterbi_memory']}): "
            f"{operations['viterbi_per_block']}. "
            f"Ratio autoencoder/Viterbi: {operations['autoencoder_to_viterbi_ratio']:.2f}.",
            "",
        ]

    if results.training:
        training = results.training
        selected = training["attempts"][training["selected_attempt"]]
        out += ["## Training", ""]
        out.append(
            _table(
                ["Attempt", "Seed", "Epochs", "Loss", f"BER at {config.training.ebn0_db:g} dB", "d_min", "Healthy"],
                [
                    [
                        a["attempt"],
                        a["seed"],
                        a["epochs"],
                        f"{a['loss']:.4f}",
                        f"{a['ber']:.2e}",
                        f"{a['min_distance']:.3f}",
                        "yes" if a["healthy"] else "no",
                    ]
                    for a in training["attempts"]
                ],
            )
        )
        out += [
            "",
            f"Selected attempt {training['selected_attempt']} (seed {selected['seed']}, "
            f"initialisation `{selected['initialization']}`); {training['total_steps']} gradient steps in "
            f"{training['duration_s']:.0f} s over all attempts.",
            "",
        ]
        if not training["healthy"]:
            out += [
                "**Warning:** the selected model is not healthy - at least one message is decoded wrongly "
                "even without noise. Its error rates have a floor and do not represent the architecture.",
                "",
            ]

    out += ["## Error rates", "", "### BER", "", _error_rate_table(results.curves(), "ber"), ""]
    out += ["### BLER", "", _error_rate_table(results.curves(), "bler"), ""]
    out += ["### MER", "", _error_rate_table([results.autoencoder], "mer"), ""]
    out += [
        f"The autoencoder BLER is over blocks of {results.autoencoder.meta.get('messages_per_block', '?')} messages "
        f"({config.evaluation.block_length_bits} information bits). A rate of 0 means no error was observed.",
        "",
    ]

    applicable = [c for c in claims if c.verdict != "not_applicable"]
    skipped = [c.claim_id for c in claims if c.verdict == "not_applicable"]
    out += ["## Paper claims", ""]
    if applicable:
        out.append(
            _table(
                ["Claim", "Source", "Verdict", "Evidence"],
                [[c.statement, c.source, f"**{_VERDICT_MARK[c.verdict]}**", c.evidence] for c in applicable],
            )
        )
    else:
        out.append("No claim of the paper refers to this configuration.")
    if skipped:
        out += ["", "Not applicable to this configuration: " + ", ".join(f"`{name}`" for name in skipped) + "."]
    out.append("")

    if gates:
        out += ["## Quality gates", ""]
        out.append(
            _table(
                ["Gate", "Result", "Detail"],
                [[g["name"], "pass" if g["passed"] else "**FAIL**", g["detail"]] for g in gates["gates"]],
            )
        )
        out += ["", f"Overall: **{'pass' if gates['passed'] else 'FAIL'}**", ""]

    if figures:
        out += ["## Figures", ""]
        for name, file_name in figures.items():
            out += [f"![{name}]({file_name})", ""]
    return "\n".join(out).rstrip() + "\n"


def write_report(
    results: ExperimentResults,
    directory: str | Path,
    *,
    runtime: AutoencoderRuntime | None = None,
    claims: Sequence[ClaimResult] | None = None,
    gates: dict[str, Any] | None = None,
) -> Path:
    """Write ``report.md`` and its figures into ``directory``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    figures = make_figures(results, runtime, directory)
    path = directory / "report.md"
    path.write_text(render_report(results, claims, gates, figures), encoding="utf-8")
    return path

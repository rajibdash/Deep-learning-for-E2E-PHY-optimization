"""Model card: a short, generated description stored next to a registered model."""

from __future__ import annotations

from typing import Any, Mapping

from e2e_phy.results import ExperimentResults

_HEADLINE_EBN0 = (0.0, 5.0, 8.0, 10.0)


def render_model_card(
    results: ExperimentResults,
    *,
    model_name: str,
    weights_sha256: str,
    gates: Mapping[str, Any] | None = None,
    run_id: str | None = None,
) -> str:
    config = results.config
    system = config.system
    training = config.training
    rate = f"{system.code_rate.numerator}/{system.code_rate.denominator}"
    lines = [
        f"# Model card: {model_name}",
        "",
        "## Model",
        "",
        f"- Type: `{system.model_type}` autoencoder for end-to-end learned transmission (arXiv:1911.08009).",
        f"- Messages: M = {system.M} (k = {system.k} bits) over n = {system.n} complex channel uses "
        f"({float(system.bits_per_channel_use):g} bits per channel use).",
        f"- Conventional equivalent: rate {rate} code with modulation order {system.modulation_order}.",
        f"- Transmit constraint: `{system.normalization}`.",
    ]
    if results.complexity:
        lines.append(f"- Learnable parameters: {results.complexity['parameters']['total']}.")
    lines += [
        "",
        "## Training",
        "",
        f"- Data: {training.num_messages} uniform random messages (synthetic, seed-defined; no external data).",
        f"- Channel: AWGN at Eb/N0 = {training.ebn0_db:g} dB.",
        f"- Optimiser: Adam, learning rate {training.learning_rate:g}, batch size {training.batch_size}, "
        f"{training.epochs} epochs.",
    ]
    if results.training:
        selected = results.training["attempts"][results.training["selected_attempt"]]
        lines.append(
            f"- Selected attempt {results.training['selected_attempt']} of {len(results.training['attempts'])} "
            f"(seed {selected['seed']}, initialisation `{selected['initialization']}`), "
            f"healthy: {'yes' if selected['healthy'] else 'no'}."
        )
    lines += [
        "",
        "## Evaluation (AWGN, Monte Carlo)",
        "",
        "| Eb/N0 (dB) | BER | 95% interval | MER |",
        "|---|---|---|---|",
    ]
    for value in _HEADLINE_EBN0:
        point = results.autoencoder.at(value)
        if point is None:
            continue
        mer = f"{point.mer:.2e}" if point.mer is not None else "-"
        lines.append(f"| {value:g} | {point.ber:.2e} | {point.ber_ci[0]:.2e} to {point.ber_ci[1]:.2e} | {mer} |")
    if gates is not None:
        lines += ["", "## Quality gates", ""]
        if gates["gates"]:
            lines += [f"- {'pass' if g['passed'] else 'FAIL'}: {g['name']} ({g['detail']})" for g in gates["gates"]]
        else:
            lines.append("- No gates were configured.")
    lines += [
        "",
        "## Limitations",
        "",
        "- Validated in simulation on the AWGN channel only, with ideal timing, phase and frequency synchronisation.",
        "- Trained at a single Eb/N0; behaviour outside the evaluated 0-10 dB range is not characterised.",
        "- Messages are short blocks; block error rates over long blocks are worse than for the coded baseline.",
        "",
        "## Provenance",
        "",
        f"- Configuration digest: `{config.digest()}`",
        f"- Weights SHA-256: `{weights_sha256}`",
    ]
    if run_id:
        lines.append(f"- Tracking run: `{run_id}`")
    return "\n".join(lines) + "\n"

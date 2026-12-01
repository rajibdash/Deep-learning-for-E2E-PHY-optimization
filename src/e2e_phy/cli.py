"""Command-line interface: ``e2e-phy <command>``.

Commands::

    run         train, evaluate, compare, gate and register one experiment
    agent       run an agent campaign (hyper-parameter and seed search, gated release)
    complexity  parameter and operation counts of a configuration (Tables II and IV)
    benchmark   measured encode/decode time of a model bundle
    init-study  seed sensitivity of training for both initialisation schemes
    registry    list, show, promote and verify registered models
    serve       HTTP inference service for a model bundle
    monitor     demonstrate link monitoring with a simulated Eb/N0 drop
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from e2e_phy import __version__
from e2e_phy.config import ConfigError, ExperimentConfig, load_config


def _load(arguments: argparse.Namespace) -> ExperimentConfig:
    return load_config(arguments.config, preset=arguments.preset, overrides=arguments.set or [])


def _add_config_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("config", help="experiment YAML file")
    parser.add_argument("--preset", choices=("paper", "fast", "smoke"), help="scale preset applied to the file")
    parser.add_argument("--set", action="append", metavar="SECTION.KEY=VALUE", help="override a value (repeatable)")


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, sort_keys=True))


def _command_run(arguments: argparse.Namespace) -> int:
    from e2e_phy.mlops.gates import load_gates
    from e2e_phy.mlops.pipeline import PipelineOptions, run_pipeline

    config = _load(arguments)
    options = PipelineOptions(
        output_dir=Path(arguments.output_dir),
        gates=[] if arguments.no_gates else (load_gates(arguments.gates) if arguments.gates else None),
        model_name=arguments.model_name,
        register=not arguments.no_register,
        force=arguments.force,
        track=not arguments.no_track,
    )
    result = run_pipeline(config, options)
    print(f"\nreport: {result.report_path}")
    for claim in result.claims:
        if claim.verdict != "not_applicable":
            print(f"claim {claim.claim_id}: {claim.verdict}")
    if result.model_version is not None:
        print(f"registered: {result.model_version.name} v{result.model_version.version}")
    print(f"quality gates: {'pass' if result.passed else 'FAIL'}")
    return 0 if result.passed else 2


def _command_agent(arguments: argparse.Namespace) -> int:
    from e2e_phy.agents import CampaignConfig, Orchestrator

    campaign = CampaignConfig.from_file(arguments.campaign)
    result = Orchestrator(campaign, arguments.output_dir).run()
    print(f"\nsummary: {result.run_dir / 'summary.md'}")
    print(f"steps used: {result.steps_used} of {campaign.training_steps}")
    if result.released is not None:
        print(f"released: {result.released.name} v{result.released.version} ({result.released.stage})")
    else:
        print(f"not released: {result.stop_reason}")
    return 0 if result.succeeded else 2


def _command_complexity(arguments: argparse.Namespace) -> int:
    from e2e_phy.complexity import complexity_report

    config = _load(arguments)
    report = complexity_report(config.system, config.conventional)
    if arguments.json:
        _print_json(report)
        return 0
    print(f"{config.system.tag}: {report['parameters']['total']} learnable parameters")
    print(f"{'layer':16s} {'output':>7s} {'parameters':>11s}")
    for row in report["layers"]:
        print(f"{row['layer']:16s} {row['output_dim']:7d} {row['parameters']:11d}")
    comparison = report["parameter_comparison"]
    print(
        f"same (k, R, Mmod): baseline {comparison['baseline']['parameters']}, "
        f"low-complexity {comparison['low_complexity']['parameters']} "
        f"(factor {comparison['reduction_factor']:.1f})"
    )
    operations = report["operations"]
    print(f"\n{'layer':16s} {'mult':>8s} {'add':>8s} {'transfer':>9s}")
    for row in operations["per_layer"]:
        print(f"{row['layer']:16s} {row['multiplications']:8d} {row['additions']:8d} {row['transfer_functions']:9d}")
    print(
        f"per message {operations['per_message']['total']} operations; per block "
        f"{operations['autoencoder_per_block']}; Viterbi 4RN2^m = {operations['viterbi_per_block']}; "
        f"ratio {operations['autoencoder_to_viterbi_ratio']:.2f}"
    )
    return 0


def _command_benchmark(arguments: argparse.Namespace) -> int:
    from e2e_phy.baselines import build_conventional_system
    from e2e_phy.complexity import measure_latency
    from e2e_phy.config import ConventionalConfig
    from e2e_phy.models import AutoencoderRuntime

    runtime = AutoencoderRuntime.load(arguments.model)
    chain = build_conventional_system(runtime.system, ConventionalConfig())
    _print_json(measure_latency(runtime, chain, repeats=arguments.repeats))
    return 0


def _command_init_study(arguments: argparse.Namespace) -> int:
    import dataclasses

    from e2e_phy.results import write_json
    from e2e_phy.training.stability import initialization_study

    config = _load(arguments)
    training = dataclasses.replace(config.training, epochs=arguments.epochs)
    seeds = list(range(arguments.first_seed, arguments.first_seed + arguments.seeds))
    study = initialization_study(config.system, training, seeds, log=print)
    print(f"\n{'initialisation':15s} {'healthy':>9s} {'median BER (healthy)':>22s}")
    for row in study["summary"]:
        median = f"{row['median_ber_healthy']:.2e}" if row["median_ber_healthy"] is not None else "-"
        print(f"{row['initialization']:15s} {row['healthy']:4d}/{row['runs']:<4d} {median:>22s}")
    if arguments.output:
        print(f"written: {write_json(arguments.output, study)}")
    return 0


def _command_registry(arguments: argparse.Namespace) -> int:
    from e2e_phy.mlops.registry import ModelRegistry

    registry = ModelRegistry(arguments.registry)
    if arguments.action == "list":
        for name in registry.models():
            for entry in registry.versions(name):
                gates = {True: "gates pass", False: "gates FAIL", None: "no gates"}[entry.gates_passed]
                print(
                    f"{name} v{entry.version} {entry.stage:10s} {entry.created_utc} {entry.parameters} params, {gates}"
                )
        return 0
    if arguments.action == "show":
        _print_json(registry.get(arguments.name, arguments.version).to_dict())
        return 0
    if arguments.action == "verify":
        intact = registry.verify(arguments.name, arguments.version)
        print(f"{arguments.name} v{arguments.version}: {'intact' if intact else 'CHECKSUM MISMATCH'}")
        return 0 if intact else 2
    entry = registry.transition(
        arguments.name, arguments.version, arguments.stage, reason=arguments.reason, force=arguments.force
    )
    print(f"{entry.name} v{entry.version} -> {entry.stage}")
    return 0


def _command_serve(arguments: argparse.Namespace) -> int:
    from e2e_phy.mlops.registry import ModelRegistry
    from e2e_phy.mlops.serving import make_server
    from e2e_phy.models import AutoencoderRuntime

    if arguments.model:
        runtime, info = AutoencoderRuntime.load(arguments.model), {"source": str(arguments.model)}
    elif arguments.name:
        registry = ModelRegistry(arguments.registry)
        entry = registry.get(arguments.name, arguments.version, None if arguments.version else arguments.stage)
        runtime = registry.load(entry.name, entry.version)
        info = {"name": entry.name, "version": entry.version, "stage": entry.stage, "sha256": entry.weights_sha256}
    else:
        raise ConfigError("serve needs --model DIR or --name NAME")
    server = make_server(runtime, arguments.host, arguments.port, info)
    host, port = server.server_address[:2]
    print(f"serving {runtime.system.tag} on http://{host}:{port} (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _command_monitor(arguments: argparse.Namespace) -> int:
    from e2e_phy.channels.awgn import noise_std
    from e2e_phy.mlops.monitoring import LinkMonitor
    from e2e_phy.models import AutoencoderRuntime
    from e2e_phy.simulation.monte_carlo import quick_error_rates

    runtime = AutoencoderRuntime.load(arguments.model)
    system = runtime.system
    expected, _ = quick_error_rates(runtime, arguments.ebn0, 400_000)
    monitor = LinkMonitor(runtime, reference_ebn0_db=arguments.ebn0, expected_ber=expected, window=arguments.window)
    rng = np.random.default_rng(arguments.seed)
    print(
        f"reference {arguments.ebn0:g} dB, validated BER {expected:.2e}; "
        f"drop to {arguments.drop_to:g} dB at batch {arguments.batches}"
    )
    first_alert = None
    for batch in range(2 * arguments.batches):
        ebn0_db = arguments.ebn0 if batch < arguments.batches else arguments.drop_to
        sent = rng.integers(0, system.M, size=arguments.batch_size)
        std = np.float32(noise_std(ebn0_db, float(system.bits_per_channel_use)))
        received = runtime.encode(sent) + std * rng.standard_normal((sent.size, system.real_dims), dtype=np.float32)
        status = monitor.observe(received, sent)
        if status.alerts and first_alert is None and batch >= arguments.batches:
            first_alert = batch
        estimate = f"{status.estimated_ebn0_db:5.2f}" if status.estimated_ebn0_db is not None else "  n/a"
        print(
            f"batch {batch:3d} true {ebn0_db:5.2f} dB  estimate {estimate} dB  "
            f"pilot BER {status.ber:.2e}  alerts {list(status.alerts) or '-'}"
        )
    if first_alert is not None:
        delay = (first_alert - arguments.batches + 1) * arguments.batch_size
        print(f"drop detected within {delay} messages")
    else:
        print("no alert was raised after the drop")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="e2e-phy", description=__doc__.split("\n\n")[0])
    parser.add_argument("--version", action="version", version=f"e2e-phy {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run the experiment pipeline")
    _add_config_arguments(run)
    run.add_argument("--output-dir", default="runs")
    gating = run.add_mutually_exclusive_group()
    gating.add_argument("--gates", help="quality-gate YAML file (default: built-in health and regression gates)")
    gating.add_argument("--no-gates", action="store_true", help="run without quality gates")
    run.add_argument("--model-name", help="registry name (default: the experiment name)")
    run.add_argument("--no-register", action="store_true", help="do not register the model")
    run.add_argument("--no-track", action="store_true", help="do not record a tracking run")
    run.add_argument("--force", action="store_true", help="ignore cached stages")
    run.set_defaults(handler=_command_run)

    agent = commands.add_parser("agent", help="run an agent campaign")
    agent.add_argument("campaign", help="campaign YAML file")
    agent.add_argument("--output-dir", default="runs")
    agent.set_defaults(handler=_command_agent)

    complexity = commands.add_parser("complexity", help="parameter and operation counts")
    _add_config_arguments(complexity)
    complexity.add_argument("--json", action="store_true")
    complexity.set_defaults(handler=_command_complexity)

    benchmark = commands.add_parser("benchmark", help="measure processing time of a model bundle")
    benchmark.add_argument("model", help="model bundle directory")
    benchmark.add_argument("--repeats", type=int, default=20)
    benchmark.set_defaults(handler=_command_benchmark)

    study = commands.add_parser("init-study", help="seed sensitivity of training")
    _add_config_arguments(study)
    study.add_argument("--seeds", type=int, default=8, help="number of seeds per initialisation")
    study.add_argument("--first-seed", type=int, default=0)
    study.add_argument("--epochs", type=int, default=20)
    study.add_argument("--output", help="write the study as JSON")
    study.set_defaults(handler=_command_init_study)

    registry = commands.add_parser("registry", help="inspect and manage registered models")
    registry.add_argument("--registry", default="runs/registry", help="registry directory")
    actions = registry.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
    show = actions.add_parser("show")
    show.add_argument("name")
    show.add_argument("version", type=int, nargs="?")
    verify = actions.add_parser("verify")
    verify.add_argument("name")
    verify.add_argument("version", type=int)
    promote = actions.add_parser("promote")
    promote.add_argument("name")
    promote.add_argument("version", type=int)
    promote.add_argument("--stage", default="production", choices=("candidate", "staging", "production", "archived"))
    promote.add_argument("--reason", default="")
    promote.add_argument("--force", action="store_true", help="promote even if gates failed")
    registry.set_defaults(handler=_command_registry)

    serve = commands.add_parser("serve", help="HTTP inference service")
    serve.add_argument("--model", help="model bundle directory")
    serve.add_argument("--registry", default="runs/registry")
    serve.add_argument("--name", help="registered model name")
    serve.add_argument("--version", type=int)
    serve.add_argument("--stage", default="production")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    serve.set_defaults(handler=_command_serve)

    monitor = commands.add_parser("monitor", help="link-monitoring demonstration")
    monitor.add_argument("model", help="model bundle directory")
    monitor.add_argument("--ebn0", type=float, default=6.0, help="reference Eb/N0 in dB")
    monitor.add_argument("--drop-to", type=float, default=3.0, help="Eb/N0 after the simulated drop")
    monitor.add_argument("--batches", type=int, default=10, help="batches before and after the drop")
    monitor.add_argument("--batch-size", type=int, default=500)
    monitor.add_argument("--window", type=int, default=2000)
    monitor.add_argument("--seed", type=int, default=0)
    monitor.set_defaults(handler=_command_monitor)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    # Training several small models in turn makes TensorFlow warn about function retracing.
    logging.getLogger("tensorflow").setLevel(logging.ERROR)
    arguments = build_parser().parse_args(argv)
    try:
        return int(arguments.handler(arguments))
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        # Configuration, gate, bundle and registry errors derive from these types.
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

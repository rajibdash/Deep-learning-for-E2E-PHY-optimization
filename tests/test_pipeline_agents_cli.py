"""End-to-end tests of the pipeline, the agents and the command line (they train tiny models)."""

import dataclasses
import json

import pytest

from helpers import CONFIGS

pytest.importorskip("keras")

from e2e_phy.agents import (  # noqa: E402
    Blackboard,
    Budget,
    BudgetExceeded,
    CampaignConfig,
    CampaignState,
    LLMPolicy,
    Orchestrator,
    PlannerAgent,
    RuleBasedPolicy,
    legal_actions,
)
from e2e_phy.cli import main  # noqa: E402
from e2e_phy.config import ConfigError, TrainingConfig, load_config  # noqa: E402
from e2e_phy.mlops import (  # noqa: E402
    DEFAULT_GATES,
    FileTracker,
    ModelRegistry,
    PipelineOptions,
    run_directory,
    run_pipeline,
)
from e2e_phy.mlops.tracking import read_metrics  # noqa: E402
from e2e_phy.models import AutoencoderRuntime, build_architecture  # noqa: E402

# The 16-QAM-equivalent layout of the paper needs thousands of steps; the QPSK-equivalent one has
# spare width and becomes decodable within the 800 steps of the smoke preset.
MAIN = CONFIGS / "experiments" / "lcae_k8_r12_qam16.yaml"
EASY = CONFIGS / "experiments" / "lcae_k4_r12_qpsk.yaml"
IMPOSSIBLE = [{"name": "impossible", "type": "max", "metric": "ae.ber_hi@8", "threshold": 1e-12}]


@pytest.fixture(scope="module")
def smoke_config():
    return load_config(EASY, preset="smoke")


# -------------------------------------------------------------------------------------- pipeline
@pytest.fixture(scope="module")
def pipeline_run(tmp_path_factory, smoke_config):
    output = tmp_path_factory.mktemp("pipeline")
    messages = []
    result = run_pipeline(smoke_config, PipelineOptions(output_dir=output), log=messages.append)
    return output, result, messages


def test_pipeline_produces_every_artifact(pipeline_run, smoke_config):
    output, result, _ = pipeline_run
    for name in ("config.yaml", "training.json", "autoencoder.json", "conventional.json", "complexity.json",
                 "results.json", "claims.json", "gates.json", "report/report.md", "report/ber.png",
                 "model/weights.npz", "model/model.json"):  # fmt: skip
        assert (result.run_dir / name).is_file(), name
    assert result.run_dir == output / "pipeline" / smoke_config.name / smoke_config.digest()[:12]
    assert load_config(result.run_dir / "config.yaml") == smoke_config
    assert [p.ebn0_db for p in result.results.autoencoder.points] == [0.0, 4.0, 8.0]
    assert set(result.results.conventional) == {"cc_hard", "cc_soft", "uncoded"}
    parameters = build_architecture(smoke_config.system).parameters
    assert AutoencoderRuntime.load(result.model_dir).parameter_count == parameters == 436
    assert [gate["name"] for gate in result.gates["gates"]] == [gate["name"] for gate in DEFAULT_GATES]
    assert not any(info.get("cached") for info in result.stages.values())


def test_pipeline_registers_and_tracks_a_passing_model(pipeline_run, smoke_config):
    output, result, _ = pipeline_run
    assert result.passed and result.model_version.version == 1 and result.model_version.stage == "candidate"
    registry = ModelRegistry(output / "registry")
    entry = registry.get(smoke_config.name)
    assert entry.config_digest == smoke_config.digest() and entry.gates_passed is True
    assert entry.run_id == result.tracker_run_id and registry.verify(entry.name, entry.version)
    assert "Model card" in (registry.path(entry) / "MODEL_CARD.md").read_text()
    tracker = FileTracker(output / "tracking")
    run = tracker.load_run(smoke_config.name, result.tracker_run_id)
    assert run["meta"]["status"] == "completed" and run["meta"]["tags"]["gates_passed"] is True
    assert run["params"]["training.epochs"] == 4 and run["metrics"]["params.total"] == 436
    assert run["metrics"]["train.healthy"] == 1.0
    epochs = [m for m in read_metrics(tracker.run_path(smoke_config.name, result.tracker_run_id) / "metrics.jsonl")
              if m["key"] == "epoch.loss"]  # fmt: skip
    assert [m["step"] for m in epochs] == [1, 2, 3, 4]


def test_second_run_reuses_every_stage_and_does_not_duplicate_the_model(pipeline_run, smoke_config):
    output, first, _ = pipeline_run
    again = run_pipeline(smoke_config, PipelineOptions(output_dir=output), log=lambda _: None)
    cached = {name for name, info in again.stages.items() if info.get("cached")}
    assert cached == {"train", "evaluate", "baseline", "complexity", "analyze", "gate", "report"}
    assert again.model_version.version == first.model_version.version
    assert again.results.metrics() == first.results.metrics()


def test_changed_gates_rerun_only_the_dependent_stages(pipeline_run, smoke_config):
    output, _, _ = pipeline_run
    result = run_pipeline(
        smoke_config, PipelineOptions(output_dir=output, gates=IMPOSSIBLE, model_name="gated"), log=lambda _: None
    )
    reran = {name for name, info in result.stages.items() if not info.get("cached")}
    assert reran == {"gate", "report", "register"}
    assert not result.passed and result.model_version is None
    assert result.stages["register"]["skipped"] == "quality gates failed"
    assert ModelRegistry(output / "registry").versions("gated") == []
    assert "**FAIL**" in result.report_path.read_text()


def test_corrupted_output_is_recomputed(pipeline_run, smoke_config):
    output, first, _ = pipeline_run
    (first.run_dir / "complexity.json").write_text("{}")
    result = run_pipeline(smoke_config, PipelineOptions(output_dir=output), log=lambda _: None)
    assert result.stages["complexity"]["cached"] is False and result.stages["train"]["cached"] is True
    assert result.results.complexity["parameters"]["total"] == 436


def test_an_undecodable_model_is_not_registered_by_default(tmp_path):
    # 800 steps are not enough for the narrow layout: some messages are wrong even without noise.
    result = run_pipeline(load_config(MAIN, preset="smoke"), PipelineOptions(output_dir=tmp_path), log=lambda _: None)
    assert result.results.diagnostics["noise_free_message_errors"] > 0
    failed = [gate["name"] for gate in result.gates["gates"] if not gate["passed"]]
    assert failed == ["model_is_healthy"] and not result.passed and result.model_version is None
    assert ModelRegistry(tmp_path / "registry").models() == []
    assert "**Warning:** the selected model is not healthy" in result.report_path.read_text()
    # Gating can be switched off explicitly; the model is then registered with that fact recorded.
    ungated = run_pipeline(
        load_config(MAIN, preset="smoke"), PipelineOptions(output_dir=tmp_path, gates=[]), log=lambda _: None
    )
    assert ungated.passed and ungated.model_version.version == 1 and ungated.stages["train"]["cached"]


def test_no_regression_gate_uses_the_production_model(tmp_path, smoke_config):
    gates = [{"name": "nr", "type": "no_regression", "metric": "ae.ber@8", "tolerance": 1.0}]
    options = PipelineOptions(output_dir=tmp_path, gates=gates, model_name="link")
    first = run_pipeline(smoke_config, options, log=lambda _: None)
    assert first.passed  # nothing in production yet
    registry = ModelRegistry(tmp_path / "registry")
    entry = registry.transition("link", first.model_version.version, "production")
    better = dict(entry.metrics, **{"ae.ber@8": entry.metrics["ae.ber@8"] / 10})
    index = tmp_path / "registry" / "link" / "index.json"
    document = json.loads(index.read_text())
    document["versions"][0]["metrics"] = better
    index.write_text(json.dumps(document))
    second = run_pipeline(smoke_config, options, log=lambda _: None)
    assert not second.passed and second.stages["gate"]["cached"] is False


# ---------------------------------------------------------------------------------------- agents
def test_budget_accounting():
    budget = Budget(training_steps=1000)
    assert budget.affordable_epochs(steps_per_epoch=300, wanted=5) == 3
    budget.charge(900)
    assert budget.remaining == 100 and budget.affordable_epochs(300, 5) == 0
    with pytest.raises(BudgetExceeded):
        budget.charge(101)


def test_planner_builds_a_seeded_grid_and_refines():
    base = TrainingConfig(seed=5)
    space = {"ebn0_db": [3.0, 5.0, 7.0], "learning_rate": [0.001, 0.003]}
    planner = PlannerAgent(Blackboard(), space, seeds_per_point=2, max_points=8)
    trials = planner.propose(base, 0)
    assert len(trials) == 12 and len({trial.seed for trial in trials}) == 12
    assert {(t.overrides["ebn0_db"], t.overrides["learning_rate"]) for t in trials} == {
        (e, r) for e in space["ebn0_db"] for r in space["learning_rate"]
    }
    settings = trials[0].training_config(base)
    assert (settings.seed, settings.max_restarts, settings.ebn0_db) == (trials[0].seed, 0, 3.0)

    limited = PlannerAgent(Blackboard(), space, seeds_per_point=1, max_points=4)
    assert limited.grid() == limited.grid() and len(limited.grid()) == 4

    refined = planner.propose(base, 1, focus=[{"ebn0_db": 5.0, "learning_rate": 0.003}])
    assert len(refined) == 2 and not {t.seed for t in refined} & {t.seed for t in trials}
    assert planner.blackboard.of_kind("plan")[1].content["round"] == 1


def test_planner_rejects_unsearchable_keys_and_invalid_values():
    with pytest.raises(ConfigError):
        PlannerAgent(Blackboard(), {"epochs": [1, 2]})
    with pytest.raises(ConfigError):
        PlannerAgent(Blackboard(), {"learning_rate": [-1.0]}).propose(TrainingConfig(), 0)


def state(**changes):
    base = CampaignState(round=0, max_rounds=2, budget_remaining=100, budget_total=100, planned=False, trained=False,
                         evaluated=False, assessed=False, recommendation=None, released=False)  # fmt: skip
    return dataclasses.replace(base, **changes)


@pytest.mark.parametrize(
    ("changes", "legal"),
    [
        ({}, ("plan", "stop")),
        ({"planned": True}, ("train", "stop")),
        ({"planned": True, "budget_remaining": 0}, ("stop",)),
        ({"planned": True, "trained": True}, ("evaluate", "stop")),
        ({"planned": True, "trained": True, "evaluated": True}, ("analyze", "stop")),
        ({"trained": True, "evaluated": True, "assessed": True, "recommendation": "release"}, ("release", "stop")),
        ({"trained": True, "evaluated": True, "assessed": True, "recommendation": "retry"}, ("plan", "stop")),
        ({"assessed": True, "recommendation": "retry", "round": 1}, ("stop",)),
        ({"assessed": True, "recommendation": "retry", "budget_remaining": 0}, ("stop",)),
        ({"assessed": True, "recommendation": "release", "released": True}, ("stop",)),
    ],
)
def test_legal_actions_never_skip_a_step(changes, legal):
    assert legal_actions(state(**changes)) == legal


def test_llm_policy_is_confined_to_legal_actions():
    current = state(planned=True)
    legal = legal_actions(current)
    prompts = []

    def stop(prompt):
        prompts.append(prompt)
        return 'Sure. {"action": "STOP", "reason": "save budget"}'

    decision = LLMPolicy(stop).decide(current, legal)
    assert (decision.action, decision.source, decision.reason) == ("stop", "llm", "save budget")
    assert "['train', 'stop']" in prompts[0]

    illegal = LLMPolicy(lambda _: '{"action": "release", "reason": "ship it"}').decide(current, legal)
    assert illegal.action == "train" and illegal.source == "rule" and "not allowed" in illegal.reason
    for reply in ("no json here", '{"reason": "missing action"}', "[1, 2]", None):
        fallback = LLMPolicy(lambda _, reply=reply: reply).decide(current, legal)
        assert fallback.action == "train" and fallback.source == "rule"

    def unavailable(_):
        raise TimeoutError("model unavailable")

    assert LLMPolicy(unavailable).decide(current, legal).action == RuleBasedPolicy().decide(current, legal).action


def test_campaign_files_load():
    campaign = CampaignConfig.from_file(CONFIGS / "agent" / "lcae_k8_campaign.yaml")
    assert campaign.experiment.system.k == 8 and campaign.experiment.training.epochs == 30
    assert campaign.search_space == {"ebn0_db": (3.0, 5.0, 7.0), "learning_rate": (0.001, 0.003)}
    assert campaign.training_steps == 150_000 and campaign.release_stage == "staging"
    assert {gate["name"] for gate in campaign.gates} >= {"model_is_healthy", "ber_at_10db"}
    assert CampaignConfig.from_file(CONFIGS / "agent" / "smoke_campaign.yaml").gates == DEFAULT_GATES
    with pytest.raises(ConfigError):
        CampaignConfig.from_dict({"name": "x", "experiment": {}, "search_space": {"ebn0_db": [5]}})  # no budget
    with pytest.raises(ConfigError):
        CampaignConfig.from_dict({"name": "x", "experiment": {}, "search_space": {}, "budget": {}, "extra": 1})


def smoke_campaign(**changes):
    campaign = CampaignConfig.from_file(CONFIGS / "agent" / "smoke_campaign.yaml")
    return dataclasses.replace(campaign, **changes)


def test_campaign_searches_within_budget_and_releases(tmp_path):
    campaign = smoke_campaign()
    result = Orchestrator(campaign, tmp_path, log=None).run()
    assert [d.action for d in result.decisions] == ["plan", "train", "evaluate", "analyze", "release", "stop"]
    assert result.succeeded and result.released.stage == "staging" and result.rounds == 1
    assert 0 < result.steps_used <= campaign.training_steps

    leaderboard = result.leaderboards[0]
    assert len(leaderboard) == 4  # two Eb/N0 values, two seeds each
    survivors = [row for row in leaderboard if row["eliminated_in_rung"] is None]
    assert len(survivors) == 1 and survivors[0]["epochs"] == max(row["epochs"] for row in leaderboard)
    assert sorted(row["eliminated_in_rung"] for row in leaderboard if row["eliminated_in_rung"] is not None) == [
        0,
        0,
        1,
    ]

    registry = ModelRegistry(tmp_path / "registry")
    assert registry.get("smoke_model", stage="staging").gates_passed is True
    for name in ("trace.json", "summary.md", "results.json", "report/report.md", "model/weights.npz"):
        assert (result.run_dir / name).is_file(), name
    trace = json.loads((result.run_dir / "trace.json").read_text())["messages"]
    assert [m["seq"] for m in trace] == list(range(len(trace)))
    assert {m["sender"] for m in trace} == {"orchestrator", "planner", "trainer", "evaluator", "analyst", "release"}
    assert "| 5 | release | rule |" in (result.run_dir / "summary.md").read_text()
    assert FileTracker(tmp_path / "tracking").list_runs("smoke_campaign")[0]["tags"]["released"] is True


def test_campaign_retries_with_fresh_seeds_and_does_not_release_a_failing_model(tmp_path):
    campaign = smoke_campaign(gates=tuple(IMPOSSIBLE), max_rounds=2, training_steps=4000, name="retry")
    result = Orchestrator(campaign, tmp_path, log=None).run()
    actions = [d.action for d in result.decisions]
    assert actions == ["plan", "train", "evaluate", "analyze"] * 2 + ["stop"]
    assert not result.succeeded and result.rounds == 2 and result.assessment.recommendation == "retry"
    assert ModelRegistry(tmp_path / "registry").models() == []
    first, second = result.leaderboards
    assert not {row["seed"] for row in first} & {row["seed"] for row in second}
    assert {json.dumps(row["overrides"]) for row in second} <= {json.dumps(row["overrides"]) for row in first}
    assert result.steps_used <= campaign.training_steps


def test_a_policy_can_stop_the_campaign_before_any_compute(tmp_path):
    class Cautious:
        def decide(self, current, legal):
            return RuleBasedPolicy().decide(dataclasses.replace(current, released=True), ("stop",))

    result = Orchestrator(smoke_campaign(name="stopped"), tmp_path, policy=Cautious(), log=None).run()
    assert [d.action for d in result.decisions] == ["stop"] and result.steps_used == 0 and not result.succeeded


# ------------------------------------------------------------------------------------------- CLI
def test_cli_complexity_reports_the_paper_numbers(capsys):
    assert main(["complexity", str(MAIN)]) == 0
    text = capsys.readouterr().out
    assert "776 learnable parameters" in text and "baseline 267528" in text and "206336" in text
    assert main(["complexity", str(MAIN), "--json", "--set", "system.model_type=baseline"]) == 0
    assert json.loads(capsys.readouterr().out)["parameters"]["total"] == 267_528


def test_cli_reports_configuration_errors(capsys, tmp_path):
    assert main(["run", str(tmp_path / "missing.yaml")]) == 1
    assert "not found" in capsys.readouterr().err
    assert main(["complexity", str(MAIN), "--set", "system.k=3"]) == 1
    assert "n = n_coded/k_mod" in capsys.readouterr().err


def test_cli_run_registry_benchmark_and_monitor(capsys, tmp_path):
    options = ["--preset", "smoke", "--output-dir", str(tmp_path), "--model-name", "cli_model"]
    assert main(["run", str(EASY), *options]) == 0
    assert "quality gates: pass" in capsys.readouterr().out
    # The gates of the paper configuration reject a model trained for a few hundred steps.
    assert main(["run", str(MAIN), *options, "--gates", str(CONFIGS / "gates" / "lcae_k8_r12_qam16.yaml")]) == 2
    assert "quality gates: FAIL" in capsys.readouterr().out

    registry = ["registry", "--registry", str(tmp_path / "registry")]
    assert main([*registry, "list"]) == 0
    assert "cli_model v1 candidate" in capsys.readouterr().out
    assert main([*registry, "promote", "cli_model", "1", "--stage", "staging", "--reason", "test"]) == 0
    assert main([*registry, "verify", "cli_model", "1"]) == 0
    assert main([*registry, "show", "cli_model"]) == 0
    assert json.loads(capsys.readouterr().out.split("intact\n", 1)[1])["stage"] == "staging"
    assert main([*registry, "promote", "cli_model", "9"]) == 1

    model = str(run_directory(load_config(EASY, preset="smoke"), tmp_path) / "model")
    assert main(["benchmark", model, "--repeats", "2"]) == 0
    assert "decode_block_us" in capsys.readouterr().out
    assert main(["monitor", model, "--batches", "2", "--batch-size", "300", "--window", "600"]) == 0
    assert "reference 6 dB" in capsys.readouterr().out


def test_cli_agent_runs_a_campaign(capsys, tmp_path):
    assert main(["agent", str(CONFIGS / "agent" / "smoke_campaign.yaml"), "--output-dir", str(tmp_path)]) == 0
    assert "released: smoke_model v1 (staging)" in capsys.readouterr().out


def test_cli_init_study_writes_the_comparison(capsys, tmp_path):
    output = tmp_path / "study.json"
    arguments = ["init-study", str(EASY), "--preset", "smoke", "--seeds", "1", "--epochs", "2", "--output", str(output)]
    assert main(arguments) == 0
    assert "data_dependent" in capsys.readouterr().out
    summary = {row["initialization"]: row for row in json.loads(output.read_text())["summary"]}
    assert set(summary) == {"keras_default", "data_dependent"} and summary["keras_default"]["runs"] == 1
    # The data-dependent scheme makes the QPSK-equivalent layout decodable within 400 steps.
    assert summary["data_dependent"]["healthy"] == 1

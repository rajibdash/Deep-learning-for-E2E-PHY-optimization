import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from e2e_phy.baselines import antipodal_ber
from e2e_phy.channels.awgn import noise_std
from e2e_phy.mlops import FileTracker, InferenceService, LinkMonitor, ModelRegistry, RegistryError, make_server
from e2e_phy.mlops.environment import capture_environment
from e2e_phy.mlops.monitoring import expected_ber_from_curve
from e2e_phy.mlops.serving import MAX_BATCH
from e2e_phy.mlops.tracking import read_metrics
from e2e_phy.models.runtime import AutoencoderRuntime, DenseWeights
from e2e_phy.simulation.metrics import theory_curve


# -------------------------------------------------------------------------------------- tracking
def test_run_records_parameters_metrics_and_artifacts(tmp_path):
    tracker = FileTracker(tmp_path / "tracking")
    source = tmp_path / "report.md"
    source.write_text("hello")
    with tracker.start_run("exp", params={"training": {"epochs": 3}}, tags={"purpose": "test"}) as run:
        run.log_metric("loss", 0.5, step=1)
        run.log_metrics({"loss": 0.25, "ber": float("nan")}, step=2)
        run.log_params({"system": {"k": 8}})
        copied = run.log_artifact(source)
    loaded = tracker.load_run("exp", run.run_id)
    assert loaded["meta"]["status"] == "completed" and loaded["meta"]["tags"] == {"purpose": "test"}
    assert loaded["params"] == {"training.epochs": 3, "system.k": 8}
    assert loaded["metrics"] == {"loss": 0.25, "ber": None}  # last value wins, non-finite is null
    assert [m["step"] for m in read_metrics(run.path / "metrics.jsonl") if m["key"] == "loss"] == [1, 2]
    assert copied.read_text() == "hello"
    assert "python" in loaded["meta"]["environment"] and "packages" in loaded["meta"]["environment"]


def test_failed_run_is_marked_and_runs_are_listed_in_order(tmp_path):
    tracker = FileTracker(tmp_path)
    with pytest.raises(RuntimeError):
        with tracker.start_run("exp") as failed:
            raise RuntimeError("boom")
    completed = tracker.start_run("exp")
    completed.finish()
    statuses = {meta["run_id"]: meta["status"] for meta in tracker.list_runs("exp")}
    assert statuses == {failed.run_id: "failed", completed.run_id: "completed"}
    assert tracker.list_runs("other") == []


@pytest.mark.parametrize("name", ["../escape", "a/b", "", ".hidden", "x..y"])
def test_names_that_could_leave_the_root_are_rejected(tmp_path, name):
    with pytest.raises(ValueError):
        FileTracker(tmp_path).start_run(name)
    with pytest.raises(ValueError):
        ModelRegistry(tmp_path).versions(name)


def test_environment_capture_has_no_identity_fields():
    environment = capture_environment()
    assert environment["packages"]["numpy"]
    assert not {"user", "hostname", "host", "node"} & set(environment)


# -------------------------------------------------------------------------------------- registry
def other_bundle(tmp_path, antipodal_runtime, scale=3.0):
    """A second bundle with different weights and identical behaviour."""
    last = antipodal_runtime.transmitter[-1]
    transmitter = [*antipodal_runtime.transmitter[:-1], DenseWeights(scale * last.kernel, scale * last.bias, "linear")]
    runtime = AutoencoderRuntime(antipodal_runtime.system, transmitter, antipodal_runtime.receiver)
    return runtime.save(tmp_path / f"bundle_{scale}")


def test_register_is_versioned_and_idempotent(tmp_path, bundle_dir, antipodal_runtime):
    registry = ModelRegistry(tmp_path / "registry")
    first = registry.register(bundle_dir, "link", metrics={"ae.ber@8": 2e-4}, config_digest="abc", model_card="# card")
    again = registry.register(bundle_dir, "link", metrics={"ae.ber@8": 2e-4}, config_digest="abc")
    second = registry.register(other_bundle(tmp_path, antipodal_runtime), "link", config_digest="abc")
    assert (first.version, again.version, second.version) == (1, 1, 2)
    assert first.stage == "candidate" and first.parameters == 776 and first.system["k"] == 8
    assert registry.models() == ["link"] and [v.version for v in registry.versions("link")] == [1, 2]
    assert (registry.path(first) / "MODEL_CARD.md").read_text() == "# card"
    assert np.array_equal(registry.load("link", 1).codebook, antipodal_runtime.codebook)
    assert registry.get("link").version == 2 and registry.get("link", 1) == first


def test_promotion_keeps_one_version_per_exclusive_stage(tmp_path, bundle_dir, antipodal_runtime):
    registry = ModelRegistry(tmp_path / "registry")
    registry.register(bundle_dir, "link")
    registry.register(other_bundle(tmp_path, antipodal_runtime), "link")
    registry.transition("link", 1, "production", reason="first release")
    promoted = registry.transition("link", 2, "production", reason="better")
    stages = {v.version: v.stage for v in registry.versions("link")}
    assert stages == {1: "archived", 2: "production"} and promoted.stage == "production"
    assert registry.get("link", stage="production").version == 2
    assert registry.find("link", "staging") is None
    history = registry.get("link", 1).transitions
    assert [t["stage"] for t in history] == ["candidate", "production", "archived"]
    assert history[-1]["reason"] == "superseded by v2"
    with pytest.raises(RegistryError):
        registry.transition("link", 2, "production")  # already there
    with pytest.raises(RegistryError):
        registry.transition("link", 2, "retired")


def test_failed_gates_block_promotion_unless_forced(tmp_path, bundle_dir):
    registry = ModelRegistry(tmp_path / "registry")
    registry.register(bundle_dir, "link", gates_passed=False)
    with pytest.raises(RegistryError, match="quality gates"):
        registry.transition("link", 1, "staging")
    assert registry.transition("link", 1, "staging", force=True).stage == "staging"


def test_tampered_weights_are_detected(tmp_path, bundle_dir):
    registry = ModelRegistry(tmp_path / "registry")
    entry = registry.register(bundle_dir, "link")
    assert registry.verify("link", 1)
    weights = registry.path(entry) / "weights.npz"
    corrupted = bytearray(weights.read_bytes())
    corrupted[len(corrupted) // 2] ^= 0xFF
    weights.write_bytes(bytes(corrupted))
    assert not registry.verify("link", 1)
    with pytest.raises(RegistryError, match="integrity"):
        registry.load("link", 1)
    with pytest.raises(RegistryError, match="integrity"):
        registry.transition("link", 1, "production")


def test_unknown_models_and_versions_raise(tmp_path, bundle_dir):
    registry = ModelRegistry(tmp_path / "registry")
    with pytest.raises(RegistryError):
        registry.get("missing")
    registry.register(bundle_dir, "link")
    with pytest.raises(RegistryError):
        registry.get("link", 7)
    with pytest.raises(RegistryError):
        registry.get("link", stage="production")


# ------------------------------------------------------------------------------------ monitoring
def link(runtime, ebn0_db, count, seed):
    rng = np.random.default_rng(seed)
    sent = rng.integers(0, runtime.system.M, size=count)
    std = np.float32(noise_std(ebn0_db, float(runtime.system.bits_per_channel_use)))
    return sent, runtime.encode(sent) + std * rng.standard_normal((count, runtime.system.real_dims), dtype=np.float32)


def make_monitor(runtime, **options):
    return LinkMonitor(runtime, reference_ebn0_db=6.0, expected_ber=antipodal_ber(6.0), **options)


def test_monitor_is_quiet_at_the_reference_condition(antipodal_runtime):
    monitor = make_monitor(antipodal_runtime)
    for seed in range(5):
        sent, received = link(antipodal_runtime, 6.0, 1000, seed)
        status = monitor.observe(received, sent)
    assert status.healthy and status.pilot_messages == 5000
    assert status.estimated_ebn0_db == pytest.approx(6.0, abs=0.2)
    assert status.ber_ci[0] <= antipodal_ber(6.0) <= status.ber_ci[1]
    json.dumps(status.to_dict())


def test_monitor_alerts_after_an_ebn0_drop_and_recovers(antipodal_runtime):
    monitor = make_monitor(antipodal_runtime, window=2000)
    for seed in range(3):
        monitor.observe(*reversed(link(antipodal_runtime, 6.0, 1000, seed)))
    for seed in range(3, 6):
        sent, received = link(antipodal_runtime, 3.0, 1000, seed)
        status = monitor.observe(received, sent)
    assert set(status.alerts) == {"ber_degraded", "ebn0_drop"}
    assert status.estimated_ebn0_db == pytest.approx(3.0, abs=0.3)
    assert 2000 <= status.messages < 3000  # old batches left the window
    for seed in range(6, 10):
        sent, received = link(antipodal_runtime, 6.0, 1000, seed)
        status = monitor.observe(received, sent)
    assert status.healthy


def test_monitor_needs_enough_data_before_alerting(antipodal_runtime):
    monitor = make_monitor(antipodal_runtime, min_messages=500)
    sent, received = link(antipodal_runtime, 0.0, 100, 0)
    assert monitor.observe(received, sent).healthy  # 100 messages are not enough evidence
    sent, received = link(antipodal_runtime, 0.0, 900, 1)
    assert not monitor.observe(received, sent).healthy


def test_monitor_without_pilots_estimates_from_decisions(antipodal_runtime):
    monitor = make_monitor(antipodal_runtime)
    _, received = link(antipodal_runtime, 9.0, 4000, 0)
    status = monitor.observe(received)
    assert status.ber is None and status.pilot_messages == 0
    assert status.estimated_ebn0_db == pytest.approx(9.0, abs=0.3)  # few decision errors at 9 dB
    _, received = link(antipodal_runtime, 0.0, 4000, 1)
    monitor.reset()
    status = monitor.observe(received)
    assert status.estimated_ebn0_db > 0.3  # decision errors make the estimate optimistic
    assert status.alerts == ("ebn0_drop",)


def test_monitor_configuration_is_validated(antipodal_runtime):
    with pytest.raises(ValueError):
        make_monitor(antipodal_runtime, ber_factor=1.0)
    with pytest.raises(ValueError):
        make_monitor(antipodal_runtime).observe(np.zeros((3, 8), dtype=np.float32), np.zeros(2, dtype=int))
    curve = theory_curve("ae", "ae", [5.0, 6.0], [6e-3, 2.4e-3])
    assert expected_ber_from_curve(curve, 6.0) == 2.4e-3
    with pytest.raises(ValueError):
        expected_ber_from_curve(curve, 7.0)


# --------------------------------------------------------------------------------------- serving
def call(service, method, path, document=None):
    body = json.dumps(document).encode() if document is not None else None
    status, content_type, payload = service.handle(method, path, body)
    return status, (json.loads(payload) if content_type == "application/json" else payload.decode())


@pytest.fixture()
def service(antipodal_runtime):
    return InferenceService(antipodal_runtime, {"name": "link", "version": 1})


def test_encode_and_decode_round_trip(service, antipodal_runtime):
    status, encoded = call(service, "POST", "/v1/encode", {"messages": [0, 5, 255]})
    assert status == 200 and np.allclose(encoded["symbols"], antipodal_runtime.codebook[[0, 5, 255]])
    status, from_bits = call(service, "POST", "/v1/encode", {"bits": [[0, 0, 0, 0, 0, 1, 0, 1]]})
    assert status == 200 and from_bits["symbols"][0] == encoded["symbols"][1]
    status, decoded = call(service, "POST", "/v1/decode", {"received": encoded["symbols"], "soft": True})
    assert status == 200 and decoded["messages"] == [0, 5, 255]
    assert decoded["bits"][1] == [0, 0, 0, 0, 0, 1, 0, 1]
    assert np.array_equal(np.array(decoded["probabilities"]) >= 0.5, np.array(decoded["bits"], dtype=bool))


def test_transmit_is_reproducible_with_a_seed(service):
    request = {"messages": list(range(256)) * 4, "ebn0_db": 2.0, "seed": 7}
    status, first = call(service, "POST", "/v1/transmit", request)
    assert status == 200 and first == call(service, "POST", "/v1/transmit", request)[1]
    assert first["bit_errors"] > 0 and first["ber"] == first["bit_errors"] / (1024 * 8)
    assert call(service, "POST", "/v1/transmit", {**request, "ebn0_db": 30.0})[1]["bit_errors"] == 0


def test_model_and_health_endpoints(service):
    assert call(service, "GET", "/healthz")[1]["status"] == "ok"
    status, model = call(service, "GET", "/v1/model/")
    assert status == 200 and model["parameters"] == 776 and model["M"] == 256 and model["info"]["version"] == 1


@pytest.mark.parametrize(
    ("method", "path", "document", "status"),
    [
        ("POST", "/v1/encode", {"messages": [256]}, 400),
        ("POST", "/v1/encode", {"messages": [1.5]}, 400),
        ("POST", "/v1/encode", {"messages": []}, 400),
        ("POST", "/v1/encode", {"messages": [1], "bits": [[0] * 8]}, 400),
        ("POST", "/v1/encode", {"bits": [[0, 1, 2, 0, 0, 0, 0, 0]]}, 400),
        ("POST", "/v1/encode", {"messages": [0] * (MAX_BATCH + 1)}, 413),
        ("POST", "/v1/decode", {"received": [[0.0] * 7]}, 400),
        ("POST", "/v1/decode", {"received": [[0.0] * 8, [0.0] * 7]}, 400),
        ("POST", "/v1/decode", {"received": [[0.0] * 8], "soft": "yes"}, 400),
        ("POST", "/v1/transmit", {"messages": [1], "ebn0_db": "high"}, 400),
        ("POST", "/v1/transmit", {"messages": [1], "ebn0_db": 5, "seed": -1}, 400),
        ("POST", "/v1/decode", [1, 2], 400),
        ("GET", "/v1/encode", None, 405),
        ("POST", "/healthz", {}, 405),
        ("GET", "/v2/unknown", None, 404),
    ],
)
def test_invalid_requests_get_a_client_error(service, method, path, document, status):
    code, payload = call(service, method, path, document)
    assert code == status and "error" in payload


def test_malformed_json_and_metrics(service):
    assert service.handle("POST", "/v1/encode", b"{not json")[0] == 400
    call(service, "GET", "/healthz")
    status, text = call(service, "GET", "/metrics")
    assert status == 200
    assert 'e2e_phy_requests_total{route="/healthz",status="200"} 1' in text
    assert 'e2e_phy_requests_total{route="/v1/encode",status="400"} 1' in text


def test_http_server_round_trip(antipodal_runtime):
    server = make_server(antipodal_runtime, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/healthz", timeout=5) as response:
            assert json.load(response)["status"] == "ok"
        request = urllib.request.Request(
            f"{base}/v1/encode",
            data=json.dumps({"messages": [3]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            assert np.allclose(json.load(response)["symbols"][0], antipodal_runtime.codebook[3])
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(f"{base}/nothing", timeout=5)
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

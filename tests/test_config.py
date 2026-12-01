from fractions import Fraction

import pytest

from e2e_phy.config import (
    ConfigError,
    ConventionalConfig,
    ExperimentConfig,
    SystemConfig,
    build_config,
    load_config,
    save_config,
)
from helpers import CONFIGS

EXPERIMENT_FILES = sorted((CONFIGS / "experiments").glob("*.yaml"))


@pytest.mark.parametrize(
    ("k", "order", "n_coded", "n"),
    [(4, 4, 8, 4), (6, 4, 12, 6), (8, 4, 16, 8), (8, 16, 16, 4), (12, 16, 24, 6)],
)
def test_derived_parameters_match_table_iii(k, order, n_coded, n):
    system = SystemConfig(k=k, code_rate="1/2", modulation_order=order)
    assert (system.M, system.n_coded, system.n, system.real_dims) == (2**k, n_coded, n, 2 * n)
    assert system.bits_per_channel_use == Fraction(k, n) == system.code_rate * system.k_mod


@pytest.mark.parametrize(("k", "rate", "n"), [(1, "1/2", 2), (8, "1/2", 16), (8, "1/4", 32), (4, "1/3", 12)])
def test_bpsk_equivalent_uses_k_over_r_channel_uses(k, rate, n):
    assert SystemConfig(model_type="baseline", k=k, code_rate=rate, modulation_order=2).n == n


@pytest.mark.parametrize(
    "fields",
    [
        {"k": 3, "code_rate": "1/2", "modulation_order": 16},  # n = 6 / 4 is not an integer
        {"k": 8, "code_rate": "3/8"},  # n_coded = 64 / 3 is not an integer
        {"modulation_order": 12},
        {"code_rate": "3/2"},
        {"code_rate": "half"},
        {"k": 0},
        {"k": 17},
        {"model_type": "transformer"},
        {"normalization": "peak"},
    ],
)
def test_inconsistent_system_is_rejected(fields):
    with pytest.raises(ConfigError):
        SystemConfig(**fields)


def test_unknown_keys_are_rejected_with_the_section_name():
    with pytest.raises(ConfigError, match="training"):
        ExperimentConfig.from_dict({"training": {"epoch": 3}})
    with pytest.raises(ConfigError, match="experiment"):
        ExperimentConfig.from_dict({"trainig": {}})


def test_preset_and_overrides_compose_in_order():
    base = {"name": "x", "training": {"epochs": 100, "learning_rate": 0.002}}
    config = build_config(
        base, preset="smoke", overrides=["training.epochs=7", "system.k=4", "system.modulation_order=4"]
    )
    assert config.training.epochs == 7  # the override wins over the preset
    assert config.training.num_messages == 50_000  # from the preset
    assert config.training.learning_rate == 0.002  # untouched base value
    assert config.system.n == 4
    with pytest.raises(ConfigError):
        build_config(base, overrides=["training.epochs"])
    with pytest.raises(ConfigError):
        build_config(base, preset="huge")


def test_digest_is_stable_and_content_sensitive():
    first, second = build_config({"name": "a"}), build_config({"name": "a"})
    assert first.digest() == second.digest()
    assert first.digest() != first.with_overrides({"training": {"seed": 1}}).digest()


def test_saved_configuration_reloads_identically(tmp_path):
    config = build_config(
        {"name": "roundtrip", "system": {"k": 8, "code_rate": "1/4", "modulation_order": 2, "model_type": "baseline"}},
        overrides={"conventional": {"generators": [133, 171, 165, 117]}},
    )
    assert config.conventional.generators == (0o133, 0o171, 0o165, 0o117)
    reloaded = load_config(save_config(config, tmp_path / "config.yaml"))
    assert reloaded == config
    assert reloaded.digest() == config.digest()


def test_generators_must_match_the_code_rate():
    conventional = ConventionalConfig(generators=("0o133", "0o171"))
    assert conventional.generators_for(Fraction(1, 2)) == (0o133, 0o171)
    with pytest.raises(ConfigError):
        conventional.generators_for(Fraction(1, 3))
    with pytest.raises(ConfigError):
        ConventionalConfig(generators=[189])  # 9 is not an octal digit
    with pytest.raises(ConfigError):
        ConventionalConfig(constraint_length=5).generators_for(Fraction(1, 2))


def test_evaluation_limits_are_validated():
    with pytest.raises(ConfigError):
        build_config({"evaluation": {"num_messages": 1000, "max_messages": 10}})
    with pytest.raises(ConfigError):
        build_config({"evaluation": {"ebn0_db": [1, 1]}})
    with pytest.raises(ConfigError):
        build_config({"conventional": {"decisions": ["hard", "medium"]}})


@pytest.mark.parametrize("path", EXPERIMENT_FILES, ids=lambda p: p.stem)
def test_every_experiment_file_is_valid(path):
    config = load_config(path)
    assert config.name == path.stem
    assert config.system.model_type == ("low_complexity" if path.stem.startswith("lcae") else "baseline")
    assert config.conventional.generators_for(config.system.code_rate)
    assert load_config(path, preset="smoke").training.epochs == 4


def test_experiment_files_cover_the_paper():
    names = {path.stem for path in EXPERIMENT_FILES}
    table_iii = {"lcae_k4_r12_qpsk", "lcae_k6_r12_qpsk", "lcae_k8_r12_qpsk", "lcae_k8_r12_qam16", "lcae_k12_r12_qam16"}
    figures_3_and_4 = {f"ae_m{m}_r1{d}_bpsk" for m in (2, 4, 16, 256) for d in (2, 4)}
    assert table_iii | figures_3_and_4 <= names

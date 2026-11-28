"""Tests of the configuration system (EXECUTION_PLAN step 0.3).

Most tests write a tiny configuration folder (one deep model ``net``, one classical model
``lin`` and one experiment ``exp``) to a temporary directory; one test builds every model
of the repository's real ``configs/experiments/main.yaml``.
"""

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from trajair_forecasting.config import (
    ConfigError,
    RunConfig,
    config_hash,
    from_yaml,
    load_experiment_config,
    load_run_config,
    to_yaml,
)

REPO_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
"""The repository's real configuration folder."""

BASE_DATA: dict[str, Any] = {
    "weeks": ["7days1", "7days2"],
    "obs_len": 11,
    "pred_horizon": 120,
    "pred_step": 10,
    "train_skip": 5,
    "eval_skip": 1,
    "val_fraction": 0.15,
    "split_seed": 0,
    "features": ["dpos", "pos", "wind"],
    "ground_filter": None,
    "traffic_radius_km": None,
    "neighbor_features": False,
}
"""Valid ``data.yaml`` content of the fake configuration folder."""

BASE_TRAIN: dict[str, Any] = {
    "optimizer": "adamw",
    "lr": 1.0e-3,
    "weight_decay": 1.0e-4,
    "batch_size": 256,
    "max_epochs": 200,
    "patience": 15,
    "grad_clip": 1.0,
    "scheduler": {"warmup_epochs": 3, "plateau_factor": 0.5, "plateau_patience": 5},
}
"""Valid ``train`` section of the fake deep model."""

BASE_MODELS: dict[str, dict[str, Any]] = {
    "net": {"family": "deep", "params": {"hidden_size": 32, "dropout": 0.1}, "train": BASE_TRAIN},
    "lin": {"family": "classical", "params": {"alpha": 1.0}},
}
"""Valid model files of the fake configuration folder."""

BASE_EXPERIMENT: dict[str, Any] = {
    "name": "exp",
    "models": ["net", "lin"],
    "seeds": [1, 2],
    "test_unlocked": False,
    "overrides": {},
}
"""Valid experiment file of the fake configuration folder."""


def write_yaml(path: Path, content: Any) -> None:
    """Write a value as a YAML file, creating the parent folders.

    Args:
        path: Destination file.
        content: Value to serialise.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(content, sort_keys=False))


def write_configs(
    root: Path,
    data: dict[str, Any] | None = None,
    models: dict[str, Any] | None = None,
    experiment: dict[str, Any] | None = None,
) -> Path:
    """Write a fake configuration folder, using the base content for any layer not given.

    Args:
        root: Folder that receives ``data.yaml``, ``models/`` and ``experiments/``.
        data: Content of ``data.yaml``.
        models: Content of each model file, by model name.
        experiment: Content of the experiment file (named after its ``name`` key).

    Returns:
        The configuration folder.
    """
    data = copy.deepcopy(BASE_DATA) if data is None else data
    models = copy.deepcopy(BASE_MODELS) if models is None else models
    experiment = copy.deepcopy(BASE_EXPERIMENT) if experiment is None else experiment
    write_yaml(root / "data.yaml", data)
    for name, content in models.items():
        write_yaml(root / "models" / f"{name}.yaml", content)
    write_yaml(root / "experiments" / f"{experiment['name']}.yaml", experiment)
    return root


def with_overrides(overrides: dict[str, Any], **changes: Any) -> dict[str, Any]:
    """Return a copy of the base experiment with the given overrides and field changes.

    Args:
        overrides: Value of the experiment's ``overrides`` key.
        **changes: Other experiment keys to replace.

    Returns:
        The experiment file content.
    """
    experiment = copy.deepcopy(BASE_EXPERIMENT)
    experiment.update(overrides=overrides, **changes)
    return experiment


def load(config_dir: Path, model: str = "net", seed: int = 1) -> RunConfig:
    """Load a run configuration of the fake experiment.

    Args:
        config_dir: Fake configuration folder.
        model: Model name.
        seed: Seed of the run.

    Returns:
        The run configuration.
    """
    return load_run_config("exp", model, seed, config_dir)


def test_every_model_of_main_builds_and_round_trips() -> None:
    """Every model of the real ``main.yaml`` builds a RunConfig that survives YAML."""
    experiment = load_experiment_config("main", REPO_CONFIG_DIR)

    for model in experiment.models:
        config = load_run_config("main", model, experiment.seeds[0], REPO_CONFIG_DIR)
        restored = from_yaml(to_yaml(config))

        assert restored == config
        assert config_hash(restored) == config_hash(config)
        assert (config.train is None) == (config.model.family != "deep")


def test_merge_order_later_layer_wins(tmp_path: Path) -> None:
    """data.yaml < model file < experiment overrides, key by key."""
    models = copy.deepcopy(BASE_MODELS)
    models["net"]["data"] = {"obs_len": 30, "train_skip": 3}
    experiment = with_overrides({"data.obs_len": 60, "train.lr": 5.0e-4})
    config = load(write_configs(tmp_path, models=models, experiment=experiment))

    assert config.data.obs_len == 60  # experiment beats model file
    assert config.data.train_skip == 3  # model file beats data.yaml
    assert config.data.eval_skip == 1  # data.yaml value kept
    assert config.train is not None
    assert config.train.lr == 5.0e-4  # experiment beats model file
    assert config.train.batch_size == 256  # model file value kept


def test_dotted_and_nested_overrides_are_equivalent(tmp_path: Path) -> None:
    """``data.features: [...]`` and ``data: {features: [...]}`` give the same run."""
    dotted = load(
        write_configs(
            tmp_path / "dotted",
            experiment=with_overrides({"data.features": ["dpos", "pos"]}),
        )
    )
    nested = load(
        write_configs(
            tmp_path / "nested",
            experiment=with_overrides({"data": {"features": ["dpos", "pos"]}}),
        )
    )

    assert dotted.data.features == nested.data.features == ["dpos", "pos"]
    assert config_hash(dotted) == config_hash(nested)


def test_nested_override_keeps_sibling_keys(tmp_path: Path) -> None:
    """Overriding one param keeps the model file's other params."""
    experiment = with_overrides({"model": {"params": {"hidden_size": 64}}})
    config = load(write_configs(tmp_path, experiment=experiment))

    assert config.model.params == {"hidden_size": 64, "dropout": 0.1}


def test_hash_is_stable_and_independent_of_the_seed(tmp_path: Path) -> None:
    """Loading twice gives the same hash, and the seed does not enter it."""
    config_dir = write_configs(tmp_path)
    first, again, other_seed = (
        load(config_dir, seed=1),
        load(config_dir, seed=1),
        load(config_dir, seed=2),
    )

    assert config_hash(first) == config_hash(again) == config_hash(other_seed)
    assert len(config_hash(first)) == 64
    assert other_seed.seed == 2


def test_hash_ignores_experiment_bookkeeping(tmp_path: Path) -> None:
    """Unlocking the test set or changing the model / seed lists keeps the hash."""
    base = load(write_configs(tmp_path / "base"))
    changed = load(
        write_configs(
            tmp_path / "changed",
            models={**copy.deepcopy(BASE_MODELS), "extra": {"family": "physics", "params": {}}},
            experiment=with_overrides(
                {}, test_unlocked=True, models=["net", "lin", "extra"], seeds=[7]
            ),
        )
    )

    assert config_hash(changed) == config_hash(base)


@pytest.mark.parametrize(
    "overrides",
    [
        {"data.obs_len": 30},
        {"data.features": ["dpos", "pos"]},
        {"model.params.hidden_size": 64},
        {"train.lr": 5.0e-4},
        {"train.scheduler.plateau_patience": 3},
    ],
)
def test_hash_changes_with_any_hashed_value(tmp_path: Path, overrides: dict[str, Any]) -> None:
    """Any change of a data, model or train value changes the hash."""
    base = load(write_configs(tmp_path / "base"))
    changed = load(write_configs(tmp_path / "changed", experiment=with_overrides(overrides)))

    assert config_hash(changed) != config_hash(base)


def test_hash_ignores_yaml_key_order_and_number_spelling(tmp_path: Path) -> None:
    """Reordered keys and ``lr: 1`` vs ``lr: 1.0`` give the same configuration and hash."""
    base_models = copy.deepcopy(BASE_MODELS)
    base_models["net"]["train"]["lr"] = 1.0
    base = load(write_configs(tmp_path / "base", models=base_models))

    reordered_models = copy.deepcopy(base_models)
    reordered_models["net"]["train"]["lr"] = 1
    reordered = load(
        write_configs(
            tmp_path / "reordered",
            data=dict(reversed(list(BASE_DATA.items()))),
            models=reordered_models,
        )
    )

    assert reordered == base
    assert config_hash(reordered) == config_hash(base)


@pytest.mark.parametrize(
    ("layer", "change"),
    [
        ("data", lambda d, m, e: d.update(obs_lenght=11)),
        ("model file", lambda d, m, e: m["net"].update(parmas={})),
        ("train", lambda d, m, e: m["net"]["train"].update(learning_rate=0.1)),
        ("scheduler", lambda d, m, e: m["net"]["train"]["scheduler"].update(factor=0.5)),
        ("experiment", lambda d, m, e: e.update(seed=1)),
        ("data override", lambda d, m, e: e.update(overrides={"data.obs_lenght": 30})),
        ("params override", lambda d, m, e: e.update(overrides={"model.params.hiden_size": 8})),
        ("section override", lambda d, m, e: e.update(overrides={"trian.lr": 0.1})),
    ],
)
def test_unknown_key_raises(tmp_path: Path, layer: str, change: Any) -> None:
    """A misspelt key in any layer, including overrides, raises a ConfigError."""
    data, models, experiment = (
        copy.deepcopy(BASE_DATA),
        copy.deepcopy(BASE_MODELS),
        copy.deepcopy(BASE_EXPERIMENT),
    )
    change(data, models, experiment)
    config_dir = write_configs(tmp_path, data=data, models=models, experiment=experiment)

    with pytest.raises(ConfigError, match="unknown key"):
        load(config_dir)


def test_missing_key_raises(tmp_path: Path) -> None:
    """A key removed from a layer raises instead of silently taking a default."""
    data = copy.deepcopy(BASE_DATA)
    del data["eval_skip"]

    with pytest.raises(ConfigError, match=r"missing key.*eval_skip"):
        load(write_configs(tmp_path, data=data))


@pytest.mark.parametrize(
    ("key", "value"),
    [("obs_len", "11"), ("obs_len", 11.0), ("neighbor_features", 1), ("val_fraction", None)],
)
def test_wrong_type_raises(tmp_path: Path, key: str, value: Any) -> None:
    """Values of the wrong type are rejected, not converted."""
    data = copy.deepcopy(BASE_DATA)
    data[key] = value

    with pytest.raises(ConfigError, match=f"data.{key}"):
        load(write_configs(tmp_path, data=data))


def test_number_written_without_decimal_point_gets_a_hint(tmp_path: Path) -> None:
    """``1e-4`` is read as text by YAML; the error explains how to write it."""
    config_dir = write_configs(tmp_path)
    model_file = config_dir / "models" / "net.yaml"
    model_file.write_text(model_file.read_text().replace("0.0001", "1e-4"))

    with pytest.raises(ConfigError, match="decimal point"):
        load(config_dir)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("weeks", ["7days5"]),
        ("weeks", ["7days1", "7days1"]),
        ("features", ["speed"]),
        ("val_fraction", 1.5),
        ("pred_horizon", 125),
        ("train_skip", 0),
    ],
)
def test_invalid_data_values_raise(tmp_path: Path, key: str, value: Any) -> None:
    """Values outside the protocol's constraints raise."""
    data = copy.deepcopy(BASE_DATA)
    data[key] = value

    with pytest.raises(ConfigError, match=key):
        load(write_configs(tmp_path, data=data))


def test_deep_model_without_train_section_raises(tmp_path: Path) -> None:
    """A deep model needs a train section."""
    models = copy.deepcopy(BASE_MODELS)
    del models["net"]["train"]

    with pytest.raises(ConfigError, match="train section"):
        load(write_configs(tmp_path, models=models))


def test_classical_model_with_train_section_raises(tmp_path: Path) -> None:
    """Physics and classical models must not have a train section."""
    models = copy.deepcopy(BASE_MODELS)
    models["lin"]["train"] = copy.deepcopy(BASE_TRAIN)

    with pytest.raises(ConfigError, match="train section"):
        load(write_configs(tmp_path, models=models), model="lin")


def test_train_override_on_model_without_train_raises(tmp_path: Path) -> None:
    """An experiment cannot override training settings of a classical model."""
    config_dir = write_configs(tmp_path, experiment=with_overrides({"train.lr": 0.1}))

    assert load(config_dir, model="net").train is not None
    with pytest.raises(ConfigError, match="no train section"):
        load(config_dir, model="lin")


def test_model_not_in_experiment_raises(tmp_path: Path) -> None:
    """Only the experiment's models can be loaded."""
    config_dir = write_configs(tmp_path, experiment=with_overrides({}, models=["net"]))

    with pytest.raises(ConfigError, match="not listed"):
        load(config_dir, model="lin")


def test_experiment_name_must_match_file_name(tmp_path: Path) -> None:
    """A copied experiment file that keeps the old name is rejected."""
    config_dir = write_configs(tmp_path)
    write_yaml(config_dir / "experiments" / "copy.yaml", with_overrides({}))

    with pytest.raises(ConfigError, match="does not match"):
        load_experiment_config("copy", config_dir)


def test_missing_file_raises(tmp_path: Path) -> None:
    """A missing model file is reported with its path."""
    config_dir = write_configs(tmp_path, models={"net": copy.deepcopy(BASE_MODELS["net"])})

    with pytest.raises(ConfigError, match="not found"):
        load(config_dir, model="lin")

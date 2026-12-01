"""Typed run configuration built from three YAML layers (EXECUTION_PLAN §4.2, step 0.3).

A run is configured by merging, in this order (later wins):

1. ``configs/data.yaml``: the data protocol shared by every model;
2. ``configs/models/<model>.yaml``: the model family, its hyperparameters (``params``)
   and, for networks, the training settings (``train``); it may also override ``data`` keys;
3. ``configs/experiments/<experiment>.yaml``: which models and seeds to run, the test
   lock, and ``overrides`` of ``data``, ``model`` or ``train`` keys (dotted keys such as
   ``data.features`` or nested mappings).

The merged result is a frozen :class:`RunConfig`. Every key is checked: unknown keys,
missing keys and values of the wrong type raise :class:`ConfigError`, and an override may
only replace a key that already exists, so typos are caught before anything runs.

:func:`config_hash` identifies "the same configuration" for the checkpointer. It hashes
what determines the trained model (the ``data``, ``model`` and ``train`` sections) and
leaves out the seed and the experiment bookkeeping (model list, seeds, test lock), so that
unlocking the test set or adding a model to an experiment never invalidates existing runs.

Fields added after the main runs (the noise-augmentation settings of :class:`TrainConfig`)
have defaults: they may be absent from YAML files and saved run configurations, and they
only enter the hash when they differ from their default (:data:`HASH_OMITTED_DEFAULTS`), so
the hashes of existing runs do not change.
"""

import copy
import hashlib
import types
from collections.abc import Mapping
from dataclasses import MISSING, asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

import yaml

from trajair_forecasting.data.download import WEEKS

DEFAULT_CONFIG_DIR = Path("configs")
"""Configuration folder used by the command line, relative to the working directory."""

FAMILIES: tuple[str, ...] = ("physics", "classical", "deep")
"""Model families; only ``deep`` models have a ``train`` section."""

FEATURE_GROUPS: tuple[str, ...] = ("dpos", "pos", "wind")
"""Input feature groups: displacement (dx, dy, dz), position (x, y, z), wind (along, across)."""

OPTIMIZERS: tuple[str, ...] = ("adamw",)
"""Supported optimizers."""

GROUND_RULES: tuple[str, ...] = ("whole_window",)
"""Ground-filter rules: ``whole_window`` drops a window whose every point is on the ground."""

MODEL_FILE_KEYS: tuple[str, ...] = ("family", "params", "train", "data")
"""Top-level keys allowed in ``configs/models/<model>.yaml``."""

HASHED_SECTIONS: tuple[str, ...] = ("data", "model", "train")
"""Sections of a :class:`RunConfig` covered by :func:`config_hash`."""

HASH_OMITTED_DEFAULTS: dict[str, dict[str, Any]] = {
    "train": {"noise_xy_km": 0.0, "noise_z_km": 0.0},
}
"""Section -> fields left out of :func:`config_hash` while they keep these default values."""


class ConfigError(ValueError):
    """Raised when a configuration file is missing, malformed or inconsistent."""


@dataclass(frozen=True)
class DataConfig:
    """Data protocol shared by every model (``configs/data.yaml``).

    Attributes:
        weeks: Weeks used for training and evaluation, a subset of the downloadable weeks.
        obs_len: Number of observed input steps (seconds), 11 in the main protocol.
        pred_horizon: How far ahead the last target point is, in seconds.
        pred_step: Seconds between two target points (12 points for 120 / 10).
        train_skip: Seconds between two consecutive training windows.
        eval_skip: Seconds between two consecutive validation or test windows.
        val_fraction: Share of the scenes of each week's train folder used for validation.
        split_seed: Seed of the random scene draw for the validation split.
        features: Input feature groups, a subset of ``FEATURE_GROUPS``.
        ground_filter: Rule that removes ground windows (D-ground): ``rule`` and
            ``max_speed_mps``; ``None`` for no filter.
        traffic_radius_km: Radius defining "with traffic" (D-traffic), ``None`` if undecided.
        neighbor_features: Whether to add the nearest-aircraft features (8 -> 13 per step).
    """

    weeks: list[str]
    obs_len: int
    pred_horizon: int
    pred_step: int
    train_skip: int
    eval_skip: int
    val_fraction: float
    split_seed: int
    features: list[str]
    ground_filter: dict[str, Any] | None
    traffic_radius_km: float | None
    neighbor_features: bool

    def __post_init__(self) -> None:
        """Check the values against the protocol's constraints.

        Raises:
            ConfigError: If a week or feature group is unknown or repeated, a length or
                skip is not positive, the horizon is not a multiple of the step, or the
                validation fraction or traffic radius is out of range.
        """
        _check_subset("weeks", self.weeks, WEEKS)
        _check_subset("features", self.features, FEATURE_GROUPS)
        for name in ("obs_len", "pred_horizon", "pred_step", "train_skip", "eval_skip"):
            if getattr(self, name) < 1:
                raise ConfigError(f"{name} must be at least 1, got {getattr(self, name)}")
        if self.pred_horizon % self.pred_step:
            raise ConfigError(
                f"pred_horizon ({self.pred_horizon}) must be a multiple of "
                f"pred_step ({self.pred_step})"
            )
        if not 0 < self.val_fraction < 1:
            raise ConfigError(f"val_fraction must be in (0, 1), got {self.val_fraction}")
        if self.traffic_radius_km is not None and self.traffic_radius_km <= 0:
            raise ConfigError(f"traffic_radius_km must be positive, got {self.traffic_radius_km}")
        if self.ground_filter is not None:
            _check_ground_filter(self.ground_filter)


@dataclass(frozen=True)
class ModelConfig:
    """Identity and hyperparameters of one model (``configs/models/<model>.yaml``).

    Attributes:
        name: Model name, equal to the YAML file name (for example ``"gru"``).
        family: One of ``FAMILIES``; decides whether a ``train`` section is required.
        params: Model-specific hyperparameters, interpreted by the model's own code.
    """

    name: str
    family: str
    params: dict[str, Any]

    def __post_init__(self) -> None:
        """Check the family.

        Raises:
            ConfigError: If the family is not one of ``FAMILIES``.
        """
        if self.family not in FAMILIES:
            raise ConfigError(f"family must be one of {list(FAMILIES)}, got '{self.family}'")


@dataclass(frozen=True)
class SchedulerConfig:
    """Learning-rate schedule: linear warmup, then reduce on a validation-ADE plateau.

    Attributes:
        warmup_epochs: Number of epochs of linear warmup from a small learning rate.
        plateau_factor: Factor applied to the learning rate on a plateau.
        plateau_patience: Epochs without improvement before the learning rate is reduced.
    """

    warmup_epochs: int
    plateau_factor: float
    plateau_patience: int

    def __post_init__(self) -> None:
        """Check the ranges.

        Raises:
            ConfigError: If a value is out of range.
        """
        if self.warmup_epochs < 0:
            raise ConfigError(f"warmup_epochs must be >= 0, got {self.warmup_epochs}")
        if not 0 < self.plateau_factor < 1:
            raise ConfigError(f"plateau_factor must be in (0, 1), got {self.plateau_factor}")
        if self.plateau_patience < 1:
            raise ConfigError(f"plateau_patience must be at least 1, got {self.plateau_patience}")


@dataclass(frozen=True)
class TrainConfig:
    """Training settings of a network (the ``train`` section of a deep model's YAML).

    Attributes:
        optimizer: Optimizer name, one of ``OPTIMIZERS``.
        lr: Peak learning rate.
        weight_decay: Decoupled weight decay of the optimizer.
        batch_size: Number of windows per batch.
        max_epochs: Hard limit on the number of epochs.
        patience: Early-stopping patience on validation ADE, in epochs.
        grad_clip: Maximum gradient norm.
        scheduler: Learning-rate schedule.
        noise_xy_km: Standard deviation (km) of the Gaussian noise added to each horizontal
            coordinate of the observed positions during training (noise ablation); 0 = off.
        noise_z_km: Same for the vertical coordinate; 0 = off.
    """

    optimizer: str
    lr: float
    weight_decay: float
    batch_size: int
    max_epochs: int
    patience: int
    grad_clip: float
    scheduler: SchedulerConfig
    noise_xy_km: float = 0.0
    noise_z_km: float = 0.0

    def __post_init__(self) -> None:
        """Check the values.

        Raises:
            ConfigError: If the optimizer is unknown or a value is out of range.
        """
        if self.optimizer not in OPTIMIZERS:
            raise ConfigError(
                f"optimizer must be one of {list(OPTIMIZERS)}, got '{self.optimizer}'"
            )
        if self.lr <= 0 or self.grad_clip <= 0:
            raise ConfigError("lr and grad_clip must be positive")
        if self.weight_decay < 0:
            raise ConfigError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if self.noise_xy_km < 0 or self.noise_z_km < 0:
            raise ConfigError("noise_xy_km and noise_z_km must be >= 0")
        for name in ("batch_size", "max_epochs", "patience"):
            if getattr(self, name) < 1:
                raise ConfigError(f"{name} must be at least 1, got {getattr(self, name)}")


@dataclass(frozen=True)
class ExperimentConfig:
    """What to run (``configs/experiments/<experiment>.yaml``).

    Attributes:
        name: Experiment name, equal to the YAML file name (for example ``"main"``).
        models: Models of the experiment; each needs ``configs/models/<model>.yaml``.
        seeds: Seeds for the networks (deterministic models only run the first seed).
        test_unlocked: Whether test evaluation is allowed (a human decision, §4.6).
        overrides: Replacements of ``data``, ``model`` or ``train`` keys for this experiment.
    """

    name: str
    models: list[str]
    seeds: list[int]
    test_unlocked: bool
    overrides: dict[str, Any]

    def __post_init__(self) -> None:
        """Check that the model and seed lists are non-empty and have no duplicates.

        Raises:
            ConfigError: If a list is empty or has a repeated entry.
        """
        for name in ("models", "seeds"):
            values = getattr(self, name)
            if not values or len(set(values)) != len(values):
                raise ConfigError(f"{name} must be a non-empty list without duplicates")


@dataclass(frozen=True)
class RunConfig:
    """Fully resolved configuration of one run, written to the run's ``config.yaml``.

    Attributes:
        experiment: The experiment the run belongs to.
        model: The model's identity and hyperparameters.
        seed: Random seed of the run.
        data: The data protocol, after model and experiment overrides.
        train: Training settings for networks; ``None`` for physics and classical models.
    """

    experiment: ExperimentConfig
    model: ModelConfig
    seed: int
    data: DataConfig
    train: TrainConfig | None

    def __post_init__(self) -> None:
        """Check that exactly the deep models have training settings.

        Raises:
            ConfigError: If a deep model has no ``train`` section or another family has one.
        """
        if (self.model.family == "deep") != (self.train is not None):
            raise ConfigError(
                f"model '{self.model.name}' ({self.model.family}): a train section is "
                "required for deep models and not allowed for the others"
            )


def load_experiment_config(
    experiment: str, config_dir: Path = DEFAULT_CONFIG_DIR
) -> ExperimentConfig:
    """Load and validate ``<config_dir>/experiments/<experiment>.yaml``.

    Args:
        experiment: Experiment name.
        config_dir: Configuration folder.

    Returns:
        The validated experiment configuration.

    Raises:
        ConfigError: If the file is missing or invalid, or its ``name`` differs from the
            file name.
    """
    path = config_dir / "experiments" / f"{experiment}.yaml"
    config = _with_context(str(path), _build, ExperimentConfig, _read_yaml(path), "")
    if config.name != experiment:
        raise ConfigError(f"{path}: name '{config.name}' does not match the file name")
    return config


def load_data_config(config_dir: Path = DEFAULT_CONFIG_DIR) -> DataConfig:
    """Load and validate ``<config_dir>/data.yaml`` alone (the base data protocol).

    Args:
        config_dir: Configuration folder.

    Returns:
        The validated data configuration, without model or experiment overrides.

    Raises:
        ConfigError: If the file is missing or invalid.
    """
    path = config_dir / "data.yaml"
    return _with_context(str(path), _build, DataConfig, _read_yaml(path), "")


def load_run_config(
    experiment: str, model: str, seed: int, config_dir: Path = DEFAULT_CONFIG_DIR
) -> RunConfig:
    """Build the configuration of one run by merging the three YAML layers.

    Args:
        experiment: Experiment name (``configs/experiments/<experiment>.yaml``).
        model: Model name (``configs/models/<model>.yaml``); must be listed in the experiment.
        seed: Random seed of the run.
        config_dir: Configuration folder.

    Returns:
        The validated, frozen run configuration.

    Raises:
        ConfigError: If a file is missing or invalid, the model is not part of the
            experiment, an override targets an unknown key, or a value is invalid.
    """
    exp = load_experiment_config(experiment, config_dir)
    if model not in exp.models:
        raise ConfigError(f"model '{model}' is not listed in experiment '{experiment}'")

    model_path = config_dir / "models" / f"{model}.yaml"
    model_file = _read_yaml(model_path)
    unknown = sorted(set(model_file) - set(MODEL_FILE_KEYS))
    if unknown:
        raise ConfigError(
            f"{model_path}: unknown key(s) {unknown}; allowed: {list(MODEL_FILE_KEYS)}"
        )

    merged: dict[str, Any] = {
        "data": _read_yaml(config_dir / "data.yaml"),
        "model": {
            "name": model,
            **{k: model_file[k] for k in ("family", "params") if k in model_file},
        },
        "train": model_file.get("train"),
    }
    if "data" in model_file:
        merged = _with_context(
            str(model_path), _merge_strict, merged, {"data": model_file["data"]}, ""
        )
    if isinstance(merged["train"], dict):
        # fields with a default may be overridden even when the model file omits them
        merged["train"] = {**_field_defaults(TrainConfig), **merged["train"]}
    for key, value in exp.overrides.items():
        if merged["train"] is None and str(key).split(".")[0] == "train":
            raise ConfigError(
                f"experiment '{experiment}' overrides '{key}', but model '{model}' has no "
                "train section"
            )
        merged = _with_context(
            f"experiment '{experiment}'", _merge_strict, merged, _nest(str(key), value), ""
        )

    raw = {"experiment": asdict(exp), "seed": seed, **merged}
    return _with_context(f"run {experiment}/{model}/seed_{seed}", _build, RunConfig, raw, "")


def to_yaml(config: RunConfig) -> str:
    """Serialise a run configuration to YAML (the content of the run's ``config.yaml``).

    Args:
        config: Run configuration.

    Returns:
        YAML text that :func:`from_yaml` turns back into an equal configuration.
    """
    return yaml.safe_dump(asdict(config), sort_keys=False, allow_unicode=True)


def from_yaml(text: str) -> RunConfig:
    """Parse a run configuration written by :func:`to_yaml`.

    Args:
        text: YAML text of a full run configuration.

    Returns:
        The validated run configuration.

    Raises:
        ConfigError: If the text is not a valid run configuration.
    """
    return _build(RunConfig, _parse_yaml(text, "run configuration"), "")


def config_hash(config: RunConfig) -> str:
    """Return the identity of a configuration, independent of the seed and the bookkeeping.

    The hash is the SHA-256 of the canonical YAML (sorted keys) of the ``data``, ``model``
    and ``train`` sections.

    Args:
        config: Run configuration.

    Returns:
        64-character hexadecimal digest.
    """
    payload = {
        section: (asdict(value) if (value := getattr(config, section)) is not None else None)
        for section in HASHED_SECTIONS
    }
    for section, defaults in HASH_OMITTED_DEFAULTS.items():
        content = payload.get(section)
        if isinstance(content, dict):
            for name, default in defaults.items():
                if name in content and content[name] == default:
                    del content[name]
    canonical = yaml.safe_dump(payload, sort_keys=True, allow_unicode=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _check_subset(name: str, values: list[str], allowed: tuple[str, ...]) -> None:
    """Check that a list is non-empty, has no duplicates and only allowed values.

    Args:
        name: Field name used in the error message.
        values: Values to check.
        allowed: Allowed values.

    Raises:
        ConfigError: If the check fails.
    """
    unknown = [value for value in values if value not in allowed]
    if not values or unknown or len(set(values)) != len(values):
        raise ConfigError(
            f"{name} must be a non-empty list without duplicates taken from {list(allowed)}, "
            f"got {values}"
        )


def _check_ground_filter(ground_filter: dict[str, Any]) -> None:
    """Check the ``ground_filter`` mapping of the data configuration.

    Args:
        ground_filter: Mapping with exactly ``rule`` (one of ``GROUND_RULES``) and a positive
            ``max_speed_mps``.

    Raises:
        ConfigError: If a key is missing or unknown, the rule is unknown, or the speed is not
            a positive number.
    """
    expected = {"rule", "max_speed_mps"}
    if set(ground_filter) != expected:
        raise ConfigError(f"ground_filter must have exactly the keys {sorted(expected)}")
    if ground_filter["rule"] not in GROUND_RULES:
        raise ConfigError(f"ground_filter.rule must be one of {list(GROUND_RULES)}")
    speed = ground_filter["max_speed_mps"]
    if isinstance(speed, bool) or not isinstance(speed, int | float) or speed <= 0:
        raise ConfigError("ground_filter.max_speed_mps must be a positive number")


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file whose top level must be a mapping.

    Args:
        path: File to read.

    Returns:
        The parsed mapping (empty for an empty file).

    Raises:
        ConfigError: If the file is missing, is not valid YAML, or its top level is not a
            mapping.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigError(f"configuration file not found: {path}") from None
    return _parse_yaml(text, str(path))


def _parse_yaml(text: str, source: str) -> dict[str, Any]:
    """Parse YAML text whose top level must be a mapping.

    Args:
        text: YAML text.
        source: Description of the text's origin, used in error messages.

    Returns:
        The parsed mapping (empty for an empty text).

    Raises:
        ConfigError: If the text is not valid YAML or its top level is not a mapping.
    """
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ConfigError(f"{source}: invalid YAML: {error}") from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{source}: expected a mapping at the top level")
    return data


def _with_context(context: str, function: Any, *args: Any) -> Any:
    """Call a function and prefix any :class:`ConfigError` it raises with a context.

    Args:
        context: Text put in front of the error message (a file or run name).
        function: Function to call.
        *args: Positional arguments of the function.

    Returns:
        Whatever the function returns.

    Raises:
        ConfigError: The function's error, with the context prepended.
    """
    try:
        return function(*args)
    except ConfigError as error:
        raise ConfigError(f"{context}: {error}") from None


def _join(where: str, key: object) -> str:
    """Append a key to a dotted path used in error messages.

    Args:
        where: Current path (empty at the top level).
        key: Key to append.

    Returns:
        ``"<where>.<key>"``, or ``"<key>"`` at the top level.
    """
    return f"{where}.{key}" if where else str(key)


def _nest(dotted_key: str, value: Any) -> dict[str, Any]:
    """Turn a dotted key into a nested mapping, for example ``a.b: 1`` into ``{a: {b: 1}}``.

    Args:
        dotted_key: Key whose parts are separated by dots.
        value: Value stored at the innermost key.

    Returns:
        The nested mapping.
    """
    nested: Any = value
    for part in reversed(dotted_key.split(".")):
        nested = {part: nested}
    return nested


def _merge_strict(base: dict[str, Any], override: Mapping[str, Any], where: str) -> dict[str, Any]:
    """Merge an override into a mapping, allowing only keys that already exist.

    Mappings are merged recursively; any other value (including lists) is replaced.

    Args:
        base: Mapping to update (left untouched; a merged copy is returned).
        override: Replacements to apply.
        where: Dotted path of ``base``, used in error messages.

    Returns:
        A new mapping with the override applied.

    Raises:
        ConfigError: If the override contains a key that ``base`` does not have.
    """
    merged = copy.deepcopy(base)
    for key, value in override.items():
        path = _join(where, key)
        if key not in merged:
            raise ConfigError(f"override of unknown key '{path}'")
        if isinstance(merged[key], dict) and isinstance(value, Mapping):
            merged[key] = _merge_strict(merged[key], value, path)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _field_defaults(cls: type) -> dict[str, Any]:
    """Return the fields of a config dataclass that have a plain default value.

    Args:
        cls: Config dataclass.

    Returns:
        Field name -> default value (fields without a default are left out).
    """
    return {field.name: field.default for field in fields(cls) if field.default is not MISSING}


def _build[T](cls: type[T], raw: Any, where: str) -> T:
    """Build a config dataclass from a parsed mapping, checking keys and value types.

    Args:
        cls: Dataclass to build.
        raw: Parsed YAML value; must be a mapping with the dataclass's fields (fields that
            have a default may be absent).
        where: Dotted path of ``raw``, used in error messages.

    Returns:
        The dataclass instance, with numbers converted to ``float`` where declared.

    Raises:
        ConfigError: If a key is unknown or missing, a value has the wrong type, or the
            dataclass's own checks fail.
    """
    label = where or cls.__name__
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{label}: expected a mapping, got {type(raw).__name__}")
    names = [field.name for field in fields(cls)]
    unknown = sorted(str(key) for key in set(raw) - set(names))
    if unknown:
        raise ConfigError(f"{label}: unknown key(s) {unknown}; expected {names}")
    defaults = _field_defaults(cls)
    missing = [name for name in names if name not in raw and name not in defaults]
    if missing:
        raise ConfigError(f"{label}: missing key(s) {missing}")
    hints = get_type_hints(cls)
    values = {
        name: _coerce(raw[name], hints[name], _join(where, name)) if name in raw else defaults[name]
        for name in names
    }
    try:
        return cls(**values)
    except ConfigError as error:
        raise ConfigError(f"{label}: {error}") from None


def _coerce(value: Any, annotation: Any, where: str) -> Any:
    """Check a parsed value against a type annotation and convert it if needed.

    Supported annotations: ``bool``, ``int``, ``float`` (an integer is accepted and
    converted), ``str``, ``Any``, ``list[X]``, ``dict[str, X]``, ``X | None`` and config
    dataclasses.

    Args:
        value: Parsed YAML value.
        annotation: Declared type of the field.
        where: Dotted path of the value, used in error messages.

    Returns:
        The checked (and possibly converted) value.

    Raises:
        ConfigError: If the value does not match the annotation.
        TypeError: If the annotation itself is not supported (a programming error).
    """
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        options = get_args(annotation)
        if value is None and type(None) in options:
            return None
        (inner,) = [option for option in options if option is not type(None)]
        return _coerce(value, inner, where)
    if annotation is Any:
        return value
    if value is None:
        raise ConfigError(f"{where}: a value is required, got null")
    if is_dataclass(annotation):
        return _build(annotation, value, where)
    if annotation is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: expected true or false, got {value!r}")
        return value
    if annotation is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected an integer, got {value!r}")
        return value
    if annotation is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ConfigError(f"{where}: expected a number, got {value!r}{_number_hint(value)}")
        return float(value)
    if annotation is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected a string, got {value!r}")
        return value
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        (item_type,) = get_args(annotation)
        return [_coerce(item, item_type, f"{where}[{i}]") for i, item in enumerate(value)]
    if origin is dict:
        if not isinstance(value, Mapping):
            raise ConfigError(f"{where}: expected a mapping, got {value!r}")
        _, value_type = get_args(annotation)
        if not all(isinstance(key, str) for key in value):
            raise ConfigError(f"{where}: keys must be strings")
        return {key: _coerce(item, value_type, _join(where, key)) for key, item in value.items()}
    raise TypeError(f"unsupported annotation {annotation!r} at {where}")


def _number_hint(value: Any) -> str:
    """Explain the YAML pitfall when a number was parsed as a string.

    Args:
        value: The rejected value.

    Returns:
        A hint such as ``" (write 1.0e-4: YAML reads 1e-4 as text)"`` when ``value`` is a
        string that looks like a number, otherwise an empty string.
    """
    if isinstance(value, str):
        try:
            float(value)
        except ValueError:
            return ""
        return f" (write it with a decimal point, e.g. 1.0e-4: YAML reads {value} as text)"
    return ""

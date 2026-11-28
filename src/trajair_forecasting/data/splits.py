"""Validation split: whole scenes drawn from each week's train folder (EXECUTION_PLAN 1.3).

Windows one second apart share almost all their seconds, so validation receives whole
scenes, never loose windows (PROJECT_PLAN §2). For each week, ``round(val_fraction × n)``
of the ``n`` scenes of its train folder are drawn at random. Because scenes differ in
length, the share of validation **windows** can drift from ``val_fraction``; the draw is
accepted only if every week's window share is within ``tolerance`` of it, otherwise it is
redrawn with the next seed (and the seed actually used is recorded).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

VAL_SHARE_TOLERANCE = 0.03
"""Accepted gap between each week's share of validation windows and ``val_fraction``."""

MAX_SPLIT_ATTEMPTS = 100
"""Number of consecutive seeds tried before giving up."""


@dataclass(frozen=True)
class ValidationSplit:
    """The validation scenes and how they were drawn.

    Attributes:
        scenes: ``(week, scene)`` pairs of the train folders that go to validation.
        seed: Seed of the accepted draw.
        attempts: Number of draws made (1 if the configured seed was accepted).
        window_share: Share of each week's train-folder windows that fall in validation.
    """

    scenes: frozenset[tuple[str, int]]
    seed: int
    attempts: int
    window_share: dict[str, float]


def draw_validation_scenes(
    scene_windows: pd.DataFrame, fraction: float, seed: int
) -> set[tuple[str, int]]:
    """Draw ``round(fraction × n)`` scenes of each week at random.

    Args:
        scene_windows: One row per train-folder scene with ``week`` and ``scene`` (and any
            other column); weeks are processed in order of first appearance.
        fraction: Share of each week's scenes to draw.
        seed: Seed of the random generator.

    Returns:
        The drawn ``(week, scene)`` pairs.
    """
    rng = np.random.default_rng(seed)
    chosen: set[tuple[str, int]] = set()
    for week in pd.unique(scene_windows["week"]):
        scenes = np.sort(scene_windows.loc[scene_windows["week"] == week, "scene"].to_numpy())
        n_val = int(round(fraction * len(scenes)))
        chosen |= {(str(week), int(scene)) for scene in rng.choice(scenes, n_val, replace=False)}
    return chosen


def choose_validation_split(
    scene_windows: pd.DataFrame,
    fraction: float,
    seed: int,
    tolerance: float = VAL_SHARE_TOLERANCE,
    max_attempts: int = MAX_SPLIT_ATTEMPTS,
) -> ValidationSplit:
    """Draw validation scenes until every week's window share is close to ``fraction``.

    Args:
        scene_windows: One row per train-folder scene with ``week``, ``scene`` and
            ``n_windows`` (its number of windows at the evaluation skip, after filtering;
            scenes without windows included with 0).
        fraction: Target share of scenes (and, approximately, of windows) per week.
        seed: First seed to try (``split_seed``).
        tolerance: Accepted absolute gap between a week's window share and ``fraction``.
        max_attempts: Number of consecutive seeds to try.

    Returns:
        The accepted split.

    Raises:
        RuntimeError: If no seed in ``seed … seed + max_attempts - 1`` is accepted.
    """
    totals = scene_windows.groupby("week", sort=False)["n_windows"].sum()
    for attempt in range(max_attempts):
        scenes = draw_validation_scenes(scene_windows, fraction, seed + attempt)
        in_val = [
            (str(w), int(s)) in scenes
            for w, s in zip(scene_windows["week"], scene_windows["scene"], strict=True)
        ]
        val_totals = scene_windows[in_val].groupby("week", sort=False)["n_windows"].sum()
        share = (val_totals.reindex(totals.index, fill_value=0) / totals.where(totals > 0)).fillna(
            0.0
        )
        if (share - fraction).abs().max() <= tolerance:
            return ValidationSplit(
                scenes=frozenset(scenes),
                seed=seed + attempt,
                attempts=attempt + 1,
                window_share={str(week): float(value) for week, value in share.items()},
            )
    raise RuntimeError(
        f"no validation draw within ±{tolerance:.0%} of {fraction:.0%} of the windows "
        f"after {max_attempts} seeds starting at {seed}"
    )

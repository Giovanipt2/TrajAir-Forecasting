"""Training-time position-noise augmentation (noise ablation, PROJECT_PLAN §4.1).

Gaussian noise is added to the observed positions of a raw batch, as if the surveillance
data had measured them slightly differently:

- every observed position (``x, y, z`` at each step) and the position one second before the
  first step (recovered as ``pos[:, 0] - dpos[:, 0]``) get independent noise;
- the displacements ``dx, dy, dz`` are **recomputed** from the noisy positions, so the
  input stays consistent;
- the target offsets are measured from the noisy last position (``Y - noise(t)``): the
  future itself is not noised, but in real use the model only knows the measured position;
- the nearest-aircraft features, when present, are relative to the own position, so they
  are shifted by the own noise and the distance is recomputed (only where a neighbour is
  present).

Wind is left unchanged. The noise is drawn on the batch's device, so it follows the seeded
PyTorch generator. It is applied to training batches only (``fit_network(augment=...)``).
"""

import torch

from trajair_forecasting.config import TrainConfig
from trajair_forecasting.training.trainer import Augment

POSITION_FEATURES: tuple[str, ...] = ("x", "y", "z")
"""Absolute position columns (km)."""

DISPLACEMENT_FEATURES: tuple[str, ...] = ("dx", "dy", "dz")
"""Per-second displacement columns (km)."""

NEIGHBOR_OFFSET_FEATURES: tuple[str, ...] = ("nb_dx", "nb_dy", "nb_dz")
"""Nearest-aircraft relative position columns (other minus own, km)."""


def position_noise(sigma_xy_km: float, sigma_z_km: float, feature_names: list[str]) -> Augment:
    """Build the augmentation that adds position noise to raw training batches.

    Args:
        sigma_xy_km: Standard deviation of the noise on ``x`` and on ``y`` (km).
        sigma_z_km: Standard deviation of the noise on ``z`` (km).
        feature_names: Names of the input features (last axis of the inputs).

    Returns:
        A function ``(inputs, offsets) -> (noisy inputs, shifted offsets)`` for raw
        (not standardised) batches ``(B, L, F)`` and ``(B, T, 3)``.

    Raises:
        ValueError: If a standard deviation is negative or a position / displacement
            feature is missing.
    """
    if sigma_xy_km < 0 or sigma_z_km < 0:
        raise ValueError("noise standard deviations must be >= 0")
    missing = [
        name for name in (*POSITION_FEATURES, *DISPLACEMENT_FEATURES) if name not in feature_names
    ]
    if missing:
        raise ValueError(f"position noise needs the features {missing}")
    pos = [feature_names.index(name) for name in POSITION_FEATURES]
    dpos = [feature_names.index(name) for name in DISPLACEMENT_FEATURES]
    neighbor = (
        [feature_names.index(name) for name in NEIGHBOR_OFFSET_FEATURES]
        if all(
            name in feature_names for name in (*NEIGHBOR_OFFSET_FEATURES, "nb_dist", "nb_present")
        )
        else None
    )
    sigma = (sigma_xy_km, sigma_xy_km, sigma_z_km)

    def augment(inputs: torch.Tensor, offsets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Add position noise to one raw batch.

        Args:
            inputs: Raw inputs ``(B, L, F)``.
            offsets: Target offsets ``(B, T, 3)`` from the last observed position.

        Returns:
            The noisy inputs and the offsets measured from the noisy last position.
        """
        scale = torch.tensor(sigma, dtype=inputs.dtype, device=inputs.device)
        positions = inputs[:, :, pos]
        before = positions[:, :1] - inputs[:, :1, dpos]  # position one second before step 0
        path = torch.cat([before, positions], dim=1)  # (B, L + 1, 3)
        noise = torch.randn_like(path) * scale
        noisy_path = path + noise
        out = inputs.clone()
        out[:, :, pos] = noisy_path[:, 1:]
        out[:, :, dpos] = noisy_path[:, 1:] - noisy_path[:, :-1]
        if neighbor is not None:
            present = out[:, :, feature_names.index("nb_present")] > 0.5
            shifted = out[:, :, neighbor] - noise[:, 1:]
            out[:, :, neighbor] = torch.where(present[..., None], shifted, out[:, :, neighbor])
            distance = torch.linalg.vector_norm(shifted, dim=-1)
            dist_col = feature_names.index("nb_dist")
            out[:, :, dist_col] = torch.where(present, distance, out[:, :, dist_col])
        return out, offsets - noise[:, -1:, :]

    return augment


def augment_for(train_config: TrainConfig | None, feature_names: list[str]) -> Augment | None:
    """Return the augmentation a run's training settings ask for, if any.

    Args:
        train_config: The run's training settings (``None`` for models without training).
        feature_names: Names of the input features.

    Returns:
        :func:`position_noise` when a noise level is positive, otherwise ``None``.
    """
    if train_config is None or (train_config.noise_xy_km == 0 and train_config.noise_z_km == 0):
        return None
    return position_noise(train_config.noise_xy_km, train_config.noise_z_km, feature_names)

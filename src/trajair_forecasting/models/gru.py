"""GRU encoder with an MLP head (EXECUTION_PLAN step 2.2, PROJECT_PLAN §3.3).

Each second of the window is projected to ``hidden_size`` and read in order by a
multi-layer GRU, which keeps a running memory; its last hidden state (the summary of the
11 seconds) goes into a small MLP head that outputs the ``3 × n_points`` offsets.
"""

import torch
from torch import nn


def mlp_head(width: int, n_points: int, dropout: float) -> nn.Sequential:
    """Build the head shared by the sequence encoders.

    Args:
        width: Size of the summary vector.
        n_points: Predicted points.
        dropout: Dropout probability between the two layers.

    Returns:
        Linear(width, width) → ReLU → Dropout → Linear(width, 3 × n_points).
    """
    return nn.Sequential(
        nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, 3 * n_points)
    )


class GRUModule(nn.Module):
    """Linear projection → multi-layer GRU → last hidden state → MLP head.

    Attributes:
        n_points: Number of predicted points.
        projection: Per-step projection of the input features.
        gru: The recurrent encoder.
        head: Maps the last hidden state to the offsets.
    """

    def __init__(
        self,
        n_features: int,
        obs_len: int,
        n_points: int,
        num_layers: int,
        hidden_size: int,
        dropout: float,
    ) -> None:
        """Build the network.

        Args:
            n_features: Input features per step.
            obs_len: Observed steps (unused: the GRU reads any length).
            n_points: Predicted points.
            num_layers: Stacked GRU layers (at least 1).
            hidden_size: Projection, hidden-state and head width.
            dropout: Dropout between GRU layers (if more than one) and in the head.

        Raises:
            ValueError: If ``num_layers`` or ``hidden_size`` is below 1.
        """
        super().__init__()
        if num_layers < 1 or hidden_size < 1:
            raise ValueError("num_layers and hidden_size must be at least 1")
        self.n_points = n_points
        self.projection = nn.Linear(n_features, hidden_size)
        self.gru = nn.GRU(
            hidden_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = mlp_head(hidden_size, n_points, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict offsets.

        Args:
            x: Standardised windows ``(B, obs_len, n_features)``.

        Returns:
            Offsets ``(B, n_points, 3)`` in km.
        """
        _, hidden = self.gru(self.projection(x))  # hidden: (num_layers, B, hidden_size)
        return self.head(hidden[-1]).reshape(-1, self.n_points, 3)

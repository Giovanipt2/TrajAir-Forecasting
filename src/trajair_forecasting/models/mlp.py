"""MLP on the flattened window (EXECUTION_PLAN step 2.2, PROJECT_PLAN §3.3).

The window is flattened into one vector (the network has no notion of order), passed
through ``num_layers`` hidden layers (Linear, ReLU, Dropout) and mapped to the
``3 × n_points`` offsets. It isolates the effect of "a neural network" from the effect of
"understanding sequences" (GRU, Transformer).
"""

import torch
from torch import nn


class MLPModule(nn.Module):
    """Flatten → ``num_layers`` × (Linear, ReLU, Dropout) → Linear to the offsets.

    Attributes:
        n_points: Number of predicted points.
        network: The layers.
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
            obs_len: Observed steps.
            n_points: Predicted points.
            num_layers: Number of hidden layers (at least 1).
            hidden_size: Width of every hidden layer.
            dropout: Dropout probability after each hidden layer.

        Raises:
            ValueError: If ``num_layers`` or ``hidden_size`` is below 1.
        """
        super().__init__()
        if num_layers < 1 or hidden_size < 1:
            raise ValueError("num_layers and hidden_size must be at least 1")
        self.n_points = n_points
        layers: list[nn.Module] = [nn.Flatten()]
        width = n_features * obs_len
        for _ in range(num_layers):
            layers += [nn.Linear(width, hidden_size), nn.ReLU(), nn.Dropout(dropout)]
            width = hidden_size
        layers.append(nn.Linear(width, 3 * n_points))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict offsets.

        Args:
            x: Standardised windows ``(B, obs_len, n_features)``.

        Returns:
            Offsets ``(B, n_points, 3)`` in km.
        """
        return self.network(x).reshape(-1, self.n_points, 3)

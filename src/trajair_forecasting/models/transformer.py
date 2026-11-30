"""Transformer encoder with a [CLS] token (EXECUTION_PLAN step 2.2, PROJECT_PLAN §3.3).

Each second becomes a token (a linear projection of its features instead of a word
embedding). A learned ``[CLS]`` token is prepended and a learned position embedding is
added, because self-attention alone ignores order. The encoder uses pre-norm layers (plus
a final ``LayerNorm``) and **no mask**: all observed seconds are in the past, so every
token may attend to every other one, as in BERT. The ``[CLS]`` output summarises the
window and goes into an MLP head that outputs the ``3 × n_points`` offsets.
"""

import torch
from torch import nn

from trajair_forecasting.models.gru import mlp_head


class TransformerModule(nn.Module):
    """Projection + [CLS] + positions → pre-norm Transformer encoder → [CLS] → MLP head.

    Attributes:
        n_points: Number of predicted points.
        projection: Per-step projection of the input features to ``d_model``.
        cls_token: Learned ``[CLS]`` vector ``(1, 1, d_model)``.
        position: Learned position embedding ``(1, obs_len + 1, d_model)``.
        encoder: The Transformer encoder (pre-norm, no mask).
        norm: Final layer normalisation.
        head: Maps the ``[CLS]`` output to the offsets.
    """

    def __init__(
        self,
        n_features: int,
        obs_len: int,
        n_points: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        ff_mult: int,
        dropout: float,
    ) -> None:
        """Build the network.

        Args:
            n_features: Input features per step.
            obs_len: Observed steps (sets the size of the position embedding).
            n_points: Predicted points.
            d_model: Token width.
            num_heads: Attention heads; must divide ``d_model``.
            num_layers: Encoder layers (at least 1).
            ff_mult: Feed-forward width as a multiple of ``d_model``.
            dropout: Dropout in the encoder layers and the head.

        Raises:
            ValueError: If ``num_heads`` does not divide ``d_model`` or a size is below 1.
        """
        super().__init__()
        if min(d_model, num_heads, num_layers, ff_mult) < 1:
            raise ValueError("d_model, num_heads, num_layers and ff_mult must be at least 1")
        if d_model % num_heads:
            raise ValueError(f"num_heads ({num_heads}) must divide d_model ({d_model})")
        self.n_points = n_points
        self.projection = nn.Linear(n_features, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.position = nn.Parameter(torch.zeros(1, obs_len + 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model,
            num_heads,
            dim_feedforward=ff_mult * d_model,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = mlp_head(d_model, n_points, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict offsets.

        Args:
            x: Standardised windows ``(B, obs_len, n_features)``.

        Returns:
            Offsets ``(B, n_points, 3)`` in km.
        """
        tokens = self.projection(x)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.position
        encoded = self.norm(self.encoder(tokens))  # no mask: every second sees every other
        return self.head(encoded[:, 0]).reshape(-1, self.n_points, 3)

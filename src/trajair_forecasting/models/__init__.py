"""Model zoo: every model of the ladder, registered by name.

To add a model: implement a :class:`~trajair_forecasting.models.base.Forecaster` in its own
module, add **one line** to :data:`MODEL_CLASSES` (the key is the name of its
``configs/models/<name>.yaml``), and nothing else in this file.
"""

from typing import Any

from trajair_forecasting.models.base import Forecaster, ModelContext
from trajair_forecasting.models.classical import KNN, LightGBM, Ridge
from trajair_forecasting.models.gru import GRUModule
from trajair_forecasting.models.mlp import MLPModule
from trajair_forecasting.models.network import network_forecaster
from trajair_forecasting.models.physics import ConstantVelocity
from trajair_forecasting.models.transformer import TransformerModule

MODEL_CLASSES: dict[str, type[Forecaster]] = {
    "constant_velocity": ConstantVelocity,
    "ridge": Ridge,
    "knn": KNN,
    "lightgbm": LightGBM,
    "mlp": network_forecaster(MLPModule),
    "gru": network_forecaster(GRUModule),
    "transformer": network_forecaster(TransformerModule),
}
"""Model name -> implementation."""


def build_model(name: str, params: dict[str, Any], context: ModelContext) -> Forecaster:
    """Create an unfitted model by name.

    Args:
        name: Model name (key of :data:`MODEL_CLASSES`).
        params: Hyperparameters (``params`` of the model's YAML).
        context: Data context.

    Returns:
        The model.

    Raises:
        KeyError: If no model of that name is registered.
    """
    if name not in MODEL_CLASSES:
        raise KeyError(f"model '{name}' is not implemented yet; available: {sorted(MODEL_CLASSES)}")
    return MODEL_CLASSES[name](params, context)

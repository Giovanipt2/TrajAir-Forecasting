"""Search spaces of the models (EXECUTION_PLAN Appendix A).

Grid models list every value of each hyperparameter; the grid is their Cartesian product.
To add a grid model, add **one entry** to :data:`GRIDS`. Optuna spaces (LightGBM and the
networks) are added with steps 1.5 and 2.3.
"""

from typing import Any

GRIDS: dict[str, dict[str, list[Any]]] = {
    "constant_velocity": {"k": [1, 2, 3, 5]},
}
"""Model name -> {hyperparameter: values}."""

"""Search spaces of the models (EXECUTION_PLAN Appendix A).

Grid models list every value of each hyperparameter; the grid is their Cartesian product.
To add a grid model, add **one entry** to :data:`GRIDS`. Optuna spaces (LightGBM and the
networks) are added with steps 1.5 and 2.3.
"""

from typing import Any

import numpy as np

GRIDS: dict[str, dict[str, list[Any]]] = {
    "constant_velocity": {"k": [1, 2, 3, 5]},
    "ridge": {"alpha": [float(10.0**e) for e in np.linspace(-3, 3, 13)]},
    "knn": {"n_neighbors": [1, 3, 5, 10, 20, 50], "weights": ["uniform", "distance"]},
}
"""Model name -> {hyperparameter: values}."""

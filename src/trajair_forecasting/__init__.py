"""TrajAir forecasting: aircraft trajectory prediction around a non-towered airport.

From the last 11 seconds of one aircraft's track (1 Hz) plus the wind, the models
in this package predict its position every 10 s up to 120 s ahead. The package
covers data preparation, a model ladder (constant velocity, Ridge, k-NN, LightGBM,
MLP, GRU encoder, Transformer encoder), training, evaluation, profiling and figures.
The ``trajair`` command-line tool is defined in :mod:`trajair_forecasting.cli`.

Importing the package sets ``PYTORCH_ENABLE_MPS_FALLBACK=1`` (unless already set), so an
operation unsupported on Apple's MPS backend falls back to the CPU instead of crashing
(EXECUTION_PLAN §4.8). PyTorch reads this variable when it is imported, so it is set
here, before any module of the package imports ``torch``.
"""

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

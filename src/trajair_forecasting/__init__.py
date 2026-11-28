"""TrajAir forecasting: aircraft trajectory prediction around a non-towered airport.

From the last 11 seconds of one aircraft's track (1 Hz) plus the wind, the models
in this package predict its position every 10 s up to 120 s ahead. The package
covers data preparation, a model ladder (constant velocity, Ridge, k-NN, LightGBM,
MLP, GRU encoder, Transformer encoder), training, evaluation, profiling and figures.
The ``trajair`` command-line tool is defined in :mod:`trajair_forecasting.cli`.
"""

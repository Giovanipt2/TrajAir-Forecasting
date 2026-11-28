"""Smoke tests for the project environment (EXECUTION_PLAN step 0.1).

These tests only check that the package and every runtime dependency can be
imported, so a broken installation fails fast on any machine (for example a
missing ``libomp`` for LightGBM on macOS, or a wrong torch wheel in the container).
"""

import importlib

import pytest

RUNTIME_MODULES: tuple[str, ...] = (
    "trajair_forecasting",
    "torch",
    "numpy",
    "pandas",
    "pyarrow",
    "sklearn",
    "lightgbm",
    "optuna",
    "yaml",
    "matplotlib",
    "plotly",
    "streamlit",
    "joblib",
)
"""Import names of the package and of every runtime dependency in ``pyproject.toml``."""


@pytest.mark.parametrize("module_name", RUNTIME_MODULES)
def test_module_imports(module_name: str) -> None:
    """Import one required module without error.

    Args:
        module_name: Import name of the module under test.
    """
    importlib.import_module(module_name)


def test_cli_entry_point_is_callable() -> None:
    """Check that the ``trajair`` console script target exists and is callable."""
    from trajair_forecasting.cli import main

    assert callable(main)

"""Bridge between a plain PyTorch network and the :class:`Forecaster` contract (step 2.1).

Step 2.2 writes each architecture as a plain ``torch.nn.Module``::

    class MLPModule(nn.Module):
        def __init__(self, n_features: int, obs_len: int, n_points: int, **params): ...
        def forward(self, x):  # x: (B, obs_len, n_features), standardised
            return ...         # (B, n_points, 3) or (B, 3 * n_points): offsets in km

        def analytical_flops(self) -> int:  # optional: FLOPs per sample, when the counter
            ...                              # of torch cannot count the module (e.g. GRU)

and registers it with one line in ``models/__init__.py``::

    "mlp": network_forecaster(MLPModule),

``params`` are the ``params`` of ``configs/models/<name>.yaml``. Everything else —
standardisation, training (:func:`~trajair_forecasting.training.trainer.fit_network`),
batched prediction, ``best.pt``, FLOPs — is handled here.
"""

from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from trajair_forecasting.config import config_hash
from trajair_forecasting.data.windows import WindowSet
from trajair_forecasting.models.base import Forecaster, ModelContext
from trajair_forecasting.registry.checkpoint import best_checkpoint_path, load_checkpoint, save_best
from trajair_forecasting.training.trainer import (
    Augment,
    EpochCallback,
    FitOutcome,
    fit_network,
    predict_offsets,
)
from trajair_forecasting.utils.device import get_device


class NetworkForecaster(Forecaster):
    """A network wrapped as a :class:`Forecaster`; subclasses set :attr:`module_class`.

    Attributes:
        module_class: The ``nn.Module`` class (class attribute, set by
            :func:`network_forecaster`).
        module: The network instance.
        device: Device used for training and prediction (default: ``get_device("auto")``).
        augment: Optional training-time augmentation (noise ablation), off by default.
        outcome: Summary of the last :meth:`fit`, if any.
    """

    family = "deep"
    module_class: ClassVar[type[torch.nn.Module]]

    def __init__(self, params: dict[str, Any], context: ModelContext) -> None:
        """Build the network with its hyperparameters.

        Args:
            params: Hyperparameters passed to the module's constructor.
            context: Data context (number of features, observed steps, points).
        """
        super().__init__(params, context)
        self.module = self.module_class(
            n_features=len(context.feature_names),
            obs_len=context.obs_len,
            n_points=context.n_points,
            **self.params,
        )
        self.device = get_device("auto")
        self.augment: Augment | None = None
        self.outcome: FitOutcome | None = None

    def fit(
        self,
        train: WindowSet,
        val: WindowSet,
        record: Any | None = None,
        *,
        resume: bool = False,
        checkpoints: bool = True,
        figures: bool = True,
        epoch_callback: EpochCallback | None = None,
    ) -> None:
        """Train the network with the run's training settings (see ``fit_network``).

        Args:
            train: Training windows.
            val: Validation windows (early stopping).
            record: The run's ``RunRecord``; its configuration provides the training
                settings, and its folder receives history, checkpoints and figures.
            resume: Continue from ``last.pt``.
            checkpoints: Write ``best.pt`` / ``last.pt``.
            figures: Draw the fixed validation windows every few epochs.
            epoch_callback: Called after each epoch (Optuna pruning).

        Raises:
            ValueError: If ``record`` is missing (the training settings live in it).
        """
        if record is None:
            raise ValueError("a network needs its RunRecord: the training settings live in it")
        self.outcome = fit_network(
            self.module,
            train,
            val,
            record.config.train,
            x_mean=self.context.x_mean,
            x_std=self.context.x_std,
            device=self.device,
            record=record,
            config_hash=config_hash(record.config),
            scaler_ref=record.meta.get("data_fingerprint"),
            figure_ids=self.context.figure_windows,
            feature_names=self.context.feature_names,
            resume=resume,
            checkpoints=checkpoints,
            figures=figures,
            epoch_callback=epoch_callback,
            augment=self.augment,
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict offsets in batches, in evaluation mode, on :attr:`device`.

        Args:
            X: Raw input windows ``(N, obs_len, F)``.

        Returns:
            Offsets ``(N, T, 3)`` in km, float32.
        """
        self.module.to(self.device)
        mean = torch.as_tensor(self.context.x_mean, device=self.device)
        std = torch.as_tensor(self.context.x_std, device=self.device)
        inputs = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(self.device)
        return predict_offsets(self.module, inputs, mean, std, self.context.n_points).astype(
            np.float32
        )

    def save(self, run_dir: Path) -> None:
        """Write the current weights as ``checkpoints/best.pt`` (the trainer normally does it).

        Args:
            run_dir: Run folder.
        """
        best = self.outcome.best_epoch if self.outcome else 0
        save_best(run_dir, epoch=best or 0, model=self.module, val_ade=float("nan"), config_hash="")

    def load(self, run_dir: Path) -> None:
        """Load the weights of ``checkpoints/best.pt`` (evaluation always uses the best epoch).

        Args:
            run_dir: Run folder.
        """
        self.module.load_state_dict(load_checkpoint(best_checkpoint_path(run_dir))["model"])

    def n_params(self) -> int:
        """Return the number of trainable parameters."""
        return sum(p.numel() for p in self.module.parameters() if p.requires_grad)

    def flops_per_sample(self) -> tuple[int | None, str]:
        """Count the floating-point operations of one prediction.

        Returns:
            ``(flops, method)``: the module's ``analytical_flops()`` if it defines one
            (``"analytical"``), otherwise PyTorch's ``FlopCounterMode`` on one CPU forward
            pass in evaluation mode with gradients enabled (``"flop_counter"``; it counts
            the matrix products of linear, recurrent and attention layers);
            ``(None, "unavailable")`` if counting fails.
        """
        if hasattr(self.module, "analytical_flops"):
            return int(self.module.analytical_flops()), "analytical"
        module = self.module.to("cpu")
        was_training = module.training
        module.eval()
        sample = torch.zeros(1, self.context.obs_len, len(self.context.feature_names))
        try:
            # Gradients stay enabled: under no_grad, nn.TransformerEncoder takes a fused
            # "fast path" that FlopCounterMode does not see (it would count 0 FLOPs).
            with torch.enable_grad(), FlopCounterMode(display=False) as counter:
                module(sample)
            flops = int(counter.get_total_flops())
        except Exception:  # counting is best effort, never fatal
            return None, "unavailable"
        finally:
            module.train(was_training)
        return flops, "flop_counter"


def network_forecaster(module_class: type[torch.nn.Module]) -> type[NetworkForecaster]:
    """Create the :class:`Forecaster` of a network class (one line in the model registry).

    Args:
        module_class: An ``nn.Module`` with the constructor and forward contract of the
            module docstring.

    Returns:
        A ``NetworkForecaster`` subclass bound to ``module_class``.
    """
    return type(
        f"{module_class.__name__}Forecaster", (NetworkForecaster,), {"module_class": module_class}
    )

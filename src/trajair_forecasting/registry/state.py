"""What to do with a run before training it: start, skip, resume or conflict (§4.5, step 0.6).

The decision only reads the run folder, so it is safe to call for ``--dry-run``:

=====================================================  ===========
What the run folder contains                           Action
=====================================================  ===========
nothing (no folder, or no ``meta.json``)               ``start``
a ``config_hash`` different from the current one       ``conflict`` (``start`` with ``force``)
``status: completed``                                  ``skip``
``checkpoints/last.pt`` (status not completed)         ``resume``
no ``last.pt`` (died before the first epoch)           ``start`` (restart from scratch)
=====================================================  ===========

The hash is checked first, so a completed or resumable run is never skipped or resumed
under a configuration it was not trained with. When the action is ``start`` on an existing
folder, the caller creates the :class:`~trajair_forecasting.registry.run.RunRecord` with
``overwrite=True``: there is nothing to lose (or a human asked for ``--force``).
"""

import json
from pathlib import Path
from typing import Literal

from trajair_forecasting.registry.checkpoint import last_checkpoint_path

RunAction = Literal["start", "skip", "resume", "conflict"]
"""Decision returned by :func:`resolve_run_state`."""


def resolve_run_state(run_dir: Path, config_hash: str, force: bool = False) -> RunAction:
    """Decide whether a run must start, be skipped, be resumed or is in conflict.

    Args:
        run_dir: Folder of the run (it may not exist yet).
        config_hash: Hash of the current configuration of the run.
        force: Restart a run whose saved configuration differs (``--force``, human only).

    Returns:
        ``"start"``, ``"skip"``, ``"resume"`` or ``"conflict"``.
    """
    meta_path = Path(run_dir) / "meta.json"
    if not meta_path.is_file():
        return "start"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("config_hash") != config_hash:
        return "start" if force else "conflict"
    if meta.get("status") == "completed":
        return "skip"
    if last_checkpoint_path(run_dir).is_file():
        return "resume"
    return "start"

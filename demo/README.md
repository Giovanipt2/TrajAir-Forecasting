# TrajAir Interactive 2D/3D Demo (Phase 5)

Self-contained Streamlit + Plotly application to replay real KBTP airport traffic, inspect model predictions across the model ladder (2D top view, 3D airspace, and animated replay), test live wind perturbations, and review evaluation results, ablations, and EDA findings.

## Running on Any Machine (macOS, Linux, Windows)

1. Sync dependencies and build the local data cache (if not already done on your machine):

```bash
uv sync
uv run trajair download-data
uv run trajair prepare-data
```

2. Launch the app offline:

```bash
uv run streamlit run demo/app.py
```

3. Optional — precompute split predictions into `data/demo/predictions/` and export a standalone offline Plan B HTML replay (zero Python/network required):

```bash
uv run python -m demo.prepare --experiment main --split val
```

When `test_unlocked: true` in `configs/experiments/main.yaml` (Phase 3.1), pass `--split test` to prepare test-split assets for the defence.

## How Models Load Across Teammate Machines

* **Neural networks (`mlp`, `gru`, `transformer`):** checkpoints (`checkpoints/best.pt`) are committed to Git and saved/loaded on CPU (`map_location="cpu"`). Once trained and merged, 2D/3D replay and live `"What if"` wind inference work automatically on every machine.
* **Physics (`constant_velocity`):** `model.json` is committed to Git and works everywhere.
* **Classical models (`ridge`, `knn`, `lightgbm`):** `.joblib` weights and `predictions/*.parquet` stay local (`.gitignore`). Without them, summary charts and leaderboards still display from `eval/<split>/metrics.json`; to replay their trajectories on another laptop, either keep local predictions/weights or run `uv run trajair train --experiment main --models ridge knn lightgbm` locally (or add automatic refit on missing `.joblib` per `TEAM_PLAN.md`).
* **Offline Plan B HTML:** exported `.html` files embed Plotly.js (`include_plotlyjs=True`) and run directly in any browser with no Python or internet connection.

## Structure

* `demo/app.py` — Streamlit cockpit UI (2D/3D Replay, Models & Results, Ablations, Data & EDA, Project & Progress).
* `demo/core.py` — Read-only run discovery, window/scene indexing, telemetry, prediction caching under `data/demo/`, wind helpers, and ablation aggregation.
* `demo/plots.py` — Pure Plotly figure builders (2D, 3D, animations, horizon/cost/breakdown/EDA charts).
* `demo/prepare.py` — CLI and helper to precompute predictions and export standalone Plan B HTML animations.

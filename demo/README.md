# TrajAir Interactive 2D/3D Demo (Phase 5)

Self-contained Streamlit + Plotly application to replay real KBTP airport traffic, compare the model ladder's predictions with what the aircraft really did (2D top view, 3D airspace, animated replay), test live wind changes, and browse the report's results, ablations and EDA.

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

3. Optional: precompute predictions into `data/demo/predictions/` and export a standalone offline Plan B HTML replay (no Python or network needed to open it):

```bash
uv run python -m demo.prepare --experiment main
```

The split defaults to `test` once `test_unlocked: true` in `configs/experiments/main.yaml` (it is since 1 Dec), else `val`; `--split val` forces validation.

## What It Shows

* **Default view:** the test split, with three models (constant velocity, MLP and the best ensemble, networks + LightGBM); the others are added from **Models & Split**.
* **Key moments:** the same eight buttons on both splits. *Turning, Straight, Climbing, Descending* and *Hard Case* are chosen by the report's rule, so on the test split they open the flights of `report/figures/qualitative/flights.png`; *AI Wins, Physics Wins, Disagree* depend on the models shown.
* **Wind what-if:** re-runs the selected models on the current window with another wind. Our ablation found that the raw wind does not make predictions more accurate (report §7.7), and the app says so.
* **Models & Results, Ablations:** every number is read from the generated tables (`results/*.csv`) and the runs' and ensembles' `metrics.json`, so the app and the report agree.

## How Models Load Across Teammate Machines

* **Neural networks (`mlp`, `gru`, `transformer`):** checkpoints (`checkpoints/best.pt`) are committed to Git and loaded on CPU (`map_location="cpu"`), so the replay and the wind what-if work on every machine.
* **Physics (`constant_velocity`):** `model.json` is committed to Git and works everywhere.
* **Classical models (`ridge`, `knn`, `lightgbm`):** `.joblib` weights and `predictions/*.parquet` stay local (`.gitignore`). When missing on another laptop, `demo/core.py` refits classical models in memory from the local cache on first load (never modifying `runs/`) and caches their predictions under `data/demo/predictions/`.
* **Ensembles:** the demo only reads saved ensemble predictions (`runs/ensembles/<name>/predictions/`, git-ignored). On a new machine, regenerate them first: `uv run trajair evaluate --experiment main --split test`, then `uv run trajair ensemble --split test`. Without them the ensemble is simply not listed.
* **Offline Plan B HTML:** exported `.html` files embed Plotly.js (`include_plotlyjs=True`) and run directly in any browser with no Python or internet connection.

## Structure

* `demo/app.py`: Streamlit UI (2D/3D Replay, Models & Results, Ablations, Data & EDA, Project).
* `demo/core.py`: read-only run and ensemble discovery, generated result tables, window/scene indexing, telemetry, key moments, prediction caching under `data/demo/`, wind helpers.
* `demo/plots.py`: pure Plotly figure builders (2D, 3D, animation, horizon, latency, traffic, EDA charts).
* `demo/prepare.py`: CLI and helper to precompute predictions and export standalone Plan B HTML animations.

# Team plan: from step 1.5 to the ablations

This document splits the remaining work of [EXECUTION_PLAN.md](EXECUTION_PLAN.md), from step 1.5 to Phase 4 (ablations). The critical path (2.2 networks, 2.3 tuning) is done; the rest goes to three people: **P1 — Network runs and ablations**, **P2 — Evaluation and operations**, **P3 — Classical models and figures**. The demo (Phase 5), the report and the slides are handled separately. For each task it says what to build, which files you own, what already exists and how to plug into it, so that you do not have to read the whole code base first.

Read first the [rules for everyone](#rules-for-everyone), then your own section. The EXECUTION_PLAN step text stays the reference for *what*; this document is about *who* and *how*.

## Where we are (30 Nov)

Done: Phase 0, steps 1.1–1.4, 2.1 and 2.2 (the three networks, PR pending). In progress: 2.3.

| What exists | Where | What it gives you |
| --- | --- | --- |
| Data cache | `trajair prepare-data` → `data/cache/<fingerprint>/` | train 67,634 windows (skip 5), val 57,006, test 147,485 (skip 1); `scaler.json`, `figure_windows.json`, `summary.json` |
| Window arrays | `data/cache.py`: `prepare_data(config.data)`, `load_window_set(cache_dir, split)` | a `WindowSet`: `X` (N, 11, 8) raw inputs, `Y` (N, 12, 3) offsets in km, `p_last` (N, 3), `P_true` (N, 12, 3), `meta` (DataFrame: `window_id`, `week`, `scene`, `aircraft_id`, `t`, `n_other`, `nearest_km`, `with_traffic`, …) |
| Input features | in this order | `dx, dy, dz` (km per s), `x, y, z` (km), `wind_x, wind_y` (m/s) |
| Model contract | `models/base.py` | `Forecaster`: `fit(train, val, record)`, `predict(X) -> offsets (N, 12, 3) km float32`, `save(run_dir)`, `load(run_dir)`; `ModelContext`: `feature_names`, `standardise(X)`, `feature_index(names)`, `n_points`, `pred_step`, `obs_len` |
| Model registry | `models/__init__.py` | `MODEL_CLASSES = {"name": Class}`; **one line per model** |
| Physics baseline | `models/physics.py` | constant velocity, k = 3 tuned; validation ADE **1.810 km**, FDE 4.155 km |
| Classical / physics runs | `training/runner.py`: `train_fitted_model` | fit → save → validation predictions and metrics → `history.csv` row → `meta.json` → completed. **You never call it yourself**: `trajair train` does |
| Network runs | `training/trainer.py`, `models/network.py`, `training/runner.py`: `train_network` | the full trainer (AdamW, warmup + plateau, early stopping on val ADE, `best.pt` / `last.pt`, automatic resume, figures every 5 epochs). A plain `nn.Module` + one registry line is enough |
| Evaluation | `evaluation/evaluate.py`: `evaluate_run`, `evaluate_model`, `compute_metrics` | predictions parquet + `metrics.json` (§4.4 schema) for any model |
| Metrics | `evaluation/metrics.py` | `ade`, `fde`, `ade_horizontal`, `err_vertical`, `ade_by_horizon`, `overall_metrics`, `grouped_metrics` (by week / traffic, aligned by `window_id`) |
| Run registry | `registry/run.py`: `RunRecord`, `load_run`, `list_runs` | run folders `runs/<experiment>/<model>/seed_<k>/`; `read_metrics`, `read_history`, `meta`, `update_meta`, `save_figure` |
| Grid tuning | `tuning/search.py`: `grid_search`; grids in `tuning/spaces.py` | `trajair tune --model <name>` fits every combination, scores val ADE, writes `runs/tune_<name>/grid.csv` and the best values into `configs/models/<name>.yaml` |
| CLI | `cli.py` | `download-data`, `prepare-data`, `train` (all families, auto start / skip / resume / conflict, `--dry-run`), `evaluate --split val` (test locked), `tune` (grids). Stubs: `profile`, `aggregate`, `figures`; `tune` for Optuna models |

Speed reference (M5 Pro, MPS, initial hyperparameters): MLP **0.25 s**, GRU **2.0 s**, Transformer **1.6 s** per epoch; after at most 8 epochs their validation ADE is 0.67 / 0.65 / 0.68 km (constant velocity: 1.81 km).

## Who does what

| P1 — Network runs and ablations | P2 — Evaluation and operations | P3 — Classical models and figures |
| --- | --- | --- | --- | --- |
| Steps | 2.2 (the three networks), 2.3 (Optuna: generic runner, LightGBM and network objectives) | 2.4 runs (tuning + 3 seeds of the networks on the machines), Phase 4 implementation (noise augmentation, experiment files, history-length evaluation) and runs | 3.3 aggregation, 3.2 profiling, 2.5 record, 3.1 test evaluation, refit of classical models when `model.joblib` is missing | 1.5 (Ridge, k-NN, LightGBM), 3.4 figures, 3.5 (optional), ablation figures |
| Owns | `models/{mlp,gru,transformer}.py`, `configs/models/{mlp,gru,transformer}.yaml` (until tuned), `tuning/optuna_search.py`, Optuna spaces in `tuning/spaces.py`, the `tune` handler, `registry/run.py` changes for light runs | `training/augment.py`, the noise fields of `TrainConfig`, `configs/experiments/abl_*.yaml`, the history-length comparison helper, the network run folders | `evaluation/aggregate.py`, `evaluation/profile.py`, the `aggregate` and `profile` handlers in `cli.py`, `results/`, `report/tables/` | `models/classical.py`, `configs/models/{ridge,knn,lightgbm}.yaml`, grids in `tuning/spaces.py`, `viz/plots.py`, the `figures` handler in `cli.py`, `report/figures/` |
| Can start | now | now (augmentation does not need the networks) | now (on the constant-velocity run) | now (Ridge, k-NN); LightGBM once the Optuna runner is merged |

Which network on which machine: **Transformer on the CUDA container**, MLP and GRU on the two M5 Pro. Agree on it before the tuning starts.

### Timeline

| Day | P1 — Network runs and ablations | P2 — Evaluation and operations | P3 — Classical and figures |
| --- | --- | --- | --- | --- |
| 30 Nov | 2.2: the three networks + tests | `training/augment.py` + `TrainConfig` noise fields + tests | 3.3: `trajair aggregate` on the existing runs | 1.5: Ridge and k-NN (grids, `trajair tune`), LightGBM model code — **milestone 30 Nov** |
| 1 Dec | 2.3: Optuna runner, LightGBM objective, then network objective | prepare the `abl_*` files (models chosen on 3 Dec) and the history-length comparison helper | 3.2: `evaluation/profile.py` (test it on constant velocity) | LightGBM tuning (Optuna); start 3.4 figures on validation |
| 1–2 Dec | tune the network of this machine | tune / train the networks on the other machines (`trajair tune`, then `trajair train --seeds 1 2 3`) | aggregate the new runs; classical refit when `model.joblib` is missing | 3.4 figures |
| 3 Dec | — | — | **2.5 together**: choose the 1–2 ablation models on validation (P2 records it); 3.1 after the human decision | 3.4 with test results |
| 4–5 Dec | — | Phase 4 runs (with Giovani) | profiling on the reference M5; tables | ablation figures; 3.5 if time |

## Rules for everyone

- **Setup on each machine:** `uv sync`, `uv run trajair download-data`, `uv run trajair prepare-data`. The cache fingerprint must be `004a082091d43b0a`, with the counts above. The cache is never committed.
- **One branch per step** (`step-<id>-<slug>`), small PRs, merge fast; `git pull --rebase` on `main` every morning.
- Before a PR: `uv run pytest` (green) and `uv run ruff check . && uv run ruff format .` (clean). Code, comments, docstrings and commit messages in English; Google-style docstrings (ruff enforces them).
- **Test set:** never evaluate on test before step 3.1 (`test_unlocked: true` in `main.yaml`, decided by a human and recorded in Appendix D). `trajair evaluate --split test` refuses otherwise.
- **Never commit** `data/`, `runs/**/last.pt`, `runs/**/predictions/`, `*.joblib`. Do commit run folders (`config.yaml`, `meta.json`, `history.csv`, `eval/`, `figures/`, `best.pt` of networks, `model.json`), tuned `configs/models/*.yaml`, `runs/tune_*/`, `runs/optuna_*/study.db`.
- **Never edit another person's run folder**, and never a completed one (a new configuration is a new run; `--force` only when the group agrees).
- **Data protocol is frozen** (`configs/data.yaml`, `EDA_FINDINGS.md`). Changing it means updating both and Appendix D in the same PR.
- **Shared files** (small, additive edits only, then resolve conflicts by keeping both sides):
  - `models/__init__.py`: one line per model in `MODEL_CLASSES` (adds the networks, P3 the classical models);
  - `tuning/spaces.py`: P3 adds `GRIDS` entries, the Optuna spaces;
  - `cli.py`: replaces the Optuna branch of `tune`, P2 the `aggregate` and `profile` stubs, P3 the `figures` stub. Put the logic in your own module and keep the handler in `cli.py` to a few lines;
  - `config.py`: P1 adds the noise fields to `TrainConfig` (and to every deep model YAML, otherwise loading fails);
  - `docs/EXECUTION_PLAN.md`: tick only your own steps; append decisions at the end of Appendix D.
- Whenever you take a decision the plan does not cover, write it in Appendix D (date · decision · why) in the same PR.

## Networks (2.2): the contract, for reference

### 2.2 Model zoo

**Build** one `nn.Module` per network, with this contract (the rest is already handled by `models/network.py`):

```python
class GRUModule(nn.Module):
    def __init__(self, n_features: int, obs_len: int, n_points: int, **params): ...
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, obs_len, n_features), already standardised
        # return offsets in km: (B, n_points, 3) or (B, 3 * n_points)
    def analytical_flops(self) -> int:  # only if FlopCounterMode cannot count the module
        ...
```

Register each with one line in `models/__init__.py`:

```python
from trajair_forecasting.models.network import network_forecaster
from trajair_forecasting.models.gru import GRUModule
MODEL_CLASSES = {..., "gru": network_forecaster(GRUModule)}
```

`params` are the `params` of `configs/models/<name>.yaml` (passed as keyword arguments). The current YAMLs use: MLP `num_layers, hidden_size, dropout`; GRU `num_layers, hidden_size, dropout`; Transformer `d_model, num_heads, num_layers, ff_mult, dropout`. If you need another parameter (for example the head width), add it to the YAML and to Appendix A / D. The search spaces are in EXECUTION_PLAN Appendix A.

**Architecture notes** (EXECUTION_PLAN 2.2, PROJECT_PLAN §3.3):

- MLP: flatten → `num_layers` × (Linear, ReLU, Dropout) → Linear to `3 * n_points`.
- GRU: Linear F → `hidden_size`, `nn.GRU(batch_first=True, num_layers, dropout if num_layers > 1)`, last hidden state → small MLP head → `3 * n_points`. FLOPs: `FlopCounterMode` counts it (the forward pass runs with gradients enabled); the hand count `2 · 3 · h · (in + h)` per layer and step is used as a test reference.
- Transformer: Linear F → `d_model`; a learned `[CLS]` vector prepended (sequence of `obs_len + 1` tokens); a learned position embedding of `obs_len + 1` positions; `nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model, num_heads, ff_mult * d_model, dropout, batch_first=True, norm_first=True), num_layers, enable_nested_tensor=False)` + a final `LayerNorm`; **no mask**; `[CLS]` output → MLP head → `3 * n_points`. `num_heads` must divide `d_model`.

**Tests** (`tests/test_models_networks.py`): output shape for `(B, 11, 8)`; parameter count (`network_forecaster(Module)(params, context).n_params()`); FLOPs via `flops_per_sample()` (counter for MLP / Transformer, analytical for GRU); shuffling the 11 input steps changes the Transformer output (eval mode, fixed seed); forward on CPU and on MPS if available. Build a context with `ModelContext(names, np.zeros(8), np.ones(8), 12, 10, 11)` (see `tests/test_trainer.py`, which also shows a tiny module and how to train it on the synthetic week).

**Try it on real data:** `uv run trajair train --experiment main --models mlp --seeds 1` (temporarily lower `max_epochs` in the YAML for a quick check, then restore it before committing anything). The run folder shows `history.csv`, `figures/val_windows_epoch_*.png` (watch the "turning" panel) and `eval/val/metrics.json`. Delete scratch runs before committing (`runs/main/<net>/`).

## P1 — Network runs and ablations

### Phase 4 implementation (start now; runs on 4–5 Dec)

Ablations run on the 1–2 models chosen in 2.5, 3 seeds, same protocol. One experiment file per ablation in `configs/experiments/` (copy `main.yaml`, change `name`, `models`, `overrides`; `name` must equal the file name). `trajair prepare-data --experiment <name>` builds the needed caches; `trajair train --experiment <name>` runs them.

- **`abl_wind`** (never cut): `overrides: {data.features: [dpos, pos]}`. Nothing to implement.
- **`abl_neighbor`**: `overrides: {data.neighbor_features: true}` (13 features per step, already built by the cache). Report also the alone / with-traffic split (P3).
- **`abl_noise`**: the trainer already has an `augment` hook (`NetworkForecaster.augment`, `fit_network(augment=...)`), receiving **raw** batches `(inputs, offsets)` on the device. Write `training/augment.py`: add Gaussian noise to the observed positions (`x, y, z` columns of every step, plus the position at `t − obs_len` implied by the first displacement), **recompute the displacements** from the noisy positions, and shift the target offsets by the noise of the last position (the future itself is not noised). Levels from `EDA_FINDINGS.md` (D-noise): σ per horizontal axis 1.7 / 3.5 / 6.9 m, vertical 1.0 / 2.0 / 4.0 m. You need a training setting for it: add fields to `TrainConfig` (`config.py`, e.g. `noise_xy_km`, `noise_z_km`; 0 = off) and to every deep model YAML, and make `train_network` (`training/runner.py`) set `model.augment` when they are non-zero (today nothing sets it, so augmentation is off). One experiment file per level (`abl_noise_1`, `abl_noise_2`, `abl_noise_3`) is the simplest.
- **`abl_hist`**: `overrides: {data.obs_len: 30}` and `60`: one file each (`abl_hist30`, `abl_hist60`). The Transformer's position embedding must follow `obs_len` (it does if you size it with the constructor argument). Evaluation must use the **common windows valid for 60 s**, aligned by `window_id` (also for the 11 s model): add a helper that filters predictions / targets to the ids present in the 60 s cache before `compute_metrics` (decide with P2 where the comparison table is produced).

## Tuning (2.3), for reference

### 2.3 Hyperparameter search

**What exists:** `tuning/search.py` (grid search: the pattern to follow, including `_write_params` to rewrite a model YAML) and the `tune` handler in `cli.py`, which today only knows grid models.

**Build** `tuning/optuna_search.py`:

- A generic runner: `optuna.create_study(direction="minimize", sampler=TPESampler(seed=0), pruner=MedianPruner(n_warmup_steps=5), storage=f"sqlite:///runs/optuna_{model}/study.db", study_name=model, load_if_exists=True)`; `study.optimize(objective, n_trials=args.trials)`; at the end write the best values into `configs/models/<model>.yaml` (model hyperparameters in `params`, training ones such as `lr` / `batch_size` in `train`), and save `optuna.visualization.matplotlib.plot_optimization_history` and `plot_param_importances` to `report/figures/optuna/<model>/history.png` and `importances.png`.
- **LightGBM objective** (for P3's tuning, by 1 Dec): build the model with `build_model("lightgbm", params, context)`, `fit(train, val, None)`, return the validation ADE (as in `grid_search`). Space (Appendix A): `num_leaves` 15–255, `learning_rate` 0.01–0.2 (log), `min_child_samples` 10–200, `feature_fraction` 0.5–1.0, `lambda_l2` 1e-3–10 (log).
- **Network objective:** trial config = the model's `RunConfig` with the sampled values, `seed = 0`, and `dataclasses.replace(config.train, max_epochs=60, patience=8, …)`; a **light run** (`config.yaml`, `meta.json` with `trial_number`, `history.csv`; no checkpoints, no predictions); train with `model.fit(train, val, record, checkpoints=False, figures=False, epoch_callback=callback)` where the callback does `trial.report(row["val_ade"], epoch)` and raises `optuna.TrialPruned` when `trial.should_prune()`; return `model.outcome.best_val_ade`. Spaces in Appendix A (Transformer: `num_heads` must divide `d_model`: sample `d_model` first, then `num_heads` among the valid values).
- **Light-run folders:** `RunRecord` always writes to `runs/<experiment>/<model>/seed_<k>` and checks that experiment / model / seed match the config. The simplest change is an optional `run_dir` argument to `RunRecord` (you own `registry/run.py`) so trials go to `runs/optuna_<model>/trial_<nnn>/`; add a test.
- Wire the `tune` handler: grid models → `grid_search` (unchanged), Optuna models → your runner.

**Run** `uv run trajair tune --model <net> --trials 20` on the agreed machine; commit the tuned YAML, `runs/optuna_<model>/study.db` (and the light runs if small) and the two figures.

### 2.4 Final training (P1) and 2.5 choice of the ablation models (P2)

- Once a network is tuned, run `uv run trajair train --experiment main --models <net> --seeds 1 2 3` on its machine (`--dry-run` first). Interrupted runs resume by themselves; a changed config gives a conflict (never `--force` a finished run without the group).
- Commit the run folders (with `best.pt`, without `last.pt` / predictions).
- 2.5: with P2's `trajair aggregate --experiment main` (validation only), choose the 1–2 best networks by mean validation ADE (both if within one standard deviation). Record the choice in Appendix D.

## P2 — Evaluation and operations

### 3.1 Test evaluation and 3.2 profiling

- **3.1** only after the human decision: set `test_unlocked: true` in `configs/experiments/main.yaml`, record it in Appendix D, then `uv run trajair evaluate --experiment main --split test`. `evaluate_run` already works for every model; networks load `best.pt`; classical models need their `model.joblib` (local only) — P3's `load` refits them when the file is missing.
- **3.2** `evaluation/profile.py` + the `profile` handler, run **on the reference M5 only**: for each completed run of an experiment, rebuild the model (`build_model` + `load`, as in `evaluate_run`), then time `predict` at batch 1 and batch 1,024, on CPU and on MPS (classical models on CPU only; for networks set `model.device`): 20 warm-up calls, then the median of 200 calls (batch 1) or 50 calls (batch 1,024). FLOPs: networks already have `flops_per_sample` in `meta.json` (step 2.1); Ridge analytical `2 × 68 × 36`; constant velocity analytical; k-NN and LightGBM `null`. Write a `profile` block with `record.update_meta(profile={...})` (allowed on completed runs) including `reference_machine` (`utils/env.machine_info()`).

### 3.3 Aggregation and tables (`trajair aggregate`)

`evaluation/aggregate.py` + the `aggregate` handler. Inputs only from run folders: `list_runs(experiment)`, `load_run(path)`, `record.meta`, `record.read_metrics("val" / "test")`. Write `results/<experiment>_runs.csv` (one row per run) and `results/<experiment>_summary.csv` (per model: mean ± std over seeds, global and per week, validation and test), plus LaTeX tables in `report/tables/` (`DataFrame.to_latex` works: `jinja2` is installed). Never edit these files by hand: regenerate them.

## P3 — Classical models and figures

### 1.5 Ridge, k-NN, LightGBM (milestone 30 Nov)

**Build** `models/classical.py` with three `Forecaster` subclasses (`family = "classical"`), and register them (`"ridge": Ridge, …`). `trajair train` then handles everything (fit, save, validation metrics, run folder).

- **Flattened input (68 features):** the 11 steps × the 6 movement / position features + the wind once: `np.concatenate([X[:, :, :6].reshape(n, 66), X[:, -1, 6:8]], axis=1)`. Use `self.context.feature_index([...])` instead of hard-coded columns if you want to stay safe with feature variants.
- **Ridge:** standardise first (`self.context.standardise(X)`, decided in Appendix D), then flatten; `sklearn.linear_model.Ridge(alpha)` on `Y.reshape(n, 36)`; `predict` reshapes to `(n, 12, 3)` float32. Grid in `tuning/spaces.py`: `"ridge": {"alpha": [10 ** e for e in np.linspace(-3, 3, 13)]}` (write plain floats). Then `uv run trajair tune --model ridge`.
- **k-NN:** standardised 68 features; `KNeighborsRegressor(n_neighbors, weights, n_jobs=-1)`; grid `{"n_neighbors": [1, 3, 5, 10, 20, 50], "weights": ["uniform", "distance"]}`.
- **LightGBM:** raw values (trees ignore scale) + hand-crafted features at `t`: horizontal speed `hypot(dx, dy)`, heading `atan2(dy, dx)` as sine and cosine, climb rate `dz`, turn rate (wrapped heading difference between the last two steps), distance and bearing to the origin (runway end at (0, 0)) from `x, y`. **One regressor per output (36)**, your own loop (not `MultiOutputRegressor`) so that each uses early stopping on the validation windows (`lightgbm.train(..., valid_sets=[...], callbacks=[lightgbm.early_stopping(50)])`); `deterministic=True`, fixed `seed`, `verbose=-1`. Tuned with the Optuna runner of step 2.3 (20 trials; if too slow, 10 trials or a lower `num_boost_round` cap — Appendix B).
- **save / load:** `joblib.dump` to `run_dir / "model.joblib"` (git-ignored). Because the file is local only, make `load` refit when it is missing (3.1 needs it on other machines): e.g. raise `FileNotFoundError` in `load` and handle it in `evaluate_run` by fitting on the training windows (coordinate with P2), or keep the training windows reachable from the model.
- **Tests** (`tests/test_classical.py`): flattening shapes; Ridge recovers the coefficients of a synthetic linear problem; predict shape / dtype; save–load round trip. `tests/synthetic.py` gives a small synthetic week if you want an end-to-end test (see `tests/test_constant_velocity.py`).

### 3.4 Figures (`trajair figures`) and 3.5 (optional)

`viz/plots.py` + the `figures` handler; every figure from saved predictions / metrics with `evaluation/metrics.py` (no re-run). List in EXECUTION_PLAN 3.4 (error by horizon — the central figure —, accuracy vs latency, horizontal vs vertical, alone vs traffic, learning curves from `history.csv`, qualitative flights, Optuna plots from step 2.3, per week). Predictions are not in git: regenerate them on your machine with `trajair evaluate --split <split>` (networks from the committed `best.pt`). Use the runway segment `(0, 0)–(1.46, 0)` km (`training/figures.py: RUNWAY_KM`). 3.5 (scene bootstrap of test ADE, 1,000 resamples) only if Phase 3 ends early. In Phase 4, one bar chart per ablation (mean ± std vs the main model).

## Contact points and decisions to take together

- **30 Nov / 1 Dec:** merges the networks (2.2), then the Optuna runner with the LightGBM objective (2.3) → P3 tunes LightGBM, P1 tunes / trains networks.
- **3 Dec:** 2.5 choice of the ablation models (validation only); test unlock (human decision, Appendix D).
- **4 Dec:** ablation files and the noise / history-length code (P1) before the runs.
- Open design points: the refit of classical models when `model.joblib` is missing (P2 + P3); where the `abl_hist` common-window comparison is computed (P1 + P2).

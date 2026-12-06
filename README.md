# TrajAir Forecasting

Where will a small aircraft be in the next two minutes? From the last 11 seconds of its track and the surface wind, we forecast its position every 10 s up to 120 s ahead, around Pittsburgh–Butler Regional Airport, an airfield with no control tower. Seven models are compared under one protocol, from constant-velocity physics to a Transformer encoder, and are then combined into ensembles and tested with staged ablations. A replay app shows their predictions on real traffic.

*Deep Learning module (2IA-3A-DL), IMT Mines Alès · Anne Faury, Richard Chalmers, Sami Nfifi, Giovani Mambrim Leme · December 2026*

**▶ [Demo video](https://youtu.be/2X7luB0-uuU)** · **📄 [Report (PDF, 15 pages)](report/TrajAir_Forecasting_Report.pdf)** · **🖥 [Slides (PDF)](slides/TrajAir_Forecasting_Slides.pdf)**

## Table of contents

- [TrajAir Forecasting](#trajair-forecasting)
  - [Table of contents](#table-of-contents)
  - [1. The problem](#1-the-problem)
  - [2. Results at a glance](#2-results-at-a-glance)
  - [3. Course requirements](#3-course-requirements)
  - [4. Data](#4-data)
  - [5. Task and evaluation protocol](#5-task-and-evaluation-protocol)
  - [6. Models](#6-models)
  - [7. Results](#7-results)
    - [7.1 Main comparison (test set)](#71-main-comparison-test-set)
    - [7.2 Which differences are real?](#72-which-differences-are-real)
    - [7.3 Error by horizon and cost](#73-error-by-horizon-and-cost)
    - [7.4 Ablations: does more information help?](#74-ablations-does-more-information-help)
    - [7.5 Comparison with published results](#75-comparison-with-published-results)
  - [8. Demo: replay application](#8-demo-replay-application)
  - [9. Installation](#9-installation)
  - [10. Reproducing the results](#10-reproducing-the-results)
  - [11. Repository structure](#11-repository-structure)
  - [12. Engineering notes](#12-engineering-notes)
  - [13. Limitations and future work](#13-limitations-and-future-work)
  - [14. References](#14-references)

More detail: [the report](report/TrajAir_Forecasting_Report.pdf) (method and analysis) and [docs/EDA_FINDINGS.md](docs/EDA_FINDINGS.md) (every data decision, with its numbers and figures).

## 1. The problem

**Setting.** Most general-aviation airfields have no control tower. Pilots separate themselves by sight, by position reports on a shared radio frequency, and by flying a standard *traffic pattern*: a rectangle of legs around the runway, flown with left turns at our airport. The surface wind decides which runway direction is in use, and so on which side of the runway the pattern lies. Knowing where each aircraft will be in the next two minutes would support collision alerts for pilots, and safe yielding by drones and future air taxis that share this airspace.

**Why it is hard.** Straight-line extrapolation works for a few seconds. It fails as soon as an aircraft turns onto the next leg, climbs out or descends to land, and these flights follow no filed plan.

**The question.** *Under the same inputs and the same evaluation, how far does each family of models go (physics, classical machine learning, dense, recurrent and attention networks), and at what cost?*

![Pipeline](docs/figures/pipeline.png)

## 2. Results at a glance

On the test set (147,485 windows, 233 scenes never used for any choice): 

- **Learning divides the error of physics by almost three:** average displacement error (ADE) goes from 1.835 km (constant velocity) to 0.673 km (MLP).
- **The learned models reach a plateau.** The MLP and LightGBM are tied; the GRU and the Transformer are slightly worse (+0.010 km, a real but small difference). Reading the 11 s in order or with attention brings no gain over a dense network.
- **Ensembles are the only clear gain:** averaging the three networks and LightGBM gives 0.646 km, 4% better than the MLP. The same ensemble without the wind input gives 0.638 km.
- **More information does not help.** Longer histories (30 or 60 s), the nearest aircraft, noise augmentation and larger re-tuned networks give no gain. The models are limited by what their input cannot tell, chiefly *when* the pilot will turn.
- **Cost is not a constraint here.** Every single model answers for one aircraft in under 3 ms on a laptop CPU, and the best ensemble in about 5 ms.
- **Against the literature,** our single prediction is more accurate than the best-of-5 score of the published TrajAirNet (0.78 km).

## 3. Course requirements

Each discussion point of the brief has a section of the report and a home in the code.

| Requirement (brief) | Where it is answered | Code |
|---|---|---|
| Contextualise and present the problem | Report §1 | — |
| Define the problem in the field's terminology | Report §2 | [`data/windows.py`](src/trajair_forecasting/data/windows.py) |
| Define the evaluation methodology | Report §3 | [`evaluation/`](src/trajair_forecasting/evaluation/), [`data/splits.py`](src/trajair_forecasting/data/splits.py) |
| Describe and analyse the dataset and its preparation | Report §4, [EDA_FINDINGS.md](docs/EDA_FINDINGS.md) | [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb), [`data/`](src/trajair_forecasting/data/) |
| Types of model best suited; selection from the state of the art | Report §5 | [`models/`](src/trajair_forecasting/models/) |
| Adaptations of existing models | Report §5 (Transformer from words to seconds, multi-output LightGBM, offset targets) | [`models/transformer.py`](src/trajair_forecasting/models/transformer.py), [`models/classical.py`](src/trajair_forecasting/models/classical.py) |
| Implementations and training tricks | Report §6 | [`training/`](src/trajair_forecasting/training/), [`tuning/`](src/trajair_forecasting/tuning/) |
| How training phases were managed (TensorBoard) | Report §6: our own run registry, learning curves and Optuna studies instead of TensorBoard | [`registry/`](src/trajair_forecasting/registry/), `runs/` |
| Compare the models and analyse the results | Report §7 | [`results/`](results/), [`report/tables/`](report/tables/), [`report/figures/`](report/figures/) |
| Example of use of a trained model (optional) | Report §8 | [`demo/`](demo/) |
| Recommendations | Report §9 | — |
| **Deliverables:** code to reproduce the results, report (≤ 15 pages), slides | This repository; [§10](#10-reproducing-the-results); [report PDF](report/TrajAir_Forecasting_Report.pdf) | |

## 4. Data

**TrajAir** ([KiltHub, DOI 10.1184/R1/14866251](https://doi.org/10.1184/R1/14866251); [project page](https://theairlab.org/trajair/)) records 111 days of traffic at Pittsburgh–Butler Regional Airport (KBTP, United States) between September 2020 and April 2021. It contains ADS-B positions recorded by a receiver at the airfield, and the surface wind of the airport's METAR weather reports. The authors' preprocessing kept the aircraft within 5 km of the airfield and below 6,000 ft, converted positions to a runway frame in km, projected the wind onto the runway axes, resampled the tracks to 1 Hz and split each week's scenes 70/30 into `train` and `test` folders.

We use the four curated weeks of the benchmark, as the published models do:

| Week | Period | Scenes (train folder) | Train windows | Val. windows | Test windows |
|---|---|---:|---:|---:|---:|
| `7days1` | Sep. 2020 | 233 | 27,288 | 24,200 | 68,864 |
| `7days2` | Mar. 2021 | 155 | 12,115 | 9,160 | 28,660 |
| `7days3` | Jan. 2021 | 115 | 12,402 | 11,763 | 18,836 |
| `7days4` | Apr. 2021 | 141 | 15,829 | 11,883 | 31,125 |
| **Total** | | **644** | **67,634** | **57,006** | **147,485** |

The data are **not** in the repository: `uv run trajair download-data` fetches the four weeks (about 640 MB) and checks every file. The exploratory analysis ([notebook](notebooks/01_eda.ipynb), [findings](docs/EDA_FINDINGS.md)) fixed the data decisions:

- **Frame and wind:** positions are in km with `x` along runway 08/26, and the wind decides the runway in use (take-off and landing rolls go against it in 97.9% of cases). Mirroring tracks for augmentation is therefore excluded: it would create right-hand patterns that do not exist here.
- **Ground windows:** a window is dropped only if the aircraft is on the ground for all of its 132 s, parked or taxiing, which is 2.0% of windows. Take-offs and landings stay.
- **Altitude:** `z` is barometric altitude, whose ground level drifts by 244 m between days. Targets and metrics are offsets, in which a daily shift cancels, so `z` is used as given.
- **Check against the benchmark:** our constant-velocity baseline reproduces the published value within 2.7%.

## 5. Task and evaluation protocol

| | |
|---|---|
| **Input** | One **window**: the last 11 s of the aircraft's track (per-second displacement Δx, Δy, Δz and position x, y, z) and the surface wind (w<sub>x</sub>, w<sub>y</sub>). No model sees anything else; each reads the window in the form its family needs ([§6](#6-models)) |
| **Output** | 12 positions, every 10 s from t+10 to t+120 s, predicted at once as **offsets** from the last observed position |
| **Metrics** | ADE (mean distance over the 12 points) and FDE (distance at 120 s), in km; error per horizon, horizontal vs. vertical, per week, alone vs. with traffic within 2 km; parameters, FLOPs, training time and latency |

- **Splits by scene.** Two consecutive windows share 131 of their 132 seconds, so windows are never split at random: whole scenes go to training, validation or test. The authors' test folders are kept, and validation is 15% of each week's training scenes.

  ![Scenes and windows](docs/figures/scenes_and_windows.png)

- **Locked test set.** The test set stayed locked in the configuration (`test_unlocked: false`) until every model, hyperparameter and ensemble had been chosen on validation. It was then evaluated once, and no choice was changed afterwards.
- **Uncertainty.** Each network is trained with 3 seeds. Every number also gets a 95% interval from 1,000 bootstrap resamples of whole scenes. Two models are compared *in pairs* on the same windows: a difference is called real when its interval excludes zero.

## 6. Models

Each rung of the ladder adds one capability, so that the comparison says what each capability brings. All models read the same window, each in the form its family needs, and return the same 12 × 3 offsets.

| Model | Family | Reads | What it tests |
|---|---|---|---|
| Constant velocity | physics | last 3 displacements | the reference learning must beat, and the anchor to the literature |
| Ridge | linear | 68 flattened features | a linear map of the same inputs |
| k-NN | non-parametric | 68 flattened features | do similar pasts have similar futures? |
| LightGBM | gradient-boosted trees | 68 + 7 hand-crafted features (speed, heading, climb and turn rates, distance and bearing to the runway) | the strongest classical model on tabular data |
| MLP | dense network | 11 × 8, flattened | non-linear capacity, without any notion of order |
| GRU encoder | recurrent network | 11 × 8 sequence | reading the seconds in order, with a memory |
| Transformer encoder | attention | 11 × 8 sequence | every second attending to every other ([CLS] token, learned positions, pre-norm, no causal mask) |

![GRU vs Transformer](docs/figures/gru_vs_transformer.png)

**Ensembles** (`configs/ensembles.yaml`): the plain average of trained runs, with equal weight per model. Members are trained independently and fixed in advance, and no weight is fitted, so an ensemble's validation score is as honest as a single model's. Seven ensembles were built: three member sets × {seed 1, 3 seeds}, plus the best composition with the models trained without wind.

**Training** (networks): AdamW, gradient clipping, learning-rate warm-up then halving on plateau, early stopping on validation ADE, and resumable checkpoints. Hyperparameters were searched with Optuna (20 trials, median pruning), or with grids for Ridge, k-NN and constant velocity. All final runs were trained on Apple M5 Pro laptops (MPS).

## 7. Results

### 7.1 Main comparison (test set)

ADE and FDE in km; networks are the mean ± standard deviation over 3 seeds. The 95% interval is over resampled scenes. Latency is one call for one aircraft on the CPU of an Apple M5 Pro.

| Model | ADE | 95% interval | FDE | Parameters | CPU latency |
|---|---:|---:|---:|---:|---:|
| Constant velocity | 1.835 | 1.796–1.868 | 4.202 | 0 | 0.004 ms |
| Ridge | 0.970 | 0.934–1.023 | 1.714 | 2,484 | 0.03 ms |
| k-NN | 0.735 | 0.699–0.782 | 1.419 | — | 1.37 ms |
| LightGBM | 0.674 | 0.638–0.722 | 1.363 | 2.9 M (leaves) | 2.51 ms |
| MLP | 0.673 ± 0.002 | 0.637–0.722 | 1.337 | 589 k | 0.07 ms |
| GRU | 0.683 ± 0.008 | 0.644–0.734 | 1.343 | 1.26 M | 0.37 ms |
| Transformer | 0.684 ± 0.003 | 0.646–0.735 | 1.337 | 157 k | 0.25 ms |
| **Ensemble: networks + LightGBM** (3 seeds) | **0.646** | 0.610–0.693 | **1.297** | sum of members | 4.6 ms |
| Ensemble: same, without wind | 0.638 | 0.601–0.684 | 1.285 | sum of members | 6.1 ms |

The other five ensembles are in [`results/main_summary.csv`](results/main_summary.csv) (0.650–0.659 km). Every number above is taken from the generated tables in [`results/`](results/).

### 7.2 Which differences are real?

Paired differences on the same test windows (A − B, negative means A is better):

| Comparison | Δ ADE (km) | 95% interval | Real? |
|---|---:|---:|---|
| Best ensemble − MLP | −0.027 | −0.031 … −0.023 | yes |
| MLP − LightGBM | −0.001 | −0.009 … +0.007 | no |
| GRU − MLP | +0.010 | +0.005 … +0.015 | yes |
| Transformer − MLP | +0.011 | +0.004 … +0.019 | yes |
| Without wind − with wind (each model) | −0.011 to −0.020 | all exclude 0 | yes |

### 7.3 Error by horizon and cost

![Error by horizon](report/figures/results/error_by_horizon.png)

Learned models beat physics from the first point on. At 10 s, constant velocity is already 0.098 km off, against 0.048–0.079 km for the learned models; at 120 s, the gap is 4.20 km against 1.34–1.42 km. After 30 s, the error of every learned model grows almost linearly: the models know the usual paths, but not when the next turn will happen. Cost does not rule out any model, since every one answers far below the one second between two positions.

### 7.4 Ablations: does more information help?

![Ablations](report/figures/ablations/ablations.png)

The factors were tested in stages on LightGBM and the three networks, under a decision rule fixed before running: a gain of at least 0.005 km, larger than the seed spread. Every variant is compared with its reference on the same 47,263 validation windows (63 scenes):

- **No help from more information:**
  - a longer history (30 or 60 s) brings nothing to the networks;
  - the nearest aircraft hurts the MLP (−0.021 km) and the Transformer (−0.017 km);
  - noise augmentation changes nothing beyond ±0.003 km;
  - larger re-tuned networks, with more inputs, do not help either.
- **Wind:** removing it is the only change that helped every model: on these windows it passes the rule for the GRU (+0.019 km) and the Transformer (+0.008 km), and on the test set it improves all four models. Its useful content is the runway in use, which could be given explicitly. The raw value also identifies the period of a flight, which the models can fit instead.
- **LightGBM:** small gains (+0.004 to +0.008 km) from a longer history, the nearest aircraft or no wind, at the edge of the uncertainty.

### 7.5 Comparison with published results

Published TrajAir results are *best of 5*: of five predictions, the one closest to the truth is kept, which requires knowing the future. Constant velocity makes five identical guesses, so it is the exact anchor.

| Model | Scored on | ADE (km) | FDE (km) |
|---|---|---:|---:|
| Constant velocity (published) | best of 5 (identical) | 1.86 | 4.21 |
| Transformer-TF | best of 5 | 1.76 | 4.13 |
| STG-CNN | best of 5 | 1.26 | 2.50 |
| TrajAirNet | best of 5 | 0.78 | 1.55 |
| ASCENT | best of 5 | 0.35 | 0.58 |
| Constant velocity (ours) | 1 prediction | 1.835 | 4.202 |
| Best ensemble (ours) | 1 prediction | 0.646 | 1.297 |

Our single prediction beats the best-of-5 of TrajAirNet, STG-CNN and Transformer-TF. Only ASCENT, which predicts five futures with their probabilities, is ahead, and on a metric that favours it.

## 8. Demo: replay application

**▶ [Watch the demo](https://youtu.be/2X7luB0-uuU)**

```bash
uv run streamlit run demo/app.py        # opens http://localhost:8501, works offline
```

The app replays real test flights. At each instant it shows what each model predicted for the next two minutes, from the last 11 s only, against what the aircraft really did:

- **Map:** the past track (dark line), the true future (blue dashes) and the predictions (coloured lines; constant velocity in grey dots), with the wind and the other aircraft.
- **Guided tour:** five test flights, each with a short explanation:
  1. a 180° turn, where physics continues straight and the learned models turn;
  2. a take-off and climb;
  3. training circuits (touch-and-go laps of the traffic pattern);
  4. a straight flight, where physics wins;
  5. a hard case, where no single prediction can know what the pilot will do.
- **Side panels:** speed, altitude, climb rate, traffic within 2 km, the errors of the current window, its altitude profile and its error at each horizon; a 3D view of the same instant.
- **Wind "what if":** sliders change the wind and re-run the models on CPU.
- **Other tabs:** the results, ablations and data of the report, read from `results/*.csv`.
- **Plan B:** `uv run python -m demo.prepare` exports one animated scene as a standalone HTML file that opens without Python or a network.

The app only reads the project's outputs, so its numbers are the report's. On a fresh clone, the networks predict from their committed checkpoints and the classical models are refitted in memory. The ensemble appears once its predictions exist. On a new machine, regenerate them first:

```bash
uv run trajair evaluate --experiment main --split test   # members' predictions, from the committed runs
uv run trajair ensemble --split test                     # the ensembles, from those predictions
uv run python -m demo.prepare                            # optional: precompute everything and export the Plan B HTML
```

## 9. Installation

Requirements: [uv](https://docs.astral.sh/uv/), Python 3.12 (installed by uv), macOS or Linux (Windows is not tested). A GPU is optional: CUDA, then Apple MPS, then CPU are picked automatically.

```bash
git clone https://github.com/Giovanipt2/TrajAir-Forecasting.git && cd TrajAir-Forecasting
uv sync                                  # environment from uv.lock
uv run trajair download-data             # the four TrajAir weeks into data/ (~640 MB), checked file by file
uv run trajair prepare-data              # window cache from configs/data.yaml (data/cache/)
uv run streamlit run demo/app.py         # the replay app
```

## 10. Reproducing the results

Everything goes through one command-line entry point, `trajair` (`uv run trajair --help`). Tuned hyperparameters are already in `configs/models/`, and the trained runs (configs, metrics, histories and network checkpoints) are in `runs/`. Each step can therefore be re-run on its own:

```bash
# Hyperparameter search (optional: results already in configs/models/)
uv run trajair tune --model transformer --trials 20

# Training: start, skip finished runs and resume interrupted ones automatically
uv run trajair train --experiment main --models constant_velocity ridge knn lightgbm
uv run trajair train --experiment main --models mlp gru transformer --seeds 1 2 3
uv run trajair train --experiment main --models gru --seeds 1 2 3 --dry-run   # what would run / skip / resume

# Evaluation from the best checkpoints (the test split needs test_unlocked: true)
uv run trajair evaluate --experiment main --split val
uv run trajair evaluate --experiment main --split test

# Ensembles from the members' saved predictions (nothing is trained)
uv run trajair ensemble --split val
uv run trajair ensemble --split test

# Latency and FLOPs (reference machine: Apple M5 Pro)
uv run trajair profile --experiment main

# Tables, intervals and figures of the report
uv run trajair aggregate --experiment main      # results/*.csv + report/tables/*.tex
uv run trajair intervals                        # 95% scene-bootstrap intervals, paired comparisons, ablation gains
uv run trajair figures --experiment main        # report/figures/

# Staged ablations (unattended; never touches the main experiment)
uv run python scripts/run_ablations.py
```

**Run registry.** Each run lives in `runs/<experiment>/<model>/seed_<k>/`: the resolved `config.yaml`, `meta.json` (machine, versions, commit, data fingerprint, parameters, FLOPs, timings), `history.csv`, `eval/<split>/metrics.json`, `checkpoints/best.pt` for networks, and `train.log`. A command run twice skips completed runs and resumes interrupted ones. It refuses a changed configuration unless `--force` is given. Predictions (`predictions/*.parquet`), `last.pt` and LightGBM's `model.joblib` stay local, because they are large and can be regenerated.

**Determinism.** The validation draw, seeds, Optuna samplers and bootstrap resamples are fixed. Results tables and figures are regenerated by the commands above; nothing in `results/`, `report/tables/` or `report/figures/` is edited by hand.

## 11. Repository structure

```
├── configs/
│   ├── data.yaml                windows, splits, filters, features (the data protocol)
│   ├── experiments/             main.yaml (test lock) and one file per ablation
│   ├── models/                  tuned hyperparameters of the seven models
│   └── ensembles.yaml           the seven ensembles and their members
├── src/trajair_forecasting/
│   ├── cli.py                   the `trajair` command line
│   ├── config.py                typed configuration (dataclasses) and validation
│   ├── data/                    download, scene loader, features, windows, splits, cache
│   ├── models/                  constant velocity, Ridge, k-NN, LightGBM, MLP, GRU, Transformer
│   ├── training/                trainer, early stopping, augmentation, per-epoch figures
│   ├── tuning/                  grid and Optuna search, search spaces
│   ├── registry/                run folders, checkpointer, run state
│   ├── evaluation/              metrics, evaluation, ensembles, profiling, aggregation, intervals
│   ├── viz/                     report figures
│   └── utils/                   device selection, seeding, I/O, environment
├── demo/                        Streamlit + Plotly replay app and Plan B export
├── notebooks/01_eda.ipynb       exploratory data analysis
├── scripts/                     run_ablations.py (staged ablation driver), make_submission.py (course archive, < 50 MB)
├── runs/                        trained runs (configs, metrics, histories, checkpoints)
├── results/                     generated result tables (CSV)
├── report/                      main.tex, references.bib, generated tables and figures, final PDF
├── slides/                      the defence slides (PDF)
├── docs/                        EDA findings (data decisions with numbers) and diagrams
├── tests/                       309 tests (synthetic data, no download needed)
├── data/                        TrajAir weeks and window cache (downloaded, git-ignored)
└── pyproject.toml, uv.lock      dependencies and the `trajair` entry point
```

## 12. Engineering notes

```bash
uv run pytest                                  # 309 tests, about 20 s, on synthetic data
uv run ruff check . && uv run ruff format --check .
```

- **One interface for all models:** fit, predict offsets, save, load. Training, evaluation, ensembles and profiling are written once for all seven models.
- **Typed configuration:** every value is in `configs/*.yaml`, loaded into frozen dataclasses and checked; an unknown key or an invalid value is rejected.
- **Fast training:** the whole training set stays on the device, and batches are drawn by index, without loading workers.
- **Metrics from saved predictions only**, with the functions of `evaluation/metrics.py`, so every table and figure can be recomputed without re-running a model.
- **Platform fixes:**
  - On macOS, LightGBM and PyTorch each load their own OpenMP runtime, which crashes when both are active in one process. LightGBM is capped at one thread (`LGBM_SetMaxThreads`).
- **Stack:** PyTorch, scikit-learn, LightGBM, Optuna, pandas/pyarrow, matplotlib, Streamlit and Plotly; no TensorBoard, Lightning or experiment-tracking service.

## 13. Limitations and future work

**Limitations:**
- one airport and one runway, with test scenes drawn from the same weeks as training;
- wind from hourly reports, and no flight intent or aircraft type;
- altitude that drifts between days;
- three seeds per network, and ablation conclusions drawn on 63 validation scenes;
- a single prediction per window, scored with metrics that average over ambiguous futures.

**Next steps:**
- **Multimodal output:** several futures with their probabilities, trained with a winner-takes-all loss as in ASCENT. This would also make our numbers directly comparable with the published best-of-5.
- **A loss closer to the metric:** Euclidean distance or smooth L1 instead of squared error.
- **Better inputs:** an explicit runway-in-use input instead of the raw wind, and altitude corrected with the airport's altimeter setting.
- **Wider scope:** interaction models once the output is multimodal, and fine-tuning on other airports (TartanAviation).

## 14. References

- J. Patrikar, B. Moon, J. Oh, S. Scherer. *Predicting Like a Pilot: Dataset and Method to Predict Socially-Aware Aircraft Trajectories in Non-Towered Terminal Airspace* (TrajAirNet). ICRA 2022.
- J. Patrikar et al. *TrajAir: A General Aviation Trajectory Dataset.* Carnegie Mellon University, KiltHub, 2021. DOI [10.1184/R1/14866251](https://doi.org/10.1184/R1/14866251).
- A. Prutsch, D. Schinagl, H. Possegger. *ASCENT: Transformer-Based Aircraft Trajectory Prediction in Non-Towered Terminal Airspace.* ICRA 2026.
- F. Giuliari, I. Hasan, M. Cristani, F. Galasso. *Transformer Networks for Trajectory Forecasting.* ICPR 2020.
- A. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017. · K. Cho et al. *Learning Phrase Representations using RNN Encoder–Decoder.* EMNLP 2014.
- G. Ke et al. *LightGBM.* NeurIPS 2017. · L. Grinsztajn, E. Oyallon, G. Varoquaux. *Why do tree-based models still outperform deep learning on tabular data?* NeurIPS 2022.
- B. Lakshminarayanan, A. Pritzel, C. Blundell. *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.* NeurIPS 2017. · A. Krogh, J. Vedelsby. *Neural Network Ensembles, Cross Validation, and Active Learning.* NIPS 1994.
- B. Efron. *Bootstrap Methods: Another Look at the Jackknife.* Annals of Statistics, 1979.

The full list (28 entries) is in [`report/references.bib`](report/references.bib).

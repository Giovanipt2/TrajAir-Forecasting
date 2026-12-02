# TrajAir project plan: forecasting aircraft trajectories around a non-towered airport

We will teach models to predict where a small aircraft will be over the next 2 minutes, given only its last 11 seconds of flight and the wind. The data are real tracks recorded around an airport with no control tower. The project's real question is a comparison: how much do we gain at each step from simple physics, to classical machine learning, to deep learning, to deep learning that understands sequences, and at what computational cost?

This document explains what we are building and why. Training details (code structure, checkpoints, step-by-step execution) are defined in [EXECUTION_PLAN.md](EXECUTION_PLAN.md).

## At a glance

- **Task.** Supervised regression: trajectory forecasting, one aircraft at a time.
- **Data.** TrajAir, ADS-B tracks recorded at Pittsburgh–Butler Regional Airport (KBTP), United States. Already cleaned and resampled to 1 point per second by its authors.
- **Input → output.**
  - In: 11 seconds of an aircraft's track (1 point per second) plus the wind.
  - Out: its position at 10 s, 20 s, …, 120 s ahead (12 points).
- **Models (7):** constant velocity (physics); Ridge, k-NN and LightGBM (classical ML); MLP; GRU; Transformer.
- **Main metrics:** average and final position error in km (ADE and FDE), plus cost: parameters, FLOPs, training time and inference time.
- **Afterwards:** four ablations (run in stages on all four tied models) and ensembles of the trained models.
- **Demo:** a web app that replays real traffic around the runway and shows, second by second, what each model predicts.
- **Key dates:** defense on 7 December at 9 am; full submission (code, report, slides) the same day by 23:59.

![Project pipeline: data → 7 models → evaluation and demo](figures/pipeline.png)

*Project pipeline: data → 7 models → evaluation and demo.*

Every model receives exactly the same input window and returns the same 12 points, so any difference in error or cost comes from the model alone.

## 1. The problem we are solving

### The real-world setting

**General aviation (GA)** is all civil flying except scheduled airline service: small private planes, flight schools, business aircraft. According to the dataset's authors, more than 90% of the roughly 220,000 civil aircraft registered in the United States are GA aircraft.

Many GA flights operate at **non-towered airports**. There, no air traffic controller tells anyone what to do: pilots announce their own position by radio, watch for other aircraft, and anticipate what others will do next. The busiest and riskiest part of this airspace is the area right around the airport, where aircraft are low, close to each other and making decisions quickly. This is also where future drones are expected to share the sky with crewed aircraft.

Predicting where each aircraft will be in the next minute or two is the basic building block for:

- conflict-alert systems for pilots;
- autonomous aircraft that must fit into human traffic.

### Why trajectories here have structure

Aircraft do not move randomly near an airport. They follow a **traffic pattern**, a standard rectangle flown around the runway. At KBTP, every turn in the pattern is to the left, for both runway directions.

- **Upwind leg:** a departing aircraft takes off and climbs straight out.
- **Crosswind leg:** it turns left and flies perpendicular to the runway.
- **Downwind leg:** it turns left again and flies parallel to the runway, in the opposite direction.
- **Base leg:** another left turn.
- **Final:** the last left turn lines it up with the runway to land.
- **Joining the pattern:** aircraft arriving from outside enter at a 45° angle to the downwind leg.

Aircraft take off and land into the wind, so **the wind decides which runway direction is in use**, and therefore which side of the airport the pattern is on. That is the main reason wind is one of our inputs.

### Why it is hard, and why machine learning helps

A simple physics rule ("keep flying in a straight line at the current speed") works for a few seconds but fails badly at 1–2 minutes, because aircraft turn, climb and descend as they fly the pattern. When and where they turn depends on:

- where they are relative to the runway;
- the pilot's choices;
- other traffic.

A model that learns these patterns from thousands of real flights should anticipate the turns that physics cannot.

### The problem in the field's terminology

- **Trajectory forecasting:** a case of **multi-step forecasting of a multivariate time series** (several variables over time, predicted several steps ahead).
- **Supervised regression:** the label of each example is the real future of that same track, a set of continuous coordinates. This is not classification.
- **Agent:** each aircraft. The term comes from the trajectory-prediction literature.
- **Observation horizon / prediction horizon:** how much past the model sees (11 s) and how far ahead it predicts (120 s).
- **Agent-centric vs. joint prediction:** predicting each aircraft on its own, or all aircraft together with their interactions. **We use agent-centric** (section 3 explains why).
- **Unimodal vs. multimodal prediction:** one predicted future, or several plausible futures with probabilities ("turns now" vs. "continues straight"). Our main models are unimodal.
- **Context:** information that is not the trajectory itself. Here, the wind.

### The question our project answers

**How much do we gain at each step of the modelling ladder, and what does each step cost?**

1. From physics to classical machine learning.
2. From classical machine learning to deep learning.
3. From a plain neural network to networks that understand sequences (GRU, Transformer).
4. Between the two sequence models: recurrence vs. attention.

Whatever the answer, including "deep learning barely helps", it is a result we can defend.

## 2. The dataset: TrajAir

TrajAir is a set of plain text files. Each file is a **scene**: a stretch of time with at least one aircraft near the airport. Each line says where one aircraft was during one second, and what the wind was.

### Where the data come from

- **Who and where:** the AirLab at Carnegie Mellon University (CMU) recorded it at Pittsburgh–Butler Regional Airport (KBTP), a single-runway, non-towered airport about 16 km north of Pittsburgh.
- **When:** 111 days of traffic between 18 September 2020 and 23 April 2021, recorded every day from 1 am to 11 pm. Days with downtime, repairs or bad weather with no traffic are excluded.
- **Positions:** an ADS-B receiver on the airport. ADS-B is a system in which aircraft broadcast their own satellite-based position. Aircraft without it appear through TIS-B, which rebroadcasts their radar-based position.
- **Wind:** METAR weather reports from the airport's automatic weather station, attached to each point by the nearest timestamp.
- **License:** CC BY 4.0. We can use and cite it freely.

### What the authors already did for us

The released "processed" files already include these steps. **We do not need to redo them.**

- corrupt and duplicate points removed;
- only aircraft below 6,000 ft above sea level and within 5 km of the runway end kept;
- positions converted to a local frame in km: origin at one end of the runway, x along the runway, y across it, z = altitude;
- wind converted to two components in m/s: along the runway (headwind) and across it (crosswind);
- every track resampled to exactly 1 point per second. The dataset page says cubic interpolation; the released code uses linear interpolation and fills gaps of up to 60 s. We note this in the report.
- tracks cut into scenes;
- scenes randomly split 70% train / 30% test.

### Folder structure

There are five data folders: `111_days` (everything) and `7days1` to `7days4` (four separate weeks of continuous data, from different months). Each has the same layout:

```
7days1/
  processed_data/
    train/   1.txt, 4.txt, ...   (70% of the scenes, randomly drawn)
    test/    2.txt, 3.txt, ...   (30% of the scenes)
  raw_data/
    09-18-20_adsb/1.csv          (one raw receiver file per day)
    ...
weather_data/  weather.csv      (METAR for the whole period)
```

| Download | Size | Do we use it? |
| --- | --- | --- |
| 7days1.zip | 35.8 MB | yes |
| 7days2.zip | 18.4 MB | yes |
| 7days3.zip | 18.9 MB | yes |
| 7days4.zip | 21.8 MB | yes |
| 111\_days.zip | 300.7 MB | no (it may overlap with the four weeks, which would risk leaking test data) |
| weather\_data.zip | 1.2 MB | no (wind is already inside the processed files) |

Only `processed_data` is used. `raw_data` would only matter if we redid the preprocessing. The data stay outside our submission zip (50 MB limit); the report gives the download link and a download script.

### What one scene file looks like

This is the example published by the authors.

| Frame | Aircraft ID | x (km) | y (km) | z (km) | windx (m/s) | windy (m/s) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 10620674 | 1.3407 | 0.0026 | 0.3353 | 0.0 | 0.0 |
| 1 | 10620674 | 1.3135 | 0.0021 | 0.3353 | 0.0 | 0.0 |
| 2 | 10620674 | 1.2863 | 0.0017 | 0.3353 | 0.0 | 0.0 |
| … | … | … | … | … | … | … |
| 405 | 10620674 | −3.8946 | 1.5872 | 0.9751 | 0.0 | 0.0 |

**How to read it:**

- At first, the aircraft moves about 27 m per second (≈ 98 km/h) along the runway (y ≈ 0) at constant altitude. It looks like a take-off run.
- About 400 s later, it is almost 4 km from the origin and 640 m higher.
- When several aircraft share a scene, their lines are interleaved second by second.

| Column | Type | Unit | Meaning | How we use it |
| --- | --- | --- | --- | --- |
| Frame | integer, time index | seconds (1 Hz); the clock does not restart at each scene, so only differences matter | the scene's clock | to build windows; never a model input |
| Aircraft ID | identifier | — | which aircraft. It is very likely the aircraft's 24-bit ICAO address written in decimal (10620674 = A20F02 in hexadecimal) | to separate tracks; never a model input, or the model would memorise specific planes |
| x | continuous | km | position along the runway | model input |
| y | continuous | km | position across the runway | model input |
| z | continuous | km | altitude (converted from feet) | model input |
| windx | continuous, piecewise constant | m/s | wind along the runway | model input (and tested without it) |
| windy | continuous, piecewise constant | m/s | wind across the runway | model input (and tested without it) |

### Four words to keep apart: scene, track, segment, window

- **Scene (one file).** A continuous period with at least one aircraft in the area. The authors' code starts a new file whenever more than 1 second passes with no aircraft at all. A scene may contain one aircraft or several, entering and leaving at different times. Two scenes never overlap in time.
- **Track.** The sequence of positions of one aircraft inside one scene. Tracks have different lengths: an aircraft appears when it enters the 5 km area and disappears when it leaves or lands.
- **Segment.** A stretch of consecutive seconds of a track. An aircraft can disappear for a while and reappear in the same scene (a gap); each gap cuts its track into one more segment. Example: an aircraft present from second 0 to 400 and again from 521 to 900 is one track and two segments. The training folders hold 1,441 tracks and 1,778 segments.
- **Window (one training example).** One aircraft at one moment t, always inside a single segment. It needs 132 consecutive seconds (t−11 to t+120):
  - the 11 input steps (t−10 to t); each carries the displacement since the previous second, so the first one also needs the position at t−11;
  - the next 120 seconds, of which we keep one point every 10 s (12 points), which are the target.

**How many windows does a segment give?** We slide the window along the segment; it never crosses a gap, otherwise a "one-second displacement" would really span the whole gap. The **skip** is how many seconds we move between two consecutive windows. A segment of 300 s gives 300 − 132 + 1 = 169 windows with skip = 1, or 34 with skip = 5. A segment shorter than 132 s gives none.

**We train every model with skip = 5, and validate and test with skip = 1.** Our data exploration shows why: the information is in the number of segments (289 to 752 per week in the training folders), not in near-identical windows one second apart. At the median speed of about 35 m/s, windows 5 s apart are still ~175 m apart and cover every phase of every flight, while training becomes five times cheaper (this matters most for LightGBM, which trains 36 models per run). Using the same skip for every model means no model "sees more data" than another, and validation and test use every window (skip = 1), identical for all models.

![Scenes and windows (schematic, not to scale)](figures/scenes_and_windows.png)

*Scenes and windows (schematic, not to scale).*

### How we split the data, and why it matters

- **One model, trained on all four weeks together.** We train on the union of the four `train` folders (1,778 segments, 1,441 tracks) and evaluate on each week's `test` folder, reporting results per week and for all weeks together. Training one model per week, as the original paper does, would leave a network as few as ~245 segments (7days3), penalising deep learning for lack of data. Our numbers are not directly comparable to the published learned models anyway (see "best of 5" in 3.5), so more training data is worth more than an identical protocol.
- **Test set:** the official `test` folder of each week. It is touched only once, at the very end.
- **Validation set:** 15% of the scenes in each week's `train` folder (pooled across the four weeks), drawn at random with a fixed seed. It is used to choose hyperparameters and to stop training at the right time.

**Why we split by whole scenes, never by individual windows.** Suppose we drew loose windows at random for validation. Window t would go to validation, but windows t−1 and t+1 would stay in training. The model would already have seen 131 of the 132 seconds of that flight, including the very future it is supposed to predict. Validation error would look excellent because the model memorised the flight, not because it can forecast. We would then pick the wrong hyperparameters and stop training at the wrong moment. Keeping every window of a scene on the same side removes this leak. It is exactly how the authors built their official test split.

### What we still need to measure (first exploration notebook)

- number of scenes, aircraft and windows per week;
- how often two or more aircraft fly at the same time (this tells us how much ignoring interactions costs);
- the traffic-pattern density map (top view), our main introduction figure;
- distributions of altitude, speed, climb rate, turn rate and wind;
- data quality: share of interpolated points, aircraft taxiing or parked on the ground, jumps in position;
- whether z is barometric or GPS altitude: in the example above, an aircraft apparently on the ground has z = 0.335 km (1,100 ft).

Two decisions will be taken from this exploration, before any training:

- the rule for removing ground segments (taxiing is a different problem);
- the noise level used in the data-augmentation ablation (possible ablation if we have time - section 4).

### Limitations of the dataset

- **One airport, one runway.** Nothing guarantees the models transfer to other airports.
- **A 5 km cylinder.** Tracks start and end at its edge, not necessarily at take-off or landing.
- **Coarse wind.** It changes only when a new weather report is issued, so it is nearly constant within a window.
- **Interpolated gaps.** Missing data of up to 60 s were filled with straight lines.
- **Barometric altitude.** `z` is the transponder's pressure altitude, computed with the standard pressure setting, so its ground level moves with the day's air pressure (by about 240 m across our days). We use it as given, like the published work: targets and metrics are offsets and are not affected, only the absolute `z` input is blurred. Correcting it with the METAR altimeter setting is future work (`docs/EDA_FINDINGS.md`, EDA-4).
- **No intent information.** No aircraft type, radio calls or flight plan.
- **An "easy" official test.** Test scenes come from the same days as training scenes (same weather, same runway in use). Generalisation across months is a harder question (optional extension in section 4).

## 3. How we model the problem

Every model solves exactly the same task: read one window of 11 seconds and output 12 future positions. This section defines that input and output precisely, then explains which models we chose, what each one is there to measure, and how we evaluate them.

### 3.1 Input and output

| What | Shape | Content |
| --- | --- | --- |
| Input X | 11 × 8 | 11 seconds (t−10 … t, one per second) × 8 numbers per second: the movement since the previous second (Δx, Δy, Δz), the absolute position (x, y, z) and the wind (along and across the runway) |
| Target Y | 12 × 3 | where the aircraft will be at t+10 s, t+20 s, …, t+120 s, written as the offset from its last observed position: p(t+10j) − p(t) |
| Final prediction | 12 × 3 | absolute positions in km: last observed position + predicted offsets |
| Classical models (Ridge, k-NN, LightGBM) and the MLP | flat vector → 36 | the same window flattened into one row (they do not "see" order), the same 36 output numbers |

All inputs are standardised (mean 0, standard deviation 1) using statistics computed on the training set only. The targets stay as offsets in km, without standardisation, as in the TrajAirNet code: they are already of order 1, and dividing every output by the same constant would not change what the networks learn, whereas a separate scale per output would make a 1 km error at 10 s weigh about 70 times more than at 120 s, against the metrics (ADE, FDE).

### 3.2 The design choices behind this input and output

**Why predict offsets instead of absolute positions?** The model only has to learn "where do I go from here", a small number centred on zero. That makes training more stable. Turning offsets back into positions is a single addition, done independently for each of the 12 points, so an error on one point does not spill onto the next.

**Then why do absolute positions stay in the input?** Because near an airport, the future depends on **where** the aircraft is, not only on how it is moving. Picture two aircraft flying in the same direction at the same speed:

- one is on the downwind leg, about to turn onto base;
- the other is passing 4 km away.

The first will turn left within seconds; the second probably keeps going straight. With movement alone, the model could not tell them apart. In technical terms, the problem is **not translation-invariant**: the runway is a fixed point in the world. The current state of the art on this dataset (ASCENT) uses the same idea: motion expressed relative to the aircraft, plus its global position as extra context.

**Why 11 dense seconds in, but only one point every 10 s out?**

- **Comparability.** These are the settings of the official benchmark (11 s observed, 120 s predicted, one point every 10 s), so our numbers are on the same scale as published results.
- **Dense input.** Recent dynamics (speed, turn rate, climb rate) are measured from differences between consecutive points. One point per second gives 10 such differences.
- **Sparse output.** A small aircraft does not change direction abruptly within 10 s, so the points in between add little. Predicting 12 points (36 numbers) instead of 120 points (360 numbers) keeps the model simpler and the metric identical to the literature.

**Why predict all 12 points at once, instead of one after another?** Each model reads the window once and outputs all 36 numbers together. This is the "direct" forecasting strategy. The alternative is to predict one step, feed it back in and repeat ("iterative" or "autoregressive"). In time-series forecasting, the iterative strategy tends to accumulate errors over long horizons (Zeng et al., 2023), and the best published models on TrajAir also produce the whole future in one pass.

**Why ignore interactions between aircraft?** Most of what determines an aircraft's next two minutes is already in its own window: how it moves, where it is relative to the runway, which runway is in use. Interactions matter in specific cases, such as extending a leg to keep spacing behind another plane; the original paper shows such examples. We keep the model simple and **measure** what this costs (section 3.4), and we test a simple neighbour feature as an ablation (section 4).

### 3.3 The model ladder: what each model is there to measure

We compare seven models. Each step up the ladder answers one question.

| Model | Family | In one sentence | Question it answers |
| --- | --- | --- | --- |
| Constant velocity | physics, no learning | keeps flying in a straight line at the current speed and climb rate | how far does pure and "naive" physics get us? |
| Ridge | classical ML, linear | a weighted sum of the inputs, with a penalty against extreme weights | can a linear rule learned from data beat physics? |
| k-NN | classical ML, by example | finds the most similar windows in the training set and averages their futures | does looking up similar past flights work? (a baseline in the original paper) |
| LightGBM | classical ML, tree ensemble | hundreds of small decision trees, each correcting the previous ones, using hand-crafted features | how far does the strongest classical model go? |
| MLP | deep learning, dense | a neural network on the flattened window, with no notion of order | does deep learning beat classical ML on the same flat input? |
| GRU encoder | deep learning, recurrent | reads the 11 seconds in order and keeps a running memory | does reading the window as a sequence help? |
| Transformer encoder | deep learning, attention | lets every second look directly at every other second | is attention better than recurrence here, and at what cost? |

**Physics and classical ML**

- **Constant velocity** is the reference every paper on this dataset reports. Any model that cannot beat it is useless.
- **Ridge** is interesting because constant velocity is itself a linear function of the inputs. Ridge can reproduce it and improve on it (for instance by averaging the last few seconds), but it cannot learn "turn left here": that rule depends on position in a non-linear way. The gap between Ridge and the neural networks measures the value of non-linearity.
- **k-NN** predicts by copying the futures of the most similar training windows. It is simple and intuitive, and the original paper reports a nearest-neighbour baseline.
- **LightGBM** is a fast gradient-boosted tree library. Tree ensembles are still the reference on medium-sized tabular data (Grinsztajn et al., 2022), so it is the most honest classical opponent. It predicts one number at a time, so we train one model per output number (36), using scikit-learn's `MultiOutputRegressor`. Trees struggle to compute angles and distances from raw coordinates, so we give it hand-crafted features: speed, heading (sine and cosine), climb rate, turn rate, and distance and angle to the runway. **This echoes the course:** manual feature extraction (classical ML) against features learned from raw data (deep learning).

**Deep learning**

The two sequence models follow the same recipe as BERT in the course: an **encoder** reads the input and summarises it into a vector, and a small **MLP head** turns that summary into the 36 output numbers. Only the encoder differs.

![GRU encoder vs. Transformer encoder in our project](figures/gru_vs_transformer.png)

*GRU encoder vs. Transformer encoder in our project.*

- **MLP.** A plain network on the flattened window. It is cheap, and it isolates the effect of "neural network" from the effect of "understands sequences".
- **GRU encoder.** A GRU (gated recurrent unit) reads the window one second at a time and updates a memory vector at each step. Two learned gates decide how much of the old memory to keep and how much to replace. Its final memory is the summary of the flight so far. It is lighter than the LSTM seen in class and, on sequences as short as ours (11 steps), usually performs the same.
- **Transformer encoder.** Each second becomes a **token**, like a word in NLP. Instead of a word-embedding table, its 8 numbers are projected linearly into a vector. Three details matter:
  - **A learned position embedding** is added to each token. Self-attention on its own ignores order; without this signal, shuffling the 11 seconds would give the same result.
  - **A \[CLS\] token.** We add a 12th, learned token at the start, as in BERT. Its input is the same for every window, so whatever it outputs must have been gathered from the 11 real seconds through attention. That output is the summary passed to the MLP head. The ViT paper reports that \[CLS\] and averaging the tokens perform similarly, so we fix \[CLS\] and do not tune this choice.
  - **No causal mask.** GPT-style models hide future tokens so that each position cannot see the answer it must predict. Here, all 11 input seconds are in the past and the future lives only in the target, so nothing needs hiding. Every second may look at every other second, as in BERT. We use the "pre-norm" layer arrangement (LayerNorm before each sub-layer, plus a final LayerNorm), which trains more stably (Xiong et al., 2020).

**Why these two deep architectures.** Both are central to the course and to the trajectory literature.

- Recurrent networks (LSTM, GRU) were the standard trajectory models for years.
- Transformers took over: a plain Transformer that predicts each pedestrian independently, with no interaction model, topped the TrajNet benchmark (Giuliari et al., 2020).
- On TrajAir itself, the TrajAirNet authors preferred a temporal convolution (TCN) over LSTMs, and the state of the art (ASCENT) is a Transformer.

Comparing recurrence and attention on the same data is therefore a meaningful question.

**Why we do not reimplement the published models.** TrajAirNet combines four components outside the core of the course: a TCN, a graph attention network, a conditional variational autoencoder (CVAE) and physics integration. ASCENT is recent and multimodal. We cite their results as context (below) instead of reproducing them.

**What has already been achieved on this dataset.** Averages over the four weeks, with 11 s observed and 120 s predicted. All values are "best of 5" (see 3.4); lower is better.

| Model | Approach | ADE / FDE (km) |
| --- | --- | --- |
| ASCENT (Prutsch et al., ICRA 2026) | Transformer with 5 learned "mode queries" | 0.35 / 0.58 |
| TrajAirNet (Patrikar et al., ICRA 2022) | TCN + context CNN + graph attention + CVAE | 0.78 / 1.55 |
| STG-CNN | spatio-temporal graph CNN | 1.26 / 2.50 |
| Transformer-TF | the original Transformer applied to trajectories | 1.76 / 4.13 |
| Constant velocity | physics | 1.86 / 4.21 |
| Nearest neighbour | look-up in the training set | 2.76 / 2.49 |

Two lessons for our design:

- Transformer-TF, a model built for pedestrians and used without adaptation, barely beats physics. Adapting the model to the domain (what to predict, how to represent position) matters as much as the architecture.
- ASCENT's ablations show that expressing motion relative to the aircraft helps, which supports our offset target.

### 3.4 How we keep the comparison fair

The technical setup is defined in [EXECUTION_PLAN.md](EXECUTION_PLAN.md). These are the principles every model follows.

- **Same data for everyone:** same training windows (skip = 5), same validation scenes, same test windows.
- **Same objective for the networks:** mean squared error (MSE) on the offsets in km (standardised inputs, unscaled targets).
- **Tuning without touching the test set.** Hyperparameters are chosen on validation only, with Optuna (an automatic search library): 20 configurations per network. Each configuration is scored on the pooled validation set, which mixes the four months, so the chosen setup does not depend on a single week. Classical models get an equivalent search (Ridge's penalty, the number of neighbours, LightGBM's tree settings).
- **Luck is measured, not ignored.** Each network is trained with 3 random seeds, all with the same tuned configuration, and we report mean ± standard deviation. If two models differ by less than this spread, we call it a tie.
- **Training is visible.** Training stops when validation error stops improving (early stopping). Everything is logged by our own lightweight tracking code in plain files (CSV and JSON): every metric at every epoch, for training and validation, and, every 5 epochs, a figure of the predictions on 4 fixed validation flights, so we can literally watch a network learn to turn. Training can be interrupted and resumed at any point, and evaluation always uses the best checkpoint, never the last one.
- **No data augmentation that breaks the problem.** Mirroring or rotating tracks looks like free extra data, but it would create right-hand traffic patterns or runways in the wrong place. The only augmentation we consider is small position noise, tested as an ablation (section 4).

### 3.5 How we evaluate

**Accuracy metrics** (all in km, lower is better):

| Metric | What it measures | Why |
| --- | --- | --- |
| ADE (average displacement error) | the 3D distance between predicted and true position, averaged over the 12 future points | the standard metric of the field and of this benchmark |
| FDE (final displacement error) | the same distance at the last point only (t + 120 s) | long-range error, the hardest part |
| Error by horizon | ADE at each of the 12 points (10 s, 20 s, …, 120 s) | shows from which horizon each model starts beating physics |
| Horizontal vs. vertical error | distance in (x, y) and error in altitude, separately | a model can be good on the map and bad on altitude, or the reverse |
| Error alone vs. with traffic | ADE on windows where the aircraft is alone in its scene vs. windows with other aircraft around | measures what ignoring interactions costs us |

```latex
\mathrm{ADE} = \frac{1}{N\,T}\sum_{i=1}^{N}\sum_{j=1}^{T}\big\lVert \hat p^{\,i}_{j} - p^{\,i}_{j}\big\rVert_2 \qquad \mathrm{FDE} = \frac{1}{N}\sum_{i=1}^{N}\big\lVert \hat p^{\,i}_{T} - p^{\,i}_{T}\big\rVert_2 \qquad (T = 12)
```

**Cost metrics**, all measured on the same machine (one MacBook M5 Pro):

- number of parameters;
- FLOPs per prediction (floating-point operations, a hardware-independent measure of compute);
- training time;
- inference time per prediction, both one at a time and in batches, on CPU and on the Apple GPU;
- model file size.

**A caveat on comparing with published numbers: "best of 5".** TrajAirNet and ASCENT predict 5 possible futures per example, and their metric keeps only the one closest to the truth (minADE₅). Their own evaluation code does exactly this. Our main models make a single prediction (K = 1). The minimum of 5 guesses is always at least as good as any single guess, so comparing our numbers directly to theirs would be unfair to us. Therefore:

- our models are compared **with each other**, with one prediction each;
- published numbers are cited only as context, clearly labelled "best of 5";
- for constant velocity, all 5 guesses are identical, so its published number is directly comparable to ours. It is a useful sanity check of our pipeline.

**How results will be presented:**

- **Main table:** model × (ADE, FDE, parameters, FLOPs, training time, inference time), for each week and for all weeks together, ± spread across seeds.
- **Uncertainty:** every number comes with its spread over the 3 training seeds and a 95% interval over resampled scenes (flights); differences between models are tested in pairs.
- **Error-by-horizon plot:** one line per model. The central figure of the report.
- **Accuracy vs. cost plot:** ADE against inference time. Shows the best trade-off.
- **Qualitative examples:** 5 real test flights, the same for every model, chosen by a fixed rule rather than by hand: a straight, a turning, a climbing and a descending flight, plus one where every model fails (top view and altitude profile).
- **Error analysis:** where the errors concentrate (climbs, descents, turns, alone vs. with traffic).

**Our hypotheses (to be tested, not results):**

- constant velocity is hard to beat for the first 10–20 s but far off at 120 s;
- the gain of deep learning grows with the horizon;
- GRU and Transformer end up close, because 11 steps is a short sequence;
- errors are higher when other aircraft are around.

Any outcome is a valid, defensible result.

## 4. After the main comparison: ablations, ensembles, demo and discussion

Ablations were planned for the 1 or 2 best models of the main comparison, so as not to retrain everything for each question. All four main candidates (LightGBM, MLP, GRU, Transformer) ended within about one standard deviation of each other, so the ablations were run on all four, in stages (EXECUTION_PLAN Phase 4). "Best" is decided on **validation** error, never on the test set, otherwise the test set would influence our choices. Each ablation follows the same protocol as the main comparison (same windows, 3 seeds, all four weeks pooled).

### 4.1 The four ablations

| # | Ablation | What changes | Question | What we expect |
| --- | --- | --- | --- | --- |
| 1 | Wind | remove the 2 wind features | does wind help? | a small effect: wind barely changes within a window, but it signals which runway is in use |
| 2 | Position noise (data augmentation) | add small random noise to the observed positions during training | does robustness to measurement noise improve accuracy? | uncertain; we have many windows, so the gain may be small |
| 3 | History length | 11 s → 30 s → 60 s of observed past | does seeing more of the past help, and does the Transformer benefit more than the GRU? | longer history should help with long manoeuvres; attention may handle long sequences better |
| 4 | Nearest neighbour aircraft | add, at each second, the position of the closest other aircraft relative to ours (Δx, Δy, Δz, distance), with zeros and a flag when nobody is around (8 → 13 features per second) | does a simple notion of surrounding traffic help? | an improvement mainly on the "with traffic" windows |

**Two of them need special care.**

- **Noise.** The noise is added to the observed positions, and the movement features are then recomputed from those noisy positions so the input stays consistent. The future is not noised, but the target offset is measured from the noisy last position, because in real use the model only knows the measured position. Noise is applied during training only, at 2–3 levels chosen from the real jitter measured during data exploration. The level must stay well below the distance an aircraft travels in one second, or it would erase the speed information.
- **History length.** A 60 s history needs segments of at least 181 s (61 positions for 60 displacements, plus 120 s ahead), so some short segments drop out. To keep the comparison fair, all history lengths are evaluated on the same set of test windows: those valid for the longest history.

### 4.2 Ensembles of the trained models

Added on 1 December, after the ablations: instead of training new models, we combine the ones already trained.

**Why.**
- The ablations showed that our models are limited by the information in their input, not by their size.
- The gap between training and validation error is variance: with about 1,100 training segments, each run learns slightly different details.
- Averaging several runs cancels part of that variance, with no new training.

**What.**
- An ensemble predicts the average of its members' predicted positions.
- Six ensembles of the main runs: three member sets (the three networks; the networks + LightGBM; the networks + LightGBM + k-NN) × two member choices (seed 1 of each network, or its three seeds).
- A seventh ensemble has the composition of the best one (the three seeds of each network + LightGBM) with the runs trained **without wind** (ablation 1). It tells whether the two gains add up.
- Each model weighs the same: its seeds are averaged first.
- No weight is learned, and the members are fixed in advance (seed 1, not the best seed on validation). The validation score of an ensemble is therefore as honest as a single model's.

**Why the members are trained separately.**
- The standard "deep ensemble" trains its members independently, from different random starts, and averages them. That is exactly what our three seeds are.
- Training the members jointly, through the averaged output, makes them compensate for each other. They then lose the diversity that makes averaging work.

**How we read the result.**
- For squared errors, the ensemble's error is the members' average error **minus** their diversity (how much they disagree).
- This explains why a new member helps or hurts:
  - LightGBM brings diversity at a similar error, because trees and networks err in different places;
  - k-NN brings diversity too, but also a larger error.

**Cost.** An ensemble costs the sum of its members at inference. It appears in the accuracy vs. cost plot next to the single models.

**Questions it answers.**
- Does combining models beat every single model?
- Are different model families worth more than more seeds?
- Is the gain worth the extra cost?

### 4.3 The demo

A small local web app (Streamlit + Plotly) that replays real traffic around KBTP and shows what each model predicts.

- **Pre-computed predictions.** Before the defence, a script runs every model on selected test scenes, for every aircraft and every second, and saves the predicted trajectories. The app only reads this file, so every model is perfectly synchronised and nothing heavy runs during the presentation.
- **What the audience sees:**
  - a top view around the runway;
  - each aircraft's past track, its true future (dashed) and each model's predicted next 2 minutes in a different colour;
  - an altitude profile;
  - a play button that advances time second by second, so predictions visibly correct themselves as the aircraft flies.
- **Extras:**
  - a "what if" wind control: the only part that runs a model live, on the current window;

A wording point for the presentation: the models are not flying the aircraft. Each second, they receive the **real** past track and say where they think it will go.

### 4.4 Discussion points for the report and the defence

These come out of the design itself and are worth stating explicitly:

- **Leakage through overlapping windows,** and why we split by scene.
- **"Best of 5" vs. single prediction:** why published numbers are not directly comparable to ours.
- **Augmentations that break the domain:** mirroring would create right-hand traffic patterns that do not exist at KBTP.
- **Hand-crafted vs. learned features:** classical ML with engineered features against deep learning on raw inputs.
- **Accuracy vs. cost:** whether a small model is "good enough" for a real-time alert system.
- **The cost of ignoring interactions,** measured with the alone / with-traffic split and ablation 4.
- **A data discrepancy:** the dataset page says cubic interpolation, the released code uses linear.
- **Barometric altitude:** what it is, how much its ground level moves between days, why targets and metrics are unaffected, and the altimeter correction (checked against the published pattern altitude) as future work.
- **Variance vs. information:** the ensembles remove part of the error, mostly at short horizons (−10% at 10 s, −3% at 120 s on validation). The long-horizon error, *when* the aircraft turns, is not in the input, so no average removes it.
- **Two remedies for the same variance:**
  - removing the wind makes each model better;
  - but it also makes the models more alike: their diversity falls by about a fifth;
  - so the ensemble of the wind-free models gains little over the main one. Both remedies remove variance, so their gains overlap rather than add up.
- **Future work, not tested:**
  - predicting several futures with probabilities: a K-mode head trained with a winner-takes-all loss, as in ASCENT, which would also make our numbers comparable with the published "best of 5";
  - a training loss closer to the metric: Euclidean distance or smooth L1 instead of MSE.
- **A written hypothesis, not tested:** generating the 12 points one at a time (autoregressive decoding) is unlikely to beat predicting them all at once here, because errors accumulate and the literature points the other way.

## 5. How the project covers the professor's requirements

Every point the professor asked the report to discuss has a home in this plan. The table doubles as our checklist before submission.

| Report requirement (professor's wording) | Where it lives in this plan | What we will show |
| --- | --- | --- |
| Contextualize and present the problem | §1 | non-towered airports, traffic patterns, why trajectory forecasting matters for safety and drones |
| Define the problem according to the terminology of the field | §1 (terminology) | trajectory forecasting as multi-step multivariate time-series regression; agents, horizons, agent-centric vs. joint, unimodal vs. multimodal, context |
| Define the evaluation methodology | §2 (splits), §3.4, §3.5 | training on all four weeks with results per week and global, validation by scene (and why), ADE/FDE, error by horizon, alone vs. with traffic, cost metrics, the "best of 5" caveat |
| Describe and analyze the dataset, and the preparation work | §2 | origin, folder and file structure, scenes/tracks/windows, what was already preprocessed, our windowing, standardisation and ground-segment rule, exploration figures, limitations |
| Identify and discuss the types of model best suited (approaches, architecture adaptations, fine-tuning) | §3.3, §4.2 | the model ladder from physics to attention; recurrence vs. attention; fine-tuning across months as an extension |
| Motivate the selection of models, e.g. using the state of the art | §3.3 | published TrajAir results; Transformers on trajectories (Giuliari et al.); TCN vs. LSTM in TrajAirNet; ASCENT; trees on tabular data (Grinsztajn et al.) |
| Discuss the adaptations of existing models | §3.1–3.3 | the Transformer from NLP to trajectories (seconds as tokens, linear projection instead of word embeddings, \[CLS\] summary, no causal mask, regression head instead of softmax); offset target + absolute position; LightGBM made multi-output; hand-crafted features |
| Discuss the implementations and training tricks | §3.4 (+ [EXECUTION_PLAN.md](EXECUTION_PLAN.md)) | standardisation, early stopping, resumable checkpoints, Optuna search on the pooled validation set, 3 seeds, domain-safe augmentation |
| Discuss how training phases were managed (TensorBoard) | §3.4 | every metric at every epoch, learning curves, prediction figures every 5 epochs, Optuna study history; logged by our own tracking code instead of TensorBoard (more control, figures generated reproducibly) |
| Compare models and analyse results | §3.5, §4.1, §4.2 | main table, error-by-horizon plot, accuracy vs. cost plot, qualitative flights, error analysis, four ablations, ensembles |
| Propose an example of use of a trained model (optional) | §4.3 | the replay web app, with the wind "what if" control and the 3D view |
| Provide recommendations | §4.4 (+ results) | which model for which need (accuracy vs. latency), from which horizon deep learning pays off, the value of interactions and more data, multimodal prediction as next step |

### Submission requirements (from the course)

- **Defence on 7 December at 9 am:** 15 minutes per group plus questions. Slides are allowed; a demo is encouraged.
- **Submission by 7 December, 23:59,** as a single zip named `[2IA-3A-DL] NAME_1 - NAME_2 - ... .zip`, under 50 MB, containing:
  - the source code and what is needed to reproduce our results;
  - the report (maximum 15 pages);
  - the slides used in the defence.
- **Data stay outside the zip:** the report states where they are (the KiltHub link and our download script).
- **Late penalty:** 1 point per late day.
- **Grading:** 50% presentation, 50% submitted material.

We plan a PDF report in English, with notebooks included in the zip. The course allows a detailed notebook instead of a report, but a report makes the 12 discussion points easier to follow.

## 6. References

Every source used to build this plan, grouped by role, to be reused in the report. Sources marked † are standard references cited from general knowledge; we did not reopen them during planning, so check them before citing in the report.

### Dataset and official code

- Patrikar, J., Moon, B., Ghosh, S., Oh, J., Scherer, S. *TrajAir: A General Aviation Trajectory Dataset.* Carnegie Mellon University, KiltHub, 2021. DOI 10.1184/R1/14866251. [KiltHub page](https://kilthub.cmu.edu/articles/dataset/TrajAir_Dataset/14866251)
- AirLab, CMU. [TrajAir dataset page](https://theairlab.org/trajair/): folder structure, file format, 70/30 split by scene, traffic-pattern description.
- [castacks/trajairnet repository (GitHub)](https://github.com/castacks/trajairnet): TrajAirNet code and default settings (obs = 11, preds = 120, preds\_step = 10).
  - [adsb\_preprocess/process.py](https://raw.githubusercontent.com/castacks/trajairnet/main/adsb_preprocess/process.py): filtering, linear interpolation, scene segmentation, output columns.
  - [model/utils.py](https://raw.githubusercontent.com/castacks/trajairnet/main/model/utils.py): window construction (`TrajectoryDataset`), ADE/FDE.
  - [test.py](https://raw.githubusercontent.com/castacks/trajairnet/main/test.py): "best of 5" evaluation.
- Iowa Environmental Mesonet, Iowa State University: METAR archive used by the dataset authors for wind. [mesonet.agron.iastate.edu](https://mesonet.agron.iastate.edu/) †

### Work on this dataset

- Patrikar, J., Moon, B., Oh, J., Scherer, S. *Predicting Like A Pilot: Dataset and Method to Predict Socially-Aware Aircraft Trajectories in Non-Towered Terminal Airspace.* ICRA 2022. DOI 10.1109/ICRA46639.2022.9811972. [arXiv 2109.15158](https://arxiv.org/abs/2109.15158)
- Prutsch, A., Schinagl, D., Possegger, H. *ASCENT: Transformer-Based Aircraft Trajectory Prediction in Non-Towered Terminal Airspace.* ICRA 2026. [arXiv 2603.16550](https://arxiv.org/html/2603.16550v1) · [project page](https://a-pru.github.io/ascent/)
- Patrikar, J. et al. *TartanAviation: Image, Speech, and ADS-B Trajectory Datasets for Terminal Airspace Operations.* 2024. [arXiv 2403.03372](https://arxiv.org/abs/2403.03372)

### Trajectory prediction literature

- Giuliari, F., Hasan, I., Cristani, M., Galasso, F. *Transformer Networks for Trajectory Forecasting.* ICPR 2020. [arXiv 2003.08111](https://arxiv.org/abs/2003.08111): the "Transformer-TF" baseline; each pedestrian modelled separately.
- Mohamed, A., Qian, K., Elhoseiny, M., Claudel, C. *Social-STGCNN: A Social Spatio-Temporal Graph Convolutional Neural Network for Human Trajectory Prediction.* CVPR 2020. [arXiv 2002.11927](https://arxiv.org/abs/2002.11927): the "STG-CNN" baseline.
- Cui, H. et al. *Multimodal Trajectory Predictions for Autonomous Driving using Deep Convolutional Networks.* ICRA 2019. [arXiv 1809.10732](https://arxiv.org/abs/1809.10732): several hypotheses per prediction, closest-mode ("winner takes all") loss.

### Forecasting, classical ML and tabular data

- Zeng, A., Chen, M., Zhang, L., Xu, Q. *Are Transformers Effective for Time Series Forecasting?* AAAI 2023. [arXiv 2205.13504](https://arxiv.org/abs/2205.13504): direct vs. iterative multi-step forecasting; Transformers and temporal order.
- Grinsztajn, L., Oyallon, E., Varoquaux, G. *Why do tree-based models still outperform deep learning on typical tabular data?* NeurIPS 2022 (Datasets and Benchmarks). [arXiv 2207.08815](https://arxiv.org/abs/2207.08815)
- Ke, G. et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017. [paper](https://proceedings.neurips.cc/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf)

### Architectures and training (†)

- Vaswani, A. et al. *Attention Is All You Need.* NeurIPS 2017. [arXiv 1706.03762](https://arxiv.org/abs/1706.03762) †
- Devlin, J. et al. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL 2019. [arXiv 1810.04805](https://arxiv.org/abs/1810.04805): the \[CLS\] token. †
- Dosovitskiy, A. et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT).* ICLR 2021. [arXiv 2010.11929](https://arxiv.org/abs/2010.11929): \[CLS\] vs. average pooling. †
- Xiong, R. et al. *On Layer Normalization in the Transformer Architecture.* ICML 2020. [arXiv 2002.04745](https://arxiv.org/abs/2002.04745): pre-norm vs. post-norm. †
- Cho, K. et al. *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.* EMNLP 2014. [arXiv 1406.1078](https://arxiv.org/abs/1406.1078): the GRU. †
- Hochreiter, S., Schmidhuber, J. *Long Short-Term Memory.* Neural Computation, 1997: the LSTM. †
- Akiba, T. et al. *Optuna: A Next-generation Hyperparameter Optimization Framework.* KDD 2019. [arXiv 1907.10902](https://arxiv.org/abs/1907.10902) †
- Krogh, A., Vedelsby, J. *Neural Network Ensembles, Cross Validation, and Active Learning.* NIPS 1994 (published 1995): the ensemble error = average member error − diversity (ambiguity decomposition). †
- Lakshminarayanan, B., Pritzel, A., Blundell, C. *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.* NeurIPS 2017. [arXiv 1612.01474](https://arxiv.org/abs/1612.01474): independently trained members, averaged. †
- Jeffares, A., Liu, T., Crabbé, J., van der Schaar, M. *Joint Training of Deep Ensembles Fails Due to Learner Collusion.* NeurIPS 2023: why members are not trained through the averaged output. †

### Course material

- Harispe, S. *Artificial Neural Networks and Deep Learning: A Practical Introduction.* IMT Mines Alès, 2026 (course slides): MLP, CNN, RNN/LSTM/GRU, Transformers, data augmentation, dropout, early stopping, fine-tuning, project requirements.
- Condevaux, C., Harispe, S. *Natural Language Processing.* IMT Mines Alès, 2026 (course slides): Transformer architecture, encoder-only models (BERT), attention masks.

### Tools (†)

- [scikit-learn `MultiOutputRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.multioutput.MultiOutputRegressor.html) †
- [PyTorch](https://pytorch.org/) †
- [Streamlit](https://streamlit.io/) and [Plotly for Python](https://plotly.com/python/) †

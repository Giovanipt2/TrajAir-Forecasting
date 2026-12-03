# EDA findings: the data decisions

This document records the data decisions taken in the exploratory analysis (EXECUTION_PLAN step 1.2), with the numbers and figures that support them. The analysis is in [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb); figures are in [`report/figures/eda/`](../report/figures/eda/); the decided values are in [`configs/data.yaml`](../configs/data.yaml). Changing any of them changes the data protocol: update this file, `configs/data.yaml` and EXECUTION_PLAN Appendix D together.

Terms (PROJECT_PLAN §2): a **scene** is one file; a **track** is one aircraft in one scene; a **segment** is a stretch of consecutive seconds of a track; a **window** is one aircraft at its last observed second `t`, inside one segment, using positions `t−11 … t+120` (132 s). The labels **EDA-1 … EDA-9** number the analyses of the step 1.2 table, and **D-…** the decisions they inform (D-alt: altitude, D-ground: ground filter, D-noise: noise levels, D-traffic: definition of "with traffic").

## Decisions at a glance

| ID | Decision | Key evidence |
| --- | --- | --- |
| skip | Keep `train_skip = 5`, `eval_skip = 1` | 79,121 training windows at skip 5 after filtering (≈ 67,000 once validation scenes are removed), above the 50,000 threshold |
| D-alt | **Use `z` as is** (no altitude correction) | `z` is barometric altitude and its ground level moves 244 m between days, but targets and metrics are unaffected, the literature uses `z` as given, and a correction needs inferred days |
| D-ground | Ground point: horizontal speed < **11 m/s**; drop a window only if **all 132 s** are ground (rule B) | Valley of the speed histogram at 10.8 m/s; rule B removes 2.0 % of windows |
| D-noise | Noise ablation σ (per horizontal axis): **1.7 / 3.5 / 6.9 m**; vertical: **1.0 / 2.0 / 4.0 m** | Horizontal jitter 3.5 m per axis, vertical 2.0 m; median 1 s displacement 43.7 m |
| D-traffic | "With traffic" = nearest other aircraft within **R = 2 km** (3D) at `t` | Downwind legs 1.4 km from the runway; 29.8 % of windows with traffic, 69.9 % with another aircraft anywhere in the scene |
| Gates | EDA-2 (frame) and EDA-8 (constant velocity) **passed** | Left-hand patterns visible; CV ADE / FDE within +2.7 % / +2.0 % of the published values |

## EDA-1 — How much data do we really have?

| Train folders | 7days1 | 7days2 | 7days3 | 7days4 | Total |
| --- | --- | --- | --- | --- | --- |
| Scenes | 233 | 155 | 115 | 141 | 644 |
| Tracks | 591 | 310 | 229 | 311 | 1,441 |
| Segments | 752 | 363 | 289 | 374 | 1,778 |
| Points | 253,482 | 114,226 | 109,536 | 137,360 | 614,604 |

Test folders: 283 scenes, 618 tracks, 723 segments, 239,684 points.

Windows before any filter: 400,476 in the train folders and 150,852 in the test folders at skip 1; at skip 5, 80,669 and 30,408 (skip 3: 133,956 / 50,485; skip 10: 40,683 / 15,351). Segments shorter than 132 s give no window: 19.8 % of segments but only 4.7 % of points. Median segment length: 242 s (10–90 %: 81–578 s). Figure: `eda1_segment_lengths.png`.

**Decision (skip).** After D-ground, the train folders give 392,865 windows at skip 1 and **79,121 at skip 5** (test: 147,485 at skip 1). Removing 15 % of the scenes for validation leaves about 67,000 training windows, above the 50,000 threshold: **keep `train_skip = 5` and `eval_skip = 1`**.

## EDA-2 — Is the frame what we think? (gate)

Take-off and landing rolls line up along `y ≈ 0` (median |y|: 4 m) over `x` from −0.18 to 1.58 km (5–95 %), consistent with the published runway length (4,801 ft = 1.46 km): units are km and `x` runs along the runway. Low traffic forms two rectangles, one on each side of the runway, with downwind legs at |y| ≈ 1.35–1.45 km. The side matches the runway in use: when aircraft land towards −x (`wind_x > 0`), 95 % of downwind points are on the `y < 0` side; when they land towards +x, 97 % are on the `y > 0` side. Downwind legs are flown counter-clockwise in 99 % of cases, that is with left turns (assuming the usual right-handed frame, `y` to the left of `x`), matching the published left-hand patterns for both runway ends. Figure: `eda2_traffic_map.png` (report introduction figure).

**Decision.** Gate passed. **Runway segment** for all plots and the demo: from `(0, 0)` to `(1.46, 0)` km.

**Extent of the data and scale of the targets (added 3 Dec, for the report).** *Question:* how large is the recorded area compared with the motion the models predict? *Informs:* the report's justification of offset targets (no protocol change). The dataset's documentation names the receiver (FlightBox ADS-B, Open Flight Solutions) but not its range; the authors' preprocessing keeps aircraft within 5 km of the airfield and below 6,000 ft. All 854,288 points of the four weeks (`train` and `test` folders) lie within **5.0 km of a point near the middle of the runway** (about `(0.85, 0.1)` km; 5.87 km at most from the origin, 5.17 km from the runway midpoint), and at most **1.82 km (5,975 ft)** high. In the training windows of `main`, the aircraft is a median 1.91 km from the origin at `t`, and the offset to predict has a median length of **0.40 km at 10 s**, 2.06 km at 60 s and **3.13 km at 120 s** (95th percentile 5.50 km). Offsets are therefore much smaller than the area at short horizons, and of the same order at 120 s.

## EDA-3 — How much of the data is aircraft on the ground? (D-ground)

The ground-speed histogram (log scale) has a ground mode (0–10 m/s) and an airborne mode (around 40 m/s); the smoothed histogram has its valley at **10.8 m/s**, rounded to an **11 m/s** threshold. Ground points (speed < 11 m/s) are 21.5 % of all points. Some slow points are in the air: 23.7 % of them (5.1 % of all points) are more than 60 m above the day's ground level, mostly helicopters hovering. They hardly matter for rule B, because a helicopter is rarely slow for 132 s in a row: requiring a ground point to also be low would remove 1.97 % of the windows instead of 1.99 %. Figure: `eda3_ground_speed.png`.

Share of windows removed (skip 1):

| Rule | 7days1 train / test | 7days2 train / test | 7days3 train / test | 7days4 train / test | All |
| --- | --- | --- | --- | --- | --- |
| A: ground at `t` | 6.9 / 8.8 | 7.3 / 6.2 | 8.2 / 4.0 | 5.3 / 11.4 | 7.2 |
| **B: ground for all 132 s** | **2.1 / 2.8** | **1.8 / 1.3** | **2.0 / 1.2** | **1.6 / 2.4** | **2.0** |
| C: any ground point | 37.0 / 39.2 | 35.8 / 36.9 | 36.5 / 41.8 | 31.6 / 43.5 | 36.7 |

**Decision D-ground.** A point is **ground** when its horizontal speed (displacement from the previous second; the next second for the first point of a segment) is below **11 m/s**. A window is **dropped only if all its 132 points are ground** (rule B): parked or taxiing for the whole window. Rule B keeps take-offs and landings, and removes 1.2–2.8 % of the windows per week and split. No height condition: it changes almost nothing and would need the altitude correction rejected in EDA-4. Values in `configs/data.yaml` (`ground_filter`).

## EDA-4 — Is altitude consistent? (D-alt)

**What `z` is.** `z` is on a 25-ft grid for 90.1 % of the points and on a 100-ft grid for 71.4 %: it is the transponder's **barometric altitude**. A transponder computes altitude from air pressure with the standard pressure setting (so that all aircraft share the same reference), so the reported altitude is too low on high-pressure days and too high on low-pressure days. The official preprocessing only converts feet to km (`z = Altitude × 0.3048 / 1000`); the METAR altimeter setting is not used.

**What the data show.** For each day, the ground level was taken as the most frequent 25-ft bin of `z` among the stationary points (speed < 2 m/s) of the training folders. It ranges from **213 m to 457 m** across the 25 days found (**spread 244 m**, against the plan's 30 m threshold), while the field elevation is 1,248 ft = 380 m (FAA data, via AirNav and AOPA). With one global ground level, 18.9 % of the stationary points are within ±30 m of it; with a per-day ground level, 50.9 %. Figure: `eda4_ground_altitude.png`.

**Days.** The files carry no date. The official preprocessing handles one raw file per day, restarts the frame at 0 for each file and numbers the scenes file after file (in file order, not calendar order); a new day therefore starts where the first frame drops when the scenes of a week are sorted by number. Matching the aircraft of each day found this way with the raw files: 23 of the 25 days match a single raw file (100 % of their aircraft); the days not found have 0 or 1 aircraft in range; in 7days4, two small days (4 and 8 aircraft) are ambiguous, with one probable merge.

**What the literature does.** TrajAirNet (official code) and ASCENT use `z` as given; neither mentions barometric altitude, ground level or an altitude correction, and neither reports vertical errors separately.

**Decision D-alt: use `z` as is.** The plan's rule would call for a correction, but it is not adopted:

1. **Targets and metrics are unaffected.** The models predict offsets from the last observed position, and the inputs include Δz; an offset that is constant within a day cancels in both. Only the absolute `z` input is blurred (up to about ±120 m between days, for a pattern flown about 300 m above the field).
2. **The literature does the same**, which keeps our numbers comparable.
3. **The gain is uncertain, the cost is not**: a correction adds inferred days (with one ambiguity) and an estimated ground level to the data protocol.
4. **The ground rule does not need it** (EDA-3).

The limitation goes into the report's dataset section. In the notebook, the per-day ground level only defines a diagnostic height for the analyses, never a model input.

**Future work: correct `z` with the METAR altimeter setting.** The standard aeronautical correction, true altitude ≈ barometric altitude + (altimeter setting − 29.92 inHg) × 1,000 ft, uses no aircraft data and is available in real time (pilots get it from the airport's weather station). The raw files (`raw_data/`) keep the UTC time and the METAR of every report, including the altimeter setting (for example `A3002`). A check on our four weeks confirms the physics: the most common altitude of airborne traffic between 1,500 and 3,000 ft moves from 1,900 ft (as is) to 2,220 ft (corrected), against a published traffic-pattern altitude of 2,248 ft MSL (1,000 ft above the field); on days whose scene times were recovered reliably, stationary aircraft end up 22–32 ft from the field elevation (median). It was not applied because the processed scenes carry no time: recovering each scene's UTC time by aligning its aircraft with the raw records worked for some days but failed for others (11–50 % of the aircraft matched; ground errors from −224 to +1,515 ft), and doing it reliably would mean re-running part of the authors' preprocessing. A constant correction per scene (the METAR valid at the scene's start, which is causal) would leave the Δz inputs, the targets and the metrics unchanged; only the absolute `z` input would become cleaner.

## EDA-5 — How noisy are the positions? (D-noise)

The authors resampled the irregular ADS-B reports (every one to a few seconds) to 1 Hz by linear interpolation: 35.6 % of all points and 18.1 % of airborne points lie on straight stretches (second difference of `x` and `y` below 1 cm). On the other airborne points (111,156 points), the robust standard deviation (1.4826 × MAD) of the residuals around a centred 9-point quadratic fit, corrected for the fit, is **4.2 m in x, 2.5 m in y (3.5 m per horizontal axis) and 2.0 m in z**. The median 1 s displacement of airborne points is **43.7 m**.

**Decision D-noise.** The noise ablation (Phase 4) uses σ = 0.5×, 1× and 2× the measured jitter:

| Level | σ per horizontal axis | σ vertical | σ_xy / median 1 s displacement |
| --- | --- | --- | --- |
| 0.5× | 1.7 m | 1.0 m | 3.9 % |
| 1× | 3.5 m | 2.0 m | 8.0 % |
| 2× | 6.9 m | 4.0 m | 15.8 % |

All levels are below the 25 % limit (10.9 m), so the speed information is preserved. These values are recorded here and in Appendix D; they enter the configuration with the `abl_noise` experiment.

## EDA-6 — Wind and the runway in use

`wind_x` (along the runway) ranges from −3.9 to 5.1 m/s and `wind_y` from −3.4 to 2.4 m/s (5–95 %); 8.8 % of the points are calm. Wind is piecewise constant: it is constant over the whole 132 s for 61.9 % of the windows and over the 12 observed seconds for 96.8 %. Take-off and landing rolls move **against the sign of `wind_x` in 97.9 %** of 40,279 roll points (`|wind_x| > 1 m/s`): `wind_x` is the wind's motion along `x`, and it decides the runway direction in use. Figure: `eda6_wind.png`.

**Decision.** None to change: wind stays an input, and the wind ablation should mostly measure the value of knowing the runway direction.

## EDA-7 — Other traffic (D-traffic)

At the `t` of the training windows (after D-ground), 69.9 % share their scene with at least one other aircraft (30.1 % alone, 34.4 % with one, 22.0 % with two, 13.6 % with three or more). The nearest one is usually several kilometres away: median 2.19 km (10–90 %: 1.18–4.20 km). Share of windows with the nearest aircraft within 1 / 1.5 / 2 / 3 / 5 km: 4.8 / 14.2 / 29.8 / 51.1 / 66.7 %. The downwind legs lie about 1.4 km from the runway axis. Figure: `eda7_traffic.png`.

**Decision D-traffic.** "With traffic" = the nearest other aircraft of the same scene is within **R = 2 km (3D distance) at `t`**. Two aircraft flying the same pattern (one on downwind, one on final or on the runway) are within this distance, and the split (29.8 % with traffic, 70.2 % alone) leaves both groups large. The report gives both the proximity share and the presence share (69.9 %).

## EDA-8 — Constant-velocity gate

Parameter-free constant velocity (last 1 s displacement extrapolated) on all 400,476 windows of the training folders (skip 1), computed with the project's metric functions:

| | 7days1 | 7days2 | 7days3 | 7days4 | Mean of weeks | Published |
| --- | --- | --- | --- | --- | --- | --- |
| ADE (km) | 1.914 | 1.885 | 1.896 | 1.947 | **1.911** | 1.86 |
| FDE (km) | 4.314 | 4.220 | 4.259 | 4.386 | **4.295** | 4.21 |

Differences: **ADE +2.7 %, FDE +2.0 %**, well within the ±20 % tolerance. The error grows from 0.12 km at 10 s to 4.30 km at 120 s. After D-ground the numbers barely change (ADE 1.944, FDE 4.370, mean of weeks). Figure: `eda8_constant_velocity.png`.

**Decision.** Gate passed: windowing (132 s), position reconstruction and metrics are consistent with the benchmark. Proceed.

## EDA-9 — Are the four weeks similar?

Training windows after D-ground (height: diagnostic height above the day's ground level, see EDA-4):

| Week (month) | Windows | Median speed (m/s) | Median height (m) | Median wind (m/s) | With traffic | Other aircraft in scene |
| --- | --- | --- | --- | --- | --- | --- |
| 7days1 (Sep. 2020) | 159,666 | 39.8 | 213 | 2.6 | 27 % | 69 % |
| 7days2 (Mar. 2021) | 69,248 | 38.4 | 229 | 3.6 | 28 % | 65 % |
| 7days3 (Jan. 2021) | 73,417 | 37.7 | 221 | 3.6 | 32 % | 73 % |
| 7days4 (Apr. 2021) | 90,534 | 40.6 | 244 | 3.6 | 34 % | 73 % |

Speeds and heights are similar across weeks; wind and traffic differ somewhat. This supports pooling the weeks for training; per-week results should be read with these differences in mind.

## Notes for step 1.3 (window builder)

- `z` is used as given; no altitude correction.
- Ground flag of a point: horizontal speed < `ground_filter.max_speed_mps` (11 m/s), speed from the previous second (the next second for the first point of a segment). Rule B uses all 132 points of the window (`t−11 … t+120`).
- `with_traffic` uses the 3D distance at `t` to the other aircraft present in the same scene at the same frame, with `traffic_radius_km`; also store `n_other` and `nearest_km`.

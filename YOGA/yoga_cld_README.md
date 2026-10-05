# TOPDON TC001 – Live ROI Temperature & Breathing Monitor (YOGA project)

A Python program that reads a **TOPDON TC001** thermal camera, finds the face,
measures the **real skin temperature** of several face regions, extracts a
smooth **breathing wave** from the nose area, and calculates **Breaths Per
Minute (BPM)** – all live, with a scrolling graph and a CSV log.

This document explains **what the program does, how every number is produced,
what every setting means, and how to fix common problems.**

---

## Table of contents

1. [What the program produces](#1-what-the-program-produces)
2. [Requirements & running it](#2-requirements--running-it)
3. [Big-picture pipeline](#3-big-picture-pipeline)
4. [Step 1 – Reading the camera (raw mode)](#4-step-1--reading-the-camera-raw-mode)
5. [Step 2 – Decoding real temperature](#5-step-2--decoding-real-temperature)
6. [Step 3 – Face detection and ROIs](#6-step-3--face-detection-and-rois)
7. [Step 4 – ROI temperature & smoothing (SMA)](#7-step-4--roi-temperature--smoothing-sma)
8. [Step 5 – Handling "no face" (graph gaps)](#8-step-5--handling-no-face-graph-gaps)
9. [Step 6 – The breathing wave (detrend + band-pass)](#9-step-6--the-breathing-wave-detrend--band-pass)
10. [Step 7 – How BPM is calculated](#10-step-7--how-bpm-is-calculated)
11. [Live graph vs. final summary plot](#11-live-graph-vs-final-summary-plot)
12. [CSV output](#12-csv-output)
13. [All settings explained](#13-all-settings-explained)
14. [Tuning guide](#14-tuning-guide)
15. [Troubleshooting](#15-troubleshooting)
16. [Limitations & accuracy](#16-limitations--accuracy)
17. [Glossary](#17-glossary)

---

## 1. What the program produces

| Output | Where | Description |
|---|---|---|
| Video window | OpenCV window | Grayscale thermal preview with ROI outlines, temperatures and live BPM. Press **`q`** to quit. |
| Live graph (top) | Matplotlib | Forehead, left cheek, right cheek temperature (°C) vs time, last 30 s. |
| Live graph (bottom) | Matplotlib | Breathing **wave** (centred on 0) with a black ▼ on every breath, and the live **Breaths/min** label. |
| CSV file | `roi_temperatures_radiometric.csv` | One row per camera frame: raw + smoothed temperatures and BPM. |
| Final summary plot | Matplotlib (after `q`) | Whole-session temperatures and a cleaned-up breathing wave with the session-average BPM in the title. |
| Console summary | Terminal | BPM for each continuous segment + time-weighted average. |

---

## 2. Requirements & running it

**Hardware:** TOPDON TC001 connected over USB (appears as a normal camera).

**Python packages:**

```bash
pip install opencv-python numpy matplotlib scipy mediapipe
```

> `mediapipe` must be a version that still contains the legacy
> `mp.solutions.face_mesh` API (this script uses it).

**Files needed in the same folder:**

- `main.py` – this program.
- `utilities.py` – provides `get_transformed_image`, `get_forhead_poly_coords`,
  `get_cheeks_coordinates`, `get_breathing_roi_cords` (see
  [section 6](#6-step-3--face-detection-and-rois)).

**Run:**

```bash
python main.py
```

If the wrong camera opens, change `CAMERA_INDEX` (0, 1, 2 …). If the video
looks sideways, set `ROTATE_90_CLOCKWISE = True`.

---

## 3. Big-picture pipeline

```
 TC001 camera (raw bytes)
        │
        ▼
 ┌──────────────────────────────┐
 │ split frame into 2 halves     │
 │  raw[0] = preview image       │──► grayscale ──► MediaPipe Face Mesh ──► face landmarks
 │  raw[1] = radiometric bytes   │                                              │
 └──────────────────────────────┘                                              ▼
        │                                                         ROI shapes (forehead,
        ▼                                                         cheeks, breathing box)
 decode → temperature in °C per pixel  ─────────────────────────────────────►  │
                                                                                ▼
                                                          mean °C inside each ROI (4 numbers/frame)
                                                                                │
                              ┌─────────────────────────────────────────────────┤
                              ▼                                                 ▼
                   SMA smoothing (3 skin ROIs)                 breathing-box samples (time, °C)
                              │                                                 │
                              ▼                                    resample → detrend → band-pass
                     top graph + CSV                                            │
                                                                       peaks → BPM, wave graph
```

The key idea: **the face is found on the picture, but the temperature is read
from the radiometric data**, never from picture brightness.

---

## 4. Step 1 – Reading the camera (raw mode)

```python
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
```

Normally OpenCV converts camera data to a colour image and throws away
information. Setting `CAP_PROP_CONVERT_RGB = 0` makes OpenCV give us the
**untouched byte stream**.

The TC001 sends two 256×192 images stacked in one frame:

| Half | Content | Used for |
|---|---|---|
| `raw[0]` | A normal-looking preview image (YUYV422 format, contrast auto-adjusted by the camera) | Display + face detection |
| `raw[1]` | Raw radiometric data – 2 bytes per pixel | Real temperature |

The frame is reshaped like this:

```python
raw = np.reshape(frame[0], (2, HEIGHT, WIDTH, 2))   # (halves, 192, 256, 2 bytes)
```

The first `WARMUP_FRAMES = 30` frames are discarded while the sensor settles.

Because both halves are 256×192 and show the same scene, **a pixel
coordinate in the preview image is the same pixel in the temperature array** –
no scaling is needed. (When `ROTATE_90_CLOCKWISE` is on, both are rotated
together so this stays true.)

---

## 5. Step 2 – Decoding real temperature

Each thermal pixel is two bytes: a low byte and a high byte.

```
raw_value = low + (high << 8)          # 16-bit integer
kelvin    = raw_value / 64.0           # sensor reports 64 counts per Kelvin
celsius   = kelvin − 273.15
```

- `/ 64` is a scale factor for this sensor family (an InfiRay Tiny1-C core),
  established by the open-source thermal-camera community – it is **not**
  an official specification.
- No calibration frame is needed: the sensor already reports absolute
  temperature per pixel.

**Accuracy note:** treat the values as very good for **relative changes**
(forehead vs cheek, trends over time) and as **roughly right** in absolute
terms – not lab-grade.

The result is a `(192, 256)` array of °C values: `temperature_celsius`.

---

## 6. Step 3 – Face detection and ROIs

### Detection

The preview half is converted to grayscale (`cv2.COLOR_YUV2GRAY_YUYV`), a
contrast-boosted copy is made (`get_transformed_image`) and given to
**MediaPipe Face Mesh** (1 face, `refine_landmarks=True`, detection and
tracking confidence 0.5). MediaPipe returns face **landmarks** (points on the
face). The contrast-boosted copy is used **only for detection**; the original
grayscale image is what gets displayed.

### Regions of interest (ROIs)

From the landmarks, functions in `utilities.py` return four regions:

| ROI | Shape | Purpose |
|---|---|---|
| Forehead | Polygon | Core-ish skin temperature (stable) |
| Left cheek | Polygon | Skin temperature |
| Right cheek | Polygon | Skin temperature |
| Breathing box | Rectangle (top-left, bottom-right) | Nose/nostril area – where exhaled air changes the temperature |

> The exact landmark choices live in `utilities.py`. `main.py` only expects:
> polygon point lists for forehead/cheeks, two corner points for the box, and
> that each function draws its outline on the display frame and returns it.

---

## 7. Step 4 – ROI temperature & smoothing (SMA)

For each frame, the mean temperature inside each ROI is computed straight
from `temperature_celsius`:

- **Polygons** (forehead, cheeks): a mask is drawn with `cv2.fillPoly`, and the
  mean of the temperature pixels under the mask is taken.
- **Box** (breathing): the box is clipped to the image and the mean of that
  crop is taken.

That gives 4 numbers per frame: `forehead, left_cheek, right_cheek, breathing`.

### SMA (Simple Moving Average)

Raw values are noisy, so the three skin ROIs are smoothed with an SMA:

```
smoothed = average of the last SMA_WINDOW values      (SMA_WINDOW = 15)
```

At about 25 frames/s, 15 samples ≈ 0.6 s of smoothing. The breathing box has
its own tiny SMA (`BREATHING_SMA_WINDOW = 5`) used only for the on-screen
number; the **breathing wave itself is built from the unsmoothed breathing-box
values** and shaped by the filter described in section 9.

---

## 8. Step 5 – Handling "no face" (graph gaps)

Face detection on thermal images **flickers**: detected → lost → detected,
especially when someone moves or re-enters the frame. The program handles
this in two levels:

| Situation | What happens |
|---|---|
| Face missing for **≤ `FACE_LOST_GRACE_SEC`** (1 s) | **Nothing is stored.** The graph line simply continues across the short gap. SMA windows are kept. |
| Face missing for **> 1 s** | **One `NaN` row** is stored → the line **breaks** (a visible gap). SMA windows are cleared so old values aren't averaged into new ones. No further rows are stored until the face returns. |
| Face returns | Real values are stored again; the line restarts. |

Important details:

- The **graph keeps scrolling** the whole time. The x-axis follows the clock
  (`time_sec`), not the amount of stored data, and the plot is refreshed on
  every update cycle with or without a face. This also keeps the Matplotlib
  window responsive.
- The **CSV still gets one row for every frame**, including frames without a
  face (those cells are empty).
- The **breathing signal** treats gaps differently (see
  [section 9](#9-step-6--the-breathing-wave-detrend--band-pass)).

> Why not store `NaN` for every missed frame? Because a single `NaN` breaks
> the line. With flickering detection the line would be cut into 1-point
> pieces – invisible – and the graph would look empty even though a face is
> detected.

---

## 9. Step 6 – The breathing wave (detrend + band-pass)

### Where the signal comes from

When you **exhale**, warm air passes the nostrils and the temperature in the
breathing box goes **up**. When you **inhale**, room-temperature air flows in
and the temperature goes **down**. So the mean temperature of that box
oscillates with your breathing – but the change is tiny (very roughly
0.05–0.3 °C) and hides under:

1. **Slow drift** (the nose warming up, camera drift, room air currents),
2. **Fast noise** (sensor noise, ROI jitter as the face moves).

A plain moving average removes only fast noise, so the curve stays jagged and
tilted. Instead the program uses the chain below.

### The chain (done live, one new point at a time)

```
raw box temperature samples (time, °C)
        │
 1. resample to an even 10 Hz grid          (BREATH_FS)
        │
 2. DETREND: subtract a slow running average (BREATH_DETREND_SEC = 10 s)
        │
 3. BAND-PASS filter 0.10 – 0.60 Hz          (6 – 36 breaths/min)
        │
        ▼
   smooth, wave-like signal centred on 0
```

#### 1) Resampling

Camera frames arrive at slightly irregular times. Filters need evenly spaced
samples, so values are linearly interpolated onto a perfect 10 Hz grid. Each
grid point is calculated **once**, when enough raw data has arrived.

#### 2) Detrending

A slow **exponential moving average (EMA)** estimates the trend, and it is
subtracted:

```
trend[n]      = α · x[n] + (1 − α) · trend[n−1]
detrended[n]  = x[n] − trend[n]

α = 1 − exp( −1 / (BREATH_DETREND_SEC · BREATH_FS) )  ≈ 0.01   (for 10 s, 10 Hz)
```

The EMA starts at the first sample, so the detrended signal starts at 0
instead of a big jump. Effect: slow temperature drift can no longer tilt or
shift the wave.

#### 3) Band-pass filter

A 4th-order (order 2 × band-pass) **Butterworth** filter passes only
**0.10–0.60 Hz**:

| Removed | Why |
|---|---|
| Below 0.10 Hz (< 6 breaths/min) | Drift and very slow trends |
| Above 0.60 Hz (> 36 breaths/min) | Sensor noise and jitter |

Normal resting breathing is about 12–20 breaths/min (0.2–0.33 Hz), so it is
comfortably inside the band, as is slow yoga breathing.

#### Causal (streaming) filtering – why plotted points never change

The live filter is **causal**: each output point uses only the past and
present, and the filter keeps its internal state between updates. Therefore:

- A point, once drawn, **is never recomputed or moved**.
- Peak markers are committed only after the wave has fallen away from the peak
  for `PEAK_CONFIRM_SEC` (1 s). They never move or disappear afterwards.
- The price is a small **delay (roughly 1–2 s)** between the real breath and
  the wave on screen – inherent to any filter that doesn't look into the future.

The first `BREATH_MIN_WAVE_SEC` (4 s) of each new segment are the filter
warming up. They are computed but **not drawn**, which prevents start-up
wiggles.

### Segments (what happens when the face is lost)

Breathing samples are stored only while a face is detected. If there is a gap
longer than `BREATH_GAP_RESET_SEC` (2 s) between two samples, a **new
segment** starts: the filter state, the peaks and the BPM restart. This way
the filter never "bridges" across a long gap and never invents a fake wave
there. Gaps shorter than 2 s are bridged by interpolation.

### Y-axis behaviour

The breathing graph's y-axis is symmetric around 0. It **grows immediately**
when the wave gets bigger (nothing gets clipped) and **shrinks slowly**, so the
view doesn't jump around.

---

## 10. Step 7 – How BPM is calculated

**BPM = breaths per minute.** One breath = one full cycle (one peak of the
wave = one exhale).

### Method A – Peak intervals (primary)

1. **Find peaks** in the last `BREATH_BUFFER_SEC` (30 s) of the filtered wave,
   using `scipy.signal.find_peaks` with two rules:
   - **Minimum distance** between peaks = `BREATH_FS / BREATH_HIGH_HZ` =
     16 samples = **1.6 s** (nobody breathes faster than the filter allows).
   - **Minimum prominence** = `0.25 × standard deviation of the wave` (ignores
     tiny bumps that are not real breaths).
2. **Commit** only confirmed peaks (older than `PEAK_CONFIRM_SEC`) and only if
   they are at least 1.6 s after the previous committed peak.
3. Take the **time between consecutive peaks** (the breath intervals) and use
   the **median**:

```
BPM = 60 / median(interval between peaks, in seconds)
```

The median (not the mean) is used so that one missed or extra peak doesn't
drag the result.

**Worked example.** Peaks at t = 12.1, 16.0, 20.2, 24.1, 28.0 s
→ intervals = 3.9, 4.2, 3.9, 3.9 s → median = 3.9 s
→ BPM = 60 / 3.9 = **15.4 breaths/min**.

### Method B – Dominant frequency / FFT (fallback)

If fewer than **3 peaks** are available yet, the program takes the Fourier
transform of the wave (Hann-windowed, zero-padded to 4096 points) and picks the
strongest frequency inside the 0.10–0.60 Hz band:

```
BPM = strongest_frequency_in_Hz × 60
```

This is less precise for short windows (frequency resolution is limited by
how many seconds of data you have), which is why peak intervals are preferred.

### When does BPM appear?

| Time after the face (re)appears | What you see |
|---|---|
| 0 – 4 s | Wave not drawn yet (filter warm-up) |
| 4 s onward | Breathing wave is drawn |
| ≈ 5 s onward | ▼ peak markers appear (1 s after each peak) |
| `BREATH_MIN_BPM_SEC` (15 s) onward | **BPM is shown** |

While there is no face (or in the first 15 s of a segment) the display shows
`Breaths/min: --` / `BPM: --`.

### Smoothing of the displayed value

The estimate is updated every `PLOT_UPDATE_EVERY` (3) frames and lightly
smoothed:

```
bpm = bpm + BPM_SMOOTH_ALPHA · (new_estimate − bpm)         (BPM_SMOOTH_ALPHA = 0.2)
```

Because the estimate itself is a median over up to 30 s of breaths, it is
already stable; this smoothing only removes tiny steps.

### Final / session BPM

When you quit, every continuous segment is re-processed offline over its
**full length** and its BPM is printed. The **session average** is the
**time-weighted** average of the segment BPMs (longer segments count more).
Segments shorter than 15 s are skipped.

---

## 11. Live graph vs. final summary plot

| | Live graph | Final summary plot |
|---|---|---|
| Filter | Causal (streaming) | Zero-phase (`sosfiltfilt`, forward + backward) |
| Delay | ~1–2 s | None |
| Points can change? | Never | n/a (computed once, at the end) |
| Window | Last 30 s | Whole session |
| Purpose | Real-time feedback | Best-quality result |

Because the final plot has no delay, its wave looks **time-shifted** by the
filter delay compared with what you saw live. That is expected, not a bug.
The BPM numbers printed at the end come from the final (zero-phase) version.

---

## 12. CSV output

File: `roi_temperatures_radiometric.csv` (one row **per frame**, including
frames with no face – those cells are empty).

| Column | Meaning |
|---|---|
| `frame_index` | Frame counter (starts at 0) |
| `time_sec` | Seconds since the stream started |
| `forehead_temp_C`, `left_cheek_temp_C`, `right_cheek_temp_C`, `breathing_temp_C` | Raw mean temperature in each ROI |
| `forehead_temp_C_sma`, `left_cheek_temp_C_sma`, `right_cheek_temp_C_sma`, `breathing_temp_C_sma` | The same, smoothed (SMA) |
| `breaths_per_minute` | Live smoothed BPM at that moment (empty when unavailable) |

> The filtered breathing *wave* is not written to the CSV. If you need it,
> the raw `breathing_temp_C` column plus `time_sec` is enough to reproduce it
> offline.

---

## 13. All settings explained

All settings are constants at the top of `main.py`.

### Camera & display

| Setting | Default | Meaning |
|---|---|---|
| `CAMERA_INDEX` | `0` | Which camera to open |
| `WIDTH`, `HEIGHT` | `256`, `192` | TC001 sensor size (each half-frame) |
| `WARMUP_FRAMES` | `30` | Frames discarded at start |
| `ROTATE_90_CLOCKWISE` | `False` | Rotates image + temperature together |
| `OUTPUT_CSV_PATH` | `roi_temperatures_radiometric.csv` | CSV file name |
| `PLOT_UPDATE_EVERY` | `3` | Redraw graph every N frames (higher = lighter on the CPU) |
| `SHOW_VIDEO_WINDOW` | `True` | Show the OpenCV video window |
| `LIVE_WINDOW_SEC` | `30.0` | Width of the scrolling graph |

### Skin temperature & face loss

| Setting | Default | Meaning |
|---|---|---|
| `SMA_WINDOW` | `15` | Frames averaged for skin-temperature smoothing |
| `FACE_LOST_GRACE_SEC` | `1.0` | Face dropouts up to this long are bridged; longer ones break the line |

### Breathing wave & BPM

| Setting | Default | Meaning |
|---|---|---|
| `BREATHING_SMA_WINDOW` | `5` | Light smoothing of the on-screen breathing-box number |
| `BREATH_LOW_HZ` / `BREATH_HIGH_HZ` | `0.10` / `0.60` | Band-pass edges (= 6 / 36 breaths per min) |
| `BREATH_FS` | `10.0` | Resampling rate (Hz) for the breathing signal |
| `BREATH_FILTER_ORDER` | `2` | Butterworth order (band-pass doubles it) |
| `BREATH_BUFFER_SEC` | `30.0` | How many recent seconds are used for peak detection and BPM |
| `BREATH_DETREND_SEC` | `10.0` | Time constant of the drift (trend) removal |
| `BREATH_MIN_WAVE_SEC` | `4.0` | Filter warm-up per segment; not drawn |
| `BREATH_MIN_BPM_SEC` | `15.0` | Data needed before BPM is shown |
| `PEAK_CONFIRM_SEC` | `1.0` | A peak is marked only after this long (so markers never move) |
| `BREATH_GAP_RESET_SEC` | `2.0` | Gap length that starts a new breathing segment |
| `BPM_SMOOTH_ALPHA` | `0.2` | Display smoothing of BPM (0–1) |

---

## 14. Tuning guide

| Symptom | Try |
|---|---|
| Wave looks too wiggly / noisy | Lower `BREATH_HIGH_HZ` (e.g. 0.45) |
| Slow, deep yoga breaths look flattened | Increase `BREATH_DETREND_SEC` (15–20) and/or lower `BREATH_LOW_HZ` (e.g. 0.07) |
| Wave still drifts up/down | Decrease `BREATH_DETREND_SEC` (e.g. 6–8) |
| Peaks marked on tiny bumps | Raise the prominence factor `0.25` in the two `find_peaks(...)` calls |
| Real breaths are missed | Lower that prominence factor (e.g. 0.15) |
| BPM takes too long to appear | Lower `BREATH_MIN_BPM_SEC` (≥ 10 recommended) |
| BPM jumps around | Lower `BPM_SMOOTH_ALPHA` (e.g. 0.05) or raise `BREATH_BUFFER_SEC` |
| Line breaks too often while you move | Increase `FACE_LOST_GRACE_SEC` (e.g. 2.0) |
| Graph is slow / laggy | Increase `PLOT_UPDATE_EVERY` (e.g. 5) |
| Want more detail of recent breaths | Lower `LIVE_WINDOW_SEC` (e.g. 20) |
| Normal breathing > 36/min (children, exercise) | Raise `BREATH_HIGH_HZ` (e.g. 0.9) |

---

## 15. Troubleshooting

**"Could not open camera at index 0"** – Another program is using the camera,
or the TC001 has a different index. Try `CAMERA_INDEX = 1` or `2`.

**"Reshape failed, skipping frame"** – The camera isn't delivering the raw
2×(192×256×2) layout. Make sure the TC001 is in its default UVC mode and
`CAP_PROP_CONVERT_RGB = 0` is being honoured by your OpenCV/OS combination.

**Video sideways** – Set `ROTATE_90_CLOCKWISE = True`.

**Face is never detected** – Thermal images are harder for MediaPipe. Make
sure the face fills a good part of the frame, is roughly frontal, and not
wearing a mask or large glasses (glasses are opaque in thermal IR). You can
also lower `min_detection_confidence` in the `FaceMesh(...)` call.

**Temperature graph shows lines but BPM stays `--`** – BPM needs ~15 s of
**continuous** detection (gaps longer than 2 s restart the count). Keep still
and facing the camera.

**BPM is double or half the real value** – Check the breathing box position
(see below). Double usually means noise peaks are being counted (raise the
prominence factor, lower `BREATH_HIGH_HZ`); half usually means breaths are
being missed (lower the prominence factor).

**The wave is tiny or flat** – The breathing box is not over the nostril/mouth
airflow, you are breathing very shallowly, or room air currents dominate. Move
closer, face the camera, and reduce nearby fans/AC.

**Graph window shows "Not responding"** – Reduce `PLOT_UPDATE_EVERY` cost by
raising it (e.g. 5), or close other heavy programs. The graph is refreshed even
when no face is present, so a frozen window usually means the system is
overloaded.

---

## 16. Limitations & accuracy

- **Not a medical device.** Do not use the numbers for diagnosis.
- **Temperature accuracy:** the `/64` decode is community-derived. Good for
  relative changes, approximate in absolute °C.
- **BPM depends on a good signal.** It works best when the person is fairly
  still, faces the camera, and breathes through the nose. Mouth breathing,
  head turning, talking, masks, strong airflow, or a poorly placed breathing
  box can weaken or distort the wave.
- **ROI jitter:** because ROIs follow face landmarks, small tracking jitter
  adds noise to the breathing signal – the band-pass filter is there to remove
  most of it.
- **Live delay:** the live wave lags real breathing by roughly 1–2 s.
- **Short windows are less accurate:** the first BPM value (after ~15 s) uses
  few breaths; it becomes steadier as more breaths accumulate (up to the last
  30 s).
- **Frame rate:** the code uses real timestamps, so it works at any frame rate,
  but very low frame rates (< ~5 fps) will hurt the breathing signal.

---

## 17. Glossary

| Term | Meaning |
|---|---|
| **ROI** | Region Of Interest – the part of the face being measured |
| **Radiometric** | Each pixel holds an actual temperature value, not just brightness |
| **SMA** | Simple Moving Average – average of the last N values |
| **EMA** | Exponential Moving Average – a running average that weights recent values more; used here as the "trend" |
| **Detrending** | Removing a slow trend/drift so only the oscillation remains |
| **Band-pass filter** | Keeps frequencies inside a range and removes the rest |
| **Butterworth** | A smooth, flat-response filter design |
| **Causal filter** | Uses only past data – output never changes once produced |
| **Zero-phase filter** | Runs forward and backward over finished data – no delay, but needs the future |
| **Segment** | A continuous stretch of time with a face detected (no long gap) |
| **Prominence** | How much a peak stands out above its surroundings |
| **FFT** | Fast Fourier Transform – finds which frequencies a signal contains |
| **BPM** | Breaths per minute (here); not heartbeats |

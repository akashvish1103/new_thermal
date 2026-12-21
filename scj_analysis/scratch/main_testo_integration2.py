# This code will be used for Integration to WEB UI for TECH-VERSE launch app
# SOLVED fsp probelm which we are facing in main_testo_integration.py file. 

# ============================================================

# TESTO THERMAL VIDEO - ROI TEMPERATURE + BREATHING WAVE + BPM

# ============================================================

#

# This is the VIDEO-FILE version of the TC001 live monitor.

# It uses the same ROI code as before (utilities.py), the same

# pixel -> temperature calibration as before (utility_linear_mapping.py,

# which reads min/max temperature from the file name), and adds:

#

#   * live scrolling graphs while the video is processed

#       - forehead / left cheek / right cheek temperature

#       - breathing wave (detrended + band-passed) with breath peaks

#   * Breaths Per Minute (BPM), live and as a summary at the end

#   * graceful handling of frames where no face is detected

#   * the full per-frame statistics CSV (all 7 ROIs) + BPM column

#   * a second CSV with the final, filtered breathing wave

#

# KEY DIFFERENCE FROM THE LIVE-CAMERA VERSION

# -------------------------------------------

# Time comes from OpenCV per-frame timestamps (CAP_PROP_POS_MSEC), not

# frame_number / reported FPS and not the computer clock. If a timestamp

# is missing, invalid, or fails to advance, a configurable fallback

# interval is used. All graphs, CSV time values, filters, and BPM use this clock.

#

# PIPELINE (per frame)

#   frame -> grey -> (enhanced copy) -> MediaPipe Face Mesh

#         -> EMA-smoothed landmarks -> ROI shapes (utilities.py)

#         -> pixel values inside each ROI taken from the RAW grey frame

#         -> pixel -> temperature (utility_linear_mapping.py)

#         -> mean temperature per ROI -> graphs / CSV

#         -> breathing-box temperature -> detrend -> band-pass -> peaks -> BPM

#

# Usage:

#       python main_testo.py                       (uses VIDEO_PATH below)

#       python main_testo.py "D:\path\to\video.mpg"

#

# ============================================================

import csv

import os

import sys

from bisect import bisect_left

from collections import deque

import cv2

import numpy as np

import matplotlib.pyplot as plt

from scipy.signal import butter, sosfilt, sosfiltfilt, lfilter, find_peaks

import mediapipe as mp

import utilities as ut

import utility_linear_mapping as ulm

# ============================================================

# USER CONFIG

# ============================================================

# ---- input video (the LAST uncommented assignment is used) ----

# VIDEO_PATH = r"D:\Tihar_thermal_data_Input\Sabarmati_sample_data\71_2026-07-15\02_Psychometric_Tests\71_HDRS_Thermal.mpg"

# VIDEO_PATH = r"D:\Tihar_thermal_data_Input\Sabarmati_sample_data\61_2026-07-13\01_Passive_Profiling\61_passive_thermal.mpg"

# VIDEO_PATH = r"D:\Tihar_thermal_data_Input\Sabarmati_sample_data\71_2026-07-15\02_Psychometric_Tests\71_HDRS_Thermal_30_40.mpg"

# VIDEO_PATH = r"D:\Tihar_thermal_data_Input\Sabarmati_sample_data\71_2026-07-15\02_Psychometric_Tests\71_HDRS_Thermal_wmv_30_40.wmv"

# VIDEO_PATH = r"D:\2026-08-20_Thermal_Meditation\TopInfrared\4.mp4"

# VIDEO_PATH = r"D:\Tihar_thermal_data_Input\Sabarmati_sample_data\44_2026-07-07\01_Passive_Profiling\44_Passive_Thermal_25_40.mpg"

# VIDEO_PATH = r"D:\Tihar_thermal_data_Input\Exported_Thermal_IRSoft_Sabarmati\48_Passive_Thermal_30_40.mpg"

# VIDEO_PATH = r"E:\Exported_Thermal_IRSoft_Sabarmati\98_HDRS_Thermal_30_40.mpg"
VIDEO_PATH = r"D:\Tihar_thermal_data_Input\Exported_Thermal_IRSoft_Alwar\101_HDRS_Thermal_31_39.mp4"

# A path given on the command line overrides the line above

if len(sys.argv) > 1:

    VIDEO_PATH = sys.argv[1]

LOG_PATH = os.path.splitext(VIDEO_PATH)[0] + "_roi_log.csv"

WAVE_LOG_PATH = os.path.splitext(VIDEO_PATH)[0] + "_breathing_wave.csv"

# The reported/container FPS is NOT used to calculate frame timestamps.

# This fallback is used only if CAP_PROP_POS_MSEC is invalid or does not

# advance. For your typical thermal recordings, start with ~7.3 FPS;

# update it if a particular recording has a different known real rate.

FALLBACK_FPS = 7.3

MAX_VALID_TIMESTAMP_STEP_SEC = 5.0

# Optional validation: enter the trusted real duration (seconds) for a video
# when you know it from a reliable player/export. Leave None to disable it.
KNOWN_VIDEO_DURATION_SEC = None

# Show the scrolling graph WHILE the video is processed. Set False for

# the fastest processing (you still get the final summary plots).

LIVE_PLOT = True

SHOW_VIDEO_WINDOW = True

# Graph + breathing-estimate refresh interval, in frames

PLOT_UPDATE_EVERY = 3

# Width of the scrolling live graph (seconds of video time)

LIVE_WINDOW_SEC = 30.0

# Console progress line every N frames (0 = never)

PRINT_EVERY_N_FRAMES = 100

# Landmark smoothing (EMA). Higher = follows the face faster, jitterier.

LANDMARK_EMA_ALPHA = 0.4

# Frames averaged for skin-temperature smoothing (graph only)

SMA_WINDOW = 25          # 15 initially

# Face detection often flickers. Dropouts shorter than this are bridged

# (the graph line stays continuous). Only a LONGER loss breaks the line.

FACE_LOST_GRACE_SEC = 1.0

# ---------------- Breathing wave / BPM settings ----------------

# Normal resting breathing is ~0.2-0.33 Hz (12-20 BPM). The band

# below allows 6 - 36 BPM, which covers slow yoga breathing too.

# Anything slower (drift) or faster (sensor noise) is removed.

BREATH_LOW_HZ = 0.10

BREATH_HIGH_HZ = 0.60

# Breathing signal is resampled to this fixed rate before filtering

# (camera frame times are slightly irregular).

BREATH_FS = 10.0

BREATH_FILTER_ORDER = 2

# Only the most recent N seconds are used for peak detection + BPM.

BREATH_BUFFER_SEC = 30.0

# DETRENDING: a slow running average (time constant below, in seconds)

# is subtracted from the breathing signal before the band-pass filter,

# so slow temperature drift (nose warming up / cooling down, camera

# drift) can't tilt or shift the wave. Use a value of ~2-3 breath

# cycles: bigger = removes only very slow drift, smaller = more

# aggressive (but starts to eat into slow breathing).

BREATH_DETREND_SEC = 10.0

# The first N seconds of every new segment are filter start-up and are

# NOT drawn (this is what keeps the plotted wave from jumping later).

BREATH_MIN_WAVE_SEC = 4.0

# BPM is shown once a segment has this many seconds of data.

BREATH_MIN_BPM_SEC = 15.0

# A breath peak marker is only placed once the wave has fallen away

# from it for this long. Delays the marker slightly, but a marker

# that appears never moves or disappears.

PEAK_CONFIRM_SEC = 1.0

# If no face is seen for longer than this, the breathing signal is

# treated as "broken" and a new segment starts when the face returns

# (so the filter never bridges across the gap).

BREATH_GAP_RESET_SEC = 2.0

# BPM display smoothing (0..1, higher = reacts faster, more jitter)

BPM_SMOOTH_ALPHA = 0.2

# ============================================================

# BREATHING WAVE + BREATHS-PER-MINUTE (BPM)

# ============================================================

#

# SIGNAL CHAIN (live)

# -------------------

# 1. Keep the raw (time, temperature) samples of the breathing box

#    while a face is visible.

# 2. Resample onto an even time grid (BREATH_FS Hz).

# 3. DETREND: subtract a slow running average (BREATH_DETREND_SEC).

#    This removes slow drift so the wave stays centred on 0.

# 4. BAND-PASS (BREATH_LOW_HZ .. BREATH_HIGH_HZ) with a CAUSAL

#    (streaming) Butterworth filter. Each new point is computed ONCE

#    from the past only, so once a point is drawn it NEVER changes.

#       wave goes UP   -> warm exhaled air hits the box

#       wave goes DOWN -> cool inhaled air

#    (Cost: the wave is delayed by ~1-2 s vs. the real breath.)

# 5. Breath peaks are "committed" once confirmed (PEAK_CONFIRM_SEC)

#    and never removed. BPM = 60 / median(time between peaks),

#    falling back to an FFT if fewer than 3 peaks exist yet.

#

# FINAL SUMMARY PLOT uses a zero-phase (filtfilt) version of the same

# chain on the whole segment - no delay and best quality, so it can

# look slightly different (time-shifted) from the live plot.

#

# FACE LOST -> the signal is split into "segments"; the filter is

# never run across a gap.

#

_BREATH_SOS = butter(

    BREATH_FILTER_ORDER,

    [BREATH_LOW_HZ, BREATH_HIGH_HZ],

    btype="bandpass",

    fs=BREATH_FS,

    output="sos",

)

_N_SECTIONS = _BREATH_SOS.shape[0]

_EMA_ALPHA = 1.0 - float(np.exp(-1.0 / (BREATH_DETREND_SEC * BREATH_FS)))

_MIN_PEAK_DIST = max(1, int(BREATH_FS / BREATH_HIGH_HZ))   # in samples

def ema_detrend(x, zi=None):

    """

    Subtract a slow running average (the 'trend') from x.

    Works in streaming mode: pass back the returned zi for the next chunk.

    Returns (detrended, zi).

    """

    a = _EMA_ALPHA

    if zi is None:

        zi = np.array([(1.0 - a) * x[0]])      # start the trend at the first value

    trend, zi = lfilter([a], [1.0, -(1.0 - a)], x, zi=zi)

    return x - trend, zi

def bpm_from_peaks_or_fft(peak_times, yg):

    """BPM from peak times (needs >= 3 peaks), else dominant FFT frequency of yg."""

    if len(peak_times) >= 3:

        return 60.0 / float(np.median(np.diff(peak_times)))

    n_fft = 4096

    spectrum = np.abs(np.fft.rfft(yg * np.hanning(len(yg)), n=n_fft))

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / BREATH_FS)

    band = (freqs >= BREATH_LOW_HZ) & (freqs <= BREATH_HIGH_HZ)

    if not band.any():

        return float("nan")

    return float(freqs[band][np.argmax(spectrum[band])] * 60.0)

def estimate_bpm(tg, yg, peaks):

    """BPM from filtered wave yg (sampled at times tg) and its peak indices."""

    return bpm_from_peaks_or_fft(tg[peaks], yg)

def process_breathing_segment(t, v):

    """

    OFFLINE (zero-phase) version - used for the final summary plot.

    t, v: raw sample times (s) and breathing-box temperatures (C) of ONE

          continuous segment (no gaps).

    Returns (tg, yg, peaks, bpm) or None if the segment is too short.

    """

    t = np.asarray(t, dtype=float)

    v = np.asarray(v, dtype=float)

    if t.size < 2 or (t[-1] - t[0]) < BREATH_MIN_WAVE_SEC:

        return None

    tg = np.arange(t[0], t[-1], 1.0 / BREATH_FS)

    if tg.size < 30:

        return None

    vg = np.interp(tg, t, v)

    vg, _ = ema_detrend(vg)

    yg = sosfiltfilt(_BREATH_SOS, vg)

    peaks, _ = find_peaks(yg, distance=_MIN_PEAK_DIST, prominence=0.25 * np.std(yg))

    bpm = float("nan")

    if (tg[-1] - tg[0]) >= BREATH_MIN_BPM_SEC:

        bpm = estimate_bpm(tg, yg, peaks)

    return tg, yg, peaks, bpm

def _new_segment():

    return {

        "t": [], "v": [],                          # raw samples

        "next_t": None,                            # next grid time to compute

        "ema_zi": None,                            # detrend filter state

        "zi": np.zeros((_N_SECTIONS, 2)),          # band-pass filter state

        "gt": [], "gy": [],                        # drawn wave (never edited)

        "peak_t": [], "peak_y": [],                # committed peaks (never removed)

    }

class BreathingTracker:

    """Streaming breathing wave + BPM. Points, once computed, never change."""

    def __init__(self):

        self.segments = []

        self.last_t = None

        self.bpm = float("nan")          # smoothed BPM (nan = unavailable)

        self.bpm_history = []            # every live BPM estimate

    # ---------------- feeding data ----------------

    def add_sample(self, t, v):

        if self.last_t is None or (t - self.last_t) > BREATH_GAP_RESET_SEC:

            self._start_new_segment()

        seg = self.segments[-1]

        seg["t"].append(t)

        seg["v"].append(v)

        self.last_t = t

    def _start_new_segment(self):

        if self.segments:

            self._advance(self.segments[-1])     # flush the old segment

            self._detect_peaks(self.segments[-1])

        self.segments.append(_new_segment())

        self.bpm = float("nan")                  # restart BPM for the new segment

    # ---------------- streaming filter ----------------

    @staticmethod

    def _advance(seg):

        """Filter all raw data that has arrived since the last call (once)."""

        t = seg["t"]

        if len(t) < 2:

            return

        if seg["next_t"] is None:

            seg["next_t"] = t[0]

        t_end = t[-1]

        n_new = int(np.floor((t_end - seg["next_t"]) * BREATH_FS)) + 1

        if n_new <= 0:

            return

        tg = seg["next_t"] + np.arange(n_new) / BREATH_FS

        i0 = max(0, bisect_left(t, tg[0]) - 1)

        vg = np.interp(tg, t[i0:], seg["v"][i0:])

        vg, seg["ema_zi"] = ema_detrend(vg, seg["ema_zi"])

        yg, seg["zi"] = sosfilt(_BREATH_SOS, vg, zi=seg["zi"])

        # Skip the filter start-up part - it is not drawn at all

        keep = (tg - t[0]) >= BREATH_MIN_WAVE_SEC

        seg["gt"].extend(tg[keep].tolist())

        seg["gy"].extend(yg[keep].tolist())

        seg["next_t"] = float(tg[-1]) + 1.0 / BREATH_FS

    def _detect_peaks(self, seg):

        """Commit newly confirmed peaks; return the current BPM (nan if unknown)."""

        gt, gy = seg["gt"], seg["gy"]

        if len(gt) < 30:

            return float("nan")

        i0 = bisect_left(gt, gt[-1] - BREATH_BUFFER_SEC)

        tt = np.asarray(gt[i0:])

        yy = np.asarray(gy[i0:])

        peaks, _ = find_peaks(yy, distance=_MIN_PEAK_DIST, prominence=0.25 * np.std(yy))

        confirm_before = tt[-1] - PEAK_CONFIRM_SEC

        min_gap = _MIN_PEAK_DIST / BREATH_FS

        for p in peaks:

            pt = float(tt[p])

            if pt > confirm_before:

                continue                                  # not confirmed yet

            if seg["peak_t"] and (pt - seg["peak_t"][-1]) < min_gap:

                continue                                  # already have it / too close

            seg["peak_t"].append(pt)

            seg["peak_y"].append(float(yy[p]))

        if (tt[-1] - seg["t"][0]) < BREATH_MIN_BPM_SEC:

            return float("nan")

        j = bisect_left(seg["peak_t"], tt[0])

        recent_peaks = np.asarray(seg["peak_t"][j:])

        return bpm_from_peaks_or_fft(recent_peaks, yy)

    # ---------------- live update ----------------

    def update(self, now):

        """Call periodically (e.g. every few frames)."""

        if not self.segments:

            return

        face_lost = self.last_t is None or (now - self.last_t) > BREATH_GAP_RESET_SEC

        if face_lost:

            self.bpm = float("nan")      # no live BPM without a face

            return                       # keep the wave already drawn

        seg = self.segments[-1]

        self._advance(seg)

        bpm_now = self._detect_peaks(seg)

        if not np.isnan(bpm_now):

            self.bpm_history.append(bpm_now)

            if np.isnan(self.bpm):

                self.bpm = bpm_now

            else:

                self.bpm += BPM_SMOOTH_ALPHA * (bpm_now - self.bpm)

    # ---------------- for plotting ----------------

    def get_plot_data(self, window_start):

        """x, y (wave, NaN between segments) and peak_x, peak_y, for t >= window_start."""

        chunks = []

        for seg in reversed(self.segments):

            if not seg["gt"]:

                continue

            if seg["gt"][-1] < window_start:

                break

            chunks.append(seg)

        chunks.reverse()

        x, y, px, py = [], [], [], []

        nan = float("nan")

        for seg in chunks:

            i = bisect_left(seg["gt"], window_start)

            x.extend(seg["gt"][i:]); x.append(nan)

            y.extend(seg["gy"][i:]); y.append(nan)

            j = bisect_left(seg["peak_t"], window_start)

            px.extend(seg["peak_t"][j:])

            py.extend(seg["peak_y"][j:])

        return x, y, px, py

    # ---------------- for the final summary ----------------

    def final_results(self):

        """Re-filter every FULL segment offline, zero-phase (best quality)."""

        out = []

        for seg in self.segments:

            if seg["t"]:

                res = process_breathing_segment(seg["t"], seg["v"])

                if res is not None:

                    out.append(res)

        return out

breathing_tracker = BreathingTracker()

# ============================================================

# MediaPipe Face Mesh Setup

# ============================================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(

    static_image_mode=False,

    max_num_faces=1,

    refine_landmarks=True,

    min_detection_confidence=0.5,

    min_tracking_confidence=0.5

)

UPPER_LIPS_LANDMARK       = [13, 206, 426]

NOSE_HORIZONTAL_LANDMARKS = [64, 278]

NOSE_VERTICAL_LANDMARKS   = [4, 94]

NOSE_LANDMARKS = NOSE_HORIZONTAL_LANDMARKS + NOSE_VERTICAL_LANDMARKS + UPPER_LIPS_LANDMARK

# ============================================================

# EMA Landmark Smoother

# ============================================================

# Smooths the face landmarks over time so the ROIs don't jitter from

# frame to frame. Less ROI jitter = cleaner breathing signal.

class LandmarkEMASmoother:

    def __init__(self, alpha=0.4, num_landmarks=478):

        self.alpha = alpha

        self.num_landmarks = num_landmarks

        self.prev = None

    def smooth(self, face_landmarks):

        raw = np.array(

            [[lm.x, lm.y, lm.z] for lm in face_landmarks.landmark],

            dtype=np.float64

        )

        if self.prev is None or self.prev.shape != raw.shape:

            self.prev = raw.copy()

        else:

            self.prev = self.alpha * raw + (1 - self.alpha) * self.prev

        for i, lm in enumerate(face_landmarks.landmark):

            lm.x = float(self.prev[i, 0])

            lm.y = float(self.prev[i, 1])

            lm.z = float(self.prev[i, 2])

        return face_landmarks

    def reset(self):

        self.prev = None

landmark_smoother = LandmarkEMASmoother(alpha=LANDMARK_EMA_ALPHA)

# ============================================================

# ROI pixel extraction helpers

# ============================================================

# Two shapes are supported:

#   ("box", (top_left, bottom_right))   -> axis-aligned rectangle

#   ("polygon", [pt1, pt2, ...])        -> arbitrary polygon (masked)

#

# IMPORTANT: coordinates are computed on transformed_grey (CLAHE/gamma/

# sharpen enhanced - better for MediaPipe), but get_transformed_image()

# only changes pixel intensities (no resize/rotate/crop), so they line up

# 1:1 with the ORIGINAL grey frame. All pixel/temperature STATS are taken

# from `grey` (the raw, unenhanced frame), because the temperature

# calibration was built against raw pixel intensities; CLAHE/gamma/sharpen

# would silently invalidate it.

def extract_pixels(image, shape_type, geometry):

    """Returns a 1D numpy array of pixel intensities inside the ROI."""

    h, w = image.shape[:2]

    if shape_type == "box":

        top_left, bottom_right = geometry

        x1, y1 = int(top_left[0]), int(top_left[1])

        x2, y2 = int(bottom_right[0]), int(bottom_right[1])

        x1, x2 = sorted((max(0, min(x1, w)), max(0, min(x2, w))))

        y1, y2 = sorted((max(0, min(y1, h)), max(0, min(y2, h))))

        if x2 <= x1 or y2 <= y1:

            return np.array([], dtype=image.dtype)

        return image[y1:y2, x1:x2].flatten()

    elif shape_type == "polygon":

        pts = np.array([[int(p[0]), int(p[1])] for p in geometry], dtype=np.int32)

        mask = np.zeros((h, w), dtype=np.uint8)

        cv2.fillPoly(mask, [pts], 255)

        return image[mask == 255].flatten()

    else:

        raise ValueError(f"Unknown shape_type: {shape_type}")

def pixel_and_temp_stats(pixel_array, min_temp, max_temp, first_pixel, last_pixel):

    """Given raw pixel intensities for one ROI, return a dict of pixel-space

    and temperature-space statistics. Returns NaNs if the ROI is empty."""

    if pixel_array.size == 0:

        nan_stats = dict(count=0, mean_px=np.nan, std_px=np.nan, min_px=np.nan,

                          max_px=np.nan, median_px=np.nan, mean_temp=np.nan,

                          std_temp=np.nan, min_temp=np.nan, max_temp=np.nan,

                          median_temp=np.nan)

        return nan_stats

    px = pixel_array.astype(np.float64)

    temp = ulm.map_pixel_to_temperature(px, min_temp, max_temp, first_pixel, last_pixel)

    return dict(

        count=int(px.size),

        mean_px=float(np.mean(px)),

        std_px=float(np.std(px)),

        min_px=float(np.min(px)),

        max_px=float(np.max(px)),

        median_px=float(np.median(px)),

        mean_temp=float(np.mean(temp)),

        std_temp=float(np.std(temp)),

        min_temp=float(np.min(temp)),

        max_temp=float(np.max(temp)),

        median_temp=float(np.median(temp)),

    )

ROI_NAMES = ["breathing", "forehead", "cheek_L", "cheek_R", "eye_L", "eye_R", "nose"]

STAT_SUFFIXES = ["count", "mean_px", "std_px", "min_px", "max_px", "median_px",

                  "mean_temp", "std_temp", "min_temp", "max_temp", "median_temp",

                  "delta_temp_from_baseline"]

CSV_FIELDNAMES = ["frame_number", "time_sec", "face_detected"] + [

    f"{roi}_{suffix}" for roi in ROI_NAMES for suffix in STAT_SUFFIXES

] + ["breaths_per_minute"]

NAN = float("nan")

# ============================================================

# Calibration (pixel <-> temperature), computed ONCE per video

# ============================================================

# min/max temperature come from the file name (e.g. "..._30_40.mpg"),

# the pixel range from the colour-legend column of the video.

pixel_column = ulm.get_one_pixel_column(VIDEO_PATH)

min_temp, max_temp, first_pixel, last_pixel = \
    ulm.get_first_last_element_from_OnePixelColumn_AND_min_max_from_filename(

        pixel_column, VIDEO_PATH

    )

print("Calibration: min_temp=%s  max_temp=%s  first_pixel=%s  last_pixel=%s"

      % (min_temp, max_temp, first_pixel, last_pixel))

try:

    _levels = abs(float(last_pixel) - float(first_pixel))

    if _levels > 0:

        print("Approx. temperature step per grey level: %.3f C  "

              "(breathing changes are only a few such steps - see README notes)"

              % (abs(float(max_temp) - float(min_temp)) / _levels))

except Exception:

    pass

# per-ROI baseline mean temp, captured on first frame a face is detected

roi_baseline_temp = {roi: None for roi in ROI_NAMES}

# ============================================================

# OPEN VIDEO

# ============================================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():

    raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

frame_count_hint = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

print(f"Container-reported FPS (diagnostic only; not used for timing): {reported_fps:.3f}")

print(f"Frame count reported by container (diagnostic only): {frame_count_hint}")

print(f"Fallback rate if frame timestamps fail: {FALLBACK_FPS:.3f} FPS")

# ============================================================

# LIVE GRAPH SETUP (only if LIVE_PLOT)

# ============================================================

# time_data gets a row only while a face is found (plus ONE NaN row when

# the face has been lost for longer than FACE_LOST_GRACE_SEC, which breaks

# the line). All lists below always have the same length.

time_data = []

forehead_temp_smooth = []

left_cheek_temp_smooth = []

right_cheek_temp_smooth = []

forehead_sma_win = deque(maxlen=max(1, SMA_WINDOW))

left_sma_win = deque(maxlen=max(1, SMA_WINDOW))

right_sma_win = deque(maxlen=max(1, SMA_WINDOW))

# one entry per processed frame - for the "BPM over time" summary plot

bpm_log_t = []

bpm_log_v = []

breath_ylim_r = 0.05      # smoothed half-height of the breathing y-axis

if LIVE_PLOT:

    plt.ion()

    fig, (ax, ax_breath) = plt.subplots(

        2, 1,

        figsize=(9, 7.5),

        sharex=True,

        gridspec_kw={"height_ratios": [2, 1]},

    )

    (line_forehead,) = ax.plot([], [], label="Forehead", color="red")

    (line_left,) = ax.plot([], [], label="Left Cheek", color="green")

    (line_right,) = ax.plot([], [], label="Right Cheek", color="blue")

    ax.set_ylabel("Temperature (°C)")

    ax.set_title(f"Live ROI Temperature vs Video Time (SMA window = {SMA_WINDOW})")

    ax.legend(loc="upper right")

    ax.grid(True, alpha=0.3)

    ax.set_xlim(0, LIVE_WINDOW_SEC)

    (line_breath,) = ax_breath.plot([], [], label="Breathing wave", color="darkorange", linewidth=2)

    (line_peaks,) = ax_breath.plot([], [], "v", color="black", markersize=6, label="Breath peak")

    ax_breath.axhline(0, color="gray", linewidth=0.8, alpha=0.5)

    ax_breath.set_xlabel("Video time (s)")

    ax_breath.set_ylabel("Breathing signal (°C)")

    ax_breath.set_title(

        f"Nose / Breathing-box Wave (detrended, band-passed) "

        # f"{BREATH_LOW_HZ * 60:.0f}-{BREATH_HIGH_HZ * 60:.0f} BPM)"

    )

    ax_breath.legend(loc="upper right")

    ax_breath.grid(True, alpha=0.3)

    ax_breath.set_ylim(-0.1, 0.1)

    bpm_text = ax_breath.text(

        0.01, 0.95, "Breaths/min: --",

        transform=ax_breath.transAxes,

        va="top", ha="left", fontsize=13, fontweight="bold",

        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),

    )

    fig.tight_layout()

    fig.canvas.draw()

# ============================================================

# MAIN LOOP

# ============================================================

# Per-frame timestamp state. Video position timestamps can begin slightly after
# zero (or occasionally fail), so they are rebased to the first decoded frame.
timestamp_state = {
    "first_raw_sec": None,
    "last_raw_sec": None,
    "last_time_sec": None,
    "fallback_count": 0,
}

def get_video_time_sec(video_capture, current_frame_number, state):
    """Return monotonic video time using per-frame timestamps, with a fallback.

    Never use frame_number / CAP_PROP_FPS: thermal exports may report an
    incorrect container FPS (for example, 25 FPS when the recording is ~7.3 FPS).
    """
    raw_ms = video_capture.get(cv2.CAP_PROP_POS_MSEC)
    raw_sec = raw_ms / 1000.0 if raw_ms is not None else float("nan")
    valid_raw = np.isfinite(raw_sec) and raw_sec >= 0.0

    # Start the timeline at exactly zero, regardless of the first frame's PTS.
    if current_frame_number == 0:
        state["first_raw_sec"] = raw_sec if valid_raw else None
        state["last_raw_sec"] = raw_sec if valid_raw else None
        state["last_time_sec"] = 0.0
        return 0.0

    previous_time = state["last_time_sec"]
    previous_raw = state["last_raw_sec"]
    first_raw = state["first_raw_sec"]

    if valid_raw and previous_raw is not None and first_raw is not None:
        raw_step = raw_sec - previous_raw
        candidate_time = raw_sec - first_raw
        if (
            raw_step > 1e-4
            and raw_step <= MAX_VALID_TIMESTAMP_STEP_SEC
            and candidate_time > previous_time
        ):
            state["last_raw_sec"] = raw_sec
            state["last_time_sec"] = float(candidate_time)
            return float(candidate_time)

    # Timestamp was invalid / repeated / backwards. Keep time increasing using
    # the known fallback interval. This is only a fallback, not the main clock.
    state["fallback_count"] += 1
    fallback_interval = 1.0 / max(float(FALLBACK_FPS), 1e-6)
    fallback_time = 0.0 if previous_time is None else previous_time + fallback_interval
    state["last_time_sec"] = float(fallback_time)
    return float(fallback_time)


frame_number = -1

got_frame = None

face_present = False

last_face_time = None     # video time of the last frame with a face

gap_marked = False        # True once the 'line break' row of a long dropout is written

log_file = open(LOG_PATH, "w", newline="")

csv_writer = csv.DictWriter(log_file, fieldnames=CSV_FIELDNAMES)

csv_writer.writeheader()

def sma_push(window, value):

    """Add value to a moving-average window; return the average (NaN if value is NaN)."""

    if value is None or np.isnan(value):

        return NAN

    window.append(value)

    return sum(window) / len(window)

def _nz(x):

    return NAN if x is None else x

while True:

    ret, frame = cap.read()

    if not ret:

        break

    frame_number += 1

    time_sec = get_video_time_sec(cap, frame_number, timestamp_state)

    row = {"frame_number": frame_number, "time_sec": round(time_sec, 3), "face_detected": False}

    # pre-fill all ROI columns as blank in case no face is found this frame

    for roi in ROI_NAMES:

        for suffix in STAT_SUFFIXES:

            row[f"{roi}_{suffix}"] = ""

    row["breaths_per_minute"] = ""

    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    transformed_grey = ut.get_transformed_image(grey)

    rgb = cv2.cvtColor(transformed_grey, cv2.COLOR_GRAY2BGR)

    results = face_mesh.process(rgb)

    roi_means = {}          # mean temperature of each ROI in THIS frame

    face_found = False

    if results.multi_face_landmarks:

        row["face_detected"] = True

        face_found = True

        for face_landmarks in results.multi_face_landmarks:

            face_landmarks = landmark_smoother.smooth(face_landmarks)

            # Coordinates are computed on transformed_grey (better for MediaPipe),

            # but stats are pulled from `grey` (raw, calibration-safe) below.

            top_left_cords, bottom_right_cords, got_frame = ut.get_breathing_roi_cords(transformed_grey, face_landmarks)

            polygon_points, _mean_pixel_unused, got_frame = ut.get_forhead_poly_coords(transformed_grey, face_landmarks)

            cheek_left_pts, cheek_right_pts, got_frame = ut.get_cheeks_coordinates(transformed_grey, face_landmarks, [], [])

            (eye_tl, eye_br, eye_tr, eye_bl, got_frame) = ut.get_eyes_coordinates(transformed_grey, face_landmarks)

            nose_tl, nose_br, got_frame = ut.get_nose_tip_coordinates(transformed_grey, face_landmarks)

            roi_geometry = {

                "breathing": ("box", (top_left_cords, bottom_right_cords)),

                "forehead":  ("polygon", polygon_points),

                "cheek_L":   ("polygon", cheek_left_pts),   # 7-point polygon

                "cheek_R":   ("polygon", cheek_right_pts),  # 7-point polygon

                "eye_L":     ("box", (eye_tl, eye_br)),     # left inner-eye box

                "eye_R":     ("box", (eye_tr, eye_bl)),     # right inner-eye box

                "nose":      ("box", (nose_tl, nose_br)),

            }

            for roi_name, (shape_type, geometry) in roi_geometry.items():

                pixels = extract_pixels(grey, shape_type, geometry)

                stats = pixel_and_temp_stats(pixels, min_temp, max_temp, first_pixel, last_pixel)

                roi_means[roi_name] = stats["mean_temp"]

                if roi_baseline_temp[roi_name] is None and not np.isnan(stats["mean_temp"]):

                    roi_baseline_temp[roi_name] = stats["mean_temp"]

                baseline = roi_baseline_temp[roi_name]

                delta = (stats["mean_temp"] - baseline) if (baseline is not None and not np.isnan(stats["mean_temp"])) else np.nan

                for suffix in STAT_SUFFIXES:

                    if suffix == "delta_temp_from_baseline":

                        row[f"{roi_name}_{suffix}"] = "" if np.isnan(delta) else round(delta, 3)

                    else:

                        val = stats[suffix]

                        row[f"{roi_name}_{suffix}"] = "" if (isinstance(val, float) and np.isnan(val)) else (round(val, 3) if isinstance(val, float) else val)

        face_present = True

        last_face_time = time_sec

        gap_marked = False

        # ---- smoothed values for the graph ----

        forehead_s = sma_push(forehead_sma_win, roi_means.get("forehead", NAN))

        left_s = sma_push(left_sma_win, roi_means.get("cheek_L", NAN))

        right_s = sma_push(right_sma_win, roi_means.get("cheek_R", NAN))

        # ---- breathing box -> breathing tracker ----

        breathing_temp = roi_means.get("breathing", NAN)

        if not np.isnan(breathing_temp):

            breathing_tracker.add_sample(time_sec, breathing_temp)

    else:

        forehead_s = left_s = right_s = None

        # face lost this frame -> reset EMA so it doesn't blend garbage

        # history into the next detection

        landmark_smoother.reset()

        # Lost for LONGER than the grace period: clear the SMA windows so

        # old values are not averaged into the first frames after the gap.

        if (

            face_present

            and last_face_time is not None

            and (time_sec - last_face_time) > FACE_LOST_GRACE_SEC

        ):

            forehead_sma_win.clear()

            left_sma_win.clear()

            right_sma_win.clear()

            face_present = False

    # --------------------------------------------------------

    # STORE FOR THE GRAPH

    # - face found                    -> real values

    # - missing, short dropout        -> store nothing (line bridges it)

    # - missing > FACE_LOST_GRACE_SEC -> ONE NaN row (breaks the line)

    # --------------------------------------------------------

    store_row = False

    if face_found:

        store_row = True

    elif (

        last_face_time is not None

        and not gap_marked

        and (time_sec - last_face_time) > FACE_LOST_GRACE_SEC

    ):

        store_row = True

        gap_marked = True

    if store_row:

        time_data.append(time_sec)

        forehead_temp_smooth.append(_nz(forehead_s))

        left_cheek_temp_smooth.append(_nz(left_s))

        right_cheek_temp_smooth.append(_nz(right_s))

    # --------------------------------------------------------

    # BREATHING WAVE / BPM UPDATE (every PLOT_UPDATE_EVERY frames)

    # --------------------------------------------------------

    update_now = (frame_number % PLOT_UPDATE_EVERY == 0)

    if update_now:

        breathing_tracker.update(time_sec)

    bpm_now = breathing_tracker.bpm

    bpm_log_t.append(time_sec)

    bpm_log_v.append(bpm_now)

    row["breaths_per_minute"] = "" if np.isnan(bpm_now) else round(bpm_now, 2)

    # --------------------------------------------------------

    # LIVE GRAPH

    # --------------------------------------------------------

    if LIVE_PLOT and update_now:

        window_start = max(0.0, time_sec - LIVE_WINDOW_SEC)

        ax.set_xlim(window_start, window_start + LIVE_WINDOW_SEC)

        lo = bisect_left(time_data, window_start)

        t_vis = time_data[lo:]

        line_forehead.set_data(t_vis, forehead_temp_smooth[lo:])

        line_left.set_data(t_vis, left_cheek_temp_smooth[lo:])

        line_right.set_data(t_vis, right_cheek_temp_smooth[lo:])

        visible_vals = np.array(

            forehead_temp_smooth[lo:]

            + left_cheek_temp_smooth[lo:]

            + right_cheek_temp_smooth[lo:],

            dtype=float,

        )

        visible_vals = visible_vals[~np.isnan(visible_vals)]

        if visible_vals.size:

            pad = 0.3

            ax.set_ylim(visible_vals.min() - pad, visible_vals.max() + pad)

        bx, by, px, py = breathing_tracker.get_plot_data(window_start)

        line_breath.set_data(bx, by)

        line_peaks.set_data(px, py)

        by_arr = np.array(by, dtype=float)

        by_arr = by_arr[~np.isnan(by_arr)]

        if by_arr.size:

            target = max(0.02, 1.25 * float(np.max(np.abs(by_arr))))

            # grow immediately (nothing gets clipped), shrink slowly (no jumpy axis)

            if target > breath_ylim_r:

                breath_ylim_r = target

            else:

                breath_ylim_r += 0.05 * (target - breath_ylim_r)

            ax_breath.set_ylim(-breath_ylim_r, breath_ylim_r)

        if np.isnan(bpm_now):

            bpm_text.set_text("Breaths/min: --")

        else:

            bpm_text.set_text(f"Breaths/min: {bpm_now:.1f}")

        fig.canvas.draw()

        fig.canvas.flush_events()

        plt.pause(0.001)

    # --------------------------------------------------------

    # CSV + CONSOLE

    # --------------------------------------------------------

    csv_writer.writerow(row)

    if PRINT_EVERY_N_FRAMES and frame_number % PRINT_EVERY_N_FRAMES == 0:

        print(f"frame {frame_number} | t={time_sec:.2f}s | face={row['face_detected']} | "

              f"forehead_mean_temp={row['forehead_mean_temp']} | "

              f"nose_mean_temp={row['nose_mean_temp']} | "

              f"BPM={row['breaths_per_minute'] or '--'}")

    # --------------------------------------------------------

    # VIDEO WINDOWS

    # --------------------------------------------------------

    if SHOW_VIDEO_WINDOW:

        if got_frame is not None:

            shown = got_frame.copy()

            label = "BPM: --" if np.isnan(bpm_now) else f"BPM: {bpm_now:.1f}"

            cv2.putText(shown, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,

                        0.7, (255, 255, 255), 2)

            cv2.imshow("Transformed Grey", shown)

        cv2.imshow("RGB frame", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):

            break

# ============================================================

# CLEANUP

# ============================================================

log_file.close()

cap.release()

cv2.destroyAllWindows()

face_mesh.close()

plt.ioff()

print(f"\nDone. ROI log saved to: {LOG_PATH}")
last_video_time = timestamp_state["last_time_sec"]
processed_frames = frame_number + 1
print(f"Frames processed: {processed_frames}")
print(f"Last processed video timestamp: {last_video_time:.3f} s" if last_video_time is not None else "No video timestamps were processed.")
print(f"Frames that required fallback timestamps: {timestamp_state['fallback_count']}")

if processed_frames > 1 and last_video_time is not None and last_video_time > 0:
    timestamp_fps = (processed_frames - 1) / last_video_time
    print(f"Average FPS implied by the frame timestamps: {timestamp_fps:.3f}")
    if reported_fps >= 15 and timestamp_fps >= 0.8 * reported_fps:
        print("WARNING: Per-frame timestamps imply almost the same high FPS as the container metadata. "
              "For a thermal recording expected to be around 7-8 FPS, verify the final timestamp against the real video duration.")

if timestamp_state["fallback_count"]:
    print("WARNING: Some frame timestamps were invalid/repeated; check the timestamp diagnostics and FALLBACK_FPS for this video.")

if KNOWN_VIDEO_DURATION_SEC is not None and last_video_time is not None:
    duration_error = abs(last_video_time - float(KNOWN_VIDEO_DURATION_SEC))
    allowed_error = max(2.0, 0.02 * float(KNOWN_VIDEO_DURATION_SEC))
    print(f"Trusted duration check: expected {KNOWN_VIDEO_DURATION_SEC:.3f} s; "
          f"timestamp duration differs by {duration_error:.3f} s")
    if duration_error > allowed_error:
        print("WARNING: Timestamp duration does not match the configured trusted duration. "
              "Do not trust BPM until the timestamp source / fallback rate is checked.")

# ============================================================

# FINAL SUMMARY (zero-phase, best quality)

# ============================================================

# Every continuous face segment is re-filtered over its FULL length with

# a zero-phase filter (no delay), peaks are detected, and a BPM is

# reported per segment. The live plot used a causal filter, so this wave

# looks time-shifted by ~1-2 s compared with it - that is expected.

final_segments = breathing_tracker.final_results()

segment_bpms = []

with open(WAVE_LOG_PATH, "w", newline="") as wf:

    wave_writer = csv.writer(wf)

    wave_writer.writerow(["segment", "time_sec", "breathing_wave_C", "is_breath_peak"])

    for seg_no, (tg, yg, peaks, bpm) in enumerate(final_segments, start=1):

        peak_set = set(int(p) for p in peaks)

        for i in range(len(tg)):

            wave_writer.writerow([seg_no, round(float(tg[i]), 3),

                                  round(float(yg[i]), 5), 1 if i in peak_set else 0])

        if not np.isnan(bpm):

            segment_bpms.append((seg_no, float(tg[0]), float(tg[-1]), float(bpm)))

print(f"Breathing wave saved to: {WAVE_LOG_PATH}")

print()

print("Breathing summary:")

avg_bpm = NAN

if segment_bpms:

    durations = [e - s for _, s, e, _ in segment_bpms]

    avg_bpm = float(np.average([b for _, _, _, b in segment_bpms], weights=durations))

    for seg_no, s, e, b in segment_bpms:

        print(f"  Segment {seg_no}: {s:7.1f}s - {e:7.1f}s  ->  {b:5.1f} breaths/min")

    print(f"  Time-weighted average: {avg_bpm:.1f} breaths/min")

else:

    print(f"  Not enough continuous face time (need >= {BREATH_MIN_BPM_SEC:.0f} s) to compute BPM.")

if any(not np.isnan(v) for v in forehead_temp_smooth):

    fig2, (ax2, ax3, ax4) = plt.subplots(

        3, 1, figsize=(10, 9), sharex=True,

        gridspec_kw={"height_ratios": [2, 1, 1]},

    )

    ax2.plot(time_data, forehead_temp_smooth, label="Forehead (SMA)", color="red")

    ax2.plot(time_data, left_cheek_temp_smooth, label="Left Cheek (SMA)", color="green")

    ax2.plot(time_data, right_cheek_temp_smooth, label="Right Cheek (SMA)", color="blue")

    ax2.set_ylabel("Temperature (°C)")

    ax2.set_title("Full Video - Skin Temperature")

    ax2.legend(loc="upper right")

    ax2.grid(True, alpha=0.3)

    all_x, all_y, all_px, all_py = [], [], [], []

    for tg, yg, peaks, _bpm in final_segments:

        all_x.extend(tg.tolist()); all_x.append(NAN)

        all_y.extend(yg.tolist()); all_y.append(NAN)

        all_px.extend(tg[peaks].tolist())

        all_py.extend(yg[peaks].tolist())

    ax3.plot(all_x, all_y, label="Breathing wave", color="darkorange", linewidth=1.5)

    ax3.plot(all_px, all_py, "v", color="black", markersize=5, label="Breath peak")

    ax3.axhline(0, color="gray", linewidth=0.8, alpha=0.5)

    ax3.set_ylabel("Breathing signal (°C)")

    if not np.isnan(avg_bpm):

        ax3.set_title(f"Full Video - Breathing Wave  (average {avg_bpm:.1f} breaths/min)")

    else:

        ax3.set_title("Full Video - Breathing Wave")

    ax3.legend(loc="upper right")

    ax3.grid(True, alpha=0.3)

    ax4.plot(bpm_log_t, bpm_log_v, color="purple")

    ax4.set_xlabel("Video time (s)")

    ax4.set_ylabel("Breaths/min")

    ax4.set_title("Live BPM estimate over the video")

    ax4.grid(True, alpha=0.3)

    fig2.tight_layout()

    plt.show()

else:

    print("No face was detected in any frame - nothing to plot.")

# # Final CODE for YOGA by Akash V.
# # This code is fially used for the Web Integration of the YOGA project. Using mobile Thermal camera


# # ============================================================
# # TOPDON TC001 - LIVE ROI TEMPERATURE GRAPHER (RADIOMETRIC)
# # ============================================================
# #
# # PIPELINE:
# #
# # 1. Open the TC001 with CAP_PROP_CONVERT_RGB = 0, so OpenCV hands
# #    back the RAW byte stream instead of mangling it into BGR.
# # 2. Reshape the raw stream into two 256x192 sub-images:
# #       raw[0] -> "image" half   (YUYV422 preview, used for display
# #                                  and MediaPipe face detection)
# #       raw[1] -> "thermal" half (raw radiometric payload - the
# #                                  camera's actual per-pixel
# #                                  temperature reading)
# # 3. Decode raw[1] into a (192, 256) float32 array of real
# #    temperatures in Celsius (see decode_temperature_celsius()).
# # 4. Run MediaPipe Face Mesh on the "image" half only.
# # 5. Get ROI coordinates (forehead polygon, cheek polygons,
# #    breathing box) from the utilities module, using the SAME pixel
# #    grid as the thermal array (both are 256x192) - so the
# #    coordinates line up 1:1, no scaling needed.
# # 6. Look up the mean REAL temperature for each ROI directly from
# #    the decoded temperature array (never from grayscale pixels).
# # 7. Plot + log all 4 ROIs (forehead, left cheek, right cheek,
# #    breathing box) vs time, with a simple moving average.
# # 8. (NEW) Turn the breathing-box temperature into a smooth,
# #    wave-like breathing signal (band-pass filter) and compute
# #    Breaths Per Minute (BPM) from it.
# #
# # ============================================================


# import csv
# import os
# import time
# from bisect import bisect_left
# from collections import deque

# import cv2
# import numpy as np
# import matplotlib.pyplot as plt
# from scipy.signal import butter, sosfilt, sosfiltfilt, lfilter, find_peaks

# import mediapipe as mp

# from utilities import (
#     get_transformed_image,
#     get_forhead_poly_coords,
#     get_cheeks_coordinates,
#     get_breathing_roi_cords,
# )


# # ============================================================
# # USER CONFIG
# # ============================================================

# CAMERA_INDEX = 0

# # TC001 sensor resolution (each of the two stacked sub-images)
# WIDTH = 256
# HEIGHT = 192

# # Discard the first few frames while the sensor/AGC settles
# WARMUP_FRAMES = 30

# # If your feed looks sideways, set this True - it rotates BOTH the
# # grayscale image and the temperature array together, so ROI
# # coordinates still line up.
# ROTATE_90_CLOCKWISE = False

# OUTPUT_CSV_PATH = "roi_temperatures_radiometric.csv"

# PLOT_UPDATE_EVERY = 3
# SHOW_VIDEO_WINDOW = True

# # Width of the scrolling live graph. 30 s shows ~6 breaths at
# # 12 BPM (15 s only showed ~3, which is hard to read as a wave).
# LIVE_WINDOW_SEC = 30.0

# SMA_WINDOW = 15

# # Light smoothing only - the real "wave" shaping is now done by the
# # band-pass filter below, so this can be small.
# BREATHING_SMA_WINDOW = 5

# # ---------------- Breathing wave / BPM settings ----------------

# # Normal resting breathing is ~0.2-0.33 Hz (12-20 BPM). The band
# # below allows 6 - 36 BPM, which covers slow yoga breathing too.
# # Anything slower (drift) or faster (sensor noise) is removed.
# BREATH_LOW_HZ = 0.10
# BREATH_HIGH_HZ = 0.60

# # Breathing signal is resampled to this fixed rate before filtering
# # (camera frame times are slightly irregular).
# BREATH_FS = 10.0
# BREATH_FILTER_ORDER = 2

# # Only the most recent N seconds are used for peak detection + BPM.
# BREATH_BUFFER_SEC = 30.0

# # DETRENDING: a slow running average (time constant below, in seconds)
# # is subtracted from the breathing signal before the band-pass filter,
# # so slow temperature drift (nose warming up / cooling down, camera
# # drift) can't tilt or shift the wave. Use a value of ~2-3 breath
# # cycles: bigger = removes only very slow drift, smaller = more
# # aggressive (but starts to eat into slow breathing).
# BREATH_DETREND_SEC = 10.0

# # The first N seconds of every new segment are filter start-up and are
# # NOT drawn (this is what keeps the plotted wave from jumping later).
# BREATH_MIN_WAVE_SEC = 6.0

# # BPM is shown once a segment has this many seconds of data.
# BREATH_MIN_BPM_SEC = 15.0

# # A breath peak marker is only placed once the wave has fallen away
# # from it for this long. Delays the marker slightly, but a marker
# # that appears never moves or disappears.
# PEAK_CONFIRM_SEC = 1.0

# # If no face is seen for longer than this, the breathing signal is
# # treated as "broken" and a new segment starts when the face returns
# # (so the filter never bridges across the gap).
# BREATH_GAP_RESET_SEC = 1.5

# # BPM display smoothing (0..1, higher = reacts faster, more jitter)
# BPM_SMOOTH_ALPHA = 0.2


# # ============================================================
# # RADIOMETRIC DECODE
# # ============================================================
# #
# # HOW THE TC001 ENCODES TEMPERATURE
# # ----------------------------------
# # The "thermal" half of the frame (raw[1]) is a (192, 256, 2)
# # array of raw bytes - 2 bytes for every pixel, already split into
# # a low byte and a high byte:
# #
# #     low  = thermal_bytes[:, :, 0]
# #     high = thermal_bytes[:, :, 1]
# #
# # Reassembling the two bytes (little-endian: low byte first) gives
# # a single 16-bit integer per pixel:
# #
# #     raw_value = low + (high << 8)
# #
# # The TC001's sensor (an InfiRay Tiny1-C core) reports temperature
# # pre-scaled by a fixed factor of 64 counts per Kelvin. This scale
# # factor was reverse-engineered by the open-source thermal camera
# # community (e.g. the PyThermalCamera project) and is specific to
# # this sensor family - it is not something you calibrate per frame:
# #
# #     temperature_kelvin  = raw_value / 64.0
# #     temperature_celsius = temperature_kelvin - 273.15
# #
# # This is why NO min/max calibration frame is needed here, unlike
# # the earlier grayscale-based version of this script: the sensor
# # already reports an absolute, factory-calibrated temperature per
# # pixel. We are just decoding it, not estimating it.
# #
# # Accuracy note: the /64 formula is a well-validated community
# # reverse-engineering, not an official spec. Expect it to be good
# # for relative comparisons (forehead vs. cheek trends) and roughly
# # accurate in absolute terms, but it's not lab-grade calibrated.
# #

# def decode_temperature_celsius(thermal_bytes):
#     """
#     thermal_bytes: (H, W, 2) uint8 array - the raw radiometric half
#                    of the TC001 frame.

#     Returns: (H, W) float32 array of temperature in Celsius.
#     """

#     low = thermal_bytes[:, :, 0].astype(np.uint16)
#     high = thermal_bytes[:, :, 1].astype(np.uint16)

#     raw_value = low + (high << 8)

#     temperature_kelvin = raw_value.astype(np.float32) / 64.0

#     temperature_celsius = temperature_kelvin - 273.15

#     return temperature_celsius


# # ============================================================
# # ROI -> MEAN TEMPERATURE HELPERS
# # ============================================================
# #
# # These read directly from the decoded temperature_celsius array,
# # never from a grayscale/pixel-intensity image.
# #

# def polygon_mean_temperature(temperature_celsius, polygon_points):
#     """
#     Mean real temperature (°C) inside a polygon ROI
#     (used for forehead and cheeks).
#     """

#     polygon = np.array(polygon_points, dtype=np.int32)

#     mask = np.zeros(temperature_celsius.shape, dtype=np.uint8)

#     cv2.fillPoly(mask, [polygon], 255)

#     values = temperature_celsius[mask == 255]

#     if values.size == 0:
#         return float("nan")

#     return float(np.mean(values))


# def box_mean_temperature(temperature_celsius, top_left, bottom_right):
#     """
#     Mean real temperature (°C) inside a rectangular ROI
#     (used for the breathing box).
#     """

#     h, w = temperature_celsius.shape

#     x1, y1 = top_left
#     x2, y2 = bottom_right

#     x1 = max(0, min(x1, w))
#     x2 = max(0, min(x2, w))
#     y1 = max(0, min(y1, h))
#     y2 = max(0, min(y2, h))

#     crop = temperature_celsius[y1:y2, x1:x2]

#     if crop.size == 0:
#         return float("nan")

#     return float(np.mean(crop))


# # ============================================================
# # BREATHING WAVE + BREATHS-PER-MINUTE (BPM)
# # ============================================================
# # BREATHING WAVE + BREATHS-PER-MINUTE (BPM)
# # ============================================================
# #
# # SIGNAL CHAIN (live)
# # -------------------
# # 1. Keep the raw (time, temperature) samples of the breathing box
# #    while a face is visible.
# # 2. Resample onto an even time grid (BREATH_FS Hz).
# # 3. DETREND: subtract a slow running average (BREATH_DETREND_SEC).
# #    This removes slow drift so the wave stays centred on 0.
# # 4. BAND-PASS (BREATH_LOW_HZ .. BREATH_HIGH_HZ) with a CAUSAL
# #    (streaming) Butterworth filter. Each new point is computed ONCE
# #    from the past only, so once a point is drawn it NEVER changes.
# #       wave goes UP   -> warm exhaled air hits the box
# #       wave goes DOWN -> cool inhaled air
# #    (Cost: the wave is delayed by ~1-2 s vs. the real breath.)
# # 5. Breath peaks are "committed" once confirmed (PEAK_CONFIRM_SEC)
# #    and never removed. BPM = 60 / median(time between peaks),
# #    falling back to an FFT if fewer than 3 peaks exist yet.
# #
# # FINAL SUMMARY PLOT uses a zero-phase (filtfilt) version of the same
# # chain on the whole segment - no delay and best quality, so it can
# # look slightly different (time-shifted) from the live plot.
# #
# # FACE LOST -> the signal is split into "segments"; the filter is
# # never run across a gap.
# #

# _BREATH_SOS = butter(
#     BREATH_FILTER_ORDER,
#     [BREATH_LOW_HZ, BREATH_HIGH_HZ],
#     btype="bandpass",
#     fs=BREATH_FS,
#     output="sos",
# )

# _N_SECTIONS = _BREATH_SOS.shape[0]
# _EMA_ALPHA = 1.0 - float(np.exp(-1.0 / (BREATH_DETREND_SEC * BREATH_FS)))
# _MIN_PEAK_DIST = max(1, int(BREATH_FS / BREATH_HIGH_HZ))   # in samples


# def ema_detrend(x, zi=None):
#     """
#     Subtract a slow running average (the 'trend') from x.
#     Works in streaming mode: pass back the returned zi for the next chunk.

#     Returns (detrended, zi).
#     """

#     a = _EMA_ALPHA

#     if zi is None:
#         zi = np.array([(1.0 - a) * x[0]])      # start the trend at the first value

#     trend, zi = lfilter([a], [1.0, -(1.0 - a)], x, zi=zi)

#     return x - trend, zi


# def bpm_from_peaks_or_fft(peak_times, yg):
#     """BPM from peak times (needs >= 3 peaks), else dominant FFT frequency of yg."""

#     if len(peak_times) >= 3:
#         return 60.0 / float(np.median(np.diff(peak_times)))

#     n_fft = 4096
#     spectrum = np.abs(np.fft.rfft(yg * np.hanning(len(yg)), n=n_fft))
#     freqs = np.fft.rfftfreq(n_fft, d=1.0 / BREATH_FS)
#     band = (freqs >= BREATH_LOW_HZ) & (freqs <= BREATH_HIGH_HZ)

#     if not band.any():
#         return float("nan")

#     return float(freqs[band][np.argmax(spectrum[band])] * 60.0)


# def estimate_bpm(tg, yg, peaks):
#     """BPM from filtered wave yg (sampled at times tg) and its peak indices."""
#     return bpm_from_peaks_or_fft(tg[peaks], yg)


# def process_breathing_segment(t, v):
#     """
#     OFFLINE (zero-phase) version - used for the final summary plot.

#     t, v: raw sample times (s) and breathing-box temperatures (C) of ONE
#           continuous segment (no gaps).

#     Returns (tg, yg, peaks, bpm) or None if the segment is too short.
#     """

#     t = np.asarray(t, dtype=float)
#     v = np.asarray(v, dtype=float)

#     if t.size < 2 or (t[-1] - t[0]) < BREATH_MIN_WAVE_SEC:
#         return None

#     tg = np.arange(t[0], t[-1], 1.0 / BREATH_FS)

#     if tg.size < 30:
#         return None

#     vg = np.interp(tg, t, v)
#     vg, _ = ema_detrend(vg)

#     yg = sosfiltfilt(_BREATH_SOS, vg)

#     peaks, _ = find_peaks(yg, distance=_MIN_PEAK_DIST, prominence=0.25 * np.std(yg))

#     bpm = float("nan")
#     if (tg[-1] - tg[0]) >= BREATH_MIN_BPM_SEC:
#         bpm = estimate_bpm(tg, yg, peaks)

#     return tg, yg, peaks, bpm


# def _new_segment():
#     return {
#         "t": [], "v": [],                          # raw samples
#         "next_t": None,                            # next grid time to compute
#         "ema_zi": None,                            # detrend filter state
#         "zi": np.zeros((_N_SECTIONS, 2)),          # band-pass filter state
#         "gt": [], "gy": [],                        # drawn wave (never edited)
#         "peak_t": [], "peak_y": [],                # committed peaks (never removed)
#     }


# class BreathingTracker:
#     """Streaming breathing wave + BPM. Points, once computed, never change."""

#     def __init__(self):
#         self.segments = []
#         self.last_t = None
#         self.bpm = float("nan")          # smoothed BPM (nan = unavailable)
#         self.bpm_history = []            # every live BPM estimate

#     # ---------------- feeding data ----------------

#     def add_sample(self, t, v):
#         if self.last_t is None or (t - self.last_t) > BREATH_GAP_RESET_SEC:
#             self._start_new_segment()

#         seg = self.segments[-1]
#         seg["t"].append(t)
#         seg["v"].append(v)
#         self.last_t = t

#     def _start_new_segment(self):
#         if self.segments:
#             self._advance(self.segments[-1])     # flush the old segment
#             self._detect_peaks(self.segments[-1])
#         self.segments.append(_new_segment())
#         self.bpm = float("nan")                  # restart BPM for the new segment

#     # ---------------- streaming filter ----------------

#     @staticmethod
#     def _advance(seg):
#         """Filter all raw data that has arrived since the last call (once)."""

#         t = seg["t"]
#         if len(t) < 2:
#             return

#         if seg["next_t"] is None:
#             seg["next_t"] = t[0]

#         t_end = t[-1]
#         n_new = int(np.floor((t_end - seg["next_t"]) * BREATH_FS)) + 1

#         if n_new <= 0:
#             return

#         tg = seg["next_t"] + np.arange(n_new) / BREATH_FS

#         i0 = max(0, bisect_left(t, tg[0]) - 1)
#         vg = np.interp(tg, t[i0:], seg["v"][i0:])

#         vg, seg["ema_zi"] = ema_detrend(vg, seg["ema_zi"])
#         yg, seg["zi"] = sosfilt(_BREATH_SOS, vg, zi=seg["zi"])

#         # Skip the filter start-up part - it is not drawn at all
#         keep = (tg - t[0]) >= BREATH_MIN_WAVE_SEC
#         seg["gt"].extend(tg[keep].tolist())
#         seg["gy"].extend(yg[keep].tolist())

#         seg["next_t"] = float(tg[-1]) + 1.0 / BREATH_FS

#     def _detect_peaks(self, seg):
#         """Commit newly confirmed peaks; return the current BPM (nan if unknown)."""

#         gt, gy = seg["gt"], seg["gy"]

#         if len(gt) < 30:
#             return float("nan")

#         i0 = bisect_left(gt, gt[-1] - BREATH_BUFFER_SEC)
#         tt = np.asarray(gt[i0:])
#         yy = np.asarray(gy[i0:])

#         peaks, _ = find_peaks(yy, distance=_MIN_PEAK_DIST, prominence=0.25 * np.std(yy))

#         confirm_before = tt[-1] - PEAK_CONFIRM_SEC
#         min_gap = _MIN_PEAK_DIST / BREATH_FS

#         for p in peaks:
#             pt = float(tt[p])
#             if pt > confirm_before:
#                 continue                                  # not confirmed yet
#             if seg["peak_t"] and (pt - seg["peak_t"][-1]) < min_gap:
#                 continue                                  # already have it / too close
#             seg["peak_t"].append(pt)
#             seg["peak_y"].append(float(yy[p]))

#         if (tt[-1] - seg["t"][0]) < BREATH_MIN_BPM_SEC:
#             return float("nan")

#         j = bisect_left(seg["peak_t"], tt[0])
#         recent_peaks = np.asarray(seg["peak_t"][j:])

#         return bpm_from_peaks_or_fft(recent_peaks, yy)

#     # ---------------- live update ----------------

#     def update(self, now):
#         """Call periodically (e.g. every few frames)."""

#         if not self.segments:
#             return

#         face_lost = self.last_t is None or (now - self.last_t) > BREATH_GAP_RESET_SEC

#         if face_lost:
#             self.bpm = float("nan")      # no live BPM without a face
#             return                       # keep the wave already drawn

#         seg = self.segments[-1]
#         self._advance(seg)
#         bpm_now = self._detect_peaks(seg)

#         if not np.isnan(bpm_now):
#             self.bpm_history.append(bpm_now)
#             if np.isnan(self.bpm):
#                 self.bpm = bpm_now
#             else:
#                 self.bpm += BPM_SMOOTH_ALPHA * (bpm_now - self.bpm)

#     # ---------------- for plotting ----------------

#     def get_plot_data(self, window_start):
#         """x, y (wave, NaN between segments) and peak_x, peak_y, for t >= window_start."""

#         chunks = []
#         for seg in reversed(self.segments):
#             if not seg["gt"]:
#                 continue
#             if seg["gt"][-1] < window_start:
#                 break
#             chunks.append(seg)
#         chunks.reverse()

#         x, y, px, py = [], [], [], []
#         nan = float("nan")

#         for seg in chunks:
#             i = bisect_left(seg["gt"], window_start)
#             x.extend(seg["gt"][i:]); x.append(nan)
#             y.extend(seg["gy"][i:]); y.append(nan)

#             j = bisect_left(seg["peak_t"], window_start)
#             px.extend(seg["peak_t"][j:])
#             py.extend(seg["peak_y"][j:])

#         return x, y, px, py

#     # ---------------- for the final summary ----------------

#     def final_results(self):
#         """Re-filter every FULL segment offline, zero-phase (best quality)."""

#         out = []
#         for seg in self.segments:
#             if seg["t"]:
#                 res = process_breathing_segment(seg["t"], seg["v"])
#                 if res is not None:
#                     out.append(res)
#         return out


# breathing_tracker = BreathingTracker()


# # ============================================================
# # OPEN CAMERA (RAW MODE)
# # ============================================================

# cap = cv2.VideoCapture(CAMERA_INDEX)

# if not cap.isOpened():
#     raise RuntimeError(f"Could not open camera at index {CAMERA_INDEX}")

# # Do NOT let OpenCV auto-convert the raw stream to BGR - we need
# # the untouched bytes to decode the thermal half ourselves.
# cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)

# for _ in range(WARMUP_FRAMES):
#     cap.read()

# ret, probe_frame = cap.read()

# if not ret:
#     cap.release()
#     raise RuntimeError("Could not read a frame from the TC001.")

# print("Raw frame shape:", probe_frame.shape, "dtype:", probe_frame.dtype)


# # ============================================================
# # MEDIAPIPE SETUP
# # ============================================================

# mp_face_mesh = mp.solutions.face_mesh

# face_mesh = mp_face_mesh.FaceMesh(
#     static_image_mode=False,
#     max_num_faces=1,
#     refine_landmarks=True,
#     min_detection_confidence=0.5,
#     min_tracking_confidence=0.5,
# )


# # ============================================================
# # LIVE GRAPH SETUP
# # ============================================================

# plt.ion()

# fig, (ax, ax_breath) = plt.subplots(
#     2, 1,
#     figsize=(9, 7.5),
#     sharex=True,
#     gridspec_kw={"height_ratios": [2, 1]},
# )

# NAN = float("nan")

# # NOTE: time_data gets ONE entry for EVERY frame (face or no face).
# # Frames without a face store NaN, which makes matplotlib leave a
# # gap in the line instead of freezing/removing the graph.
# time_data = []

# forehead_temp_data = []
# left_cheek_temp_data = []
# right_cheek_temp_data = []
# breathing_temp_data = []

# forehead_temp_smooth = []
# left_cheek_temp_smooth = []
# right_cheek_temp_smooth = []
# breathing_temp_smooth = []

# forehead_sma_win = deque(maxlen=max(1, SMA_WINDOW))
# left_sma_win = deque(maxlen=max(1, SMA_WINDOW))
# right_sma_win = deque(maxlen=max(1, SMA_WINDOW))
# breathing_sma_win = deque(maxlen=max(1, BREATHING_SMA_WINDOW))

# (line_forehead,) = ax.plot([], [], label="Forehead", color="red")
# (line_left,) = ax.plot([], [], label="Left Cheek", color="green")
# (line_right,) = ax.plot([], [], label="Right Cheek", color="blue")

# ax.set_ylabel("Temperature (°C)")
# ax.set_title(f"Live ROI Temperature vs Time (SMA window = {SMA_WINDOW})")
# ax.legend(loc="upper right")
# ax.grid(True, alpha=0.3)
# ax.set_xlim(0, LIVE_WINDOW_SEC)

# (line_breath,) = ax_breath.plot([], [], label="Breathing wave", color="darkorange", linewidth=2)
# (line_peaks,) = ax_breath.plot([], [], "v", color="black", markersize=6, label="Breath peak")
# ax_breath.axhline(0, color="gray", linewidth=0.8, alpha=0.5)
# ax_breath.set_xlabel("Time (s)")
# ax_breath.set_ylabel("Breathing signal (°C)")
# ax_breath.set_title(
#     f"Nose / Breathing-box Wave (detrended, band-pass {BREATH_LOW_HZ * 60:.0f}-{BREATH_HIGH_HZ * 60:.0f} BPM)"
# )
# ax_breath.legend(loc="upper right")
# ax_breath.grid(True, alpha=0.3)
# ax_breath.set_ylim(-0.1, 0.1)

# bpm_text = ax_breath.text(
#     0.01, 0.95, "Breaths/min: --",
#     transform=ax_breath.transAxes,
#     va="top", ha="left", fontsize=13, fontweight="bold",
#     bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
# )

# fig.tight_layout()
# fig.canvas.draw()


# # ============================================================
# # CSV SETUP
# # ============================================================

# csv_file = open(OUTPUT_CSV_PATH, mode="w", newline="")
# csv_writer = csv.writer(csv_file)

# csv_writer.writerow([
#     "frame_index", "time_sec",
#     "forehead_temp_C", "left_cheek_temp_C",
#     "right_cheek_temp_C", "breathing_temp_C",
#     "forehead_temp_C_sma", "left_cheek_temp_C_sma",
#     "right_cheek_temp_C_sma", "breathing_temp_C_sma",
#     "breaths_per_minute",
# ])


# # ============================================================
# # MAIN LOOP
# # ============================================================

# frame_idx = 0
# stream_start_time = time.time()
# face_present = False
# breath_ylim_r = 0.05      # smoothed half-height of the breathing y-axis

# window_name = "TC001 - Real Temperature ROIs (press 'q' to quit)"

# while True:

#     ret, frame = cap.read()

#     if not ret:
#         print("Camera stopped returning frames - stopping.")
#         break

#     # --------------------------------------------------------
#     # SPLIT RAW FRAME INTO IMAGE HALF + THERMAL HALF
#     # --------------------------------------------------------

#     try:
#         raw = np.reshape(frame[0], (2, HEIGHT, WIDTH, 2))
#     except Exception as e:
#         print("Reshape failed, skipping frame:", e)
#         continue

#     image_yuyv = raw[0]      # AGC preview half (YUYV422)
#     thermal_bytes = raw[1]   # raw radiometric half

#     # --------------------------------------------------------
#     # DECODE REAL TEMPERATURE (°C) FOR EVERY PIXEL
#     # --------------------------------------------------------

#     temperature_celsius = decode_temperature_celsius(thermal_bytes)

#     # --------------------------------------------------------
#     # GET A VIEWABLE GRAYSCALE IMAGE FROM THE PREVIEW HALF
#     # --------------------------------------------------------
#     # image_yuyv is a real YUYV422 buffer - cv2 can convert it
#     # straight to grayscale (the Y / luma channel).

#     gray = cv2.cvtColor(image_yuyv, cv2.COLOR_YUV2GRAY_YUYV)

#     # --------------------------------------------------------
#     # OPTIONAL ROTATION (keep gray + temperature array in sync)
#     # --------------------------------------------------------

#     if ROTATE_90_CLOCKWISE:
#         gray = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
#         temperature_celsius = cv2.rotate(temperature_celsius, cv2.ROTATE_90_CLOCKWISE)

#     time_sec = time.time() - stream_start_time

#     # --------------------------------------------------------
#     # MEDIAPIPE (contrast-boosted copy, for detection only)
#     # --------------------------------------------------------

#     transformed_gray = get_transformed_image(gray)
#     rgb_for_mp = cv2.cvtColor(transformed_gray, cv2.COLOR_GRAY2RGB)
#     results = face_mesh.process(rgb_for_mp)

#     display_frame = gray.copy()

#     forehead_temp = left_cheek_temp = right_cheek_temp = breathing_temp = None
#     forehead_temp_s = left_cheek_temp_s = right_cheek_temp_s = breathing_temp_s = None

#     if results.multi_face_landmarks:

#         face_present = True

#         face_landmarks = results.multi_face_landmarks[0]

#         # ----------------------------------------------------
#         # FOREHEAD
#         # ----------------------------------------------------

#         forehead_points, _ignored_mean, display_frame = get_forhead_poly_coords(
#             display_frame, face_landmarks
#         )

#         forehead_temp = polygon_mean_temperature(temperature_celsius, forehead_points)

#         # ----------------------------------------------------
#         # CHEEKS
#         # ----------------------------------------------------

#         points_left_lst, points_right_lst, display_frame = get_cheeks_coordinates(
#             display_frame, face_landmarks, [], []
#         )

#         left_cheek_temp = polygon_mean_temperature(temperature_celsius, points_left_lst)
#         right_cheek_temp = polygon_mean_temperature(temperature_celsius, points_right_lst)

#         # ----------------------------------------------------
#         # BREATHING BOX
#         # ----------------------------------------------------

#         top_left_cords, bottom_right_cords, display_frame = get_breathing_roi_cords(
#             display_frame, face_landmarks
#         )

#         breathing_temp = box_mean_temperature(
#             temperature_celsius, top_left_cords, bottom_right_cords
#         )

#         # ----------------------------------------------------
#         # SMA
#         # ----------------------------------------------------

#         forehead_sma_win.append(forehead_temp)
#         left_sma_win.append(left_cheek_temp)
#         right_sma_win.append(right_cheek_temp)
#         breathing_sma_win.append(breathing_temp)

#         forehead_temp_s = sum(forehead_sma_win) / len(forehead_sma_win)
#         left_cheek_temp_s = sum(left_sma_win) / len(left_sma_win)
#         right_cheek_temp_s = sum(right_sma_win) / len(right_sma_win)
#         breathing_temp_s = sum(breathing_sma_win) / len(breathing_sma_win)

#         # ----------------------------------------------------
#         # BREATHING TRACKER (raw samples -> wave + BPM)
#         # ----------------------------------------------------

#         if not np.isnan(breathing_temp):
#             breathing_tracker.add_sample(time_sec, breathing_temp)

#     else:

#         # Face lost: clear the SMA windows so old values from before
#         # the gap are not averaged into the first frames after it.
#         if face_present:
#             forehead_sma_win.clear()
#             left_sma_win.clear()
#             right_sma_win.clear()
#             breathing_sma_win.clear()
#             face_present = False

#     # --------------------------------------------------------
#     # STORE (EVERY frame - NaN when there is no face, so the
#     # graph keeps scrolling and the line simply has a gap)
#     # --------------------------------------------------------

#     def _nz(x):
#         return NAN if x is None else x

#     time_data.append(time_sec)

#     forehead_temp_data.append(_nz(forehead_temp))
#     left_cheek_temp_data.append(_nz(left_cheek_temp))
#     right_cheek_temp_data.append(_nz(right_cheek_temp))
#     breathing_temp_data.append(_nz(breathing_temp))

#     forehead_temp_smooth.append(_nz(forehead_temp_s))
#     left_cheek_temp_smooth.append(_nz(left_cheek_temp_s))
#     right_cheek_temp_smooth.append(_nz(right_cheek_temp_s))
#     breathing_temp_smooth.append(_nz(breathing_temp_s))

#     # --------------------------------------------------------
#     # UPDATE LIVE GRAPH  (runs with OR without a face, so the
#     # window stays responsive and keeps scrolling)
#     # --------------------------------------------------------

#     if frame_idx % PLOT_UPDATE_EVERY == 0:

#         breathing_tracker.update(time_sec)

#         window_start = max(0.0, time_sec - LIVE_WINDOW_SEC)
#         window_end = window_start + LIVE_WINDOW_SEC
#         ax.set_xlim(window_start, window_end)

#         # time_data is sorted, so bisect gives the first visible sample
#         lo = bisect_left(time_data, window_start)

#         t_vis = time_data[lo:]

#         line_forehead.set_data(t_vis, forehead_temp_smooth[lo:])
#         line_left.set_data(t_vis, left_cheek_temp_smooth[lo:])
#         line_right.set_data(t_vis, right_cheek_temp_smooth[lo:])

#         visible_vals = np.array(
#             forehead_temp_smooth[lo:]
#             + left_cheek_temp_smooth[lo:]
#             + right_cheek_temp_smooth[lo:],
#             dtype=float,
#         )
#         visible_vals = visible_vals[~np.isnan(visible_vals)]

#         if visible_vals.size:
#             pad = 0.3
#             ax.set_ylim(visible_vals.min() - pad, visible_vals.max() + pad)

#         # ---- breathing wave + BPM ----

#         bx, by, px, py = breathing_tracker.get_plot_data(window_start)

#         line_breath.set_data(bx, by)
#         line_peaks.set_data(px, py)

#         by_arr = np.array(by, dtype=float)
#         by_arr = by_arr[~np.isnan(by_arr)]

#         if by_arr.size:
#             target = max(0.02, 1.25 * float(np.max(np.abs(by_arr))))
#             # grow immediately (nothing gets clipped), shrink slowly (no jumpy axis)
#             if target > breath_ylim_r:
#                 breath_ylim_r = target
#             else:
#                 breath_ylim_r += 0.05 * (target - breath_ylim_r)
#             ax_breath.set_ylim(-breath_ylim_r, breath_ylim_r)

#         if np.isnan(breathing_tracker.bpm):
#             bpm_text.set_text("Breaths/min: --")
#         else:
#             bpm_text.set_text(f"Breaths/min: {breathing_tracker.bpm:.1f}")

#         fig.canvas.draw()
#         fig.canvas.flush_events()
#         plt.pause(0.001)

#     # --------------------------------------------------------
#     # VIDEO OVERLAY
#     # --------------------------------------------------------

#     if SHOW_VIDEO_WINDOW:
#         if forehead_temp_s is not None:
#             cv2.putText(
#                 display_frame,
#                 f"F:{forehead_temp_s:.2f}C L:{left_cheek_temp_s:.2f}C "
#                 f"R:{right_cheek_temp_s:.2f}C Br:{breathing_temp_s:.2f}C",
#                 (10, 25),
#                 cv2.FONT_HERSHEY_SIMPLEX,
#                 0.5,
#                 255,
#                 2,
#             )

#             bpm_label = (
#                 "BPM: --" if np.isnan(breathing_tracker.bpm)
#                 else f"BPM: {breathing_tracker.bpm:.1f}"
#             )
#             cv2.putText(
#                 display_frame, bpm_label, (10, 48),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 2,
#             )
#         else:
#             cv2.putText(
#                 display_frame, "No face detected", (10, 25),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2,
#             )

#     csv_writer.writerow([
#         frame_idx, round(time_sec, 3),
#         forehead_temp, left_cheek_temp, right_cheek_temp, breathing_temp,
#         forehead_temp_s, left_cheek_temp_s, right_cheek_temp_s, breathing_temp_s,
#         None if np.isnan(breathing_tracker.bpm) else round(breathing_tracker.bpm, 2),
#     ])

#     if SHOW_VIDEO_WINDOW:
#         cv2.imshow(window_name, display_frame)

#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             break

#     frame_idx += 1


# # ============================================================
# # CLEANUP
# # ============================================================

# cap.release()
# cv2.destroyAllWindows()
# face_mesh.close()
# csv_file.close()

# print()
# print("=" * 70)
# print("PROCESSING COMPLETE")
# print("Saved per-frame temperature data to:", os.path.abspath(OUTPUT_CSV_PATH))
# print("=" * 70)

# plt.ioff()


# # ============================================================
# # FINAL FULL-SESSION SUMMARY PLOT
# # ============================================================

# if any(not np.isnan(v) for v in forehead_temp_smooth):

#     fig2, (ax2, ax3) = plt.subplots(
#         2, 1, figsize=(10, 7.5), sharex=True,
#         gridspec_kw={"height_ratios": [2, 1]},
#     )

#     ax2.plot(time_data, forehead_temp_smooth, label="Forehead (SMA)", color="red")
#     ax2.plot(time_data, left_cheek_temp_smooth, label="Left Cheek (SMA)", color="green")
#     ax2.plot(time_data, right_cheek_temp_smooth, label="Right Cheek (SMA)", color="blue")
#     ax2.set_ylabel("Temperature (°C)")
#     ax2.set_title("Full Session - Skin Temperature")
#     ax2.legend(loc="upper right")
#     ax2.grid(True, alpha=0.3)

#     # Breathing wave: every continuous segment is re-filtered offline
#     # (best quality), and a BPM is reported for each one.
#     final_segments = breathing_tracker.final_results()

#     all_x, all_y, all_px, all_py = [], [], [], []
#     segment_bpms = []

#     for tg, yg, peaks, bpm in final_segments:
#         all_x.extend(tg.tolist()); all_x.append(NAN)
#         all_y.extend(yg.tolist()); all_y.append(NAN)
#         all_px.extend(tg[peaks].tolist())
#         all_py.extend(yg[peaks].tolist())
#         if not np.isnan(bpm):
#             segment_bpms.append((tg[0], tg[-1], bpm))

#     ax3.plot(all_x, all_y, label="Breathing wave", color="darkorange", linewidth=1.5)
#     ax3.plot(all_px, all_py, "v", color="black", markersize=5, label="Breath peak")
#     ax3.axhline(0, color="gray", linewidth=0.8, alpha=0.5)
#     ax3.set_xlabel("Time (s)")
#     ax3.set_ylabel("Breathing signal (°C)")

#     if segment_bpms:
#         durations = [e - s for s, e, _ in segment_bpms]
#         avg_bpm = float(np.average([b for _, _, b in segment_bpms], weights=durations))
#         ax3.set_title(f"Full Session - Breathing Wave  (average {avg_bpm:.1f} breaths/min)")
#     else:
#         ax3.set_title("Full Session - Breathing Wave")

#     ax3.legend(loc="upper right")
#     ax3.grid(True, alpha=0.3)

#     fig2.tight_layout()

#     print()
#     print("Breathing summary:")
#     if segment_bpms:
#         for i, (s, e, b) in enumerate(segment_bpms, start=1):
#             print(f"  Segment {i}: {s:6.1f}s - {e:6.1f}s  ->  {b:5.1f} breaths/min")
#         print(f"  Time-weighted average: {avg_bpm:.1f} breaths/min")
#     else:
#         print(f"  Not enough continuous face time (need >= {BREATH_MIN_BPM_SEC:.0f} s) to compute BPM.")

#     plt.show()

# else:
#     print("No data was recorded (no face detected in any frame).")

#########################################################################################################################

# This code will be used for Integration to WEB UI for TECH-VERSE launch APP
# Final CODE for YOGA by Akash V.
# This code is fially used for the Web Integration of the TECH-VERSE launching.


# ============================================================
# TOPDON TC001 - LIVE ROI TEMPERATURE GRAPHER (RADIOMETRIC)
# ============================================================
#
# PIPELINE:
#
# 1. Open the TC001 with CAP_PROP_CONVERT_RGB = 0, so OpenCV hands
#    back the RAW byte stream instead of mangling it into BGR.
# 2. Reshape the raw stream into two 256x192 sub-images:
#       raw[0] -> "image" half   (YUYV422 preview, used for display
#                                  and MediaPipe face detection)
#       raw[1] -> "thermal" half (raw radiometric payload - the
#                                  camera's actual per-pixel
#                                  temperature reading)
# 3. Decode raw[1] into a (192, 256) float32 array of real
#    temperatures in Celsius (see decode_temperature_celsius()).
# 4. Run MediaPipe Face Mesh on the "image" half only.
# 5. Get ROI coordinates (forehead polygon, cheek polygons,
#    breathing box) from the utilities module, using the SAME pixel
#    grid as the thermal array (both are 256x192) - so the
#    coordinates line up 1:1, no scaling needed.
# 6. Look up the mean REAL temperature for each ROI directly from
#    the decoded temperature array (never from grayscale pixels).
# 7. Plot + log all 4 ROIs (forehead, left cheek, right cheek,
#    breathing box) vs time, with a simple moving average.
# 8. (NEW) Turn the breathing-box temperature into a smooth,
#    wave-like breathing signal (band-pass filter) and compute
#    Breaths Per Minute (BPM) from it.
#
# ===========================================================================================================================
# ===========================================================================================================================

# Akash V. - 05/10/2026  
# Final code to integrate to Web UI (Using Mobile Themrmla Camera TOPDON TC001) it on the web UI.
# THis code is used to get the ROI temperature and BPM from the thermal camera and display the Forehead and both cheeks 
# mean temperature (In degree Celsius) grphs and the breathing wave and BPM. on the DISPLAY
# used cld version

# ============================================================
# # TOPDON TC001 - LIVE ROI TEMPERATURE GRAPHER (RADIOMETRIC)
# # ============================================================
# #
# # PIPELINE:
# #
# # 1. Open the TC001 with CAP_PROP_CONVERT_RGB = 0, so OpenCV hands
# #    back the RAW byte stream instead of mangling it into BGR.
# # 2. Reshape the raw stream into two 256x192 sub-images:
# #       raw[0] -> "image" half   (YUYV422 preview, used for display
# #                                  and MediaPipe face detection)
# #       raw[1] -> "thermal" half (raw radiometric payload - the
# #                                  camera's actual per-pixel
# #                                  temperature reading)
# # 3. Decode raw[1] into a (192, 256) float32 array of real
# #    temperatures in Celsius (see decode_temperature_celsius()).
# # 4. Run MediaPipe Face Mesh on the "image" half only.
# # 5. Get ROI coordinates (forehead polygon, cheek polygons,
# #    breathing box) from the utilities module, using the SAME pixel
# #    grid as the thermal array (both are 256x192) - so the
# #    coordinates line up 1:1, no scaling needed.
# # 6. Look up the mean REAL temperature for each ROI directly from
# #    the decoded temperature array (never from grayscale pixels).
# # 7. Plot + log all 4 ROIs (forehead, left cheek, right cheek,
# #    breathing box) vs time, with a simple moving average.
# # 8. (NEW) Turn the breathing-box temperature into a smooth,
# #    wave-like breathing signal (band-pass filter) and compute
# #    Breaths Per Minute (BPM) from it.




import csv
import os
import time
from bisect import bisect_left
from collections import deque

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfilt, sosfiltfilt, lfilter, find_peaks

import mediapipe as mp

from utilities import (
    get_transformed_image,
    get_forhead_poly_coords,
    get_cheeks_coordinates,
    get_breathing_roi_cords,
)


# ============================================================
# USER CONFIG
# ============================================================

CAMERA_INDEX = 0

# TC001 sensor resolution (each of the two stacked sub-images)
WIDTH = 256
HEIGHT = 192

# Discard the first few frames while the sensor/AGC settles
WARMUP_FRAMES = 30

# If your feed looks sideways, set this True - it rotates BOTH the
# grayscale image and the temperature array together, so ROI
# coordinates still line up.
ROTATE_90_CLOCKWISE = False

OUTPUT_CSV_PATH = "roi_temperatures_radiometric.csv"

PLOT_UPDATE_EVERY = 3
SHOW_VIDEO_WINDOW = True

# Width of the scrolling live graph. 30 s shows ~6 breaths at
# 12 BPM (15 s only showed ~3, which is hard to read as a wave).
LIVE_WINDOW_SEC = 30.0

SMA_WINDOW = 15

# Face detection on thermal images often flickers (detected / not
# detected / detected ...). Short dropouts shorter than this are simply
# bridged (the line stays continuous). Only when the face has been gone
# LONGER than this does the graph line break and the smoothing restart.
FACE_LOST_GRACE_SEC = 1.0

# Light smoothing only - the real "wave" shaping is now done by the
# band-pass filter below, so this can be small.
BREATHING_SMA_WINDOW = 5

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
# RADIOMETRIC DECODE
# ============================================================
#
# HOW THE TC001 ENCODES TEMPERATURE
# ----------------------------------
# The "thermal" half of the frame (raw[1]) is a (192, 256, 2)
# array of raw bytes - 2 bytes for every pixel, already split into
# a low byte and a high byte:
#
#     low  = thermal_bytes[:, :, 0]
#     high = thermal_bytes[:, :, 1]
#
# Reassembling the two bytes (little-endian: low byte first) gives
# a single 16-bit integer per pixel:
#
#     raw_value = low + (high << 8)
#
# The TC001's sensor (an InfiRay Tiny1-C core) reports temperature
# pre-scaled by a fixed factor of 64 counts per Kelvin. This scale
# factor was reverse-engineered by the open-source thermal camera
# community (e.g. the PyThermalCamera project) and is specific to
# this sensor family - it is not something you calibrate per frame:
#
#     temperature_kelvin  = raw_value / 64.0
#     temperature_celsius = temperature_kelvin - 273.15
#
# This is why NO min/max calibration frame is needed here, unlike
# the earlier grayscale-based version of this script: the sensor
# already reports an absolute, factory-calibrated temperature per
# pixel. We are just decoding it, not estimating it.
#
# Accuracy note: the /64 formula is a well-validated community
# reverse-engineering, not an official spec. Expect it to be good
# for relative comparisons (forehead vs. cheek trends) and roughly
# accurate in absolute terms, but it's not lab-grade calibrated.
#

def decode_temperature_celsius(thermal_bytes):
    """
    thermal_bytes: (H, W, 2) uint8 array - the raw radiometric half
                   of the TC001 frame.

    Returns: (H, W) float32 array of temperature in Celsius.
    """

    low = thermal_bytes[:, :, 0].astype(np.uint16)
    high = thermal_bytes[:, :, 1].astype(np.uint16)

    raw_value = low + (high << 8)

    temperature_kelvin = raw_value.astype(np.float32) / 64.0

    temperature_celsius = temperature_kelvin - 273.15

    return temperature_celsius


# ============================================================
# ROI -> MEAN TEMPERATURE HELPERS
# ============================================================
#
# These read directly from the decoded temperature_celsius array,
# never from a grayscale/pixel-intensity image.
#

def polygon_mean_temperature(temperature_celsius, polygon_points):
    """
    Mean real temperature (°C) inside a polygon ROI
    (used for forehead and cheeks).
    """

    polygon = np.array(polygon_points, dtype=np.int32)

    mask = np.zeros(temperature_celsius.shape, dtype=np.uint8)

    cv2.fillPoly(mask, [polygon], 255)

    values = temperature_celsius[mask == 255]

    if values.size == 0:
        return float("nan")

    return float(np.mean(values))


def box_mean_temperature(temperature_celsius, top_left, bottom_right):
    """
    Mean real temperature (°C) inside a rectangular ROI
    (used for the breathing box).
    """

    h, w = temperature_celsius.shape

    x1, y1 = top_left
    x2, y2 = bottom_right

    x1 = max(0, min(x1, w))
    x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h))
    y2 = max(0, min(y2, h))

    crop = temperature_celsius[y1:y2, x1:x2]

    if crop.size == 0:
        return float("nan")

    return float(np.mean(crop))


# ============================================================
# BREATHING WAVE + BREATHS-PER-MINUTE (BPM)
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
# OPEN CAMERA (RAW MODE)
# ============================================================

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError(f"Could not open camera at index {CAMERA_INDEX}")

# Do NOT let OpenCV auto-convert the raw stream to BGR - we need
# the untouched bytes to decode the thermal half ourselves.
cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)

for _ in range(WARMUP_FRAMES):
    cap.read()

ret, probe_frame = cap.read()

if not ret:
    cap.release()
    raise RuntimeError("Could not read a frame from the TC001.")

print("Raw frame shape:", probe_frame.shape, "dtype:", probe_frame.dtype)


# ============================================================
# MEDIAPIPE SETUP
# ============================================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)


# ============================================================
# LIVE GRAPH SETUP
# ============================================================

plt.ion()

fig, (ax, ax_breath) = plt.subplots(
    2, 1,
    figsize=(9, 7.5),
    sharex=True,
    gridspec_kw={"height_ratios": [2, 1]},
)

NAN = float("nan")

# NOTE: time_data gets ONE entry for EVERY frame (face or no face).
# Frames without a face store NaN, which makes matplotlib leave a
# gap in the line instead of freezing/removing the graph.
time_data = []

forehead_temp_data = []
left_cheek_temp_data = []
right_cheek_temp_data = []
breathing_temp_data = []

forehead_temp_smooth = []
left_cheek_temp_smooth = []
right_cheek_temp_smooth = []
breathing_temp_smooth = []

forehead_sma_win = deque(maxlen=max(1, SMA_WINDOW))
left_sma_win = deque(maxlen=max(1, SMA_WINDOW))
right_sma_win = deque(maxlen=max(1, SMA_WINDOW))
breathing_sma_win = deque(maxlen=max(1, BREATHING_SMA_WINDOW))

(line_forehead,) = ax.plot([], [], label="Forehead", color="red")
(line_left,) = ax.plot([], [], label="Left Cheek", color="green")
(line_right,) = ax.plot([], [], label="Right Cheek", color="blue")

ax.set_ylabel("Temperature (°C)")
ax.set_title(f"Live ROI Temperature vs Time (SMA window = {SMA_WINDOW})")
ax.legend(loc="upper right")
ax.grid(True, alpha=0.3)
ax.set_xlim(0, LIVE_WINDOW_SEC)

(line_breath,) = ax_breath.plot([], [], label="Breathing wave", color="darkorange", linewidth=2)
(line_peaks,) = ax_breath.plot([], [], "v", color="black", markersize=6, label="Breath peak")
ax_breath.axhline(0, color="gray", linewidth=0.8, alpha=0.5)
ax_breath.set_xlabel("Time (s)")
ax_breath.set_ylabel("Breathing signal (°C)")
ax_breath.set_title(
    f"Nose / Breathing-box Wave (detrended, band-pass {BREATH_LOW_HZ * 60:.0f}-{BREATH_HIGH_HZ * 60:.0f} BPM)"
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
# CSV SETUP
# ============================================================

csv_file = open(OUTPUT_CSV_PATH, mode="w", newline="")
csv_writer = csv.writer(csv_file)

csv_writer.writerow([
    "frame_index", "time_sec",
    "forehead_temp_C", "left_cheek_temp_C",
    "right_cheek_temp_C", "breathing_temp_C",
    "forehead_temp_C_sma", "left_cheek_temp_C_sma",
    "right_cheek_temp_C_sma", "breathing_temp_C_sma",
    "breaths_per_minute",
])


# ============================================================
# MAIN LOOP
# ============================================================

frame_idx = 0
stream_start_time = time.time()
face_present = False
last_face_time = None      # last time a face was detected
gap_marked = False        # True once the 'line break' row for a long dropout is written
breath_ylim_r = 0.05      # smoothed half-height of the breathing y-axis

window_name = "TC001 - Real Temperature ROIs (press 'q' to quit)"

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera stopped returning frames - stopping.")
        break

    # --------------------------------------------------------
    # SPLIT RAW FRAME INTO IMAGE HALF + THERMAL HALF
    # --------------------------------------------------------

    try:
        raw = np.reshape(frame[0], (2, HEIGHT, WIDTH, 2))
    except Exception as e:
        print("Reshape failed, skipping frame:", e)
        continue

    image_yuyv = raw[0]      # AGC preview half (YUYV422)
    thermal_bytes = raw[1]   # raw radiometric half

    # --------------------------------------------------------
    # DECODE REAL TEMPERATURE (°C) FOR EVERY PIXEL
    # --------------------------------------------------------

    temperature_celsius = decode_temperature_celsius(thermal_bytes)

    # --------------------------------------------------------
    # GET A VIEWABLE GRAYSCALE IMAGE FROM THE PREVIEW HALF
    # --------------------------------------------------------
    # image_yuyv is a real YUYV422 buffer - cv2 can convert it
    # straight to grayscale (the Y / luma channel).

    gray = cv2.cvtColor(image_yuyv, cv2.COLOR_YUV2GRAY_YUYV)

    # --------------------------------------------------------
    # OPTIONAL ROTATION (keep gray + temperature array in sync)
    # --------------------------------------------------------

    if ROTATE_90_CLOCKWISE:
        gray = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
        temperature_celsius = cv2.rotate(temperature_celsius, cv2.ROTATE_90_CLOCKWISE)

    time_sec = time.time() - stream_start_time

    # --------------------------------------------------------
    # MEDIAPIPE (contrast-boosted copy, for detection only)
    # --------------------------------------------------------

    transformed_gray = get_transformed_image(gray)
    rgb_for_mp = cv2.cvtColor(transformed_gray, cv2.COLOR_GRAY2RGB)
    results = face_mesh.process(rgb_for_mp)

    display_frame = gray.copy()

    forehead_temp = left_cheek_temp = right_cheek_temp = breathing_temp = None
    forehead_temp_s = left_cheek_temp_s = right_cheek_temp_s = breathing_temp_s = None

    if results.multi_face_landmarks:

        face_present = True
        last_face_time = time_sec
        gap_marked = False

        face_landmarks = results.multi_face_landmarks[0]

        # ----------------------------------------------------
        # FOREHEAD
        # ----------------------------------------------------

        forehead_points, _ignored_mean, display_frame = get_forhead_poly_coords(
            display_frame, face_landmarks
        )

        forehead_temp = polygon_mean_temperature(temperature_celsius, forehead_points)

        # ----------------------------------------------------
        # CHEEKS
        # ----------------------------------------------------

        points_left_lst, points_right_lst, display_frame = get_cheeks_coordinates(
            display_frame, face_landmarks, [], []
        )

        left_cheek_temp = polygon_mean_temperature(temperature_celsius, points_left_lst)
        right_cheek_temp = polygon_mean_temperature(temperature_celsius, points_right_lst)

        # ----------------------------------------------------
        # BREATHING BOX
        # ----------------------------------------------------

        top_left_cords, bottom_right_cords, display_frame = get_breathing_roi_cords(
            display_frame, face_landmarks
        )

        breathing_temp = box_mean_temperature(
            temperature_celsius, top_left_cords, bottom_right_cords
        )

        # ----------------------------------------------------
        # SMA
        # ----------------------------------------------------

        forehead_sma_win.append(forehead_temp)
        left_sma_win.append(left_cheek_temp)
        right_sma_win.append(right_cheek_temp)
        breathing_sma_win.append(breathing_temp)

        forehead_temp_s = sum(forehead_sma_win) / len(forehead_sma_win)
        left_cheek_temp_s = sum(left_sma_win) / len(left_sma_win)
        right_cheek_temp_s = sum(right_sma_win) / len(right_sma_win)
        breathing_temp_s = sum(breathing_sma_win) / len(breathing_sma_win)

        # ----------------------------------------------------
        # BREATHING TRACKER (raw samples -> wave + BPM)
        # ----------------------------------------------------

        if not np.isnan(breathing_temp):
            breathing_tracker.add_sample(time_sec, breathing_temp)

    else:

        # Face lost for LONGER than the grace period: clear the SMA
        # windows so old values from before the gap are not averaged
        # into the first frames after it. (Short flickers are ignored.)
        if (
            face_present
            and last_face_time is not None
            and (time_sec - last_face_time) > FACE_LOST_GRACE_SEC
        ):
            forehead_sma_win.clear()
            left_sma_win.clear()
            right_sma_win.clear()
            breathing_sma_win.clear()
            face_present = False

    # --------------------------------------------------------
    # STORE
    # --------------------------------------------------------
    # - Face found this frame        -> store the real values.
    # - Face missing, short dropout  -> store NOTHING (line just bridges
    #                                   across it, like a flicker).
    # - Face missing > grace period  -> store ONE NaN row, which breaks
    #                                   the line. Nothing more is stored
    #                                   until the face is back, but the
    #                                   graph window keeps scrolling
    #                                   (it follows time_sec, not data).
    # --------------------------------------------------------

    def _nz(x):
        return NAN if x is None else x

    face_this_frame = forehead_temp is not None
    store_row = False

    if face_this_frame:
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

        forehead_temp_data.append(_nz(forehead_temp))
        left_cheek_temp_data.append(_nz(left_cheek_temp))
        right_cheek_temp_data.append(_nz(right_cheek_temp))
        breathing_temp_data.append(_nz(breathing_temp))

        forehead_temp_smooth.append(_nz(forehead_temp_s))
        left_cheek_temp_smooth.append(_nz(left_cheek_temp_s))
        right_cheek_temp_smooth.append(_nz(right_cheek_temp_s))
        breathing_temp_smooth.append(_nz(breathing_temp_s))

    # --------------------------------------------------------
    # UPDATE LIVE GRAPH  (runs with OR without a face, so the
    # window stays responsive and keeps scrolling)
    # --------------------------------------------------------

    if frame_idx % PLOT_UPDATE_EVERY == 0:

        breathing_tracker.update(time_sec)

        window_start = max(0.0, time_sec - LIVE_WINDOW_SEC)
        window_end = window_start + LIVE_WINDOW_SEC
        ax.set_xlim(window_start, window_end)

        # time_data is sorted, so bisect gives the first visible sample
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

        # ---- breathing wave + BPM ----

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

        if np.isnan(breathing_tracker.bpm):
            bpm_text.set_text("Breaths/min: --")
        else:
            bpm_text.set_text(f"Breaths/min: {breathing_tracker.bpm:.1f}")

        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.001)

    # --------------------------------------------------------
    # VIDEO OVERLAY
    # --------------------------------------------------------

    if SHOW_VIDEO_WINDOW:
        if forehead_temp_s is not None:
            cv2.putText(
                display_frame,
                f"F:{forehead_temp_s:.2f}C L:{left_cheek_temp_s:.2f}C "
                f"R:{right_cheek_temp_s:.2f}C Br:{breathing_temp_s:.2f}C",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                255,
                2,
            )

            bpm_label = (
                "BPM: --" if np.isnan(breathing_tracker.bpm)
                else f"BPM: {breathing_tracker.bpm:.1f}"
            )
            cv2.putText(
                display_frame, bpm_label, (10, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 2,
            )
        else:
            cv2.putText(
                display_frame, "No face detected", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2,
            )

    csv_writer.writerow([
        frame_idx, round(time_sec, 3),
        forehead_temp, left_cheek_temp, right_cheek_temp, breathing_temp,
        forehead_temp_s, left_cheek_temp_s, right_cheek_temp_s, breathing_temp_s,
        None if np.isnan(breathing_tracker.bpm) else round(breathing_tracker.bpm, 2),
    ])

    if SHOW_VIDEO_WINDOW:
        cv2.imshow(window_name, display_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    frame_idx += 1


# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()
face_mesh.close()
csv_file.close()

print()
print("=" * 70)
print("PROCESSING COMPLETE")
print("Saved per-frame temperature data to:", os.path.abspath(OUTPUT_CSV_PATH))
print("=" * 70)

plt.ioff()


# ============================================================
# FINAL FULL-SESSION SUMMARY PLOT
# ============================================================

if any(not np.isnan(v) for v in forehead_temp_smooth):

    fig2, (ax2, ax3) = plt.subplots(
        2, 1, figsize=(10, 7.5), sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )

    ax2.plot(time_data, forehead_temp_smooth, label="Forehead (SMA)", color="red")
    ax2.plot(time_data, left_cheek_temp_smooth, label="Left Cheek (SMA)", color="green")
    ax2.plot(time_data, right_cheek_temp_smooth, label="Right Cheek (SMA)", color="blue")
    ax2.set_ylabel("Temperature (°C)")
    ax2.set_title("Full Session - Skin Temperature")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    # Breathing wave: every continuous segment is re-filtered offline
    # (best quality), and a BPM is reported for each one.
    final_segments = breathing_tracker.final_results()

    all_x, all_y, all_px, all_py = [], [], [], []
    segment_bpms = []

    for tg, yg, peaks, bpm in final_segments:
        all_x.extend(tg.tolist()); all_x.append(NAN)
        all_y.extend(yg.tolist()); all_y.append(NAN)
        all_px.extend(tg[peaks].tolist())
        all_py.extend(yg[peaks].tolist())
        if not np.isnan(bpm):
            segment_bpms.append((tg[0], tg[-1], bpm))

    ax3.plot(all_x, all_y, label="Breathing wave", color="darkorange", linewidth=1.5)
    ax3.plot(all_px, all_py, "v", color="black", markersize=5, label="Breath peak")
    ax3.axhline(0, color="gray", linewidth=0.8, alpha=0.5)
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Breathing signal (°C)")

    if segment_bpms:
        durations = [e - s for s, e, _ in segment_bpms]
        avg_bpm = float(np.average([b for _, _, b in segment_bpms], weights=durations))
        ax3.set_title(f"Full Session - Breathing Wave  (average {avg_bpm:.1f} breaths/min)")
    else:
        ax3.set_title("Full Session - Breathing Wave")

    ax3.legend(loc="upper right")
    ax3.grid(True, alpha=0.3)

    fig2.tight_layout()

    print()
    print("Breathing summary:")
    if segment_bpms:
        for i, (s, e, b) in enumerate(segment_bpms, start=1):
            print(f"  Segment {i}: {s:6.1f}s - {e:6.1f}s  ->  {b:5.1f} breaths/min")
        print(f"  Time-weighted average: {avg_bpm:.1f} breaths/min")
    else:
        print(f"  Not enough continuous face time (need >= {BREATH_MIN_BPM_SEC:.0f} s) to compute BPM.")

    plt.show()

else:
    print("No data was recorded (no face detected in any frame).")
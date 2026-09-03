# """
# Live Thermal ROI Temperature Grapher
# =====================================
# Reads a thermal video, tracks the face using MediaPipe FaceMesh, extracts the
# Forehead / Left Cheek / Right Cheek ROIs and the Nose/Breathing-box ROI
# (using utilities.py), converts each ROI's mean pixel intensity into a
# temperature (deg C) using a linear pixel->temperature calibration, and plots:
#   1) Forehead / Left Cheek / Right Cheek temperature vs time
#   2) Breathing-box temperature vs time (shows the inhale/exhale waveform)
# live while the video plays. A Simple Moving Average smooths both plots.

# Requires: opencv-python, mediapipe, numpy, matplotlib
#     pip install opencv-python mediapipe numpy matplotlib

# Make sure utilities.py is in the same folder as this script (or on PYTHONPATH).
# """

# import csv
# import os
# import bisect
# from collections import deque

# import cv2
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.widgets import Slider

# import mediapipe as mp

# from utilities import get_forhead_poly_coords, get_cheeks_coordinates, get_breathing_roi_cords

# # ============================================================
# # USER CONFIG
# # ============================================================
# video_path = r"D:\2026-08-20_Thermal_Meditation\TopInfrared\7.mp4"

# MIN_TEMPERATURE_C = 27.4
# MAX_TEMPERATURE_C = 35.2

# OUTPUT_CSV_PATH = "roi_temperatures.csv"

# # ---- Speed knobs ----
# # Width (px) the frame is downscaled to before feeding MediaPipe. Landmarks
# # come back normalized (0-1), so ROI extraction on the full-res frame is
# # unaffected -- this only speeds up detection, it doesn't lose ROI precision.
# PROCESS_MAX_WIDTH = 480

# # Redraw the live graph every N frames instead of every single frame.
# # Data for every frame is still recorded/saved; only the on-screen graph
# # update rate is throttled.
# PLOT_UPDATE_EVERY = 3

# # Set to False to skip the OpenCV video window entirely (fastest option --
# # no per-frame drawing/imshow overhead, only the CSV + graphs are produced).
# SHOW_VIDEO_WINDOW = True

# # Width (seconds) of the auto-scrolling live graph window. The x-axis stays
# # this wide and slides forward as new data comes in, instead of stretching
# # to show the whole video.
# LIVE_WINDOW_SEC = 15.0

# # ---- Smoothing ----
# # Simple Moving Average window, in NUMBER OF SAMPLES (i.e. frames where a
# # face was detected -- not seconds). Larger = smoother but more lag behind
# # the true signal. Set to 1 to disable smoothing.
# SMA_WINDOW = 15

# # Separate (usually smaller) SMA window for the breathing waveform.
# # Breathing cycles are fast (~0.2-0.35 Hz, i.e. a full breath every
# # 3-5 seconds) -- using the same heavy SMA_WINDOW as the skin-temperature
# # graphs can smear/flatten the waveform. Keep this small enough to still
# # see clear peaks and troughs per breath.
# BREATHING_SMA_WINDOW = 20

# # In the end-of-video history browser, also draw the faint raw (unsmoothed)
# # line behind the smoothed one, for reference. Set False to show only the
# # smoothed line.
# SHOW_RAW_IN_HISTORY = True

# # ============================================================
# # STEP 1: CALIBRATE PIXEL -> TEMPERATURE FROM FIRST FRAME
# # ============================================================
# cap = cv2.VideoCapture(video_path)
# if not cap.isOpened():
#     raise RuntimeError(f"Could not open video: {video_path}")

# ret, first_frame = cap.read()
# if not ret:
#     raise RuntimeError("Could not read first frame.")

# first_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
# MIN_PIXEL = int(np.min(first_gray))
# MAX_PIXEL = int(np.max(first_gray))

# print("First frame pixel range:")
# print("Minimum pixel intensity:", MIN_PIXEL)
# print("Maximum pixel intensity:", MAX_PIXEL)

# # Reset back to the start of the video so we don't lose frame 0 during the main loop
# cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

# FPS = cap.get(cv2.CAP_PROP_FPS)
# if not FPS or FPS <= 0:
#     FPS = 30.0
#     print("Warning: could not read FPS from video, defaulting to 30.0")


# def pixel_to_temperature(pixel_intensity):
#     """Linearly maps a pixel intensity to a temperature in degrees Celsius,
#     using the calibration derived from the first frame."""
#     return (
#         MIN_TEMPERATURE_C
#         + (pixel_intensity - MIN_PIXEL)
#         * (MAX_TEMPERATURE_C - MIN_TEMPERATURE_C)
#         / (MAX_PIXEL - MIN_PIXEL)
#     )


# # ============================================================
# # STEP 2: HELPER TO GET MEAN PIXEL VALUE OF A POLYGON ROI
# # (utilities.py's get_cheeks_coordinates only returns polygon points,
# #  not a mean, so this fills that gap the same way get_forhead_poly_coords
# #  does internally: mask + cv2.mean)
# # ============================================================
# def polygon_mean_pixel(gray_img, points_list):
#     polygon = np.array(points_list, dtype=np.int32)
#     mask = np.zeros(gray_img.shape, dtype=np.uint8)
#     cv2.fillPoly(mask, [polygon], 255)
#     mean_val = cv2.mean(gray_img, mask=mask)[0]
#     return mean_val


# # ============================================================
# # STEP 3: MEDIAPIPE FACE MESH SETUP
# # ============================================================
# mp_face_mesh = mp.solutions.face_mesh
# face_mesh = mp_face_mesh.FaceMesh(
#     static_image_mode=False,
#     max_num_faces=1,
#     # refine_landmarks adds iris tracking (468->478 points) which is extra
#     # compute we don't need -- forehead/cheek/eye/nose indices used here are
#     # all in the base 468-point set, so turning this off is a free speed win.
#     refine_landmarks=False,
#     min_detection_confidence=0.5,
#     min_tracking_confidence=0.5,
# )

# # ============================================================
# # STEP 4: LIVE PLOT SETUP (two synced subplots: temperature + breathing)
# # ============================================================
# plt.ion()
# fig, (ax, ax_breath) = plt.subplots(
#     2, 1, figsize=(9, 7.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
# )

# # Raw (unsmoothed) values -- kept for the CSV and for the optional faint
# # reference line in the history browser.
# time_data = []
# forehead_temp_data = []
# left_cheek_temp_data = []
# right_cheek_temp_data = []
# breathing_temp_data = []

# # Smoothed (SMA) values -- what actually gets plotted live.
# forehead_temp_smooth = []
# left_cheek_temp_smooth = []
# right_cheek_temp_smooth = []
# breathing_temp_smooth = []

# # Rolling windows used to update the SMA in O(window)-per-sample instead of
# # recomputing the average over all history every frame.
# forehead_sma_win = deque(maxlen=max(1, SMA_WINDOW))
# left_sma_win = deque(maxlen=max(1, SMA_WINDOW))
# right_sma_win = deque(maxlen=max(1, SMA_WINDOW))
# breathing_sma_win = deque(maxlen=max(1, BREATHING_SMA_WINDOW))

# (line_forehead,) = ax.plot([], [], label="Forehead (SMA)", color="red")
# (line_left,) = ax.plot([], [], label="Left Cheek (SMA)", color="green")
# (line_right,) = ax.plot([], [], label="Right Cheek (SMA)", color="blue")

# ax.set_ylabel("Temperature (deg C)")
# ax.set_title(f"Live ROI Temperature vs Time (SMA window = {SMA_WINDOW})")
# ax.legend(loc="upper right")
# ax.grid(True, alpha=0.3)
# ax.set_xlim(0, LIVE_WINDOW_SEC)
# ax.set_ylim(MIN_TEMPERATURE_C, MAX_TEMPERATURE_C)

# (line_breath,) = ax_breath.plot([], [], label="Breathing box (SMA)", color="darkorange")
# ax_breath.set_xlabel("Time (s)")
# ax_breath.set_ylabel("Temp (deg C)")
# ax_breath.set_title(f"Nose / Breathing-box Waveform (SMA window = {BREATHING_SMA_WINDOW})")
# ax_breath.legend(loc="upper right")
# ax_breath.grid(True, alpha=0.3)
# ax_breath.set_ylim(MIN_TEMPERATURE_C, MAX_TEMPERATURE_C)

# fig.tight_layout()
# fig.canvas.draw()

# # ============================================================
# # STEP 5: CSV SETUP
# # ============================================================
# csv_file = open(OUTPUT_CSV_PATH, mode="w", newline="")
# csv_writer = csv.writer(csv_file)
# csv_writer.writerow(
#     [
#         "frame_index", "time_sec",
#         "forehead_temp_C", "left_cheek_temp_C", "right_cheek_temp_C", "breathing_temp_C",
#         "forehead_temp_C_sma", "left_cheek_temp_C_sma", "right_cheek_temp_C_sma", "breathing_temp_C_sma",
#     ]
# )

# # ============================================================
# # STEP 6: MAIN LOOP
# # ============================================================
# frame_idx = 0
# window_name = "Thermal ROI (press 'q' to quit)"

# while True:
#     ret, frame_bgr = cap.read()
#     if not ret:
#         break

#     gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

#     # ------------------------------------------------------------
#     # ROTATE FRAME CLOCKWISE 90 DEGREES
#     # ------------------------------------------------------------
#     gray = cv2.rotate(
#         gray,
#         cv2.ROTATE_90_CLOCKWISE
#     )

#     time_sec = frame_idx / FPS

#     # Downscale just for MediaPipe detection -- landmarks come back
#     # normalized (0-1), so extraction below still uses full-res coordinates.
#     h0, w0 = gray.shape
#     if w0 > PROCESS_MAX_WIDTH:
#         scale = PROCESS_MAX_WIDTH / w0
#         small_gray = cv2.resize(
#             gray, (PROCESS_MAX_WIDTH, int(h0 * scale)), interpolation=cv2.INTER_AREA
#         )
#     else:
#         small_gray = gray

#     rgb_for_mp = cv2.cvtColor(small_gray, cv2.COLOR_GRAY2RGB)
#     results = face_mesh.process(rgb_for_mp)

#     display_frame = gray.copy()

#     forehead_temp = None
#     left_cheek_temp = None
#     right_cheek_temp = None
#     breathing_temp = None
#     forehead_temp_s = None
#     left_cheek_temp_s = None
#     right_cheek_temp_s = None
#     breathing_temp_s = None

#     if results.multi_face_landmarks:
#         face_landmarks = results.multi_face_landmarks[0]

#         # ---- Forehead ROI ----
#         _, forehead_mean_pixel, display_frame = get_forhead_poly_coords(
#             display_frame, face_landmarks
#         )
#         forehead_temp = pixel_to_temperature(forehead_mean_pixel)

#         # ---- Cheek ROIs (fresh lists every frame!) ----
#         points_left_lst, points_right_lst, display_frame = get_cheeks_coordinates(
#             display_frame, face_landmarks, [], []
#         )
#         left_cheek_mean_pixel = polygon_mean_pixel(display_frame, points_left_lst)
#         right_cheek_mean_pixel = polygon_mean_pixel(display_frame, points_right_lst)

#         left_cheek_temp = pixel_to_temperature(left_cheek_mean_pixel)
#         right_cheek_temp = pixel_to_temperature(right_cheek_mean_pixel)

#         # ---- Breathing-box ROI (nose / upper lip) ----
#         # get_breathing_roi_cords() computes a mean internally but doesn't
#         # return it, so we crop it ourselves -- from the RAW `gray` frame
#         # (before any forehead/cheek annotations were drawn), using the
#         # coordinates it hands back, to keep the reading uncontaminated.
#         top_left_cords, bottom_right_cords, display_frame = get_breathing_roi_cords(
#             display_frame, face_landmarks
#         )
#         left_margin, top_margin = top_left_cords
#         right_margin, bottom_margin = bottom_right_cords
#         nose_crop = gray[top_margin:bottom_margin, left_margin:right_margin]

#         if nose_crop.size > 0:
#             breathing_mean_pixel = float(np.mean(nose_crop))
#             breathing_temp = pixel_to_temperature(breathing_mean_pixel)
#             breathing_sma_win.append(breathing_temp)
#             breathing_temp_s = sum(breathing_sma_win) / len(breathing_sma_win)
#         else:
#             breathing_temp = float("nan")
#             breathing_temp_s = breathing_temp_smooth[-1] if breathing_temp_smooth else float("nan")

#         # ---- Update SMA for the three skin-temperature ROIs ----
#         forehead_sma_win.append(forehead_temp)
#         left_sma_win.append(left_cheek_temp)
#         right_sma_win.append(right_cheek_temp)

#         forehead_temp_s = sum(forehead_sma_win) / len(forehead_sma_win)
#         left_cheek_temp_s = sum(left_sma_win) / len(left_sma_win)
#         right_cheek_temp_s = sum(right_sma_win) / len(right_sma_win)

#         # ---- Record raw + smoothed ----
#         time_data.append(time_sec)
#         forehead_temp_data.append(forehead_temp)
#         left_cheek_temp_data.append(left_cheek_temp)
#         right_cheek_temp_data.append(right_cheek_temp)
#         breathing_temp_data.append(breathing_temp)

#         forehead_temp_smooth.append(forehead_temp_s)
#         left_cheek_temp_smooth.append(left_cheek_temp_s)
#         right_cheek_temp_smooth.append(right_cheek_temp_s)
#         breathing_temp_smooth.append(breathing_temp_s)

#         # ---- Plot the SMOOTHED series live ----
#         line_forehead.set_data(time_data, forehead_temp_smooth)
#         line_left.set_data(time_data, left_cheek_temp_smooth)
#         line_right.set_data(time_data, right_cheek_temp_smooth)
#         line_breath.set_data(time_data, breathing_temp_smooth)

#         # Only touch the GUI every PLOT_UPDATE_EVERY frames -- redraws are
#         # the slow part, and a sliding window needs a full redraw anyway
#         # (its x-axis moves every update, so blitting a static background
#         # doesn't apply here).
#         if frame_idx % PLOT_UPDATE_EVERY == 0:
#             # ---- Auto-scrolling window: fixed width, slides forward ----
#             # (ax_breath shares its x-axis with ax, so setting it here
#             # keeps both subplots in sync automatically.)
#             window_start = max(0.0, time_sec - LIVE_WINDOW_SEC)
#             window_end = window_start + LIVE_WINDOW_SEC
#             ax.set_xlim(window_start, window_end)

#             lo = bisect.bisect_left(time_data, window_start)

#             visible_vals = (
#                 forehead_temp_smooth[lo:] + left_cheek_temp_smooth[lo:] + right_cheek_temp_smooth[lo:]
#             )
#             if visible_vals:
#                 pad = 0.3
#                 ax.set_ylim(min(visible_vals) - pad, max(visible_vals) + pad)

#             visible_breath = [v for v in breathing_temp_smooth[lo:] if not np.isnan(v)]
#             if visible_breath:
#                 pad_b = 0.15
#                 ax_breath.set_ylim(min(visible_breath) - pad_b, max(visible_breath) + pad_b)

#             fig.canvas.draw()
#             fig.canvas.flush_events()
#             plt.pause(0.001)

#         if SHOW_VIDEO_WINDOW:
#             cv2.putText(
#                 display_frame,
#                 f"F:{forehead_temp_s:.2f}C L:{left_cheek_temp_s:.2f}C R:{right_cheek_temp_s:.2f}C Br:{breathing_temp_s:.2f}C",
#                 (10, 25),
#                 cv2.FONT_HERSHEY_SIMPLEX,
#                 0.5,
#                 255,
#                 2,
#             )
#     elif SHOW_VIDEO_WINDOW:
#         cv2.putText(
#             display_frame,
#             "No face detected",
#             (10, 25),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.7,
#             255,
#             2,
#         )

#     csv_writer.writerow([
#         frame_idx, round(time_sec, 3),
#         forehead_temp, left_cheek_temp, right_cheek_temp, breathing_temp,
#         forehead_temp_s, left_cheek_temp_s, right_cheek_temp_s, breathing_temp_s,
#     ])

#     if SHOW_VIDEO_WINDOW:
#         cv2.imshow(window_name, display_frame)
#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             break

#     frame_idx += 1

# # ============================================================
# # STEP 7: CLEANUP
# # ============================================================
# cap.release()
# cv2.destroyAllWindows()
# face_mesh.close()
# csv_file.close()

# print(f"Saved per-frame temperature data to: {os.path.abspath(OUTPUT_CSV_PATH)}")

# plt.ioff()
# plt.close(fig)  # close the live strip-chart, replace it with the browsable one


# # ============================================================
# # STEP 8: SCROLLABLE HISTORY BROWSER (shown after the video ends)
# # ============================================================
# def show_history_browser(
#     time_data,
#     forehead_raw, left_raw, right_raw, breathing_raw,
#     forehead_smooth, left_smooth, right_smooth, breathing_smooth,
# ):
#     if not time_data:
#         print("No data was recorded (no face detected in any frame) -- nothing to browse.")
#         return

#     t_min, t_max = time_data[0], time_data[-1]
#     total_duration = max(t_max - t_min, 0.001)
#     default_window = min(15.0, total_duration)

#     fig2, (ax2, ax3) = plt.subplots(
#         2, 1, figsize=(10, 7.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
#     )
#     plt.subplots_adjust(bottom=0.22)

#     if SHOW_RAW_IN_HISTORY:
#         ax2.plot(time_data, forehead_raw, color="red", alpha=0.25, linewidth=1)
#         ax2.plot(time_data, left_raw, color="green", alpha=0.25, linewidth=1)
#         ax2.plot(time_data, right_raw, color="blue", alpha=0.25, linewidth=1)
#         ax3.plot(time_data, breathing_raw, color="darkorange", alpha=0.25, linewidth=1)

#     ax2.plot(time_data, forehead_smooth, label="Forehead (SMA)", color="red")
#     ax2.plot(time_data, left_smooth, label="Left Cheek (SMA)", color="green")
#     ax2.plot(time_data, right_smooth, label="Right Cheek (SMA)", color="blue")
#     ax2.set_ylabel("Temperature (deg C)")
#     ax2.set_title("Full Recording -- drag sliders or scroll the mouse wheel to browse")
#     ax2.legend(loc="upper right")
#     ax2.grid(True, alpha=0.3)

#     ax3.plot(time_data, breathing_smooth, label="Breathing box (SMA)", color="darkorange")
#     ax3.set_xlabel("Time (s)")
#     ax3.set_ylabel("Temp (deg C)")
#     ax3.set_title("Breathing Waveform")
#     ax3.legend(loc="upper right")
#     ax3.grid(True, alpha=0.3)

#     ax2.set_xlim(t_min, t_min + default_window)

#     # ---- Slider: window duration (how much time is visible at once) ----
#     ax_window = plt.axes([0.15, 0.09, 0.7, 0.03])
#     window_slider = Slider(
#         ax_window, "Window (s)", 0.5, total_duration,
#         valinit=default_window,
#     )

#     # ---- Slider: scroll position (which part of the timeline is visible) ----
#     ax_scroll = plt.axes([0.15, 0.04, 0.7, 0.03])
#     scroll_slider = Slider(
#         ax_scroll, "Scroll", t_min, max(t_min, t_max - default_window),
#         valinit=t_min,
#     )

#     def update(_event=None):
#         window = window_slider.val
#         max_start = max(t_min, t_max - window)
#         # keep scroll slider's range in sync with the current window size
#         scroll_slider.ax.set_xlim(t_min, max_start if max_start > t_min else t_min + 0.001)
#         start = min(scroll_slider.val, max_start)
#         start = max(start, t_min)
#         ax2.set_xlim(start, start + window)  # ax3 follows via sharex
#         fig2.canvas.draw_idle()

#     window_slider.on_changed(update)
#     scroll_slider.on_changed(update)

#     # ---- Mouse wheel also scrolls forward/backward through history ----
#     def on_scroll(event):
#         window = window_slider.val
#         step = window * 0.1
#         direction = 1 if event.button == "up" else -1
#         new_start = scroll_slider.val + direction * step
#         new_start = max(t_min, min(new_start, max(t_min, t_max - window)))
#         scroll_slider.set_val(new_start)

#     fig2.canvas.mpl_connect("scroll_event", on_scroll)

#     plt.show()


# show_history_browser(
#     time_data,
#     forehead_temp_data, left_cheek_temp_data, right_cheek_temp_data, breathing_temp_data,
#     forehead_temp_smooth, left_cheek_temp_smooth, right_cheek_temp_smooth, breathing_temp_smooth,
# )
#########################################################################################



# Final YOGA code
# Using TEMPERATURE in Degree Celcius in place of Pixel Intensity, added Breathing pattern

"""
Live Thermal ROI Temperature Grapher

============================================================

PIPELINE:

1. Read thermal Iron-coded video.
2. Rotate every frame 90 degrees clockwise.
3. Convert rotated frame to ORIGINAL grayscale.
4. Create a TRANSFORMED grayscale image from the original grayscale.
5. Use ONLY the transformed image for MediaPipe face/landmark detection.
6. Apply MediaPipe landmark coordinates to the ORIGINAL grayscale frame.
7. Extract:
       - Forehead
       - Left Cheek
       - Right Cheek
       - Nose / Breathing box
8. Calculate ROI mean pixel intensity from ORIGINAL grayscale only.
9. Convert mean pixel intensity -> temperature using linear calibration.
10. Plot temperature vs time.
11. Save raw and SMA temperature values to CSV.

IMPORTANT:

TRANSFORMED IMAGE:
    Used ONLY for MediaPipe detection.

ORIGINAL GRAYSCALE:
    Used ONLY for:
        - ROI pixel measurement
        - Pixel -> temperature conversion
        - Temperature graphs
        - CSV data

The transformed image must NEVER be used for temperature measurement.
"""


# ============================================================
# IMPORTS
# ============================================================

import csv
import os
import bisect
from collections import deque

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

import mediapipe as mp

from utilities import (
    get_transformed_image,
    get_forhead_poly_coords,
    get_cheeks_coordinates,
    get_breathing_roi_cords
)


# ============================================================
# USER CONFIG
# ============================================================

video_path = r"D:\2026-08-20_Thermal_Meditation\TopInfrared\7.mp4"


# ------------------------------------------------------------
# TEMPERATURE CALIBRATION
# ------------------------------------------------------------
#
# These are the temperatures corresponding to the MIN and MAX
# pixel intensities found automatically from the FIRST FRAME.
#
# Example:
#
# First frame:
#     minimum pixel = 10
#     maximum pixel = 250
#
# You define:
#     pixel 10  -> 27.4 °C
#     pixel 250 -> 35.2 °C
#

MIN_TEMPERATURE_C = 27.4
MAX_TEMPERATURE_C = 35.2


# ------------------------------------------------------------
# CSV OUTPUT
# ------------------------------------------------------------

OUTPUT_CSV_PATH = "roi_temperatures.csv"


# ------------------------------------------------------------
# LIVE GRAPH SETTINGS
# ------------------------------------------------------------

PLOT_UPDATE_EVERY = 3
SHOW_VIDEO_WINDOW = True
LIVE_WINDOW_SEC = 15.0

# ------------------------------------------------------------
# SMA SETTINGS
# ------------------------------------------------------------

SMA_WINDOW = 15
BREATHING_SMA_WINDOW = 15


# ------------------------------------------------------------
# HISTORY GRAPH
# ------------------------------------------------------------

SHOW_RAW_IN_HISTORY = True


# ============================================================
# STEP 1
# OPEN VIDEO
# ============================================================

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError(
        f"Could not open video:\n{video_path}"
    )


# ============================================================
# STEP 2
# READ FIRST FRAME FOR CALIBRATION
# ============================================================

ret, first_frame = cap.read()

if not ret:
    cap.release()

    raise RuntimeError(
        "Could not read first frame."
    )


# ============================================================
# STEP 3
# ROTATE FIRST FRAME 90° CLOCKWISE
# ============================================================

first_frame = cv2.rotate(
    first_frame,
    cv2.ROTATE_90_CLOCKWISE
)


# ============================================================
# STEP 4
# CONVERT FIRST FRAME TO ORIGINAL GRAYSCALE
# ============================================================
#
# IMPORTANT:
#
# This is the ORIGINAL grayscale image.
#
# It is NOT contrast enhanced.
# It is NOT CLAHE processed.
# It is NOT gamma corrected.
# It is NOT sharpened.
#
# This is the image from which the calibration pixel values
# are obtained.
#

first_gray = cv2.cvtColor(
    first_frame,
    cv2.COLOR_BGR2GRAY
)


# ============================================================
# STEP 5
# FIND MIN/MAX PIXEL INTENSITY FROM FIRST FRAME
# ============================================================

MIN_PIXEL = int(
    np.min(first_gray)
)

MAX_PIXEL = int(
    np.max(first_gray)
)


print()
print("=" * 70)
print("PIXEL -> TEMPERATURE CALIBRATION")
print("=" * 70)

print(
    f"First-frame minimum pixel intensity : {MIN_PIXEL}"
)

print(
    f"First-frame maximum pixel intensity : {MAX_PIXEL}"
)

print(
    f"Minimum temperature                 : {MIN_TEMPERATURE_C:.2f} °C"
)

print(
    f"Maximum temperature                 : {MAX_TEMPERATURE_C:.2f} °C"
)

print("=" * 70)


# ============================================================
# SAFETY CHECK
# ============================================================

if MIN_PIXEL == MAX_PIXEL:

    cap.release()

    raise ValueError(
        "Minimum and maximum pixel intensity are identical. "
        "Cannot create a linear pixel-to-temperature mapping."
    )


if MIN_TEMPERATURE_C >= MAX_TEMPERATURE_C:

    cap.release()

    raise ValueError(
        "MIN_TEMPERATURE_C must be smaller than "
        "MAX_TEMPERATURE_C."
    )


# ============================================================
# RESET VIDEO TO FRAME 0
# ============================================================

cap.set(
    cv2.CAP_PROP_POS_FRAMES,
    0
)


# ============================================================
# FPS
# ============================================================

FPS = cap.get(
    cv2.CAP_PROP_FPS
)

if not FPS or FPS <= 0:

    FPS = 30.0

    print(
        "Warning: could not read FPS. "
        "Defaulting to 30 FPS."
    )


# ============================================================
# PIXEL -> TEMPERATURE FUNCTION
# ============================================================

def pixel_to_temperature(pixel_intensity):
    """
    Convert grayscale pixel intensity to temperature (°C).

    Linear calibration:

        MIN_PIXEL
              |
              v
        MIN_TEMPERATURE_C


        MAX_PIXEL
              |
              v
        MAX_TEMPERATURE_C

    The pixel intensity can be an integer or a floating-point
    ROI mean value.
    """

    temperature = (
        MIN_TEMPERATURE_C
        +
        (
            (pixel_intensity - MIN_PIXEL)
            *
            (MAX_TEMPERATURE_C - MIN_TEMPERATURE_C)
            /
            (MAX_PIXEL - MIN_PIXEL)
        )
    )

    return float(temperature)


# ============================================================
# PRINT CALIBRATION EXAMPLES
# ============================================================

print()
print("Calibration examples:")

print(
    f"Pixel {MIN_PIXEL} "
    f"-> {pixel_to_temperature(MIN_PIXEL):.3f} °C"
)

middle_pixel = (
    MIN_PIXEL + MAX_PIXEL
) / 2

print(
    f"Pixel {middle_pixel:.1f} "
    f"-> {pixel_to_temperature(middle_pixel):.3f} °C"
)

print(
    f"Pixel {MAX_PIXEL} "
    f"-> {pixel_to_temperature(MAX_PIXEL):.3f} °C"
)

print()


# ============================================================
# STEP 6
# POLYGON MEAN PIXEL FUNCTION
# ============================================================

def polygon_mean_pixel(
    gray_img,
    points_list
):
    """
    Calculate mean pixel intensity inside a polygon.

    IMPORTANT:

    gray_img must be the ORIGINAL grayscale image.

    No annotation should have been drawn onto gray_img.
    """

    polygon = np.array(
        points_list,
        dtype=np.int32
    )

    mask = np.zeros(
        gray_img.shape,
        dtype=np.uint8
    )

    cv2.fillPoly(
        mask,
        [polygon],
        255
    )

    mean_val = cv2.mean(
        gray_img,
        mask=mask
    )[0]

    return float(mean_val)


# ============================================================
# STEP 7
# MEDIAPIPE SETUP
# ============================================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)


# ============================================================
# STEP 8
# LIVE GRAPH SETUP
# ============================================================

plt.ion()

fig, (
    ax,
    ax_breath
) = plt.subplots(
    2,
    1,
    figsize=(9, 7.5),
    sharex=True,
    gridspec_kw={
        "height_ratios": [2, 1]
    }
)


# ============================================================
# DATA ARRAYS
# ============================================================

time_data = []

forehead_temp_data = []

left_cheek_temp_data = []

right_cheek_temp_data = []

breathing_temp_data = []


# ============================================================
# SMA ARRAYS
# ============================================================

forehead_temp_smooth = []

left_cheek_temp_smooth = []

right_cheek_temp_smooth = []

breathing_temp_smooth = []


# ============================================================
# SMA WINDOWS
# ============================================================

forehead_sma_win = deque(
    maxlen=max(
        1,
        SMA_WINDOW
    )
)

left_sma_win = deque(
    maxlen=max(
        1,
        SMA_WINDOW
    )
)

right_sma_win = deque(
    maxlen=max(
        1,
        SMA_WINDOW
    )
)

breathing_sma_win = deque(
    maxlen=max(
        1,
        BREATHING_SMA_WINDOW
    )
)


# ============================================================
# GRAPH LINES
# ============================================================

(
    line_forehead,
) = ax.plot(
    [],
    [],
    label="Forehead",
    color="red"
)

(
    line_left,
) = ax.plot(
    [],
    [],
    label="Left Cheek",
    color="green"
)

(
    line_right,
) = ax.plot(
    [],
    [],
    label="Right Cheek",
    color="blue"
)


ax.set_ylabel(
    "Temperature (°C)"
)

ax.set_title(
    f"Live ROI Temperature vs Time "
    f"(SMA window = {SMA_WINDOW})"
)

ax.legend(
    loc="upper right"
)

ax.grid(
    True,
    alpha=0.3
)

ax.set_xlim(
    0,
    LIVE_WINDOW_SEC
)


# ============================================================
# BREATHING GRAPH
# ============================================================

(
    line_breath,
) = ax_breath.plot(
    [],
    [],
    label="Breathing box",
    color="darkorange"
)

ax_breath.set_xlabel(
    "Time (s)"
)

ax_breath.set_ylabel(
    "Temperature (°C)"
)

ax_breath.set_title(
    f"Nose / Breathing-box Waveform "
    f"(SMA window = {BREATHING_SMA_WINDOW})"
)

ax_breath.legend(
    loc="upper right"
)

ax_breath.grid(
    True,
    alpha=0.3
)


fig.tight_layout()

fig.canvas.draw()


# ============================================================
# STEP 9
# CSV SETUP
# ============================================================

csv_file = open(
    OUTPUT_CSV_PATH,
    mode="w",
    newline=""
)

csv_writer = csv.writer(
    csv_file
)


csv_writer.writerow([
    "frame_index",
    "time_sec",

    "forehead_temp_C",
    "left_cheek_temp_C",
    "right_cheek_temp_C",
    "breathing_temp_C",

    "forehead_temp_C_sma",
    "left_cheek_temp_C_sma",
    "right_cheek_temp_C_sma",
    "breathing_temp_C_sma",
])


# ============================================================
# STEP 10
# MAIN LOOP
# ============================================================

frame_idx = 0

window_name = (
    "Thermal ROI - Rotated 90 CW "
    "(press 'q' to quit)"
)


while True:

    # ========================================================
    # READ FRAME
    # ========================================================

    ret, frame_bgr = cap.read()

    if not ret:
        break


    # ========================================================
    # ROTATE ORIGINAL VIDEO FRAME
    # ========================================================

    frame_bgr = cv2.rotate(
        frame_bgr,
        cv2.ROTATE_90_CLOCKWISE
    )


    # ========================================================
    # ORIGINAL GRAYSCALE
    # ========================================================
    #
    # THIS IMAGE IS NEVER TRANSFORMED.
    #
    # It is used for:
    #
    #   - ROI pixel means
    #   - temperature calculation
    #
    # Do NOT draw anything on this image.
    #

    gray = cv2.cvtColor(
        frame_bgr,
        cv2.COLOR_BGR2GRAY
    )


    # ========================================================
    # TRANSFORMED IMAGE
    # ========================================================
    #
    # IMPORTANT:
    #
    # ONLY MediaPipe gets this image.
    #
    # get_transformed_image() performs:
    #   normalization
    #   CLAHE
    #   gamma correction
    #   sharpening
    #
    # Therefore its pixel values MUST NOT be used for
    # temperature measurement.
    #

    transformed_gray = get_transformed_image(
        gray
    )


    # ========================================================
    # TIME
    # ========================================================

    time_sec = (
        frame_idx / FPS
    )


    # ========================================================
    # MEDIA PIPE INPUT
    # ========================================================
    #
    # MediaPipe receives TRANSFORMED image.
    #

    rgb_for_mp = cv2.cvtColor(
        transformed_gray,
        cv2.COLOR_GRAY2RGB
    )


    # ========================================================
    # MEDIAPIPE FACE DETECTION
    # ========================================================

    results = face_mesh.process(
        rgb_for_mp
    )


    # ========================================================
    # DISPLAY FRAME
    # ========================================================
    #
    # This is a COPY of original gray.
    #
    # ROI drawings/text can be added here safely.
    #
    # NEVER use display_frame for temperature measurement.
    #

    display_frame = gray.copy()

    # ========================================================
    # DEFAULT VALUES
    # ========================================================

    forehead_temp = None

    left_cheek_temp = None

    right_cheek_temp = None

    breathing_temp = None


    forehead_temp_s = None

    left_cheek_temp_s = None

    right_cheek_temp_s = None

    breathing_temp_s = None


    # ========================================================
    # FACE DETECTED
    # ========================================================

    if results.multi_face_landmarks:

        face_landmarks = (
            results.multi_face_landmarks[0]
        )


        # ====================================================
        # FOREHEAD ROI
        # ====================================================
        #
        # The utility function needs an image to:
        #   - determine image dimensions
        #   - draw the ROI
        #
        # Therefore we give it display_frame.
        #
        # BUT we DO NOT use the mean returned by the utility,
        # because that mean is calculated from display_frame.
        #
        # Instead, we get the polygon coordinates and calculate
        # the mean ourselves from ORIGINAL gray.
        #

        (
            forehead_points,
            _ignored_mean,
            display_frame
        ) = get_forhead_poly_coords(
            display_frame,
            face_landmarks
        )


        # ----------------------------------------------------
        # MEAN FROM ORIGINAL GRAY
        # ----------------------------------------------------

        forehead_mean_pixel = polygon_mean_pixel(
            gray,
            forehead_points
        )


        # ----------------------------------------------------
        # PIXEL -> TEMPERATURE
        # ----------------------------------------------------

        forehead_temp = pixel_to_temperature(
            forehead_mean_pixel
        )


        # ====================================================
        # CHEEK ROIs
        # ====================================================

        (
            points_left_lst,
            points_right_lst,
            display_frame
        ) = get_cheeks_coordinates(
            display_frame,
            face_landmarks,
            [],
            []
        )


        # ----------------------------------------------------
        # IMPORTANT:
        #
        # Calculate means from ORIGINAL gray,
        # NOT display_frame.
        # ----------------------------------------------------

        left_cheek_mean_pixel = polygon_mean_pixel(
            gray,
            points_left_lst
        )

        right_cheek_mean_pixel = polygon_mean_pixel(
            gray,
            points_right_lst
        )


        # ----------------------------------------------------
        # PIXEL -> TEMPERATURE
        # ----------------------------------------------------

        left_cheek_temp = pixel_to_temperature(
            left_cheek_mean_pixel
        )

        right_cheek_temp = pixel_to_temperature(
            right_cheek_mean_pixel
        )


        # ====================================================
        # BREATHING BOX
        # ====================================================

        (
            top_left_cords,
            bottom_right_cords,
            display_frame
        ) = get_breathing_roi_cords(
            display_frame,
            face_landmarks
        )


        left_margin, top_margin = (
            top_left_cords
        )

        right_margin, bottom_margin = (
            bottom_right_cords
        )


        # ----------------------------------------------------
        # IMPORTANT:
        #
        # Crop from ORIGINAL gray.
        # NOT display_frame.
        # ----------------------------------------------------

        nose_crop = gray[
            top_margin:bottom_margin,
            left_margin:right_margin
        ]


        if nose_crop.size > 0:

            breathing_mean_pixel = float(
                np.mean(nose_crop)
            )


            breathing_temp = (
                pixel_to_temperature(
                    breathing_mean_pixel
                )
            )


            # ------------------------------------------------
            # BREATHING SMA
            # ------------------------------------------------

            breathing_sma_win.append(
                breathing_temp
            )


            breathing_temp_s = (
                sum(breathing_sma_win)
                /
                len(breathing_sma_win)
            )

        else:

            breathing_temp = float("nan")

            if breathing_temp_smooth:

                breathing_temp_s = (
                    breathing_temp_smooth[-1]
                )

            else:

                breathing_temp_s = float("nan")


        # ====================================================
        # SKIN TEMPERATURE SMA
        # ====================================================

        forehead_sma_win.append(
            forehead_temp
        )

        left_sma_win.append(
            left_cheek_temp
        )

        right_sma_win.append(
            right_cheek_temp
        )


        forehead_temp_s = (
            sum(forehead_sma_win)
            /
            len(forehead_sma_win)
        )

        left_cheek_temp_s = (
            sum(left_sma_win)
            /
            len(left_sma_win)
        )

        right_cheek_temp_s = (
            sum(right_sma_win)
            /
            len(right_sma_win)
        )


        # ====================================================
        # STORE RAW TEMPERATURE
        # ====================================================

        time_data.append(
            time_sec
        )

        forehead_temp_data.append(
            forehead_temp
        )

        left_cheek_temp_data.append(
            left_cheek_temp
        )

        right_cheek_temp_data.append(
            right_cheek_temp
        )

        breathing_temp_data.append(
            breathing_temp
        )


        # ====================================================
        # STORE SMA TEMPERATURE
        # ====================================================

        forehead_temp_smooth.append(
            forehead_temp_s
        )

        left_cheek_temp_smooth.append(
            left_cheek_temp_s
        )

        right_cheek_temp_smooth.append(
            right_cheek_temp_s
        )

        breathing_temp_smooth.append(
            breathing_temp_s
        )


        # ====================================================
        # UPDATE LIVE GRAPH
        # ====================================================

        line_forehead.set_data(
            time_data,
            forehead_temp_smooth
        )

        line_left.set_data(
            time_data,
            left_cheek_temp_smooth
        )

        line_right.set_data(
            time_data,
            right_cheek_temp_smooth
        )

        line_breath.set_data(
            time_data,
            breathing_temp_smooth
        )


        # ====================================================
        # REDRAW GRAPH PERIODICALLY
        # ====================================================

        if frame_idx % PLOT_UPDATE_EVERY == 0:

            window_start = max(
                0.0,
                time_sec - LIVE_WINDOW_SEC
            )

            window_end = (
                window_start
                +
                LIVE_WINDOW_SEC
            )


            ax.set_xlim(
                window_start,
                window_end
            )


            lo = bisect.bisect_left(
                time_data,
                window_start
            )


            # ------------------------------------------------
            # SKIN TEMPERATURE Y RANGE
            # ------------------------------------------------

            visible_vals = (
                forehead_temp_smooth[lo:]
                +
                left_cheek_temp_smooth[lo:]
                +
                right_cheek_temp_smooth[lo:]
            )


            if visible_vals:

                pad = 0.3

                ax.set_ylim(
                    min(visible_vals) - pad,
                    max(visible_vals) + pad
                )


            # ------------------------------------------------
            # BREATHING Y RANGE
            # ------------------------------------------------

            visible_breath = [
                v
                for v in breathing_temp_smooth[lo:]
                if not np.isnan(v)
            ]


            if visible_breath:

                pad_b = 0.15

                ax_breath.set_ylim(
                    min(visible_breath) - pad_b,
                    max(visible_breath) + pad_b
                )


            fig.canvas.draw()

            fig.canvas.flush_events()

            plt.pause(
                0.001
            )


        # ====================================================
        # DISPLAY TEMPERATURE ON VIDEO
        # ====================================================

        if SHOW_VIDEO_WINDOW:

            cv2.putText(
                display_frame,

                (
                    f"F:{forehead_temp_s:.2f}C "
                    f"L:{left_cheek_temp_s:.2f}C "
                    f"R:{right_cheek_temp_s:.2f}C "
                    f"Br:{breathing_temp_s:.2f}C"
                ),

                (10, 25),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.5,

                255,

                2
            )


    # ========================================================
    # NO FACE DETECTED
    # ========================================================

    elif SHOW_VIDEO_WINDOW:

        cv2.putText(
            display_frame,

            "No face detected",

            (10, 25),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            255,

            2
        )


    # ========================================================
    # SAVE CSV
    # ========================================================

    csv_writer.writerow([
        frame_idx,
        round(time_sec, 3),

        forehead_temp,
        left_cheek_temp,
        right_cheek_temp,
        breathing_temp,

        forehead_temp_s,
        left_cheek_temp_s,
        right_cheek_temp_s,
        breathing_temp_s
    ])


    # ========================================================
    # DISPLAY VIDEO
    # ========================================================

    if SHOW_VIDEO_WINDOW:

        cv2.imshow(
            window_name,
            display_frame
        )

        cv2.imshow(
            "TRANSFORMED - MediaPipe",
            transformed_gray
        )

      
        if cv2.waitKey(1) & 0xFF == ord("q"):

            break


    # ========================================================
    # NEXT FRAME
    # ========================================================

    frame_idx += 1


# ============================================================
# STEP 11
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

face_mesh.close()

csv_file.close()


print()
print("=" * 70)
print("PROCESSING COMPLETE")
print("=" * 70)

print(
    f"Saved per-frame temperature data to:"
)

print(
    os.path.abspath(
        OUTPUT_CSV_PATH
    )
)

print("=" * 70)


# ============================================================
# CLOSE LIVE GRAPH
# ============================================================

plt.ioff()

plt.close(fig)


# ============================================================
# STEP 12
# HISTORY BROWSER
# ============================================================

def show_history_browser(
    time_data,
    forehead_raw,
    left_raw,
    right_raw,
    breathing_raw,
    forehead_smooth,
    left_smooth,
    right_smooth,
    breathing_smooth
):

    if not time_data:

        print(
            "No data was recorded "
            "(no face detected in any frame)."
        )

        return


    # ========================================================
    # TIME RANGE
    # ========================================================

    t_min = time_data[0]

    t_max = time_data[-1]

    total_duration = max(
        t_max - t_min,
        0.001
    )

    default_window = min(
        15.0,
        total_duration
    )


    # ========================================================
    # CREATE HISTORY FIGURE
    # ========================================================

    fig2, (
        ax2,
        ax3
    ) = plt.subplots(
        2,
        1,
        figsize=(10, 7.5),
        sharex=True,
        gridspec_kw={
            "height_ratios": [2, 1]
        }
    )


    plt.subplots_adjust(
        bottom=0.22
    )


    # ========================================================
    # RAW LINES
    # ========================================================

    if SHOW_RAW_IN_HISTORY:

        ax2.plot(
            time_data,
            forehead_raw,
            color="red",
            alpha=0.25,
            linewidth=1
        )

        ax2.plot(
            time_data,
            left_raw,
            color="green",
            alpha=0.25,
            linewidth=1
        )

        ax2.plot(
            time_data,
            right_raw,
            color="blue",
            alpha=0.25,
            linewidth=1
        )

        ax3.plot(
            time_data,
            breathing_raw,
            color="darkorange",
            alpha=0.25,
            linewidth=1
        )


    # ========================================================
    # SMA LINES
    # ========================================================

    ax2.plot(
        time_data,
        forehead_smooth,
        label="Forehead (SMA)",
        color="red"
    )

    ax2.plot(
        time_data,
        left_smooth,
        label="Left Cheek (SMA)",
        color="green"
    )

    ax2.plot(
        time_data,
        right_smooth,
        label="Right Cheek (SMA)",
        color="blue"
    )


    ax2.set_ylabel(
        "Temperature (°C)"
    )

    ax2.set_title(
        "Full Recording -- "
        "drag sliders or scroll mouse wheel"
    )

    ax2.legend(
        loc="upper right"
    )

    ax2.grid(
        True,
        alpha=0.3
    )


    # ========================================================
    # BREATHING GRAPH
    # ========================================================

    ax3.plot(
        time_data,
        breathing_smooth,
        label="Breathing box (SMA)",
        color="darkorange"
    )

    ax3.set_xlabel(
        "Time (s)"
    )

    ax3.set_ylabel(
        "Temperature (°C)"
    )

    ax3.set_title(
        "Breathing Waveform"
    )

    ax3.legend(
        loc="upper right"
    )

    ax3.grid(
        True,
        alpha=0.3
    )


    # ========================================================
    # INITIAL X RANGE
    # ========================================================

    ax2.set_xlim(
        t_min,
        t_min + default_window
    )


    # ========================================================
    # WINDOW SLIDER
    # ========================================================

    ax_window = plt.axes(
        [
            0.15,
            0.09,
            0.7,
            0.03
        ]
    )


    window_slider = Slider(
        ax_window,
        "Window (s)",
        0.5,
        total_duration,
        valinit=default_window
    )


    # ========================================================
    # SCROLL SLIDER
    # ========================================================

    ax_scroll = plt.axes(
        [
            0.15,
            0.04,
            0.7,
            0.03
        ]
    )


    scroll_slider = Slider(
        ax_scroll,
        "Scroll",
        t_min,
        max(
            t_min,
            t_max - default_window
        ),
        valinit=t_min
    )


    # ========================================================
    # SLIDER UPDATE
    # ========================================================

    def update(
        _event=None
    ):

        window = (
            window_slider.val
        )

        max_start = max(
            t_min,
            t_max - window
        )


        scroll_slider.ax.set_xlim(
            t_min,
            max_start
            if max_start > t_min
            else t_min + 0.001
        )


        start = min(
            scroll_slider.val,
            max_start
        )

        start = max(
            start,
            t_min
        )


        ax2.set_xlim(
            start,
            start + window
        )


        fig2.canvas.draw_idle()


    window_slider.on_changed(
        update
    )

    scroll_slider.on_changed(
        update
    )


    # ========================================================
    # MOUSE WHEEL
    # ========================================================

    def on_scroll(event):

        window = (
            window_slider.val
        )

        step = (
            window * 0.1
        )


        direction = (
            1
            if event.button == "up"
            else -1
        )


        new_start = (
            scroll_slider.val
            +
            direction * step
        )


        new_start = max(
            t_min,
            min(
                new_start,
                max(
                    t_min,
                    t_max - window
                )
            )
        )


        scroll_slider.set_val(
            new_start
        )

    fig2.canvas.mpl_connect(
        "scroll_event",
        on_scroll
    )

    plt.show()


# ============================================================
# SHOW HISTORY
# ============================================================

show_history_browser(
    time_data,

    forehead_temp_data,
    left_cheek_temp_data,
    right_cheek_temp_data,
    breathing_temp_data,

    forehead_temp_smooth,
    left_cheek_temp_smooth,
    right_cheek_temp_smooth,
    breathing_temp_smooth
)
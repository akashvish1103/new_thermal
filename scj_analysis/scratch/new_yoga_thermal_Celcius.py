# """
# Live Thermal ROI Temperature Grapher

# Reads a thermal video, rotates every frame 90 degrees clockwise,
# tracks the face using MediaPipe FaceMesh, extracts the
# Forehead / Left Cheek / Right Cheek ROIs, converts each ROI's
# mean pixel intensity into temperature (deg C) using a linear
# pixel->temperature calibration, and plots Temperature vs Time
# live while the video plays.

# Requires:
#     opencv-python
#     mediapipe
#     numpy
#     matplotlib
# """

# import csv
# import os
# import cv2
# import numpy as np
# import matplotlib.pyplot as plt
# import mediapipe as mp

# from utilities import (
#     get_forhead_poly_coords,
#     get_cheeks_coordinates
# )


# # ============================================================
# # USER CONFIG
# # ============================================================

# video_path = r"D:\2026-08-20_Thermal_Meditation\TopInfrared\7.mp4"

# MIN_TEMPERATURE_C = 27.4
# MAX_TEMPERATURE_C = 35.2

# OUTPUT_CSV_PATH = "roi_temperatures.csv"


# # ============================================================
# # STEP 1:
# # CALIBRATE PIXEL -> TEMPERATURE FROM FIRST FRAME
# # ============================================================

# cap = cv2.VideoCapture(video_path)

# if not cap.isOpened():
#     raise RuntimeError(f"Could not open video: {video_path}")


# ret, first_frame = cap.read()

# if not ret:
#     raise RuntimeError("Could not read first frame.")


# # ------------------------------------------------------------
# # ROTATE FIRST FRAME CLOCKWISE 90 DEGREES
# # ------------------------------------------------------------

# first_frame = cv2.rotate(
#     first_frame,
#     cv2.ROTATE_90_CLOCKWISE
# )


# # ------------------------------------------------------------
# # CONVERT ROTATED FIRST FRAME TO GRAYSCALE
# # ------------------------------------------------------------

# first_gray = cv2.cvtColor(
#     first_frame,
#     cv2.COLOR_BGR2GRAY
# )


# # ------------------------------------------------------------
# # FIND MIN/MAX PIXEL INTENSITY
# # ------------------------------------------------------------

# MIN_PIXEL = int(np.min(first_gray))
# MAX_PIXEL = int(np.max(first_gray))


# print("=" * 60)
# print("CALIBRATION FROM FIRST FRAME")
# print("=" * 60)

# print("Minimum pixel intensity :", MIN_PIXEL)
# print("Maximum pixel intensity :", MAX_PIXEL)

# print("Minimum temperature     :", MIN_TEMPERATURE_C, "°C")
# print("Maximum temperature     :", MAX_TEMPERATURE_C, "°C")


# # ------------------------------------------------------------
# # RESET VIDEO TO FRAME 0
# # ------------------------------------------------------------

# cap.set(cv2.CAP_PROP_POS_FRAMES, 0)


# # ------------------------------------------------------------
# # FPS
# # ------------------------------------------------------------

# FPS = cap.get(cv2.CAP_PROP_FPS)

# if not FPS or FPS <= 0:
#     FPS = 30.0
#     print("Warning: could not read FPS, defaulting to 30.0")


# # ============================================================
# # PIXEL -> TEMPERATURE FUNCTION
# # ============================================================

# def pixel_to_temperature(pixel_intensity):
#     """
#     Linearly maps a pixel intensity to temperature in °C.

#     MIN_PIXEL  -> MIN_TEMPERATURE_C
#     MAX_PIXEL  -> MAX_TEMPERATURE_C
#     """

#     temperature = (
#         MIN_TEMPERATURE_C
#         + (pixel_intensity - MIN_PIXEL)
#         * (MAX_TEMPERATURE_C - MIN_TEMPERATURE_C)
#         / (MAX_PIXEL - MIN_PIXEL)
#     )

#     return temperature


# # ============================================================
# # STEP 2:
# # HELPER TO GET MEAN PIXEL VALUE OF POLYGON ROI
# # ============================================================

# def polygon_mean_pixel(gray_img, points_list):

#     polygon = np.array(
#         points_list,
#         dtype=np.int32
#     )

#     mask = np.zeros(
#         gray_img.shape,
#         dtype=np.uint8
#     )

#     cv2.fillPoly(
#         mask,
#         [polygon],
#         255
#     )

#     mean_val = cv2.mean(
#         gray_img,
#         mask=mask
#     )[0]

#     return mean_val


# # ============================================================
# # STEP 3:
# # MEDIAPIPE FACE MESH SETUP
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
# # STEP 4:
# # LIVE PLOT SETUP
# # ============================================================

# plt.ion()

# fig, ax = plt.subplots(
#     figsize=(9, 5)
# )

# time_data = []

# forehead_temp_data = []
# left_cheek_temp_data = []
# right_cheek_temp_data = []


# (line_forehead,) = ax.plot(
#     [],
#     [],
#     label="Forehead",
#     color="red"
# )

# (line_left,) = ax.plot(
#     [],
#     [],
#     label="Left Cheek",
#     color="green"
# )

# (line_right,) = ax.plot(
#     [],
#     [],
#     label="Right Cheek",
#     color="blue"
# )


# ax.set_xlabel("Time (s)")
# ax.set_ylabel("Temperature (°C)")
# ax.set_title("Live ROI Temperature vs Time")

# ax.legend(
#     loc="upper right"
# )

# ax.grid(
#     True,
#     alpha=0.3
# )


# # ============================================================
# # STEP 5:
# # CSV SETUP
# # ============================================================

# csv_file = open(
#     OUTPUT_CSV_PATH,
#     mode="w",
#     newline=""
# )

# csv_writer = csv.writer(
#     csv_file
# )

# csv_writer.writerow([
#     "frame_index",
#     "time_sec",
#     "forehead_temp_C",
#     "left_cheek_temp_C",
#     "right_cheek_temp_C"
# ])


# # ============================================================
# # STEP 6:
# # MAIN LOOP
# # ============================================================

# frame_idx = 0

# window_name = "Thermal ROI - Rotated 90 CW (press 'q' to quit)"


# while True:

#     ret, frame_bgr = cap.read()

#     if not ret:
#         break


#     # ========================================================
#     # ROTATE VIDEO FRAME CLOCKWISE 90 DEGREES
#     # ========================================================

#     frame_bgr = cv2.rotate(
#         frame_bgr,
#         cv2.ROTATE_90_CLOCKWISE
#     )


#     # ========================================================
#     # CONVERT ROTATED FRAME TO GRAYSCALE
#     # ========================================================

#     gray = cv2.cvtColor(
#         frame_bgr,
#         cv2.COLOR_BGR2GRAY
#     )


#     # ========================================================
#     # TIME
#     # ========================================================

#     time_sec = frame_idx / FPS


#     # ========================================================
#     # MEDIAPIPE
#     # ========================================================

#     rgb_for_mp = cv2.cvtColor(
#         gray,
#         cv2.COLOR_GRAY2RGB
#     )

#     results = face_mesh.process(
#         rgb_for_mp
#     )


#     # ========================================================
#     # DISPLAY FRAME
#     # ========================================================

#     display_frame = gray.copy()


#     forehead_temp = None
#     left_cheek_temp = None
#     right_cheek_temp = None


#     # ========================================================
#     # FACE DETECTED
#     # ========================================================

#     if results.multi_face_landmarks:

#         face_landmarks = results.multi_face_landmarks[0]


#         # ====================================================
#         # FOREHEAD ROI
#         # ====================================================

#         (
#             forehead_points,
#             _,
#             display_frame
#         ) = get_forhead_poly_coords(
#             display_frame,
#             face_landmarks
#         )


#         # IMPORTANT:
#         # Calculate mean from ORIGINAL rotated grayscale,
#         # not from annotated display_frame.

#         forehead_mean_pixel = polygon_mean_pixel(
#             gray,
#             forehead_points
#         )


#         forehead_temp = pixel_to_temperature(
#             forehead_mean_pixel
#         )


#         # ====================================================
#         # CHEEK ROIs
#         # ====================================================

#         (
#             points_left_lst,
#             points_right_lst,
#             display_frame
#         ) = get_cheeks_coordinates(
#             display_frame,
#             face_landmarks,
#             [],
#             []
#         )


#         # Calculate ROI means from the untouched grayscale frame

#         left_cheek_mean_pixel = polygon_mean_pixel(
#             gray,
#             points_left_lst
#         )

#         right_cheek_mean_pixel = polygon_mean_pixel(
#             gray,
#             points_right_lst
#         )


#         # ====================================================
#         # PIXEL -> TEMPERATURE
#         # ====================================================

#         left_cheek_temp = pixel_to_temperature(
#             left_cheek_mean_pixel
#         )

#         right_cheek_temp = pixel_to_temperature(
#             right_cheek_mean_pixel
#         )


#         # ====================================================
#         # UPDATE LIVE GRAPH
#         # ====================================================

#         time_data.append(
#             time_sec
#         )

#         forehead_temp_data.append(
#             forehead_temp
#         )

#         left_cheek_temp_data.append(
#             left_cheek_temp
#         )

#         right_cheek_temp_data.append(
#             right_cheek_temp
#         )


#         line_forehead.set_data(
#             time_data,
#             forehead_temp_data
#         )

#         line_left.set_data(
#             time_data,
#             left_cheek_temp_data
#         )

#         line_right.set_data(
#             time_data,
#             right_cheek_temp_data
#         )


#         ax.relim()
#         ax.autoscale_view()

#         fig.canvas.draw()
#         fig.canvas.flush_events()

#         plt.pause(0.001)


#         # ====================================================
#         # DISPLAY TEMPERATURES
#         # ====================================================

#         cv2.putText(
#             display_frame,
#             f"F:{forehead_temp:.2f}C  "
#             f"L:{left_cheek_temp:.2f}C  "
#             f"R:{right_cheek_temp:.2f}C",
#             (10, 25),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.6,
#             255,
#             2,
#         )


#     # ========================================================
#     # NO FACE DETECTED
#     # ========================================================

#     else:

#         cv2.putText(
#             display_frame,
#             "No face detected",
#             (10, 25),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.7,
#             255,
#             2,
#         )


#     # ========================================================
#     # SAVE CSV ROW
#     # ========================================================

#     csv_writer.writerow([
#         frame_idx,
#         round(time_sec, 3),
#         forehead_temp,
#         left_cheek_temp,
#         right_cheek_temp
#     ])


#     # ========================================================
#     # DISPLAY
#     # ========================================================

#     cv2.imshow(
#         window_name,
#         display_frame
#     )


#     # ========================================================
#     # QUIT
#     # ========================================================

#     if cv2.waitKey(1) & 0xFF == ord("q"):
#         break


#     frame_idx += 1


# # ============================================================
# # STEP 7:
# # CLEANUP
# # ============================================================

# cap.release()

# cv2.destroyAllWindows()

# face_mesh.close()

# csv_file.close()

# print(
#     f"Saved per-frame temperature data to: "
#     f"{os.path.abspath(OUTPUT_CSV_PATH)}"
# )

# plt.ioff()

# plt.show()
###############################################################################################################################
###############################################################################################################################


# """
# Live Thermal ROI Temperature Grapher
# =====================================
# Reads a thermal video, tracks the face using MediaPipe FaceMesh, extracts the
# Forehead / Left Cheek / Right Cheek ROIs (using utilities.py), converts each
# ROI's mean pixel intensity into a temperature (deg C) using a linear
# pixel->temperature calibration, and plots Temperature vs Time live while the
# video plays.

# Requires: opencv-python, mediapipe, numpy, matplotlib
#     pip install opencv-python mediapipe numpy matplotlib

# Make sure utilities.py is in the same folder as this script (or on PYTHONPATH).
# """

# import csv
# import os

# import cv2
# import numpy as np
# import matplotlib.pyplot as plt

# import mediapipe as mp

# from utilities import get_forhead_poly_coords, get_cheeks_coordinates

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
# # no per-frame drawing/imshow overhead, only the CSV + graph are produced).
# SHOW_VIDEO_WINDOW = True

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
#     # compute we don't need -- forehead/cheek/eye indices used here are all
#     # in the base 468-point set, so turning this off is a free speed win.
#     refine_landmarks=False,
#     min_detection_confidence=0.5,
#     min_tracking_confidence=0.5,
# )

# # ============================================================
# # STEP 4: LIVE PLOT SETUP
# # ============================================================
# plt.ion()
# fig, ax = plt.subplots(figsize=(9, 5))

# time_data = []
# forehead_temp_data = []
# left_cheek_temp_data = []
# right_cheek_temp_data = []

# (line_forehead,) = ax.plot([], [], label="Forehead", color="red")
# (line_left,) = ax.plot([], [], label="Left Cheek", color="green")
# (line_right,) = ax.plot([], [], label="Right Cheek", color="blue")

# ax.set_xlabel("Time (s)")
# ax.set_ylabel("Temperature (deg C)")
# ax.set_title("Live ROI Temperature vs Time")
# ax.legend(loc="upper right")
# ax.grid(True, alpha=0.3)
# ax.set_xlim(0, 10)
# ax.set_ylim(MIN_TEMPERATURE_C, MAX_TEMPERATURE_C)

# fig.canvas.draw()
# plot_background = fig.canvas.copy_from_bbox(ax.bbox)

# # ============================================================
# # STEP 5: CSV SETUP
# # ============================================================
# csv_file = open(OUTPUT_CSV_PATH, mode="w", newline="")
# csv_writer = csv.writer(csv_file)
# csv_writer.writerow(
#     ["frame_index", "time_sec", "forehead_temp_C", "left_cheek_temp_C", "right_cheek_temp_C"]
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
# # ROTATE FIRST FRAME CLOCKWISE 90 DEGREES
# # ------------------------------------------------------------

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

#         # ---- Update live graph data ----
#         time_data.append(time_sec)
#         forehead_temp_data.append(forehead_temp)
#         left_cheek_temp_data.append(left_cheek_temp)
#         right_cheek_temp_data.append(right_cheek_temp)

#         line_forehead.set_data(time_data, forehead_temp_data)
#         line_left.set_data(time_data, left_cheek_temp_data)
#         line_right.set_data(time_data, right_cheek_temp_data)

#         # Only touch the GUI every PLOT_UPDATE_EVERY frames -- this is the
#         # single biggest speedup, since matplotlib redraws are slow.
#         if frame_idx % PLOT_UPDATE_EVERY == 0:
#             need_full_redraw = time_sec > ax.get_xlim()[1]
#             if need_full_redraw:
#                 ax.set_xlim(0, time_sec + 5)
#                 ax.relim()
#                 ax.autoscale_view(scalex=False)  # keep our own x padding
#                 fig.canvas.draw()
#                 plot_background = fig.canvas.copy_from_bbox(ax.bbox)
#             else:
#                 fig.canvas.restore_region(plot_background)

#             ax.draw_artist(line_forehead)
#             ax.draw_artist(line_left)
#             ax.draw_artist(line_right)
#             fig.canvas.blit(ax.bbox)
#             fig.canvas.flush_events()

#         if SHOW_VIDEO_WINDOW:
#             cv2.putText(
#                 display_frame,
#                 f"F:{forehead_temp:.2f}C  L:{left_cheek_temp:.2f}C  R:{right_cheek_temp:.2f}C",
#                 (10, 25),
#                 cv2.FONT_HERSHEY_SIMPLEX,
#                 0.6,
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

#     csv_writer.writerow([frame_idx, round(time_sec, 3), forehead_temp, left_cheek_temp, right_cheek_temp])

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
# plt.show()

#####################################################################################################################
######################################################################

"""
Live Thermal ROI Temperature Grapher
=====================================
Reads a thermal video, tracks the face using MediaPipe FaceMesh, extracts the
Forehead / Left Cheek / Right Cheek ROIs (using utilities.py), converts each
ROI's mean pixel intensity into a temperature (deg C) using a linear
pixel->temperature calibration, and plots Temperature vs Time live while the
video plays. A Simple Moving Average smooths the plotted temperatures.

Requires: opencv-python, mediapipe, numpy, matplotlib
    pip install opencv-python mediapipe numpy matplotlib

Make sure utilities.py is in the same folder as this script (or on PYTHONPATH).
"""

import csv
import os
import bisect
from collections import deque

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

import mediapipe as mp

from utilities import get_forhead_poly_coords, get_cheeks_coordinates

# ============================================================
# USER CONFIG
# ============================================================
video_path = r"D:\2026-08-20_Thermal_Meditation\TopInfrared\7.mp4"

MIN_TEMPERATURE_C = 27               # add manual MINIMUM temperature
MAX_TEMPERATURE_C = 35               # add here manually MAXIMUM temperature

OUTPUT_CSV_PATH = "roi_temperatures.csv"

# ---- Speed knobs ----
# Width (px) the frame is downscaled to before feeding MediaPipe. Landmarks
# come back normalized (0-1), so ROI extraction on the full-res frame is
# unaffected -- this only speeds up detection, it doesn't lose ROI precision.
PROCESS_MAX_WIDTH = 480

# Redraw the live graph every N frames instead of every single frame.
# Data for every frame is still recorded/saved; only the on-screen graph
# update rate is throttled.
PLOT_UPDATE_EVERY = 3

# Set to False to skip the OpenCV video window entirely (fastest option --
# no per-frame drawing/imshow overhead, only the CSV + graph are produced).
SHOW_VIDEO_WINDOW = True

# Width (seconds) of the auto-scrolling live graph window. The x-axis stays
# this wide and slides forward as new data comes in, instead of stretching
# to show the whole video.
LIVE_WINDOW_SEC = 15.0

# ---- Smoothing ----
# Simple Moving Average window, in NUMBER OF SAMPLES (i.e. frames where a
# face was detected -- not seconds). Larger = smoother but more lag behind
# the true signal. Try e.g. 5-10 for light smoothing, 20-30 for heavy
# smoothing. Set to 1 to disable smoothing (plots raw values).
SMA_WINDOW = 10

# In the end-of-video history browser, also draw the faint raw (unsmoothed)
# line behind the smoothed one, for reference. Set False to show only the
# smoothed line.
SHOW_RAW_IN_HISTORY = True

# ============================================================
# STEP 1: CALIBRATE PIXEL -> TEMPERATURE FROM FIRST FRAME
# ============================================================
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {video_path}")

ret, first_frame = cap.read()
if not ret:
    raise RuntimeError("Could not read first frame.")

first_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
MIN_PIXEL = int(np.min(first_gray))
MAX_PIXEL = int(np.max(first_gray))

print("First frame pixel range:")
print("Minimum pixel intensity:", MIN_PIXEL)
print("Maximum pixel intensity:", MAX_PIXEL)

# Reset back to the start of the video so we don't lose frame 0 during the main loop
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

FPS = cap.get(cv2.CAP_PROP_FPS)
if not FPS or FPS <= 0:
    FPS = 30.0
    print("Warning: could not read FPS from video, defaulting to 30.0")


def pixel_to_temperature(pixel_intensity):
    """Linearly maps a pixel intensity to a temperature in degrees Celsius,
    using the calibration derived from the first frame."""
    return (
        MIN_TEMPERATURE_C
        + (pixel_intensity - MIN_PIXEL)
        * (MAX_TEMPERATURE_C - MIN_TEMPERATURE_C)
        / (MAX_PIXEL - MIN_PIXEL)
    )


# ============================================================
# STEP 2: HELPER TO GET MEAN PIXEL VALUE OF A POLYGON ROI
# (utilities.py's get_cheeks_coordinates only returns polygon points,
#  not a mean, so this fills that gap the same way get_forhead_poly_coords
#  does internally: mask + cv2.mean)
# ============================================================
def polygon_mean_pixel(gray_img, points_list):
    polygon = np.array(points_list, dtype=np.int32)
    mask = np.zeros(gray_img.shape, dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 255)
    mean_val = cv2.mean(gray_img, mask=mask)[0]
    return mean_val


# ============================================================
# STEP 3: MEDIAPIPE FACE MESH SETUP
# ============================================================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    # refine_landmarks adds iris tracking (468->478 points) which is extra
    # compute we don't need -- forehead/cheek/eye indices used here are all
    # in the base 468-point set, so turning this off is a free speed win.
    refine_landmarks=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# ============================================================
# STEP 4: LIVE PLOT SETUP
# ============================================================
plt.ion()
fig, ax = plt.subplots(figsize=(9, 5))

# Raw (unsmoothed) values -- kept for the CSV and for the optional faint
# reference line in the history browser.
time_data = []
forehead_temp_data = []
left_cheek_temp_data = []
right_cheek_temp_data = []

# Smoothed (SMA) values -- what actually gets plotted live.
forehead_temp_smooth = []
left_cheek_temp_smooth = []
right_cheek_temp_smooth = []

# Rolling windows used to update the SMA in O(1)-ish per new sample instead
# of recomputing the average over all history every frame.
forehead_sma_win = deque(maxlen=max(1, SMA_WINDOW))
left_sma_win = deque(maxlen=max(1, SMA_WINDOW))
right_sma_win = deque(maxlen=max(1, SMA_WINDOW))

(line_forehead,) = ax.plot([], [], label="Forehead (SMA)", color="red")
(line_left,) = ax.plot([], [], label="Left Cheek (SMA)", color="green")
(line_right,) = ax.plot([], [], label="Right Cheek (SMA)", color="blue")

ax.set_xlabel("Time (s)")
ax.set_ylabel("Temperature (deg C)")
ax.set_title(f"Live ROI Temperature vs Time (SMA window = {SMA_WINDOW})")
ax.legend(loc="upper right")
ax.grid(True, alpha=0.3)
ax.set_xlim(0, LIVE_WINDOW_SEC)
ax.set_ylim(MIN_TEMPERATURE_C, MAX_TEMPERATURE_C)
fig.canvas.draw()

# ============================================================
# STEP 5: CSV SETUP
# ============================================================
csv_file = open(OUTPUT_CSV_PATH, mode="w", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow(
    [
        "frame_index", "time_sec",
        "forehead_temp_C", "left_cheek_temp_C", "right_cheek_temp_C",
        "forehead_temp_C_sma", "left_cheek_temp_C_sma", "right_cheek_temp_C_sma",
    ]
)

# ============================================================
# STEP 6: MAIN LOOP
# ============================================================
frame_idx = 0
window_name = "Thermal ROI (press 'q' to quit)"

while True:
    ret, frame_bgr = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    # ------------------------------------------------------------
    # ROTATE FRAME CLOCKWISE 90 DEGREES
    # ------------------------------------------------------------
    gray = cv2.rotate(
        gray,
        cv2.ROTATE_90_CLOCKWISE
    )

    time_sec = frame_idx / FPS

    # Downscale just for MediaPipe detection -- landmarks come back
    # normalized (0-1), so extraction below still uses full-res coordinates.
    h0, w0 = gray.shape
    if w0 > PROCESS_MAX_WIDTH:
        scale = PROCESS_MAX_WIDTH / w0
        small_gray = cv2.resize(
            gray, (PROCESS_MAX_WIDTH, int(h0 * scale)), interpolation=cv2.INTER_AREA
        )
    else:
        small_gray = gray

    rgb_for_mp = cv2.cvtColor(small_gray, cv2.COLOR_GRAY2RGB)
    results = face_mesh.process(rgb_for_mp)

    display_frame = gray.copy()

    forehead_temp = None
    left_cheek_temp = None
    right_cheek_temp = None
    forehead_temp_s = None
    left_cheek_temp_s = None
    right_cheek_temp_s = None

    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]

        # ---- Forehead ROI ----
        _, forehead_mean_pixel, display_frame = get_forhead_poly_coords(
            display_frame, face_landmarks
        )
        forehead_temp = pixel_to_temperature(forehead_mean_pixel)

        # ---- Cheek ROIs (fresh lists every frame!) ----
        points_left_lst, points_right_lst, display_frame = get_cheeks_coordinates(
            display_frame, face_landmarks, [], []
        )
        left_cheek_mean_pixel = polygon_mean_pixel(display_frame, points_left_lst)
        right_cheek_mean_pixel = polygon_mean_pixel(display_frame, points_right_lst)

        left_cheek_temp = pixel_to_temperature(left_cheek_mean_pixel)
        right_cheek_temp = pixel_to_temperature(right_cheek_mean_pixel)

        # ---- Update SMA (O(window) per sample, window is small so this is cheap) ----
        forehead_sma_win.append(forehead_temp)
        left_sma_win.append(left_cheek_temp)
        right_sma_win.append(right_cheek_temp)

        forehead_temp_s = sum(forehead_sma_win) / len(forehead_sma_win)
        left_cheek_temp_s = sum(left_sma_win) / len(left_sma_win)
        right_cheek_temp_s = sum(right_sma_win) / len(right_sma_win)

        # ---- Record raw + smoothed ----
        time_data.append(time_sec)
        forehead_temp_data.append(forehead_temp)
        left_cheek_temp_data.append(left_cheek_temp)
        right_cheek_temp_data.append(right_cheek_temp)

        forehead_temp_smooth.append(forehead_temp_s)
        left_cheek_temp_smooth.append(left_cheek_temp_s)
        right_cheek_temp_smooth.append(right_cheek_temp_s)

        # ---- Plot the SMOOTHED series live ----
        line_forehead.set_data(time_data, forehead_temp_smooth)
        line_left.set_data(time_data, left_cheek_temp_smooth)
        line_right.set_data(time_data, right_cheek_temp_smooth)

        # Only touch the GUI every PLOT_UPDATE_EVERY frames -- redraws are
        # the slow part, and a sliding window needs a full redraw anyway
        # (its x-axis moves every update, so blitting a static background
        # doesn't apply here).
        if frame_idx % PLOT_UPDATE_EVERY == 0:
            # ---- Auto-scrolling window: fixed width, slides forward ----
            window_start = max(0.0, time_sec - LIVE_WINDOW_SEC)
            window_end = window_start + LIVE_WINDOW_SEC
            ax.set_xlim(window_start, window_end)

            # Autoscale y to only the (smoothed) data currently visible in
            # the window (bisect keeps this cheap even for long recordings).
            lo = bisect.bisect_left(time_data, window_start)
            visible_vals = (
                forehead_temp_smooth[lo:] + left_cheek_temp_smooth[lo:] + right_cheek_temp_smooth[lo:]
            )
            if visible_vals:
                pad = 0.3
                ax.set_ylim(min(visible_vals) - pad, max(visible_vals) + pad)

            fig.canvas.draw()
            fig.canvas.flush_events()
            plt.pause(0.001)

        if SHOW_VIDEO_WINDOW:
            cv2.putText(
                display_frame,
                f"F:{forehead_temp_s:.2f}C  L:{left_cheek_temp_s:.2f}C  R:{right_cheek_temp_s:.2f}C",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                255,
                2,
            )
    elif SHOW_VIDEO_WINDOW:
        cv2.putText(
            display_frame,
            "No face detected",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            255,
            2,
        )

    csv_writer.writerow([
        frame_idx, round(time_sec, 3),
        forehead_temp, left_cheek_temp, right_cheek_temp,
        forehead_temp_s, left_cheek_temp_s, right_cheek_temp_s,
    ])

    if SHOW_VIDEO_WINDOW:
        cv2.imshow(window_name, display_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    frame_idx += 1

# ============================================================
# STEP 7: CLEANUP
# ============================================================
cap.release()
cv2.destroyAllWindows()
face_mesh.close()
csv_file.close()

print(f"Saved per-frame temperature data to: {os.path.abspath(OUTPUT_CSV_PATH)}")

plt.ioff()
plt.close(fig)  # close the live strip-chart, replace it with the browsable one


# ============================================================
# STEP 8: SCROLLABLE HISTORY BROWSER (shown after the video ends)
# ============================================================
def show_history_browser(
    time_data,
    forehead_raw, left_raw, right_raw,
    forehead_smooth, left_smooth, right_smooth,
):
    if not time_data:
        print("No data was recorded (no face detected in any frame) -- nothing to browse.")
        return

    t_min, t_max = time_data[0], time_data[-1]
    total_duration = max(t_max - t_min, 0.001)
    default_window = min(15.0, total_duration)

    fig2, ax2 = plt.subplots(figsize=(10, 5))
    plt.subplots_adjust(bottom=0.28)

    if SHOW_RAW_IN_HISTORY:
        ax2.plot(time_data, forehead_raw, color="red", alpha=0.25, linewidth=1)
        ax2.plot(time_data, left_raw, color="green", alpha=0.25, linewidth=1)
        ax2.plot(time_data, right_raw, color="blue", alpha=0.25, linewidth=1)

    ax2.plot(time_data, forehead_smooth, label="Forehead (SMA)", color="red")
    ax2.plot(time_data, left_smooth, label="Left Cheek (SMA)", color="green")
    ax2.plot(time_data, right_smooth, label="Right Cheek (SMA)", color="blue")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Temperature (deg C)")
    ax2.set_title("Full Recording -- drag sliders or scroll the mouse wheel to browse")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(t_min, t_min + default_window)

    # ---- Slider: window duration (how much time is visible at once) ----
    ax_window = plt.axes([0.15, 0.10, 0.7, 0.03])
    window_slider = Slider(
        ax_window, "Window (s)", 0.5, total_duration,
        valinit=default_window,
    )

    # ---- Slider: scroll position (which part of the timeline is visible) ----
    ax_scroll = plt.axes([0.15, 0.05, 0.7, 0.03])
    scroll_slider = Slider(
        ax_scroll, "Scroll", t_min, max(t_min, t_max - default_window),
        valinit=t_min,
    )

    def update(_event=None):
        window = window_slider.val
        max_start = max(t_min, t_max - window)
        # keep scroll slider's range in sync with the current window size
        scroll_slider.ax.set_xlim(t_min, max_start if max_start > t_min else t_min + 0.001)
        start = min(scroll_slider.val, max_start)
        start = max(start, t_min)
        ax2.set_xlim(start, start + window)
        fig2.canvas.draw_idle()

    window_slider.on_changed(update)
    scroll_slider.on_changed(update)

    # ---- Mouse wheel also scrolls forward/backward through history ----
    def on_scroll(event):
        window = window_slider.val
        step = window * 0.1
        direction = 1 if event.button == "up" else -1
        new_start = scroll_slider.val + direction * step
        new_start = max(t_min, min(new_start, max(t_min, t_max - window)))
        scroll_slider.set_val(new_start)

    fig2.canvas.mpl_connect("scroll_event", on_scroll)

    plt.show()


show_history_browser(
    time_data,
    forehead_temp_data, left_cheek_temp_data, right_cheek_temp_data,
    forehead_temp_smooth, left_cheek_temp_smooth, right_cheek_temp_smooth,
)
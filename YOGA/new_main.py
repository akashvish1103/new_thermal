# Final CODE for YOGA by Akash V.

# This code is fially used for the Web Integration of the YOGA project.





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

#

# ============================================================





import csv

import os

import time

from collections import deque



import cv2

import numpy as np
from scipy.signal import butter, filtfilt

import matplotlib.pyplot as plt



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

LIVE_WINDOW_SEC = 15.0



SMA_WINDOW = 15

BREATHING_SMA_WINDOW = 5       # light smoothing after band-pass filtering

# Breathing waveform filter.
# Typical adult breathing is roughly 6-30 breaths/min = 0.10-0.50 Hz.
# The band-pass removes slow thermal drift and high-frequency noise.
BREATHING_LOW_HZ = 0.10
BREATHING_HIGH_HZ = 0.50
BREATHING_FILTER_ORDER = 3
BREATHING_MIN_SAMPLES = 30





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
# BREATHING SIGNAL FILTER
# ============================================================

def filter_breathing_signal(time_data, breathing_data):
    """
    Create a clearer breathing waveform from the breathing-ROI
    temperature signal.

    This does NOT calculate breaths per minute.
    """

    if len(time_data) < BREATHING_MIN_SAMPLES:
        return [np.nan] * len(breathing_data)

    t = np.asarray(time_data, dtype=float)
    x = np.asarray(breathing_data, dtype=float)

    if len(t) != len(x):
        return [np.nan] * len(breathing_data)

    valid_t = np.isfinite(t)

    if np.sum(valid_t) < BREATHING_MIN_SAMPLES:
        return [np.nan] * len(breathing_data)

    t_valid = t[valid_t]
    x_valid = x[valid_t]

    valid_x = np.isfinite(x_valid)

    if np.sum(valid_x) < BREATHING_MIN_SAMPLES:
        return [np.nan] * len(breathing_data)

    # Interpolate missing temperature samples.
    if not np.all(valid_x):
        x_valid = np.interp(
            t_valid,
            t_valid[valid_x],
            x_valid[valid_x]
        )

    # Estimate sampling frequency from timestamps.
    dt = np.diff(t_valid)
    dt = dt[np.isfinite(dt) & (dt > 0)]

    if len(dt) == 0:
        return [np.nan] * len(breathing_data)

    fs = 1.0 / np.median(dt)
    nyquist = fs / 2.0

    low = BREATHING_LOW_HZ
    high = BREATHING_HIGH_HZ

    # Upper cutoff must be below Nyquist.
    if high >= nyquist:
        high = nyquist * 0.80

    if low <= 0 or high <= low:
        return [np.nan] * len(breathing_data)

    # Remove slow thermal baseline drift.
    coefficients = np.polyfit(t_valid, x_valid, 1)
    baseline = np.polyval(coefficients, t_valid)
    detrended = x_valid - baseline

    # Butterworth band-pass filter.
    try:
        b, a = butter(
            BREATHING_FILTER_ORDER,
            [low / nyquist, high / nyquist],
            btype="bandpass"
        )

        padlen = 3 * max(len(a), len(b))

        if len(detrended) > padlen:
            filtered = filtfilt(b, a, detrended)
        else:
            filtered = detrended

    except Exception:
        filtered = detrended

    # Light moving-average smoothing.
    window = max(1, int(BREATHING_SMA_WINDOW))

    if window > 1 and len(filtered) > 1:
        kernel = np.ones(window, dtype=float) / window
        smoothed = np.convolve(
            filtered,
            kernel,
            mode="same"
        )
    else:
        smoothed = filtered

    # Restore original array length.
    result = np.full(
        len(breathing_data),
        np.nan,
        dtype=float
    )

    valid_indices = np.flatnonzero(valid_t)
    result[valid_indices[:len(smoothed)]] = smoothed

    return result.tolist()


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



time_data = []



forehead_temp_data = []

left_cheek_temp_data = []

right_cheek_temp_data = []

breathing_temp_data = []



forehead_temp_smooth = []

left_cheek_temp_smooth = []

right_cheek_temp_smooth = []

breathing_temp_smooth = []

# Filtered/detrended breathing waveform used for the breathing graph.
breathing_waveform = []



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



(line_breath,) = ax_breath.plot([], [], label="Filtered breathing waveform", color="darkorange")

ax_breath.set_xlabel("Time (s)")

ax_breath.set_ylabel("Relative temperature")

ax_breath.set_title("Nose / Breathing ROI - Detrended + Band-pass Filtered")

ax_breath.legend(loc="upper right")

ax_breath.grid(True, alpha=0.3)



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

])





# ============================================================

# MAIN LOOP

# ============================================================



frame_idx = 0

stream_start_time = time.time()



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

        # STORE

        # ----------------------------------------------------



        time_data.append(time_sec)



        forehead_temp_data.append(forehead_temp)

        left_cheek_temp_data.append(left_cheek_temp)

        right_cheek_temp_data.append(right_cheek_temp)

        breathing_temp_data.append(breathing_temp)



        forehead_temp_smooth.append(forehead_temp_s)

        left_cheek_temp_smooth.append(left_cheek_temp_s)

        right_cheek_temp_smooth.append(right_cheek_temp_s)

        breathing_temp_smooth.append(breathing_temp_s)

        # Filter the breathing-ROI signal for a clearer waveform.
        # This does NOT calculate breaths per minute.
        breathing_waveform = filter_breathing_signal(
            time_data,
            breathing_temp_data
        )



        # ----------------------------------------------------

        # UPDATE LIVE GRAPH

        # ----------------------------------------------------



        line_forehead.set_data(time_data, forehead_temp_smooth)

        line_left.set_data(time_data, left_cheek_temp_smooth)

        line_right.set_data(time_data, right_cheek_temp_smooth)

        line_breath.set_data(time_data, breathing_waveform)



        if frame_idx % PLOT_UPDATE_EVERY == 0:



            window_start = max(0.0, time_sec - LIVE_WINDOW_SEC)

            window_end = window_start + LIVE_WINDOW_SEC

            ax.set_xlim(window_start, window_end)



            lo = 0

            for i, t in enumerate(time_data):

                if t >= window_start:

                    lo = i

                    break



            visible_vals = (

                forehead_temp_smooth[lo:]

                + left_cheek_temp_smooth[lo:]

                + right_cheek_temp_smooth[lo:]

            )



            if visible_vals:

                pad = 0.3

                ax.set_ylim(min(visible_vals) - pad, max(visible_vals) + pad)



            visible_breath = [
                v for v in breathing_waveform[lo:] if not np.isnan(v)
            ]



            if visible_breath:

                max_abs = max(abs(min(visible_breath)), abs(max(visible_breath)))

                pad_b = max(0.01, max_abs * 0.15)

                ax_breath.set_ylim(
                    -(max_abs + pad_b),
                    max_abs + pad_b
                )



            fig.canvas.draw()

            fig.canvas.flush_events()

            plt.pause(0.001)



        if SHOW_VIDEO_WINDOW:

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



    elif SHOW_VIDEO_WINDOW:

        cv2.putText(

            display_frame, "No face detected", (10, 25),

            cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2,

        )



    csv_writer.writerow([

        frame_idx, round(time_sec, 3),

        forehead_temp, left_cheek_temp, right_cheek_temp, breathing_temp,

        forehead_temp_s, left_cheek_temp_s, right_cheek_temp_s, breathing_temp_s,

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



if time_data:

    # Recompute the final filtered breathing waveform using the
    # complete recorded session.
    breathing_waveform = filter_breathing_signal(
        time_data,
        breathing_temp_data
    )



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



    ax3.plot(time_data, breathing_waveform, label="Filtered breathing waveform", color="darkorange")

    ax3.set_xlabel("Time (s)")

    ax3.set_ylabel("Relative temperature")

    ax3.set_title("Full Session - Breathing Waveform (Detrended + Band-pass Filtered)")

    ax3.legend(loc="upper right")

    ax3.grid(True, alpha=0.3)



    fig2.tight_layout()

    plt.show()



else:

    print("No data was recorded (no face detected in any frame).")
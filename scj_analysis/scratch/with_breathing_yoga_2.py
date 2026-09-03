# Final YOGA code - WEBCAM / LIVE CAMERA VERSION
# Using TEMPERATURE in Degree Celcius in place of Pixel Intensity, added Breathing pattern

"""
Live Thermal ROI Temperature Grapher (WEBCAM INPUT)

============================================================

PIPELINE:

1. Read thermal Iron-coded feed from a camera device (e.g. a USB
   thermal camera that enumerates as a webcam).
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

CAUTION - CALIBRATION ASSUMES A THERMAL SOURCE:
    The pixel -> temperature calibration below is only valid if the
    camera feed is actually a thermal (infrared) image whose pixel
    intensity encodes temperature (e.g. a USB thermal camera that
    Windows/OpenCV sees as a normal webcam device). If CAMERA_INDEX
    points at an ordinary RGB webcam, the "temperature" values this
    script produces will NOT be real temperatures - they'll just be
    grayscale brightness, which depends on lighting/exposure/skin
    tone and has no fixed relationship to actual temperature.
"""


# ============================================================
# IMPORTS
# ============================================================

import csv
import os
import time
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

# ------------------------------------------------------------
# CAMERA SELECTION
# ------------------------------------------------------------
#
# 0 is usually the default/built-in camera. If you have more than
# one camera plugged in (e.g. laptop webcam + USB thermal camera),
# run list_available_cameras() at the bottom of this file (see
# the __main__ guard) to find the right index before running the
# main capture loop.
#

CAMERA_INDEX = 0

# On Windows, uncomment the next line and pass it into VideoCapture
# below for a faster / more reliable camera open:
# CAMERA_BACKEND = cv2.CAP_DSHOW
CAMERA_BACKEND = None  # None = let OpenCV pick the default backend

# Number of frames to read and discard right after opening the
# camera. Many cameras (RGB or thermal) take a moment for
# autoexposure / internal calibration to settle; skipping a few
# frames avoids using a "warming up" frame for calibration.
WARMUP_FRAMES = 30


# ------------------------------------------------------------
# TEMPERATURE CALIBRATION
# ------------------------------------------------------------
#
# These are the temperatures corresponding to the MIN and MAX
# pixel intensities found automatically from the FIRST (post
# warm-up) FRAME.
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
# OPTIONAL: LIST AVAILABLE CAMERAS
# ============================================================

def list_available_cameras(max_index=8):
    """
    Probe camera indices 0..max_index-1 and report which ones
    open successfully, along with the resolution they report.

    Useful for figuring out which index belongs to the thermal
    camera vs. a built-in/RGB webcam before setting CAMERA_INDEX.
    """

    print()
    print("=" * 70)
    print("SCANNING FOR AVAILABLE CAMERAS")
    print("=" * 70)

    found_any = False

    for idx in range(max_index):

        test_cap = cv2.VideoCapture(idx)

        if test_cap.isOpened():

            ok, frame = test_cap.read()

            if ok:

                h, w = frame.shape[:2]

                print(f"Camera index {idx}: OK  (frame size {w}x{h})")

                found_any = True

            else:

                print(f"Camera index {idx}: opens but returned no frame")

        test_cap.release()

    if not found_any:

        print("No cameras detected.")

    print("=" * 70)
    print()


# ============================================================
# STEP 1
# OPEN CAMERA
# ============================================================

if CAMERA_BACKEND is not None:
    cap = cv2.VideoCapture(CAMERA_INDEX, CAMERA_BACKEND)
else:
    cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError(
        f"Could not open camera at index {CAMERA_INDEX}. "
        f"Try a different CAMERA_INDEX, or call "
        f"list_available_cameras() to see what's available."
    )


# ============================================================
# CAMERA WARM-UP
# ============================================================
#
# Discard the first few frames so autoexposure / internal
# calibration has a moment to settle before we use a frame for
# min/max pixel calibration.
#

for _ in range(WARMUP_FRAMES):
    cap.read()


# ============================================================
# STEP 2
# READ FIRST FRAME FOR CALIBRATION
# ============================================================

ret, first_frame = cap.read()

if not ret:
    cap.release()

    raise RuntimeError(
        "Could not read a frame from the camera for calibration."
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
    f"Camera index                        : {CAMERA_INDEX}"
)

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
        "Cannot create a linear pixel-to-temperature mapping. "
        "(Point the camera at a scene with some contrast/temperature "
        "variation before running calibration.)"
    )


if MIN_TEMPERATURE_C >= MAX_TEMPERATURE_C:

    cap.release()

    raise ValueError(
        "MIN_TEMPERATURE_C must be smaller than "
        "MAX_TEMPERATURE_C."
    )


# ============================================================
# FPS (informational only for a live camera)
# ============================================================
#
# NOTE: Live cameras often misreport CAP_PROP_FPS, and actual
# delivered frame rate can vary at runtime (USB bandwidth,
# processing load, etc). For a live feed we therefore do NOT use
# frame_idx / FPS for the time axis - see "REAL-TIME CLOCK" below.
# FPS here is kept only for reference/printing.
#

FPS = cap.get(
    cv2.CAP_PROP_FPS
)

if not FPS or FPS <= 0:

    FPS = 30.0

    print(
        "Note: camera did not report a usable FPS. "
        "(Not critical - live timing uses the system clock instead.)"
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
    "Thermal ROI - Live Camera, Rotated 90 CW "
    "(press 'q' to quit)"
)

# ------------------------------------------------------------
# REAL-TIME CLOCK
# ------------------------------------------------------------
#
# For a live camera we time against the system clock instead of
# frame_idx / FPS, since delivered frame rate can drift/vary.
#

stream_start_time = time.time()


while True:

    # ========================================================
    # READ FRAME
    # ========================================================

    ret, frame_bgr = cap.read()

    if not ret:
        print("Camera stopped returning frames - stopping.")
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
    # TIME (wall clock, since this is a live feed)
    # ========================================================

    time_sec = (
        time.time() - stream_start_time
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
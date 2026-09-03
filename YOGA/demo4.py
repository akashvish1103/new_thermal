# ============================================================
# TOPDON TC001
# LIVE RADIOMETRIC TEMPERATURE + MEDIAPIPE ROI
#
# ROIs:
#   1. Forehead
#   2. Left Cheek
#   3. Right Cheek
#   4. Breathing
#
# BASELINE LOGIC:
#
# First valid temperature of each face ROI = baseline
#
# abs(current SMA temperature - baseline) < 0.5 C
#                         -> BLUE
#
# abs(current SMA temperature - baseline) >= 0.5 C
#                         -> RED
#
# The same RED/BLUE logic is used:
#   - LIVE GRAPH
#   - FINAL GRAPH
#
# TEMPERATURE:
# Temperature is extracted ONLY from TC001 radiometric data.
#
# MEDIA PIPE:
# Transformed grayscale image is used ONLY for face/ROI detection.
# ============================================================


import csv
import os
import time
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
    get_breathing_roi_cords,
)


# ============================================================
# USER CONFIGURATION
# ============================================================

CAMERA_INDEX = 0

# TOPDON TC001 resolution
WIDTH = 256
HEIGHT = 192

# Discard initial frames
WARMUP_FRAMES = 30

# Rotate both visual image and temperature matrix
ROTATE_90_CLOCKWISE = False

# CSV output
OUTPUT_CSV_PATH = "roi_temperatures_radiometric.csv"

# Live graph update frequency
PLOT_UPDATE_EVERY = 3

# Display OpenCV window
SHOW_VIDEO_WINDOW = True

# Live graph window
LIVE_WINDOW_SEC = 15.0

# SMA for forehead / cheeks
SMA_WINDOW = 15

# SMA for breathing
BREATHING_SMA_WINDOW = 20

# ============================================================
# BASELINE CHANGE THRESHOLD
# ============================================================

BASELINE_CHANGE_THRESHOLD = 0.5

# ============================================================
# FINAL GRAPH WINDOW
#
# Only this much time is visible at once.
# Slider can move through the complete history.
# ============================================================

FINAL_VIEW_WINDOW_SEC = 30.0


# ============================================================
# RADIOMETRIC TEMPERATURE DECODER
# ============================================================

def decode_temperature_celsius(thermal_bytes):

    """
    Convert TC001 radiometric bytes to Celsius.

    Input:
        thermal_bytes
        shape = (192, 256, 2)

    Output:
        temperature_celsius
        shape = (192, 256)

    Each element represents the actual thermal
    temperature of one TC001 pixel.
    """

    # Low byte
    low = thermal_bytes[:, :, 0].astype(
        np.uint16
    )

    # High byte
    high = thermal_bytes[:, :, 1].astype(
        np.uint16
    )

    # Combine two bytes
    raw_value = (
        low
        + (high << 8)
    )

    # Convert raw value to Kelvin
    temperature_kelvin = (
        raw_value.astype(np.float32)
        / 64.0
    )

    # Kelvin -> Celsius
    temperature_celsius = (
        temperature_kelvin
        - 273.15
    )

    return temperature_celsius


# ============================================================
# RECTANGULAR ROI MEAN TEMPERATURE
# ============================================================

def box_mean_temperature(
    temperature_celsius,
    top_left,
    bottom_right
):

    """
    Calculate mean temperature inside
    a rectangular ROI.
    """

    h, w = temperature_celsius.shape

    x1, y1 = top_left

    x2, y2 = bottom_right

    # Make coordinates integers
    x1 = int(x1)
    y1 = int(y1)

    x2 = int(x2)
    y2 = int(y2)

    # Keep coordinates inside temperature matrix
    x1 = max(
        0,
        min(x1, w)
    )

    x2 = max(
        0,
        min(x2, w)
    )

    y1 = max(
        0,
        min(y1, h)
    )

    y2 = max(
        0,
        min(y2, h)
    )

    # Extract ROI temperatures
    crop = temperature_celsius[
        y1:y2,
        x1:x2
    ]

    if crop.size == 0:

        return float("nan")

    # Mean temperature
    return float(
        np.mean(crop)
    )


# ============================================================
# POLYGON ROI MEAN TEMPERATURE
# ============================================================

def polygon_mean_temperature(
    temperature_celsius,
    polygon_points
):

    """
    Calculate mean temperature inside
    a polygon ROI.
    """

    if polygon_points is None:
        return float("nan")

    if len(polygon_points) == 0:
        return float("nan")

    polygon = np.array(
        polygon_points,
        dtype=np.int32
    )

    # Create mask
    mask = np.zeros(
        temperature_celsius.shape,
        dtype=np.uint8
    )

    # Fill polygon
    cv2.fillPoly(
        mask,
        [polygon],
        255
    )

    # Extract temperatures inside polygon
    values = temperature_celsius[
        mask == 255
    ]

    if values.size == 0:

        return float("nan")

    return float(
        np.mean(values)
    )


# ============================================================
# OPEN TC001
# ============================================================

cap = cv2.VideoCapture(
    CAMERA_INDEX
)

if not cap.isOpened():

    raise RuntimeError(
        f"Could not open camera at index "
        f"{CAMERA_INDEX}"
    )


# ============================================================
# KEEP RAW TC001 STREAM
# ============================================================

cap.set(
    cv2.CAP_PROP_CONVERT_RGB,
    0
)


# ============================================================
# WARMUP
# ============================================================

print(
    "Warming up TC001..."
)

for _ in range(
    WARMUP_FRAMES
):

    cap.read()


# ============================================================
# TEST FRAME
# ============================================================

ret, probe_frame = cap.read()

if not ret:

    cap.release()

    raise RuntimeError(
        "Could not read frame from TC001."
    )


print(
    "Raw frame shape:",
    probe_frame.shape
)

print(
    "Raw frame dtype:",
    probe_frame.dtype
)


# ============================================================
# MEDIAPIPE
# ============================================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# ============================================================
# COMPLETE DATA HISTORY
# ============================================================

time_data = []

forehead_temp_data = []

left_cheek_temp_data = []

right_cheek_temp_data = []

breathing_temp_data = []


# ============================================================
# SMA DATA HISTORY
# ============================================================

forehead_temp_smooth = []

left_cheek_temp_smooth = []

right_cheek_temp_smooth = []

breathing_temp_smooth = []


# ============================================================
# SMA DEQUES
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
# BASELINES
#
# These are initially None.
#
# The first valid ROI temperature becomes
# the baseline.
# ============================================================

forehead_baseline = None

left_cheek_baseline = None

right_cheek_baseline = None


# ============================================================
# LIVE GRAPH
# ============================================================

plt.ion()

fig, (
    ax,
    ax_breath
) = plt.subplots(
    2,
    1,
    figsize=(10, 8)
)


# ============================================================
# LIVE GRAPH LINE STORAGE
#
# Instead of one continuous line, we create many
# small line segments.
#
# Each segment can independently be BLUE or RED.
# ============================================================

forehead_live_segments = []

left_live_segments = []

right_live_segments = []


# ============================================================
# BREATHING LIVE LINE
# ============================================================

line_breath, = ax_breath.plot(
    [],
    [],
    color="blue",
    label="Breathing"
)


# ============================================================
# GRAPH SETTINGS
# ============================================================

ax.set_xlabel(
    "Time (s)"
)

ax.set_ylabel(
    "Temperature (°C)"
)

ax.set_title(
    "Face ROI Temperature"
)

ax.grid(
    True,
    alpha=0.3
)


ax_breath.set_xlabel(
    "Time (s)"
)

ax_breath.set_ylabel(
    "Temperature (°C)"
)

ax_breath.set_title(
    "Breathing ROI Temperature"
)

ax_breath.grid(
    True,
    alpha=0.3
)

ax_breath.legend(
    loc="upper right"
)


fig.tight_layout()

fig.canvas.draw()


# ============================================================
# CSV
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
    "forehead_temp_C_sma",

    "left_cheek_temp_C",
    "left_cheek_temp_C_sma",

    "right_cheek_temp_C",
    "right_cheek_temp_C_sma",

    "breathing_temp_C",
    "breathing_temp_C_sma",

    "forehead_baseline_C",
    "left_cheek_baseline_C",
    "right_cheek_baseline_C",

    "forehead_change_C",
    "left_cheek_change_C",
    "right_cheek_change_C",

    "forehead_status",
    "left_cheek_status",
    "right_cheek_status"
])


# ============================================================
# FRAME / TIME
# ============================================================

frame_idx = 0

stream_start_time = time.time()


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    # ========================================================
    # READ RAW TC001 FRAME
    # ========================================================

    ret, frame = cap.read()

    if not ret:

        print(
            "Camera stopped returning frames."
        )

        break


    # ========================================================
    # REARRANGE TC001 RAW FRAME
    #
    # raw[0] = visual image
    # raw[1] = radiometric thermal image
    # ========================================================

    try:

        raw = np.reshape(
            frame[0],
            (
                2,
                HEIGHT,
                WIDTH,
                2
            )
        )

    except Exception as e:

        print(
            "Reshape failed:",
            e
        )

        continue


    # ========================================================
    # VISUAL DATA
    # ========================================================

    image_yuyv = raw[0]


    # ========================================================
    # RADIOMETRIC DATA
    # ========================================================

    thermal_bytes = raw[1]


    # ========================================================
    # REAL TEMPERATURE MATRIX
    # ========================================================

    temperature_celsius = (
        decode_temperature_celsius(
            thermal_bytes
        )
    )


    # ========================================================
    # VISUAL IMAGE -> GRAYSCALE
    # ========================================================

    gray = cv2.cvtColor(
        image_yuyv,
        cv2.COLOR_YUV2GRAY_YUYV
    )


    # ========================================================
    # OPTIONAL ROTATION
    #
    # BOTH image and temperature matrix
    # are rotated together.
    # ========================================================

    if ROTATE_90_CLOCKWISE:

        gray = cv2.rotate(
            gray,
            cv2.ROTATE_90_CLOCKWISE
        )

        temperature_celsius = cv2.rotate(
            temperature_celsius,
            cv2.ROTATE_90_CLOCKWISE
        )


    # ========================================================
    # TIME
    # ========================================================

    time_sec = (
        time.time()
        - stream_start_time
    )


    # ========================================================
    # TRANSFORM IMAGE
    #
    # IMPORTANT:
    #
    # transformed_gray is ONLY used for
    # MediaPipe / ROI detection.
    #
    # It is NOT used for temperature.
    # ========================================================

    transformed_gray = (
        get_transformed_image(
            gray
        )
    )


    # ========================================================
    # MEDIAPIPE INPUT
    # ========================================================

    rgb_for_mp = cv2.cvtColor(
        transformed_gray,
        cv2.COLOR_GRAY2RGB
    )


    results = face_mesh.process(
        rgb_for_mp
    )


    # ========================================================
    # DISPLAY FRAME
    # ========================================================

    display_frame = gray.copy()


    # ========================================================
    # DEFAULT VALUES
    # ========================================================

    forehead_temp = np.nan

    left_cheek_temp = np.nan

    right_cheek_temp = np.nan

    breathing_temp = np.nan


    forehead_temp_s = np.nan

    left_cheek_temp_s = np.nan

    right_cheek_temp_s = np.nan

    breathing_temp_s = np.nan


    forehead_status = ""

    left_cheek_status = ""

    right_cheek_status = ""


    forehead_change = np.nan

    left_cheek_change = np.nan

    right_cheek_change = np.nan


    # ========================================================
    # FACE DETECTED
    # ========================================================

    if results.multi_face_landmarks:

        face_landmarks = (
            results.multi_face_landmarks[0]
        )


        # ====================================================
        # FOREHEAD ROI COORDINATES
        # ====================================================

        (
            forehead_points,
            forehead_mean_pixel,
            display_frame
        ) = get_forhead_poly_coords(
            transformed_gray,
            face_landmarks
        )


        # ====================================================
        # CHEEK ROI COORDINATES
        # ====================================================

        (
            points_left_lst,
            points_right_lst,
            display_frame
        ) = get_cheeks_coordinates(
            transformed_gray,
            face_landmarks,
            [],
            []
        )


        # ====================================================
        # BREATHING ROI COORDINATES
        # ====================================================

        (
            top_left_cords,
            bottom_right_cords,
            display_frame
        ) = get_breathing_roi_cords(
            display_frame,
            face_landmarks
        )


        # ====================================================
        # FOREHEAD TEMPERATURE
        #
        # Coordinates:
        #     forehead_points
        #
        # Temperature source:
        #     temperature_celsius
        # ====================================================

        forehead_temp = (
            polygon_mean_temperature(
                temperature_celsius,
                forehead_points
            )
        )


        # ====================================================
        # LEFT CHEEK TEMPERATURE
        # ====================================================

        left_cheek_temp = (
            polygon_mean_temperature(
                temperature_celsius,
                points_left_lst
            )
        )


        # ====================================================
        # RIGHT CHEEK TEMPERATURE
        # ====================================================

        right_cheek_temp = (
            polygon_mean_temperature(
                temperature_celsius,
                points_right_lst
            )
        )


        # ====================================================
        # BREATHING TEMPERATURE
        # ====================================================

        breathing_temp = (
            box_mean_temperature(
                temperature_celsius,
                top_left_cords,
                bottom_right_cords
            )
        )


        # ====================================================
        # SET FOREHEAD BASELINE
        # ====================================================

        if (
            forehead_baseline is None
            and not np.isnan(forehead_temp)
        ):

            forehead_baseline = forehead_temp

            print(
                f"Forehead baseline = "
                f"{forehead_baseline:.2f} °C"
            )


        # ====================================================
        # SET LEFT CHEEK BASELINE
        # ====================================================

        if (
            left_cheek_baseline is None
            and not np.isnan(left_cheek_temp)
        ):

            left_cheek_baseline = left_cheek_temp

            print(
                f"Left cheek baseline = "
                f"{left_cheek_baseline:.2f} °C"
            )


        # ====================================================
        # SET RIGHT CHEEK BASELINE
        # ====================================================

        if (
            right_cheek_baseline is None
            and not np.isnan(right_cheek_temp)
        ):

            right_cheek_baseline = right_cheek_temp

            print(
                f"Right cheek baseline = "
                f"{right_cheek_baseline:.2f} °C"
            )


        # ====================================================
        # SMA - FOREHEAD
        # ====================================================

        if not np.isnan(forehead_temp):

            forehead_sma_win.append(
                forehead_temp
            )

            forehead_temp_s = (
                sum(forehead_sma_win)
                / len(forehead_sma_win)
            )


        # ====================================================
        # SMA - LEFT CHEEK
        # ====================================================

        if not np.isnan(left_cheek_temp):

            left_sma_win.append(
                left_cheek_temp
            )

            left_cheek_temp_s = (
                sum(left_sma_win)
                / len(left_sma_win)
            )


        # ====================================================
        # SMA - RIGHT CHEEK
        # ====================================================

        if not np.isnan(right_cheek_temp):

            right_sma_win.append(
                right_cheek_temp
            )

            right_cheek_temp_s = (
                sum(right_sma_win)
                / len(right_sma_win)
            )


        # ====================================================
        # SMA - BREATHING
        # ====================================================

        if not np.isnan(breathing_temp):

            breathing_sma_win.append(
                breathing_temp
            )

            breathing_temp_s = (
                sum(breathing_sma_win)
                / len(breathing_sma_win)
            )


        # ====================================================
        # BASELINE DIFFERENCES
        #
        # IMPORTANT:
        #
        # The color decision uses the SMOOTHED temperature.
        # ====================================================

        if (
            forehead_baseline is not None
            and not np.isnan(forehead_temp_s)
        ):

            forehead_change = (
                forehead_temp_s
                - forehead_baseline
            )

            if (
                abs(forehead_change)
                >= BASELINE_CHANGE_THRESHOLD
            ):

                forehead_status = "RED"

            else:

                forehead_status = "BLUE"


        if (
            left_cheek_baseline is not None
            and not np.isnan(left_cheek_temp_s)
        ):

            left_cheek_change = (
                left_cheek_temp_s
                - left_cheek_baseline
            )

            if (
                abs(left_cheek_change)
                >= BASELINE_CHANGE_THRESHOLD
            ):

                left_cheek_status = "RED"

            else:

                left_cheek_status = "BLUE"


        if (
            right_cheek_baseline is not None
            and not np.isnan(right_cheek_temp_s)
        ):

            right_cheek_change = (
                right_cheek_temp_s
                - right_cheek_baseline
            )

            if (
                abs(right_cheek_change)
                >= BASELINE_CHANGE_THRESHOLD
            ):

                right_cheek_status = "RED"

            else:

                right_cheek_status = "BLUE"


        # ====================================================
        # STORE COMPLETE HISTORY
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
        # LIVE GRAPH
        # ====================================================

        if (
            len(time_data) >= 2
            and frame_idx
            % PLOT_UPDATE_EVERY
            == 0
        ):

            # ------------------------------------------------
            # Current index
            # ------------------------------------------------

            i = len(time_data) - 1


            # ------------------------------------------------
            # FOREHEAD LIVE SEGMENT
            # ------------------------------------------------

            if (
                not np.isnan(
                    forehead_temp_smooth[i]
                )
                and
                not np.isnan(
                    forehead_temp_smooth[i - 1]
                )
            ):

                if (
                    forehead_baseline is not None
                    and
                    (
                        abs(
                            forehead_temp_smooth[i]
                            - forehead_baseline
                        )
                        >= BASELINE_CHANGE_THRESHOLD
                        or
                        abs(
                            forehead_temp_smooth[i - 1]
                            - forehead_baseline
                        )
                        >= BASELINE_CHANGE_THRESHOLD
                    )
                ):

                    forehead_color = "red"

                else:

                    forehead_color = "blue"


                line = ax.plot(
                    [
                        time_data[i - 1],
                        time_data[i]
                    ],
                    [
                        forehead_temp_smooth[i - 1],
                        forehead_temp_smooth[i]
                    ],
                    color=forehead_color
                )[0]


                forehead_live_segments.append(
                    line
                )


            # ------------------------------------------------
            # LEFT CHEEK LIVE SEGMENT
            # ------------------------------------------------

            if (
                not np.isnan(
                    left_cheek_temp_smooth[i]
                )
                and
                not np.isnan(
                    left_cheek_temp_smooth[i - 1]
                )
            ):

                if (
                    left_cheek_baseline is not None
                    and
                    (
                        abs(
                            left_cheek_temp_smooth[i]
                            - left_cheek_baseline
                        )
                        >= BASELINE_CHANGE_THRESHOLD
                        or
                        abs(
                            left_cheek_temp_smooth[i - 1]
                            - left_cheek_baseline
                        )
                        >= BASELINE_CHANGE_THRESHOLD
                    )
                ):

                    left_color = "red"

                else:

                    left_color = "blue"


                line = ax.plot(
                    [
                        time_data[i - 1],
                        time_data[i]
                    ],
                    [
                        left_cheek_temp_smooth[i - 1],
                        left_cheek_temp_smooth[i]
                    ],
                    color=left_color
                )[0]


                left_live_segments.append(
                    line
                )


            # ------------------------------------------------
            # RIGHT CHEEK LIVE SEGMENT
            # ------------------------------------------------

            if (
                not np.isnan(
                    right_cheek_temp_smooth[i]
                )
                and
                not np.isnan(
                    right_cheek_temp_smooth[i - 1]
                )
            ):

                if (
                    right_cheek_baseline is not None
                    and
                    (
                        abs(
                            right_cheek_temp_smooth[i]
                            - right_cheek_baseline
                        )
                        >= BASELINE_CHANGE_THRESHOLD
                        or
                        abs(
                            right_cheek_temp_smooth[i - 1]
                            - right_cheek_baseline
                        )
                        >= BASELINE_CHANGE_THRESHOLD
                    )
                ):

                    right_color = "red"

                else:

                    right_color = "blue"


                line = ax.plot(
                    [
                        time_data[i - 1],
                        time_data[i]
                    ],
                    [
                        right_cheek_temp_smooth[i - 1],
                        right_cheek_temp_smooth[i]
                    ],
                    color=right_color
                )[0]


                right_live_segments.append(
                    line
                )


            # ------------------------------------------------
            # BREATHING LIVE GRAPH
            # ------------------------------------------------

            valid_times = []

            valid_breathing = []

            for j in range(
                len(time_data)
            ):

                if not np.isnan(
                    breathing_temp_smooth[j]
                ):

                    valid_times.append(
                        time_data[j]
                    )

                    valid_breathing.append(
                        breathing_temp_smooth[j]
                    )


            line_breath.set_data(
                valid_times,
                valid_breathing
            )


            # ------------------------------------------------
            # LIVE X-AXIS
            # ------------------------------------------------

            window_start = max(
                0.0,
                time_sec
                - LIVE_WINDOW_SEC
            )

            window_end = (
                window_start
                + LIVE_WINDOW_SEC
            )


            ax.set_xlim(
                window_start,
                window_end
            )

            ax_breath.set_xlim(
                window_start,
                window_end
            )


            # ------------------------------------------------
            # LIVE Y-AXIS
            # ------------------------------------------------

            visible_face_values = (
                forehead_temp_smooth
                + left_cheek_temp_smooth
                + right_cheek_temp_smooth
            )


            visible_face_values = [
                v
                for v in visible_face_values
                if not np.isnan(v)
            ]


            if visible_face_values:

                pad = 0.15

                ax.set_ylim(
                    min(
                        visible_face_values
                    ) - pad,
                    max(
                        visible_face_values
                    ) + pad
                )


            visible_breathing_values = [
                v
                for v in breathing_temp_smooth
                if not np.isnan(v)
            ]


            if visible_breathing_values:

                pad = 0.15

                ax_breath.set_ylim(
                    min(
                        visible_breathing_values
                    ) - pad,
                    max(
                        visible_breathing_values
                    ) + pad
                )


            fig.canvas.draw_idle()

            fig.canvas.flush_events()

            plt.pause(
                0.001
            )


        # ====================================================
        # DISPLAY TEMPERATURE ON VIDEO
        # ====================================================

        cv2.putText(
            display_frame,
            f"Forehead: "
            f"{forehead_temp_s:.2f} C",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            255,
            2
        )

        cv2.putText(
            display_frame,
            f"Left cheek: "
            f"{left_cheek_temp_s:.2f} C",
            (10, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            255,
            2
        )

        cv2.putText(
            display_frame,
            f"Right cheek: "
            f"{right_cheek_temp_s:.2f} C",
            (10, 71),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            255,
            2
        )

        cv2.putText(
            display_frame,
            f"Breathing: "
            f"{breathing_temp_s:.2f} C",
            (10, 94),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            255,
            2
        )


    # ========================================================
    # CSV
    # ========================================================

    csv_writer.writerow([

        frame_idx,

        round(
            time_sec,
            3
        ),

        (
            None
            if np.isnan(forehead_temp)
            else round(
                forehead_temp,
                3
            )
        ),

        (
            None
            if np.isnan(forehead_temp_s)
            else round(
                forehead_temp_s,
                3
            )
        ),

        (
            None
            if np.isnan(left_cheek_temp)
            else round(
                left_cheek_temp,
                3
            )
        ),

        (
            None
            if np.isnan(left_cheek_temp_s)
            else round(
                left_cheek_temp_s,
                3
            )
        ),

        (
            None
            if np.isnan(right_cheek_temp)
            else round(
                right_cheek_temp,
                3
            )
        ),

        (
            None
            if np.isnan(right_cheek_temp_s)
            else round(
                right_cheek_temp_s,
                3
            )
        ),

        (
            None
            if np.isnan(breathing_temp)
            else round(
                breathing_temp,
                3
            )
        ),

        (
            None
            if np.isnan(breathing_temp_s)
            else round(
                breathing_temp_s,
                3
            )
        ),

        (
            None
            if forehead_baseline is None
            else round(
                forehead_baseline,
                3
            )
        ),

        (
            None
            if left_cheek_baseline is None
            else round(
                left_cheek_baseline,
                3
            )
        ),

        (
            None
            if right_cheek_baseline is None
            else round(
                right_cheek_baseline,
                3
            )
        ),

        (
            None
            if np.isnan(forehead_change)
            else round(
                forehead_change,
                3
            )
        ),

        (
            None
            if np.isnan(left_cheek_change)
            else round(
                left_cheek_change,
                3
            )
        ),

        (
            None
            if np.isnan(right_cheek_change)
            else round(
                right_cheek_change,
                3
            )
        ),

        forehead_status,

        left_cheek_status,

        right_cheek_status
    ])


    # ========================================================
    # VIDEO WINDOW
    # ========================================================

    if SHOW_VIDEO_WINDOW:

        cv2.imshow(
            "TC001 - ROI Temperature",
            display_frame
        )

        if (
            cv2.waitKey(1)
            & 0xFF
            == ord("q")
        ):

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

print(
    "RECORDING COMPLETE"
)

print()

print(
    "CSV saved to:"
)

print(
    os.path.abspath(
        OUTPUT_CSV_PATH
    )
)

print()

print(
    "BASELINES"
)

if forehead_baseline is not None:

    print(
        f"Forehead   : "
        f"{forehead_baseline:.2f} °C"
    )

else:

    print(
        "Forehead   : Not available"
    )


if left_cheek_baseline is not None:

    print(
        f"Left cheek : "
        f"{left_cheek_baseline:.2f} °C"
    )

else:

    print(
        "Left cheek : Not available"
    )


if right_cheek_baseline is not None:

    print(
        f"Right cheek: "
        f"{right_cheek_baseline:.2f} °C"
    )

else:

    print(
        "Right cheek: Not available"
    )

print()

print(
    f"Red threshold: "
    f"{BASELINE_CHANGE_THRESHOLD:.2f} °C"
)

print("=" * 70)


# ============================================================
# FINAL GRAPH
# ============================================================

plt.ioff()


if len(time_data) == 0:

    print(
        "No temperature data was recorded."
    )

else:

    # ========================================================
    # CREATE FOUR SEPARATE GRAPH BOXES
    # ========================================================

    fig_final, (
        ax_forehead,
        ax_left,
        ax_right,
        ax_breathing
    ) = plt.subplots(
        4,
        1,
        figsize=(14, 12)
    )


    plt.subplots_adjust(
        left=0.08,
        right=0.97,
        top=0.96,
        bottom=0.16,
        hspace=0.55
    )


    # ========================================================
    # FUNCTION FOR FINAL RED/BLUE GRAPH
    # ========================================================

    def plot_baseline_graph(
        ax_plot,
        times,
        values,
        baseline,
        title
    ):

        """
        Draw complete ROI history.

        BLUE:
            within 0.5 C of baseline

        RED:
            >= 0.5 C away from baseline
        """

        if baseline is None:

            ax_plot.plot(
                times,
                values,
                color="blue"
            )

        else:

            for i in range(
                1,
                len(times)
            ):

                y1 = values[i - 1]

                y2 = values[i]


                # Skip invalid values

                if (
                    np.isnan(y1)
                    or np.isnan(y2)
                ):

                    continue


                # Calculate baseline difference

                change_previous = abs(
                    y1
                    - baseline
                )

                change_current = abs(
                    y2
                    - baseline
                )


                # =================================================
                # RED if the segment touches a region
                # that is >= 0.5 C from baseline.
                # =================================================

                if (
                    change_previous
                    >= BASELINE_CHANGE_THRESHOLD
                    or
                    change_current
                    >= BASELINE_CHANGE_THRESHOLD
                ):

                    segment_color = "red"

                else:

                    segment_color = "blue"


                ax_plot.plot(
                    [
                        times[i - 1],
                        times[i]
                    ],
                    [
                        y1,
                        y2
                    ],
                    color=segment_color
                )


        # ====================================================
        # BASELINE
        # ====================================================

        if baseline is not None:

            ax_plot.axhline(
                baseline,
                linestyle="--",
                label=(
                    f"Baseline = "
                    f"{baseline:.2f} °C"
                )
            )


            # =================================================
            # +0.5 C threshold
            # =================================================

            ax_plot.axhline(
                baseline
                + BASELINE_CHANGE_THRESHOLD,
                linestyle=":"
            )


            # =================================================
            # -0.5 C threshold
            # =================================================

            ax_plot.axhline(
                baseline
                - BASELINE_CHANGE_THRESHOLD,
                linestyle=":"
            )


        ax_plot.set_title(
            title
        )

        ax_plot.set_xlabel(
            "Time (s)"
        )

        ax_plot.set_ylabel(
            "Temperature (°C)"
        )

        ax_plot.grid(
            True,
            alpha=0.3
        )

        if baseline is not None:

            ax_plot.legend(
                loc="upper right"
            )


    # ========================================================
    # FOREHEAD FINAL GRAPH
    # ========================================================

    plot_baseline_graph(
        ax_forehead,
        time_data,
        forehead_temp_smooth,
        forehead_baseline,
        "Forehead Temperature"
    )


    # ========================================================
    # LEFT CHEEK FINAL GRAPH
    # ========================================================

    plot_baseline_graph(
        ax_left,
        time_data,
        left_cheek_temp_smooth,
        left_cheek_baseline,
        "Left Cheek Temperature"
    )


    # ========================================================
    # RIGHT CHEEK FINAL GRAPH
    # ========================================================

    plot_baseline_graph(
        ax_right,
        time_data,
        right_cheek_temp_smooth,
        right_cheek_baseline,
        "Right Cheek Temperature"
    )


    # ========================================================
    # BREATHING FINAL GRAPH
    # ========================================================

    ax_breathing.plot(
        time_data,
        breathing_temp_smooth,
        color="blue",
        label="Breathing ROI"
    )


    ax_breathing.set_title(
        "Breathing Temperature"
    )

    ax_breathing.set_xlabel(
        "Time (s)"
    )

    ax_breathing.set_ylabel(
        "Temperature (°C)"
    )

    ax_breathing.grid(
        True,
        alpha=0.3
    )

    ax_breathing.legend(
        loc="upper right"
    )


    # ========================================================
    # FINAL GRAPH SCROLLING
    # ========================================================

    total_time = max(
        time_data
    )


    visible_window = min(
        FINAL_VIEW_WINDOW_SEC,
        total_time
    )


    if visible_window <= 0:

        visible_window = 1.0


    # Initial view

    ax_forehead.set_xlim(
        0,
        visible_window
    )

    ax_left.set_xlim(
        0,
        visible_window
    )

    ax_right.set_xlim(
        0,
        visible_window
    )

    ax_breathing.set_xlim(
        0,
        visible_window
    )


    # ========================================================
    # SLIDER
    # ========================================================

    slider_ax = fig_final.add_axes(
        [
            0.12,
            0.05,
            0.76,
            0.035
        ]
    )


    max_scroll = max(
        0,
        total_time
        - visible_window
    )


    scroll_slider = Slider(
        ax=slider_ax,
        label="Time",
        valmin=0,
        valmax=max_scroll,
        valinit=0,
        valstep=0.1
    )


    # ========================================================
    # SLIDER UPDATE FUNCTION
    # ========================================================

    def update_scroll(val):

        start_time = (
            scroll_slider.val
        )

        end_time = (
            start_time
            + visible_window
        )


        ax_forehead.set_xlim(
            start_time,
            end_time
        )

        ax_left.set_xlim(
            start_time,
            end_time
        )

        ax_right.set_xlim(
            start_time,
            end_time
        )

        ax_breathing.set_xlim(
            start_time,
            end_time
        )


        fig_final.canvas.draw_idle()


    scroll_slider.on_changed(
        update_scroll
    )


    # ========================================================
    # MOUSE WHEEL
    # ========================================================

    def mouse_scroll(event):

        if event.inaxes not in [
            ax_forehead,
            ax_left,
            ax_right,
            ax_breathing
        ]:

            return


        if event.button == "up":

            new_value = (
                scroll_slider.val
                + visible_window * 0.1
            )

        elif event.button == "down":

            new_value = (
                scroll_slider.val
                - visible_window * 0.1
            )

        else:

            return


        new_value = max(
            0,
            min(
                new_value,
                max_scroll
            )
        )


        scroll_slider.set_val(
            new_value
        )


    fig_final.canvas.mpl_connect(
        "scroll_event",
        mouse_scroll
    )


    # ========================================================
    # SHOW FINAL GRAPH
    # ========================================================

    plt.show()
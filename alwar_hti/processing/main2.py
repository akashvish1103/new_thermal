
# ============================================================
# main_for_llm_input.py
#
# PURPOSE
# ============================================================
#
# Compare facial temperature variation between:
#
#   1. PASSIVE video
#   2. HDRS video
#
# PASSIVE is used as the baseline.
#
# Main analysis:
#
#   HDRS mean temperature - PASSIVE mean temperature
#
# The script generates:
#
#   1. Frame-level CSV for PASSIVE
#   2. Frame-level CSV for HDRS
#   3. Summary statistics
#   4. Passive vs HDRS comparison
#   5. Temperature change (HDRS - Passive)
#   6. Percentage temperature change
#   7. SD / variability comparison
#   8. 10-segment temporal analysis
#   9. Key findings
#  10. LLM_input_summary.txt
#  11. LLM_input.json
#  12. Excel workbook
#  13. Graphs
#
# IMPORTANT
# ------------------------------------------------------------
# Face/ROI coordinates are obtained from transformed image.
#
# Temperature pixels are ALWAYS extracted from the ORIGINAL
# grayscale image because the calibration is based on raw
# grayscale pixel values.
# ============================================================


import os
import csv
import json

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mediapipe as mp

import utilities as ut
import utility_linear_mapping as ulm


# ============================================================
# USER SETTINGS
# ============================================================

# PASSIVE_VIDEO = (
#     r"E:\sorted_data\87\Passive_Trimmed"
#     r"\PASSIVE_Q01_to_Q05_30_40.mp4"
# )

PASSIVE_VIDEO = r"E:\sorted_data\44\Passive_Trimmed\PASSIVE_Q01_to_Q05_25_40.mp4"


# HDRS_VIDEO = (
#     r"E:\sorted_data\87_HDRS_Trimmed"
#     r"\HDRS_Q01_to_Q03_32_39.mp4"
# )

HDRS_VIDEO = r"E:\sorted_data\44_HDRS_Trimmed\HDRS_Q01_to_Q03_25_40.mp4"

OUTPUT_DIR = (
    r"E:\sorted_data\44\temperature_report"
)


# ------------------------------------------------------------
# IMPORTANT:
# Your actual PASSIVE file is Q01_to_Q05.
#
# Therefore the script uses Q1-Q5 as the PASSIVE baseline.
#
# If you later provide a Q1-Q4-only video, change:
#
#     PASSIVE_LABEL = "Passive Q1-Q4"
#
# ------------------------------------------------------------

PASSIVE_LABEL = "Passive Q1-Q5"
HDRS_LABEL = "HDRS Q1-Q3"


# ------------------------------------------------------------
# Display
# ------------------------------------------------------------

SHOW_VIDEO = False
QUIT_KEY = ord("q")


# ------------------------------------------------------------
# Temporal analysis
# ------------------------------------------------------------

N_TEMPORAL_SEGMENTS = 10


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# ROI NAMES
# ============================================================

ROI_NAMES = [
    "breathing",
    "forehead",
    "cheek_L",
    "cheek_R",
    "eye_L",
    "eye_R",
    "nose"
]


# ============================================================
# STATISTICS STORED FOR EACH ROI
# ============================================================

STAT_SUFFIXES = [
    "count",

    "mean_px",
    "std_px",
    "min_px",
    "max_px",
    "median_px",

    "mean_temp",
    "std_temp",
    "min_temp",
    "max_temp",
    "median_temp"
]


# ============================================================
# MEDIAPIPE FACE MESH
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
# EMA LANDMARK SMOOTHER
# ============================================================

class LandmarkEMASmoother:

    def __init__(
        self,
        alpha=0.4,
        num_landmarks=478
    ):

        self.alpha = alpha
        self.num_landmarks = num_landmarks
        self.prev = None


    def smooth(
        self,
        face_landmarks
    ):

        raw = np.array(
            [
                [
                    lm.x,
                    lm.y,
                    lm.z
                ]
                for lm in face_landmarks.landmark
            ],
            dtype=np.float64
        )


        if (
            self.prev is None
            or self.prev.shape != raw.shape
        ):

            self.prev = raw.copy()

        else:

            self.prev = (
                self.alpha * raw
                +
                (1 - self.alpha) * self.prev
            )


        for i, lm in enumerate(
            face_landmarks.landmark
        ):

            lm.x = float(
                self.prev[i, 0]
            )

            lm.y = float(
                self.prev[i, 1]
            )

            lm.z = float(
                self.prev[i, 2]
            )


        return face_landmarks


    def reset(self):

        self.prev = None


# ============================================================
# ROI PIXEL EXTRACTION
# ============================================================

def extract_pixels(
    image,
    shape_type,
    geometry
):

    """
    Extract raw grayscale pixels from ROI.

    IMPORTANT:
    This function operates on the ORIGINAL grayscale
    thermal image, NOT the transformed image.
    """

    h, w = image.shape[:2]


    # --------------------------------------------------------
    # BOX ROI
    # --------------------------------------------------------

    if shape_type == "box":

        top_left, bottom_right = geometry


        x1 = int(top_left[0])
        y1 = int(top_left[1])

        x2 = int(bottom_right[0])
        y2 = int(bottom_right[1])


        x1, x2 = sorted(
            (
                max(0, min(x1, w)),
                max(0, min(x2, w))
            )
        )


        y1, y2 = sorted(
            (
                max(0, min(y1, h)),
                max(0, min(y2, h))
            )
        )


        if (
            x2 <= x1
            or y2 <= y1
        ):

            return np.array(
                [],
                dtype=image.dtype
            )


        return image[
            y1:y2,
            x1:x2
        ].flatten()


    # --------------------------------------------------------
    # POLYGON ROI
    # --------------------------------------------------------

    elif shape_type == "polygon":

        pts = np.array(
            [
                [
                    int(p[0]),
                    int(p[1])
                ]
                for p in geometry
            ],
            dtype=np.int32
        )


        mask = np.zeros(
            (h, w),
            dtype=np.uint8
        )


        cv2.fillPoly(
            mask,
            [pts],
            255
        )


        return image[
            mask == 255
        ].flatten()


    else:

        raise ValueError(
            f"Unknown ROI shape type: {shape_type}"
        )


# ============================================================
# PIXEL + TEMPERATURE STATISTICS
# ============================================================

def pixel_and_temp_stats(
    pixel_array,
    min_temp,
    max_temp,
    first_pixel,
    last_pixel
):

    """
    Convert raw ROI pixels to temperature and calculate
    pixel + temperature statistics.
    """

    if pixel_array.size == 0:

        return {
            "count": 0,

            "mean_px": np.nan,
            "std_px": np.nan,
            "min_px": np.nan,
            "max_px": np.nan,
            "median_px": np.nan,

            "mean_temp": np.nan,
            "std_temp": np.nan,
            "min_temp": np.nan,
            "max_temp": np.nan,
            "median_temp": np.nan
        }


    px = pixel_array.astype(
        np.float64
    )


    # --------------------------------------------------------
    # PIXEL → TEMPERATURE
    # --------------------------------------------------------

    temp = ulm.map_pixel_to_temperature(
        px,
        min_temp,
        max_temp,
        first_pixel,
        last_pixel
    )


    return {

        "count": int(
            px.size
        ),

        # Pixel statistics
        "mean_px": float(
            np.mean(px)
        ),

        "std_px": float(
            np.std(px)
        ),

        "min_px": float(
            np.min(px)
        ),

        "max_px": float(
            np.max(px)
        ),

        "median_px": float(
            np.median(px)
        ),

        # Temperature statistics
        "mean_temp": float(
            np.mean(temp)
        ),

        "std_temp": float(
            np.std(temp)
        ),

        "min_temp": float(
            np.min(temp)
        ),

        "max_temp": float(
            np.max(temp)
        ),

        "median_temp": float(
            np.median(temp)
        )
    }


# ============================================================
# GET VIDEO CALIBRATION
# ============================================================

def get_video_calibration(
    video_path
):

    print(
        "\nReading temperature calibration..."
    )


    pixel_column = (
        ulm.get_one_pixel_column(
            video_path
        )
    )


    if (
        pixel_column is None
        or len(pixel_column) == 0
    ):

        raise RuntimeError(
            "Could not extract calibration "
            "pixel column from:\n"
            f"{video_path}"
        )


    (
        min_temp,
        max_temp,
        first_pixel,
        last_pixel
    ) = (
        ulm
        .get_first_last_element_from_OnePixelColumn_AND_min_max_from_filename(
            pixel_column,
            video_path
        )
    )


    print(
        f"Calibration: "
        f"{min_temp}°C → {max_temp}°C"
    )


    print(
        f"Legend pixels: "
        f"{first_pixel} → {last_pixel}"
    )


    return (
        min_temp,
        max_temp,
        first_pixel,
        last_pixel
    )


# ============================================================
# CSV FIELD NAMES
# ============================================================

CSV_FIELDNAMES = [
    "frame_number",
    "time_sec",
    "face_detected"
]


for roi in ROI_NAMES:

    for suffix in STAT_SUFFIXES:

        CSV_FIELDNAMES.append(
            f"{roi}_{suffix}"
        )


# ============================================================
# PROCESS ONE VIDEO
# ============================================================

def process_video(
    video_path,
    video_name
):

    print("\n")
    print("=" * 80)
    print(
        f"PROCESSING: {video_name}"
    )
    print("=" * 80)


    print(
        f"\nVideo:\n{video_path}"
    )


    # --------------------------------------------------------
    # CHECK VIDEO
    # --------------------------------------------------------

    if not os.path.exists(
        video_path
    ):

        raise FileNotFoundError(
            f"Video does not exist:\n"
            f"{video_path}"
        )


    # --------------------------------------------------------
    # CALIBRATION
    # --------------------------------------------------------

    (
        min_temp,
        max_temp,
        first_pixel,
        last_pixel
    ) = get_video_calibration(
        video_path
    )


    # --------------------------------------------------------
    # OPEN VIDEO
    # --------------------------------------------------------

    cap = cv2.VideoCapture(
        video_path
    )


    if not cap.isOpened():

        raise RuntimeError(
            f"Could not open video:\n"
            f"{video_path}"
        )


    fps = cap.get(
        cv2.CAP_PROP_FPS
    )


    if fps <= 0:

        print(
            "WARNING: FPS could not be read."
        )

        fps = 25.0

        print(
            "Using fallback FPS = 25"
        )


    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )


    duration = (
        total_frames / fps
        if fps > 0
        else 0
    )


    print(
        f"\nFPS          : {fps:.3f}"
    )

    print(
        f"Total frames : {total_frames}"
    )

    print(
        f"Duration     : {duration:.2f} sec"
    )


    # --------------------------------------------------------
    # LANDMARK SMOOTHER
    # --------------------------------------------------------

    landmark_smoother = (
        LandmarkEMASmoother(
            alpha=0.4
        )
    )


    # --------------------------------------------------------
    # OUTPUT CSV
    # --------------------------------------------------------

    csv_path = os.path.join(
        OUTPUT_DIR,
        f"{video_name}_frame_level.csv"
    )


    frame_number = -1

    processed_frames = 0
    face_detected_frames = 0


    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as log_file:

        csv_writer = csv.DictWriter(
            log_file,
            fieldnames=CSV_FIELDNAMES
        )

        csv_writer.writeheader()


        # ====================================================
        # FRAME LOOP
        # ====================================================

        while True:

            ret, frame = cap.read()


            if not ret:

                break


            frame_number += 1
            processed_frames += 1


            # ------------------------------------------------
            # TIME
            # ------------------------------------------------

            time_sec = (
                frame_number / fps
            )


            # ------------------------------------------------
            # INITIALIZE ROW
            # ------------------------------------------------

            row = {

                "frame_number":
                    frame_number,

                "time_sec":
                    round(
                        time_sec,
                        3
                    ),

                "face_detected":
                    False
            }


            # Empty ROI values

            for roi in ROI_NAMES:

                for suffix in STAT_SUFFIXES:

                    row[
                        f"{roi}_{suffix}"
                    ] = ""


            # ------------------------------------------------
            # ORIGINAL GRAYSCALE IMAGE
            # ------------------------------------------------

            grey = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )


            # ------------------------------------------------
            # TRANSFORMED IMAGE
            #
            # ONLY USED FOR MEDIAPIPE
            # ------------------------------------------------

            transformed_grey = (
                ut.get_transformed_image(
                    grey
                )
            )


            # ------------------------------------------------
            # MEDIAPIPE INPUT
            # ------------------------------------------------

            rgb = cv2.cvtColor(
                transformed_grey,
                cv2.COLOR_GRAY2RGB
            )


            results = face_mesh.process(
                rgb
            )


            # =================================================
            # FACE DETECTED
            # =================================================

            if results.multi_face_landmarks:

                row[
                    "face_detected"
                ] = True

                face_detected_frames += 1


                for face_landmarks in (
                    results.multi_face_landmarks
                ):

                    # ----------------------------------------
                    # EMA SMOOTHING
                    # ----------------------------------------

                    face_landmarks = (
                        landmark_smoother.smooth(
                            face_landmarks
                        )
                    )


                    # ----------------------------------------
                    # ROI COORDINATES
                    # ----------------------------------------

                    (
                        top_left_cords,
                        bottom_right_cords,
                        got_frame
                    ) = (
                        ut.get_breathing_roi_cords(
                            transformed_grey,
                            face_landmarks
                        )
                    )


                    (
                        polygon_points,
                        _mean_pixel_unused,
                        got_frame
                    ) = (
                        ut.get_forhead_poly_coords(
                            transformed_grey,
                            face_landmarks
                        )
                    )


                    (
                        cheek_left_pts,
                        cheek_right_pts,
                        got_frame
                    ) = (
                        ut.get_cheeks_coordinates(
                            transformed_grey,
                            face_landmarks,
                            [],
                            []
                        )
                    )


                    (
                        eye_tl,
                        eye_br,
                        eye_tr,
                        eye_bl,
                        got_frame
                    ) = (
                        ut.get_eyes_coordinates(
                            transformed_grey,
                            face_landmarks
                        )
                    )


                    (
                        nose_tl,
                        nose_br,
                        got_frame
                    ) = (
                        ut.get_nose_tip_coordinates(
                            transformed_grey,
                            face_landmarks
                        )
                    )


                    # ----------------------------------------
                    # ROI GEOMETRY
                    # ----------------------------------------

                    roi_geometry = {

                        "breathing": (
                            "box",
                            (
                                top_left_cords,
                                bottom_right_cords
                            )
                        ),

                        "forehead": (
                            "polygon",
                            polygon_points
                        ),

                        "cheek_L": (
                            "polygon",
                            cheek_left_pts
                        ),

                        "cheek_R": (
                            "polygon",
                            cheek_right_pts
                        ),

                        "eye_L": (
                            "box",
                            (
                                eye_tl,
                                eye_br
                            )
                        ),

                        "eye_R": (
                            "box",
                            (
                                eye_tr,
                                eye_bl
                            )
                        ),

                        "nose": (
                            "box",
                            (
                                nose_tl,
                                nose_br
                            )
                        )
                    }


                    # =========================================
                    # PROCESS EACH ROI
                    # =========================================

                    for roi_name, (
                        shape_type,
                        geometry
                    ) in roi_geometry.items():

                        try:

                            # --------------------------------
                            # IMPORTANT:
                            #
                            # ORIGINAL GREY IMAGE
                            #
                            # NOT transformed_grey
                            # --------------------------------

                            pixels = (
                                extract_pixels(
                                    grey,
                                    shape_type,
                                    geometry
                                )
                            )


                            stats = (
                                pixel_and_temp_stats(
                                    pixels,
                                    min_temp,
                                    max_temp,
                                    first_pixel,
                                    last_pixel
                                )
                            )


                            # --------------------------------
                            # WRITE STATISTICS
                            # --------------------------------

                            for suffix in (
                                STAT_SUFFIXES
                            ):

                                value = (
                                    stats[suffix]
                                )


                                if (
                                    isinstance(
                                        value,
                                        float
                                    )
                                    and
                                    np.isnan(value)
                                ):

                                    row[
                                        f"{roi_name}_{suffix}"
                                    ] = ""


                                else:

                                    if isinstance(
                                        value,
                                        float
                                    ):

                                        value = round(
                                            value,
                                            4
                                        )


                                    row[
                                        f"{roi_name}_{suffix}"
                                    ] = value


                        except Exception as e:

                            print(
                                f"ROI ERROR | "
                                f"frame={frame_number} | "
                                f"ROI={roi_name} | "
                                f"{e}"
                            )


                    # ----------------------------------------
                    # CONSOLE PREVIEW
                    # ----------------------------------------

                    if (
                        frame_number % 100
                        == 0
                    ):

                        nose_value = (
                            row.get(
                                "nose_mean_temp",
                                ""
                            )
                        )

                        forehead_value = (
                            row.get(
                                "forehead_mean_temp",
                                ""
                            )
                        )


                        print(
                            f"Frame "
                            f"{frame_number:6d} | "
                            f"Time "
                            f"{time_sec:8.2f}s | "
                            f"Nose = "
                            f"{nose_value} °C | "
                            f"Forehead = "
                            f"{forehead_value} °C"
                        )


            else:

                # --------------------------------------------
                # FACE LOST
                # --------------------------------------------

                landmark_smoother.reset()


            # =================================================
            # WRITE CSV
            # =================================================

            csv_writer.writerow(
                row
            )


            # =================================================
            # OPTIONAL DISPLAY
            # =================================================

            if SHOW_VIDEO:

                cv2.imshow(
                    "Original Thermal Frame",
                    frame
                )

                cv2.imshow(
                    "Transformed Frame",
                    transformed_grey
                )


                key = (
                    cv2.waitKey(1)
                    & 0xFF
                )


                if key == QUIT_KEY:

                    print(
                        "\nProcessing stopped "
                        "by user."
                    )

                    break


    # --------------------------------------------------------
    # CLEANUP
    # --------------------------------------------------------

    cap.release()


    print(
        "\nProcessing complete."
    )


    print(
        f"Frames processed       : "
        f"{processed_frames}"
    )


    print(
        f"Frames with face       : "
        f"{face_detected_frames}"
    )


    if processed_frames > 0:

        detection_rate = (
            face_detected_frames
            /
            processed_frames
        ) * 100


        print(
            f"Face detection rate    : "
            f"{detection_rate:.2f}%"
        )

    else:

        detection_rate = 0.0


    print(
        f"Frame-level CSV saved:\n"
        f"{csv_path}"
    )


    # --------------------------------------------------------
    # READ CSV BACK
    # --------------------------------------------------------

    df = pd.read_csv(
        csv_path
    )


    # Store video metadata as attributes
    df.attrs["fps"] = float(fps)
    df.attrs["total_frames"] = int(
        processed_frames
    )
    df.attrs["duration_sec"] = float(
        duration
    )
    df.attrs["face_detected_frames"] = int(
        face_detected_frames
    )
    df.attrs["face_detection_rate"] = float(
        detection_rate
    )
    df.attrs["min_temp"] = float(
        min_temp
    )
    df.attrs["max_temp"] = float(
        max_temp
    )
    df.attrs["first_pixel"] = float(
        first_pixel
    )
    df.attrs["last_pixel"] = float(
        last_pixel
    )


    return df


# ============================================================
# SUMMARY STATISTICS
# ============================================================

def calculate_summary(
    df,
    condition
):

    rows = []


    for roi in ROI_NAMES:

        column = (
            f"{roi}_mean_temp"
        )


        if column not in df.columns:

            continue


        values = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()


        if len(values) == 0:

            continue


        rows.append({

            "condition":
                condition,

            "ROI":
                roi,

            "n_frames":
                len(values),

            "mean_temp_C":
                values.mean(),

            "std_temp_C":
                values.std(),

            "min_temp_C":
                values.min(),

            "max_temp_C":
                values.max(),

            "range_temp_C":
                (
                    values.max()
                    -
                    values.min()
                ),

            "median_temp_C":
                values.median()
        })


    return pd.DataFrame(
        rows
    )


# ============================================================
# TEMPORAL SEGMENT ANALYSIS
# ============================================================

def calculate_temporal_segments(
    df,
    condition,
    n_segments=10
):

    """
    Divide each video into equal normalized time segments.

    Example for 10 segments:

        0-10%
        10-20%
        ...
        90-100%

    Calculate mean temperature and SD for every ROI
    within every segment.
    """

    result_rows = []


    if (
        df.empty
        or "time_sec" not in df.columns
    ):

        return pd.DataFrame()


    time_values = pd.to_numeric(
        df["time_sec"],
        errors="coerce"
    )


    valid_time = (
        time_values.dropna()
    )


    if len(valid_time) == 0:

        return pd.DataFrame()


    start_time = (
        valid_time.min()
    )

    end_time = (
        valid_time.max()
    )


    if end_time == start_time:

        return pd.DataFrame()


    normalized_time = (
        (time_values - start_time)
        /
        (end_time - start_time)
    ) * 100


    temp_df = df.copy()

    temp_df[
        "_normalized_time"
    ] = normalized_time


    for segment_index in range(
        n_segments
    ):

        segment_start = (
            segment_index
            *
            100
            /
            n_segments
        )

        segment_end = (
            (segment_index + 1)
            *
            100
            /
            n_segments
        )


        if segment_index == (
            n_segments - 1
        ):

            mask = (
                temp_df[
                    "_normalized_time"
                ]
                >= segment_start
            ) & (
                temp_df[
                    "_normalized_time"
                ]
                <= segment_end
            )

        else:

            mask = (
                temp_df[
                    "_normalized_time"
                ]
                >= segment_start
            ) & (
                temp_df[
                    "_normalized_time"
                ]
                < segment_end
            )


        segment_df = (
            temp_df.loc[mask]
        )


        for roi in ROI_NAMES:

            column = (
                f"{roi}_mean_temp"
            )


            if column not in (
                segment_df.columns
            ):

                continue


            values = pd.to_numeric(
                segment_df[column],
                errors="coerce"
            ).dropna()


            if len(values) == 0:

                continue


            result_rows.append({

                "condition":
                    condition,

                "segment":
                    segment_index + 1,

                "segment_start_percent":
                    segment_start,

                "segment_end_percent":
                    segment_end,

                "ROI":
                    roi,

                "n_frames":
                    len(values),

                "mean_temp_C":
                    values.mean(),

                "std_temp_C":
                    values.std(),

                "min_temp_C":
                    values.min(),

                "max_temp_C":
                    values.max()
            })


    return pd.DataFrame(
        result_rows
    )


# ============================================================
# RUN BOTH VIDEOS
# ============================================================

print("\n")
print("#" * 80)
print("# STARTING THERMAL ANALYSIS")
print("#" * 80)


passive_df = process_video(
    PASSIVE_VIDEO,
    "Q1_Q5_PASSIVE"
)


hdrs_df = process_video(
    HDRS_VIDEO,
    "Q1_Q3_HDRS"
)


# ============================================================
# CALCULATE SUMMARY
# ============================================================

passive_summary = (
    calculate_summary(
        passive_df,
        "Passive"
    )
)


hdrs_summary = (
    calculate_summary(
        hdrs_df,
        "HDRS_Q1_Q3"
    )
)


# ============================================================
# MERGE PASSIVE + HDRS
# ============================================================

comparison = pd.merge(
    passive_summary,
    hdrs_summary,
    on="ROI",
    suffixes=(
        "_passive",
        "_hdrs"
    )
)


# ============================================================
# TEMPERATURE CHANGE
#
# HDRS - PASSIVE
# ============================================================

comparison[
    "delta_mean_temp_C"
] = (
    comparison[
        "mean_temp_C_hdrs"
    ]
    -
    comparison[
        "mean_temp_C_passive"
    ]
)


# ============================================================
# ABSOLUTE TEMPERATURE CHANGE
# ============================================================

comparison[
    "absolute_delta_temp_C"
] = (
    comparison[
        "delta_mean_temp_C"
    ].abs()
)


# ============================================================
# PERCENTAGE TEMPERATURE CHANGE
# ============================================================

comparison[
    "percent_change_mean_temp"
] = np.where(

    comparison[
        "mean_temp_C_passive"
    ] != 0,

    (
        comparison[
            "delta_mean_temp_C"
        ]
        /
        comparison[
            "mean_temp_C_passive"
        ]
    ) * 100,

    np.nan
)


# ============================================================
# STANDARD DEVIATION CHANGE
# ============================================================

comparison[
    "delta_SD_C"
] = (
    comparison[
        "std_temp_C_hdrs"
    ]
    -
    comparison[
        "std_temp_C_passive"
    ]
)


# ============================================================
# ABSOLUTE SD CHANGE
# ============================================================

comparison[
    "absolute_delta_SD_C"
] = (
    comparison[
        "delta_SD_C"
    ].abs()
)


# ============================================================
# PERCENTAGE SD CHANGE
# ============================================================

comparison[
    "percent_change_SD"
] = np.where(

    comparison[
        "std_temp_C_passive"
    ] != 0,

    (
        comparison[
            "delta_SD_C"
        ]
        /
        comparison[
            "std_temp_C_passive"
        ]
    ) * 100,

    np.nan
)


# ============================================================
# SORT BY TEMPERATURE CHANGE
# ============================================================

comparison_sorted = (
    comparison
    .sort_values(
        "delta_mean_temp_C",
        ascending=False
    )
    .reset_index(drop=True)
)


# ============================================================
# KEY FINDINGS
# ============================================================

largest_increase_row = (
    comparison.loc[
        comparison[
            "delta_mean_temp_C"
        ].idxmax()
    ]
)


largest_decrease_row = (
    comparison.loc[
        comparison[
            "delta_mean_temp_C"
        ].idxmin()
    ]
)


largest_absolute_change_row = (
    comparison.loc[
        comparison[
            "absolute_delta_temp_C"
        ].idxmax()
    ]
)


largest_SD_increase_row = (
    comparison.loc[
        comparison[
            "delta_SD_C"
        ].idxmax()
    ]
)


largest_SD_decrease_row = (
    comparison.loc[
        comparison[
            "delta_SD_C"
        ].idxmin()
    ]
)


n_increased = int(
    (
        comparison[
            "delta_mean_temp_C"
        ] > 0
    ).sum()
)


n_decreased = int(
    (
        comparison[
            "delta_mean_temp_C"
        ] < 0
    ).sum()
)


n_no_change = int(
    (
        comparison[
            "delta_mean_temp_C"
        ] == 0
    ).sum()
)


# ============================================================
# SAVE BASIC SUMMARY
# ============================================================

summary_path = os.path.join(
    OUTPUT_DIR,
    "temperature_summary_both_videos.csv"
)


combined_summary = pd.concat(
    [
        passive_summary,
        hdrs_summary
    ],
    ignore_index=True
)


combined_summary.to_csv(
    summary_path,
    index=False
)


# ============================================================
# SAVE MAIN COMPARISON
# ============================================================

comparison_path = os.path.join(
    OUTPUT_DIR,
    "passive_vs_hdrs_temperature_comparison.csv"
)


comparison.to_csv(
    comparison_path,
    index=False
)


# ============================================================
# TEMPORAL ANALYSIS
# ============================================================

passive_temporal = (
    calculate_temporal_segments(
        passive_df,
        "Passive",
        N_TEMPORAL_SEGMENTS
    )
)


hdrs_temporal = (
    calculate_temporal_segments(
        hdrs_df,
        "HDRS_Q1_Q3",
        N_TEMPORAL_SEGMENTS
    )
)


temporal_comparison = pd.merge(

    passive_temporal,

    hdrs_temporal,

    on=[
        "segment",
        "segment_start_percent",
        "segment_end_percent",
        "ROI"
    ],

    suffixes=(
        "_passive",
        "_hdrs"
    )
)


if not temporal_comparison.empty:

    temporal_comparison[
        "delta_mean_temp_C"
    ] = (
        temporal_comparison[
            "mean_temp_C_hdrs"
        ]
        -
        temporal_comparison[
            "mean_temp_C_passive"
        ]
    )


    temporal_comparison[
        "percent_change_mean_temp"
    ] = np.where(

        temporal_comparison[
            "mean_temp_C_passive"
        ] != 0,

        (
            temporal_comparison[
                "delta_mean_temp_C"
            ]
            /
            temporal_comparison[
                "mean_temp_C_passive"
            ]
        ) * 100,

        np.nan
    )


# ============================================================
# SAVE TEMPORAL DATA
# ============================================================

temporal_path = os.path.join(
    OUTPUT_DIR,
    "passive_vs_hdrs_temporal_comparison.csv"
)


temporal_comparison.to_csv(
    temporal_path,
    index=False
)


# ============================================================
# PRINT MAIN RESULTS
# ============================================================

display_columns = [

    "ROI",

    "mean_temp_C_passive",
    "std_temp_C_passive",

    "mean_temp_C_hdrs",
    "std_temp_C_hdrs",

    "delta_mean_temp_C",
    "percent_change_mean_temp",

    "delta_SD_C",
    "percent_change_SD"
]


print("\n")
print("=" * 120)
print(
    "PASSIVE vs HDRS TEMPERATURE COMPARISON"
)
print("=" * 120)


print(
    comparison[
        display_columns
    ]
    .round(4)
    .to_string(
        index=False
    )
)


print("\n")
print("=" * 80)
print("KEY FINDINGS")
print("=" * 80)


print(
    "\nLargest temperature increase:"
)

print(
    f"ROI       : "
    f"{largest_increase_row['ROI']}"
)

print(
    f"Change    : "
    f"{largest_increase_row['delta_mean_temp_C']:+.4f} °C"
)

print(
    f"Passive   : "
    f"{largest_increase_row['mean_temp_C_passive']:.4f} °C"
)

print(
    f"HDRS      : "
    f"{largest_increase_row['mean_temp_C_hdrs']:.4f} °C"
)


print(
    "\nLargest temperature decrease:"
)

print(
    f"ROI       : "
    f"{largest_decrease_row['ROI']}"
)

print(
    f"Change    : "
    f"{largest_decrease_row['delta_mean_temp_C']:+.4f} °C"
)

print(
    f"Passive   : "
    f"{largest_decrease_row['mean_temp_C_passive']:.4f} °C"
)

print(
    f"HDRS      : "
    f"{largest_decrease_row['mean_temp_C_hdrs']:.4f} °C"
)


print(
    "\nLargest absolute temperature change:"
)

print(
    f"ROI       : "
    f"{largest_absolute_change_row['ROI']}"
)

print(
    f"Absolute  : "
    f"{largest_absolute_change_row['absolute_delta_temp_C']:.4f} °C"
)


print(
    "\nLargest increase in temperature variability:"
)

print(
    f"ROI       : "
    f"{largest_SD_increase_row['ROI']}"
)

print(
    f"SD change : "
    f"{largest_SD_increase_row['delta_SD_C']:+.4f} °C"
)


print(
    "\nLargest decrease in temperature variability:"
)

print(
    f"ROI       : "
    f"{largest_SD_decrease_row['ROI']}"
)

print(
    f"SD change : "
    f"{largest_SD_decrease_row['delta_SD_C']:+.4f} °C"
)


print(
    "\nROI temperature direction:"
)

print(
    f"  Increased : {n_increased}/7"
)

print(
    f"  Decreased : {n_decreased}/7"
)

print(
    f"  No change : {n_no_change}/7"
)


# ============================================================
# GRAPH 1
# MEAN TEMPERATURE
# ============================================================

plt.figure(
    figsize=(13, 7)
)


x = np.arange(
    len(ROI_NAMES)
)


width = 0.35


passive_values = []
hdrs_values = []


for roi in ROI_NAMES:

    row = comparison[
        comparison["ROI"] == roi
    ]


    if len(row) > 0:

        passive_values.append(
            row[
                "mean_temp_C_passive"
            ].iloc[0]
        )

        hdrs_values.append(
            row[
                "mean_temp_C_hdrs"
            ].iloc[0]
        )

    else:

        passive_values.append(
            np.nan
        )

        hdrs_values.append(
            np.nan
        )


plt.bar(
    x - width / 2,
    passive_values,
    width,
    label=PASSIVE_LABEL
)


plt.bar(
    x + width / 2,
    hdrs_values,
    width,
    label=HDRS_LABEL
)


plt.xticks(
    x,
    ROI_NAMES,
    rotation=30
)


plt.ylabel(
    "Mean Temperature (°C)"
)


plt.title(
    "Mean ROI Temperature: Passive vs HDRS"
)


plt.legend()


plt.tight_layout()


graph1_path = os.path.join(
    OUTPUT_DIR,
    "01_mean_temperature_passive_vs_hdrs.png"
)


plt.savefig(
    graph1_path,
    dpi=300,
    bbox_inches="tight"
)


plt.close()


# ============================================================
# GRAPH 2
# TEMPERATURE CHANGE
# ============================================================

plt.figure(
    figsize=(13, 7)
)


delta_values = []


for roi in ROI_NAMES:

    row = comparison[
        comparison["ROI"] == roi
    ]


    if len(row) > 0:

        delta_values.append(
            row[
                "delta_mean_temp_C"
            ].iloc[0]
        )

    else:

        delta_values.append(
            np.nan
        )


plt.bar(
    ROI_NAMES,
    delta_values
)


plt.axhline(
    0,
    linewidth=1
)


plt.ylabel(
    "HDRS − Passive Temperature (°C)"
)


plt.title(
    "Temperature Change Relative to Passive Baseline"
)


plt.xticks(
    rotation=30
)


plt.tight_layout()


graph2_path = os.path.join(
    OUTPUT_DIR,
    "02_temperature_change_from_passive_baseline.png"
)


plt.savefig(
    graph2_path,
    dpi=300,
    bbox_inches="tight"
)


plt.close()


# ============================================================
# GRAPH 3
# STANDARD DEVIATION
# ============================================================

plt.figure(
    figsize=(13, 7)
)


passive_sd = []
hdrs_sd = []


for roi in ROI_NAMES:

    row = comparison[
        comparison["ROI"] == roi
    ]


    if len(row) > 0:

        passive_sd.append(
            row[
                "std_temp_C_passive"
            ].iloc[0]
        )

        hdrs_sd.append(
            row[
                "std_temp_C_hdrs"
            ].iloc[0]
        )

    else:

        passive_sd.append(
            np.nan
        )

        hdrs_sd.append(
            np.nan
        )


plt.bar(
    x - width / 2,
    passive_sd,
    width,
    label=PASSIVE_LABEL
)


plt.bar(
    x + width / 2,
    hdrs_sd,
    width,
    label=HDRS_LABEL
)


plt.xticks(
    x,
    ROI_NAMES,
    rotation=30
)


plt.ylabel(
    "Temperature SD (°C)"
)


plt.title(
    "Temperature Variability: Passive vs HDRS"
)


plt.legend()


plt.tight_layout()


graph3_path = os.path.join(
    OUTPUT_DIR,
    "03_temperature_SD_passive_vs_hdrs.png"
)


plt.savefig(
    graph3_path,
    dpi=300,
    bbox_inches="tight"
)


plt.close()


# ============================================================
# GRAPH 4
# NORMALIZED TEMPERATURE TRAJECTORIES
# ============================================================

def get_normalized_time(
    df
):

    time = pd.to_numeric(
        df["time_sec"],
        errors="coerce"
    ).values


    if len(time) <= 1:

        return time


    start = time[0]
    end = time[-1]


    if end == start:

        return np.zeros_like(
            time
        )


    return (
        (time - start)
        /
        (end - start)
    ) * 100


passive_time = (
    get_normalized_time(
        passive_df
    )
)


hdrs_time = (
    get_normalized_time(
        hdrs_df
    )
)


for roi in ROI_NAMES:

    passive_col = (
        f"{roi}_mean_temp"
    )

    hdrs_col = (
        f"{roi}_mean_temp"
    )


    if (
        passive_col not in passive_df.columns
        or
        hdrs_col not in hdrs_df.columns
    ):

        continue


    passive_temp = pd.to_numeric(
        passive_df[
            passive_col
        ],
        errors="coerce"
    )


    hdrs_temp = pd.to_numeric(
        hdrs_df[
            hdrs_col
        ],
        errors="coerce"
    )


    plt.figure(
        figsize=(13, 6)
    )


    plt.plot(
        passive_time,
        passive_temp,
        label=PASSIVE_LABEL
    )


    plt.plot(
        hdrs_time,
        hdrs_temp,
        label=HDRS_LABEL
    )


    plt.xlabel(
        "Normalized Video Time (%)"
    )


    plt.ylabel(
        "Mean Temperature (°C)"
    )


    plt.title(
        f"{roi}: Temperature Trajectory"
    )


    plt.legend()


    plt.grid(
        alpha=0.3
    )


    plt.tight_layout()


    graph_path = os.path.join(
        OUTPUT_DIR,
        f"04_{roi}_temperature_trajectory.png"
    )


    plt.savefig(
        graph_path,
        dpi=300,
        bbox_inches="tight"
    )


    plt.close()


# ============================================================
# CREATE LLM FACT SHEET
# ============================================================

llm_path = os.path.join(
    OUTPUT_DIR,
    "LLM_input_summary.txt"
)


with open(
    llm_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "THERMAL TEMPERATURE ANALYSIS\n"
    )

    f.write(
        "=" * 70
        + "\n\n"
    )


    # --------------------------------------------------------
    # STUDY INFORMATION
    # --------------------------------------------------------

    f.write(
        "STUDY INFORMATION\n"
    )

    f.write(
        "-" * 70
        + "\n"
    )

    f.write(
        "Subject: 87\n"
    )

    f.write(
        f"Baseline condition: "
        f"{PASSIVE_LABEL}\n"
    )

    f.write(
        f"Comparison condition: "
        f"{HDRS_LABEL}\n"
    )

    f.write(
        "Primary objective: "
        "Compare facial ROI temperature between "
        "Passive baseline and HDRS.\n\n"
    )


    # --------------------------------------------------------
    # VIDEO INFORMATION
    # --------------------------------------------------------

    f.write(
        "VIDEO INFORMATION\n"
    )

    f.write(
        "-" * 70
        + "\n"
    )

    f.write(
        f"Passive video: "
        f"{PASSIVE_VIDEO}\n"
    )

    f.write(
        f"HDRS video: "
        f"{HDRS_VIDEO}\n\n"
    )


    # --------------------------------------------------------
    # BASELINE DEFINITION
    # --------------------------------------------------------

    f.write(
        "BASELINE DEFINITION\n"
    )

    f.write(
        "-" * 70
        + "\n"
    )

    f.write(
        f"The complete {PASSIVE_LABEL} video "
        "was used as the baseline condition.\n"
    )

    f.write(
        "Temperature change is calculated as:\n"
    )

    f.write(
        "HDRS mean temperature - Passive mean temperature\n\n"
    )

    f.write(
        "Therefore:\n"
        "  Positive value = HDRS temperature higher than Passive\n"
        "  Negative value = HDRS temperature lower than Passive\n\n"
    )


    # --------------------------------------------------------
    # CALIBRATION
    # --------------------------------------------------------

    f.write(
        "TEMPERATURE CALIBRATION\n"
    )

    f.write(
        "-" * 70
        + "\n"
    )

    f.write(
        "Passive calibration:\n"
        f"  {passive_df.attrs.get('min_temp', 'N/A')}°C "
        f"to "
        f"{passive_df.attrs.get('max_temp', 'N/A')}°C\n"
    )

    f.write(
        "HDRS calibration:\n"
        f"  {hdrs_df.attrs.get('min_temp', 'N/A')}°C "
        f"to "
        f"{hdrs_df.attrs.get('max_temp', 'N/A')}°C\n\n"
    )


    # --------------------------------------------------------
    # DATA QUALITY
    # --------------------------------------------------------

    f.write(
        "DATA QUALITY\n"
    )

    f.write(
        "-" * 70
        + "\n"
    )

    f.write(
        "Passive:\n"
    )

    f.write(
        f"  Frames processed: "
        f"{passive_df.attrs.get('total_frames', 'N/A')}\n"
    )

    f.write(
        f"  Face detected frames: "
        f"{passive_df.attrs.get('face_detected_frames', 'N/A')}\n"
    )

    f.write(
        f"  Face detection rate: "
        f"{passive_df.attrs.get('face_detection_rate', 'N/A'):.2f}%\n"
    )

    f.write(
        f"  Duration: "
        f"{passive_df.attrs.get('duration_sec', 'N/A'):.2f} sec\n\n"
    )


    f.write(
        "HDRS:\n"
    )

    f.write(
        f"  Frames processed: "
        f"{hdrs_df.attrs.get('total_frames', 'N/A')}\n"
    )

    f.write(
        f"  Face detected frames: "
        f"{hdrs_df.attrs.get('face_detected_frames', 'N/A')}\n"
    )

    f.write(
        f"  Face detection rate: "
        f"{hdrs_df.attrs.get('face_detection_rate', 'N/A'):.2f}%\n"
    )

    f.write(
        f"  Duration: "
        f"{hdrs_df.attrs.get('duration_sec', 'N/A'):.2f} sec\n\n"
    )


    # --------------------------------------------------------
    # KEY FINDINGS
    # --------------------------------------------------------

    f.write(
        "KEY FINDINGS\n"
    )

    f.write(
        "-" * 70
        + "\n"
    )


    f.write(
        "1. LARGEST HDRS TEMPERATURE INCREASE\n"
    )

    f.write(
        f"   ROI: "
        f"{largest_increase_row['ROI']}\n"
    )

    f.write(
        f"   Passive mean: "
        f"{largest_increase_row['mean_temp_C_passive']:.4f} °C\n"
    )

    f.write(
        f"   HDRS mean: "
        f"{largest_increase_row['mean_temp_C_hdrs']:.4f} °C\n"
    )

    f.write(
        f"   HDRS - Passive: "
        f"{largest_increase_row['delta_mean_temp_C']:+.4f} °C\n"
    )

    f.write(
        f"   Percentage change: "
        f"{largest_increase_row['percent_change_mean_temp']:+.4f}%\n\n"
    )


    f.write(
        "2. LARGEST HDRS TEMPERATURE DECREASE\n"
    )

    f.write(
        f"   ROI: "
        f"{largest_decrease_row['ROI']}\n"
    )

    f.write(
        f"   Passive mean: "
        f"{largest_decrease_row['mean_temp_C_passive']:.4f} °C\n"
    )

    f.write(
        f"   HDRS mean: "
        f"{largest_decrease_row['mean_temp_C_hdrs']:.4f} °C\n"
    )

    f.write(
        f"   HDRS - Passive: "
        f"{largest_decrease_row['delta_mean_temp_C']:+.4f} °C\n\n"
    )


    f.write(
        "3. LARGEST ABSOLUTE TEMPERATURE CHANGE\n"
    )

    f.write(
        f"   ROI: "
        f"{largest_absolute_change_row['ROI']}\n"
    )

    f.write(
        f"   Absolute change: "
        f"{largest_absolute_change_row['absolute_delta_temp_C']:.4f} °C\n\n"
    )


    f.write(
        "4. ROIs WITH INCREASED TEMPERATURE\n"
    )

    f.write(
        f"   {n_increased} out of "
        f"{len(comparison)} ROIs\n\n"
    )


    f.write(
        "5. ROIs WITH DECREASED TEMPERATURE\n"
    )

    f.write(
        f"   {n_decreased} out of "
        f"{len(comparison)} ROIs\n\n"
    )


    f.write(
        "6. LARGEST INCREASE IN TEMPERATURE VARIABILITY\n"
    )

    f.write(
        f"   ROI: "
        f"{largest_SD_increase_row['ROI']}\n"
    )

    f.write(
        f"   SD change: "
        f"{largest_SD_increase_row['delta_SD_C']:+.4f} °C\n\n"
    )


    f.write(
        "7. LARGEST DECREASE IN TEMPERATURE VARIABILITY\n"
    )

    f.write(
        f"   ROI: "
        f"{largest_SD_decrease_row['ROI']}\n"
    )

    f.write(
        f"   SD change: "
        f"{largest_SD_decrease_row['delta_SD_C']:+.4f} °C\n\n"
    )


    # --------------------------------------------------------
    # MAIN COMPARISON TABLE
    # --------------------------------------------------------

    f.write(
        "MAIN PASSIVE vs HDRS COMPARISON\n"
    )

    f.write(
        "-" * 70
        + "\n"
    )


    f.write(
        comparison[
            display_columns
        ]
        .round(4)
        .to_string(
            index=False
        )
    )


    f.write(
        "\n\n"
    )


    # --------------------------------------------------------
    # ROI-WISE OBSERVATIONS
    # --------------------------------------------------------

    f.write(
        "ROI-WISE OBSERVATIONS\n"
    )

    f.write(
        "-" * 70
        + "\n"
    )


    for _, row in comparison.iterrows():

        delta = (
            row[
                "delta_mean_temp_C"
            ]
        )


        if delta > 0:

            direction = (
                "increase"
            )

        elif delta < 0:

            direction = (
                "decrease"
            )

        else:

            direction = (
                "no change"
            )


        sd_change = (
            row[
                "delta_SD_C"
            ]
        )


        if sd_change > 0:

            variability = (
                "higher variability"
            )

        elif sd_change < 0:

            variability = (
                "lower variability"
            )

        else:

            variability = (
                "similar variability"
            )


        f.write(
            f"\nROI: {row['ROI']}\n"
        )

        f.write(
            f"  Passive mean: "
            f"{row['mean_temp_C_passive']:.4f} °C\n"
        )

        f.write(
            f"  HDRS mean: "
            f"{row['mean_temp_C_hdrs']:.4f} °C\n"
        )

        f.write(
            f"  Temperature change: "
            f"{delta:+.4f} °C "
            f"({direction})\n"
        )

        f.write(
            f"  Percentage change: "
            f"{row['percent_change_mean_temp']:+.4f}%\n"
        )

        f.write(
            f"  Passive SD: "
            f"{row['std_temp_C_passive']:.4f} °C\n"
        )

        f.write(
            f"  HDRS SD: "
            f"{row['std_temp_C_hdrs']:.4f} °C\n"
        )

        f.write(
            f"  SD change: "
            f"{sd_change:+.4f} °C "
            f"({variability})\n"
        )


    f.write(
        "\n\n"
    )


    # --------------------------------------------------------
    # TEMPORAL ANALYSIS
    # --------------------------------------------------------

    f.write(
        "TEMPORAL ANALYSIS\n"
    )

    f.write(
        "-" * 70
        + "\n"
    )

    f.write(
        f"Each video was divided into "
        f"{N_TEMPORAL_SEGMENTS} equal normalized-time segments.\n"
    )

    f.write(
        "Segment 1 = 0-10%, Segment 2 = 10-20%, ... "
        "Segment 10 = 90-100%.\n\n"
    )


    if not temporal_comparison.empty:

        # Find maximum temporal increase
        temporal_max = (
            temporal_comparison.loc[
                temporal_comparison[
                    "delta_mean_temp_C"
                ].idxmax()
            ]
        )


        # Find minimum temporal change
        temporal_min = (
            temporal_comparison.loc[
                temporal_comparison[
                    "delta_mean_temp_C"
                ].idxmin()
            ]
        )


        f.write(
            "Largest segment-level HDRS increase:\n"
        )

        f.write(
            f"  ROI: "
            f"{temporal_max['ROI']}\n"
        )

        f.write(
            f"  Segment: "
            f"{int(temporal_max['segment'])} "
            f"({temporal_max['segment_start_percent']:.0f}%"
            f"-"
            f"{temporal_max['segment_end_percent']:.0f}%)\n"
        )

        f.write(
            f"  Change: "
            f"{temporal_max['delta_mean_temp_C']:+.4f} °C\n\n"
        )


        f.write(
            "Largest segment-level HDRS decrease:\n"
        )

        f.write(
            f"  ROI: "
            f"{temporal_min['ROI']}\n"
        )

        f.write(
            f"  Segment: "
            f"{int(temporal_min['segment'])} "
            f"({temporal_min['segment_start_percent']:.0f}%"
            f"-"
            f"{temporal_min['segment_end_percent']:.0f}%)\n"
        )

        f.write(
            f"  Change: "
            f"{temporal_min['delta_mean_temp_C']:+.4f} °C\n\n"
        )


        f.write(
            "TEMPORAL COMPARISON TABLE\n\n"
        )

        f.write(
            temporal_comparison[
                [
                    "segment",
                    "segment_start_percent",
                    "segment_end_percent",
                    "ROI",
                    "mean_temp_C_passive",
                    "mean_temp_C_hdrs",
                    "delta_mean_temp_C",
                    "percent_change_mean_temp"
                ]
            ]
            .round(4)
            .to_string(
                index=False
            )
        )

    else:

        f.write(
            "Temporal analysis could not be calculated.\n"
        )


    f.write(
        "\n\n"
    )


    # --------------------------------------------------------
    # REPORT WRITING INSTRUCTIONS
    # --------------------------------------------------------

    f.write(
        "INSTRUCTIONS FOR LOCAL LLM\n"
    )

    f.write(
        "-" * 70
        + "\n"
    )

    f.write(
        """
Generate a scientific descriptive report focused specifically
on the temperature comparison between the Passive baseline and
HDRS Q1-Q3.

The report MUST explicitly discuss:

1. Overall Passive vs HDRS temperature differences.

2. The temperature change for ALL seven ROIs.

3. The ROI showing the largest temperature increase.

4. The ROI showing the largest temperature decrease.

5. The largest absolute temperature change.

6. Temperature variability using standard deviation.

7. Which ROIs became more variable and which became less variable.

8. The temporal analysis where relevant.

9. Important differences such as a large approximately 2°C
   increase MUST be explicitly mentioned if present in the
   calculated results.

Do NOT merely state that "there were differences".

Use the numerical values calculated in this file.

Do NOT invent numbers.

Do NOT recalculate statistics using assumptions.

Do NOT diagnose depression, stress, suicidal tendency,
or any psychiatric or medical condition.

Do NOT claim that temperature changes prove a psychological
state.

Do not invent physiological mechanisms.

The report should clearly distinguish:

OBSERVATION:
What the temperature measurements actually show.

INTERPRETATION:
A cautious description of what the observed pattern may
suggest, without making unsupported causal or diagnostic
claims.

Include limitations such as:

- Passive and HDRS recordings represent different question
  ranges.
- Passive is being used as the baseline.
- The two videos use their respective temperature calibration
  ranges.
- Facial movement and ROI localization can affect measurements.
- Environmental and recording conditions can affect thermal
  measurements.
- The analysis is descriptive and does not establish causality.

Recommended report structure:

1. Title
2. Objective
3. Data and Methodology
4. Passive vs HDRS Overall Comparison
5. ROI-wise Temperature Comparison
6. Temperature Variability Comparison
7. Temporal Temperature Patterns
8. Key Findings
9. Limitations
10. Conclusion
"""
    )


# ============================================================
# CREATE MACHINE-READABLE JSON FOR LOCAL LLM
# ============================================================

json_path = os.path.join(
    OUTPUT_DIR,
    "LLM_input.json"
)


roi_results = []


for _, row in comparison.iterrows():

    roi_results.append({

        "ROI":
            str(row["ROI"]),

        "passive_mean_temp_C":
            float(
                row[
                    "mean_temp_C_passive"
                ]
            ),

        "hdrs_mean_temp_C":
            float(
                row[
                    "mean_temp_C_hdrs"
                ]
            ),

        "temperature_change_HDRS_minus_Passive_C":
            float(
                row[
                    "delta_mean_temp_C"
                ]
            ),

        "percentage_temperature_change":
            float(
                row[
                    "percent_change_mean_temp"
                ]
            ),

        "passive_SD_C":
            float(
                row[
                    "std_temp_C_passive"
                ]
            ),

        "hdrs_SD_C":
            float(
                row[
                    "std_temp_C_hdrs"
                ]
            ),

        "SD_change_HDRS_minus_Passive_C":
            float(
                row[
                    "delta_SD_C"
                ]
            ),

        "percentage_SD_change":
            (
                None
                if pd.isna(
                    row[
                        "percent_change_SD"
                    ]
                )
                else float(
                    row[
                        "percent_change_SD"
                    ]
                )
            )
    })


json_data = {

    "subject": "87",

    "analysis": {

        "baseline_condition":
            PASSIVE_LABEL,

        "comparison_condition":
            HDRS_LABEL,

        "temperature_change_definition":
            "HDRS mean temperature - Passive mean temperature",

        "positive_delta":
            "HDRS temperature higher than Passive",

        "negative_delta":
            "HDRS temperature lower than Passive"
    },


    "videos": {

        "passive": {
            "path":
                PASSIVE_VIDEO,

            "label":
                PASSIVE_LABEL,

            "calibration_min_C":
                passive_df.attrs.get(
                    "min_temp"
                ),

            "calibration_max_C":
                passive_df.attrs.get(
                    "max_temp"
                ),

            "duration_sec":
                passive_df.attrs.get(
                    "duration_sec"
                ),

            "fps":
                passive_df.attrs.get(
                    "fps"
                ),

            "face_detection_rate_percent":
                passive_df.attrs.get(
                    "face_detection_rate"
                )
        },

        "hdrs": {
            "path":
                HDRS_VIDEO,

            "label":
                HDRS_LABEL,

            "calibration_min_C":
                hdrs_df.attrs.get(
                    "min_temp"
                ),

            "calibration_max_C":
                hdrs_df.attrs.get(
                    "max_temp"
                ),

            "duration_sec":
                hdrs_df.attrs.get(
                    "duration_sec"
                ),

            "fps":
                hdrs_df.attrs.get(
                    "fps"
                ),

            "face_detection_rate_percent":
                hdrs_df.attrs.get(
                    "face_detection_rate"
                )
        }
    },


    "key_findings": {

        "largest_temperature_increase": {

            "ROI":
                str(
                    largest_increase_row[
                        "ROI"
                    ]
                ),

            "change_C":
                float(
                    largest_increase_row[
                        "delta_mean_temp_C"
                    ]
                )
        },


        "largest_temperature_decrease": {

            "ROI":
                str(
                    largest_decrease_row[
                        "ROI"
                    ]
                ),

            "change_C":
                float(
                    largest_decrease_row[
                        "delta_mean_temp_C"
                    ]
                )
        },


        "largest_absolute_temperature_change": {

            "ROI":
                str(
                    largest_absolute_change_row[
                        "ROI"
                    ]
                ),

            "absolute_change_C":
                float(
                    largest_absolute_change_row[
                        "absolute_delta_temp_C"
                    ]
                )
        },


        "largest_SD_increase": {

            "ROI":
                str(
                    largest_SD_increase_row[
                        "ROI"
                    ]
                ),

            "change_C":
                float(
                    largest_SD_increase_row[
                        "delta_SD_C"
                    ]
                )
        },


        "number_of_ROIs_increased":
            n_increased,

        "number_of_ROIs_decreased":
            n_decreased,

        "number_of_ROIs_no_change":
            n_no_change
    },


    "roi_results":
        roi_results
}


if not temporal_comparison.empty:

    temporal_records = []

    for _, row in (
        temporal_comparison.iterrows()
    ):

        temporal_records.append({

            "segment":
                int(
                    row[
                        "segment"
                    ]
                ),

            "segment_start_percent":
                float(
                    row[
                        "segment_start_percent"
                    ]
                ),

            "segment_end_percent":
                float(
                    row[
                        "segment_end_percent"
                    ]
                ),

            "ROI":
                str(
                    row[
                        "ROI"
                    ]
                ),

            "passive_mean_temp_C":
                float(
                    row[
                        "mean_temp_C_passive"
                    ]
                ),

            "hdrs_mean_temp_C":
                float(
                    row[
                        "mean_temp_C_hdrs"
                    ]
                ),

            "delta_mean_temp_C":
                float(
                    row[
                        "delta_mean_temp_C"
                    ]
                ),

            "percent_change":
                float(
                    row[
                        "percent_change_mean_temp"
                    ]
                )
        })


    json_data[
        "temporal_analysis"
    ] = temporal_records


else:

    json_data[
        "temporal_analysis"
    ] = []


with open(
    json_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        json_data,
        f,
        indent=4
    )


# ============================================================
# SAVE EXCEL FILE
# ============================================================

excel_path = os.path.join(
    OUTPUT_DIR,
    "thermal_temperature_analysis.xlsx"
)


with pd.ExcelWriter(
    excel_path,
    engine="openpyxl"
) as writer:

    passive_summary.to_excel(
        writer,
        sheet_name="Passive_Summary",
        index=False
    )


    hdrs_summary.to_excel(
        writer,
        sheet_name="HDRS_Summary",
        index=False
    )


    comparison.to_excel(
        writer,
        sheet_name="Passive_vs_HDRS",
        index=False
    )


    temporal_comparison.to_excel(
        writer,
        sheet_name="Temporal_Comparison",
        index=False
    )


    # Key findings sheet

    key_findings_df = pd.DataFrame({

        "Finding": [

            "Largest temperature increase",

            "Largest temperature decrease",

            "Largest absolute temperature change",

            "Largest SD increase",

            "Largest SD decrease",

            "ROIs with increased temperature",

            "ROIs with decreased temperature",

            "ROIs with no temperature change"
        ],


        "ROI": [

            largest_increase_row[
                "ROI"
            ],

            largest_decrease_row[
                "ROI"
            ],

            largest_absolute_change_row[
                "ROI"
            ],

            largest_SD_increase_row[
                "ROI"
            ],

            largest_SD_decrease_row[
                "ROI"
            ],

            "",

            "",

            ""
        ],


        "Value": [

            largest_increase_row[
                "delta_mean_temp_C"
            ],

            largest_decrease_row[
                "delta_mean_temp_C"
            ],

            largest_absolute_change_row[
                "absolute_delta_temp_C"
            ],

            largest_SD_increase_row[
                "delta_SD_C"
            ],

            largest_SD_decrease_row[
                "delta_SD_C"
            ],

            n_increased,

            n_decreased,

            n_no_change
        ]
    })


    key_findings_df.to_excel(
        writer,
        sheet_name="Key_Findings",
        index=False
    )


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n")
print("#" * 80)
print("# ANALYSIS COMPLETE")
print("#" * 80)


print(
    "\nOutput directory:"
)


print(
    os.path.abspath(
        OUTPUT_DIR
    )
)


print(
    "\nGenerated files:"
)


for filename in sorted(
    os.listdir(
        OUTPUT_DIR
    )
):

    print(
        "  ",
        filename
    )


print(
    "\nImportant result:"
)


print(
    f"  Largest HDRS temperature increase: "
    f"{largest_increase_row['ROI']} "
    f"{largest_increase_row['delta_mean_temp_C']:+.4f} °C"
)


print(
    f"  Largest HDRS temperature decrease: "
    f"{largest_decrease_row['ROI']} "
    f"{largest_decrease_row['delta_mean_temp_C']:+.4f} °C"
)


print(
    f"  Largest absolute change: "
    f"{largest_absolute_change_row['ROI']} "
    f"{largest_absolute_change_row['absolute_delta_temp_C']:.4f} °C"
)


print(
    "\nLLM files:"
)


print(
    f"  {llm_path}"
)


print(
    f"  {json_path}"
)


print(
    "\nMain comparison CSV:"
)


print(
    f"  {comparison_path}"
)


print(
    "\nTemporal comparison CSV:"
)


print(
    f"  {temporal_path}"
)


print(
    "\nExcel report:"
)


print(
    f"  {excel_path}"
)


# ============================================================
# CLEANUP
# ============================================================

face_mesh.close()

cv2.destroyAllWindows()


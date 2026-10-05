# ============================================================
# main_for_llm_input.py
#
# PURPOSE:
# Compare temperature behavior between:
#
#   1. Q1-Q4 PASSIVE video
#   2. Q1-Q3 HDRS video
#
# The PASSIVE video is used as the baseline condition.
#
# Outputs:
#   - Frame-level CSV for passive video
#   - Frame-level CSV for HDRS video
#   - Summary statistics
#   - Passive vs HDRS comparison
#   - Temperature change from passive baseline
#   - SD comparison
#   - Graphs
#   - Text file for local LLM report generation
#
# IMPORTANT:
#   Face/ROI coordinates are obtained from transformed image.
#   Temperature pixels are ALWAYS extracted from original
#   grayscale image because calibration is based on raw pixels.
# ============================================================


import os
import csv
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

PASSIVE_VIDEO = r"E:\sorted_data\87\Passive_Trimmed\PASSIVE_Q01_to_Q05_30_40.mp4"

HDRS_VIDEO = r"E:\sorted_data\87_HDRS_Trimmed\HDRS_Q01_to_Q03_32_39.mp4"

OUTPUT_DIR = r"E:\sorted_data\87\temperature_report"

# Set True if you want to see the video while processing
SHOW_VIDEO = False

# Press Q if SHOW_VIDEO=True to stop processing
QUIT_KEY = ord("q")


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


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

    def __init__(self, alpha=0.4, num_landmarks=478):

        self.alpha = alpha
        self.num_landmarks = num_landmarks
        self.prev = None

    def smooth(self, face_landmarks):

        raw = np.array(
            [
                [lm.x, lm.y, lm.z]
                for lm in face_landmarks.landmark
            ],
            dtype=np.float64
        )

        if self.prev is None or self.prev.shape != raw.shape:

            self.prev = raw.copy()

        else:

            self.prev = (
                self.alpha * raw
                +
                (1 - self.alpha) * self.prev
            )

        for i, lm in enumerate(face_landmarks.landmark):

            lm.x = float(self.prev[i, 0])
            lm.y = float(self.prev[i, 1])
            lm.z = float(self.prev[i, 2])

        return face_landmarks

    def reset(self):

        self.prev = None


# ============================================================
# ROI PIXEL EXTRACTION
# ============================================================

def extract_pixels(image, shape_type, geometry):

    """
    Extract raw grayscale pixel values from an ROI.

    shape_type:
        "box"
        "polygon"

    IMPORTANT:
    This operates on the ORIGINAL grayscale image.
    """

    h, w = image.shape[:2]

    # --------------------------------------------------------
    # BOX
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

        if x2 <= x1 or y2 <= y1:

            return np.array([], dtype=image.dtype)

        return image[
            y1:y2,
            x1:x2
        ].flatten()


    # --------------------------------------------------------
    # POLYGON
    # --------------------------------------------------------

    elif shape_type == "polygon":

        pts = np.array(
            [
                [int(p[0]), int(p[1])]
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


    # Convert to float
    px = pixel_array.astype(
        np.float64
    )


    # --------------------------------------------------------
    # PIXEL → TEMPERATURE
    # --------------------------------------------------------

    # Your existing mapping function supports NumPy arrays,
    # so we can convert the whole ROI at once.

    temp = ulm.map_pixel_to_temperature(
        px,
        min_temp,
        max_temp,
        first_pixel,
        last_pixel
    )


    # --------------------------------------------------------
    # RETURN STATISTICS
    # --------------------------------------------------------

    return {

        "count": int(px.size),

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

def get_video_calibration(video_path):

    print("\nReading temperature calibration...")

    # --------------------------------------------------------
    # Read legend pixel column
    # --------------------------------------------------------

    pixel_column = ulm.get_one_pixel_column(
        video_path
    )

    if pixel_column is None or len(pixel_column) == 0:

        raise RuntimeError(
            f"Could not extract calibration pixel column "
            f"from:\n{video_path}"
        )


    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Your actual function requires TWO arguments:
    #
    #   1. pixel column
    #   2. video path
    # --------------------------------------------------------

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
# BUILD CSV COLUMNS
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
    print(f"PROCESSING: {video_name}")
    print("=" * 80)

    print(
        f"\nVideo:\n{video_path}"
    )


    # ========================================================
    # CHECK VIDEO
    # ========================================================

    if not os.path.exists(video_path):

        raise FileNotFoundError(
            f"Video does not exist:\n{video_path}"
        )


    # ========================================================
    # CALIBRATION
    # ========================================================

    (
        min_temp,
        max_temp,
        first_pixel,
        last_pixel
    ) = get_video_calibration(
        video_path
    )


    # ========================================================
    # OPEN VIDEO
    # ========================================================

    cap = cv2.VideoCapture(
        video_path
    )

    if not cap.isOpened():

        raise RuntimeError(
            f"Could not open video:\n{video_path}"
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


    # ========================================================
    # LANDMARK SMOOTHER
    # ========================================================

    landmark_smoother = LandmarkEMASmoother(
        alpha=0.4
    )


    # ========================================================
    # OUTPUT CSV
    # ========================================================

    csv_path = os.path.join(
        OUTPUT_DIR,
        f"{video_name}_frame_level.csv"
    )


    # ========================================================
    # PROCESS FRAMES
    # ========================================================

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
                    round(time_sec, 3),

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
            # ORIGINAL GRAYSCALE
            # ------------------------------------------------

            grey = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )


            # ------------------------------------------------
            # TRANSFORMED IMAGE
            #
            # ONLY FOR MEDIAPIPE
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

                row["face_detected"] = True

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
                    # GET ROIs
                    #
                    # These are YOUR existing ROI functions.
                    # ----------------------------------------

                    (
                        top_left_cords,
                        bottom_right_cords,
                        got_frame
                    ) = ut.get_breathing_roi_cords(
                        transformed_grey,
                        face_landmarks
                    )


                    (
                        polygon_points,
                        _mean_pixel_unused,
                        got_frame
                    ) = ut.get_forhead_poly_coords(
                        transformed_grey,
                        face_landmarks
                    )


                    (
                        cheek_left_pts,
                        cheek_right_pts,
                        got_frame
                    ) = ut.get_cheeks_coordinates(
                        transformed_grey,
                        face_landmarks,
                        [],
                        []
                    )


                    (
                        eye_tl,
                        eye_br,
                        eye_tr,
                        eye_bl,
                        got_frame
                    ) = ut.get_eyes_coordinates(
                        transformed_grey,
                        face_landmarks
                    )


                    (
                        nose_tl,
                        nose_br,
                        got_frame
                    ) = ut.get_nose_tip_coordinates(
                        transformed_grey,
                        face_landmarks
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


                    # =================================================
                    # PROCESS EACH ROI
                    # =================================================

                    for roi_name, (
                        shape_type,
                        geometry
                    ) in roi_geometry.items():

                        try:

                            # --------------------------------
                            # IMPORTANT:
                            #
                            # RAW ORIGINAL GREY IMAGE
                            #
                            # NOT transformed_grey
                            # --------------------------------

                            pixels = extract_pixels(
                                grey,
                                shape_type,
                                geometry
                            )


                            stats = pixel_and_temp_stats(
                                pixels,
                                min_temp,
                                max_temp,
                                first_pixel,
                                last_pixel
                            )


                            # --------------------------------
                            # WRITE STATISTICS
                            # --------------------------------

                            for suffix in STAT_SUFFIXES:

                                value = stats[
                                    suffix
                                ]


                                if (
                                    isinstance(
                                        value,
                                        float
                                    )
                                    and np.isnan(value)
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
                        frame_number % 100 == 0
                    ):

                        print(
                            f"Frame {frame_number:6d} | "
                            f"Time {time_sec:8.2f}s | "
                            f"Nose = "
                            f"{row['nose_mean_temp']} °C | "
                            f"Forehead = "
                            f"{row['forehead_mean_temp']} °C"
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


                key = cv2.waitKey(1) & 0xFF

                if key == QUIT_KEY:

                    print(
                        "\nProcessing stopped by user."
                    )

                    break


    # ========================================================
    # CLEANUP
    # ========================================================

    cap.release()


    print("\nProcessing complete.")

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


    print(
        f"Frame-level CSV saved:\n"
        f"{csv_path}"
    )


    # ========================================================
    # READ CSV BACK INTO DATAFRAME
    # ========================================================

    df = pd.read_csv(
        csv_path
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
                values.max()
                -
                values.min(),

            "median_temp_C":
                values.median()
        })


    return pd.DataFrame(
        rows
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
    "Q1_Q4_PASSIVE"
)


hdrs_df = process_video(
    HDRS_VIDEO,
    "Q1_Q3_HDRS"
)


# ============================================================
# CALCULATE SUMMARY
# ============================================================

passive_summary = calculate_summary(
    passive_df,
    "Passive"
)


hdrs_summary = calculate_summary(
    hdrs_df,
    "HDRS_Q1_Q3"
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
# PERCENTAGE TEMPERATURE CHANGE
# ============================================================

comparison[
    "percent_change_mean_temp"
] = (

    comparison[
        "delta_mean_temp_C"
    ]

    /

    comparison[
        "mean_temp_C_passive"
    ]

) * 100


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
# PRINT RESULTS
# ============================================================

print("\n")
print("=" * 110)
print("PASSIVE vs HDRS TEMPERATURE COMPARISON")
print("=" * 110)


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


print(
    comparison[
        display_columns
    ].round(4).to_string(
        index=False
    )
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

    passive_row = comparison[
        comparison["ROI"] == roi
    ]

    if len(passive_row) > 0:

        passive_values.append(
            passive_row[
                "mean_temp_C_passive"
            ].iloc[0]
        )

        hdrs_values.append(
            passive_row[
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
    label="Passive Q1-Q4"
)


plt.bar(
    x + width / 2,
    hdrs_values,
    width,
    label="HDRS Q1-Q3"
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
    label="Passive Q1-Q4"
)


plt.bar(
    x + width / 2,
    hdrs_sd,
    width,
    label="HDRS Q1-Q3"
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


passive_time = get_normalized_time(
    passive_df
)


hdrs_time = get_normalized_time(
    hdrs_df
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
        label="Passive Q1-Q4"
    )


    plt.plot(
        hdrs_time,
        hdrs_temp,
        label="HDRS Q1-Q3"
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
# CREATE LLM INPUT TEXT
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
        "========================================\n\n"
    )


    f.write(
        "PASSIVE CONDITION\n"
    )

    f.write(
        "Video: Q1-Q4 passive\n\n"
    )


    f.write(
        "HDRS CONDITION\n"
    )

    f.write(
        "Video: Q1-Q3 HDRS\n\n"
    )


    f.write(
        "BASELINE DEFINITION\n"
    )

    f.write(
        "The entire Q1-Q4 passive video was "
        "used as the baseline condition. "
        "HDRS temperature change was calculated "
        "as HDRS mean temperature minus passive "
        "mean temperature for each ROI.\n\n"
    )


    f.write(
        "MAIN COMPARISON TABLE\n"
    )

    f.write(
        "========================================\n"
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


    f.write(
        "ROI-WISE OBSERVATIONS\n"
    )

    f.write(
        "========================================\n"
    )


    for _, row in comparison.iterrows():

        delta = (
            row[
                "delta_mean_temp_C"
            ]
        )


        if delta < 0:

            direction = (
                "decrease"
            )

        elif delta > 0:

            direction = (
                "increase"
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
                "higher temperature variability"
            )

        elif sd_change < 0:

            variability = (
                "lower temperature variability"
            )

        else:

            variability = (
                "similar temperature variability"
            )


        f.write(
            f"\n{row['ROI']}:\n"
        )


        f.write(
            f"  Passive mean temperature: "
            f"{row['mean_temp_C_passive']:.4f} °C\n"
        )


        f.write(
            f"  Passive SD: "
            f"{row['std_temp_C_passive']:.4f} °C\n"
        )


        f.write(
            f"  HDRS mean temperature: "
            f"{row['mean_temp_C_hdrs']:.4f} °C\n"
        )


        f.write(
            f"  HDRS SD: "
            f"{row['std_temp_C_hdrs']:.4f} °C\n"
        )


        f.write(
            f"  Temperature change: "
            f"{delta:+.4f} °C "
            f"({direction})\n"
        )


        f.write(
            f"  Percentage temperature change: "
            f"{row['percent_change_mean_temp']:+.4f}%\n"
        )


        f.write(
            f"  SD change: "
            f"{sd_change:+.4f} °C\n"
        )


        f.write(
            f"  Interpretation of variability: "
            f"{variability}\n"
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
    "\nMain comparison:"
)

print(
    comparison[
        display_columns
    ].round(4).to_string(
        index=False
    )
)


# ============================================================
# CLEANUP
# ============================================================

face_mesh.close()

cv2.destroyAllWindows()
#*  This file will be called by "run_all_thermal_subjects_module_a.py" to process
#*   every thermal video in VIDEO_DIR that has a matching marker CSV in MARKER_DIR.

# ==========================================================================
# QUESTION-WISE ROI MEAN TEMPERATURE + WITHIN-QUESTION TEMPERATURE CHANGE
#
# By Akash V. - updated for Module A thermal response analysis
#
# Works for PASSIVE (48 questions) and HDRS (17 questions).
# The two marker formats are handled by separate functions.
#
# Required in the same Python environment:
#   - utilities.py
#   - utility_linear_mapping.py
#   - OpenCV, NumPy, pandas, matplotlib, MediaPipe
#
# FLOW
#   1. Read marker CSV -> question boundaries in seconds relative to video start.
#   2. Run the video once -> per-frame mean temperature for each ROI.
#   3. Save/reuse a frame-level cache CSV.
#   4. For every question and ROI, calculate:
#        - whole-question mean and standard deviation
#        - minimum and maximum temperature
#        - first-window mean and last-window mean
#        - within-question temperature change (last mean - first mean)
#        - time of maximum temperature relative to question start
#        - valid samples in each endpoint window
#   5. Save the question-wise features CSV.
#   6. Save two graphs: mean temperature and within-question temperature change.
#
# TEMPERATURE CHANGE DEFINITION
#   Delta T = mean temperature in final time window
#             - mean temperature in initial time window
#
# NOTE

#^ Its process_video() function calls the "utilities.py" module  and "utility_linear_mapping.py" module.
#   This is a physiological measurement analysis, not a lie detector. A thermal
#   change alone cannot establish deception, guilt, or the cause of a response.
# ==========================================================================

import os
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# ==========================================================================
# USER SETTINGS
# ==========================================================================

# These values can be overridden by the batch runner through environment
# variables. This lets the same processor handle every matching video/marker pair.
MODE = os.environ.get("THERMAL_MODE", "PASSIVE")  # "PASSIVE" or "HDRS"

VIDEO_PATH = os.environ.get(
    "THERMAL_VIDEO_PATH",
    r"E:\path\to\SUBJECT_Passive_Thermal_32_38.mpg",
)
MARKER_CSV = os.environ.get(
    "THERMAL_MARKER_CSV",
    r"E:\path\to\SUBJECT_Passive_Markers.csv",
)
SAVE_DIR = os.environ.get(
    "THERMAL_SAVE_DIR",
    r"E:\Tihar_thermal_data_Input\Module_A_Results",
)

# The batch runner can reuse a subject's frame cache on later runs. In a new
# output folder there will be no cache, so the video will be processed normally.
REUSE_FRAME_CACHE = os.environ.get(
    "THERMAL_REUSE_FRAME_CACHE", "true"
).strip().lower() in {"1", "true", "yes", "y"}

SHOW_PREVIEW = os.environ.get(
    "THERMAL_SHOW_PREVIEW", "false"
).strip().lower() in {"1", "true", "yes", "y"}
SHOW_GRAPH = os.environ.get(
    "THERMAL_SHOW_GRAPH", "false"
).strip().lower() in {"1", "true", "yes", "y"}

# Preserves the original mean-temperature plot option. If True, the MEAN graph
# plots each question's mean relative to that ROI's first valid question mean.
# This is NOT the within-question Delta T measure added below.
DELTA_FROM_FIRST = False

EMA_ALPHA = 0.4                   # Landmark smoothing (same as the previous script).

MIN_FACE_FRACTION = 0.5           # Flag a question if <50% frames have a face.
MIN_FRAME_COVERAGE = 0.9           # Flag if <90% expected frames are present.

# New Module A settings.
DELTA_WINDOW_SECONDS = 1.0        # Initial/final window used for Delta T.
MIN_WINDOW_VALID_FRAMES = 3       # Require at least this many valid ROI frames
                                  # in BOTH endpoint windows to calculate Delta T.

N_QUESTIONS = {
    "PASSIVE": 48,
    "HDRS": 17,
}

ROIS = [
    "Forehead",
    "Nose_Tip",
    "Right_Cheek",
    "Left_Cheek",
]

ROI_LABEL = {
    "Forehead": "Forehead",
    "Nose_Tip": "Nose tip",
    "Right_Cheek": "Right cheek",
    "Left_Cheek": "Left cheek",
}


# ==========================================================================
# PASSIVE QUESTION CATEGORIES
# ==========================================================================
# These category boundaries are only applied to the PASSIVE graphs.
PASSIVE_CATEGORIES = [
    {"start": 1, "end": 10, "label": "Demographics"},
    {"start": 11, "end": 17, "label": "Family Info"},
    {"start": 18, "end": 24, "label": "Financial"},
    {"start": 25, "end": 28, "label": "Education"},
    {"start": 29, "end": 34, "label": "Misc"},
    {"start": 35, "end": 46, "label": "Case Centric"},
    {"start": 47, "end": 48, "label": "Anger / Impulsive Decision"},
]

MODE = MODE.strip().upper()
if MODE not in N_QUESTIONS:
    raise ValueError("MODE must be 'PASSIVE' or 'HDRS'.")

SUBJECT_ID = os.path.basename(VIDEO_PATH).split("_")[0]
TAG = f"{SUBJECT_ID}_{MODE.title()}"

OUT_CSV = os.path.join(SAVE_DIR, f"{TAG}_Questionwise_Mean_Temperature.csv")
OUT_MEAN_PNG = os.path.join(SAVE_DIR, f"{TAG}_Questionwise_Mean_Temperature.png")
OUT_DELTA_PNG = os.path.join(SAVE_DIR, f"{TAG}_Questionwise_Temperature_Change.png")
CACHE_CSV = os.path.join(SAVE_DIR, f"{TAG}_frame_temperatures_cache.csv")

os.makedirs(SAVE_DIR, exist_ok=True)


# ==========================================================================
# SAFETY CHECK
# ==========================================================================
for label, path in (("video", VIDEO_PATH), ("marker", MARKER_CSV)):
    if MODE.lower() not in os.path.basename(path).lower():
        print(
            f"WARNING: MODE is {MODE} but the {label} filename does not contain "
            f"'{MODE.lower()}': {os.path.basename(path)}"
        )


# ==========================================================================
# 1. MARKER FILES
# ==========================================================================
# Each function returns boundaries b[0..N] in seconds relative to video start.
# Question i (1-based) = b[i-1] -> b[i].


def boundaries_passive(path):
    """Build Passive question boundaries from the Passive marker CSV."""
    markers = pd.read_csv(path)

    for column in ("start_time", "next_question_time"):
        if column not in markers.columns:
            raise ValueError(f"Passive marker file has no '{column}' column.")

    markers["start_time"] = pd.to_datetime(markers["start_time"], utc=True, errors="coerce")
    markers["next_question_time"] = pd.to_datetime(
        markers["next_question_time"], utc=True, errors="coerce"
    )

    if len(markers) != N_QUESTIONS["PASSIVE"]:
        print(f"WARNING: expected 48 Passive rows, found {len(markers)}.")

    if markers.empty or pd.isna(markers.loc[0, "start_time"]):
        raise ValueError("First marker row has no valid start_time; video start is unknown.")

    video_start = markers.loc[0, "start_time"]
    boundaries = [0.0]

    for timestamp in markers["next_question_time"]:
        boundaries.append(
            (timestamp - video_start).total_seconds()
            if pd.notna(timestamp)
            else np.nan
        )

    return boundaries


def boundaries_hdrs(path):
    """Build HDRS question boundaries from START, LOCK, and SUBMIT markers."""
    markers = pd.read_csv(path)

    for column in ("marker_type", "question_order", "timestamp_ms"):
        if column not in markers.columns:
            raise ValueError(f"HDRS marker file has no '{column}' column.")

    markers["mt"] = markers["marker_type"].astype(str).str.lower().str.strip()
    markers["ms"] = pd.to_numeric(markers["timestamp_ms"], errors="coerce")

    start = markers[markers["mt"] == "start"]
    lock = markers[markers["mt"] == "lock"].copy()
    submit = markers[markers["mt"] == "submit"]

    if len(start) != 1:
        raise ValueError(f"Expected 1 START marker, found {len(start)}.")
    if len(lock) != 17:
        raise ValueError(f"Expected 17 LOCK markers, found {len(lock)}.")
    if len(submit) != 1:
        raise ValueError(f"Expected 1 SUBMIT marker, found {len(submit)}.")

    lock["question_order"] = pd.to_numeric(lock["question_order"], errors="coerce")
    lock = lock.sort_values("question_order")
    if lock["question_order"].astype("Int64").tolist() != list(range(1, 18)):
        raise ValueError("LOCK question_order is not exactly 1..17.")
    if lock["ms"].isna().any() or start["ms"].isna().any() or submit["ms"].isna().any():
        raise ValueError("One or more HDRS marker timestamps are invalid.")

    start_ms = float(start.iloc[0]["ms"])
    lock_rel = ((lock["ms"].astype(float) - start_ms) / 1000.0).tolist()
    submit_rel = (float(submit.iloc[0]["ms"]) - start_ms) / 1000.0

    if not np.isclose(lock_rel[0], 0.0):
        print(f"WARNING: START and LOCK Q1 differ by {lock_rel[0]:.3f}s.")

    # Q01 starts at video start; Q02 starts at LOCK Q2; Q17 ends at SUBMIT.
    return [0.0] + lock_rel[1:] + [submit_rel]


def build_questions(boundaries):
    """Turn boundaries into question dictionaries and flag invalid intervals."""
    questions = []

    for index in range(len(boundaries) - 1):
        start = boundaries[index]
        end = boundaries[index + 1]
        reason = None

        if not (np.isfinite(start) and np.isfinite(end)):
            reason = "missing marker time"
        elif end <= start:
            reason = f"non-positive interval ({end - start:.3f}s)"
        elif index >= 1:
            earlier = [value for value in boundaries[:index] if np.isfinite(value)]
            if earlier and start < max(earlier):
                reason = "start boundary is out of order (earlier than a previous marker)"

        questions.append(
            {"q": index + 1, "start": start, "end": end, "skip_reason": reason}
        )

    return questions


# ==========================================================================
# 2. VIDEO PASS
# ==========================================================================


class LandmarkEMASmoother:
    """EMA smoothing for facial landmarks, as in the original script."""

    def __init__(self, alpha=0.4):
        self.alpha = alpha
        self.prev = None

    def smooth(self, face_landmarks):
        raw = np.array(
            [[landmark.x, landmark.y, landmark.z] for landmark in face_landmarks.landmark],
            dtype=np.float64,
        )

        if self.prev is None or self.prev.shape != raw.shape:
            self.prev = raw.copy()
        else:
            self.prev = self.alpha * raw + (1.0 - self.alpha) * self.prev

        for index, landmark in enumerate(face_landmarks.landmark):
            landmark.x, landmark.y, landmark.z = (float(value) for value in self.prev[index])

        return face_landmarks

    def reset(self):
        self.prev = None


def extract_pixels(image, shape_type, geometry):
    """Extract grayscale pixels from a box or polygon ROI."""
    height, width = image.shape[:2]

    if shape_type == "box":
        (x1, y1), (x2, y2) = [
            (int(point[0]), int(point[1])) for point in geometry
        ]
        x1, x2 = sorted((max(0, min(x1, width)), max(0, min(x2, width))))
        y1, y2 = sorted((max(0, min(y1, height)), max(0, min(y2, height))))

        if x2 <= x1 or y2 <= y1:
            return np.array([], dtype=image.dtype)

        return image[y1:y2, x1:x2].flatten()

    if shape_type == "polygon":
        points = np.array(
            [[int(point[0]), int(point[1])] for point in geometry], dtype=np.int32
        )
        if len(points) < 3:
            return np.array([], dtype=image.dtype)

        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [points], 255)
        return image[mask == 255].flatten()

    raise ValueError(f"Unknown shape_type: {shape_type}")


def get_video_fps(path):
    """Read metadata FPS/frame count (metadata FPS is only a fallback)."""
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video:\n{path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    capture.release()

    if not fps or fps <= 0 or np.isnan(fps):
        print("WARNING: could not read FPS; using 25.0 only as a timestamp fallback.")
        fps = 25.0

    return fps, frame_count


def process_video(valid_questions, fps):
    """Run MediaPipe and temperature mapping on frames in valid question intervals."""
    import mediapipe as mp
    import utilities as ut
    import utility_linear_mapping as ulm

    # Legend calibration from the raw thermal grayscale video.
    pixel_column = ulm.get_one_pixel_column(VIDEO_PATH)
    min_temp, max_temp, first_pixel, last_pixel = (
        ulm.get_first_last_element_from_OnePixelColumn_AND_min_max_from_filename(
            pixel_column, VIDEO_PATH
        )
    )
    print(
        f"\nCalibration: {min_temp} - {max_temp} C | "
        f"legend pixels {first_pixel} -> {last_pixel}"
    )

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    smoother = LandmarkEMASmoother(EMA_ALPHA)

    starts = np.array([question["start"] for question in valid_questions], dtype=float)
    ends = np.array([question["end"] for question in valid_questions], dtype=float)
    question_numbers = [question["q"] for question in valid_questions]
    last_end = float(np.nanmax(ends))

    capture = cv2.VideoCapture(VIDEO_PATH)
    if not capture.isOpened():
        face_mesh.close()
        raise RuntimeError(f"Could not open video:\n{VIDEO_PATH}")

    records = []
    frame_number = -1
    last_time = 0.0
    ended_early = False
    stopped_by_user = False
    next_report = 30.0
    warned_pos = False

    print("Processing video... (Ctrl+C stops early; partial results are saved)\n")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                ended_early = last_time < last_end - 1.0
                break

            frame_number += 1

            # Use actual per-frame timestamp, not frame_number / reported FPS.
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if frame_number > 0 and (not np.isfinite(timestamp) or timestamp <= last_time):
                timestamp = last_time + 1.0 / fps
                if not warned_pos:
                    print(
                        "WARNING: video timestamps were unavailable/non-monotonic; "
                        "using last_time + 1/FPS as fallback for affected frames."
                    )
                    warned_pos = True

            last_time = timestamp

            if timestamp >= next_report:
                print(f"  frame {frame_number} | t = {timestamp:.1f}s / {last_end:.1f}s")
                next_report += 30.0

            if timestamp >= last_end:
                break

            # Find the question interval containing this frame.
            index = int(np.searchsorted(starts, timestamp, side="right") - 1)
            if index < 0 or timestamp >= ends[index]:
                continue

            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            transformed = ut.get_transformed_image(grey)
            result = face_mesh.process(cv2.cvtColor(transformed, cv2.COLOR_GRAY2BGR))

            record = {
                "frame_number": frame_number,
                "time_sec": round(float(timestamp), 3),
                "question": question_numbers[index],
                "face_detected": False,
                **{roi: np.nan for roi in ROIS},
            }

            if result.multi_face_landmarks:
                record["face_detected"] = True
                landmarks = smoother.smooth(result.multi_face_landmarks[0])

                forehead_points, _, _ = ut.get_forhead_poly_coords(transformed, landmarks)
                cheek_left, cheek_right, _ = ut.get_cheeks_coordinates(
                    transformed, landmarks, [], []
                )
                nose_top_left, nose_bottom_right, _ = ut.get_nose_tip_coordinates(
                    transformed, landmarks
                )

                geometry = {
                    "Forehead": ("polygon", forehead_points),
                    "Left_Cheek": ("polygon", cheek_left),
                    "Right_Cheek": ("polygon", cheek_right),
                    "Nose_Tip": ("box", (nose_top_left, nose_bottom_right)),
                }

                for roi, (shape_type, roi_geometry) in geometry.items():
                    # Use the raw grayscale frame for legend calibration.
                    pixels = extract_pixels(grey, shape_type, roi_geometry)
                    if pixels.size:
                        temperatures = ulm.map_pixel_to_temperature(
                            pixels.astype(np.float64),
                            min_temp,
                            max_temp,
                            first_pixel,
                            last_pixel,
                        )
                        record[roi] = float(np.mean(temperatures))
            else:
                smoother.reset()

            records.append(record)

            if SHOW_PREVIEW:
                cv2.imshow("Processing (q = stop)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    stopped_by_user = True
                    break

    except KeyboardInterrupt:
        stopped_by_user = True
        print("\nStopped by user - saving partial results.")
    finally:
        capture.release()
        face_mesh.close()
        cv2.destroyAllWindows()

    info = {
        "frames_read": frame_number + 1,
        "last_time": last_time,
        "ended_early": ended_early,
        "stopped_by_user": stopped_by_user,
    }
    return records, info


# ==========================================================================
# 3. FEATURE CALCULATIONS
# ==========================================================================


def add_nan_roi_features(row, roi):
    """Initialize ROI feature fields for skipped questions."""
    row[f"{roi}_Mean_C"] = np.nan
    row[f"{roi}_Std_C"] = np.nan
    row[f"{roi}_Valid_Frames"] = 0
    row[f"{roi}_Min_C"] = np.nan
    row[f"{roi}_Max_C"] = np.nan
    row[f"{roi}_Start_Mean_C"] = np.nan
    row[f"{roi}_End_Mean_C"] = np.nan
    row[f"{roi}_DeltaT_C"] = np.nan
    row[f"{roi}_Start_Window_Frames"] = 0
    row[f"{roi}_End_Window_Frames"] = 0
    row[f"{roi}_Peak_Time_Seconds"] = np.nan


def calculate_roi_features(face_frames, question, roi):
    """Calculate Module A features for one ROI during one question."""
    start = float(question["start"])
    end = float(question["end"])
    duration = end - start

    roi_data = face_frames[["time_sec", roi]].copy()
    roi_data["time_sec"] = pd.to_numeric(roi_data["time_sec"], errors="coerce")
    roi_data[roi] = pd.to_numeric(roi_data[roi], errors="coerce")
    roi_data = roi_data.dropna(subset=["time_sec", roi])
    roi_data = roi_data[
        (roi_data["time_sec"] >= start) & (roi_data["time_sec"] < end)
    ].sort_values("time_sec")

    if roi_data.empty:
        return {
            "mean": np.nan,
            "std": np.nan,
            "valid_frames": 0,
            "minimum": np.nan,
            "maximum": np.nan,
            "start_mean": np.nan,
            "end_mean": np.nan,
            "delta": np.nan,
            "start_frames": 0,
            "end_frames": 0,
            "peak_time": np.nan,
        }

    values = roi_data[roi].to_numpy(dtype=float)
    times = roi_data["time_sec"].to_numpy(dtype=float)

    # For very short questions, reduce the window to one-quarter of duration,
    # so start/end windows cannot overlap.
    window_seconds = min(DELTA_WINDOW_SECONDS, duration / 4.0)

    start_data = roi_data[
        (roi_data["time_sec"] >= start)
        & (roi_data["time_sec"] < start + window_seconds)
    ]
    end_data = roi_data[
        (roi_data["time_sec"] >= end - window_seconds)
        & (roi_data["time_sec"] < end)
    ]

    start_frames = int(start_data[roi].count())
    end_frames = int(end_data[roi].count())
    start_mean = float(start_data[roi].mean()) if start_frames else np.nan
    end_mean = float(end_data[roi].mean()) if end_frames else np.nan

    # Delta T is only reported when there are enough ROI samples in both windows.
    if (
        start_frames >= MIN_WINDOW_VALID_FRAMES
        and end_frames >= MIN_WINDOW_VALID_FRAMES
    ):
        delta = end_mean - start_mean
    else:
        delta = np.nan

    peak_index = int(np.argmax(values))
    peak_time = float(times[peak_index] - start)

    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=0)),
        "valid_frames": int(len(values)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "start_mean": start_mean,
        "end_mean": end_mean,
        "delta": delta,
        "start_frames": start_frames,
        "end_frames": end_frames,
        "peak_time": peak_time,
    }


def set_roi_features_in_row(row, roi, features):
    """Write calculated ROI features into the question summary row."""
    def rounded(value, places=4):
        return round(float(value), places) if np.isfinite(value) else np.nan

    row[f"{roi}_Mean_C"] = rounded(features["mean"])
    row[f"{roi}_Std_C"] = rounded(features["std"])
    row[f"{roi}_Valid_Frames"] = features["valid_frames"]
    row[f"{roi}_Min_C"] = rounded(features["minimum"])
    row[f"{roi}_Max_C"] = rounded(features["maximum"])
    row[f"{roi}_Start_Mean_C"] = rounded(features["start_mean"])
    row[f"{roi}_End_Mean_C"] = rounded(features["end_mean"])
    row[f"{roi}_DeltaT_C"] = rounded(features["delta"])
    row[f"{roi}_Start_Window_Frames"] = features["start_frames"]
    row[f"{roi}_End_Window_Frames"] = features["end_frames"]
    row[f"{roi}_Peak_Time_Seconds"] = rounded(features["peak_time"], places=3)


# ==========================================================================
# 4. PLOTTING HELPERS
# ==========================================================================


def add_question_quality_shading(ax, output_df, low_data_df, mode):
    """Shade skipped and low-data question intervals on a graph."""
    for question_number in output_df.loc[
        output_df["Status"].astype(str).str.startswith("SKIPPED"), "Question_Number"
    ]:
        ax.axvspan(question_number - 0.5, question_number + 0.5, color="grey", alpha=0.30)

    for question_number in low_data_df["Question_Number"]:
        ax.axvspan(question_number - 0.5, question_number + 0.5, color="orange", alpha=0.20)


def add_passive_categories(ax):
    """Draw Passive category boundaries and labels above an axis."""
    boundaries = [10.5, 17.5, 24.5, 28.5, 34.5, 46.5]
    for boundary in boundaries:
        ax.axvline(x=boundary, linestyle="--", linewidth=2, alpha=0.75)

    for category in PASSIVE_CATEGORIES:
        center = (category["start"] + category["end"]) / 2.0
        ax.text(
            center,
            1.035,
            category["label"],
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.plot(
        [0.5, 48.5],
        [1.015, 1.015],
        transform=ax.get_xaxis_transform(),
        linewidth=1.5,
        clip_on=False,
    )


def finish_question_graph(ax, output_df, low_data_df, skipped_count, mode):
    """Apply common question axis, quality shading, legend and category labels."""
    add_question_quality_shading(ax, output_df, low_data_df, mode)

    handles, labels = ax.get_legend_handles_labels()
    if skipped_count:
        handles.append(Patch(color="grey", alpha=0.30))
        labels.append("Skipped (invalid marker interval)")
    if len(low_data_df):
        handles.append(Patch(color="orange", alpha=0.20))
        labels.append("Low data")

    ax.legend(handles, labels, loc="best")
    x_values = output_df["Question_Number"].to_numpy()
    ax.set_xticks(x_values)
    ax.set_xticklabels([f"Q{number:02d}" for number in x_values], rotation=90, fontsize=8)
    ax.set_xlim(0.5, len(x_values) + 0.5)

    if mode == "PASSIVE":
        add_passive_categories(ax)

    ax.grid(alpha=0.3)


def save_mean_temperature_graph(output_df, low_data_df, skipped_count):
    """Save the original mean-temperature graph."""
    fig, ax = plt.subplots(figsize=(20, 9))
    x_values = output_df["Question_Number"].to_numpy()

    for roi in ROIS:
        y_values = output_df[f"{roi}_Mean_C"].to_numpy(dtype=float)
        if DELTA_FROM_FIRST and np.any(np.isfinite(y_values)):
            y_values = y_values - y_values[np.isfinite(y_values)][0]
        ax.plot(
            x_values,
            y_values,
            marker="o",
            markersize=5,
            linewidth=2,
            label=ROI_LABEL[roi],
        )

    ylabel = (
        "Change from first valid question mean (°C)"
        if DELTA_FROM_FIRST
        else "Mean temperature (°C)"
    )
    ax.set_xlabel("Question")
    ax.set_ylabel(ylabel)
    ax.set_title(
        f"Subject {SUBJECT_ID} - {MODE.title()} interrogation: question-wise mean ROI temperature",
        fontsize=14,
        fontweight="bold",
        pad=35 if MODE == "PASSIVE" else 10,
    )
    finish_question_graph(ax, output_df, low_data_df, skipped_count, MODE)
    fig.tight_layout()
    fig.savefig(OUT_MEAN_PNG, dpi=300, bbox_inches="tight")
    print(f"Mean-temperature graph saved: {OUT_MEAN_PNG}")
    if SHOW_GRAPH:
        plt.show()
    plt.close(fig)


def save_delta_temperature_graph(output_df, low_data_df, skipped_count):
    """Save a separate graph of within-question temperature change."""
    fig, ax = plt.subplots(figsize=(20, 9))
    x_values = output_df["Question_Number"].to_numpy()

    for roi in ROIS:
        y_values = output_df[f"{roi}_DeltaT_C"].to_numpy(dtype=float)
        ax.plot(
            x_values,
            y_values,
            marker="o",
            markersize=5,
            linewidth=2,
            label=ROI_LABEL[roi],
        )

    ax.axhline(0.0, linewidth=1.2, linestyle="--", alpha=0.8)
    ax.set_xlabel("Question")
    ax.set_ylabel("Within-question temperature change, ΔT (°C)")
    ax.set_title(
        f"Subject {SUBJECT_ID} - {MODE.title()} interrogation: "
        "within-question ROI temperature change",
        fontsize=14,
        fontweight="bold",
        pad=35 if MODE == "PASSIVE" else 10,
    )
    finish_question_graph(ax, output_df, low_data_df, skipped_count, MODE)
    fig.tight_layout()
    fig.savefig(OUT_DELTA_PNG, dpi=300, bbox_inches="tight")
    print(f"Temperature-change graph saved: {OUT_DELTA_PNG}")
    if SHOW_GRAPH:
        plt.show()
    plt.close(fig)


# ==========================================================================
# 5. MAIN
# ==========================================================================


def main():
    print("=" * 70)
    print(f"{MODE} MARKERS | subject {SUBJECT_ID}")
    print("=" * 70)

    # ----------------------------------------------------------------------
    # Read marker file and build the question intervals.
    # ----------------------------------------------------------------------
    if MODE == "PASSIVE":
        boundaries = boundaries_passive(MARKER_CSV)
    else:
        boundaries = boundaries_hdrs(MARKER_CSV)

    questions = build_questions(boundaries)
    if len(questions) != N_QUESTIONS[MODE]:
        print(
            f"WARNING: expected {N_QUESTIONS[MODE]} questions, built {len(questions)}."
        )

    skipped = [question for question in questions if question["skip_reason"]]
    valid_questions = [question for question in questions if not question["skip_reason"]]
    if not valid_questions:
        raise RuntimeError("No valid questions found in marker file.")

    print(f"{'Q':<5}{'Start':>10}{'End':>10}{'Dur':>9}  Status")
    for question in questions:
        start = question["start"]
        end = question["end"]
        duration = end - start if np.isfinite(start) and np.isfinite(end) else np.nan
        status = (
            f"SKIPPED - {question['skip_reason']}"
            if question["skip_reason"]
            else "ok"
        )
        start_text = f"{start:.3f}" if np.isfinite(start) else "NaN"
        end_text = f"{end:.3f}" if np.isfinite(end) else "NaN"
        duration_text = f"{duration:.3f}" if np.isfinite(duration) else "NaN"
        print(f"Q{question['q']:02d}  {start_text:>9} {end_text:>9} {duration_text:>8}  {status}")

    if skipped:
        print("\nSkipped questions:", [f"Q{q['q']:02d}" for q in skipped])

    # ----------------------------------------------------------------------
    # Video / frame cache.
    # ----------------------------------------------------------------------
    fps, reported_frames = get_video_fps(VIDEO_PATH)
    print(
        f"\nContainer FPS: {fps} (fallback only; frame times use file timestamps) | "
        f"markers need {valid_questions[-1]['end']:.1f}s"
    )

    info = None
    if REUSE_FRAME_CACHE and os.path.exists(CACHE_CSV):
        print(f"Re-using frame cache: {CACHE_CSV}")
        frames = pd.read_csv(CACHE_CSV)
        required_columns = ["frame_number", "time_sec", "question", "face_detected"] + ROIS
        missing_columns = [column for column in required_columns if column not in frames.columns]
        if missing_columns:
            raise ValueError(
                "Frame-cache CSV is missing required columns: " + ", ".join(missing_columns)
            )
        frames["face_detected"] = (
            frames["face_detected"].astype(str).str.lower().isin(["true", "1", "yes"])
        )
        for column in ["frame_number", "time_sec", "question"] + ROIS:
            frames[column] = pd.to_numeric(frames[column], errors="coerce")
    else:
        records, info = process_video(valid_questions, fps)
        frames = pd.DataFrame(
            records,
            columns=["frame_number", "time_sec", "question", "face_detected"] + ROIS,
        )
        frames.to_csv(CACHE_CSV, index=False)
        print(f"\nFrame cache saved: {CACHE_CSV}")

    if frames.empty:
        raise RuntimeError("No frames were processed/read. Check the video path and marker times.")

    # ----------------------------------------------------------------------
    # Estimate effective FPS for the question frame-coverage diagnostic.
    # ----------------------------------------------------------------------
    effective_fps = fps
    if len(frames) > 10:
        time_span = frames["time_sec"].max() - frames["time_sec"].min()
        frame_span = frames["frame_number"].max() - frames["frame_number"].min()
        if time_span > 0 and frame_span > 0:
            effective_fps = frame_span / time_span

    print(f"Measured frame rate: {effective_fps:.2f} fps (container says {fps})")

    # ----------------------------------------------------------------------
    # Per-question statistics and Module A features.
    # ----------------------------------------------------------------------
    rows = []

    for question in questions:
        start = question["start"]
        end = question["end"]
        duration = end - start if np.isfinite(start) and np.isfinite(end) else np.nan

        row = {
            "Subject_ID": SUBJECT_ID,
            "Mode": MODE,
            "Question": f"Q{question['q']:02d}",
            "Question_Number": question["q"],
            "Start_Seconds": round(start, 3) if np.isfinite(start) else np.nan,
            "End_Seconds": round(end, 3) if np.isfinite(end) else np.nan,
            "Duration_Seconds": round(duration, 3) if np.isfinite(duration) else np.nan,
        }

        # Invalid marker interval: preserve the row, but leave measurement features empty.
        if question["skip_reason"]:
            row.update(
                {
                    "Status": f"SKIPPED: {question['skip_reason']}",
                    "Frames_In_Interval": 0,
                    "Face_Frames": 0,
                    "Face_Fraction": np.nan,
                    "Frame_Coverage": np.nan,
                }
            )
            for roi in ROIS:
                add_nan_roi_features(row, roi)
            rows.append(row)
            continue

        question_frames = frames[frames["question"] == question["q"]].copy()
        face_frames = question_frames[question_frames["face_detected"]].copy()

        frame_count = len(question_frames)
        face_count = len(face_frames)
        expected_frames = duration * effective_fps if duration > 0 else np.nan
        frame_coverage = (
            frame_count / expected_frames
            if np.isfinite(expected_frames) and expected_frames > 0
            else np.nan
        )
        face_fraction = face_count / frame_count if frame_count else np.nan

        flags = []
        if not np.isfinite(frame_coverage) or frame_coverage < MIN_FRAME_COVERAGE:
            flags.append("video does not cover this question")
        if frame_count == 0:
            flags.append("no frames read for this question")
        elif not np.isfinite(face_fraction) or face_fraction < MIN_FACE_FRACTION:
            flags.append("few face detections")

        row.update(
            {
                "Status": "LOW DATA: " + "; ".join(flags) if flags else "OK",
                "Frames_In_Interval": frame_count,
                "Face_Frames": face_count,
                "Face_Fraction": round(face_fraction, 3) if np.isfinite(face_fraction) else np.nan,
                "Frame_Coverage": round(frame_coverage, 3) if np.isfinite(frame_coverage) else np.nan,
            }
        )

        for roi in ROIS:
            features = calculate_roi_features(face_frames, question, roi)
            set_roi_features_in_row(row, roi, features)

        rows.append(row)

    output_df = pd.DataFrame(rows)
    output_df.to_csv(OUT_CSV, index=False)
    print(f"\nQuestion-wise thermal feature CSV saved: {OUT_CSV}")

    # ----------------------------------------------------------------------
    # Diagnostics.
    # ----------------------------------------------------------------------
    low_data_df = output_df[output_df["Status"].astype(str).str.startswith("LOW DATA")]

    if info and info["ended_early"]:
        print(
            f"\n!!! VIDEO ENDED EARLY: last frame at {info['last_time']:.1f}s, "
            f"but markers need {valid_questions[-1]['end']:.1f}s. "
            "Questions after that point may have no data."
        )
        print("    Check the video length, marker file, and actual timestamp information.")

    if info and info["stopped_by_user"]:
        print("\nWARNING: Processing was stopped before the full video completed.")

    if len(low_data_df):
        print("\nQuestions with low overall data coverage:")
        print(
            low_data_df[
                ["Question", "Status", "Frames_In_Interval", "Face_Fraction", "Frame_Coverage"]
            ].to_string(index=False)
        )

    # Warn if one or more ROI/question changes could not be calculated because
    # the initial/final endpoint windows did not have enough valid samples.
    delta_columns = [f"{roi}_DeltaT_C" for roi in ROIS]
    missing_delta_count = int(output_df[delta_columns].isna().sum().sum())
    if missing_delta_count:
        print(
            f"\nNOTE: {missing_delta_count} ROI-question Delta T values are missing. "
            "Check the start/end window frame-count columns; a value is left missing "
            f"if either window has fewer than {MIN_WINDOW_VALID_FRAMES} valid samples."
        )

    # ----------------------------------------------------------------------
    # Graphs: preserve original mean-temperature graph and add Delta T graph.
    # ----------------------------------------------------------------------
    save_mean_temperature_graph(output_df, low_data_df, len(skipped))
    save_delta_temperature_graph(output_df, low_data_df, len(skipped))

    print("\nDONE")


# ==========================================================================
# RUN
# ==========================================================================
if __name__ == "__main__":
    main()

# ==========================================================================
# PASSIVE THERMAL VIDEO
# QUESTION-WISE ROI TEMPERATURE + CATEGORY-WISE BREATHING BPM
#
# By Akash V.
#
# ==========================================================================
#
# PURPOSE
# -------
# This script:
#
# 1. Reads the PASSIVE 48-question marker file.
#
# 2. Calculates question boundaries.
#
# 3. Processes the thermal video.
#
# 4. Extracts:
#       - Forehead temperature
#       - Nose-tip temperature
#       - Right-cheek temperature
#       - Left-cheek temperature
#       - Breathing ROI temperature
#
# 5. Calculates question-wise mean ROI temperatures.
#
# 6. Calculates CATEGORY-WISE average breathing rate (BPM):
#
#       Q01-Q10  -> Demographics
#       Q11-Q17  -> Family Info
#       Q18-Q24  -> Financial
#       Q25-Q28  -> Education
#       Q29-Q34  -> Misc
#       Q35-Q46  -> Case Centric
#       Q47-Q48  -> Anger / Impulsive Decision
#
# 7. Plots:
#       - ROI temperature curves
#       - category partition lines
#       - category names
#       - category average BPM
#
# ==========================================================================
#
# BREATHING PIPELINE
# ------------------
#
# breathing ROI temperature
#          |
#          v
#     resample to 10 Hz
#          |
#          v
#      EMA detrending
#          |
#          v
#   Butterworth band-pass
#       0.10 - 0.60 Hz
#          |
#          v
#      breath peaks
#          |
#          v
#        BPM
#
# This follows the breathing calculation approach in the reference code.
#
# IMPORTANT:
# Video timestamps are obtained using:
#
#     cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
#
# NOT:
#
#     frame_number / fps
#
# because the thermal-video container FPS may be incorrect.
#
# ==========================================================================


import os
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt

from scipy.signal import (
    butter,
    sosfiltfilt,
    find_peaks
)

from matplotlib.patches import Patch


# ==========================================================================
# USER SETTINGS
# ==========================================================================

MODE = "PASSIVE"


VIDEO_PATH = r"E:\Exported_Thermal_IRSoft_Alwar\127_Passive_Thermal_32_38.mpg"

MARKER_CSV = r"E:\all_MARKERS_files\All_Markers_ALWAR\127_Passive_Markers.csv"

SAVE_DIR = r"D:\Tihar_thermal_data_Input\mean_roi_temp_csv_saved"


# --------------------------------------------------------------------------
# Processing settings
# --------------------------------------------------------------------------

REUSE_FRAME_CACHE = False
# True = do not process the video again if frame cache already exists.


SHOW_PREVIEW = False

SHOW_GRAPH = True


DELTA_FROM_FIRST = False
# True = temperature plotted as change from first valid question.


EMA_ALPHA = 0.4
# Landmark smoothing.


MIN_FACE_FRACTION = 0.5

MIN_FRAME_COVERAGE = 0.9


# ==========================================================================
# BREATHING SETTINGS
# ==========================================================================
#
# These follow the reference breathing code.
#
# Reference:
# BREATH_LOW_HZ  = 0.10
# BREATH_HIGH_HZ = 0.60
# BREATH_FS      = 10.0
# ==========================================================================


BREATH_LOW_HZ = 0.10

BREATH_HIGH_HZ = 0.60

BREATH_FS = 10.0

BREATH_FILTER_ORDER = 2


# Minimum amount of breathing signal required
# before attempting BPM calculation.

BREATH_MIN_WAVE_SEC = 4.0


# Minimum duration required for BPM.

BREATH_MIN_BPM_SEC = 15.0


# If there is a gap longer than this,
# treat it as a separate breathing segment.

BREATH_GAP_RESET_SEC = 2.0


# ==========================================================================
# QUESTIONS
# ==========================================================================

N_QUESTIONS = {
    "PASSIVE": 48,
    "HDRS": 17
}


# ==========================================================================
# ROIs USED FOR TEMPERATURE GRAPH
# ==========================================================================

ROIS = [
    "Forehead",
    "Nose_Tip",
    "Right_Cheek",
    "Left_Cheek"
]


ROI_LABEL = {
    "Forehead": "Forehead",
    "Nose_Tip": "Nose tip",
    "Right_Cheek": "Right cheek",
    "Left_Cheek": "Left cheek"
}


# ==========================================================================
# BREATHING ROI
# ==========================================================================

BREATHING_ROI_NAME = "Breathing"


# ==========================================================================
# PASSIVE QUESTION CATEGORIES
# ==========================================================================

PASSIVE_CATEGORIES = [
    {
        "start": 1,
        "end": 10,
        "label": "Demographics"
    },

    {
        "start": 11,
        "end": 17,
        "label": "Family Info"
    },

    {
        "start": 18,
        "end": 24,
        "label": "Financial"
    },

    {
        "start": 25,
        "end": 28,
        "label": "Education"
    },

    {
        "start": 29,
        "end": 34,
        "label": "Misc"
    },

    {
        "start": 35,
        "end": 46,
        "label": "Case Centric"
    },

    {
        "start": 47,
        "end": 48,
        "label": "Anger / Impulsive Decision"
    }
]


# ==========================================================================
# MODE VALIDATION
# ==========================================================================

MODE = MODE.strip().upper()

if MODE not in N_QUESTIONS:

    raise ValueError(
        "MODE must be 'PASSIVE' or 'HDRS'"
    )


# ==========================================================================
# OUTPUT FILES
# ==========================================================================

SUBJECT_ID = os.path.basename(
    VIDEO_PATH
).split("_")[0]


TAG = f"{SUBJECT_ID}_{MODE.title()}"


OUT_CSV = os.path.join(
    SAVE_DIR,
    f"{TAG}_Questionwise_Mean_Temperature.csv"
)


OUT_PNG = os.path.join(
    SAVE_DIR,
    f"{TAG}_Questionwise_Temperature_BPM.png"
)


CACHE_CSV = os.path.join(
    SAVE_DIR,
    f"{TAG}_frame_temperatures_breathing_cache.csv"
)


CATEGORY_BPM_CSV = os.path.join(
    SAVE_DIR,
    f"{TAG}_Category_BPM.csv"
)


os.makedirs(
    SAVE_DIR,
    exist_ok=True
)


# ==========================================================================
# SAFETY CHECK
# ==========================================================================

for label, p in (
    ("video", VIDEO_PATH),
    ("marker", MARKER_CSV)
):

    if MODE.lower() not in os.path.basename(p).lower():

        print(
            f"WARNING: MODE is {MODE} but the "
            f"{label} file name does not contain "
            f"'{MODE.lower()}': "
            f"{os.path.basename(p)}"
        )


# ==========================================================================
# 1. PASSIVE MARKER FILE
# ==========================================================================


def boundaries_passive(path):

    m = pd.read_csv(path)

    for c in (
        "start_time",
        "next_question_time"
    ):

        if c not in m.columns:

            raise ValueError(
                f"Passive marker file has no '{c}' column."
            )

    m["start_time"] = pd.to_datetime(
        m["start_time"],
        utc=True
    )

    m["next_question_time"] = pd.to_datetime(
        m["next_question_time"],
        utc=True
    )

    if len(m) != 48:

        print(
            f"WARNING: expected 48 Passive rows, "
            f"found {len(m)}."
        )

    video_start = m.loc[
        0,
        "start_time"
    ]

    if pd.isna(video_start):

        raise ValueError(
            "Row 0 start_time is empty - "
            "video start unknown."
        )

    b = [0.0]

    for t in m[
        "next_question_time"
    ]:

        b.append(
            (
                t - video_start
            ).total_seconds()
            if pd.notna(t)
            else np.nan
        )

    return b


# ==========================================================================
# 2. HDRS MARKER FUNCTION
# ==========================================================================


def boundaries_hdrs(path):

    m = pd.read_csv(path)

    for c in (
        "marker_type",
        "question_order",
        "timestamp_ms"
    ):

        if c not in m.columns:

            raise ValueError(
                f"HDRS marker file has no '{c}' column."
            )

    m["mt"] = (
        m["marker_type"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    m["ms"] = pd.to_numeric(
        m["timestamp_ms"],
        errors="coerce"
    )

    start, lock, submit = (
        m[m.mt == k]
        for k in (
            "start",
            "lock",
            "submit"
        )
    )

    if len(start) != 1:

        raise ValueError(
            f"Expected 1 START, found {len(start)}"
        )

    if len(lock) != 17:

        raise ValueError(
            f"Expected 17 LOCK, found {len(lock)}"
        )

    if len(submit) != 1:

        raise ValueError(
            f"Expected 1 SUBMIT, found {len(submit)}"
        )

    lock = lock.sort_values(
        "question_order"
    )

    if (
        lock["question_order"]
        .astype(int)
        .tolist()
        != list(range(1, 18))
    ):

        raise ValueError(
            "LOCK question_order is not exactly 1..17."
        )

    start_ms = float(
        start.iloc[0]["ms"]
    )

    lock_rel = (
        (
            lock["ms"].astype(float)
            - start_ms
        )
        / 1000.0
    ).tolist()

    submit_rel = (
        float(
            submit.iloc[0]["ms"]
        )
        - start_ms
    ) / 1000.0

    return (
        [0.0]
        + lock_rel[1:]
        + [submit_rel]
    )


# ==========================================================================
# 3. BUILD QUESTIONS
# ==========================================================================


def build_questions(b):

    questions = []

    for i in range(
        len(b) - 1
    ):

        s = b[i]

        e = b[i + 1]

        reason = None

        if not (
            np.isfinite(s)
            and np.isfinite(e)
        ):

            reason = (
                "missing marker time"
            )

        elif e <= s:

            reason = (
                f"non-positive interval "
                f"({e - s:.3f}s)"
            )

        elif i >= 1:

            earlier = [
                x
                for x in b[:i]
                if np.isfinite(x)
            ]

            if (
                earlier
                and s < max(earlier)
            ):

                reason = (
                    "start boundary is out of order "
                    "(earlier than a previous marker)"
                )

        questions.append(
            {
                "q": i + 1,
                "start": s,
                "end": e,
                "skip_reason": reason
            }
        )

    return questions


# ==========================================================================
# 4. LANDMARK EMA SMOOTHER
# ==========================================================================


class LandmarkEMASmoother:

    def __init__(
        self,
        alpha=0.4
    ):

        self.alpha = alpha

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
                for lm
                in face_landmarks.landmark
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
                + (1 - self.alpha)
                * self.prev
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


# ==========================================================================
# 5. PIXEL EXTRACTION
# ==========================================================================


def extract_pixels(
    image,
    shape_type,
    geometry
):

    h, w = image.shape[:2]


    if shape_type == "box":

        (x1, y1), (x2, y2) = [
            (
                int(p[0]),
                int(p[1])
            )
            for p in geometry
        ]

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


    if shape_type == "polygon":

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

        if len(pts) < 3:

            return np.array(
                [],
                dtype=image.dtype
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


    raise ValueError(
        f"Unknown shape_type: {shape_type}"
    )


# ==========================================================================
# 6. VIDEO FPS
# ==========================================================================


def get_video_fps(path):

    cap = cv2.VideoCapture(path)

    if not cap.isOpened():

        raise RuntimeError(
            f"Could not open video:\n{path}"
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    n = cap.get(
        cv2.CAP_PROP_FRAME_COUNT
    )

    cap.release()

    if (
        not fps
        or fps <= 0
        or np.isnan(fps)
    ):

        print(
            "WARNING: could not read FPS, "
            "using 25.0"
        )

        fps = 25.0

    return fps, n


# ==========================================================================
# 7. BREATHING FILTER
# ==========================================================================


BREATH_SOS = butter(
    BREATH_FILTER_ORDER,
    [
        BREATH_LOW_HZ,
        BREATH_HIGH_HZ
    ],
    btype="bandpass",
    fs=BREATH_FS,
    output="sos"
)


# ==========================================================================
# 8. EMA DETRENDING
# ==========================================================================


def ema_detrend(x):

    """
    Remove slow temperature drift.

    Same basic approach as the reference breathing code.
    """

    x = np.asarray(
        x,
        dtype=float
    )

    if len(x) == 0:

        return x

    alpha = (
        1.0
        - np.exp(
            -1.0
            / (
                10.0
                * BREATH_FS
            )
        )
    )

    trend = np.zeros_like(x)

    trend[0] = x[0]

    for i in range(
        1,
        len(x)
    ):

        trend[i] = (
            alpha * x[i]
            + (1 - alpha)
            * trend[i - 1]
        )

    return (
        x - trend
    )


# ==========================================================================
# 9. BPM FROM PEAKS / FFT
# ==========================================================================


def bpm_from_peaks_or_fft(
    peak_times,
    yg
):

    """
    BPM calculation based on the reference code:

    >= 3 peaks:
        BPM = 60 / median(inter-peak interval)

    Otherwise:
        dominant FFT frequency in the breathing band.
    """

    peak_times = np.asarray(
        peak_times,
        dtype=float
    )

    if len(peak_times) >= 3:

        intervals = np.diff(
            peak_times
        )

        return (
            60.0
            / float(
                np.median(
                    intervals
                )
            )
        )


    if len(yg) < 2:

        return np.nan


    n_fft = 4096

    windowed = (
        yg
        * np.hanning(
            len(yg)
        )
    )

    spectrum = np.abs(
        np.fft.rfft(
            windowed,
            n=n_fft
        )
    )

    freqs = np.fft.rfftfreq(
        n_fft,
        d=1.0 / BREATH_FS
    )

    band = (
        (freqs >= BREATH_LOW_HZ)
        &
        (freqs <= BREATH_HIGH_HZ)
    )

    if not band.any():

        return np.nan

    return float(
        freqs[band][
            np.argmax(
                spectrum[band]
            )
        ]
        * 60.0
    )


# ==========================================================================
# 10. PROCESS ONE BREATHING SEGMENT
# ==========================================================================


def process_breathing_segment(
    t,
    v
):

    """
    Offline zero-phase breathing analysis.

    t = actual video timestamps
    v = breathing ROI temperature

    Returns:

        {
            "bpm": BPM,
            "duration": duration,
            "peaks": peak times,
            "tg": resampled time,
            "yg": filtered breathing wave
        }

    or None if too short.
    """

    t = np.asarray(
        t,
        dtype=float
    )

    v = np.asarray(
        v,
        dtype=float
    )


    if len(t) < 2:

        return None


    duration = (
        t[-1] - t[0]
    )


    if duration < BREATH_MIN_WAVE_SEC:

        return None


    # --------------------------------------------------------------
    # Resample to 10 Hz
    # --------------------------------------------------------------

    tg = np.arange(
        t[0],
        t[-1],
        1.0 / BREATH_FS
    )


    if len(tg) < 30:

        return None


    vg = np.interp(
        tg,
        t,
        v
    )


    # --------------------------------------------------------------
    # Remove slow temperature drift
    # --------------------------------------------------------------

    vg = ema_detrend(
        vg
    )


    # --------------------------------------------------------------
    # Zero-phase band-pass
    # --------------------------------------------------------------

    try:

        yg = sosfiltfilt(
            BREATH_SOS,
            vg
        )

    except ValueError:

        return None


    # --------------------------------------------------------------
    # Peak detection
    # --------------------------------------------------------------

    signal_std = np.std(
        yg
    )

    if signal_std <= 0:

        return None


    min_peak_distance = max(
        1,
        int(
            BREATH_FS
            / BREATH_HIGH_HZ
        )
    )


    peaks, _ = find_peaks(
        yg,
        distance=min_peak_distance,
        prominence=0.25 * signal_std
    )


    peak_times = tg[
        peaks
    ]


    # --------------------------------------------------------------
    # BPM
    # --------------------------------------------------------------

    bpm = np.nan

    if duration >= BREATH_MIN_BPM_SEC:

        bpm = bpm_from_peaks_or_fft(
            peak_times,
            yg
        )


    return {
        "bpm": bpm,
        "duration": duration,
        "peaks": peak_times,
        "tg": tg,
        "yg": yg
    }


# ==========================================================================
# 11. CALCULATE BPM FOR ONE CATEGORY
# ==========================================================================


def calculate_category_bpm(
    frames,
    category,
    questions
):

    """
    Calculate BPM for one question category.

    Example:

        Demographics
        Q1 -> Q10

    The raw breathing ROI samples belonging to Q1-Q10
    are combined and analyzed.

    If a long face-detection gap exists, the signal is
    automatically split into separate continuous segments.

    Segment BPMs are combined using duration-weighting.
    """

    q_start = category["start"]

    q_end = category["end"]


    # --------------------------------------------------------------
    # Get question timing
    # --------------------------------------------------------------

    category_questions = [
        q
        for q in questions
        if (
            q["q"] >= q_start
            and q["q"] <= q_end
            and not q["skip_reason"]
        )
    ]


    if not category_questions:

        return {
            "category": category["label"],
            "questions": f"Q{q_start}-Q{q_end}",
            "start": np.nan,
            "end": np.nan,
            "duration": np.nan,
            "BPM": np.nan,
            "valid_segments": 0
        }


    category_start = min(
        q["start"]
        for q in category_questions
    )

    category_end = max(
        q["end"]
        for q in category_questions
    )


    # --------------------------------------------------------------
    # Select breathing samples
    # --------------------------------------------------------------

    sub = frames[
        (
            frames["question"]
            >= q_start
        )
        &
        (
            frames["question"]
            <= q_end
        )
        &
        (
            frames["face_detected"]
            == True
        )
        &
        (
            frames["Breathing"]
            .notna()
        )
    ].copy()


    if len(sub) < 2:

        return {
            "category": category["label"],
            "questions": f"Q{q_start}-Q{q_end}",
            "start": category_start,
            "end": category_end,
            "duration": category_end - category_start,
            "BPM": np.nan,
            "valid_segments": 0
        }


    sub = sub.sort_values(
        "time_sec"
    )


    # --------------------------------------------------------------
    # Split into continuous breathing segments
    # --------------------------------------------------------------

    t_all = (
        sub["time_sec"]
        .to_numpy(
            dtype=float
        )
    )

    v_all = (
        sub["Breathing"]
        .to_numpy(
            dtype=float
        )
    )


    segments = []


    seg_t = [t_all[0]]

    seg_v = [v_all[0]]


    for i in range(
        1,
        len(t_all)
    ):

        gap = (
            t_all[i]
            - t_all[i - 1]
        )


        if gap > BREATH_GAP_RESET_SEC:

            segments.append(
                (
                    np.asarray(
                        seg_t
                    ),
                    np.asarray(
                        seg_v
                    )
                )
            )

            seg_t = [
                t_all[i]
            ]

            seg_v = [
                v_all[i]
            ]

        else:

            seg_t.append(
                t_all[i]
            )

            seg_v.append(
                v_all[i]
            )


    # Add final segment

    segments.append(
        (
            np.asarray(
                seg_t
            ),
            np.asarray(
                seg_v
            )
        )
    )


    # --------------------------------------------------------------
    # Analyze each continuous segment
    # --------------------------------------------------------------

    results = []


    for t_seg, v_seg in segments:

        result = process_breathing_segment(
            t_seg,
            v_seg
        )

        if (
            result is not None
            and not np.isnan(
                result["bpm"]
            )
        ):

            results.append(
                result
            )


    # --------------------------------------------------------------
    # No valid BPM
    # --------------------------------------------------------------

    if not results:

        return {
            "category": category["label"],
            "questions": f"Q{q_start}-Q{q_end}",
            "start": category_start,
            "end": category_end,
            "duration": category_end - category_start,
            "BPM": np.nan,
            "valid_segments": 0
        }


    # --------------------------------------------------------------
    # Duration-weighted average BPM
    # --------------------------------------------------------------

    bpms = np.array(
        [
            r["bpm"]
            for r in results
        ],
        dtype=float
    )


    durations = np.array(
        [
            r["duration"]
            for r in results
        ],
        dtype=float
    )


    avg_bpm = float(
        np.average(
            bpms,
            weights=durations
        )
    )


    return {
        "category": category["label"],
        "questions": f"Q{q_start}-Q{q_end}",
        "start": category_start,
        "end": category_end,
        "duration": category_end - category_start,
        "BPM": avg_bpm,
        "valid_segments": len(results)
    }


# ==========================================================================
# 12. VIDEO PROCESSING
# ==========================================================================


def process_video(
    valid_q,
    fps
):

    import mediapipe as mp
    import utilities as ut
    import utility_linear_mapping as ulm


    # ----------------------------------------------------------------------
    # Calibration
    # ----------------------------------------------------------------------

    pixel_column = (
        ulm.get_one_pixel_column(
            VIDEO_PATH
        )
    )


    min_t, max_t, first_px, last_px = (
        ulm
        .get_first_last_element_from_OnePixelColumn_AND_min_max_from_filename(
            pixel_column,
            VIDEO_PATH
        )
    )


    print(
        f"\nCalibration: "
        f"{min_t} - {max_t} C | "
        f"legend pixels "
        f"{first_px} -> {last_px}"
    )


    # ----------------------------------------------------------------------
    # MediaPipe
    # ----------------------------------------------------------------------

    face_mesh = (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    )


    smoother = LandmarkEMASmoother(
        EMA_ALPHA
    )


    starts = np.array(
        [
            q["start"]
            for q in valid_q
        ]
    )


    ends = np.array(
        [
            q["end"]
            for q in valid_q
        ]
    )


    qnums = [
        q["q"]
        for q in valid_q
    ]


    last_end = ends.max()


    # ----------------------------------------------------------------------
    # Open video
    # ----------------------------------------------------------------------

    cap = cv2.VideoCapture(
        VIDEO_PATH
    )


    records = []

    frame_number = -1

    last_time = 0.0

    ended_early = False

    stopped_by_user = False

    warned_pos = False

    next_report = 30.0


    print(
        "\nProcessing video...\n"
    )


    try:

        while True:

            ok, frame = cap.read()


            if not ok:

                ended_early = (
                    last_time
                    < last_end - 1.0
                )

                break


            frame_number += 1


            # ==========================================================
            # ACTUAL VIDEO TIMESTAMP
            # ==========================================================

            t = (
                cap.get(
                    cv2.CAP_PROP_POS_MSEC
                )
                / 1000.0
            )


            # Fallback only if timestamps are unusable

            if (
                frame_number > 0
                and t <= last_time
            ):

                t = (
                    last_time
                    + 1.0 / fps
                )


                if not warned_pos:

                    print(
                        "WARNING: video timestamps "
                        "not available/monotonic. "
                        "Using FPS fallback."
                    )

                    warned_pos = True


            last_time = t


            if t >= next_report:

                print(
                    f"Frame {frame_number} | "
                    f"Time {t:.1f}s / "
                    f"{last_end:.1f}s"
                )

                next_report += 30.0


            if t >= last_end:

                break


            # ==========================================================
            # DETERMINE QUESTION
            # ==========================================================

            idx = (
                int(
                    np.searchsorted(
                        starts,
                        t,
                        side="right"
                    )
                )
                - 1
            )


            if (
                idx < 0
                or t >= ends[idx]
            ):

                continue


            question_number = qnums[idx]


            # ==========================================================
            # GREY FRAME
            # ==========================================================

            grey = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )


            # ONLY for face detection

            transformed = (
                ut.get_transformed_image(
                    grey
                )
            )


            res = face_mesh.process(
                cv2.cvtColor(
                    transformed,
                    cv2.COLOR_GRAY2BGR
                )
            )


            # ==========================================================
            # FRAME RECORD
            # ==========================================================

            rec = {
                "frame_number":
                    frame_number,

                "time_sec":
                    round(t, 3),

                "question":
                    question_number,

                "face_detected":
                    False,

                "Breathing":
                    np.nan,

                **{
                    r: np.nan
                    for r in ROIS
                }
            }


            # ==========================================================
            # FACE FOUND
            # ==========================================================

            if res.multi_face_landmarks:

                rec[
                    "face_detected"
                ] = True


                lm = smoother.smooth(
                    res.multi_face_landmarks[0]
                )


                # ------------------------------------------------------
                # Forehead
                # ------------------------------------------------------

                forehead_pts, _, _ = (
                    ut.get_forhead_poly_coords(
                        transformed,
                        lm
                    )
                )


                # ------------------------------------------------------
                # Cheeks
                # ------------------------------------------------------

                cheek_l, cheek_r, _ = (
                    ut.get_cheeks_coordinates(
                        transformed,
                        lm,
                        [],
                        []
                    )
                )


                # ------------------------------------------------------
                # Nose
                # ------------------------------------------------------

                nose_tl, nose_br, _ = (
                    ut.get_nose_tip_coordinates(
                        transformed,
                        lm
                    )
                )


                # ------------------------------------------------------
                # Breathing ROI
                # ------------------------------------------------------

                breathing_tl, breathing_br, _ = (
                    ut.get_breathing_roi_cords(
                        transformed,
                        lm
                    )
                )


                # ======================================================
                # ROI GEOMETRY
                # ======================================================

                geometry = {

                    "Forehead": (
                        "polygon",
                        forehead_pts
                    ),

                    "Left_Cheek": (
                        "polygon",
                        cheek_l
                    ),

                    "Right_Cheek": (
                        "polygon",
                        cheek_r
                    ),

                    "Nose_Tip": (
                        "box",
                        (
                            nose_tl,
                            nose_br
                        )
                    ),

                    "Breathing": (
                        "box",
                        (
                            breathing_tl,
                            breathing_br
                        )
                    )
                }


                # ======================================================
                # TEMPERATURE EXTRACTION
                # ======================================================

                for roi, (
                    shape,
                    geom
                ) in geometry.items():

                    px = extract_pixels(
                        grey,
                        shape,
                        geom
                    )


                    if px.size:

                        temp = (
                            ulm.map_pixel_to_temperature(
                                px.astype(
                                    np.float64
                                ),
                                min_t,
                                max_t,
                                first_px,
                                last_px
                            )
                        )


                        rec[roi] = float(
                            np.mean(temp)
                        )


            else:

                # Reset landmark smoother after face loss

                smoother.reset()


            records.append(
                rec
            )


            # ==========================================================
            # PREVIEW
            # ==========================================================

            if SHOW_PREVIEW:

                cv2.imshow(
                    "Processing",
                    frame
                )


                if (
                    cv2.waitKey(1)
                    & 0xFF
                    == ord("q")
                ):

                    stopped_by_user = True

                    break


    except KeyboardInterrupt:

        stopped_by_user = True

        print(
            "\nStopped by user."
        )


    cap.release()

    face_mesh.close()

    cv2.destroyAllWindows()


    info = {
        "frames_read":
            frame_number + 1,

        "last_time":
            last_time,

        "ended_early":
            ended_early,

        "stopped_by_user":
            stopped_by_user
    }


    return records, info


# ==========================================================================
# 13. MAIN
# ==========================================================================


def main():

    print(
        "=" * 70
    )

    print(
        f"{MODE} MARKERS | "
        f"Subject {SUBJECT_ID}"
    )

    print(
        "=" * 70
    )


    # ----------------------------------------------------------------------
    # Marker boundaries
    # ----------------------------------------------------------------------

    if MODE == "PASSIVE":

        boundaries = (
            boundaries_passive(
                MARKER_CSV
            )
        )

    else:

        boundaries = (
            boundaries_hdrs(
                MARKER_CSV
            )
        )


    questions = build_questions(
        boundaries
    )


    skipped = [
        q
        for q in questions
        if q["skip_reason"]
    ]


    valid_q = [
        q
        for q in questions
        if not q["skip_reason"]
    ]


    if not valid_q:

        raise RuntimeError(
            "No valid questions found."
        )


    # ----------------------------------------------------------------------
    # Print question timing
    # ----------------------------------------------------------------------

    print(
        f"{'Q':<5}"
        f"{'Start':>10}"
        f"{'End':>10}"
        f"{'Dur':>10}"
    )


    for q in questions:

        duration = (
            q["end"]
            - q["start"]
        )


        print(
            f"Q{q['q']:02d} "
            f"{q['start']:>9.3f} "
            f"{q['end']:>9.3f} "
            f"{duration:>9.3f}"
        )


    # ----------------------------------------------------------------------
    # FPS
    # ----------------------------------------------------------------------

    fps, _ = get_video_fps(
        VIDEO_PATH
    )


    print(
        f"\nContainer FPS: {fps}"
    )


    # ----------------------------------------------------------------------
    # Video processing / cache
    # ----------------------------------------------------------------------

    if (
        REUSE_FRAME_CACHE
        and os.path.exists(
            CACHE_CSV
        )
    ):

        print(
            f"\nReusing frame cache:\n"
            f"{CACHE_CSV}"
        )


        frames = pd.read_csv(
            CACHE_CSV
        )


        frames[
            "face_detected"
        ] = (
            frames[
                "face_detected"
            ]
            .astype(str)
            .str.lower()
            == "true"
        )


    else:

        records, info = (
            process_video(
                valid_q,
                fps
            )
        )


        frames = pd.DataFrame(
            records,
            columns=[
                "frame_number",
                "time_sec",
                "question",
                "face_detected",
                "Breathing"
            ]
            + ROIS
        )


        frames.to_csv(
            CACHE_CSV,
            index=False
        )


        print(
            f"\nFrame cache saved:\n"
            f"{CACHE_CSV}"
        )


    # ==========================================================================
    # QUESTION-WISE TEMPERATURE ANALYSIS
    # ==========================================================================

    rows = []


    for q in questions:

        duration = (
            q["end"]
            - q["start"]
        )


        row = {

            "Question":
                f"Q{q['q']:02d}",

            "Question_Number":
                q["q"],

            "Start_Seconds":
                round(
                    q["start"],
                    3
                ),

            "End_Seconds":
                round(
                    q["end"],
                    3
                ),

            "Duration_Seconds":
                round(
                    duration,
                    3
                )
        }


        if q["skip_reason"]:

            row.update(
                {
                    "Status":
                        "SKIPPED: "
                        + q["skip_reason"],

                    "Frames_In_Interval":
                        0,

                    "Face_Frames":
                        0,

                    "Face_Fraction":
                        np.nan,

                    "Frame_Coverage":
                        np.nan
                }
            )


            for roi in ROIS:

                row[
                    f"{roi}_Mean_C"
                ] = np.nan

                row[
                    f"{roi}_Std_C"
                ] = np.nan

                row[
                    f"{roi}_Valid_Frames"
                ] = 0


        else:

            sub = frames[
                frames[
                    "question"
                ]
                == q["q"]
            ]


            face = sub[
                sub[
                    "face_detected"
                ]
            ]


            n_fr = len(sub)

            n_face = len(face)


            # --------------------------------------------------------------
            # Frame coverage
            # --------------------------------------------------------------

            expected = (
                duration * fps
            )


            coverage = (
                n_fr / expected
                if expected > 0
                else np.nan
            )


            face_fraction = (
                n_face / n_fr
                if n_fr
                else np.nan
            )


            flags = []


            if (
                np.isnan(coverage)
                or coverage
                < MIN_FRAME_COVERAGE
            ):

                flags.append(
                    "video does not cover this question"
                )


            if n_fr == 0:

                flags.append(
                    "no frames read"
                )


            elif (
                np.isnan(face_fraction)
                or face_fraction
                < MIN_FACE_FRACTION
            ):

                flags.append(
                    "few face detections"
                )


            row.update(
                {
                    "Status":
                        (
                            "LOW DATA: "
                            + "; ".join(flags)
                            if flags
                            else "OK"
                        ),

                    "Frames_In_Interval":
                        n_fr,

                    "Face_Frames":
                        n_face,

                    "Face_Fraction":
                        (
                            round(
                                face_fraction,
                                3
                            )
                            if n_fr
                            else np.nan
                        ),

                    "Frame_Coverage":
                        round(
                            coverage,
                            3
                        )
                }
            )


            # --------------------------------------------------------------
            # Temperature statistics
            # --------------------------------------------------------------

            for roi in ROIS:

                values = (
                    face[roi]
                    .dropna()
                )


                row[
                    f"{roi}_Mean_C"
                ] = (
                    round(
                        float(
                            values.mean()
                        ),
                        4
                    )
                    if len(values)
                    else np.nan
                )


                row[
                    f"{roi}_Std_C"
                ] = (
                    round(
                        float(
                            values.std(
                                ddof=0
                            )
                        ),
                        4
                    )
                    if len(values)
                    else np.nan
                )


                row[
                    f"{roi}_Valid_Frames"
                ] = len(values)


        rows.append(
            row
        )


    # ----------------------------------------------------------------------
    # Temperature DataFrame
    # ----------------------------------------------------------------------

    out = pd.DataFrame(
        rows
    )


    # ----------------------------------------------------------------------
    # Save temperature CSV
    # ----------------------------------------------------------------------

    out.to_csv(
        OUT_CSV,
        index=False
    )


    print(
        f"\nTemperature CSV saved:\n"
        f"{OUT_CSV}"
    )


    # ==========================================================================
    # CATEGORY-WISE BREATHING BPM
    # ==========================================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "CATEGORY-WISE BREATHING RATE"
    )

    print(
        "=" * 70
    )


    category_results = []


    if MODE == "PASSIVE":

        for category in PASSIVE_CATEGORIES:

            result = (
                calculate_category_bpm(
                    frames,
                    category,
                    questions
                )
            )


            category_results.append(
                result
            )


            if np.isnan(
                result["BPM"]
            ):

                bpm_text = "N/A"

            else:

                bpm_text = (
                    f"{result['BPM']:.2f}"
                )


            print(
                f"{result['category']:<30} "
                f"{result['questions']:<10} "
                f"-> {bpm_text} breaths/min"
            )


    # ----------------------------------------------------------------------
    # Category BPM DataFrame
    # ----------------------------------------------------------------------

    category_bpm_df = pd.DataFrame(
        category_results
    )


    # ----------------------------------------------------------------------
    # Save category BPM CSV
    # ----------------------------------------------------------------------

    category_bpm_df.to_csv(
        CATEGORY_BPM_CSV,
        index=False
    )


    print(
        f"\nCategory BPM CSV saved:\n"
        f"{CATEGORY_BPM_CSV}"
    )


    # ==========================================================================
    # GRAPH
    # ==========================================================================

    fig, ax = plt.subplots(
        figsize=(22, 10)
    )


    x = out[
        "Question_Number"
    ].to_numpy()


    # ----------------------------------------------------------------------
    # ROI temperature lines
    # ----------------------------------------------------------------------

    for roi in ROIS:

        y = out[
            f"{roi}_Mean_C"
        ].to_numpy(
            dtype=float
        )


        if (
            DELTA_FROM_FIRST
            and np.any(
                ~np.isnan(y)
            )
        ):

            y = (
                y
                - y[
                    ~np.isnan(y)
                ][0]
            )


        ax.plot(
            x,
            y,
            marker="o",
            markersize=5,
            linewidth=2,
            label=ROI_LABEL[roi]
        )


    # ----------------------------------------------------------------------
    # Skipped question shading
    # ----------------------------------------------------------------------

    for qn in out.loc[
        out[
            "Status"
        ]
        .str.startswith(
            "SKIPPED"
        ),
        "Question_Number"
    ]:

        ax.axvspan(
            qn - 0.5,
            qn + 0.5,
            color="grey",
            alpha=0.30
        )


    # ----------------------------------------------------------------------
    # Low data shading
    # ----------------------------------------------------------------------

    low = out[
        out[
            "Status"
        ]
        .str.startswith(
            "LOW"
        )
    ]


    for qn in low[
        "Question_Number"
    ]:

        ax.axvspan(
            qn - 0.5,
            qn + 0.5,
            color="orange",
            alpha=0.20
        )


    # ==========================================================================
    # CATEGORY PARTITION LINES + BPM
    # ==========================================================================

    if MODE == "PASSIVE":

        # --------------------------------------------------------------
        # Vertical partition lines
        # --------------------------------------------------------------

        category_boundaries = [
            10.5,
            17.5,
            24.5,
            28.5,
            34.5,
            46.5
        ]


        for boundary in category_boundaries:

            ax.axvline(
                x=boundary,
                linestyle="--",
                linewidth=2,
                alpha=0.75
            )


        # --------------------------------------------------------------
        # Category names + BPM
        # --------------------------------------------------------------

        for i, category in enumerate(
            PASSIVE_CATEGORIES
        ):

            center = (
                category["start"]
                + category["end"]
            ) / 2


            bpm_value = (
                category_results[i][
                    "BPM"
                ]
            )


            if np.isnan(
                bpm_value
            ):

                bpm_text = (
                    "BPM: N/A"
                )

            else:

                bpm_text = (
                    f"BPM: {bpm_value:.1f}"
                )


            # ----------------------------------------------------------
            # Category name
            # ----------------------------------------------------------

            ax.text(
                center,
                1.075,
                category["label"],
                transform=(
                    ax.get_xaxis_transform()
                ),
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                clip_on=False
            )


            # ----------------------------------------------------------
            # BPM value
            # ----------------------------------------------------------

            ax.text(
                center,
                1.035,
                bpm_text,
                transform=(
                    ax.get_xaxis_transform()
                ),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                clip_on=False
            )


        # --------------------------------------------------------------
        # Horizontal separator below category/BPM area
        # --------------------------------------------------------------

        ax.plot(
            [0.5, 48.5],
            [1.015, 1.015],
            transform=(
                ax.get_xaxis_transform()
            ),
            linewidth=1.5,
            clip_on=False
        )


    # ==========================================================================
    # LEGEND
    # ==========================================================================

    handles, labels = (
        ax.get_legend_handles_labels()
    )


    if len(skipped):

        handles.append(
            Patch(
                color="grey",
                alpha=0.30
            )
        )

        labels.append(
            "Skipped"
        )


    if len(low):

        handles.append(
            Patch(
                color="orange",
                alpha=0.20
            )
        )

        labels.append(
            "Low data"
        )


    ax.legend(
        handles,
        labels,
        loc="best"
    )


    # ==========================================================================
    # X AXIS
    # ==========================================================================

    ax.set_xticks(
        x
    )


    ax.set_xticklabels(
        [
            f"Q{n}"
            for n in x
        ],
        rotation=90,
        fontsize=8
    )


    ax.set_xlim(
        0.5,
        len(x) + 0.5
    )


    ax.set_xlabel(
        "Question"
    )


    # ==========================================================================
    # Y AXIS
    # ==========================================================================

    ax.set_ylabel(
        (
            "Change from first valid question (°C)"
            if DELTA_FROM_FIRST
            else "Mean temperature (°C)"
        )
    )


    # ==========================================================================
    # TITLE
    # ==========================================================================

    ax.set_title(
        (
            f"Subject {SUBJECT_ID} - "
            f"Passive Interrogation\n"
            f"Question-wise Mean ROI Temperature "
            f"and Category-wise Breathing Rate"
        ),
        fontsize=15,
        fontweight="bold",
        pad=55
    )


    # ==========================================================================
    # GRID
    # ==========================================================================

    ax.grid(
        alpha=0.3
    )


    # ==========================================================================
    # SAVE GRAPH
    # ==========================================================================

    fig.tight_layout()


    fig.savefig(
        OUT_PNG,
        dpi=300,
        bbox_inches="tight"
    )


    print(
        f"\nGraph saved:\n"
        f"{OUT_PNG}"
    )


    # ==========================================================================
    # SHOW GRAPH
    # ==========================================================================

    if SHOW_GRAPH:

        plt.show()


    print(
        "\n"
        + "=" * 70
    )

    print(
        "DONE"
    )

    print(
        "=" * 70
    )


# ==========================================================================
# RUN
# ==========================================================================

if __name__ == "__main__":

    main()
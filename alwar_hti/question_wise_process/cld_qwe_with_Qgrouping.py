# ==========================================================================
# FOR QUESTION ROI mean temp graph
#
# By Akash V.
#
# ==========================================================================
# QUESTION-WISE MEAN ROI TEMPERATURE
# (Forehead, Nose tip, Right cheek, Left cheek)
#
# Works for PASSIVE (48 questions) and HDRS (17 questions)
# - the two marker formats are handled by two completely separate functions.
#
# Needs in the same folder:
#     utilities.py
#     utility_linear_mapping.py
#
# Flow
#   1. read marker CSV -> question boundaries in seconds relative to video start
#   2. run video once -> per-frame mean temperature of each ROI
#      (raw grey frame, calibrated with the legend)
#      -> saved to a frame-cache CSV
#   3. per question -> mean of the per-frame ROI means (frames with a face only)
#   4. save summary CSV + graph
#
# Marker logic
#   PASSIVE  Q01 = video start -> row1 next_question_time
#            Qn  = row(n-1) next_question_time -> row(n) next_question_time
#
#   HDRS     Q01 = start -> LOCK Q2
#            Qn  = LOCK Qn -> LOCK Q(n+1)
#            Q17 = LOCK Q17 -> SUBMIT
#
# A question whose interval is not genuine (missing time, end <= start,
# or its start boundary is earlier than an earlier boundary) is SKIPPED,
# logged with the reason, and left as a gap in the graph.
#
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

MODE = "PASSIVE"             # "PASSIVE" or "HDRS"
# MODE = "HDRS"              # "PASSIVE" or "HDRS"


VIDEO_PATH = r"E:\Exported_Thermal_IRSoft_Alwar\127_Passive_Thermal_32_38.mpg"
# VIDEO_PATH = r"E:\Exported_Thermal_IRSoft_Sabarmati\44_HDRS_Thermal_25_40.mpg"


MARKER_CSV = r"E:\all_MARKERS_files\All_Markers_ALWAR\127_Passive_Markers.csv"
# MARKER_CSV = r"E:\all_MARKERS_files\All_Markers_SABARMATI\44_HDRS_Markers.csv"


SAVE_DIR = r"D:\Tihar_thermal_data_Input\mean_roi_temp_csv_saved"


REUSE_FRAME_CACHE = False
# True -> skip the slow video pass if the frame-cache CSV exists
#        (use this to re-draw the graph quickly)


SHOW_PREVIEW = False
# True -> show video while processing (press q to stop)


SHOW_GRAPH = True
# False -> only save the PNG


DELTA_FROM_FIRST = False
# True -> plot change from each ROI's first valid question


EMA_ALPHA = 0.4
# landmark smoothing (same as main.py)


MIN_FACE_FRACTION = 0.5
# flag question if < 50 % of its frames have a face


MIN_FRAME_COVERAGE = 0.9
# flag question if < 90 % of its expected frames exist in the video


N_QUESTIONS = {
    "PASSIVE": 48,
    "HDRS": 17
}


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
# PASSIVE QUESTION CATEGORIES
# ==========================================================================

# These categories are only applied to the PASSIVE graph.
#
# Q1  - Q10 : Demographics
# Q11 - Q17 : Family Info
# Q18 - Q24 : Financial
# Q25 - Q28 : Education
# Q29 - Q34 : Misc
# Q35 - Q46 : Case Centric
# Q47 - Q48 : Anger / Impulsive Decision
#
# The category boundaries are drawn between:
#
# Q10 | Q11
# Q17 | Q18
# Q24 | Q25
# Q28 | Q29
# Q34 | Q35
# Q46 | Q47
#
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


MODE = MODE.strip().upper()

if MODE not in N_QUESTIONS:
    raise ValueError("MODE must be 'PASSIVE' or 'HDRS'")


SUBJECT_ID = os.path.basename(VIDEO_PATH).split("_")[0]

TAG = f"{SUBJECT_ID}_{MODE.title()}"

OUT_CSV = os.path.join(
    SAVE_DIR,
    f"{TAG}_Questionwise_Mean_Temperature.csv"
)

OUT_PNG = os.path.join(
    SAVE_DIR,
    f"{TAG}_Questionwise_Mean_Temperature.png"
)

CACHE_CSV = os.path.join(
    SAVE_DIR,
    f"{TAG}_frame_temperatures_cache.csv"
)

os.makedirs(SAVE_DIR, exist_ok=True)


# ==========================================================================
# SAFETY CHECK
# ==========================================================================

for label, p in (
    ("video", VIDEO_PATH),
    ("marker", MARKER_CSV)
):

    if MODE.lower() not in os.path.basename(p).lower():

        print(
            f"WARNING: MODE is {MODE} but the {label} file name "
            f"does not contain '{MODE.lower()}': "
            f"{os.path.basename(p)}"
        )


# ==========================================================================
# 1. MARKER FILES
# ==========================================================================
#
# Two separate formats - never mixed.
#
# Each returns a list of boundaries b[0..N] in seconds relative to video start.
#
# Question i (1-based) = b[i-1] -> b[i]
#
# ==========================================================================


def boundaries_passive(path):

    m = pd.read_csv(path)

    for c in ("start_time", "next_question_time"):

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

    if len(m) != N_QUESTIONS["PASSIVE"]:

        print(
            f"WARNING: expected 48 Passive rows, "
            f"found {len(m)}."
        )

    video_start = m.loc[0, "start_time"]

    if pd.isna(video_start):

        raise ValueError(
            "Row 0 start_time is empty - video start unknown."
        )

    b = [0.0]

    for t in m["next_question_time"]:

        b.append(
            (t - video_start).total_seconds()
            if pd.notna(t)
            else np.nan
        )

    return b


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
        for k in ("start", "lock", "submit")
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

    lock = lock.sort_values("question_order")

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
        ) / 1000.0
    ).tolist()

    submit_rel = (
        float(submit.iloc[0]["ms"])
        - start_ms
    ) / 1000.0

    if lock_rel[0] != 0:

        print(
            f"WARNING: START and LOCK Q1 differ "
            f"by {lock_rel[0]:.3f}s."
        )

    # Q01 starts at video start (0)
    # Q02.. start at LOCK Q2..
    # Q17 ends at SUBMIT

    return (
        [0.0]
        + lock_rel[1:]
        + [submit_rel]
    )


def build_questions(b):

    """
    Turn boundaries into question dicts
    and mark non-genuine ones as skipped.
    """

    questions = []

    for i in range(len(b) - 1):

        s = b[i]
        e = b[i + 1]

        reason = None

        if not (
            np.isfinite(s)
            and np.isfinite(e)
        ):

            reason = "missing marker time"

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

            if earlier and s < max(earlier):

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
# 2. VIDEO PASS
# ==========================================================================


class LandmarkEMASmoother:

    def __init__(self, alpha=0.4):

        self.alpha = alpha
        self.prev = None

    def smooth(self, face_landmarks):

        raw = np.array(
            [
                [lm.x, lm.y, lm.z]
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
                + (1 - self.alpha) * self.prev
            )

        for i, lm in enumerate(
            face_landmarks.landmark
        ):

            lm.x, lm.y, lm.z = (
                float(v)
                for v in self.prev[i]
            )

        return face_landmarks

    def reset(self):

        self.prev = None


def extract_pixels(
    image,
    shape_type,
    geometry
):

    h, w = image.shape[:2]

    if shape_type == "box":

        (x1, y1), (x2, y2) = [
            (int(p[0]), int(p[1]))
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

        if x2 <= x1 or y2 <= y1:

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


def process_video(
    valid_q,
    fps
):

    """
    Run MediaPipe + temperature mapping
    on every frame that falls inside a valid question.

    Returns:
        (frame_records, info)
    """

    import mediapipe as mp
    import utilities as ut
    import utility_linear_mapping as ulm

    # ------------------------------------------------------
    # Legend calibration
    # ------------------------------------------------------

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
        f"\nCalibration: {min_t} - {max_t} C | "
        f"legend pixels {first_px} -> {last_px}"
    )

    # ------------------------------------------------------
    # MediaPipe
    # ------------------------------------------------------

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

    cap = cv2.VideoCapture(
        VIDEO_PATH
    )

    records = []

    frame_number = -1
    last_time = 0.0

    ended_early = False
    stopped_by_user = False

    next_report = 30.0
    warned_pos = False

    print(
        "Processing video... "
        "(Ctrl+C stops early; partial results are still saved)\n"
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

            # --------------------------------------------------
            # REAL timestamp
            #
            # Do NOT use:
            # frame_number / fps
            #
            # Thermal exports can contain wrong container FPS.
            # --------------------------------------------------

            t = (
                cap.get(
                    cv2.CAP_PROP_POS_MSEC
                ) / 1000.0
            )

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
                        "not available/monotonic - "
                        "falling back to frame_number/fps "
                        "for some frames."
                    )

                    warned_pos = True

            last_time = t

            if t >= next_report:

                print(
                    f"  frame {frame_number} | "
                    f"t = {t:.1f}s / "
                    f"{last_end:.1f}s"
                )

                next_report += 30.0

            if t >= last_end:

                break

            # --------------------------------------------------
            # Find question containing this frame
            # --------------------------------------------------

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

                # Between questions / skipped region
                continue

            # --------------------------------------------------
            # Convert to grey
            # --------------------------------------------------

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

            rec = {
                "frame_number": frame_number,
                "time_sec": round(t, 3),
                "question": qnums[idx],
                "face_detected": False,
                **{
                    r: np.nan
                    for r in ROIS
                }
            }

            # --------------------------------------------------
            # Face detected
            # --------------------------------------------------

            if res.multi_face_landmarks:

                rec["face_detected"] = True

                lm = smoother.smooth(
                    res.multi_face_landmarks[0]
                )

                forehead_pts, _, _ = (
                    ut.get_forhead_poly_coords(
                        transformed,
                        lm
                    )
                )

                cheek_l, cheek_r, _ = (
                    ut.get_cheeks_coordinates(
                        transformed,
                        lm,
                        [],
                        []
                    )
                )

                nose_tl, nose_br, _ = (
                    ut.get_nose_tip_coordinates(
                        transformed,
                        lm
                    )
                )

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
                    )
                }

                # --------------------------------------------------
                # Temperature extraction
                # --------------------------------------------------

                for roi, (
                    shape,
                    geom
                ) in geometry.items():

                    # RAW grey frame
                    # calibration is valid only on raw intensities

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

                smoother.reset()

            records.append(rec)

            # --------------------------------------------------
            # Preview
            # --------------------------------------------------

            if SHOW_PREVIEW:

                cv2.imshow(
                    "Processing (q = stop)",
                    frame
                )

                if (
                    cv2.waitKey(1) & 0xFF
                    == ord("q")
                ):

                    stopped_by_user = True

                    break

    except KeyboardInterrupt:

        stopped_by_user = True

        print(
            "\nStopped by user - "
            "saving partial results."
        )

    cap.release()

    face_mesh.close()

    cv2.destroyAllWindows()

    info = {
        "frames_read": frame_number + 1,
        "last_time": last_time,
        "ended_early": ended_early,
        "stopped_by_user": stopped_by_user
    }

    return records, info


# ==========================================================================
# 3. MAIN
# ==========================================================================


def main():

    # ------------------------------------------------------------------
    # Markers
    # ------------------------------------------------------------------

    print("=" * 62)

    print(
        f"{MODE} MARKERS | "
        f"subject {SUBJECT_ID}"
    )

    print("=" * 62)

    if MODE == "PASSIVE":

        b = boundaries_passive(
            MARKER_CSV
        )

    else:

        b = boundaries_hdrs(
            MARKER_CSV
        )

    questions = build_questions(
        b
    )

    if len(questions) != N_QUESTIONS[MODE]:

        print(
            f"WARNING: expected "
            f"{N_QUESTIONS[MODE]} questions, "
            f"built {len(questions)}."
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
            "No valid questions found in marker file."
        )

    # ------------------------------------------------------------------
    # Print question timing
    # ------------------------------------------------------------------

    print(
        f"{'Q':<5}"
        f"{'Start':>10}"
        f"{'End':>10}"
        f"{'Dur':>9}  Status"
    )

    for q in questions:

        dur = (
            q["end"]
            - q["start"]
        )

        status = (
            f"SKIPPED - {q['skip_reason']}"
            if q["skip_reason"]
            else "ok"
        )

        print(
            f"Q{q['q']:02d}  "
            f"{q['start']:>9.3f} "
            f"{q['end']:>9.3f} "
            f"{dur:>8.3f}  "
            f"{status}"
        )

    if skipped:

        skipped_names = [
            "Q%02d" % q["q"]
            for q in skipped
        ]

        print(
            "\nSkipped questions:",
            skipped_names
        )

    # ------------------------------------------------------------------
    # Video / cache
    # ------------------------------------------------------------------

    fps, n_reported = (
        get_video_fps(
            VIDEO_PATH
        )
    )

    print(
        f"\nContainer FPS: {fps} "
        f"(only a fallback - frame times come "
        f"from the file's real timestamps) | "
        f"markers need "
        f"{valid_q[-1]['end']:.1f}s"
    )

    info = None

    if (
        REUSE_FRAME_CACHE
        and os.path.exists(CACHE_CSV)
    ):

        print(
            f"Re-using frame cache: "
            f"{CACHE_CSV}"
        )

        frames = pd.read_csv(
            CACHE_CSV
        )

        frames["face_detected"] = (
            frames["face_detected"]
            .astype(str)
            .str.lower()
            == "true"
        )

    else:

        records, info = process_video(
            valid_q,
            fps
        )

        frames = pd.DataFrame(
            records,
            columns=[
                "frame_number",
                "time_sec",
                "question",
                "face_detected"
            ] + ROIS
        )

        frames.to_csv(
            CACHE_CSV,
            index=False
        )

        print(
            f"\nFrame cache saved: "
            f"{CACHE_CSV}"
        )

    # ------------------------------------------------------------------
    # Measured real frame rate
    # Used only for coverage check
    # ------------------------------------------------------------------

    eff_fps = fps

    if len(frames) > 10:

        dt = (
            frames["time_sec"].max()
            - frames["time_sec"].min()
        )

        dn = (
            frames["frame_number"].max()
            - frames["frame_number"].min()
        )

        if (
            dt > 0
            and dn > 0
        ):

            eff_fps = dn / dt

    print(
        f"Measured frame rate: "
        f"{eff_fps:.2f} fps "
        f"(container says {fps})"
    )

    # ------------------------------------------------------------------
    # Per-question statistics
    # ------------------------------------------------------------------

    rows = []

    for q in questions:

        dur = (
            q["end"]
            - q["start"]
        )

        row = {
            "Question":
                f"Q{q['q']:02d}",

            "Question_Number":
                q["q"],

            "Start_Seconds":
                round(q["start"], 3),

            "End_Seconds":
                round(q["end"], 3),

            "Duration_Seconds":
                round(dur, 3)
        }

        # --------------------------------------------------------------
        # Skipped question
        # --------------------------------------------------------------

        if q["skip_reason"]:

            row.update(
                {
                    "Status":
                        f"SKIPPED: "
                        f"{q['skip_reason']}",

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

                row.update(
                    {
                        f"{roi}_Mean_C":
                            np.nan,

                        f"{roi}_Std_C":
                            np.nan,

                        f"{roi}_Valid_Frames":
                            0
                    }
                )

        # --------------------------------------------------------------
        # Valid question
        # --------------------------------------------------------------

        else:

            sub = frames[
                frames["question"]
                == q["q"]
            ]

            face = sub[
                sub["face_detected"]
            ]

            n_fr = len(sub)
            n_face = len(face)

            expected = (
                dur
                * eff_fps
            )

            cov = (
                n_fr / expected
                if expected > 0
                else np.nan
            )

            frac = (
                n_face / n_fr
                if n_fr
                else np.nan
            )

            flags = []

            if (
                np.isnan(cov)
                or cov < MIN_FRAME_COVERAGE
            ):

                flags.append(
                    "video does not cover this question"
                )

            if n_fr == 0:

                flags.append(
                    "no frames read for this question"
                )

            elif (
                np.isnan(frac)
                or frac < MIN_FACE_FRACTION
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
                        round(frac, 3)
                        if n_fr
                        else np.nan,

                    "Frame_Coverage":
                        round(cov, 3)
                }
            )

            for roi in ROIS:

                v = (
                    face[roi]
                    .dropna()
                )

                row[
                    f"{roi}_Mean_C"
                ] = (
                    round(
                        float(v.mean()),
                        4
                    )
                    if len(v)
                    else np.nan
                )

                row[
                    f"{roi}_Std_C"
                ] = (
                    round(
                        float(
                            v.std(
                                ddof=0
                            )
                        ),
                        4
                    )
                    if len(v)
                    else np.nan
                )

                row[
                    f"{roi}_Valid_Frames"
                ] = len(v)

        rows.append(row)

    # ------------------------------------------------------------------
    # Save summary CSV
    # ------------------------------------------------------------------

    out = pd.DataFrame(
        rows
    )

    out.to_csv(
        OUT_CSV,
        index=False
    )

    print(
        f"\nSummary CSV saved: "
        f"{OUT_CSV}"
    )

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    low = out[
        out["Status"]
        .str.startswith("LOW")
    ]

    if (
        info
        and info["ended_early"]
    ):

        print(
            f"\n!!! VIDEO ENDED EARLY: "
            f"last frame at "
            f"{info['last_time']:.1f}s "
            f"but the markers need "
            f"{valid_q[-1]['end']:.1f}s. "
            f"Questions after that have no data."
        )

        print(
            "    Check the video length / FPS "
            "or that the marker file belongs "
            "to this video."
        )

    if len(low):

        print(
            "\nQuestions with low data:"
        )

        print(
            low[
                [
                    "Question",
                    "Status",
                    "Frames_In_Interval",
                    "Face_Fraction",
                    "Frame_Coverage"
                ]
            ].to_string(
                index=False
            )
        )

    # ==================================================================
    # GRAPH
    # ==================================================================

    fig, ax = plt.subplots(
        figsize=(20, 9)
    )

    x = out[
        "Question_Number"
    ].to_numpy()

    # ------------------------------------------------------------------
    # Plot ROI temperature lines
    # ------------------------------------------------------------------

    for roi in ROIS:

        y = out[
            f"{roi}_Mean_C"
        ].to_numpy(
            dtype=float
        )

        if (
            DELTA_FROM_FIRST
            and np.any(~np.isnan(y))
        ):

            y = (
                y
                - y[~np.isnan(y)][0]
            )

        ax.plot(
            x,
            y,
            marker="o",
            markersize=5,
            linewidth=2,
            label=ROI_LABEL[roi]
        )

    # ------------------------------------------------------------------
    # Existing skipped-question shading
    # ------------------------------------------------------------------

    for qn in out.loc[
        out["Status"]
        .str.startswith("SKIPPED"),
        "Question_Number"
    ]:

        ax.axvspan(
            qn - 0.5,
            qn + 0.5,
            color="grey",
            alpha=0.30
        )

    # ------------------------------------------------------------------
    # Existing low-data shading
    # ------------------------------------------------------------------

    for qn in low[
        "Question_Number"
    ]:

        ax.axvspan(
            qn - 0.5,
            qn + 0.5,
            color="orange",
            alpha=0.20
        )

    # ==================================================================
    # PASSIVE QUESTION CATEGORY PARTITIONS
    # ==================================================================
    #
    # Only draw these for PASSIVE.
    #
    # Boundary positions:
    #
    # Q10 | Q11 -> x = 10.5
    # Q17 | Q18 -> x = 17.5
    # Q24 | Q25 -> x = 24.5
    # Q28 | Q29 -> x = 28.5
    # Q34 | Q35 -> x = 34.5
    # Q46 | Q47 -> x = 46.5
    #
    # ==================================================================

    if MODE == "PASSIVE":

        # --------------------------------------------------------------
        # Category boundary lines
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
        # Category labels
        #
        # Put labels at the center of each category.
        # They are positioned above the plotting area.
        # --------------------------------------------------------------

        for category in PASSIVE_CATEGORIES:

            center = (
                category["start"]
                + category["end"]
            ) / 2

            ax.text(
                center,
                1.035,
                category["label"],
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold"
            )

        # --------------------------------------------------------------
        # Extra horizontal line underneath category labels
        # --------------------------------------------------------------

        ax.plot(
            [0.5, 48.5],
            [1.015, 1.015],
            transform=ax.get_xaxis_transform(),
            linewidth=1.5,
            clip_on=False
        )

    # ------------------------------------------------------------------
    # Legend
    # ------------------------------------------------------------------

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
            "Skipped (invalid marker order)"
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

    # ------------------------------------------------------------------
    # X-axis
    # ------------------------------------------------------------------

    ax.set_xticks(x)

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

    # ------------------------------------------------------------------
    # Y-axis
    # ------------------------------------------------------------------

    ax.set_ylabel(
        (
            "Change from first valid question (°C)"
            if DELTA_FROM_FIRST
            else "Mean temperature (°C)"
        )
    )

    # ------------------------------------------------------------------
    # Title
    # ------------------------------------------------------------------

    ax.set_title(
        f"Subject {SUBJECT_ID} - "
        f"{MODE.title()} interrogation: "
        f"question-wise mean ROI temperature",
        fontsize=14,
        fontweight="bold",
        pad=35 if MODE == "PASSIVE" else 10
    )

    # ------------------------------------------------------------------
    # Grid
    # ------------------------------------------------------------------

    ax.grid(
        alpha=0.3
    )

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    fig.tight_layout()

    # ------------------------------------------------------------------
    # Save graph
    # ------------------------------------------------------------------

    fig.savefig(
        OUT_PNG,
        dpi=300,
        bbox_inches="tight"
    )

    print(
        f"Graph saved: "
        f"{OUT_PNG}"
    )

    # ------------------------------------------------------------------
    # Show graph
    # ------------------------------------------------------------------

    if SHOW_GRAPH:

        plt.show()

    print(
        "\nDONE"
    )


# ==========================================================================
# RUN
# ==========================================================================

if __name__ == "__main__":

    main()
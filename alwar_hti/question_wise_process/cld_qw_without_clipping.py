# We dontneed to clip the video to the question range, we can just give the whole video and set the question range in the variable
# like QUESTION_RANGE = (12,18) to the range of questions we want to analyse. The code will automatically skip the rest of the video 
# and only analyse the questions in the range.

# FOR QUESTION ROI mean temp graph....
# By Akash V.

# We will compute the mean temperature of each ROI (Forehead, Nose tip, Right cheek, Left cheek) for each question in the video. 
# we jsut give the path of the video, and set vairable QUESTION_RANGE  = (12,18) to the range of questions we want to analyse.
# ==========================================================================
# QUESTION-WISE MEAN ROI TEMPERATURE  (Forehead, Nose tip, Right cheek, Left cheek)
#
# Works for PASSIVE (48 questions) and HDRS (17 questions) - the two marker
# formats are handled by two completely separate functions.
#
# Needs in the same folder:  utilities.py , utility_linear_mapping.py
#
# Flow
#   1. read marker CSV  -> question boundaries in seconds relative to video start
#   2. run video once   -> per-frame mean temperature of each ROI (raw `grey` frame,
#                          calibrated with the legend) -> saved to a frame-cache CSV
#   3. per question     -> mean of the per-frame ROI means (frames with a face only)
#   4. save summary CSV + graph
#
# Marker logic
#   PASSIVE  Q01 = video start -> row1 next_question_time
#            Qn  = row(n-1) next_question_time -> row(n) next_question_time
#   HDRS     Q01 = start -> LOCK Q2 ; Qn = LOCK Qn -> LOCK Q(n+1) ; Q17 = LOCK Q17 -> SUBMIT
#
# A question whose interval is not genuine (missing time, end <= start, or its
# start boundary is earlier than an earlier boundary = out-of-order marker) is
# SKIPPED, logged with the reason, and left as a gap in the graph.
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
MODE        = "PASSIVE"          # "PASSIVE"  or  "HDRS"
# MODE = "HDRS"          # "PASSIVE"  or  "HDRS"

VIDEO_PATH  = r"E:\Exported_Thermal_IRSoft_Alwar\127_Passive_Thermal_32_38.mpg"
# VIDEO_PATH  = r"E:\Exported_Thermal_IRSoft_Sabarmati\44_HDRS_Thermal_25_40.mpg"
MARKER_CSV  = r"E:\all_MARKERS_files\All_Markers_ALWAR\127_Passive_Markers.csv"
# MARKER_CSV  = r"E:\all_MARKERS_files\All_Markers_SABARMATI\44_HDRS_Markers.csv"

SAVE_DIR    = r"D:\Tihar_thermal_data_Input\mean_roi_temp_csv_saved"

# Which questions to analyse. Pass the WHOLE video - no cropping needed.
#   None      -> all questions (48 for Passive, 17 for HDRS)
#   (2, 10)   -> only Q02 to Q10 (inclusive); the rest of the video is skipped
# QUESTION_RANGE = None
QUESTION_RANGE = (35, 46)  # only Q02 to Q04 (inclusive); the rest of the video is skipped

REUSE_FRAME_CACHE = False   # True -> skip the (slow) video pass if the frame-cache CSV exists
                            #         (use this to re-draw the graph quickly)
SHOW_PREVIEW      = False   # True -> show video while processing (press q to stop)
SHOW_GRAPH        = True    # False -> only save the PNG
DELTA_FROM_FIRST  = False   # True -> plot change from each ROI's first valid question
EMA_ALPHA         = 0.4     # landmark smoothing (same as main.py)

MIN_FACE_FRACTION   = 0.5   # flag question if < 50 % of its frames have a face
MIN_FRAME_COVERAGE  = 0.9   # flag question if < 90 % of its expected frames exist in the video

N_QUESTIONS = {"PASSIVE": 48, "HDRS": 17}

ROIS = ["Forehead", "Nose_Tip", "Right_Cheek", "Left_Cheek"]
ROI_LABEL = {"Forehead": "Forehead", "Nose_Tip": "Nose tip",
             "Right_Cheek": "Right cheek", "Left_Cheek": "Left cheek"}

MODE = MODE.strip().upper()
if MODE not in N_QUESTIONS:
    raise ValueError("MODE must be 'PASSIVE' or 'HDRS'")

if QUESTION_RANGE is not None:
    q_lo, q_hi = int(QUESTION_RANGE[0]), int(QUESTION_RANGE[1])
    if not (1 <= q_lo <= q_hi <= N_QUESTIONS[MODE]):
        raise ValueError(f"QUESTION_RANGE must satisfy 1 <= start <= end <= "
                         f"{N_QUESTIONS[MODE]} for {MODE}, got {QUESTION_RANGE}")
    RANGE_TAG = f"_Q{q_lo:02d}-Q{q_hi:02d}"
else:
    q_lo = q_hi = None
    RANGE_TAG = ""

SUBJECT_ID = os.path.basename(VIDEO_PATH).split("_")[0]
TAG        = f"{SUBJECT_ID}_{MODE.title()}{RANGE_TAG}"
OUT_CSV    = os.path.join(SAVE_DIR, f"{TAG}_Questionwise_Mean_Temperature.csv")
OUT_PNG    = os.path.join(SAVE_DIR, f"{TAG}_Questionwise_Mean_Temperature.png")
CACHE_CSV  = os.path.join(SAVE_DIR, f"{TAG}_frame_temperatures_cache.csv")
os.makedirs(SAVE_DIR, exist_ok=True)

# safety: file names should mention the same interrogation type as MODE
for label, p in (("video", VIDEO_PATH), ("marker", MARKER_CSV)):
    if MODE.lower() not in os.path.basename(p).lower():
        print(f"WARNING: MODE is {MODE} but the {label} file name does not contain "
              f"'{MODE.lower()}': {os.path.basename(p)}")


# ==========================================================================
# 1. MARKER FILES  (two separate formats - never mixed)
#    Each returns a list of boundaries b[0..N] in seconds relative to video start.
#    Question i (1-based) = b[i-1] -> b[i]
# ==========================================================================
def boundaries_passive(path):
    m = pd.read_csv(path)
    for c in ("start_time", "next_question_time"):
        if c not in m.columns:
            raise ValueError(f"Passive marker file has no '{c}' column.")
    m["start_time"] = pd.to_datetime(m["start_time"], utc=True)
    m["next_question_time"] = pd.to_datetime(m["next_question_time"], utc=True)

    if len(m) != N_QUESTIONS["PASSIVE"]:
        print(f"WARNING: expected 48 Passive rows, found {len(m)}.")

    video_start = m.loc[0, "start_time"]
    if pd.isna(video_start):
        raise ValueError("Row 0 start_time is empty - video start unknown.")

    b = [0.0]
    for t in m["next_question_time"]:
        b.append((t - video_start).total_seconds() if pd.notna(t) else np.nan)
    return b


def boundaries_hdrs(path):
    m = pd.read_csv(path)
    for c in ("marker_type", "question_order", "timestamp_ms"):
        if c not in m.columns:
            raise ValueError(f"HDRS marker file has no '{c}' column.")
    m["mt"] = m["marker_type"].astype(str).str.lower().str.strip()
    m["ms"] = pd.to_numeric(m["timestamp_ms"], errors="coerce")

    start, lock, submit = (m[m.mt == k] for k in ("start", "lock", "submit"))
    if len(start) != 1:  raise ValueError(f"Expected 1 START, found {len(start)}")
    if len(lock) != 17:  raise ValueError(f"Expected 17 LOCK, found {len(lock)}")
    if len(submit) != 1: raise ValueError(f"Expected 1 SUBMIT, found {len(submit)}")

    lock = lock.sort_values("question_order")
    if lock["question_order"].astype(int).tolist() != list(range(1, 18)):
        raise ValueError("LOCK question_order is not exactly 1..17.")

    start_ms = float(start.iloc[0]["ms"])
    lock_rel = ((lock["ms"].astype(float) - start_ms) / 1000.0).tolist()
    submit_rel = (float(submit.iloc[0]["ms"]) - start_ms) / 1000.0

    if lock_rel[0] != 0:
        print(f"WARNING: START and LOCK Q1 differ by {lock_rel[0]:.3f}s.")

    # Q01 starts at video start (0) ; Q02.. start at LOCK Q2.. ; Q17 ends at SUBMIT
    return [0.0] + lock_rel[1:] + [submit_rel]


def build_questions(b):
    """Turn boundaries into question dicts and mark non-genuine ones as skipped."""
    questions = []
    for i in range(len(b) - 1):
        s, e = b[i], b[i + 1]
        reason = None
        if not (np.isfinite(s) and np.isfinite(e)):
            reason = "missing marker time"
        elif e <= s:
            reason = f"non-positive interval ({e - s:.3f}s)"
        elif i >= 1:
            earlier = [x for x in b[:i] if np.isfinite(x)]
            if earlier and s < max(earlier):
                reason = "start boundary is out of order (earlier than a previous marker)"
        questions.append({"q": i + 1, "start": s, "end": e, "skip_reason": reason})
    return questions


# ==========================================================================
# 2. VIDEO PASS
# ==========================================================================
class LandmarkEMASmoother:
    def __init__(self, alpha=0.4):
        self.alpha, self.prev = alpha, None

    def smooth(self, face_landmarks):
        raw = np.array([[lm.x, lm.y, lm.z] for lm in face_landmarks.landmark], dtype=np.float64)
        if self.prev is None or self.prev.shape != raw.shape:
            self.prev = raw.copy()
        else:
            self.prev = self.alpha * raw + (1 - self.alpha) * self.prev
        for i, lm in enumerate(face_landmarks.landmark):
            lm.x, lm.y, lm.z = (float(v) for v in self.prev[i])
        return face_landmarks

    def reset(self):
        self.prev = None


def extract_pixels(image, shape_type, geometry):
    h, w = image.shape[:2]
    if shape_type == "box":
        (x1, y1), (x2, y2) = [(int(p[0]), int(p[1])) for p in geometry]
        x1, x2 = sorted((max(0, min(x1, w)), max(0, min(x2, w))))
        y1, y2 = sorted((max(0, min(y1, h)), max(0, min(y2, h))))
        if x2 <= x1 or y2 <= y1:
            return np.array([], dtype=image.dtype)
        return image[y1:y2, x1:x2].flatten()
    if shape_type == "polygon":
        pts = np.array([[int(p[0]), int(p[1])] for p in geometry], dtype=np.int32)
        if len(pts) < 3:
            return np.array([], dtype=image.dtype)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        return image[mask == 255].flatten()
    raise ValueError(f"Unknown shape_type: {shape_type}")


def get_video_fps(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video:\n{path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if not fps or fps <= 0 or np.isnan(fps):
        print("WARNING: could not read FPS, using 25.0")
        fps = 25.0
    return fps, n


def process_video(valid_q, fps):
    """Run MediaPipe + temperature mapping on every frame that falls inside a valid
    question. Returns (frame_records, info)."""
    import mediapipe as mp
    import utilities as ut
    import utility_linear_mapping as ulm

    # legend calibration (once per video)
    pixel_column = ulm.get_one_pixel_column(VIDEO_PATH)
    min_t, max_t, first_px, last_px = \
        ulm.get_first_last_element_from_OnePixelColumn_AND_min_max_from_filename(
            pixel_column, VIDEO_PATH)
    print(f"\nCalibration: {min_t} - {max_t} C | legend pixels {first_px} -> {last_px}")

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)
    smoother = LandmarkEMASmoother(EMA_ALPHA)

    starts = np.array([q["start"] for q in valid_q])
    ends = np.array([q["end"] for q in valid_q])
    qnums = [q["q"] for q in valid_q]
    last_end = ends.max()

    cap = cv2.VideoCapture(VIDEO_PATH)
    records, frame_number, last_time = [], -1, 0.0
    ended_early, stopped_by_user = False, False
    next_report, warned_pos = 30.0, False

    print("Processing video... (Ctrl+C stops early; partial results are still saved)\n")
    try:
        while True:
            ok, frame = cap.read()                   # same call as main.py
            if not ok:                               # video ran out of frames
                ended_early = last_time < last_end - 1.0
                break
            frame_number += 1

            # REAL timestamp of this frame (presentation time stored in the file).
            # NOT frame_number / fps : thermal exports store a wrong FPS (e.g. 25 while the
            # camera really recorded ~7 fps), which would squeeze the timeline.
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if frame_number > 0 and t <= last_time:      # backend gave no usable timestamp
                t = last_time + 1.0 / fps
                if not warned_pos:
                    print("WARNING: video timestamps not available/monotonic - "
                          "falling back to frame_number/fps for some frames.")
                    warned_pos = True
            last_time = t

            if t >= next_report:
                print(f"  frame {frame_number} | t = {t:.1f}s / {last_end:.1f}s")
                next_report += 30.0

            if t >= last_end:                        # past the last valid question
                break
            idx = int(np.searchsorted(starts, t, side="right")) - 1
            if idx < 0 or t >= ends[idx]:            # between questions / skipped region
                continue

            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            transformed = ut.get_transformed_image(grey)       # ONLY for face detection
            res = face_mesh.process(cv2.cvtColor(transformed, cv2.COLOR_GRAY2BGR))

            rec = {"frame_number": frame_number, "time_sec": round(t, 3),
                   "question": qnums[idx], "face_detected": False,
                   **{r: np.nan for r in ROIS}}

            if res.multi_face_landmarks:
                rec["face_detected"] = True
                lm = smoother.smooth(res.multi_face_landmarks[0])

                forehead_pts, _, _ = ut.get_forhead_poly_coords(transformed, lm)
                cheek_l, cheek_r, _ = ut.get_cheeks_coordinates(transformed, lm, [], [])
                nose_tl, nose_br, _ = ut.get_nose_tip_coordinates(transformed, lm)

                geometry = {
                    "Forehead":    ("polygon", forehead_pts),
                    "Left_Cheek":  ("polygon", cheek_l),
                    "Right_Cheek": ("polygon", cheek_r),
                    "Nose_Tip":    ("box", (nose_tl, nose_br)),
                }
                for roi, (shape, geom) in geometry.items():
                    # RAW grey frame -> calibration is valid only on raw intensities
                    px = extract_pixels(grey, shape, geom)
                    if px.size:
                        temp = ulm.map_pixel_to_temperature(
                            px.astype(np.float64), min_t, max_t, first_px, last_px)
                        rec[roi] = float(np.mean(temp))
            else:
                smoother.reset()

            records.append(rec)

            if SHOW_PREVIEW:
                cv2.imshow("Processing (q = stop)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    stopped_by_user = True
                    break
    except KeyboardInterrupt:
        stopped_by_user = True
        print("\nStopped by user - saving partial results.")

    cap.release()
    face_mesh.close()
    cv2.destroyAllWindows()

    info = {"frames_read": frame_number + 1, "last_time": last_time,
            "ended_early": ended_early, "stopped_by_user": stopped_by_user}
    return records, info


# ==========================================================================
# 3. MAIN
# ==========================================================================
def main():
    # ---- markers -----------------------------------------------------------
    print("=" * 62)
    print(f"{MODE} MARKERS  |  subject {SUBJECT_ID}")
    print("=" * 62)
    b = boundaries_passive(MARKER_CSV) if MODE == "PASSIVE" else boundaries_hdrs(MARKER_CSV)
    questions = build_questions(b)
    if len(questions) != N_QUESTIONS[MODE]:
        print(f"WARNING: expected {N_QUESTIONS[MODE]} questions, built {len(questions)}.")

    if QUESTION_RANGE is not None:
        questions = [q for q in questions if q_lo <= q["q"] <= q_hi]
        print(f"Question range selected: Q{q_lo:02d} to Q{q_hi:02d} "
              f"({len(questions)} questions) - rest of the video is not processed.")

    skipped = [q for q in questions if q["skip_reason"]]
    valid_q = [q for q in questions if not q["skip_reason"]]
    if not valid_q:
        raise RuntimeError("No valid questions found in the selected range.")

    print(f"{'Q':<5}{'Start':>10}{'End':>10}{'Dur':>9}  Status")
    for q in questions:
        dur = q["end"] - q["start"]
        status = f"SKIPPED - {q['skip_reason']}" if q["skip_reason"] else "ok"
        print(f"Q{q['q']:02d}  {q['start']:>9.3f} {q['end']:>9.3f} {dur:>8.3f}  {status}")
    if skipped:
        skipped_names = ["Q%02d" % q["q"] for q in skipped]
        print("\nSkipped questions:", skipped_names)

    # ---- video / cache -----------------------------------------------------
    fps, n_reported = get_video_fps(VIDEO_PATH)
    print(f"\nContainer FPS: {fps} (only a fallback - frame times come from the file's "
          f"real timestamps) | markers need {valid_q[-1]['end']:.1f}s")

    info = None
    if REUSE_FRAME_CACHE and os.path.exists(CACHE_CSV):
        print(f"Re-using frame cache: {CACHE_CSV}")
        frames = pd.read_csv(CACHE_CSV)
        frames["face_detected"] = frames["face_detected"].astype(str).str.lower() == "true"
    else:
        records, info = process_video(valid_q, fps)
        frames = pd.DataFrame(records, columns=["frame_number", "time_sec", "question",
                                                "face_detected"] + ROIS)
        frames.to_csv(CACHE_CSV, index=False)
        print(f"\nFrame cache saved: {CACHE_CSV}")

    # ---- measured (real) frame rate, used only for the coverage check -------
    eff_fps = fps
    if len(frames) > 10:
        dt = frames["time_sec"].max() - frames["time_sec"].min()
        dn = frames["frame_number"].max() - frames["frame_number"].min()
        if dt > 0 and dn > 0:
            eff_fps = dn / dt
    print(f"Measured frame rate: {eff_fps:.2f} fps (container says {fps})")

    # ---- per-question statistics -------------------------------------------
    rows = []
    for q in questions:
        dur = q["end"] - q["start"]
        row = {"Question": f"Q{q['q']:02d}", "Question_Number": q["q"],
               "Start_Seconds": round(q["start"], 3), "End_Seconds": round(q["end"], 3),
               "Duration_Seconds": round(dur, 3)}
        if q["skip_reason"]:
            row.update({"Status": f"SKIPPED: {q['skip_reason']}", "Frames_In_Interval": 0,
                        "Face_Frames": 0, "Face_Fraction": np.nan, "Frame_Coverage": np.nan})
            for roi in ROIS:
                row.update({f"{roi}_Mean_C": np.nan, f"{roi}_Std_C": np.nan,
                            f"{roi}_Valid_Frames": 0})
        else:
            sub = frames[frames["question"] == q["q"]]
            face = sub[sub["face_detected"]]
            n_fr, n_face = len(sub), len(face)
            expected = dur * eff_fps
            cov = n_fr / expected if expected > 0 else np.nan
            frac = n_face / n_fr if n_fr else np.nan

            flags = []
            if np.isnan(cov) or cov < MIN_FRAME_COVERAGE:
                flags.append("video does not cover this question")
            if n_fr == 0:
                flags.append("no frames read for this question")
            elif np.isnan(frac) or frac < MIN_FACE_FRACTION:
                flags.append("few face detections")
            row.update({"Status": "LOW DATA: " + "; ".join(flags) if flags else "OK",
                        "Frames_In_Interval": n_fr, "Face_Frames": n_face,
                        "Face_Fraction": round(frac, 3) if n_fr else np.nan,
                        "Frame_Coverage": round(cov, 3)})
            for roi in ROIS:
                v = face[roi].dropna()
                row[f"{roi}_Mean_C"] = round(float(v.mean()), 4) if len(v) else np.nan
                row[f"{roi}_Std_C"] = round(float(v.std(ddof=0)), 4) if len(v) else np.nan
                row[f"{roi}_Valid_Frames"] = len(v)
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(f"\nSummary CSV saved: {OUT_CSV}")

    # ---- diagnostics -------------------------------------------------------
    low = out[out["Status"].str.startswith("LOW")]
    if info and info["ended_early"]:
        print(f"\n!!! VIDEO ENDED EARLY: last frame at {info['last_time']:.1f}s but the "
              f"markers need {valid_q[-1]['end']:.1f}s. Questions after that have no data.")
        print("    Check the video length / FPS or that the marker file belongs to this video.")
    if len(low):
        print("\nQuestions with low data:")
        print(low[["Question", "Status", "Frames_In_Interval", "Face_Fraction",
                   "Frame_Coverage"]].to_string(index=False))

    # ---- graph -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(18, 8))
    x = out["Question_Number"].to_numpy()
    for roi in ROIS:
        y = out[f"{roi}_Mean_C"].to_numpy(dtype=float)
        if DELTA_FROM_FIRST and np.any(~np.isnan(y)):
            y = y - y[~np.isnan(y)][0]
        ax.plot(x, y, marker="o", markersize=5, linewidth=2, label=ROI_LABEL[roi])  # NaN = gap

    for qn in out.loc[out["Status"].str.startswith("SKIPPED"), "Question_Number"]:
        ax.axvspan(qn - 0.5, qn + 0.5, color="grey", alpha=0.30)
    for qn in low["Question_Number"]:
        ax.axvspan(qn - 0.5, qn + 0.5, color="orange", alpha=0.20)

    handles, labels = ax.get_legend_handles_labels()
    if len(skipped):
        handles.append(Patch(color="grey", alpha=0.30)); labels.append("Skipped (invalid marker order)")
    if len(low):
        handles.append(Patch(color="orange", alpha=0.20)); labels.append("Low data")
    ax.legend(handles, labels, loc="best")

    ax.set_xticks(x)
    ax.set_xticklabels([f"Q{n}" for n in x], rotation=90, fontsize=8)
    ax.set_xlim(x.min() - 0.5, x.max() + 0.5)
    ax.set_xlabel("Question")
    ax.set_ylabel("Change from first valid question (°C)" if DELTA_FROM_FIRST
                  else "Mean temperature (°C)")
    range_txt = f" (Q{q_lo:02d}-Q{q_hi:02d})" if QUESTION_RANGE is not None else ""
    ax.set_title(f"Subject {SUBJECT_ID} - {MODE.title()} interrogation{range_txt}: "
                 f"question-wise mean ROI temperature")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"Graph saved: {OUT_PNG}")

    if SHOW_GRAPH:
        plt.show()
    print("\nDONE")


if __name__ == "__main__":
    main()
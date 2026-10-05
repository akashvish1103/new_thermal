# Using Logic of breathing_box.py

# Using this as a Driver of the Utility of Scratch
# this file using all the ROI from utility code
# + EMA landmark smoothing
# + pixel -> temperature mapping per ROI
# + per-frame statistical logging to CSV
# + LIVE Matplotlib Graphing

import os
import csv
import numpy as np
import mediapipe as mp
import cv2
import utilities as ut
import utility_linear_mapping as ulm

# --- NEW IMPORTS FOR GRAPHING ---
import matplotlib.pyplot as plt
from collections import deque
# --------------------------------

# video_path = r"D:\Tihar_thermal_data_Input\Sabarmati_sample_data\71_2026-07-15\02_Psychometric_Tests\71_HDRS_Thermal.mpg"
# video_path = r"D:\Tihar_thermal_data_Input\Sabarmati_sample_data\61_2026-07-13\01_Passive_Profiling\61_passive_thermal.mpg"
# video_path = r"D:\Tihar_thermal_data_Input\Sabarmati_sample_data\71_2026-07-15\02_Psychometric_Tests\71_HDRS_Thermal_30_40.mpg"
# video_path = r"D:\Tihar_thermal_data_Input\Sabarmati_sample_data\71_2026-07-15\02_Psychometric_Tests\71_HDRS_Thermal_wmv_30_40.wmv"
# video_path = r"D:\2026-08-20_Thermal_Meditation\TopInfrared\4.mp4"
# video_path = r"D:\Tihar_thermal_data_Input\Sabarmati_sample_data\44_2026-07-07\01_Passive_Profiling\44_Passive_Thermal_25_40.mpg"
video_path = r"D:\Tihar_thermal_data_Input\Exported_Thermal_IRSoft_Sabarmati\48_Passive_Thermal_30_40.mpg"

LOG_PATH = os.path.splitext(video_path)[0] + "_roi_log.csv"

# ============================================================
# MediaPipe Face Mesh Setup
# ============================================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

UPPER_LIPS_LANDMARK       = [13, 206, 426]
NOSE_HORIZONTAL_LANDMARKS = [64, 278]
NOSE_VERTICAL_LANDMARKS   = [4, 94]
NOSE_LANDMARKS = NOSE_HORIZONTAL_LANDMARKS + NOSE_VERTICAL_LANDMARKS + UPPER_LIPS_LANDMARK

# ============================================================
# EMA Landmark Smoother
# ============================================================

class LandmarkEMASmoother:
    def __init__(self, alpha=0.4, num_landmarks=478):
        self.alpha = alpha
        self.num_landmarks = num_landmarks
        self.prev = None

    def smooth(self, face_landmarks):
        raw = np.array(
            [[lm.x, lm.y, lm.z] for lm in face_landmarks.landmark],
            dtype=np.float64
        )
        if self.prev is None or self.prev.shape != raw.shape:
            self.prev = raw.copy()
        else:
            self.prev = self.alpha * raw + (1 - self.alpha) * self.prev

        for i, lm in enumerate(face_landmarks.landmark):
            lm.x = float(self.prev[i, 0])
            lm.y = float(self.prev[i, 1])
            lm.z = float(self.prev[i, 2])
        return face_landmarks

    def reset(self):
        self.prev = None


landmark_smoother = LandmarkEMASmoother(alpha=0.7)                # Increse alpha to make it more responsive tracking of ROI, decrease to make it smoother

# ============================================================
# ROI pixel extraction helpers
# ============================================================

def extract_pixels(image, shape_type, geometry):
    h, w = image.shape[:2]

    if shape_type == "box":
        top_left, bottom_right = geometry
        x1, y1 = int(top_left[0]), int(top_left[1])
        x2, y2 = int(bottom_right[0]), int(bottom_right[1])
        x1, x2 = sorted((max(0, min(x1, w)), max(0, min(x2, w))))
        y1, y2 = sorted((max(0, min(y1, h)), max(0, min(y2, h))))
        if x2 <= x1 or y2 <= y1:
            return np.array([], dtype=image.dtype)
        return image[y1:y2, x1:x2].flatten()

    elif shape_type == "polygon":
        pts = np.array([[int(p[0]), int(p[1])] for p in geometry], dtype=np.int32)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        return image[mask == 255].flatten()

    else:
        raise ValueError(f"Unknown shape_type: {shape_type}")


def pixel_and_temp_stats(pixel_array, min_temp, max_temp, first_pixel, last_pixel):
    if pixel_array.size == 0:
        nan_stats = dict(count=0, mean_px=np.nan, std_px=np.nan, min_px=np.nan,
                         max_px=np.nan, median_px=np.nan, mean_temp=np.nan,
                         std_temp=np.nan, min_temp=np.nan, max_temp=np.nan,
                         median_temp=np.nan)
        return nan_stats

    px = pixel_array.astype(np.float64)
    temp = ulm.map_pixel_to_temperature(px, min_temp, max_temp, first_pixel, last_pixel)

    return dict(
        count=int(px.size),
        mean_px=float(np.mean(px)),
        std_px=float(np.std(px)),
        min_px=float(np.min(px)),
        max_px=float(np.max(px)),
        median_px=float(np.median(px)),
        mean_temp=float(np.mean(temp)),
        std_temp=float(np.std(temp)),
        min_temp=float(np.min(temp)),
        max_temp=float(np.max(temp)),
        median_temp=float(np.median(temp)),
    )


ROI_NAMES = ["breathing", "forehead", "cheek_L", "cheek_R", "eye_L", "eye_R", "nose"]

STAT_SUFFIXES = ["count", "mean_px", "std_px", "min_px", "max_px", "median_px",
                  "mean_temp", "std_temp", "min_temp", "max_temp", "median_temp",
                  "delta_temp_from_baseline"]

CSV_FIELDNAMES = ["frame_number", "time_sec", "face_detected"] + [
    f"{roi}_{suffix}" for roi in ROI_NAMES for suffix in STAT_SUFFIXES
]

# ============================================================
# Calibration
# ============================================================

pixel_column = ulm.get_one_pixel_column(video_path)
min_temp, max_temp, first_pixel, last_pixel = \
    ulm.get_first_last_element_from_OnePixelColumn_AND_min_max_from_filename(
        pixel_column, video_path
    )

roi_baseline_temp = {roi: None for roi in ROI_NAMES}

# ============================================================
# Live Graphing Setup
# ============================================================
plt.ion() # Turn on interactive mode
fig, ax = plt.subplots(figsize=(10, 6))
ax.set_title("Live ROI Mean Temperatures")
ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Temperature (°C)")

# How many past frames to show on the graph (e.g., 300 frames = ~10s at 30fps)
HISTORY_LEN = 300 
PLOT_UPDATE_FREQ = 2 # Update graph every N frames to save OpenCV performance

time_history = deque(maxlen=HISTORY_LEN)
temp_history = {roi: deque(maxlen=HISTORY_LEN) for roi in ROI_NAMES}
lines = {}
colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k'] # Distinct colors for 7 ROIs

for roi, color in zip(ROI_NAMES, colors):
    lines[roi], = ax.plot([], [], label=roi, color=color, linewidth=1.5)

ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1)) # Put legend outside the plot
plt.tight_layout()
ax.grid(True)

# ============================================================
# Main loop
# ============================================================

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
if not fps or fps <= 0:
    fps = 25.0 
    print(f"WARNING: could not read FPS from video, defaulting to {fps}")

frame_number = -1
got_frame = None

log_file = open(LOG_PATH, "w", newline="")
csv_writer = csv.DictWriter(log_file, fieldnames=CSV_FIELDNAMES)
csv_writer.writeheader()

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame_number += 1
    time_sec = frame_number / fps

    row = {"frame_number": frame_number, "time_sec": round(time_sec, 3), "face_detected": False}
    for roi in ROI_NAMES:
        for suffix in STAT_SUFFIXES:
            row[f"{roi}_{suffix}"] = ""

    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    transformed_grey = ut.get_transformed_image(grey)

    rgb = cv2.cvtColor(transformed_grey, cv2.COLOR_GRAY2BGR)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        row["face_detected"] = True

        for face_landmarks in results.multi_face_landmarks:
            face_landmarks = landmark_smoother.smooth(face_landmarks)

            top_left_cords, bottom_right_cords, got_frame = ut.get_breathing_roi_cords(transformed_grey, face_landmarks)
            polygon_points, _mean_pixel_unused, got_frame = ut.get_forhead_poly_coords(transformed_grey, face_landmarks)
            cheek_left_pts, cheek_right_pts, got_frame = ut.get_cheeks_coordinates(transformed_grey, face_landmarks, [], [])
            (eye_tl, eye_br, eye_tr, eye_bl, got_frame) = ut.get_eyes_coordinates(transformed_grey, face_landmarks)
            nose_tl, nose_br, got_frame = ut.get_nose_tip_coordinates(transformed_grey, face_landmarks)

            roi_geometry = {
                "breathing": ("box", (top_left_cords, bottom_right_cords)),
                "forehead":  ("polygon", polygon_points),
                "cheek_L":   ("polygon", cheek_left_pts),  
                "cheek_R":   ("polygon", cheek_right_pts), 
                "eye_L":     ("box", (eye_tl, eye_br)),    
                "eye_R":     ("box", (eye_tr, eye_bl)),    
                "nose":      ("box", (nose_tl, nose_br)),
            }

            for roi_name, (shape_type, geometry) in roi_geometry.items():
                pixels = extract_pixels(grey, shape_type, geometry)
                stats = pixel_and_temp_stats(pixels, min_temp, max_temp, first_pixel, last_pixel)

                if roi_baseline_temp[roi_name] is None and not np.isnan(stats["mean_temp"]):
                    roi_baseline_temp[roi_name] = stats["mean_temp"]

                baseline = roi_baseline_temp[roi_name]
                delta = (stats["mean_temp"] - baseline) if (baseline is not None and not np.isnan(stats["mean_temp"])) else np.nan

                for suffix in STAT_SUFFIXES:
                    if suffix == "delta_temp_from_baseline":
                        row[f"{roi_name}_{suffix}"] = "" if np.isnan(delta) else round(delta, 3)
                    else:
                        val = stats[suffix]
                        row[f"{roi_name}_{suffix}"] = "" if (isinstance(val, float) and np.isnan(val)) else (round(val, 3) if isinstance(val, float) else val)

            print(f"frame {frame_number} | t={time_sec:.2f}s | "
                  f"forehead={row['forehead_mean_temp']} | "
                  f"nose={row['nose_mean_temp']}")
    else:
        landmark_smoother.reset()

    csv_writer.writerow(row)

    # --- LIVE GRAPH UPDATING LOGIC ---
    time_history.append(time_sec)
    for roi in ROI_NAMES:
        val = row[f"{roi}_mean_temp"]
        # If face is lost, append NaN so the graph draws a gap instead of plummeting to 0
        temp_history[roi].append(np.nan if val == "" else val)

    # Only redraw the plot every N frames (avoids tanking the video framerate)
    if frame_number % PLOT_UPDATE_FREQ == 0 and plt.fignum_exists(fig.number):
        for roi in ROI_NAMES:
            lines[roi].set_data(time_history, temp_history[roi])
        
        ax.relim()
        ax.autoscale_view(scalex=True, scaley=True)
        fig.canvas.draw()
        fig.canvas.flush_events()
    # ---------------------------------

    if got_frame is not None:
        cv2.imshow("Transformed Grey", got_frame)
    cv2.imshow("RGB frame", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

log_file.close()
cap.release()
cv2.destroyAllWindows()

# Keeps the graph open after the video finishes until you manually close it
plt.ioff()
if plt.fignum_exists(fig.number):
    plt.show()

print(f"\nDone. ROI log saved to: {LOG_PATH}")
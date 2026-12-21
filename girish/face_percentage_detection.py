
import cv2
import mediapipe as mp
import utilities as ut
import os


# ============================================================
# 1. VIDEO PATH
# ============================================================

video_path = r"D:\Tihar_thermal_data_Input\Exported_Thermal_IRSoft_Alwar\101_Passive_Thermal_29_38.mpg"


# ============================================================
# 2. MEDIAPIPE FACE MESH SETUP
#    Same configuration as your main.py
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
# 3. OPEN VIDEO
# ============================================================

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {video_path}")


# ============================================================
# 4. INITIALIZE COUNTERS
# ============================================================

total_frames = 0

face_detected_frames = 0
face_not_detected_frames = 0

print("\nStarting face detection analysis...")
print("Processing entire video. Please wait.\n")


# ============================================================
# 5. PROCESS EVERY FRAME
# ============================================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        total_frames += 1

        # Convert to grayscale
        grey = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # Same enhancement pipeline as main.py
        transformed_grey = ut.get_transformed_image(grey)

        # Convert to RGB for MediaPipe
        rgb = cv2.cvtColor(
            transformed_grey,
            cv2.COLOR_GRAY2RGB
        )

        # MediaPipe face detection
        results = face_mesh.process(rgb)

        # Check whether a face is detected
        if results.multi_face_landmarks:

            face_detected_frames += 1

        else:

            face_not_detected_frames += 1

        # Progress display in terminal
        if total_frames % 500 == 0:

            print(
                f"Processed: {total_frames} frames | "
                f"Face detected: {face_detected_frames}"
            )


finally:

    cap.release()
    face_mesh.close()


# ============================================================
# 6. CALCULATE PERCENTAGES
# ============================================================

if total_frames > 0:

    detection_percentage = (
        face_detected_frames / total_frames
    ) * 100

    missing_percentage = (
        face_not_detected_frames / total_frames
    ) * 100

else:

    detection_percentage = 0
    missing_percentage = 0


# ============================================================
# 7. FINAL REPORT
# ============================================================

video_name = os.path.basename(video_path)

print("\n")
print("=" * 55)
print("          FACE DETECTION ANALYSIS REPORT")
print("=" * 55)

print(f"\nVideo Name                 : {video_name}")

print(f"Total Frames Processed     : {total_frames}")

print(f"Frames with Face Detected  : {face_detected_frames}")

print(f"Frames without Face        : {face_not_detected_frames}")

print("-" * 55)

print(
    f"FACE DETECTION PERCENTAGE  : "
    f"{detection_percentage:.2f}%"
)

print(
    f"FACE MISSING PERCENTAGE    : "
    f"{missing_percentage:.2f}%"
)

print("=" * 55)

print("\nAnalysis completed successfully!")

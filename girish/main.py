
import cv2
import numpy as np
import mediapipe as mp
import utilities as ut


# ============================================================
# 1. VIDEO PATH
# ============================================================

video_path = r"D:\Tihar_thermal_data_Input\Exported_Thermal_IRSoft_Alwar\101_Passive_Thermal_29_38.mpg"

# EMA smoothing: same value as main.py
EMA_ALPHA = 0.4

# Display settings
POINT_RADIUS = 5
SHOW_LANDMARK_INDEX = True


# ============================================================
# 2. LANDMARK EMA SMOOTHER
#    Same logic as main.py
# ============================================================

class LandmarkEMASmoother:

    def __init__(self, alpha=0.4):
        self.alpha = alpha
        self.prev = None

    def smooth(self, face_landmarks):

        raw = np.array(
            [[lm.x, lm.y, lm.z]
             for lm in face_landmarks.landmark],
            dtype=np.float64
        )

        if self.prev is None or self.prev.shape != raw.shape:
            self.prev = raw.copy()
        else:
            self.prev = (
                self.alpha * raw
                + (1 - self.alpha) * self.prev
            )

        for i, lm in enumerate(face_landmarks.landmark):
            lm.x = float(self.prev[i, 0])
            lm.y = float(self.prev[i, 1])
            lm.z = float(self.prev[i, 2])

        return face_landmarks

    def reset(self):
        self.prev = None


smoother = LandmarkEMASmoother(EMA_ALPHA)


# ============================================================
# 3. LANDMARK DRAWING HELPER
# ============================================================

def draw_point(image, point, label, color, radius=POINT_RADIUS):

    x, y = int(point[0]), int(point[1])

    cv2.circle(
        image,
        (x, y),
        radius,
        color,
        -1
    )

    # White outer border for visibility
    cv2.circle(
        image,
        (x, y),
        radius + 1,
        (255, 255, 255),
        1
    )

    if SHOW_LANDMARK_INDEX:

        cv2.putText(
            image,
            str(label),
            (x + 7, y - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA
        )


def get_pixel_coordinates(face_landmarks, indices, width, height):

    points = []

    for idx in indices:

        lm = face_landmarks.landmark[idx]

        x = int(lm.x * width)
        y = int(lm.y * height)

        points.append((x, y))

    return points


# ============================================================
# 4. MEDIAPIPE FACE MESH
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
# 5. OPEN VIDEO
# ============================================================

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {video_path}")

frame_number = 0

print("\nVideo opened successfully.")
print("Press Q = Quit")
print("Press SPACE = Pause / Resume")
print("Press S = Save current annotated frame\n")


# ============================================================
# 6. MAIN PROCESSING LOOP
# ============================================================

paused = False
last_display = None

try:

    while True:

        if not paused:

            ret, frame = cap.read()

            if not ret:
                break

            frame_number += 1

            height, width = frame.shape[:2]

            # Original grayscale thermal frame
            grey = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            # Same enhancement used by main.py
            transformed_grey = ut.get_transformed_image(grey)

            # MediaPipe input
            rgb = cv2.cvtColor(
                transformed_grey,
                cv2.COLOR_GRAY2RGB
            )

            results = face_mesh.process(rgb)

            # Display on enhanced grayscale image
            display = cv2.cvtColor(
                transformed_grey,
                cv2.COLOR_GRAY2BGR
            )

            if results.multi_face_landmarks:

                for face_landmarks in results.multi_face_landmarks:

                    # Same EMA smoothing as main.py
                    face_landmarks = smoother.smooth(
                        face_landmarks
                    )

                    # ------------------------------------------------
                    # A. EYES
                    # ------------------------------------------------

                    eye_left_idx = 133
                    eye_right_idx = 362

                    eye_points = get_pixel_coordinates(
                        face_landmarks,
                        [eye_left_idx, eye_right_idx],
                        width,
                        height
                    )

                    # Use original utility function for eye boxes
                    eye_tl, eye_br, eye_tr, eye_bl, _ = (
                        ut.get_eyes_coordinates(
                            transformed_grey.copy(),
                            face_landmarks
                        )
                    )

                    cv2.rectangle(
                        display,
                        eye_tl,
                        eye_br,
                        (0, 255, 0),
                        2
                    )

                    cv2.rectangle(
                        display,
                        eye_tr,
                        eye_bl,
                        (0, 255, 0),
                        2
                    )

                    draw_point(
                        display,
                        eye_points[0],
                        133,
                        (0, 255, 0)
                    )

                    draw_point(
                        display,
                        eye_points[1],
                        362,
                        (0, 255, 0)
                    )

                    # ------------------------------------------------
                    # B. NOSE TIP
                    # ------------------------------------------------

                    nose_idx = 19

                    nose_point = get_pixel_coordinates(
                        face_landmarks,
                        [nose_idx],
                        width,
                        height
                    )[0]

                    nose_tl, nose_br, _ = (
                        ut.get_nose_tip_coordinates(
                            transformed_grey.copy(),
                            face_landmarks
                        )
                    )

                    cv2.rectangle(
                        display,
                        nose_tl,
                        nose_br,
                        (0, 0, 255),
                        2
                    )

                    draw_point(
                        display,
                        nose_point,
                        19,
                        (0, 0, 255)
                    )

                    # ------------------------------------------------
                    # C. LEFT AND RIGHT CHEEKS
                    # ------------------------------------------------

                    left_cheek = []
                    right_cheek = []

                    left_pts, right_pts, _ = (
                        ut.get_cheeks_coordinates(
                            transformed_grey.copy(),
                            face_landmarks,
                            left_cheek,
                            right_cheek
                        )
                    )

                    left_pts = np.array(
                        left_pts,
                        dtype=np.int32
                    )

                    right_pts = np.array(
                        right_pts,
                        dtype=np.int32
                    )

                    # Left cheek polygon
                    cv2.polylines(
                        display,
                        [left_pts],
                        True,
                        (255, 255, 0),
                        2
                    )

                    # Right cheek polygon
                    cv2.polylines(
                        display,
                        [right_pts],
                        True,
                        (255, 0, 255),
                        2
                    )

                    # Individual cheek landmark dots
                    left_indices = [
                        214, 216, 206, 120, 101, 50, 187
                    ]

                    right_indices = [
                        432, 436, 426, 349, 330, 280, 411
                    ]

                    for idx, point in zip(left_indices, left_pts):
                        draw_point(
                            display,
                            point,
                            idx,
                            (255, 255, 0)
                        )

                    for idx, point in zip(right_indices, right_pts):
                        draw_point(
                            display,
                            point,
                            idx,
                            (255, 0, 255)
                        )

                    # ------------------------------------------------
                    # D. FOREHEAD POLYGON
                    # ------------------------------------------------

                    forehead_indices = [
                        67, 109, 10, 338, 297,
                        333, 334, 107, 104
                    ]

                    forehead_pts, _, _ = (
                        ut.get_forhead_poly_coords(
                            transformed_grey.copy(),
                            face_landmarks
                        )
                    )

                    forehead_pts = np.array(
                        forehead_pts,
                        dtype=np.int32
                    )

                    cv2.polylines(
                        display,
                        [forehead_pts],
                        True,
                        (255, 165, 0),
                        2
                    )

                    for idx, point in zip(
                        forehead_indices,
                        forehead_pts
                    ):

                        draw_point(
                            display,
                            point,
                            idx,
                            (255, 165, 0)
                        )

                    # ------------------------------------------------
                    # E. BREATHING ROI
                    # ------------------------------------------------

                    breathing_tl, breathing_br, _ = (
                        ut.get_breathing_roi_cords(
                            transformed_grey.copy(),
                            face_landmarks
                        )
                    )

                    cv2.rectangle(
                        display,
                        breathing_tl,
                        breathing_br,
                        (255, 255, 255),
                        2
                    )

                    breathing_indices = [64, 278, 4, 94]

                    breathing_points = get_pixel_coordinates(
                        face_landmarks,
                        breathing_indices,
                        width,
                        height
                    )

                    for idx, point in zip(
                        breathing_indices,
                        breathing_points
                    ):

                        draw_point(
                            display,
                            point,
                            idx,
                            (255, 255, 255)
                        )

                    # ------------------------------------------------
                    # F. REGION LABELS
                    # ------------------------------------------------

                    cv2.putText(
                        display,
                        "EYES",
                        (eye_tl[0], eye_tl[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1
                    )

                    cv2.putText(
                        display,
                        "NOSE",
                        (nose_tl[0], nose_tl[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        1
                    )

                    cv2.putText(
                        display,
                        "LEFT CHEEK",
                        tuple(left_pts[0]),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 0),
                        1
                    )

                    cv2.putText(
                        display,
                        "RIGHT CHEEK",
                        tuple(right_pts[0]),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 0, 255),
                        1
                    )

                    cv2.putText(
                        display,
                        "FOREHEAD",
                        tuple(forehead_pts[0]),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 165, 0),
                        1
                    )

            else:

                smoother.reset()

                cv2.putText(
                    display,
                    "FACE NOT DETECTED",
                    (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            # Frame counter
            cv2.putText(
                display,
                f"Frame: {frame_number}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            last_display = display.copy()

        # ----------------------------------------------------
        # DISPLAY
        # ----------------------------------------------------

        if last_display is not None:

            cv2.imshow(
                "Facial ROI Landmark Verification",
                last_display
            )

        key = cv2.waitKey(30) & 0xFF

        if key == ord('q'):
            break

        elif key == ord(' '):
            paused = not paused

        elif key == ord('s'):

            if last_display is not None:

                filename = (
                    f"landmark_check_frame_{frame_number}.png"
                )

                cv2.imwrite(filename, last_display)

                print(f"Saved: {filename}")

finally:

    cap.release()
    face_mesh.close()
    cv2.destroyAllWindows()

    print("\nLandmark verification completed.")

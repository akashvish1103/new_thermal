
import cv2
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt
from collections import deque

import utilities


# ============================================================
# TC001 SETTINGS
# ============================================================

CAMERA_ID = 0

WIDTH = 256
HEIGHT = 192

RAW_FRAME_SIZE = 384 * 256 * 2


# ============================================================
# MEDIA PIPE SETUP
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
# CAMERA SETUP
# ============================================================

cap = cv2.VideoCapture(CAMERA_ID)

if not cap.isOpened():
    print("ERROR: Could not open TOPDON TC001")
    exit()

# IMPORTANT:
# Keep the raw TC001 data.
cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)


# ============================================================
# LIVE GRAPH SETTINGS
# ============================================================

MAX_POINTS = 300

time_data = deque(maxlen=MAX_POINTS)

forehead_data = deque(maxlen=MAX_POINTS)
left_cheek_data = deque(maxlen=MAX_POINTS)
right_cheek_data = deque(maxlen=MAX_POINTS)
breathing_data = deque(maxlen=MAX_POINTS)

frame_number = 0


# ============================================================
# MATPLOTLIB LIVE GRAPH
# ============================================================

plt.ion()

fig, axes = plt.subplots(4, 1, figsize=(10, 8))

ax_forehead = axes[0]
ax_left = axes[1]
ax_right = axes[2]
ax_breathing = axes[3]

line_forehead, = ax_forehead.plot([], [])
line_left, = ax_left.plot([], [])
line_right, = ax_right.plot([], [])
line_breathing, = ax_breathing.plot([], [])

ax_forehead.set_title("Forehead Temperature")
ax_left.set_title("Left Cheek Temperature")
ax_right.set_title("Right Cheek Temperature")
ax_breathing.set_title("Breathing ROI Temperature")

for ax in axes:
    ax.set_xlabel("Time / Frame")
    ax.set_ylabel("Temperature (°C)")
    ax.grid(True)


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    # --------------------------------------------------------
    # Read TC001 raw frame
    # --------------------------------------------------------

    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame")
        break

    frame_number += 1

    # --------------------------------------------------------
    # Convert OpenCV raw frame into one-dimensional bytes
    # --------------------------------------------------------

    raw_bytes = frame.reshape(-1)

    # Safety check
    if raw_bytes.size != RAW_FRAME_SIZE:
        print(
            "Unexpected raw frame size:",
            raw_bytes.size,
            "Expected:",
            RAW_FRAME_SIZE
        )
        continue


    # ========================================================
    # SPLIT TC001 DATA INTO TWO IMAGES
    # ========================================================

    # TC001 raw structure:
    #
    # First image:
    # 256 x 192 x 2 bytes
    #
    # Second image:
    # 256 x 192 x 2 bytes
    #
    # Total:
    # 384 x 256 x 2 bytes
    # ========================================================

    raw = raw_bytes.reshape(
        2,
        HEIGHT,
        WIDTH,
        2
    )


    # ========================================================
    # FIRST IMAGE
    # ========================================================

    # First half is used for MediaPipe.
    #
    # Convert its first byte to grayscale.
    # ========================================================

    grey_frame = raw[0, :, :, 0].copy()


    # ========================================================
    # SECOND IMAGE = RADIOMETRIC DATA
    # ========================================================

    thermal_bytes = raw[1]


    # --------------------------------------------------------
    # Reconstruct 16-bit temperature value
    # --------------------------------------------------------

    low_byte = thermal_bytes[:, :, 0].astype(np.uint16)

    high_byte = thermal_bytes[:, :, 1].astype(np.uint16)

    raw_temperature = (
        low_byte |
        (high_byte << 8)
    )


    # ========================================================
    # CONVERT RAW VALUE TO KELVIN
    # ========================================================

    temperature_kelvin = (
        raw_temperature.astype(np.float32) / 64.0
    )


    # ========================================================
    # CONVERT KELVIN TO CELSIUS
    # ========================================================

    temperature_celsius = (
        temperature_kelvin - 273.15
    )


    # ========================================================
    # TRANSFORM FIRST IMAGE
    # ========================================================

    transformed_image = utilities.get_transformed_image(
        grey_frame
    )


    # ========================================================
    # MEDIA PIPE
    # ========================================================

    # MediaPipe expects RGB.
    rgb_image = cv2.cvtColor(
        transformed_image,
        cv2.COLOR_GRAY2RGB
    )

    rgb_image.flags.writeable = False

    results = face_mesh.process(rgb_image)

    rgb_image.flags.writeable = True


    # ========================================================
    # NO FACE DETECTED
    # ========================================================

    if not results.multi_face_landmarks:

        cv2.imshow(
            "TC001 Facial Image",
            transformed_image
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        continue


    # ========================================================
    # FACE DETECTED
    # ========================================================

    for face_landmarks in results.multi_face_landmarks:

        # ====================================================
        # Make display image BGR
        # ====================================================

        display_frame = cv2.cvtColor(
            transformed_image,
            cv2.COLOR_GRAY2BGR
        )


        # ====================================================
        # FOREHEAD ROI
        # ====================================================

        forehead_points, _, display_frame = (
            utilities.get_forhead_poly_coords(
                display_frame,
                face_landmarks
            )
        )


        # ----------------------------------------------------
        # Create forehead mask
        # ----------------------------------------------------

        forehead_mask = np.zeros(
            (HEIGHT, WIDTH),
            dtype=np.uint8
        )

        cv2.fillPoly(
            forehead_mask,
            [forehead_points],
            255
        )


        # ----------------------------------------------------
        # Get forehead temperatures
        # ----------------------------------------------------

        forehead_pixels = temperature_celsius[
            forehead_mask == 255
        ]


        if forehead_pixels.size > 0:
            forehead_temperature = np.mean(
                forehead_pixels
            )
        else:
            forehead_temperature = np.nan


        # ====================================================
        # CHEEK ROIs
        # ====================================================

        points_left = []
        points_right = []


        points_left, points_right, display_frame = (
            utilities.get_cheeks_coordinates(
                display_frame,
                face_landmarks,
                points_left,
                points_right
            )
        )


        # ----------------------------------------------------
        # Left cheek mask
        # ----------------------------------------------------

        left_cheek_mask = np.zeros(
            (HEIGHT, WIDTH),
            dtype=np.uint8
        )

        left_cheek_polygon = np.array(
            points_left,
            dtype=np.int32
        )

        cv2.fillPoly(
            left_cheek_mask,
            [left_cheek_polygon],
            255
        )


        # ----------------------------------------------------
        # Right cheek mask
        # ----------------------------------------------------

        right_cheek_mask = np.zeros(
            (HEIGHT, WIDTH),
            dtype=np.uint8
        )

        right_cheek_polygon = np.array(
            points_right,
            dtype=np.int32
        )

        cv2.fillPoly(
            right_cheek_mask,
            [right_cheek_polygon],
            255
        )


        # ----------------------------------------------------
        # Left cheek temperature
        # ----------------------------------------------------

        left_cheek_pixels = temperature_celsius[
            left_cheek_mask == 255
        ]


        if left_cheek_pixels.size > 0:
            left_cheek_temperature = np.mean(
                left_cheek_pixels
            )
        else:
            left_cheek_temperature = np.nan


        # ----------------------------------------------------
        # Right cheek temperature
        # ----------------------------------------------------

        right_cheek_pixels = temperature_celsius[
            right_cheek_mask == 255
        ]


        if right_cheek_pixels.size > 0:
            right_cheek_temperature = np.mean(
                right_cheek_pixels
            )
        else:
            right_cheek_temperature = np.nan


        # ====================================================
        # BREATHING ROI
        # ====================================================

        breathing_top_left, breathing_bottom_right, display_frame = (
            utilities.get_breathing_roi_cords(
                display_frame,
                face_landmarks
            )
        )


        # ----------------------------------------------------
        # Extract coordinates
        # ----------------------------------------------------

        bx1, by1 = breathing_top_left
        bx2, by2 = breathing_bottom_right


        # ----------------------------------------------------
        # Clamp coordinates
        # ----------------------------------------------------

        bx1 = max(0, min(WIDTH, bx1))
        bx2 = max(0, min(WIDTH, bx2))

        by1 = max(0, min(HEIGHT, by1))
        by2 = max(0, min(HEIGHT, by2))


        # ----------------------------------------------------
        # Make sure coordinates are valid
        # ----------------------------------------------------

        if bx1 < bx2 and by1 < by2:

            breathing_roi = temperature_celsius[
                by1:by2,
                bx1:bx2
            ]

            breathing_temperature = np.mean(
                breathing_roi
            )

        else:

            breathing_temperature = np.nan


        # ====================================================
        # ADD TEMPERATURE VALUES TO DISPLAY
        # ====================================================

        cv2.putText(
            display_frame,
            f"Forehead: {forehead_temperature:.2f} C",
            (5, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )

        cv2.putText(
            display_frame,
            f"Left Cheek: {left_cheek_temperature:.2f} C",
            (5, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )

        cv2.putText(
            display_frame,
            f"Right Cheek: {right_cheek_temperature:.2f} C",
            (5, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )

        cv2.putText(
            display_frame,
            f"Breathing: {breathing_temperature:.2f} C",
            (5, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )


        # ====================================================
        # SAVE DATA FOR LIVE GRAPHS
        # ====================================================

        time_data.append(frame_number)

        forehead_data.append(
            forehead_temperature
        )

        left_cheek_data.append(
            left_cheek_temperature
        )

        right_cheek_data.append(
            right_cheek_temperature
        )

        breathing_data.append(
            breathing_temperature
        )


        # ====================================================
        # UPDATE LIVE GRAPHS
        # ====================================================

        line_forehead.set_data(
            list(time_data),
            list(forehead_data)
        )

        line_left.set_data(
            list(time_data),
            list(left_cheek_data)
        )

        line_right.set_data(
            list(time_data),
            list(right_cheek_data)
        )

        line_breathing.set_data(
            list(time_data),
            list(breathing_data)
        )


        # ----------------------------------------------------
        # Automatically adjust graph limits
        # ----------------------------------------------------

        for ax, data in zip(
            axes,
            [
                forehead_data,
                left_cheek_data,
                right_cheek_data,
                breathing_data
            ]
        ):

            if len(data) > 1:

                valid_data = [
                    value
                    for value in data
                    if not np.isnan(value)
                ]

                if len(valid_data) > 0:

                    minimum = min(valid_data)
                    maximum = max(valid_data)

                    margin = 0.5

                    ax.set_xlim(
                        min(time_data),
                        max(time_data) + 1
                    )

                    ax.set_ylim(
                        minimum - margin,
                        maximum + margin
                    )


        fig.canvas.draw()
        fig.canvas.flush_events()


        # ====================================================
        # PRINT CURRENT VALUES
        # ====================================================

        print(
            f"\r"
            f"Forehead: {forehead_temperature:.2f} °C | "
            f"Left Cheek: {left_cheek_temperature:.2f} °C | "
            f"Right Cheek: {right_cheek_temperature:.2f} °C | "
            f"Breathing: {breathing_temperature:.2f} °C",
            end=""
        )


        # ====================================================
        # DISPLAY IMAGE
        # ====================================================

        cv2.imshow(
            "TC001 Facial Image",
            display_frame
        )


    # ========================================================
    # KEYBOARD CONTROL
    # ========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

face_mesh.close()

plt.ioff()
plt.close('all')

print()
print("Program stopped.")

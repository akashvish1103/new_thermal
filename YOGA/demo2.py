# Using this as a Driver of the Utility of Scratch
# this file using all the ROI from utility code

import mediapipe as mp
import numpy as np
import cv2
import utilities as ut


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

UPPER_LIPS_LANDMARK = [13, 206, 426]

NOSE_HORIZONTAL_LANDMARKS = [64, 278]

NOSE_VERTICAL_LANDMARKS = [4, 94]

NOSE_LANDMARKS = (
    NOSE_HORIZONTAL_LANDMARKS
    + NOSE_VERTICAL_LANDMARKS
    + UPPER_LIPS_LANDMARK
)


# ============================================================
# LIVE WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam")
    exit()


# ============================================================
# Main Loop
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to capture frame")
        break


    # ========================================================
    # Get frame dimensions
    # ========================================================

    height, width = frame.shape[:2]


    # ========================================================
    # Split the TOPDON frame into upper and lower images
    # ========================================================

    upper_image = frame[:height // 2, :]

    lower_image = frame[height // 2:, :]


    # ========================================================
    # Convert ONLY the upper image to grayscale
    # ========================================================

    grey = cv2.cvtColor(
        upper_image,
        cv2.COLOR_BGR2GRAY
    )


    # ========================================================
    # Transform image using utility function
    # ========================================================

    transformed_grey = ut.get_transformed_image(grey)


    # ========================================================
    # ROTATE 90° RIGHT
    # ========================================================

    # transformed_grey = cv2.rotate(
    #     transformed_grey,
    #     cv2.ROTATE_90_CLOCKWISE
    # )


    # ========================================================
    # Convert grayscale image to 3-channel image
    # MediaPipe expects a 3-channel image
    # ========================================================

    rgb = cv2.cvtColor(
        transformed_grey,
        cv2.COLOR_GRAY2BGR
    )


    # ========================================================
    # MediaPipe Face Mesh
    # ========================================================

    results = face_mesh.process(rgb)


    # ========================================================
    # IMPORTANT:
    # Default frame when no face is detected
    # ========================================================

    got_frame = transformed_grey.copy()


    # ========================================================
    # Process detected face
    # ========================================================

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:


            # =================================================
            # Breathing ROI
            # =================================================

            top_left_cords, bottom_right_cords, got_frame = (
                ut.get_breathing_roi_cords(
                    transformed_grey,
                    face_landmarks
                )
            )


            # =================================================
            # Forehead ROI
            # =================================================

            polygon_points, mean_pixel, got_frame = (
                ut.get_forhead_poly_coords(
                    transformed_grey,
                    face_landmarks
                )
            )


            # =================================================
            # Cheeks ROI
            # =================================================

            l, r, got_frame = ut.get_cheeks_coordinates(
                transformed_grey,
                face_landmarks,
                [],
                []
            )


            # =================================================
            # Eyes ROI
            # =================================================

            (
                top_left_coords,
                bottom_right_coords,
                top_right_coords,
                bottom_left_coords,
                got_frame
            ) = ut.get_eyes_coordinates(
                transformed_grey,
                face_landmarks
            )


            # =================================================
            # Nose tip ROI
            # =================================================

            (
                top_left_coords,
                bottom_right_coords,
                got_frame
            ) = ut.get_nose_tip_coordinates(
                transformed_grey,
                face_landmarks
            )


            # =================================================
            # Print ROI information
            # =================================================

            print(
                top_left_cords,
                bottom_right_cords,
                type(got_frame)
            )

            print(
                polygon_points,
                mean_pixel,
                type(got_frame)
            )

            print(
                l,
                r,
                type(got_frame)
            )

            print(
                top_left_coords,
                bottom_right_coords,
                top_right_coords,
                bottom_left_coords,
                type(got_frame)
            )

            print(
                top_left_coords,
                bottom_right_coords,
                type(got_frame)
            )

            print("#" * 150)


    # ========================================================
    # Display processed upper image
    # ========================================================

    cv2.imshow(
        "Transformed Upper Image Grey",
        got_frame
    )


    # ========================================================
    # Display original full TOPDON frame
    # ========================================================

    cv2.imshow(
        "RGB Frame",
        frame
    )


    # ========================================================
    # Press Q to quit
    # ========================================================

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# ============================================================
# Release
# ============================================================

cap.release()

cv2.destroyAllWindows()
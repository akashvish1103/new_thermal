import cv2
import numpy as np

# ============================================================
# TC001 SETTINGS
# ============================================================

CAMERA_INDEX = 0

WIDTH = 256
HEIGHT = 192


# ============================================================
# CONVERT RADIOMETRIC DATA TO CELSIUS
# ============================================================

def decode_temperature_celsius(thermal_bytes):

    low = thermal_bytes[:, :, 0].astype(np.uint16)

    high = thermal_bytes[:, :, 1].astype(np.uint16)

    raw_value = low + (high << 8)

    temperature_kelvin = (
        raw_value.astype(np.float32) / 64.0
    )

    temperature_celsius = (
        temperature_kelvin - 273.15
    )

    return temperature_celsius


# ============================================================
# MOUSE CLICK FUNCTION
# ============================================================

def mouse_callback(event, x, y, flags, param):

    if event == cv2.EVENT_LBUTTONDOWN:

        temperature_celsius = param

        # Make sure click is inside image
        if (
            0 <= x < temperature_celsius.shape[1]
            and
            0 <= y < temperature_celsius.shape[0]
        ):

            temperature = temperature_celsius[y, x]

            print(
                f"Clicked coordinate: "
                f"x={x}, y={y}"
            )

            print(
                f"Radiometric temperature: "
                f"{temperature:.2f} °C"
            )

            print("-" * 50)


# ============================================================
# OPEN TC001
# ============================================================

cap = cv2.VideoCapture(
    CAMERA_INDEX
)

if not cap.isOpened():

    print(
        "ERROR: Could not open TC001"
    )

    exit()


# IMPORTANT:
# Keep the raw TC001 stream

cap.set(
    cv2.CAP_PROP_CONVERT_RGB,
    0
)


# ============================================================
# WINDOWS
# ============================================================

cv2.namedWindow(
    "Upper Image"
)


cv2.namedWindow(
    "Radiometric Temperature"
)


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:

        print(
            "Failed to read TC001 frame"
        )

        break


    # ========================================================
    # TC001 RAW FRAME
    #
    # Expected:
    #
    # 2 x 192 x 256 x 2
    #
    # raw[0] = visual image
    # raw[1] = radiometric data
    # ========================================================

    try:

        raw = np.reshape(
            frame[0],
            (
                2,
                HEIGHT,
                WIDTH,
                2
            )
        )

    except Exception as e:

        print(
            "Reshape error:",
            e
        )

        break


    # ========================================================
    # UPPER / VISUAL IMAGE
    # ========================================================

    image_yuyv = raw[0]


    # Convert YUYV to grayscale

    upper_image = cv2.cvtColor(
        image_yuyv,
        cv2.COLOR_YUV2GRAY_YUYV
    )


    # ========================================================
    # LOWER / RADIOMETRIC IMAGE
    # ========================================================

    thermal_bytes = raw[1]


    # Convert radiometric bytes to Celsius

    temperature_celsius = (
        decode_temperature_celsius(
            thermal_bytes
        )
    )


    # ========================================================
    # CREATE TEMPERATURE HEATMAP
    # ========================================================

    temp_min = np.nanmin(
        temperature_celsius
    )

    temp_max = np.nanmax(
        temperature_celsius
    )


    # Normalize temperature to 0-255

    if temp_max > temp_min:

        temperature_normalized = (
            (
                temperature_celsius
                - temp_min
            )
            /
            (
                temp_max
                - temp_min
            )
            * 255
        ).astype(
            np.uint8
        )

    else:

        temperature_normalized = np.zeros(
            temperature_celsius.shape,
            dtype=np.uint8
        )


    # Apply colormap

    temperature_heatmap = cv2.applyColorMap(
        temperature_normalized,
        cv2.COLORMAP_JET
    )


    # ========================================================
    # SHOW TEMPERATURE RANGE
    # ========================================================

    cv2.putText(
        temperature_heatmap,
        f"Min: {temp_min:.2f} C",
        (5, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1
    )

    cv2.putText(
        temperature_heatmap,
        f"Max: {temp_max:.2f} C",
        (5, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1
    )


    # ========================================================
    # SET MOUSE CALLBACK
    # ========================================================

    cv2.setMouseCallback(
        "Upper Image",
        mouse_callback,
        temperature_celsius
    )


    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.imshow(
        "Upper Image",
        upper_image
    )

    cv2.imshow(
        "Radiometric Temperature",
        temperature_heatmap
    )


    # ========================================================
    # QUIT
    # ========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()
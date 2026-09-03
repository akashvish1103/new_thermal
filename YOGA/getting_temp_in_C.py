# import cv2
# import numpy as np

# cap = cv2.VideoCapture(0)

# ret, frame = cap.read()

# if not ret:
#     print("Failed to read frame")
#     cap.release()
#     exit()

# print("Shape:", frame.shape)
# print("Dtype:", frame.dtype)

# # Bottom half
# bottom = frame[192:384, :, :]

# # Print several pixels
# coordinates = [
#     (128, 96),
#     (100, 100),
#     (150, 100),
#     (128, 80),
#     (128, 120),
# ]

# for x, y in coordinates:
#     print(f"(x={x}, y={y}) -> BGR =", bottom[y, x])

# cap.release()

####################################################################################################################


import cv2
import numpy as np


# ============================================================
# TOPDON TC001
# Read one frame and extract temperature at (x, y)
# ============================================================

CAMERA_ID = 0

# Thermal image resolution
WIDTH = 256
HEIGHT = 192

# ------------------------------------------------------------
# Open camera
# ------------------------------------------------------------

cap = cv2.VideoCapture(CAMERA_ID)

if not cap.isOpened():
    print("ERROR: Could not open TOPDON TC001")
    exit()

# IMPORTANT:
# Do NOT let OpenCV convert the raw camera data to BGR.
cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)

# ------------------------------------------------------------
# Read one frame
# ------------------------------------------------------------

ret, frame = cap.read()

if not ret:
    print("ERROR: Could not read frame")
    cap.release()
    exit()

print("OpenCV frame shape:", frame.shape)
print("OpenCV frame dtype:", frame.dtype)

# ------------------------------------------------------------
# The TC001 returns two 256 x 192 images.
#
# The raw stream is interpreted as:
#
#     2 images
#     x 192 rows
#     x 256 columns
#     x 2 bytes
#
# ------------------------------------------------------------

try:
    raw = np.reshape(
        frame[0],
        (2, HEIGHT, WIDTH, 2)
    )
except Exception as e:
    print("ERROR while reshaping frame:")
    print(e)
    cap.release()
    exit()


# ------------------------------------------------------------
# Select the SECOND image.
#
# This is the thermal data.
# ------------------------------------------------------------

thermal_bytes = raw[1, :, :, :]


# ------------------------------------------------------------
# Convert the two bytes of each pixel into a 16-bit value.
#
# TC001 temperature encoding:
#
#     T(K) = raw / 64
#
# ------------------------------------------------------------

low = thermal_bytes[:, :, 0].astype(np.uint16)
high = thermal_bytes[:, :, 1].astype(np.uint16)

raw_temperature = low + (high << 8)


# ------------------------------------------------------------
# Convert to Kelvin
# ------------------------------------------------------------

temperature_kelvin = raw_temperature.astype(np.float32) / 64.0


# ------------------------------------------------------------
# Convert to Celsius
# ------------------------------------------------------------

temperature_celsius = temperature_kelvin - 273.15


# ------------------------------------------------------------
# Select ONE pixel
#
# x = 0 ... 255
# y = 0 ... 191
# ------------------------------------------------------------

x = 128
y = 96


# ------------------------------------------------------------
# Read temperature at this pixel
# ------------------------------------------------------------

kelvin = temperature_kelvin[y, x]
celsius = temperature_celsius[y, x]


# ------------------------------------------------------------
# Print result
# ------------------------------------------------------------

print()
print("======================================")
print("TOPDON TC001 TEMPERATURE")
print("======================================")

print("Pixel coordinate:")
print("x =", x)
print("y =", y)

print()

print("Raw value:")
print(raw_temperature[y, x])

print()

print("Temperature:")
print(f"{kelvin:.2f} K")

print(f"{celsius:.2f} °C")

print()

print("Temperature matrix shape:")
print(temperature_celsius.shape)

print("======================================")


# ------------------------------------------------------------
# Release camera
# ------------------------------------------------------------

cap.release()
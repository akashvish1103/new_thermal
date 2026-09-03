import cv2
import os

# ============================================================
# VIDEO PATH
# ============================================================

video_path = r"D:\2026-08-20_Thermal_Meditation\TopInfrared\3.mp4"


# ============================================================
# OUTPUT PATH
# ============================================================

video_dir = os.path.dirname(video_path)
video_name = os.path.splitext(os.path.basename(video_path))[0]

original_frame_path = os.path.join(
    video_dir,
    f"{video_name}_first_frame_original.png"
)

gray_frame_path = os.path.join(
    video_dir,
    f"{video_name}_first_frame_grayscale.png"
)


# ============================================================
# READ VIDEO
# ============================================================

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError(f"Could not open video:\n{video_path}")


# ============================================================
# READ FIRST FRAME
# ============================================================

ret, frame = cap.read()

if not ret:
    cap.release()
    raise RuntimeError("Could not read the first frame from the video.")


# ============================================================
# ORIGINAL FRAME INFORMATION
# ============================================================

height, width = frame.shape[:2]
channels = frame.shape[2] if len(frame.shape) == 3 else 1

print("=" * 60)
print("ORIGINAL FIRST FRAME")
print("=" * 60)
print(f"Width      : {width} pixels")
print(f"Height     : {height} pixels")
print(f"Dimensions : {width} x {height}")
print(f"Channels   : {channels}")
print(f"Data type  : {frame.dtype}")


# ============================================================
# SAVE ORIGINAL FRAME
# ============================================================

cv2.imwrite(original_frame_path, frame)

print(f"\nOriginal frame saved to:")
print(original_frame_path)


# ============================================================
# CONVERT TO SINGLE-CHANNEL GRAYSCALE
# ============================================================

gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


# ============================================================
# GRAYSCALE INFORMATION
# ============================================================

gray_height, gray_width = gray.shape

print("\n" + "=" * 60)
print("GRAYSCALE FIRST FRAME")
print("=" * 60)
print(f"Width      : {gray_width} pixels")
print(f"Height     : {gray_height} pixels")
print(f"Dimensions : {gray_width} x {gray_height}")
print(f"Channels   : 1")
print(f"Data type  : {gray.dtype}")
print(f"Min value  : {gray.min()}")
print(f"Max value  : {gray.max()}")
print(f"Mean value : {gray.mean():.3f}")


# ============================================================
# SAVE GRAYSCALE FRAME
# ============================================================

cv2.imwrite(gray_frame_path, gray)

print(f"\nGrayscale frame saved to:")
print(gray_frame_path)


# ============================================================
# CLEANUP
# ============================================================

cap.release()

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
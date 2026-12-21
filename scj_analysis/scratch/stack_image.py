import cv2
import numpy as np


import cv2
import numpy as np
import os


# Image paths
image1_path = r"C:\Users\Akash Vishwakarma\Downloads\Screenshot 2026-10-15 123515.png"
image2_path = r"C:\Users\Akash Vishwakarma\Downloads\ss-grey.png"

# Destination folder and output filename
dest_folder = r"C:\Users\Akash Vishwakarma\Downloads"
output_path = os.path.join(dest_folder, "stacked_image.png")

# Read images
img1 = cv2.imread(image1_path)
img2 = cv2.imread(image2_path)

# Check whether images were loaded
if img1 is None or img2 is None:
    raise FileNotFoundError("Could not load one or both images. Check the file paths.")

# Create destination folder if it doesn't exist
os.makedirs(dest_folder, exist_ok=True)

# Resize both images to the same width while preserving aspect ratio
target_width = min(img1.shape[1], img2.shape[1])

def resize_width(image, width):
    height = int(image.shape[0] * width / image.shape[1])
    return cv2.resize(image, (width, height))

img1 = resize_width(img1, target_width)
img2 = resize_width(img2, target_width)

# Stack vertically: image 1 on top, image 2 below
stacked_image = np.vstack((img1, img2))

# Save the stacked image
if cv2.imwrite(output_path, stacked_image):
    print(f"Stacked image saved successfully: {output_path}")
else:
    raise IOError(f"Failed to save stacked image: {output_path}")

# Display in OpenCV window
cv2.imshow("Stacked Images", stacked_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
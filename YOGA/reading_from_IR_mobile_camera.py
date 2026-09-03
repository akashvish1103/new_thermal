import cv2

# Open the camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open camera")
    exit()

# Camera-reported resolution
print("Camera-reported width :", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print("Camera-reported height:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to capture frame")
        break

    # Rotate the received frame 90 degrees clockwise
    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

    # Actual frame dimensions after rotation
    height, width, channels = frame.shape

    print(
        f"Frame: width={width}, height={height}, channels={channels}"
    )

    # Split the rotated frame into two halves
    half_height = height // 2

    upper_image = frame[:half_height, :]
    lower_image = frame[half_height:, :]

    # Display all three for comparison
    cv2.imshow("Whole Frame", frame)
    cv2.imshow("Upper Image", upper_image)
    cv2.imshow("Lower Image", lower_image)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

print(upper_image)
print(lower_image)

cap.release()
cv2.destroyAllWindows()
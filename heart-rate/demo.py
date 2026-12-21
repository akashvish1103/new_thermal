
import cv2
import numpy as np
import time
from scipy.signal import butter, filtfilt, detrend, welch
from collections import deque

# ---------------- CONFIGURATION ----------------

CAMERA_ID = 0
WINDOW_SECONDS = 30
MIN_HR = 45
MAX_HR = 180

# Expected webcam FPS
FPS = 30

# ---------------- FACE DETECTION ----------------

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Store RGB measurements
rgb_buffer = deque(maxlen=FPS * WINDOW_SECONDS)
time_buffer = deque(maxlen=FPS * WINDOW_SECONDS)

# ---------------- POS ALGORITHM ----------------

def pos_algorithm(rgb_signals, fps):

    # RGB signals: shape (frames, 3)
    C = rgb_signals.T

    # Normalize each colour channel
    mean_rgb = np.mean(C, axis=1, keepdims=True)
    Cn = C / (mean_rgb + 1e-8)

    # POS projection
    S1 = Cn[1] - Cn[2]
    S2 = Cn[1] + Cn[2] - 2 * Cn[0]

    # Standard deviation normalization
    alpha = np.std(S1) / (np.std(S2) + 1e-8)

    pulse = S1 + alpha * S2

    return pulse


# ---------------- FILTERING ----------------

def bandpass_filter(signal, fps):

    nyquist = fps / 2

    low = 0.7 / nyquist
    high = 3.0 / nyquist

    b, a = butter(3, [low, high], btype="band")

    return filtfilt(b, a, signal)


# ---------------- HEART RATE ----------------

def estimate_hr(pulse, fps):

    pulse = detrend(pulse)

    pulse = bandpass_filter(pulse, fps)

    frequencies, power = welch(
        pulse,
        fs=fps,
        nperseg=min(len(pulse), 512)
    )

    valid = (
        (frequencies >= MIN_HR / 60) &
        (frequencies <= MAX_HR / 60)
    )

    if not np.any(valid):
        return None

    dominant_frequency = frequencies[valid][
        np.argmax(power[valid])
    ]

    return dominant_frequency * 60


# ---------------- WEBCAM ----------------

cap = cv2.VideoCapture(CAMERA_ID)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

print("Starting webcam HR estimation...")
print("Keep your face relatively still.")

frame_count = 0
start_time = time.perf_counter()
last_hr = None

while True:

    ret, frame = cap.read()

    if not ret:
        break

    timestamp = time.perf_counter()

    gray = cv2.cvtColor(
        frame, cv2.COLOR_BGR2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(100, 100)
    )

    if len(faces) > 0:

        # Select largest detected face
        x, y, w, h = max(
            faces, key=lambda f: f[2] * f[3]
        )

        # Approximate skin ROIs
        forehead = frame[
            y + int(0.15*h):y + int(0.35*h),
            x + int(0.30*w):x + int(0.70*w)
        ]

        left_cheek = frame[
            y + int(0.50*h):y + int(0.75*h),
            x + int(0.10*w):x + int(0.35*w)
        ]

        right_cheek = frame[
            y + int(0.50*h):y + int(0.75*h),
            x + int(0.65*w):x + int(0.90*w)
        ]

        regions = [
            forehead,
            left_cheek,
            right_cheek
        ]

        if all(r.size > 0 for r in regions):

            # Average BGR values across facial ROIs
            bgr = np.array([
                np.mean(region, axis=(0, 1))
                for region in regions
            ])

            # Convert to RGB
            rgb = bgr[:, ::-1]

            # Average across all three ROIs
            rgb_mean = np.mean(rgb, axis=0)

            rgb_buffer.append(rgb_mean)
            time_buffer.append(timestamp)

        # Draw face rectangle and ROIs
        cv2.rectangle(
            frame, (x, y), (x+w, y+h),
            (0, 255, 0), 2
        )

        cv2.rectangle(
            frame,
            (x + int(.30*w), y + int(.15*h)),
            (x + int(.70*w), y + int(.35*h)),
            (255, 0, 0), 2
        )

    # ---------------- ESTIMATION ----------------

    if len(rgb_buffer) >= FPS * 10:

        times = np.array(time_buffer)

        # Actual average sampling frequency
        actual_fps = (
            (len(times)-1) /
            (times[-1]-times[0])
        )

        # Estimate only when sufficient data exists
        if len(rgb_buffer) >= FPS * 20:

            rgb_signals = np.array(rgb_buffer)

            pulse = pos_algorithm(
                rgb_signals, actual_fps
            )

            last_hr = estimate_hr(
                pulse, actual_fps
            )

    # Display HR
    display_hr = (
        f"HR: {last_hr:.1f} BPM"
        if last_hr is not None
        else "HR: Collecting data..."
    )

    cv2.putText(
        frame,
        display_hr,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("POS Heart Rate Estimation", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()



####################################################################################################
# Will get all the 17 clips of HDRS from the original video file using the markers file.

import os
import pandas as pd
import subprocess


# ============================================================
# HDRS CLIPPING - 17 QUESTIONS
# ============================================================


# # -------- CHANGE THESE TWO PATHS --------
VIDEO_FILE = r"E:\sorted_data\87\87_HDRS_Thermal_32_39.mpg"
MARKER_FILE = r"E:\sorted_data\87\87_HDRS_Markers.csv"

# Output folder
OUTPUT_DIR = r"E:\sorted_data\87_HDRS_Clips"


# ============================================================
# READ MARKER FILE
# ============================================================

df = pd.read_csv(MARKER_FILE)

print("\nMarker file columns:")
print(df.columns.tolist())

print("\nMarker data:")
print(df.to_string(index=False))


# ============================================================
# FIND MARKERS
# ============================================================

# START
start_rows = df[
    df["marker_type"].str.lower().str.strip() == "start"
]

if len(start_rows) != 1:
    raise ValueError(
        f"Expected exactly 1 START marker, found {len(start_rows)}"
    )

start_ms = int(start_rows.iloc[0]["timestamp_ms"])


# LOCK markers
lock_rows = df[
    df["marker_type"].str.lower().str.strip() == "lock"
].copy()

# Sort by question order
lock_rows = lock_rows.sort_values("question_order")

if len(lock_rows) != 17:
    raise ValueError(
        f"Expected 17 LOCK markers, found {len(lock_rows)}"
    )


# SUBMIT
submit_rows = df[
    df["marker_type"].str.lower().str.strip() == "submit"
]

if len(submit_rows) != 1:
    raise ValueError(
        f"Expected exactly 1 SUBMIT marker, found {len(submit_rows)}"
    )

submit_ms = int(submit_rows.iloc[0]["timestamp_ms"])


# ============================================================
# VERIFY START == LOCK Q1
# ============================================================

lock1_ms = int(lock_rows.iloc[0]["timestamp_ms"])

print("\n==============================================")
print("HDRS MARKER VERIFICATION")
print("==============================================")

print(f"START       : {start_ms}")
print(f"LOCK Q1     : {lock1_ms}")

if start_ms == lock1_ms:
    print("✓ START and LOCK Q1 are exactly identical.")
else:
    print("WARNING: START and LOCK Q1 are different.")


# ============================================================
# CONVERT TO VIDEO-RELATIVE SECONDS
# ============================================================

# All marker times are relative to START.
#
# Q1:
#     video start -> LOCK Q2
#
# Q2:
#     LOCK Q2 -> LOCK Q3
#
# ...
#
# Q17:
#     LOCK Q17 -> SUBMIT


lock_relative = (
    lock_rows["timestamp_ms"].astype(float) - start_ms
) / 1000.0

submit_relative = (
    submit_ms - start_ms
) / 1000.0

lock_relative = lock_relative.tolist()


# ============================================================
# CREATE QUESTION BOUNDARIES
# ============================================================

questions = []

for i in range(17):

    question_number = i + 1

    # Q1 starts at video beginning
    if i == 0:
        start_time = 0.0
    else:
        start_time = lock_relative[i]

    # Q1-Q16 end at next LOCK
    if i < 16:
        end_time = lock_relative[i + 1]

    # Q17 ends at SUBMIT
    else:
        end_time = submit_relative

    duration = end_time - start_time

    questions.append({
        "question": question_number,
        "start": start_time,
        "end": end_time,
        "duration": duration
    })


# ============================================================
# DISPLAY QUESTION TIMES
# ============================================================

print("\n==============================================")
print("HDRS QUESTION BOUNDARIES")
print("==============================================")

print(
    f"{'Question':<10}"
    f"{'Start':>12}"
    f"{'End':>12}"
    f"{'Duration':>14}"
)

print("-" * 50)

for q in questions:

    print(
        f"Q{q['question']:02d}"
        f"{q['start']:>12.3f}"
        f"{q['end']:>12.3f}"
        f"{q['duration']:>14.3f}"
    )


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# CLIP VIDEOS
# ============================================================

print("\n==============================================")
print("STARTING HDRS CLIPPING")
print("==============================================")

for q in questions:

    q_number = q["question"]
    start_time = q["start"]
    duration = q["duration"]

    output_file = os.path.join(
        OUTPUT_DIR,
        f"Q{q_number:02d}.mp4"
    )

    print(
        f"\nCreating Q{q_number:02d}"
    )

    print(
        f"Start    : {start_time:.3f} sec"
    )

    print(
        f"Duration : {duration:.3f} sec"
    )

    print(
        f"Output   : {output_file}"
    )


    # --------------------------------------------------------
    # FFmpeg
    # --------------------------------------------------------

    command = [
        "ffmpeg",

        "-y",

        # Input seeking
        "-ss",
        f"{start_time:.3f}",

        "-i",
        VIDEO_FILE,

        # Clip duration
        "-t",
        f"{duration:.3f}",

        # Video
        "-c:v",
        "libx264",

        "-preset",
        "medium",

        "-crf",
        "18",

        # Audio
        "-c:a",
        "aac",

        "-b:a",
        "192k",

        # Reset timestamps
        "-avoid_negative_ts",
        "make_zero",

        output_file
    ]


    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )


    if result.returncode != 0:

        print(
            f"❌ ERROR creating Q{q_number:02d}"
        )

        print(result.stderr)

    else:

        print(
            f"✓ Q{q_number:02d} completed"
        )


# ============================================================
# FINISHED
# ============================================================

print("\n==============================================")
print("HDRS CLIPPING COMPLETE")
print("==============================================")

print(
    f"\n17 clips saved in:\n{OUTPUT_DIR}"
)
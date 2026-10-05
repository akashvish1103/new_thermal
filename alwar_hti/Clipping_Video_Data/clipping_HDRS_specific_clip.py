# To get a SINGLE video containing a specific range of HDRS questions
# Ex-if i want a single video clip containing  from Q5 → Q6 → Q7 → ... → Q12   i.e. from START_QUESTION = 5 to END_QUESTION = 12 (both inclusive)
# 
 
import os
import pandas as pd
import subprocess


# ============================================================
# HDRS QUESTION-RANGE CLIPPING
# ============================================================

# ============================================================
# USER SETTINGS
# ============================================================

# -------- VIDEO AND MARKER FILE --------

# VIDEO_FILE = r"E:\sorted_data\87\87_HDRS_Thermal_32_39.mpg"
VIDEO_FILE = r"E:\sorted_data\44\44_HDRS_Thermal_25_40.mpg"      # input thermal video path

# MARKER_FILE = r"E:\sorted_data\87\87_HDRS_Markers.csv"            # HDRS marker CSV file path of that subject
MARKER_FILE = r"E:\sorted_data\44\44_HDRS_Markers.csv"


# -------- QUESTION RANGE --------
#
# Example:
# START_QUESTION = 5
# END_QUESTION   = 12
#
# This will create ONE video containing:
#
# Q5 → Q6 → Q7 → ... → Q12
#

START_QUESTION = 1                     # From question 5 to question 12 (both inclusive)
END_QUESTION = 3


# -------- OUTPUT FILE --------

OUTPUT_DIR = r"E:\sorted_data\44_HDRS_Trimmed"

# OUTPUT_FILE = os.path.join(
#     OUTPUT_DIR,
#     f"HDRS_Q{START_QUESTION:02d}_to_Q{END_QUESTION:02d}.mp4"
# )

# ============================================================
# CREATE OUTPUT FILENAME FROM INPUT VIDEO FILENAME
# ============================================================

video_filename = os.path.basename(VIDEO_FILE)

# Remove file extension
video_name = os.path.splitext(video_filename)[0]

# Split filename using "_"
parts = video_name.split("_")

# Take the last two parts of the filename
# Example:
# 44_HDRS_Thermal_25_40
#              └──┬──┘
#                25_40
filename_suffix = "_".join(parts[-2:])


# If extracting a single question
if START_QUESTION == END_QUESTION:

    output_filename = (
        f"HDRS_Q{START_QUESTION:02d}"
        f"_{filename_suffix}.mp4"
    )

# If extracting a range of questions
else:

    output_filename = (
        f"HDRS_Q{START_QUESTION:02d}"
        f"_to_Q{END_QUESTION:02d}"
        f"_{filename_suffix}.mp4"
    )


OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    output_filename
)

# ============================================================
# VALIDATE QUESTION RANGE
# ============================================================

if START_QUESTION < 1 or START_QUESTION > 17:
    raise ValueError(
        "START_QUESTION must be between 1 and 17."
    )

if END_QUESTION < 1 or END_QUESTION > 17:
    raise ValueError(
        "END_QUESTION must be between 1 and 17."
    )

if START_QUESTION > END_QUESTION:
    raise ValueError(
        "START_QUESTION cannot be greater than END_QUESTION."
    )


# ============================================================
# READ MARKER FILE
# ============================================================

df = pd.read_csv(MARKER_FILE)

print("\n==============================================")
print("MARKER FILE")
print("==============================================")

print("\nColumns:")
print(df.columns.tolist())

print("\nMarker data:")
print(df.to_string(index=False))


# ============================================================
# FIND START
# ============================================================

start_rows = df[
    df["marker_type"].astype(str).str.lower().str.strip() == "start"
]

if len(start_rows) != 1:
    raise ValueError(
        f"Expected exactly 1 START marker, "
        f"but found {len(start_rows)}."
    )

start_ms = int(start_rows.iloc[0]["timestamp_ms"])


# ============================================================
# FIND LOCK MARKERS
# ============================================================

lock_rows = df[
    df["marker_type"].astype(str).str.lower().str.strip() == "lock"
].copy()


# Sort according to question order
lock_rows = lock_rows.sort_values(
    "question_order"
).reset_index(drop=True)


# Check number of questions
if len(lock_rows) != 17:
    raise ValueError(
        f"Expected 17 LOCK markers, "
        f"but found {len(lock_rows)}."
    )


# ============================================================
# VERIFY QUESTION ORDER
# ============================================================

expected_questions = list(range(1, 18))

actual_questions = (
    lock_rows["question_order"]
    .astype(int)
    .tolist()
)

if actual_questions != expected_questions:

    raise ValueError(
        "LOCK question_order is not exactly 1-17.\n"
        f"Found: {actual_questions}"
    )


# ============================================================
# FIND SUBMIT
# ============================================================

submit_rows = df[
    df["marker_type"].astype(str).str.lower().str.strip() == "submit"
]

if len(submit_rows) != 1:
    raise ValueError(
        f"Expected exactly 1 SUBMIT marker, "
        f"but found {len(submit_rows)}."
    )

submit_ms = int(
    submit_rows.iloc[0]["timestamp_ms"]
)


# ============================================================
# VERIFY START == LOCK Q1
# ============================================================

lock1_ms = int(
    lock_rows.iloc[0]["timestamp_ms"]
)

print("\n==============================================")
print("HDRS MARKER VERIFICATION")
print("==============================================")

print(
    f"START timestamp : {start_ms}"
)

print(
    f"LOCK Q1         : {lock1_ms}"
)

if start_ms == lock1_ms:

    print(
        "✓ START and LOCK Q1 are exactly identical."
    )

else:

    print(
        "⚠ WARNING: START and LOCK Q1 are different."
    )


# ============================================================
# CONVERT LOCK TIMES TO VIDEO-RELATIVE SECONDS
# ============================================================

lock_relative = (
    lock_rows["timestamp_ms"].astype(float)
    - start_ms
) / 1000.0

lock_relative = lock_relative.tolist()


# SUBMIT relative time
submit_relative = (
    submit_ms - start_ms
) / 1000.0


# ============================================================
# DETERMINE START TIME OF SELECTED QUESTION
# ============================================================

if START_QUESTION == 1:

    # Q1 starts at the beginning of the video
    clip_start = 0.0

else:

    # Qn starts at LOCK n
    #
    # Python index:
    # Q1 -> index 0
    # Q2 -> index 1
    # ...
    #
    clip_start = lock_relative[
        START_QUESTION - 1
    ]


# ============================================================
# DETERMINE END TIME OF SELECTED QUESTION
# ============================================================

if END_QUESTION < 17:

    # Qn ends when the next question begins.
    #
    # Example:
    #
    # END_QUESTION = 12
    #
    # End = LOCK Q13
    #

    clip_end = lock_relative[
        END_QUESTION
    ]

else:

    # Q17 ends at SUBMIT

    clip_end = submit_relative


# ============================================================
# CALCULATE DURATION
# ============================================================

duration = clip_end - clip_start


if duration <= 0:

    raise ValueError(
        f"Invalid duration: {duration:.3f} seconds."
    )


# ============================================================
# PRINT SELECTED RANGE
# ============================================================

print("\n==============================================")
print("SELECTED HDRS RANGE")
print("==============================================")

print(
    f"Start Question : Q{START_QUESTION:02d}"
)

print(
    f"End Question   : Q{END_QUESTION:02d}"
)

print(
    f"Clip Start     : {clip_start:.3f} seconds"
)

print(
    f"Clip End       : {clip_end:.3f} seconds"
)

print(
    f"Duration       : {duration:.3f} seconds"
)

print(
    "\nSelected questions:"
)

for q in range(
    START_QUESTION,
    END_QUESTION + 1
):

    print(
        f"Q{q:02d}"
    )


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# FFMPEG COMMAND
# ============================================================

print("\n==============================================")
print("STARTING HDRS TRIMMING")
print("==============================================")


command = [

    "ffmpeg",

    "-y",

    # --------------------------------------------------------
    # Seek to selected question
    # --------------------------------------------------------

    "-ss",
    f"{clip_start:.3f}",

    "-i",
    VIDEO_FILE,

    # --------------------------------------------------------
    # Duration
    # --------------------------------------------------------

    "-t",
    f"{duration:.3f}",

    # --------------------------------------------------------
    # Video encoding
    # --------------------------------------------------------

    "-c:v",
    "libx264",

    "-preset",
    "medium",

    "-crf",
    "18",

    # --------------------------------------------------------
    # Audio encoding
    # --------------------------------------------------------

    "-c:a",
    "aac",

    "-b:a",
    "192k",

    # --------------------------------------------------------
    # Reset timestamps
    # --------------------------------------------------------

    "-avoid_negative_ts",
    "make_zero",

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    OUTPUT_FILE
]


print("\nFFmpeg command:")

print(
    " ".join(
        f'"{x}"' if " " in x else x
        for x in command
    )
)


# ============================================================
# RUN FFMPEG
# ============================================================

result = subprocess.run(
    command,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True
)


# ============================================================
# CHECK RESULT
# ============================================================

if result.returncode != 0:

    print("\n❌ ERROR WHILE TRIMMING VIDEO\n")

    print(result.stderr)

    raise RuntimeError(
        "FFmpeg failed to create the trimmed video."
    )


# ============================================================
# FINAL RESULT
# ============================================================

print("\n==============================================")
print("HDRS TRIMMING COMPLETE")
print("==============================================")

print(
    f"\n✓ Selected range:"
)

print(
    f"Q{START_QUESTION:02d} → "
    f"Q{END_QUESTION:02d}"
)

print(
    f"\n✓ Start time:"
    f" {clip_start:.3f} seconds"
)

print(
    f"✓ End time:"
    f" {clip_end:.3f} seconds"
)

print(
    f"✓ Duration:"
    f" {duration:.3f} seconds"
)

print(
    f"\n✓ Output file:"
)

print(
    OUTPUT_FILE
)

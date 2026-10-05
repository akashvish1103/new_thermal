
# To get a SINGLE video containing a specific range of PASSIVE questions
# Ex-if i want a single video clip containing  from Q5 → Q6 → Q7 → ... → Q12   i.e. from START_QUESTION = 5 to END_QUESTION = 12 (both inclusive)
# 


# ============================================================
# PASSIVE INTERROGATION - SPECIFIC QUESTION RANGE CLIPPING
#
# 48 QUESTIONS
#
# Example:
# START_QUESTION = 5
# END_QUESTION   = 12
#
# Output:
# Q05_to_Q12.mp4
#
# This contains the complete video portion from the
# beginning of Q5 until the end of Q12.

#-----------------------------------------------------------------

#### If i do START_QUESTION = 7
#            END_QUESTION = 7
#            Output:
#            Q07_to_Q07.mp4  (Only Q7 portion of the video)
# ============================================================


import os
import subprocess
import pandas as pd


# ============================================================
# USER SETTINGS
# ============================================================

# ------------------------------------------------------------
# Input Video Path (RGB/Thermal)
# ------------------------------------------------------------

# VIDEO_PATH = r"E:\sorted_data\87\87_Passive_Thermal_30_40.mpg"
VIDEO_PATH = r"E:\sorted_data\44\44_Passive_Thermal_25_40.mpg"


# ------------------------------------------------------------
# Marker CSV
# ------------------------------------------------------------

# TIMESTAMP_CSV = r"E:\sorted_data\87\87_Passive_Markers.csv"
TIMESTAMP_CSV = r"E:\sorted_data\44\44_Passive_Markers.csv"


# ------------------------------------------------------------
# Output Folder
# ------------------------------------------------------------

OUTPUT_FOLDER = r"E:\sorted_data\44\Passive_Trimmed"


# ------------------------------------------------------------
# FFmpeg
# ------------------------------------------------------------

FFMPEG = "ffmpeg"


# ============================================================
# QUESTION RANGE
# ============================================================

# ------------------------------------------------------------
# Change ONLY these two numbers
# ------------------------------------------------------------

START_QUESTION = 1
END_QUESTION = 5


# ============================================================
# VALIDATE QUESTION RANGE
# ============================================================

if START_QUESTION < 1 or START_QUESTION > 48:

    raise ValueError(
        "START_QUESTION must be between 1 and 48."
    )


if END_QUESTION < 1 or END_QUESTION > 48:

    raise ValueError(
        "END_QUESTION must be between 1 and 48."
    )


if START_QUESTION > END_QUESTION:

    raise ValueError(
        "START_QUESTION cannot be greater than END_QUESTION."
    )


# ============================================================
# CREATE OUTPUT FOLDER
# ============================================================

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# ============================================================
# READ CSV
# ============================================================

df = pd.read_csv(
    TIMESTAMP_CSV
)


print("\n==============================================")
print("PASSIVE MARKER FILE")
print("==============================================")

print("\nColumns:")
print(df.columns.tolist())

print("\nNumber of marker rows:")
print(len(df))


# ============================================================
# CONVERT TIMESTAMPS TO DATETIME
# ============================================================

df["start_time"] = pd.to_datetime(
    df["start_time"],
    utc=True
)

df["next_question_time"] = pd.to_datetime(
    df["next_question_time"],
    utc=True
)


# ============================================================
# VERIFY NUMBER OF QUESTIONS
# ============================================================

number_of_questions = len(df)

if number_of_questions != 48:

    raise ValueError(
        f"Expected 48 questions, "
        f"but found {number_of_questions} rows."
    )


# ============================================================
# VIDEO START = FIRST QUESTION START
# ============================================================

video_start = df.loc[
    0,
    "start_time"
]


print("\n==============================================")
print("PASSIVE VIDEO INFORMATION")
print("==============================================")

print(
    f"Video Start: {video_start}"
)

print(
    f"Total Questions: {number_of_questions}"
)


# ============================================================
# BUILD QUESTION TIMINGS
# ============================================================

question_timings = []


for i, row in df.iterrows():

    question_number = i + 1

    start_time = row["start_time"]

    end_time = row["next_question_time"]

    # --------------------------------------------------------
    # Convert to video-relative seconds
    # --------------------------------------------------------

    start_sec = (
        start_time - video_start
    ).total_seconds()

    end_sec = (
        end_time - video_start
    ).total_seconds()

    duration = end_sec - start_sec


    question_timings.append(
        {
            "question": question_number,
            "start": start_sec,
            "end": end_sec,
            "duration": duration
        }
    )


# ============================================================
# DISPLAY ALL QUESTION TIMINGS
# ============================================================

print("\n==============================================")
print("ALL PASSIVE QUESTION TIMINGS")
print("==============================================")

print(
    f"{'Question':<10}"
    f"{'Start':>12}"
    f"{'End':>12}"
    f"{'Duration':>14}"
)

print("-" * 50)


for q in question_timings:

    print(
        f"Q{q['question']:02d}"
        f"{q['start']:>12.3f}"
        f"{q['end']:>12.3f}"
        f"{q['duration']:>14.3f}"
    )


# ============================================================
# SELECT START QUESTION
# ============================================================

start_index = START_QUESTION - 1

selected_start = question_timings[
    start_index
]


clip_start = selected_start[
    "start"
]


# ============================================================
# SELECT END QUESTION
# ============================================================

end_index = END_QUESTION - 1

selected_end = question_timings[
    end_index
]


clip_end = selected_end[
    "end"
]


# ============================================================
# CALCULATE TOTAL CLIP DURATION
# ============================================================

clip_duration = (
    clip_end - clip_start
)


if clip_duration <= 0:

    raise ValueError(
        "Invalid clip duration."
    )


# ============================================================
# OUTPUT FILE
# ============================================================

# output_file = os.path.join(
#     OUTPUT_FOLDER,
#     f"PASSIVE_Q{START_QUESTION:02d}_to_Q{END_QUESTION:02d}.mp4"
# )

# ============================================================
# CREATE OUTPUT FILENAME FROM INPUT VIDEO FILENAME
# ============================================================

video_filename = os.path.basename(VIDEO_PATH)

# Remove file extension
video_name = os.path.splitext(video_filename)[0]

# Split filename using "_"
parts = video_name.split("_")

# Take the last two parts
# Example:
# 87_Passive_Thermal_25_40
#                  └──┬──┘
#                   25_40
filename_suffix = "_".join(parts[-2:])


# ============================================================
# OUTPUT FILENAME
# ============================================================

# Single question
if START_QUESTION == END_QUESTION:

    output_filename = (
        f"PASSIVE_Q{START_QUESTION:02d}"
        f"_{filename_suffix}.mp4"
    )

# Multiple questions
else:

    output_filename = (
        f"PASSIVE_Q{START_QUESTION:02d}"
        f"_to_Q{END_QUESTION:02d}"
        f"_{filename_suffix}.mp4"
    )


output_file = os.path.join(
    OUTPUT_FOLDER,
    output_filename
)

# ============================================================
# DISPLAY SELECTED RANGE
# ============================================================

print("\n==============================================")
print("SELECTED PASSIVE QUESTION RANGE")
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
    f"Total Duration : {clip_duration:.3f} seconds"
)

print(
    "\nSelected Questions:"
)

for q in range(
    START_QUESTION,
    END_QUESTION + 1
):

    print(
        f"Q{q:02d}"
    )


# ============================================================
# FFMPEG COMMAND
# ============================================================

print("\n==============================================")
print("STARTING PASSIVE CLIPPING")
print("==============================================")


cmd = [

    FFMPEG,

    "-y",

    # --------------------------------------------------------
    # Start position
    # --------------------------------------------------------

    "-ss",
    f"{clip_start:.3f}",

    # --------------------------------------------------------
    # Input video
    # --------------------------------------------------------

    "-i",
    VIDEO_PATH,

    # --------------------------------------------------------
    # Duration
    # --------------------------------------------------------

    "-t",
    f"{clip_duration:.3f}",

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

    output_file
]


print("\nFFmpeg command:")

print(
    " ".join(
        f'"{x}"' if " " in x else x
        for x in cmd
    )
)


# ============================================================
# RUN FFMPEG
# ============================================================

result = subprocess.run(
    cmd,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True
)


# ============================================================
# CHECK RESULT
# ============================================================

if result.returncode != 0:

    print("\n❌ ERROR WHILE CLIPPING\n")

    print(
        result.stderr
    )

    raise RuntimeError(
        "FFmpeg failed to create the clipped video."
    )


# ============================================================
# FINAL RESULT
# ============================================================

print("\n==============================================")
print("PASSIVE CLIPPING COMPLETE")
print("==============================================")

print(
    f"\n✓ Selected range:"
)

print(
    f"Q{START_QUESTION:02d} → "
    f"Q{END_QUESTION:02d}"
)

print(
    f"\n✓ Start:"
    f" {clip_start:.3f} seconds"
)

print(
    f"✓ End:"
    f" {clip_end:.3f} seconds"
)

print(
    f"✓ Duration:"
    f" {clip_duration:.3f} seconds"
)

print(
    "\n✓ Output:"
)

print(
    output_file
)

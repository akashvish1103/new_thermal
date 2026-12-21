
import shutil
import re
from pathlib import Path

# =====================================================
# 1. DEFINE SOURCE AND DESTINATION FOLDERS
# =====================================================

# Source folder containing thermal videos
video_source = Path(
    r"D:\Tihar_thermal_data_Input\Exported_Thermal_IRSoft_Alwar"
)

# Source folder containing question-wise temperature CSVs
csv_source = Path(
    r"D:\Tihar_thermal_data_Input\Module_A_Results_ALWAR"
)

# Destination folder
destination_folder = Path(
    r"E:\strucutred-hit-web-data"
)

# CSV filename suffix
csv_suffix = "_Passive_Questionwise_Mean_Temperature.csv"


# =====================================================
# 2. CREATE DESTINATION FOLDER IF NOT PRESENT
# =====================================================

destination_folder.mkdir(parents=True, exist_ok=True)


# =====================================================
# 3. IDENTIFY PASSIVE THERMAL VIDEOS
# =====================================================

# Supports both MPG and MP4 formats
video_pattern = re.compile(
    r"^(\d+)_Passive_Thermal.*\.(mpg|mp4)$",
    re.IGNORECASE
)

subject_videos = {}

for video_file in video_source.iterdir():

    if not video_file.is_file():
        continue

    match = video_pattern.match(video_file.name)

    if match:
        subject_id = match.group(1)

        subject_videos.setdefault(subject_id, []).append(video_file)


# =====================================================
# 4. IDENTIFY TEMPERATURE CSV FILES
# =====================================================

subject_csvs = {}

for csv_file in csv_source.glob("*_Passive_Questionwise_Mean_Temperature.csv"):

    subject_id = csv_file.name.replace(csv_suffix, "")

    if subject_id.isdigit():
        subject_csvs[subject_id] = csv_file


# =====================================================
# 5. GET ALL SUBJECT IDS
# =====================================================

# Include subjects found in either source folder
all_subjects = sorted(
    set(subject_videos.keys()) | set(subject_csvs.keys()),
    key=int
)


# =====================================================
# 6. COPY FILES INTO SUBJECT-WISE FOLDERS
# =====================================================

copied_videos = 0
copied_csvs = 0

missing_videos = []
missing_csvs = []

for subject_id in all_subjects:

    print(f"\nProcessing Subject: {subject_id}")

    # Create subject folder
    subject_folder = destination_folder / subject_id
    subject_folder.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------
    # COPY PASSIVE THERMAL VIDEO
    # -------------------------------------------------

    videos = subject_videos.get(subject_id, [])

    if videos:

        for video_file in videos:

            destination_video = subject_folder / video_file.name

            shutil.copy2(video_file, destination_video)

            copied_videos += 1

            print(f"[VIDEO COPIED] {video_file.name}")

    else:

        missing_videos.append(subject_id)
        print(f"[MISSING VIDEO] Subject {subject_id}")


    # -------------------------------------------------
    # COPY PASSIVE TEMPERATURE CSV
    # -------------------------------------------------

    csv_file = subject_csvs.get(subject_id)

    if csv_file:

        destination_csv = subject_folder / csv_file.name

        shutil.copy2(csv_file, destination_csv)

        copied_csvs += 1

        print(f"[CSV COPIED] {csv_file.name}")

    else:

        missing_csvs.append(subject_id)
        print(f"[MISSING CSV] Subject {subject_id}")


# =====================================================
# 7. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 55)
print("             COPYING SUMMARY")
print("=" * 55)

print(f"Total subjects found : {len(all_subjects)}")
print(f"Videos copied        : {copied_videos}")
print(f"CSV files copied     : {copied_csvs}")

print(f"\nSubjects missing videos : {len(missing_videos)}")
if missing_videos:
    print(missing_videos)

print(f"\nSubjects missing CSVs   : {len(missing_csvs)}")
if missing_csvs:
    print(missing_csvs)

print("\nProcess completed!")
print("=" * 55)

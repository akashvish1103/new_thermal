
import shutil
from pathlib import Path

# Source folder
source_folder = Path(
    r"D:\Tihar_thermal_data_Input\Module_A_Results_ALWAR"
)

# Destination folder containing subject-wise folders
destination_folder = Path(
    r"E:\2026_11_04_hti_FOLDER_data"
)

file_suffix = "_Passive_Questionwise_Mean_Temperature"

copied = []
missing = []

for subject_folder in destination_folder.iterdir():

    if not subject_folder.is_dir():
        continue

    subject_id = subject_folder.name

    # Find ONLY the CSV file
    source_file = source_folder / (
        f"{subject_id}{file_suffix}.csv"
    )

    if not source_file.exists():
        missing.append(subject_id)
        print(f"[MISSING] Subject {subject_id}")
        continue

    # Copy CSV into corresponding subject folder
    destination_file = subject_folder / source_file.name

    shutil.copy2(source_file, destination_file)

    copied.append(subject_id)

    print(f"[COPIED] {subject_id} -> {destination_file}")

# Summary
print("\n========== COPYING SUMMARY ==========")
print(f"Successfully copied : {len(copied)}")
print(f"Missing files       : {len(missing)}")

if missing:
    print("Missing subjects:", missing)

print("\nProcess completed!")

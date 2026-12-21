# Moving Markers files(Passive_Markers.csv and HDRS_Markers.csv) from each subject folder into a single destination folder.

import os
import shutil

# ============================================================
# EDIT THESE TWO PATHS
# ============================================================

SOURCE_ROOT = r"E:\Input_NFSU\Controlled_Population_INPUT_NFSU"   # Select Markers file from this root directory

DESTINATION = r"D:\Tihar_thermal_data_Input\ALL_Markers_NFSU"         # Copy all the markers files from above ROOT directory into this destination directory

# ============================================================
# CREATE DESTINATION FOLDER IF IT DOES NOT EXIST
# ============================================================

os.makedirs(DESTINATION, exist_ok=True)


# ============================================================
# PROCESS EACH SUBJECT FOLDER
# ============================================================

for subject_folder in os.listdir(SOURCE_ROOT):

    subject_path = os.path.join(SOURCE_ROOT, subject_folder)

    # Ignore files; process only folders
    if not os.path.isdir(subject_path):
        continue

    # --------------------------------------------------------
    # 1. Passive Profiling
    # --------------------------------------------------------

    passive_folder = os.path.join(
        subject_path,
        "01_Passive_Profiling"
    )

    if os.path.exists(passive_folder):

        for file in os.listdir(passive_folder):

            # Find Passive Markers file
            if "Passive_Markers" in file and file.lower().endswith(
                (".xlsx", ".xls", ".csv")
            ):

                source_file = os.path.join(passive_folder, file)
                destination_file = os.path.join(DESTINATION, file)

                shutil.copy2(source_file, destination_file)

                print(f"Copied Passive Marker: {file}")

    else:
        print(f"Passive folder not found: {subject_folder}")


    # --------------------------------------------------------
    # 2. Psychometric Tests
    # --------------------------------------------------------

    psychometric_folder = os.path.join(
        subject_path,
        "02_Psychometric_Tests"
    )

    if os.path.exists(psychometric_folder):

        for file in os.listdir(psychometric_folder):

            # Find HDRS Markers file
            if "HDRS_Markers" in file and file.lower().endswith(
                (".xlsx", ".xls", ".csv")
            ):

                source_file = os.path.join(psychometric_folder, file)
                destination_file = os.path.join(DESTINATION, file)

                shutil.copy2(source_file, destination_file)

                print(f"Copied HDRS Marker: {file}")

    else:
        print(f"Psychometric folder not found: {subject_folder}")


print("\n======================================")
print("DONE!")
print(f"Files copied to: {DESTINATION}")
print("======================================")
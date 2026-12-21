# LATEST , this code is used to make the csv files at friday"
# Ignore all other code files  -final version TILL shut down.
"""Batch-run Module A on every thermal video with a matching marker CSV.

IMPORTANT:
1. Put this file and passive_hdrs_questionwise_thermal_features_batch_ready.py
   in the SAME working folder as utilities.py and utility_linear_mapping.py.
2. Check VIDEO_DIR, MARKER_DIR, and OUTPUT_DIR below.
3. First run with DRY_RUN = True to verify the video-marker matches.
4. If the list is correct, change DRY_RUN = False and run again.
"""

from pathlib import Path
import csv
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta

import pandas as pd

# ---------------------------------------------------------------------------
# USER SETTINGS: edit these three folders for your machine.
# ---------------------------------------------------------------------------
VIDEO_DIR = Path(r"D:\Tihar_thermal_data_Input\Exported_Thermal_IRSoft_Alwar")
MARKER_DIR = Path(r"D:\Tihar_thermal_data_Input\All_Markers_ALWAR")
OUTPUT_DIR = Path(r"D:\Tihar_thermal_data_Input\HDRS_Module_A_Results_ALWAR")

# Keep this processor in the same folder as this runner and the utility files.
SCRIPT_DIR = Path(__file__).resolve().parent
PROCESSOR_SCRIPT = SCRIPT_DIR / "passive_hdrs_questionwise_thermal_features_batch_ready.py"

# Choose which interrogation type to process:
#   "ALL"     -> process both Passive and HDRS videos
#   "PASSIVE" -> process only Passive videos
#   "HDRS"    -> process only HDRS videos
# MODE_FILTER = "PASSIVE"
MODE_FILTER = "HDRS"

# First run: True only lists the matched pairs and does NOT process videos.
# After checking the list, set to False to begin processing.
# DRY_RUN = True
DRY_RUN = False

# True reuses a frame cache when it exists. In a new OUTPUT_DIR, no cache exists
# and the processor will process the video. Set False to force rebuilding caches.
REUSE_FRAME_CACHE = True

VIDEO_EXTENSIONS = {".mpg", ".mpeg", ".mp4", ".avi", ".wmv", ".mov", ".mkv"}
MARKER_EXTENSIONS = {".csv"}  # The processor expects marker files to be CSVs.

PASSIVE_CATEGORIES = [
    (1, 10, "Demographics"),
    (11, 17, "Family Info"),
    (18, 24, "Financial"),
    (25, 28, "Education"),
    (29, 34, "Misc"),
    (35, 46, "Case Centric"),
    (47, 48, "Anger / Impulsive Decision"),
]

VIDEO_PATTERN = re.compile(r"^(?P<subject>[^_]+)_(?P<mode>PASSIVE|HDRS)(?:_|$)", re.IGNORECASE)


def parse_video_name(path: Path):
    """Return (subject ID, mode) for names like 101_Passive_Thermal_29_38.mpg."""
    match = VIDEO_PATTERN.match(path.stem)
    if not match:
        return None
    subject_id = match.group("subject")
    mode = match.group("mode").upper()
    return subject_id, mode


def locate_marker(subject_id: str, mode: str, marker_files):
    """Find the exact subject/mode marker file, ignoring filename case."""
    expected_stem = f"{subject_id}_{mode}_Markers".casefold()
    candidates = [
        path for path in marker_files
        if path.suffix.casefold() in MARKER_EXTENSIONS
        and path.stem.casefold() == expected_stem
    ]
    if len(candidates) == 1:
        return candidates[0], None
    if not candidates:
        return None, f"No matching marker CSV found for {subject_id} {mode}"
    return None, f"Multiple matching marker CSVs found for {subject_id} {mode}: {candidates}"


def format_duration(seconds):
    """Format seconds as HH:MM:SS (or Dd HH:MM:SS for long runs)."""
    seconds = max(0, int(seconds))
    days, rem = divmod(seconds, 24 * 3600)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days:
        return f"{days}d {hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def estimate_remaining_seconds(total, current_index, current_subject_elapsed, completed_durations):
    """Estimate ETA from completed video durations; use a clearly labelled rough estimate before the first finishes."""
    future_subjects = max(0, total - current_index)

    if completed_durations:
        avg_seconds = sum(completed_durations) / len(completed_durations)
        current_remaining = max(0.0, avg_seconds - current_subject_elapsed)
        eta = current_remaining + future_subjects * avg_seconds
        basis = f"average of {len(completed_durations)} completed video(s)"
        return eta, basis, avg_seconds

    # Before the first video finishes, its current elapsed time is only a rough
    # proxy for a full video duration. The estimate will improve after the first
    # video is complete.
    provisional_per_video = max(1.0, current_subject_elapsed)
    eta = provisional_per_video * (future_subjects + 1)
    basis = "VERY ROUGH: using the current video's elapsed time; improves after the first video"
    return eta, basis, None


def category_for(mode: str, question_number):
    if mode == "HDRS":
        return "HDRS"
    try:
        q_num = int(question_number)
    except (TypeError, ValueError):
        return "Unknown"
    for start, end, label in PASSIVE_CATEGORIES:
        if start <= q_num <= end:
            return label
    return "Unknown"


def build_master_csv(successful_output_csvs, output_dir: Path, mode_filter: str = "ALL"):
    """Combine successful per-subject outputs into one analysis-ready table."""
    dataframes = []
    for csv_path in successful_output_csvs:
        if not csv_path.exists():
            continue
        try:
            df = pd.read_csv(csv_path)
            if df.empty:
                print(f"WARNING: output CSV is empty: {csv_path.name}")
                continue
            if "Mode" not in df.columns:
                mode = "HDRS" if "_hdrs_" in csv_path.name.casefold() else "PASSIVE"
                df["Mode"] = mode
            if "Question_Category" not in df.columns:
                df["Question_Category"] = df.apply(
                    lambda row: category_for(row.get("Mode", "PASSIVE"), row.get("Question_Number")),
                    axis=1,
                )
            dataframes.append(df)
        except Exception as exc:
            print(f"WARNING: unable to read {csv_path.name}: {exc}")

    if not dataframes:
        print("No successful subject CSVs available to combine yet.")
        return None

    master = pd.concat(dataframes, ignore_index=True, sort=False)
    # Put subject/mode/question identifiers and category at the front.
    leading = [
        col for col in
        ["Subject_ID", "Mode", "Question_Category", "Question", "Question_Number",
         "Start_Seconds", "End_Seconds", "Duration_Seconds", "Status"]
        if col in master.columns
    ]
    remaining = [col for col in master.columns if col not in leading]
    master = master[leading + remaining]
    if mode_filter == "ALL":
        master_name = "Module_A_Master_Questionwise_Features.csv"
    else:
        master_name = f"Module_A_Master_Questionwise_Features_{mode_filter}.csv"
    master_path = output_dir / master_name
    master.to_csv(master_path, index=False)
    print(f"\nMASTER CSV saved: {master_path}")
    print(f"Master dataset rows: {len(master):,}")
    if "Subject_ID" in master.columns:
        print(f"Distinct subjects: {master['Subject_ID'].nunique():,}")
    if "Mode" in master.columns:
        print("Rows by mode:")
        print(master["Mode"].value_counts(dropna=False).to_string())
    return master_path


def main():
    global MODE_FILTER
    MODE_FILTER = str(MODE_FILTER).strip().upper()
    if MODE_FILTER not in {"ALL", "PASSIVE", "HDRS"}:
        raise ValueError('MODE_FILTER must be "ALL", "PASSIVE", or "HDRS".')

    print("=" * 78)
    print("BATCH PROCESSOR — MODULE A: QUESTION-WISE THERMAL FEATURES")
    print(f"Selected mode: {MODE_FILTER}")
    print("=" * 78)

    for folder, label in ((VIDEO_DIR, "video"), (MARKER_DIR, "marker")):
        if not folder.is_dir():
            raise FileNotFoundError(f"{label.title()} folder does not exist: {folder}\nEdit the folder path near the top of this script.")
    if not PROCESSOR_SCRIPT.is_file():
        raise FileNotFoundError(
            f"Processor script not found: {PROCESSOR_SCRIPT}\n"
            "Place passive_hdrs_questionwise_thermal_features_batch_ready.py beside this batch runner."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    video_files = sorted(
        p for p in VIDEO_DIR.iterdir()
        if p.is_file() and p.suffix.casefold() in VIDEO_EXTENSIONS
    )
    marker_files = sorted(
        p for p in MARKER_DIR.iterdir()
        if p.is_file() and p.suffix.casefold() in MARKER_EXTENSIONS
    )

    if not video_files:
        raise RuntimeError(f"No supported video files found in {VIDEO_DIR}")

    pairs = []
    unmatched_videos = []
    unrecognized_videos = []
    for video_path in video_files:
        parsed = parse_video_name(video_path)
        if parsed is None:
            unrecognized_videos.append(video_path.name)
            continue
        subject_id, mode = parsed
        marker_path, error = locate_marker(subject_id, mode, marker_files)
        if error:
            unmatched_videos.append((video_path.name, error))
            continue
        pairs.append((subject_id, mode, video_path, marker_path))

    # Filter matched pairs according to the selected mode.
    if MODE_FILTER != "ALL":
        pairs = [pair for pair in pairs if pair[1] == MODE_FILTER]

    print(f"Video files found: {len(video_files)}")
    print(f"Marker CSV files found: {len(marker_files)}")
    print(f"Matched video/marker pairs: {len(pairs)}")
    print(f"Unmatched videos: {len(unmatched_videos)}")
    if unrecognized_videos:
        print(f"Video names not recognized ({len(unrecognized_videos)}):")
        for name in unrecognized_videos:
            print(f"  - {name}")
    if unmatched_videos:
        print("Videos skipped because there is no unique matching marker:")
        for video_name, reason in unmatched_videos:
            print(f"  - {video_name}: {reason}")

    if not pairs:
        raise RuntimeError("No matching video/marker pairs were found. Check extensions and filenames.")

    print("\nMatched pairs:")
    for index, (subject_id, mode, video_path, marker_path) in enumerate(pairs, start=1):
        print(f"{index:>4}. Subject {subject_id:>6} | {mode:<7} | {video_path.name} <-> {marker_path.name}")

    if DRY_RUN:
        print("\nDRY RUN ONLY — no videos were processed.")
        print("If the list above is correct, set DRY_RUN = False and run this script again.")
        return

    success_csvs = []
    run_log = []
    completed_durations = []
    total = len(pairs)
    batch_start = time.monotonic()

    for index, (subject_id, mode, video_path, marker_path) in enumerate(pairs, start=1):
        expected_csv = OUTPUT_DIR / f"{subject_id}_{mode.title()}_Questionwise_Mean_Temperature.csv"
        subject_start = time.monotonic()
        print("\n" + "#" * 78)
        print(f"PROCESSING {index}/{total}: subject {subject_id} | {mode}")
        print(f"Video : {video_path}")
        print(f"Marker: {marker_path}")
        print(f"Batch elapsed so far: {format_duration(subject_start - batch_start)}")
        print("Progress/ETA updates will appear about every 30 seconds while this video runs.")
        print("#" * 78, flush=True)

        env = os.environ.copy()
        env.update({
            "THERMAL_MODE": mode,
            "THERMAL_VIDEO_PATH": str(video_path),
            "THERMAL_MARKER_CSV": str(marker_path),
            "THERMAL_SAVE_DIR": str(OUTPUT_DIR),
            "THERMAL_REUSE_FRAME_CACHE": "true" if REUSE_FRAME_CACHE else "false",
            "THERMAL_SHOW_PREVIEW": "false",
            "THERMAL_SHOW_GRAPH": "false",
        })

        return_code = "exception"
        try:
            # Popen lets the parent runner print wall-clock progress/ETA while
            # the processor runs. Child output still appears in this terminal.
            process = subprocess.Popen(
                [sys.executable, str(PROCESSOR_SCRIPT)],
                cwd=str(SCRIPT_DIR),
                env=env,
            )
            next_progress_at = 30.0
            while process.poll() is None:
                time.sleep(2)
                now = time.monotonic()
                subject_elapsed = now - subject_start
                if subject_elapsed >= next_progress_at:
                    batch_elapsed = now - batch_start
                    eta_seconds, eta_basis, avg_seconds = estimate_remaining_seconds(
                        total, index, subject_elapsed, completed_durations
                    )
                    estimated_finish = datetime.now() + timedelta(seconds=eta_seconds)
                    avg_text = (
                        format_duration(avg_seconds)
                        if avg_seconds is not None else "not established yet"
                    )
                    print(
                        f"\n[PROGRESS] Batch elapsed: {format_duration(batch_elapsed)} | "
                        f"Completed: {index - 1}/{total} | "
                        f"Current video: {format_duration(subject_elapsed)} | "
                        f"Average/video: {avg_text} | "
                        f"Estimated remaining: about {format_duration(eta_seconds)} | "
                        f"Estimated finish: {estimated_finish.strftime('%Y-%m-%d %H:%M:%S')}\n"
                        f"           ETA basis: {eta_basis}",
                        flush=True,
                    )
                    next_progress_at += 30.0

            return_code = process.returncode
            subject_elapsed = time.monotonic() - subject_start
            completed_durations.append(subject_elapsed)
            success = return_code == 0 and expected_csv.exists()
            message = "SUCCESS" if success else f"FAILED (exit code {return_code})"
            print(f"\nResult: {message}")
            print(f"Video processing time: {format_duration(subject_elapsed)}")

            completed_count = index
            batch_elapsed = time.monotonic() - batch_start
            remaining_count = total - completed_count
            average_seconds = sum(completed_durations) / len(completed_durations)
            eta_seconds = average_seconds * remaining_count
            estimated_finish = datetime.now() + timedelta(seconds=eta_seconds)
            print(
                f"[BATCH STATUS] Completed {completed_count}/{total} | "
                f"Batch elapsed: {format_duration(batch_elapsed)} | "
                f"Average/video: {format_duration(average_seconds)} | "
                f"Estimated remaining: about {format_duration(eta_seconds)} | "
                f"Estimated finish: {estimated_finish.strftime('%Y-%m-%d %H:%M:%S')}",
                flush=True,
            )

            run_log.append([
                subject_id, mode, str(video_path), str(marker_path), message,
                return_code, round(subject_elapsed, 2), round(batch_elapsed, 2),
            ])
            if success:
                success_csvs.append(expected_csv)
        except Exception as exc:
            subject_elapsed = time.monotonic() - subject_start
            completed_durations.append(subject_elapsed)
            message = f"FAILED ({exc})"
            print(message)
            batch_elapsed = time.monotonic() - batch_start
            run_log.append([
                subject_id, mode, str(video_path), str(marker_path), message,
                "exception", round(subject_elapsed, 2), round(batch_elapsed, 2),
            ])

    if MODE_FILTER == "ALL":
        log_name = "Module_A_Batch_Run_Log.csv"
    else:
        log_name = f"Module_A_Batch_Run_Log_{MODE_FILTER}.csv"
    log_path = OUTPUT_DIR / log_name
    with log_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Subject_ID", "Mode", "Video_Path", "Marker_Path", "Result",
            "Return_Code", "Subject_Duration_Seconds", "Batch_Elapsed_Seconds",
        ])
        writer.writerows(run_log)
    print(f"\nBatch run log saved: {log_path}")

    build_master_csv(success_csvs, OUTPUT_DIR, MODE_FILTER)

    successes = sum(1 for row in run_log if row[4] == "SUCCESS")
    failures = len(run_log) - successes
    total_elapsed = time.monotonic() - batch_start
    average_elapsed = (
        sum(completed_durations) / len(completed_durations)
        if completed_durations else 0.0
    )
    print("\n" + "=" * 78)
    print(f"BATCH COMPLETE: {successes} successful, {failures} failed")
    print(f"Total batch runtime: {format_duration(total_elapsed)}")
    if completed_durations:
        print(f"Average time per attempted video: {format_duration(average_elapsed)}")
    print(f"All outputs are in: {OUTPUT_DIR}")
    print("=" * 78)


if __name__ == "__main__":
    main()

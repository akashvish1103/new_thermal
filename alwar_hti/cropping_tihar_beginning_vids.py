#!/usr/bin/env python3
"""Crop thermal videos according to tihar_crop_thermal_timings.xlsx.

- Match Excel rows by (ID, Test name: Passive/HDRS) against source filenames such as
  2_Passive_Thermal_30_38.mpg and 2_HDRS_Thermal_28_40.mpg.
- Remove the requested number of seconds from the beginning.
- Save to a different folder, preserving each original filename and extension.
- Print Excel matches, unmatched Excel entries, and source videos not listed in Excel.
- Write a CSV processing report to the destination folder.

Accurate trimming re-encodes the video in the same MPEG-1/MPEG-2 codec when supported.
Re-encoding is not bit-identical to the source and can slightly alter pixel values.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

# ============================================================================
# USER SETTINGS — EDIT THESE PATHS IF NEEDED
# ============================================================================

EXCEL_PATH = Path(r"C:\Users\Akash Vishwakarma\Downloads\tihar_crop_thermal_timings.xlsx")
VIDEO_DIR = Path(r"D:\Tihar_thermal_data_Input\Exported_Thermal_IRSoft_Tihar")
OUTPUT_DIR = Path(r"D:\Tihar_thermal_data_Input\Exported_Thermal_IRSoft_Tihar_Cropped")

# False: match files, print the report, and crop matched videos.
# True: only show matches; do not crop any videos.
DRY_RUN = False

# False: never overwrite an existing output; mark it SKIPPED_EXISTS.
# True: replace previously cropped output files.
OVERWRITE_OUTPUTS = False

# Extensions to check in the source folder. Outputs keep the source extension.
VIDEO_EXTENSIONS = {".mpg", ".mpeg", ".mp4", ".avi", ".mkv", ".mov", ".wmv"}

REPORT_NAME = "thermal_video_crop_match_and_processing_report.csv"

# ============================================================================
# HELPERS
# ============================================================================


def norm_mode(value: Any) -> str | None:
    text = str(value).strip().upper()
    if text in {"PASSIVE", "HDRS"}:
        return text
    return None


def norm_id(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    # Excel numeric cells can arrive as 2.0.
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    match = re.fullmatch(r"0*(\d+)", text)
    return str(int(match.group(1))) if match else text or None


def video_identity(path: Path) -> tuple[str, str] | None:
    """Get (subject ID, mode) from names like 2_Passive_Thermal_30_38.mpg."""
    match = re.match(r"^\s*(\d+)[_-](PASSIVE|HDRS)(?:[_-]|$)", path.stem, re.IGNORECASE)
    if not match:
        return None
    return str(int(match.group(1))), match.group(2).upper()


def find_column(columns, expected: str) -> str:
    """Find a column by a normalized, case-insensitive exact/prefix name."""
    items = [(str(c).strip(), str(c).strip().lower()) for c in columns]
    for original, lower in items:
        if lower == expected:
            return original
    for original, lower in items:
        if lower.startswith(expected):
            return original
    raise ValueError(
        f"Could not find Excel column '{expected}'. Columns found: {list(columns)}"
    )


def run_json_command(command: list[str]) -> dict:
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout or "Command failed").strip())
    return json.loads(result.stdout)


def probe_video(path: Path) -> dict:
    data = run_json_command([
        "ffprobe", "-v", "error",
        "-show_entries", "stream=index,codec_type,codec_name,pix_fmt,width,height,r_frame_rate,avg_frame_rate,duration",
        "-show_entries", "format=duration,format_name",
        "-of", "json", str(path),
    ])
    streams = data.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not video_stream:
        raise RuntimeError("ffprobe found no video stream")

    duration = None
    for candidate in (data.get("format", {}).get("duration"), video_stream.get("duration")):
        try:
            candidate_f = float(candidate)
            if candidate_f > 0:
                duration = candidate_f
                break
        except (TypeError, ValueError):
            continue

    return {
        "codec": str(video_stream.get("codec_name", "")).lower(),
        "pix_fmt": video_stream.get("pix_fmt"),
        "width": video_stream.get("width"),
        "height": video_stream.get("height"),
        "r_frame_rate": video_stream.get("r_frame_rate"),
        "avg_frame_rate": video_stream.get("avg_frame_rate"),
        "duration": duration,
        "format_name": data.get("format", {}).get("format_name", ""),
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
    }


def build_ffmpeg_command(source: Path, target_tmp: Path, crop_sec: float, probe: dict) -> list[str]:
    codec = probe["codec"]
    if codec == "mpeg2video":
        video_encoder_args = ["-c:v", "mpeg2video", "-q:v", "1"]
        # Retain the source pixel format if it is commonly supported by MPEG-2.
        if probe.get("pix_fmt") in {"yuv420p", "yuv422p", "yuv444p"}:
            video_encoder_args += ["-pix_fmt", probe["pix_fmt"]]
    elif codec == "mpeg1video":
        video_encoder_args = ["-c:v", "mpeg1video", "-q:v", "1"]
        if probe.get("pix_fmt") == "yuv420p":
            video_encoder_args += ["-pix_fmt", "yuv420p"]
    else:
        raise RuntimeError(
            f"Input video codec is '{codec}', not MPEG-1/MPEG-2. To avoid silently changing "
            "the video codec, this script skips it. Inspect this video before choosing a codec."
        )

    command = [
        "ffmpeg", "-hide_banner", "-y", "-v", "warning",
        "-i", str(source),
        # Output-side seek: with encoding, FFmpeg decodes/discards frames up to crop_sec.
        "-ss", f"{crop_sec:.6f}",
        "-map", "0:v:0",
    ]
    if probe["has_audio"]:
        command += ["-map", "0:a?", "-c:a", "copy"]
    command += video_encoder_args
    command += [
        "-fps_mode", "passthrough",
        "-map_metadata", "0",
        "-avoid_negative_ts", "make_zero",
        str(target_tmp),
    ]
    return command


def write_report(report_path: Path, rows: list[dict]) -> None:
    columns = [
        "status", "subject_id", "mode", "crop_seconds", "source_file", "output_file",
        "source_duration_seconds", "video_codec", "message",
    ]
    with report_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    print("=" * 78)
    print("THERMAL VIDEO CROPPING — EXCEL MATCH + PROCESSING")
    print("=" * 78)
    print(f"Excel:       {EXCEL_PATH}")
    print(f"Source:      {VIDEO_DIR}")
    print(f"Destination: {OUTPUT_DIR}")
    print(f"Dry run:     {DRY_RUN}")
    print()

    for path_label, path in (("Excel file", EXCEL_PATH), ("Video folder", VIDEO_DIR)):
        if not path.exists():
            print(f"ERROR: {path_label} not found: {path}")
            return 2

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        print("ERROR: ffmpeg and/or ffprobe not found on PATH.")
        print("Install FFmpeg and ensure both ffmpeg.exe and ffprobe.exe are in PATH.")
        return 2

    try:
        df = pd.read_excel(EXCEL_PATH)
        id_col = find_column(df.columns, "id")
        mode_col = find_column(df.columns, "test name")
        crop_col = find_column(df.columns, "crop time")
    except Exception as exc:
        print(f"ERROR reading Excel workbook: {exc}")
        print("If pandas/openpyxl is missing, install with: pip install pandas openpyxl")
        return 2

    instructions: dict[tuple[str, str], dict] = {}
    duplicate_conflicts: set[tuple[str, str]] = set()
    report: list[dict] = []

    for excel_row, row in enumerate(df.to_dict(orient="records"), start=2):
        sid = norm_id(row.get(id_col))
        mode = norm_mode(row.get(mode_col))
        try:
            crop_sec = float(row.get(crop_col))
        except (TypeError, ValueError):
            crop_sec = float("nan")
        if sid is None or mode is None or not pd.notna(crop_sec) or crop_sec < 0:
            print(f"[INVALID EXCEL ROW {excel_row}] ID={row.get(id_col)!r}, mode={row.get(mode_col)!r}, crop={row.get(crop_col)!r}")
            report.append({
                "status": "INVALID_EXCEL_ROW", "subject_id": sid or "", "mode": mode or "",
                "crop_seconds": row.get(crop_col), "source_file": "", "output_file": "",
                "message": f"Invalid ID, mode, or crop time in Excel row {excel_row}",
            })
            continue
        key = (sid, mode)
        if key in instructions:
            old = instructions[key]
            if abs(old["crop_seconds"] - crop_sec) > 1e-9:
                duplicate_conflicts.add(key)
                print(f"[DUPLICATE CONFLICT] Excel rows have different crop times for ID={sid} {mode}; this entry will NOT be cropped.")
            continue
        instructions[key] = {"subject_id": sid, "mode": mode, "crop_seconds": crop_sec, "excel_row": excel_row}

    source_videos = sorted(
        [p for p in VIDEO_DIR.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS],
        key=lambda p: p.name.lower(),
    )
    video_index: dict[tuple[str, str], list[Path]] = {}
    unparsed_videos: list[Path] = []
    for video in source_videos:
        identity = video_identity(video)
        if identity is None:
            unparsed_videos.append(video)
            continue
        video_index.setdefault(identity, []).append(video)

    print("MATCH CHECK")
    print("-" * 78)
    matched: list[tuple[dict, Path]] = []
    listed_keys = set(instructions)
    for key, instruction in instructions.items():
        sid, mode = key
        if key in duplicate_conflicts:
            report.append({
                "status": "DUPLICATE_CONFLICT", "subject_id": sid, "mode": mode,
                "crop_seconds": instruction["crop_seconds"], "message": "Conflicting crop times in Excel; not processed",
            })
            continue
        candidates = video_index.get(key, [])
        if len(candidates) == 0:
            print(f"[NOT MATCHED] Excel ID={sid}, {mode}, crop={instruction['crop_seconds']:g}s -> no source video found")
            report.append({
                "status": "NO_SOURCE_VIDEO", "subject_id": sid, "mode": mode,
                "crop_seconds": instruction["crop_seconds"], "message": "Excel row has no matching video in source folder",
            })
        elif len(candidates) > 1:
            names = "; ".join(p.name for p in candidates)
            print(f"[AMBIGUOUS] Excel ID={sid}, {mode} -> {names}; not processed")
            report.append({
                "status": "AMBIGUOUS_MATCH", "subject_id": sid, "mode": mode,
                "crop_seconds": instruction["crop_seconds"], "message": f"Multiple source videos match: {names}",
            })
        else:
            source = candidates[0]
            print(f"[MATCHED]    ID={sid}, {mode}, crop={instruction['crop_seconds']:g}s -> {source.name}")
            matched.append((instruction, source))

    print("\nSOURCE VIDEOS NOT LISTED IN EXCEL")
    print("-" * 78)
    extra_count = 0
    for video in source_videos:
        identity = video_identity(video)
        if identity is None or identity not in listed_keys:
            print(f"[NOT IN EXCEL] {video.name}")
            extra_count += 1
            report.append({
                "status": "VIDEO_NOT_IN_EXCEL", "subject_id": identity[0] if identity else "",
                "mode": identity[1] if identity else "", "source_file": video.name,
                "message": "Source video has no corresponding valid ID/mode row in Excel",
            })
    if extra_count == 0:
        print("None")
    if unparsed_videos:
        print("\n[INFO] These files have video extensions but do not follow the expected ID_Mode_filename pattern:")
        for p in unparsed_videos:
            print(f"        {p.name}")

    print("\n" + "=" * 78)
    print(f"Excel entries read: {len(instructions)}")
    print(f"Unique source video files found: {len(source_videos)}")
    print(f"Unique unambiguous matches: {len(matched)}")
    print(f"Ambiguous/invalid/unmatched entries are shown above.")
    print("=" * 78)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if DRY_RUN:
        for instruction, source in matched:
            report.append({
                "status": "MATCHED_DRY_RUN", "subject_id": instruction["subject_id"],
                "mode": instruction["mode"], "crop_seconds": instruction["crop_seconds"],
                "source_file": source.name, "output_file": source.name,
                "message": "Match verified; DRY_RUN=True so no video was cropped",
            })
        report_path = OUTPUT_DIR / REPORT_NAME
        write_report(report_path, report)
        print(f"DRY RUN: no videos were cropped. Match report saved to: {report_path}")
        return 0

    if not matched:
        report_path = OUTPUT_DIR / REPORT_NAME
        write_report(report_path, report)
        print(f"No videos to crop. Report saved to: {report_path}")
        return 1

    started_batch = time.time()
    attempted = 0
    successes = 0
    for index, (instruction, source) in enumerate(matched, start=1):
        sid = instruction["subject_id"]
        mode = instruction["mode"]
        crop_sec = float(instruction["crop_seconds"])
        output = OUTPUT_DIR / source.name
        attempted += 1
        print("\n" + "-" * 78)
        print(f"[{index}/{len(matched)}] Processing {source.name}")
        print(f"Crop start: {crop_sec:g} seconds")
        print(f"Output:     {output}")

        base_row = {
            "subject_id": sid, "mode": mode, "crop_seconds": crop_sec,
            "source_file": source.name, "output_file": output.name,
        }
        temp_output = OUTPUT_DIR / f"{source.stem}.__cropping_tmp__{source.suffix}"
        try:
            if output.exists() and not OVERWRITE_OUTPUTS:
                print("[SKIPPED] Output already exists. Set OVERWRITE_OUTPUTS=True to replace it.")
                report.append({**base_row, "status": "SKIPPED_EXISTS", "message": "Output already exists; not overwritten"})
                continue

            if output.exists() and OVERWRITE_OUTPUTS:
                output.unlink()
            if temp_output.exists():
                temp_output.unlink()

            probe = probe_video(source)
            duration = probe["duration"]
            if duration is not None and crop_sec >= duration:
                raise RuntimeError(f"Crop time ({crop_sec:g}s) is not less than video duration ({duration:.3f}s)")
            if crop_sec == 0:
                shutil.copy2(source, temp_output)
            else:
                command = build_ffmpeg_command(source, temp_output, crop_sec, probe)
                result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
                if result.returncode != 0:
                    raise RuntimeError((result.stderr or result.stdout or "FFmpeg failed").strip()[-3000:])
                if not temp_output.exists() or temp_output.stat().st_size == 0:
                    raise RuntimeError("FFmpeg did not create a valid output file")

            # Confirm the output remains probeable before finalizing the file.
            output_probe = probe_video(temp_output)
            if output_probe["codec"] != probe["codec"]:
                raise RuntimeError(
                    f"Output codec {output_probe['codec']} differs from source codec {probe['codec']}"
                )
            temp_output.replace(output)
            successes += 1
            print(f"[SUCCESS] Saved: {output.name}")
            if duration is not None:
                print(f"Source duration: {duration:.2f}s; requested start cut: {crop_sec:.2f}s")
            print(f"Codec retained: {probe['codec']}; container extension retained: {source.suffix}")
            report.append({
                **base_row, "status": "CROPPED", "source_duration_seconds": duration,
                "video_codec": probe["codec"],
                "message": "Cropped and saved with original filename/extension; video re-encoded using same codec",
            })

        except Exception as exc:
            try:
                if temp_output.exists():
                    temp_output.unlink()
            except OSError:
                pass
            print(f"[FAILED] {source.name}: {exc}")
            report.append({**base_row, "status": "FAILED", "message": str(exc)})

        elapsed = time.time() - started_batch
        done = index
        avg = elapsed / done if done else 0
        remaining = avg * (len(matched) - done)
        print(f"Batch progress: {done}/{len(matched)} | elapsed {elapsed/60:.1f} min | rough remaining {remaining/60:.1f} min")

    report_path = OUTPUT_DIR / REPORT_NAME
    write_report(report_path, report)
    elapsed = time.time() - started_batch
    print("\n" + "=" * 78)
    print("BATCH FINISHED")
    print(f"Matched videos attempted: {attempted}")
    print(f"Cropped successfully:     {successes}")
    print(f"Total elapsed:            {elapsed/60:.1f} minutes")
    print(f"Output folder:            {OUTPUT_DIR}")
    print(f"Match/processing report:  {report_path}")
    print("=" * 78)
    print("NOTE: Accurate trimming re-encodes the MPEG video in the same codec. Pixel values may change slightly due to lossy compression.")
    return 0 if successes == len([1 for _, _ in matched]) else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted by user. Any completed outputs remain saved.")
        raise SystemExit(130)

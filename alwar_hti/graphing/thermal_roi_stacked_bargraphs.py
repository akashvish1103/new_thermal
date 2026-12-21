"""Generate one stacked 4-panel temperature-change bar graph per subject.

This layout is intended to match the provided reference graph:
  - One image per subject/recording
  - Four vertically stacked panels: Forehead, Nose tip, Right cheek, Left cheek
  - Green bars for positive Delta T; light-red bars for negative Delta T
  - Grey markers for exact-zero Delta T; missing values stay unplotted
  - Passive question-category labels and dashed boundaries
  - Yellow shading for questions whose Status is LOW DATA or SKIPPED
  - Output folder is supplied interactively; input folder is searched recursively

Input example:
  104_Passive_Questionwise_Mean_Temperature.csv

Requirements:
  py -m pip install pandas numpy matplotlib
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

# ------------------------------ Visual style -------------------------------
POSITIVE_COLOR = "#2CA25F"    # green
NEGATIVE_COLOR = "#F4A6A6"    # light red
ZERO_COLOR = "#A6A6A6"        # grey marker for exact zero
LOW_DATA_COLOR = "#FFD98A"    # yellow shading for low-data/skipped questions
CATEGORY_LINE_COLOR = "#3298DB"
BASELINE_COLOR = "#666666"
GRID_COLOR = "#B0B0B0"

ROI_CONFIG = [
    ("Forehead", "Forehead_DeltaT_C"),
    ("Nose tip", "Nose_Tip_DeltaT_C"),
    ("Right cheek", "Right_Cheek_DeltaT_C"),
    ("Left cheek", "Left_Cheek_DeltaT_C"),
]

# Passive category ranges used in the existing Module A processor.
PASSIVE_CATEGORIES = [
    (1, 10, "Demographics"),
    (11, 17, "Family Info"),
    (18, 24, "Financial"),
    (25, 28, "Education"),
    (29, 34, "Misc"),
    (35, 46, "Case Centric"),
    (47, 48, "Anger / Impulsive Decision"),
]

REQUIRED_COLUMNS = [column for _, column in ROI_CONFIG]
INPUT_SUFFIX = "_questionwise_mean_temperature.csv"


def ask_for_folder(prompt: str) -> Path:
    raw = input(prompt).strip().strip('"').strip("'").strip()
    if not raw:
        raise ValueError("No folder path was entered.")
    return Path(raw).expanduser()


def tidy_id(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


def first_value(df: pd.DataFrame, column: str) -> str:
    if column not in df.columns:
        return ""
    for value in df[column].dropna().tolist():
        text = tidy_id(value)
        if text:
            return text
    return ""


def infer_subject_mode(csv_path: Path, df: pd.DataFrame) -> tuple[str, str]:
    subject = first_value(df, "Subject_ID")
    mode = first_value(df, "Mode").upper()
    stem = csv_path.stem
    match = re.search(r"(?:^|_)(PASSIVE|HDRS)(?:_|$)", stem, flags=re.IGNORECASE)
    if not mode and match:
        mode = match.group(1).upper()
    if not subject:
        subject = stem[:match.start()].rstrip("_") if match else stem.split("_", 1)[0]
    return subject or "UnknownSubject", mode or "UNKNOWN"


def get_question_numbers(df: pd.DataFrame) -> pd.Series:
    if "Question_Number" in df.columns:
        q = pd.to_numeric(df["Question_Number"], errors="coerce")
    else:
        q = pd.Series(np.nan, index=df.index, dtype=float)
    if "Question" in df.columns:
        missing = q.isna()
        extracted = df.loc[missing, "Question"].astype(str).str.extract(r"(\d+)", expand=False)
        q.loc[missing] = pd.to_numeric(extracted, errors="coerce")
    return q


def find_input_files(input_dir: Path, output_dir: Path) -> list[Path]:
    found: list[Path] = []
    output_resolved = output_dir.resolve()
    for path in input_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() != ".csv":
            continue
        if not path.name.lower().endswith(INPUT_SUFFIX):
            continue
        try:
            resolved = path.resolve()
            if resolved == output_resolved or output_resolved in resolved.parents:
                continue
        except OSError:
            pass
        found.append(path)
    return sorted(found, key=lambda p: str(p).casefold())


def add_category_labels_and_boundaries(ax: plt.Axes, qnums: list[int], mode: str, show_labels: bool) -> None:
    if mode != "PASSIVE" or not qnums:
        return
    q_min, q_max = min(qnums), max(qnums)
    present = set(qnums)

    # Place each category heading only above the top panel to avoid clutter.
    if show_labels:
        for start, end, label in PASSIVE_CATEGORIES:
            visible_start = max(start, q_min)
            visible_end = min(end, q_max)
            if visible_start > visible_end:
                continue
            center = (visible_start + visible_end) / 2.0
            ax.text(
                center, 1.055, label,
                transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=9, fontweight="bold",
                clip_on=False,
            )

    # Show a category boundary only if at least one question exists on each side.
    for _, end, _ in PASSIVE_CATEGORIES[:-1]:
        if any(q <= end for q in present) and any(q > end for q in present):
            ax.axvline(end + 0.5, color=CATEGORY_LINE_COLOR, linestyle="--",
                       linewidth=1.4, alpha=0.9, zorder=1)


def graph_for_csv(df: pd.DataFrame, csv_path: Path, output_dir: Path,
                  reserved_output_names: set[str]) -> tuple[Path, dict[str, Any]]:
    subject, mode = infer_subject_mode(csv_path, df)
    work = df.copy()
    work["_Q"] = get_question_numbers(work)
    work = work.dropna(subset=["_Q"]).copy()
    if work.empty:
        raise ValueError("No valid question numbers in Question_Number or Question columns.")
    work["_Q"] = pd.to_numeric(work["_Q"], errors="coerce").astype(int)
    if work["_Q"].duplicated().any():
        duplicates = sorted(work.loc[work["_Q"].duplicated(keep=False), "_Q"].unique().tolist())
        raise ValueError(f"Duplicate question numbers found: {duplicates}.")
    work = work.sort_values("_Q").reset_index(drop=True)
    qnums = work["_Q"].astype(int).tolist()

    for col in REQUIRED_COLUMNS:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    if "Status" in work.columns:
        status = work["Status"].fillna("").astype(str)
        flagged = status.str.contains(r"LOW\s*DATA|SKIPPED", case=False, regex=True)
        low_questions = set(work.loc[flagged, "_Q"].astype(int).tolist())
    else:
        low_questions = set()

    base_name = f"{subject}_{mode.title()}_Questionwise_Temperature_Change_Bar.png"
    if base_name in reserved_output_names:
        # Distinguish repeated subject/mode filenames from different subfolders.
        parent_part = re.sub(r"[^A-Za-z0-9_-]+", "_", csv_path.parent.name).strip("_") or "folder"
        base_name = f"{subject}_{mode.title()}_{parent_part}_Questionwise_Temperature_Change_Bar.png"
        counter = 2
        while base_name in reserved_output_names:
            base_name = f"{subject}_{mode.title()}_{parent_part}_{counter}_Questionwise_Temperature_Change_Bar.png"
            counter += 1
    reserved_output_names.add(base_name)
    output_path = output_dir / base_name

    # Four vertically stacked panels, matching the user's reference layout.
    fig, axes = plt.subplots(
        nrows=4, ncols=1, figsize=(16, 9.2), sharex=True,
        gridspec_kw={"height_ratios": [1, 1, 1, 1]},
    )
    x = np.asarray(qnums, dtype=float)

    for index, ((label, column), ax) in enumerate(zip(ROI_CONFIG, axes)):
        values = work[column].to_numpy(dtype=float)

        # Shade low-data / skipped question intervals behind the bars.
        for q in low_questions:
            ax.axvspan(q - 0.5, q + 0.5, color=LOW_DATA_COLOR, alpha=0.42, zorder=0)

        for q, value in zip(x, values):
            if not np.isfinite(value):
                # Missing values stay missing (no bar is drawn).
                continue
            if value > 0:
                color = POSITIVE_COLOR
            elif value < 0:
                color = NEGATIVE_COLOR
            else:
                # A small neutral marker makes exact zero visible without implying a rise/fall.
                ax.scatter([q], [0], color=ZERO_COLOR, marker="s", s=12, zorder=4)
                continue
            ax.bar(q, value, width=0.62, color=color, edgecolor="none", linewidth=0, zorder=3)

        ax.axhline(0, color=BASELINE_COLOR, linewidth=0.8, zorder=2)
        ax.grid(axis="y", color=GRID_COLOR, alpha=0.28, linewidth=0.7, zorder=0)
        ax.set_ylabel(f"{label}\nΔT (°C)", fontsize=9, labelpad=6)
        ax.tick_params(axis="y", labelsize=8)
        ax.tick_params(axis="x", labelsize=7, length=2)
        add_category_labels_and_boundaries(ax, qnums, mode, show_labels=(index == 0))

        # A little headroom for category labels on first panel.
        if index == 0 and mode == "PASSIVE":
            ax.margins(y=0.18)

    axes[-1].set_xlim(min(qnums) - 0.5, max(qnums) + 0.5)
    axes[-1].set_xticks(qnums)
    axes[-1].set_xticklabels([f"Q{q:02d}" for q in qnums], rotation=90, fontsize=7)
    axes[-1].set_xlabel("Question", fontsize=10)

    fig.suptitle(
        f"Subject {subject} — {mode.title()} interrogation: within-question ROI temperature change",
        fontsize=13, fontweight="bold", y=0.985,
    )

    legend_handles = [
        Patch(facecolor=POSITIVE_COLOR, edgecolor="none", label="Positive ΔT (temperature rose)"),
        Patch(facecolor=NEGATIVE_COLOR, edgecolor="none", label="Negative ΔT (temperature fell)"),
        Patch(facecolor=ZERO_COLOR, edgecolor="none", label="Zero / missing ΔT"),
        Patch(facecolor=LOW_DATA_COLOR, edgecolor="#C99B38", alpha=0.7, label="Question flagged LOW DATA / SKIPPED"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4,
               frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.015))
    fig.text(
        0.995, 0.055,
        "ΔT = mean of final window − mean of initial window. Positive/negative indicates direction, not deception.",
        ha="right", va="center", fontsize=7, color="#666666",
    )
    fig.subplots_adjust(left=0.075, right=0.99, top=0.91, bottom=0.16, hspace=0.25)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return output_path, {
        "Input_File": str(csv_path),
        "Subject_ID": subject,
        "Mode": mode,
        "Question_Count": len(qnums),
        "Min_Question": min(qnums),
        "Max_Question": max(qnums),
        "Low_Data_or_Skipped_Questions": ";".join(f"Q{q:02d}" for q in sorted(low_questions)),
        "Output_Graph": str(output_path),
        "Result": "SUCCESS",
        "Message": "",
    }


def main() -> int:
    print("=" * 78)
    print("THERMAL INTERROGATION: STACKED FOUR-ROI BAR GRAPHS")
    print("Each subject graph has 4 vertical panels: Forehead, Nose tip, Right cheek, Left cheek")
    print("Green = positive ΔT; light red = negative ΔT; yellow = LOW DATA / SKIPPED")
    print("Only *_Questionwise_Mean_Temperature.csv files are processed; frame caches are ignored.")
    print("=" * 78)

    try:
        input_dir = ask_for_folder("Enter INPUT folder containing the question-wise CSV files: ")
        output_dir = ask_for_folder("Enter DESTINATION folder for the graphs: ")
    except (ValueError, EOFError) as exc:
        print(f"ERROR: {exc}")
        return 2

    if not input_dir.is_dir():
        print(f"ERROR: Input folder does not exist: {input_dir}")
        return 2
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"ERROR: Cannot create/access destination folder: {exc}")
        return 2

    files = find_input_files(input_dir, output_dir)
    if not files:
        print("No matching question-wise CSV files were found.")
        print(f"Expected filename suffix: {INPUT_SUFFIX}")
        return 1

    print(f"Input folder: {input_dir}")
    print(f"Destination folder: {output_dir}")
    print(f"Question-wise CSV files found: {len(files)}\n")

    log_rows: list[dict[str, Any]] = []
    reserved_names: set[str] = set()
    successes = 0
    for i, csv_path in enumerate(files, start=1):
        print(f"[{i}/{len(files)}] {csv_path.name}")
        try:
            df = pd.read_csv(csv_path, encoding="utf-8-sig")
            missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
            if missing:
                raise ValueError("Missing Delta-T columns: " + ", ".join(missing))
            output_path, row = graph_for_csv(df, csv_path, output_dir, reserved_names)
            successes += 1
            print(f"    Saved: {output_path.name} | Questions: {row['Question_Count']} | Flagged: {row['Low_Data_or_Skipped_Questions'] or 'none'}")
            log_rows.append(row)
        except Exception as exc:
            subject, mode = infer_subject_mode(csv_path, pd.DataFrame())
            log_rows.append({
                "Input_File": str(csv_path), "Subject_ID": subject, "Mode": mode,
                "Question_Count": np.nan, "Min_Question": np.nan, "Max_Question": np.nan,
                "Low_Data_or_Skipped_Questions": "", "Output_Graph": "",
                "Result": "FAILED", "Message": str(exc),
            })
            print(f"    FAILED: {exc}")

    log_path = output_dir / "Bar_Graph_Generation_Log.csv"
    pd.DataFrame(log_rows).to_csv(log_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 78)
    print(f"COMPLETE: {successes}/{len(files)} graphs created successfully.")
    print(f"Output folder: {output_dir}")
    print(f"Run log: {log_path}")
    if successes < len(files):
        print("Some files failed. Open Bar_Graph_Generation_Log.csv and check the Message column.")
    print("=" * 78)
    return 0 if successes else 1


if __name__ == "__main__":
    raise SystemExit(main())

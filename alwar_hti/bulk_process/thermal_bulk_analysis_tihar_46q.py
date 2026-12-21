"""Bulk analysis of question-wise thermal CSVs.

What it does
------------
1. Finds *_Questionwise_Mean_Temperature.csv files recursively under INPUT_DIR.
2. Uses Passive files only by default; this Tihar-specific version analyzes Q01-Q46.
3. Stacks them into one master CSV, adds a question category and source-file key.
4. Writes a per-file data-quality report.
5. Summarizes within-question Delta T by category and facial ROI.
6. Summarizes Delta T for each exact question and ROI across subjects.
7. Saves heatmaps and a plain-text report describing the results found in the input files.
8. Excludes any Q47+ rows from the 46-question analysis while saving them for audit.

Requirements: pandas, numpy, matplotlib
Install if needed: python -m pip install pandas numpy matplotlib
"""

from pathlib import Path
import math
import re
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ========================= USER SETTINGS =========================
# Change this to the folder containing your subject folders / question-wise CSVs.
INPUT_DIR = None  # Leave as None to paste the folder path when the script starts.
# Or set this directly, e.g. Path(r"D:\path\to\parent_folder_containing_all_sites")

# This first analysis is intended for Passive question categories.
# Keep PASSIVE unless you explicitly want to adapt the analysis for another mode.
MODE_FILTER = "PASSIVE"

# Keep flagged rows in the master CSV, but by default exclude rows marked LOW DATA
# or SKIPPED from the calculated pattern summaries. Set False to include them.
EXCLUDE_LOW_DATA_ROWS_FROM_ANALYSIS = True

# A subject contributes a category-level median for an ROI only if at least this
# fraction of the questions present for that subject/category have valid Delta T.
# Example: 50% means >=5 valid Delta T values out of 10 Demographics questions.
MIN_VALID_QUESTION_FRACTION = 0.50

# A question/category is marked low-quality in the QC report if below these values.
MIN_FACE_FRACTION_QC = 0.50
MIN_FRAME_COVERAGE_QC = 0.90

OUTPUT_FOLDER_NAME = "Thermal_Bulk_Analysis_Output_46Q"

# Tihar Passive recordings in this analysis contain Q01-Q46 only. Any rows
# above this limit are saved to a separate audit CSV and excluded from analysis.
MAX_PASSIVE_QUESTION_NUMBER = 46
# =================================================================

ROIS = ["Forehead", "Nose_Tip", "Right_Cheek", "Left_Cheek"]
DELTA_COLUMNS = {roi: f"{roi}_DeltaT_C" for roi in ROIS}
MEAN_COLUMNS = {roi: f"{roi}_Mean_C" for roi in ROIS}

PASSIVE_CATEGORIES = [
    (1, 10, "Demographics"),
    (11, 17, "Family Info"),
    (18, 24, "Financial"),
    (25, 28, "Education"),
    (29, 34, "Misc"),
    (35, 46, "Case Centric"),
]
CATEGORY_ORDER = [item[2] for item in PASSIVE_CATEGORIES]


def question_category(question_number):
    """Return the Passive category for a question number."""
    try:
        q = int(float(question_number))
    except (TypeError, ValueError):
        return "Unknown"
    for start, end, label in PASSIVE_CATEGORIES:
        if start <= q <= end:
            return label
    return "Unknown"


def safe_read_csv(path: Path) -> pd.DataFrame:
    """Read common CSV encodings without changing values silently."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)


def infer_mode(path: Path, df: pd.DataFrame) -> str:
    if "Mode" in df.columns and df["Mode"].notna().any():
        modes = df["Mode"].dropna().astype(str).str.strip().str.upper().unique()
        if len(modes) == 1:
            return modes[0]
    name = path.name.upper()
    if "PASSIVE" in name:
        return "PASSIVE"
    if "HDRS" in name:
        return "HDRS"
    return "UNKNOWN"


def infer_subject_id(path: Path, df: pd.DataFrame) -> str:
    if "Subject_ID" in df.columns and df["Subject_ID"].notna().any():
        vals = df["Subject_ID"].dropna().astype(str).str.strip().unique()
        if len(vals) == 1:
            return vals[0]
        return "MULTIPLE_IDS_IN_FILE"
    # Expected pattern example: 44_Passive_Questionwise_Mean_Temperature.csv
    m = re.search(r"^(.*?)_(?:PASSIVE|HDRS)_QUESTIONWISE_MEAN_TEMPERATURE\.CSV$", path.name, re.I)
    if m:
        return m.group(1)
    return path.stem


def get_question_numbers(df: pd.DataFrame) -> pd.Series:
    if "Question_Number" in df.columns:
        return pd.to_numeric(df["Question_Number"], errors="coerce")
    if "Question" in df.columns:
        return pd.to_numeric(
            df["Question"].astype(str).str.extract(r"(\d+)", expand=False), errors="coerce"
        )
    raise ValueError("Missing both 'Question_Number' and 'Question' columns.")


def load_questionwise_files(input_dir: Path, output_dir: Path):
    suffix = "_questionwise_mean_temperature.csv"
    files = [
        p for p in input_dir.rglob("*.csv")
        if p.is_file()
        and p.name.lower().endswith(suffix)
        and output_dir not in p.parents
    ]
    if not files:
        raise FileNotFoundError(
            f"No files ending with {suffix!r} found under: {input_dir}\n"
            "Point INPUT_DIR to the folder containing the question-wise output CSVs."
        )

    frames = []
    rejected = []
    for path in sorted(files):
        try:
            df = safe_read_csv(path)
            if df.empty:
                rejected.append((str(path), "Empty CSV"))
                continue
            mode = infer_mode(path, df)
            if MODE_FILTER.upper() != "ALL" and mode != MODE_FILTER.upper():
                continue

            qnum = get_question_numbers(df)
            df["Question_Number"] = qnum
            if "Question" not in df.columns:
                df["Question"] = df["Question_Number"].apply(
                    lambda x: f"Q{int(x):02d}" if pd.notna(x) else "Unknown"
                )
            else:
                missing_q = df["Question"].isna()
                df.loc[missing_q, "Question"] = df.loc[missing_q, "Question_Number"].apply(
                    lambda x: f"Q{int(x):02d}" if pd.notna(x) else "Unknown"
                )

            subject_id = infer_subject_id(path, df)
            # Using the relative file path creates a unique analysis key even if
            # two institutions happen to use the same numeric subject ID.
            rel = path.relative_to(input_dir).with_suffix("")
            source_key = str(rel).replace("\\", "/")
            df["Subject_ID"] = df["Subject_ID"].astype(str) if "Subject_ID" in df.columns else subject_id
            df["Mode"] = mode
            df["Dataset_Subject_Key"] = source_key
            df["Source_File"] = str(path.relative_to(input_dir)).replace("\\", "/")
            df["Question_Category"] = df["Question_Number"].apply(question_category) if mode == "PASSIVE" else "HDRS"

            # Ensure expected measurement columns exist; absent columns become NaN and are reported.
            for col in list(DELTA_COLUMNS.values()) + list(MEAN_COLUMNS.values()):
                if col not in df.columns:
                    df[col] = np.nan
                df[col] = pd.to_numeric(df[col], errors="coerce")

            for col in ["Face_Fraction", "Frame_Coverage", "Frames_In_Interval", "Face_Frames"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

            frames.append(df)
        except Exception as exc:
            rejected.append((str(path), f"{type(exc).__name__}: {exc}"))

    if not frames:
        details = "\n".join(f"- {p}: {reason}" for p, reason in rejected[:15])
        raise RuntimeError(
            f"No files matching MODE_FILTER={MODE_FILTER!r} could be loaded.\n{details}"
        )

    master = pd.concat(frames, ignore_index=True, sort=False)
    return master, files, rejected


def build_quality_report(master: pd.DataFrame) -> pd.DataFrame:
    records = []
    for source_file, part in master.groupby("Source_File", dropna=False, sort=True):
        q = pd.to_numeric(part["Question_Number"], errors="coerce").dropna().astype(int)
        unique_q = sorted(set(q.tolist()))
        min_q = int(min(unique_q)) if unique_q else np.nan
        max_q = int(max(unique_q)) if unique_q else np.nan
        missing_between = []
        if unique_q:
            missing_between = sorted(set(range(1, max_q + 1)) - set(unique_q))
        duplicate_rows = int(part.duplicated(subset=["Question_Number"], keep=False).sum())
        status = part["Status"].astype(str) if "Status" in part.columns else pd.Series([], dtype=str)
        face = pd.to_numeric(part["Face_Fraction"], errors="coerce") if "Face_Fraction" in part else pd.Series(dtype=float)
        coverage = pd.to_numeric(part["Frame_Coverage"], errors="coerce") if "Frame_Coverage" in part else pd.Series(dtype=float)
        rec = {
            "Dataset_Subject_Key": part["Dataset_Subject_Key"].iloc[0],
            "Subject_ID": part["Subject_ID"].iloc[0],
            "Mode": part["Mode"].iloc[0],
            "Source_File": source_file,
            "Rows": int(len(part)),
            "Rows_Used_For_Analysis": int(part["Analysis_Eligible"].sum()) if "Analysis_Eligible" in part else int(len(part)),
            "Rows_Excluded_From_Analysis": int((~part["Analysis_Eligible"]).sum()) if "Analysis_Eligible" in part else 0,
            "Unique_Questions": int(len(unique_q)),
            "Min_Question_Number": min_q,
            "Max_Question_Number": max_q,
            "Missing_Question_Numbers_Within_1_to_Max": ",".join(map(str, missing_between)),
            "Duplicate_Question_Rows": duplicate_rows,
            "Low_Data_Status_Rows": int(status.str.startswith("LOW DATA", na=False).sum()),
            "Skipped_Status_Rows": int(status.str.startswith("SKIPPED", na=False).sum()),
            "Face_Fraction_Below_QC_Threshold": int((face < MIN_FACE_FRACTION_QC).sum()),
            "Frame_Coverage_Below_QC_Threshold": int((coverage < MIN_FRAME_COVERAGE_QC).sum()),
            "Median_Face_Fraction": float(face.median()) if face.notna().any() else np.nan,
            "Median_Frame_Coverage": float(coverage.median()) if coverage.notna().any() else np.nan,
        }
        for roi, col in DELTA_COLUMNS.items():
            rec[f"{roi}_Missing_DeltaT_Count"] = int(pd.to_numeric(part[col], errors="coerce").isna().sum())
        records.append(rec)
    return pd.DataFrame(records)


def get_subject_category_values(master: pd.DataFrame) -> pd.DataFrame:
    """One subject/recording-category-ROI summary, then aggregate across subjects."""
    all_data = master.copy()
    all_data["Question_Number"] = pd.to_numeric(all_data["Question_Number"], errors="coerce")
    all_data = all_data[all_data["Question_Category"].isin(CATEGORY_ORDER)].copy()
    group_cols = ["Dataset_Subject_Key", "Subject_ID", "Question_Category"]
    # Denominator is based on all question rows originally present, even if a row
    # is later excluded from analysis due to a LOW DATA / SKIPPED status.
    present_counts = all_data.groupby(group_cols, dropna=False)["Question_Number"].nunique().to_dict()
    data = all_data
    if EXCLUDE_LOW_DATA_ROWS_FROM_ANALYSIS and "Analysis_Eligible" in data.columns:
        data = data[data["Analysis_Eligible"]].copy()
    rows = []
    for keys, part in data.groupby(group_cols, dropna=False, sort=False):
        subject_key, subject_id, category = keys
        # Number of question rows actually present for this recording/category.
        n_questions_present = int(present_counts.get(keys, 0))
        if n_questions_present == 0:
            continue
        min_valid = max(1, math.ceil(n_questions_present * MIN_VALID_QUESTION_FRACTION))
        for roi, col in DELTA_COLUMNS.items():
            vals = pd.to_numeric(part[col], errors="coerce").dropna()
            if len(vals) >= min_valid:
                median_value = float(vals.median())
                rows.append({
                    "Dataset_Subject_Key": subject_key,
                    "Subject_ID": subject_id,
                    "Question_Category": category,
                    "ROI": roi,
                    "Questions_Present": n_questions_present,
                    "Valid_DeltaT_Questions": int(len(vals)),
                    "Minimum_Valid_Questions_Required": min_valid,
                    "Subject_Category_Median_DeltaT_C": median_value,
                    "Subject_Category_Mean_DeltaT_C": float(vals.mean()),
                    "Subject_Category_Positive_Question_Percent": float((vals > 0).mean() * 100),
                    "Subject_Category_Negative_Question_Percent": float((vals < 0).mean() * 100),
                })
    return pd.DataFrame(rows)


def summarize_category_roi(subject_values: pd.DataFrame) -> pd.DataFrame:
    cols = ["Question_Category", "ROI", "Subjects_With_Valid_Summary",
            "Median_Subject_Median_DeltaT_C", "Mean_Subject_Median_DeltaT_C",
            "Q1_Subject_Median_DeltaT_C", "Q3_Subject_Median_DeltaT_C",
            "IQR_Subject_Median_DeltaT_C", "Subjects_Positive_Median_Pct",
            "Subjects_Negative_Median_Pct", "Subjects_Zero_Median_Pct",
            "Median_Within_Subject_Positive_Question_Pct"]
    if subject_values.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for (category, roi), part in subject_values.groupby(["Question_Category", "ROI"], sort=False):
        vals = part["Subject_Category_Median_DeltaT_C"].dropna()
        q1 = float(vals.quantile(0.25)) if len(vals) else np.nan
        q3 = float(vals.quantile(0.75)) if len(vals) else np.nan
        n = int(len(vals))
        rows.append({
            "Question_Category": category,
            "ROI": roi,
            "Subjects_With_Valid_Summary": n,
            "Median_Subject_Median_DeltaT_C": float(vals.median()) if n else np.nan,
            "Mean_Subject_Median_DeltaT_C": float(vals.mean()) if n else np.nan,
            "Q1_Subject_Median_DeltaT_C": q1,
            "Q3_Subject_Median_DeltaT_C": q3,
            "IQR_Subject_Median_DeltaT_C": q3 - q1 if n else np.nan,
            "Subjects_Positive_Median_Pct": float((vals > 0).mean() * 100) if n else np.nan,
            "Subjects_Negative_Median_Pct": float((vals < 0).mean() * 100) if n else np.nan,
            "Subjects_Zero_Median_Pct": float((vals == 0).mean() * 100) if n else np.nan,
            "Median_Within_Subject_Positive_Question_Pct": float(part["Subject_Category_Positive_Question_Percent"].median()) if n else np.nan,
        })
    result = pd.DataFrame(rows)
    result["Question_Category"] = pd.Categorical(result["Question_Category"], CATEGORY_ORDER, ordered=True)
    result["ROI"] = pd.Categorical(result["ROI"], ROIS, ordered=True)
    return result.sort_values(["Question_Category", "ROI"]).reset_index(drop=True)


def summarize_question_roi(master: pd.DataFrame) -> pd.DataFrame:
    """Summarize each exact Passive question across recordings/subjects."""
    rows = []
    data = master[master["Question_Category"].isin(CATEGORY_ORDER)].copy()
    if EXCLUDE_LOW_DATA_ROWS_FROM_ANALYSIS and "Analysis_Eligible" in data.columns:
        data = data[data["Analysis_Eligible"]].copy()
    data["Question_Number"] = pd.to_numeric(data["Question_Number"], errors="coerce")
    for (qnum, category), part in data.groupby(["Question_Number", "Question_Category"], dropna=True, sort=True):
        for roi, col in DELTA_COLUMNS.items():
            vals = pd.to_numeric(part[col], errors="coerce").dropna()
            if vals.empty:
                continue
            rows.append({
                "Question_Number": int(qnum),
                "Question": f"Q{int(qnum):02d}",
                "Question_Category": category,
                "ROI": roi,
                "Subjects_With_Valid_DeltaT": int(vals.size),
                "Median_DeltaT_C": float(vals.median()),
                "Mean_DeltaT_C": float(vals.mean()),
                "Q1_DeltaT_C": float(vals.quantile(0.25)),
                "Q3_DeltaT_C": float(vals.quantile(0.75)),
                "Positive_DeltaT_Pct": float((vals > 0).mean() * 100),
                "Negative_DeltaT_Pct": float((vals < 0).mean() * 100),
                "Zero_DeltaT_Pct": float((vals == 0).mean() * 100),
            })
    return pd.DataFrame(rows)


def summarize_overall_roi(master: pd.DataFrame) -> pd.DataFrame:
    """Give each subject/recording one median across all valid Passive questions."""
    rows = []
    data = master[master["Question_Category"].isin(CATEGORY_ORDER)].copy()
    if EXCLUDE_LOW_DATA_ROWS_FROM_ANALYSIS and "Analysis_Eligible" in data.columns:
        data = data[data["Analysis_Eligible"]].copy()
    for (key, subject_id), part in data.groupby(["Dataset_Subject_Key", "Subject_ID"], sort=False):
        for roi, col in DELTA_COLUMNS.items():
            vals = pd.to_numeric(part[col], errors="coerce").dropna()
            if not vals.empty:
                rows.append({"Dataset_Subject_Key": key, "Subject_ID": subject_id,
                             "ROI": roi, "Valid_Questions": int(len(vals)),
                             "Subject_Median_DeltaT_C": float(vals.median())})
    subject_summary = pd.DataFrame(rows)
    output = []
    if subject_summary.empty:
        return pd.DataFrame(columns=["ROI", "Subjects_With_Valid_Data", "Median_Subject_Median_DeltaT_C",
                                     "Subjects_Positive_Pct", "Subjects_Negative_Pct"])
    for roi, part in subject_summary.groupby("ROI", sort=False):
        vals = part["Subject_Median_DeltaT_C"]
        output.append({"ROI": roi, "Subjects_With_Valid_Data": int(len(vals)),
                       "Median_Subject_Median_DeltaT_C": float(vals.median()),
                       "Mean_Subject_Median_DeltaT_C": float(vals.mean()),
                       "Subjects_Positive_Pct": float((vals > 0).mean() * 100),
                       "Subjects_Negative_Pct": float((vals < 0).mean() * 100)})
    return pd.DataFrame(output)


def make_heatmap(summary: pd.DataFrame, value_col: str, output_path: Path, title: str, colorbar_label: str):
    if summary.empty or value_col not in summary.columns:
        return
    pivot = summary.pivot(index="Question_Category", columns="ROI", values=value_col)
    order_rows = [x for x in CATEGORY_ORDER if x in pivot.index.astype(str).tolist()]
    order_cols = [x for x in ROIS if x in pivot.columns.astype(str).tolist()]
    pivot = pivot.reindex(index=order_rows, columns=order_cols)
    if pivot.empty or pivot.isna().all().all():
        return
    matrix = pivot.to_numpy(dtype=float)
    finite = matrix[np.isfinite(matrix)]
    max_abs = float(np.max(np.abs(finite))) if finite.size else 1.0
    if max_abs == 0:
        max_abs = 0.01
    fig_width = 9
    fig_height = max(4.5, 0.62 * len(pivot.index) + 2)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    im = ax.imshow(matrix, aspect="auto", cmap="coolwarm", vmin=-max_abs, vmax=max_abs)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=20, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title(title)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            label = f"{val:+.3f}" if np.isfinite(val) else "NA"
            ax.text(j, i, label, ha="center", va="center", fontsize=8,
                    color="black" if not np.isfinite(val) or abs(val) < max_abs * 0.60 else "white")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(colorbar_label)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fmt_num(value, digits=3):
    return "NA" if pd.isna(value) else f"{value:+.{digits}f}"


def write_findings_report(output_path: Path, master: pd.DataFrame, qc: pd.DataFrame,
                          category_summary: pd.DataFrame, question_summary: pd.DataFrame,
                          overall_roi: pd.DataFrame, rejected, all_files_count):
    lines = []
    n_recordings = master["Dataset_Subject_Key"].nunique()
    n_ids = master["Subject_ID"].nunique()
    qcount = master.groupby("Dataset_Subject_Key")["Question_Number"].nunique()
    lines.append("THERMAL BULK ANALYSIS — RESULTS REPORT")
    lines.append("=" * 54)
    lines.append(f"Input folder: {INPUT_DIR}")
    lines.append(f"Mode filter: {MODE_FILTER}")
    lines.append(f"Question-wise CSV files found: {all_files_count}")
    lines.append(f"Recordings included in analysis: {n_recordings}")
    lines.append(f"Distinct Subject_ID values: {n_ids}")
    lines.append(f"Master rows: {len(master)}")
    lines.append(f"Question counts by recording: {qcount.value_counts().sort_index().to_dict()}")
    lines.append("")
    lines.append("IMPORTANT METHOD NOTE")
    lines.append("- Category results are calculated in two stages: first a median Delta T per subject/recording/category/ROI; then a summary across subjects.")
    lines.append(f"- A subject-category-ROI summary requires at least {MIN_VALID_QUESTION_FRACTION:.0%} of question rows present in that category to have valid Delta T.")
    if EXCLUDE_LOW_DATA_ROWS_FROM_ANALYSIS:
        lines.append("- Rows marked LOW DATA or SKIPPED are excluded from pattern summaries; all rows remain in the master CSV.")
    else:
        lines.append("- Rows marked LOW DATA or SKIPPED are included in pattern summaries; review the quality flags carefully.")
    lines.append("- Positive Delta T means the final endpoint-window mean was higher than the initial endpoint-window mean. It does not establish deception.")
    lines.append("- Locations are not compared in this analysis.")
    lines.append("")
    lines.append("CATEGORY × FACIAL ROI — LARGEST TYPICAL RISES")
    lines.append("Median across subject-level category medians; positive values indicate a rise.")
    if not category_summary.empty:
        pos = category_summary[category_summary["Median_Subject_Median_DeltaT_C"] > 0].sort_values(
            "Median_Subject_Median_DeltaT_C", ascending=False
        )
        if pos.empty:
            lines.append("No positive category/ROI median was found in the available data.")
        else:
            for _, r in pos.head(5).iterrows():
                lines.append(
                    f"- {r['Question_Category']} | {r['ROI']}: median Delta T {fmt_num(r['Median_Subject_Median_DeltaT_C'])} °C; "
                    f"positive subject medians {r['Subjects_Positive_Median_Pct']:.1f}%; n={int(r['Subjects_With_Valid_Summary'])}"
                )
        lines.append("")
        top_pos_rate = category_summary.dropna(subset=["Subjects_Positive_Median_Pct"]).sort_values(
            ["Subjects_Positive_Median_Pct", "Subjects_With_Valid_Summary"], ascending=[False, False]
        )
        if not top_pos_rate.empty:
            r = top_pos_rate.iloc[0]
            lines.append("HIGHEST PROPORTION OF SUBJECTS WITH A POSITIVE CATEGORY MEDIAN")
            lines.append(
                f"- {r['Question_Category']} | {r['ROI']}: {r['Subjects_Positive_Median_Pct']:.1f}% positive; "
                f"median Delta T {fmt_num(r['Median_Subject_Median_DeltaT_C'])} °C; n={int(r['Subjects_With_Valid_Summary'])}"
            )
            lines.append("")
        neg = category_summary[category_summary["Median_Subject_Median_DeltaT_C"] < 0].sort_values(
            "Median_Subject_Median_DeltaT_C", ascending=True
        )
        if not neg.empty:
            r = neg.iloc[0]
            lines.append("LARGEST TYPICAL COOLING PATTERN")
            lines.append(
                f"- {r['Question_Category']} | {r['ROI']}: median Delta T {fmt_num(r['Median_Subject_Median_DeltaT_C'])} °C; "
                f"negative subject medians {r['Subjects_Negative_Median_Pct']:.1f}%; n={int(r['Subjects_With_Valid_Summary'])}"
            )
            lines.append("")
    else:
        lines.append("No category summaries could be calculated. Check whether Delta T columns are present and non-missing.")
        lines.append("")

    lines.append("EXACT QUESTIONS — LARGEST POSITIVE MEDIAN DELTA T")
    if not question_summary.empty:
        ranked = question_summary.sort_values("Median_DeltaT_C", ascending=False)
        for _, r in ranked.head(5).iterrows():
            lines.append(
                f"- {r['Question']} ({r['Question_Category']}) | {r['ROI']}: median {fmt_num(r['Median_DeltaT_C'])} °C; "
                f"positive {r['Positive_DeltaT_Pct']:.1f}%; n={int(r['Subjects_With_Valid_DeltaT'])}"
            )
    else:
        lines.append("No question-level Delta T summaries available.")
    lines.append("")

    lines.append("OVERALL ROI SUMMARY ACROSS AVAILABLE PASSIVE QUESTIONS")
    if not overall_roi.empty:
        for _, r in overall_roi.sort_values("Median_Subject_Median_DeltaT_C", ascending=False).iterrows():
            lines.append(
                f"- {r['ROI']}: median of subject medians {fmt_num(r['Median_Subject_Median_DeltaT_C'])} °C; "
                f"subjects positive {r['Subjects_Positive_Pct']:.1f}%; n={int(r['Subjects_With_Valid_Data'])}"
            )
    else:
        lines.append("No overall ROI summaries available.")
    lines.append("")

    lines.append("DATA QUALITY OVERVIEW")
    lines.append(f"- Files with at least one LOW DATA status row: {int((qc['Low_Data_Status_Rows'] > 0).sum()) if not qc.empty else 0} / {len(qc)}")
    lines.append(f"- Files with duplicate question rows: {int((qc['Duplicate_Question_Rows'] > 0).sum()) if not qc.empty else 0} / {len(qc)}")
    if not qc.empty:
        lines.append(f"- Total LOW DATA status rows: {int(qc['Low_Data_Status_Rows'].sum())}")
        if "Rows_Excluded_From_Analysis" in qc.columns:
            lines.append(f"- Total rows excluded from pattern summaries by status: {int(qc['Rows_Excluded_From_Analysis'].sum())}")
        lines.append(f"- Total duplicate question rows flagged: {int(qc['Duplicate_Question_Rows'].sum())}")
        lines.append(f"- Total question rows with at least one missing ROI Delta T are summarized in Data_Quality_Report.csv.")
    if rejected:
        lines.append(f"- Files skipped due to read/format errors: {len(rejected)}")
        for p, reason in rejected[:10]:
            lines.append(f"  * {p}: {reason}")
    lines.append("")
    lines.append("INTERPRETATION CAUTION")
    lines.append("These are descriptive thermal patterns. They do not prove deception, guilt, or a specific psychological state. Check data quality, question wording, recording conditions, and independent labels before making outcome-related claims.")
    lines.append("")
    lines.append("OUTPUT FILES")
    lines.append("- All_Subjects_Passive_Questionwise_Master.csv")
    lines.append("- Data_Quality_Report.csv")
    lines.append("- Question_Rows_Excluded_Above_Q46.csv (audit of any excluded Q47+ rows)")
    lines.append("- Subject_Category_ROI_Values.csv")
    lines.append("- Category_ROI_Summary.csv")
    lines.append("- Question_ROI_Summary.csv")
    lines.append("- Overall_ROI_Summary.csv")
    lines.append("- Category_ROI_Heatmap.png")
    lines.append("- Findings_Report.txt")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    global INPUT_DIR
    if INPUT_DIR is None:
        entered_path = input(
            "Paste the folder path containing the question-wise CSVs "
            "(or the parent folder containing site subfolders):\n> "
        ).strip().strip('"')
        if not entered_path:
            print("ERROR: No folder path was entered.")
            sys.exit(1)
        INPUT_DIR = Path(entered_path)
    input_dir = Path(INPUT_DIR).expanduser()
    if not input_dir.exists() or not input_dir.is_dir():
        print(f"ERROR: INPUT_DIR does not exist or is not a folder:\n{input_dir}")
        print("Edit INPUT_DIR near the top of this script and run it again.")
        sys.exit(1)
    output_dir = input_dir / OUTPUT_FOLDER_NAME
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("THERMAL QUESTION-WISE BULK ANALYSIS")
    print(f"Input folder : {input_dir}")
    print(f"Mode filter  : {MODE_FILTER}")
    print(f"Output folder: {output_dir}")
    print("=" * 72)

    if MODE_FILTER.upper() != "PASSIVE":
        print("ERROR: This version is designed for Passive question-category analysis. Keep MODE_FILTER = 'PASSIVE'.")
        sys.exit(1)

    master, all_files, rejected = load_questionwise_files(input_dir, output_dir)

    # Tihar-specific guard: Passive data should contain Q01-Q46 only. Do not
    # silently mix Q47/Q48 from an older or unrelated CSV into the results.
    qnum = pd.to_numeric(master["Question_Number"], errors="coerce")
    unexpected_question_rows = master[qnum > MAX_PASSIVE_QUESTION_NUMBER].copy()
    unexpected_path = output_dir / "Question_Rows_Excluded_Above_Q46.csv"
    if not unexpected_question_rows.empty:
        unexpected_question_rows.to_csv(unexpected_path, index=False, encoding="utf-8-sig")
        print(
            f"WARNING: found {len(unexpected_question_rows)} row(s) above Q{MAX_PASSIVE_QUESTION_NUMBER:02d}. "
            f"They are excluded from this 46-question analysis and saved to: {unexpected_path}"
        )
        print("Source file(s) containing these rows:")
        for source_name in sorted(unexpected_question_rows["Source_File"].astype(str).unique()):
            print(f"  - {source_name}")
        master = master.loc[qnum <= MAX_PASSIVE_QUESTION_NUMBER].copy()
    else:
        # Write an empty audit CSV with headers so there is a clear record that
        # this run checked for unexpected question rows.
        unexpected_question_rows.to_csv(unexpected_path, index=False, encoding="utf-8-sig")
        print(f"Question-count check: no rows above Q{MAX_PASSIVE_QUESTION_NUMBER:02d} found.")

    # Recalculate labels after the Q01-Q46 restriction.
    master["Question_Category"] = master["Question_Number"].apply(question_category)

    if "Status" in master.columns:
        status_text = master["Status"].fillna("").astype(str).str.strip().str.upper()
    else:
        status_text = pd.Series([""] * len(master), index=master.index)
    flagged = status_text.str.startswith("LOW DATA") | status_text.str.startswith("SKIPPED")
    if EXCLUDE_LOW_DATA_ROWS_FROM_ANALYSIS:
        master["Analysis_Eligible"] = ~flagged
        if "Status" in master.columns:
            master["Analysis_Exclusion_Reason"] = np.where(flagged, master["Status"].fillna("").astype(str), "")
        else:
            master["Analysis_Exclusion_Reason"] = np.where(flagged, "LOW DATA/SKIPPED status", "")
    else:
        master["Analysis_Eligible"] = True
        master["Analysis_Exclusion_Reason"] = ""

    master_path = output_dir / "All_Subjects_Passive_Questionwise_Master.csv"
    master.to_csv(master_path, index=False, encoding="utf-8-sig")

    qc = build_quality_report(master)
    qc_path = output_dir / "Data_Quality_Report.csv"
    qc.to_csv(qc_path, index=False, encoding="utf-8-sig")

    subject_values = get_subject_category_values(master)
    subject_values_path = output_dir / "Subject_Category_ROI_Values.csv"
    subject_values.to_csv(subject_values_path, index=False, encoding="utf-8-sig")

    category_summary = summarize_category_roi(subject_values)
    cat_path = output_dir / "Category_ROI_Summary.csv"
    category_summary.to_csv(cat_path, index=False, encoding="utf-8-sig")

    question_summary = summarize_question_roi(master)
    q_path = output_dir / "Question_ROI_Summary.csv"
    question_summary.to_csv(q_path, index=False, encoding="utf-8-sig")

    overall_roi = summarize_overall_roi(master)
    overall_path = output_dir / "Overall_ROI_Summary.csv"
    overall_roi.to_csv(overall_path, index=False, encoding="utf-8-sig")

    if not category_summary.empty:
        make_heatmap(
            category_summary,
            "Median_Subject_Median_DeltaT_C",
            output_dir / "Category_ROI_Heatmap.png",
            "Passive: typical within-question temperature change by category and ROI",
            "Median ΔT (°C)",
        )

    report_path = output_dir / "Findings_Report.txt"
    write_findings_report(report_path, master, qc, category_summary, question_summary,
                          overall_roi, rejected, len(all_files))

    print("\nRUN COMPLETE")
    print(f"Question-wise CSV files found: {len(all_files)}")
    print(f"Recordings included: {master['Dataset_Subject_Key'].nunique()}")
    print(f"Master rows: {len(master)}")
    print(f"Question counts by recording: {master.groupby('Dataset_Subject_Key')['Question_Number'].nunique().value_counts().sort_index().to_dict()}")
    print("\nTop category/ROI median ΔT patterns:")
    if not category_summary.empty:
        print(category_summary.sort_values("Median_Subject_Median_DeltaT_C", ascending=False)[
            ["Question_Category", "ROI", "Median_Subject_Median_DeltaT_C", "Subjects_Positive_Median_Pct", "Subjects_With_Valid_Summary"]
        ].head(10).to_string(index=False))
    else:
        print("No valid category summaries were generated.")
    print("\nOutput files:")
    for p in [master_path, qc_path, subject_values_path, cat_path, q_path, overall_path,
              output_dir / "Category_ROI_Heatmap.png", report_path]:
        if p.exists():
            print(f"- {p}")
    print("\nOpen Findings_Report.txt for the plain-language summary of results.")
    if rejected:
        print(f"\nNote: {len(rejected)} file(s) were skipped because of read/format errors; see Findings_Report.txt.")


if __name__ == "__main__":
    main()

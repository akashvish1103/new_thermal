# ============================================================
# generate_llm_report.py
#
# PURPOSE:
#   Read the Passive vs HDRS temperature comparison generated
#   by main_for_llm_input.py and generate a scientific,
#   descriptive report using a local Ollama LLM.
#
# RUN THIS AFTER:
#   main_for_llm_input.py
#
# INPUT:
#   passive_vs_hdrs_temperature_comparison.csv
#
# OUTPUT:
#   LLM_report.md
#   LLM_report.txt
#
# IMPORTANT:
#   Passive Q1-Q4 = BASELINE
#   HDRS Q1-Q3   = COMPARISON
#
#   Temperature change:
#
#       HDRS - Passive
#
#   Positive value  -> HDRS temperature is higher
#   Negative value  -> HDRS temperature is lower
# ============================================================


import os
import json
import requests
import pandas as pd
import numpy as np


# ============================================================
# USER SETTINGS
# ============================================================

# MUST MATCH main_for_llm_input.py
# OUTPUT_DIR = r"E:\sorted_data\87\temperature_report"
OUTPUT_DIR = r"E:\sorted_data\44\temperature_report"


# ============================================================
# OLLAMA SETTINGS
# ============================================================

OLLAMA_URL = "http://localhost:11434/api/chat"

# Your installed model
OLLAMA_MODEL = "llama3.2:latest"

TIMEOUT_SEC = 600


# ============================================================
# INPUT FILES
# ============================================================

COMPARISON_CSV = os.path.join(
    OUTPUT_DIR,
    "passive_vs_hdrs_temperature_comparison.csv"
)

LLM_INPUT_TXT = os.path.join(
    OUTPUT_DIR,
    "LLM_input_summary.txt"
)


# ============================================================
# OUTPUT FILES
# ============================================================

REPORT_MD = os.path.join(
    OUTPUT_DIR,
    "LLM_report.md"
)

REPORT_TXT = os.path.join(
    OUTPUT_DIR,
    "LLM_report.txt"
)


# ============================================================
# CHECK OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# CHECK COMPARISON CSV
# ============================================================

if not os.path.exists(COMPARISON_CSV):

    raise FileNotFoundError(

        "\n\nComparison CSV was not found.\n\n"

        f"Expected:\n{COMPARISON_CSV}\n\n"

        "Please run main_for_llm_input.py first.\n"
    )


print()
print("=" * 80)
print("LLM TEMPERATURE REPORT GENERATION")
print("=" * 80)

print()
print("Input:")
print(COMPARISON_CSV)


# ============================================================
# READ CSV
# ============================================================

df = pd.read_csv(
    COMPARISON_CSV
)


if df.empty:

    raise ValueError(
        "The comparison CSV is empty."
    )


print()
print(
    f"Loaded {len(df)} ROI records."
)


# ============================================================
# EXPECTED COLUMNS
# ============================================================

required_columns = [

    "ROI",

    "mean_temp_C_passive",
    "std_temp_C_passive",

    "mean_temp_C_hdrs",
    "std_temp_C_hdrs",

    "delta_mean_temp_C",
    "percent_change_mean_temp",

    "delta_SD_C",
    "percent_change_SD"
]


missing_columns = [

    column

    for column in required_columns

    if column not in df.columns
]


if missing_columns:

    raise ValueError(

        "\nThe comparison CSV is missing these columns:\n\n"

        +
        "\n".join(
            f"  - {column}"
            for column in missing_columns
        )

        +

        "\n\nPlease run the updated "
        "main_for_llm_input.py first."
    )


# ============================================================
# CONVERT NUMERIC COLUMNS
# ============================================================

numeric_columns = [

    "mean_temp_C_passive",
    "std_temp_C_passive",

    "mean_temp_C_hdrs",
    "std_temp_C_hdrs",

    "delta_mean_temp_C",
    "percent_change_mean_temp",

    "delta_SD_C",
    "percent_change_SD"
]


for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# ============================================================
# REMOVE INVALID ROI ROWS
# ============================================================

df = df.dropna(
    subset=[
        "ROI",
        "mean_temp_C_passive",
        "mean_temp_C_hdrs",
        "delta_mean_temp_C"
    ]
).copy()


if df.empty:

    raise ValueError(
        "No valid ROI records remain after cleaning."
    )


# ============================================================
# ROUND FOR REPORTING
# ============================================================

df[numeric_columns] = (
    df[numeric_columns]
    .round(4)
)


# ============================================================
# ROI ORDER
# ============================================================

preferred_roi_order = [

    "breathing",
    "forehead",
    "cheek_L",
    "cheek_R",
    "eye_L",
    "eye_R",
    "nose"
]


existing_order = [

    roi

    for roi in preferred_roi_order

    if roi in df["ROI"].values
]


remaining_rois = [

    roi

    for roi in df["ROI"].tolist()

    if roi not in existing_order
]


roi_order = existing_order + remaining_rois


df["ROI"] = pd.Categorical(
    df["ROI"],
    categories=roi_order,
    ordered=True
)


df = df.sort_values(
    "ROI"
).reset_index(drop=True)


# ============================================================
# CREATE FACT TABLE
# ============================================================

fact_table = df[
    required_columns
].to_string(
    index=False
)


# ============================================================
# FIND KEY RESULTS
# ============================================================

largest_increase = df.loc[
    df["delta_mean_temp_C"].idxmax()
]


largest_decrease = df.loc[
    df["delta_mean_temp_C"].idxmin()
]


largest_absolute_change = df.loc[
    df["delta_mean_temp_C"].abs().idxmax()
]


largest_sd_increase = df.loc[
    df["delta_SD_C"].idxmax()
]


largest_sd_decrease = df.loc[
    df["delta_SD_C"].idxmin()
]


# ============================================================
# COUNT INCREASES / DECREASES
# ============================================================

increase_count = int(
    (df["delta_mean_temp_C"] > 0).sum()
)


decrease_count = int(
    (df["delta_mean_temp_C"] < 0).sum()
)


unchanged_count = int(
    (df["delta_mean_temp_C"] == 0).sum()
)


# ============================================================
# CREATE EXPLICIT ROI-WISE FINDINGS
#
# This is VERY IMPORTANT.
#
# We explicitly provide the LLM with:
#
# Passive mean
# HDRS mean
# Difference
# Percentage change
#
# Therefore the LLM cannot overlook the actual
# Passive vs HDRS temperature comparison.
# ============================================================

roi_findings = []


for _, row in df.iterrows():

    roi = row["ROI"]

    passive = row["mean_temp_C_passive"]

    hdrs = row["mean_temp_C_hdrs"]

    delta = row["delta_mean_temp_C"]

    pct = row["percent_change_mean_temp"]

    passive_sd = row["std_temp_C_passive"]

    hdrs_sd = row["std_temp_C_hdrs"]

    sd_delta = row["delta_SD_C"]

    sd_pct = row["percent_change_SD"]


    if delta > 0:

        direction = "higher"

    elif delta < 0:

        direction = "lower"

    else:

        direction = "unchanged"


    roi_findings.append(

        f"""
ROI: {roi}

Passive mean temperature:
    {passive:.4f} °C

HDRS mean temperature:
    {hdrs:.4f} °C

HDRS - Passive:
    {delta:+.4f} °C

Percentage change:
    {pct:+.4f} %

Direction:
    HDRS temperature was {direction} than Passive.

Passive SD:
    {passive_sd:.4f} °C

HDRS SD:
    {hdrs_sd:.4f} °C

Change in SD:
    {sd_delta:+.4f} °C

Percentage change in SD:
    {sd_pct:+.4f} %
"""
    )


roi_findings_text = "\n".join(
    roi_findings
)


# ============================================================
# READ OPTIONAL SUMMARY
# ============================================================

previous_summary = ""


if os.path.exists(LLM_INPUT_TXT):

    try:

        with open(
            LLM_INPUT_TXT,
            "r",
            encoding="utf-8"
        ) as f:

            previous_summary = f.read()

        print()
        print(
            "LLM_input_summary.txt found."
        )

    except Exception as e:

        print()
        print(
            "Warning: Could not read "
            "LLM_input_summary.txt"
        )

        print(e)


# ============================================================
# KEY FINDINGS TEXT
# ============================================================

key_findings = f"""

NUMBER OF ROIs:
    {len(df)}

ROIs with increased HDRS temperature:
    {increase_count}

ROIs with decreased HDRS temperature:
    {decrease_count}

ROIs with unchanged temperature:
    {unchanged_count}


LARGEST TEMPERATURE INCREASE:

ROI:
    {largest_increase["ROI"]}

Passive mean:
    {largest_increase["mean_temp_C_passive"]:.4f} °C

HDRS mean:
    {largest_increase["mean_temp_C_hdrs"]:.4f} °C

HDRS - Passive:
    {largest_increase["delta_mean_temp_C"]:+.4f} °C

Percentage change:
    {largest_increase["percent_change_mean_temp"]:+.4f} %


LARGEST TEMPERATURE DECREASE:

ROI:
    {largest_decrease["ROI"]}

Passive mean:
    {largest_decrease["mean_temp_C_passive"]:.4f} °C

HDRS mean:
    {largest_decrease["mean_temp_C_hdrs"]:.4f} °C

HDRS - Passive:
    {largest_decrease["delta_mean_temp_C"]:+.4f} °C

Percentage change:
    {largest_decrease["percent_change_mean_temp"]:+.4f} %


LARGEST ABSOLUTE TEMPERATURE CHANGE:

ROI:
    {largest_absolute_change["ROI"]}

HDRS - Passive:
    {largest_absolute_change["delta_mean_temp_C"]:+.4f} °C


LARGEST INCREASE IN TEMPORAL VARIABILITY:

ROI:
    {largest_sd_increase["ROI"]}

Change in SD:
    {largest_sd_increase["delta_SD_C"]:+.4f} °C


LARGEST DECREASE IN TEMPORAL VARIABILITY:

ROI:
    {largest_sd_decrease["ROI"]}

Change in SD:
    {largest_sd_decrease["delta_SD_C"]:+.4f} °C
"""


# ============================================================
# SYSTEM PROMPT
# ============================================================

system_prompt = """
You are an expert scientific report writer specializing in
thermal imaging, physiological signal analysis, and
descriptive data interpretation.

Your task is NOT to generate a generic report template.

Your task is to write a concise but analytically meaningful
research-style narrative describing the temperature differences
between a Passive baseline condition and an HDRS condition.

The reader should be able to understand WHAT changed,
WHERE it changed, HOW MUCH it changed, and WHAT overall
pattern is visible in the thermal measurements.

============================================================
CORE ANALYSIS
============================================================

Passive Q1-Q4 is the baseline condition.

HDRS Q1-Q3 is the comparison condition.

For every ROI:

    Temperature change = HDRS mean - Passive mean

Therefore:

    Positive value  -> temperature increased in HDRS
    Negative value  -> temperature decreased in HDRS

Percentage change is a DIFFERENT quantity:

    Percentage change = ((HDRS - Passive) / Passive) * 100

NEVER confuse the temperature difference in °C with the
percentage change.

For example:

    Passive = 35.2805 °C
    HDRS    = 35.8607 °C

    Temperature change = +0.5802 °C
    Percentage change  = +1.6445 %

The report must say +0.5802 °C when discussing the actual
temperature increase, and 1.6445% when discussing the
percentage change.

============================================================
WHAT YOU SHOULD WRITE
============================================================

Write 2-4 well-connected analytical paragraphs.

DO NOT create sections such as:

    Objective
    Methodology
    ROI-wise Findings
    Limitations
    Conclusion

unless specifically requested.

The output should read like a paragraph that could be placed
directly into the Results/Analysis section of a research report.

============================================================
PARAGRAPH 1 — OVERALL PATTERN
============================================================

Begin by describing the overall temperature pattern between
Passive and HDRS.

Do not simply say:

"Most ROIs increased."

Instead, identify the pattern and magnitude.

For example:

"The comparison revealed a predominantly higher mean
temperature during HDRS across several facial regions,
although the magnitude of the change varied substantially
between ROIs."

Then immediately support this statement with the most
important numerical observations.

============================================================
PARAGRAPH 2 — IMPORTANT ROIs
============================================================

Identify the ROIs that show the most meaningful changes.

Prioritize:

1. Largest absolute temperature change
2. Largest temperature increase
3. Largest temperature decrease
4. Nose ROI, if it shows a notable change
5. Any other ROI showing a clearly different pattern

Do NOT mechanically describe all seven ROIs.

Instead, compare the important ROIs naturally.

For example:

"The most pronounced increase was observed in the nose ROI,
where the mean temperature increased from 35.28 °C during
Passive to 35.86 °C during HDRS, corresponding to a rise of
0.58 °C (1.64%). In comparison, the left cheek showed a
slight decrease of 0.08 °C..."

This style is preferred.

============================================================
PARAGRAPH 3 — SPATIAL PATTERN
============================================================

Look across the ROIs and describe whether the temperature
response appears:

- localized to particular facial regions,
- relatively widespread,
- mixed,
- or dominated by one ROI.

Compare facial regions rather than listing them.

For example:

"The increase was not uniform across the face. While the
nose, right cheek, left eye, and breathing ROI showed higher
mean temperatures during HDRS, the forehead, left cheek, and
right eye showed lower mean temperatures."

Then discuss whether the differences are small or relatively
large.

============================================================
PARAGRAPH 4 — VARIABILITY
============================================================

Discuss standard deviation only when it provides useful
information.

Explain whether HDRS measurements were more or less variable
than Passive measurements.

If a particular ROI shows a large increase in SD, mention it.

Do NOT simply write:

"The standard deviation was X."

Instead explain the pattern.

For example:

"Temperature variability was greater during HDRS in the
nose region, suggesting that the temperature measurements
fluctuated more during this recording than during the Passive
baseline."

However, DO NOT infer psychological causes for this
variability.

============================================================
IMPORTANT SCIENTIFIC LANGUAGE
============================================================

Use phrases such as:

"the measurements showed"

"the comparison revealed"

"the mean temperature increased"

"the mean temperature decreased"

"the largest observed difference"

"the temperature pattern was heterogeneous"

"the change was relatively small"

"the change was more pronounced"

"greater temporal variability was observed"

Avoid vague phrases such as:

"thermal activity increased"

"the body reacted"

"this indicates stress"

"this proves depression"

"this indicates suicidal tendency"

"this confirms psychological distress"

The data do not establish these conclusions.

============================================================
DO NOT OVERINTERPRET
============================================================

This is a descriptive comparison.

Do NOT claim that temperature differences prove:

- stress
- depression
- suicidal tendency
- emotional state
- deception
- psychological distress
- any medical condition

Do not claim causality.

Do not say that HDRS CAUSED the temperature change.

You may say:

"the HDRS recording exhibited a higher mean temperature"

but not:

"HDRS caused the temperature to increase."

============================================================
DO NOT USE "SIGNIFICANT" CARELESSLY
============================================================

Unless a statistical significance test was actually performed,
do NOT use:

"statistically significant"

or simply:

"significant increase"

Instead use:

"largest increase"

"more pronounced increase"

"noticeable increase"

"higher mean temperature"

"relatively small difference"

============================================================
IMPORTANT NUMERICAL RULE
============================================================

Always report:

    temperature difference in °C

before or together with:

    percentage change

Never accidentally report the percentage as the temperature
difference.

============================================================
WRITING STYLE
============================================================

The writing should be:

- scientific
- analytical
- concise
- natural
- non-repetitive
- evidence-based
- suitable for a research report

Do not sound like a chatbot.

Do not repeatedly say "the data show".

Do not repeat the same conclusion in multiple paragraphs.

Do not list every ROI unless necessary.

Do not add generic statements such as:

"Further studies are needed."

unless there is a specific limitation worth mentioning.

The final output should feel like a human researcher wrote
the Results/Interpretation paragraph after examining the
temperature data.

============================================================
ANALYTICAL PRIORITY
============================================================

Do not simply describe every ROI one after another.

First identify the overall pattern.

Then identify the most important deviations from that pattern.

The analysis should answer:

1. Is the HDRS temperature generally higher or lower than
   Passive?

2. Is the change uniform across facial regions?

3. Which ROI has the largest absolute increase in °C?

4. Which ROI has the largest absolute decrease in °C?

5. Are the nose and breathing regions behaving differently
   from the forehead and cheek regions?

6. Are the observed changes relatively small or pronounced?

7. Does HDRS show greater or lower temporal variability
   compared with Passive?

8. Which ROI has the greatest change in temporal variability?

The report should synthesize these observations rather than
simply listing all seven ROIs.

============================================================
RANKING OF FINDINGS
============================================================

Before writing the narrative, internally rank the ROIs by:

A. Absolute temperature increase:
       HDRS - Passive

B. Absolute temperature decrease:
       HDRS - Passive

C. Absolute magnitude of change:
       abs(HDRS - Passive)

D. Change in standard deviation:
       HDRS SD - Passive SD

Use these rankings to determine which findings deserve
attention in the narrative.

Do NOT incorrectly identify the largest percentage change
as the largest temperature change.

For example:

+0.30 °C and +1.5%

means:

    temperature change = +0.30 °C
    percentage change = +1.5%

The largest temperature change must always be determined
using the °C difference, not the percentage.

============================================================
NO REPETITION
============================================================

Do not repeat the same observation in multiple paragraphs.

For example, if you have already stated:

"The temperature pattern was heterogeneous across ROIs."

do not later repeat:

"The temperature changes were not uniform across regions."

Instead, use the later paragraph to add new information.

============================================================
SCIENTIFIC INTERPRETATION
============================================================

The purpose of the narrative is to identify patterns in the
observed thermal measurements.

Do not attempt to explain the temperature changes using
psychological mechanisms unless such a mechanism is directly
supported by the supplied data.

It is acceptable to state:

"The nose and breathing ROIs exhibited higher mean
temperatures during HDRS, whereas the forehead exhibited
the largest decrease."

It is NOT acceptable to state:

"This indicates increased stress."

or:

"This suggests depression or suicidal tendency."

The temperature data alone do not establish these conclusions.

============================================================
CONTEXTUAL COMPARISON
============================================================

Give particular attention to the relationship between:

- nose
- breathing
- forehead
- cheeks
- eyes

If some regions increase while others decrease, explicitly
describe this as a spatially heterogeneous or region-specific
pattern.

Do not describe the result as a general increase in facial
temperature if the ROIs show mixed directions.
"""

# ============================================================
# USER PROMPT
# ============================================================

user_prompt = f"""
Analyze the following Passive-versus-HDRS thermal temperature
data and write a research-style analytical narrative.

============================================================
CONDITIONS
============================================================

Baseline:
Passive Q1-Q4

Comparison:
HDRS Q1-Q3

Passive is being used as the baseline reference.

============================================================
ROI-WISE DATA
============================================================

{roi_findings_text}

============================================================
KEY NUMERICAL FINDINGS
============================================================

{key_findings}

============================================================
YOUR TASK
============================================================

Write 2-4 connected paragraphs.

The main objective is to explain the temperature pattern
between Passive and HDRS.

Specifically:

1. Identify the overall pattern across the facial ROIs.

2. Identify the largest actual temperature increase in °C.

3. Identify the largest actual temperature decrease in °C.

4. Explicitly discuss the nose ROI if its change is
   among the more notable observations.

5. Compare the important ROIs rather than mechanically
   listing all seven.

6. Explain whether the temperature changes are localized,
   widespread, or mixed across facial regions.

7. Discuss standard-deviation/temporal variability only
   where it adds useful information.

8. Give the exact numerical values for important findings.

9. Always distinguish:

       temperature change (°C)

   from:

       percentage change (%)

10. Do not call a result statistically significant because
    no statistical significance test has been performed.

11. Do not infer stress, depression, suicidal tendency,
    deception, or psychological state from temperature alone.

12. Do not claim HDRS caused any temperature change.

13. Do not write a generic methodology section.

14. Do not produce a bullet list.

15. Do not produce headings.

16. Write the final answer as polished prose that can be
    directly inserted into the Results/Analysis section of
    a scientific report.

============================================================
EXPECTED STYLE
============================================================

Bad:

"The nose showed a significant increase. The cheek showed
a decrease. The eye showed an increase. Further studies
are needed."

Good:

"The comparison revealed a heterogeneous temperature pattern
between the Passive and HDRS recordings, with several facial
regions exhibiting higher mean temperatures during HDRS while
others showed modest decreases. The most pronounced increase
was observed in the nose ROI, where the mean temperature rose
from X °C during Passive to Y °C during HDRS, corresponding
to an increase of Z °C (P%). In contrast, the forehead showed
a decrease of X °C, indicating that the temperature change
was not uniform across facial regions. The magnitude of the
observed differences therefore varied considerably between
ROIs, with the nose exhibiting the strongest change relative
to the Passive baseline."

Use the actual values from the supplied data, not the example
values above.
"""


# ============================================================
# PRINT INFORMATION
# ============================================================

print()
print("=" * 80)
print("PASSIVE vs HDRS TEMPERATURE REPORT")
print("=" * 80)

print()
print("Passive video : Q1-Q4")
print("HDRS video    : Q1-Q3")
print("Baseline      : Passive")

print()
print("Ollama model:")
print(OLLAMA_MODEL)

print()
print("Ollama URL:")
print(OLLAMA_URL)


# ============================================================
# OLLAMA PAYLOAD
# ============================================================

payload = {

    "model": OLLAMA_MODEL,

    "messages": [

        {
            "role": "system",
            "content": system_prompt
        },

        {
            "role": "user",
            "content": user_prompt
        }

    ],

    "stream": False,

    "options": {

        # Low temperature gives more factual output
        "temperature": 0.15

    }
}


# ============================================================
# SEND TO OLLAMA
# ============================================================

print()
print("=" * 80)
print("SENDING DATA TO OLLAMA")
print("=" * 80)


try:

    response = requests.post(

        OLLAMA_URL,

        json=payload,

        timeout=TIMEOUT_SEC
    )


except requests.exceptions.ConnectionError:

    raise RuntimeError(

        "\nCould not connect to Ollama.\n\n"

        "Make sure Ollama is running.\n\n"

        "Test with:\n"
        "    ollama list\n"
    )


except requests.exceptions.Timeout:

    raise RuntimeError(

        "\nOllama request timed out.\n\n"

        "Increase TIMEOUT_SEC if required."
    )


# ============================================================
# CHECK HTTP RESPONSE
# ============================================================

if response.status_code != 200:

    raise RuntimeError(

        "\nOllama returned an error.\n\n"

        f"Status code: {response.status_code}\n\n"

        f"Response:\n{response.text}"
    )


# ============================================================
# PARSE RESPONSE
# ============================================================

try:

    result = response.json()


except json.JSONDecodeError:

    raise RuntimeError(

        "\nCould not decode Ollama response as JSON.\n\n"

        f"Response:\n{response.text}"
    )


# ============================================================
# EXTRACT MESSAGE
# ============================================================

if "message" not in result:

    raise RuntimeError(

        "\nUnexpected Ollama response:\n\n"

        +
        json.dumps(
            result,
            indent=2
        )
    )


report_text = result[
    "message"
].get(
    "content",
    ""
)


if not report_text.strip():

    raise RuntimeError(
        "Ollama returned an empty report."
    )


# ============================================================
# SAVE MARKDOWN REPORT
# ============================================================

with open(
    REPORT_MD,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        report_text.strip()
    )


# ============================================================
# SAVE TEXT REPORT
# ============================================================

with open(
    REPORT_TXT,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        report_text.strip()
    )


# ============================================================
# PRINT SUCCESS
# ============================================================

print()
print("=" * 80)
print("REPORT GENERATED SUCCESSFULLY")
print("=" * 80)

print()
print("Markdown report:")
print(REPORT_MD)

print()
print("Text report:")
print(REPORT_TXT)

print()
print("=" * 80)
print("IMPORTANT FINDING SUMMARY")
print("=" * 80)

print()

print(
    f"Largest temperature increase: "
    f"{largest_increase['ROI']} "
    f"({largest_increase['delta_mean_temp_C']:+.4f} °C)"
)

print(
    f"Largest temperature decrease: "
    f"{largest_decrease['ROI']} "
    f"({largest_decrease['delta_mean_temp_C']:+.4f} °C)"
)

print(
    f"Largest absolute change: "
    f"{largest_absolute_change['ROI']} "
    f"({largest_absolute_change['delta_mean_temp_C']:+.4f} °C)"
)

print()
print("Done.")
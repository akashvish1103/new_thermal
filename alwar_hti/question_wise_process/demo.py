
# making the bar graph for forehead delta T values, positive vs negative values
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Forehead Delta T data
# None represents a blank/missing value
data = [
    -0.121, -0.6243, -0.1168, -0.0551, -0.7482, 0.0077,
    None, None, None, None,
    0.1409, 0.3565,
    None, None,
    0.396, 0.073, -0.5951, -0.062, -0.0398, 0.0389,
    -0.2032, 0.0062, 0.2945, -0.0434, -0.0318, -0.0304,
    0.1847, None, 0.0866, -0.3832, 0.444, 0.1302,
    -0.108, 0.0302, 0.1302, -0.3278, -0.0831, 0.3235,
    0.0273, 0.0309, -0.117, None, None,
    0.1055, 0.1428, -0.6384, 0.3039, -0.1206
]

# Create DataFrame while preserving original sample indices
df = pd.DataFrame({
    "Sample": range(1, len(data) + 1),
    "Forehead_DeltaT_C": data
})

# Remove missing values for plotting only
valid = df.dropna(subset=["Forehead_DeltaT_C"])

# Green for positive values, red for negative values
colors = [
    "green" if value > 0 else "red"
    for value in valid["Forehead_DeltaT_C"]
]

# Create bar graph
plt.figure(figsize=(15, 6))

plt.bar(
    valid["Sample"],
    valid["Forehead_DeltaT_C"],
    color=colors,
    width=0.75,
    edgecolor="black",
    linewidth=0.4
)

# Horizontal reference line at zero
plt.axhline(
    y=0,
    color="black",
    linewidth=1.2
)

# Labels and title
plt.title("Forehead Delta T: Positive vs Negative", fontsize=14)
plt.xlabel("Sample Index", fontsize=12)
plt.ylabel("Forehead Delta T (°C)", fontsize=12)

# Show sample numbers along the X-axis
plt.xticks(
    range(1, len(data) + 1, 2),
    rotation=45
)

# Grid and layout
plt.grid(
    axis="y",
    linestyle=":",
    alpha=0.5
)

plt.tight_layout()

# Display graph
plt.show()

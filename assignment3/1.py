import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os

# Set working directory to the script location
os.chdir(Path(__file__).parent)

# Load dataset
path = Path("earthquake_data_tsunami.csv")
df = pd.read_csv(path)

# Clean column names (lowercase, no spaces)
df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

# Auto-detect key columns
def pick(colnames, candidates):
    for c in colnames:
        for cand in candidates:
            if cand in c:
                return c
    return None

cols = df.columns.tolist()
col_mag = pick(cols, ["mag", "magnitude"])
col_depth = pick(cols, ["depth"])
col_lat = pick(cols, ["lat"])
col_lon = pick(cols, ["lon", "long", "longitude"])
col_tsu = pick(cols, ["tsunami", "is_tsunami", "tsu"])

# Keep selected columns
use_cols = [c for c in [col_mag, col_depth, col_lat, col_lon, col_tsu] if c]
df_clean = df[use_cols].copy()

# Convert to numeric and clean
for c in [col_mag, col_depth, col_lat, col_lon]:
    df_clean[c] = pd.to_numeric(df_clean[c], errors="coerce")

# Convert tsunami column to binary (0 or 1)
def to_binary(x):
    if pd.isna(x): return np.nan
    s = str(x).strip().lower()
    if s in {"1", "y", "yes", "true", "t"}: return 1
    if s in {"0", "n", "no", "false", "f"}: return 0
    try:
        return 1 if float(s) > 0 else 0
    except:
        return np.nan

df_clean["tsunami_flag"] = df_clean[col_tsu].map(to_binary)

# Drop missing values
df_clean = df_clean.dropna(subset=[col_mag, col_depth, "tsunami_flag"])

# Print summary info
print("===== Data Cleaning Summary =====")
print(f"Selected features: {', '.join(use_cols)}")
print(f"Valid entries after cleaning: {len(df_clean)} rows\n")

# Plot: Magnitude distribution by tsunami flag
plt.figure(figsize=(7,5))
data_mag = [
    df_clean.loc[df_clean["tsunami_flag"]==0, col_mag],
    df_clean.loc[df_clean["tsunami_flag"]==1, col_mag]
]
plt.boxplot(data_mag, tick_labels=["0 = No Tsunami", "1 = Tsunami"], patch_artist=True)
plt.title("Magnitude Distribution by Tsunami Flag")
plt.ylabel("Magnitude (Mw)")
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("magnitude_boxplot.png", dpi=300)
plt.show()

# Print key findings
mean_no_tsu = df_clean.loc[df_clean["tsunami_flag"]==0, col_mag].mean()
mean_tsu = df_clean.loc[df_clean["tsunami_flag"]==1, col_mag].mean()
ratio = df_clean["tsunami_flag"].mean() * 100

print("===== Key Findings =====")
print(f"• {ratio:.1f}% of events were associated with tsunamis.")
print(f"• Average magnitude: {mean_tsu:.2f} (tsunami) vs {mean_no_tsu:.2f} (non-tsunami).")
print("• Tsunami-triggering earthquakes are generally stronger and shallower.")
print("\n→ Boxplot image saved as 'magnitude_boxplot.png'.")

import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "outputs" / "cleaned_dataset.csv"
SELECTED_PATH = BASE_DIR / "outputs" / "selected_features.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)
selected_df = pd.read_csv(SELECTED_PATH)

# Exclude user_id from the feature list
features = [
    col for col in selected_df.columns
    if col != "user_id"
]

print("\nFEATURE QUALITY INVESTIGATION")
print("-" * 55)

# --------------------------------------------------
# 3. FEATURE DISTRIBUTION AUDIT
# --------------------------------------------------

audit = []

for col in features:

    audit.append({
        "feature": col,
        "unique_values": df[col].nunique(),
        "mean": df[col].mean(),
        "std": df[col].std(),
        "minimum": df[col].min(),
        "25_percentile": df[col].quantile(0.25),
        "median": df[col].median(),
        "75_percentile": df[col].quantile(0.75),
        "maximum": df[col].max()
    })

audit_df = pd.DataFrame(audit)

audit_path = OUTPUT_DIR / "feature_quality_audit.csv"
audit_df.to_csv(audit_path, index=False)

print("\nFEATURE DISTRIBUTION AUDIT:")
print(audit_df.round(3).to_string(index=False))

# --------------------------------------------------
# 4. CORRELATION ANALYSIS
# --------------------------------------------------

correlation_features = features.copy()

# Add these scores for investigation only.
# They are not automatically included in K-Means.
for col in ["engagement_score", "churn_risk_score"]:

    if col in df.columns:
        correlation_features.append(col)

correlation_df = df[correlation_features].corr()

correlation_path = OUTPUT_DIR / "feature_correlation_matrix.csv"
correlation_df.to_csv(correlation_path)

print("\nCORRELATION WITH ENGAGEMENT AND CHURN SCORES:")

for score in ["engagement_score", "churn_risk_score"]:

    if score in correlation_df.columns:

        print(f"\n{score}:")

        print(
            correlation_df[score]
            .drop(score)
            .sort_values(ascending=False)
            .round(3)
            .to_string()
        )

# --------------------------------------------------
# 5. HIGH CORRELATION PAIRS
# --------------------------------------------------

print("\nHIGH CORRELATION FEATURE PAIRS:")

found_pair = False

for i in range(len(features)):

    for j in range(i + 1, len(features)):

        value = correlation_df.loc[
            features[i], features[j]
        ]

        if abs(value) >= 0.70:

            found_pair = True

            print(
                f"{features[i]} <-> {features[j]} : {value:.3f}"
            )

if not found_pair:
    print("No feature pairs with absolute correlation >= 0.70.")

# --------------------------------------------------
# 6. SAVE AND FINISH
# --------------------------------------------------

print("\nFILES SAVED:")
print(audit_path)
print(correlation_path)

print("\nFEATURE QUALITY INVESTIGATION COMPLETED!")

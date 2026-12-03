
import pandas as pd
from pathlib import Path

# ============================================================
# PROJECT 4: APP USER BEHAVIOUR SEGMENTATION
# STEP 3: FEATURE SELECTION
# ============================================================

# Project paths
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "outputs" / "cleaned_dataset.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------
# 1. Load cleaned dataset
# ------------------------------------------------------------

print("\nLoading cleaned dataset...")

df = pd.read_csv(INPUT_FILE)

print("Dataset loaded successfully!")
print("Original shape:", df.shape)

# ------------------------------------------------------------
# 2. Define behavioural features for clustering
# ------------------------------------------------------------

selected_features = [
    "sessions_per_week",
    "avg_session_duration_min",
    "daily_active_minutes",
    "feature_clicks_per_session",
    "notifications_opened_per_week",
    "in_app_search_count",
    "pages_viewed_per_session",
    "days_since_last_login",
    "content_downloads",
    "social_shares",
    "ads_clicked_last_30_days",
    "crash_events_last_30_days",
    "support_tickets_raised"
]

# ------------------------------------------------------------
# 3. Validate selected features
# ------------------------------------------------------------

missing_features = [
    col for col in selected_features
    if col not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing required features: {missing_features}"
    )

# Check that selected features are numeric
non_numeric = [
    col for col in selected_features
    if not pd.api.types.is_numeric_dtype(df[col])
]

if non_numeric:
    raise TypeError(
        f"Non-numeric features found: {non_numeric}"
    )

# ------------------------------------------------------------
# 4. Create selected feature dataset
# ------------------------------------------------------------

feature_data = df[selected_features].copy()

# Preserve user IDs separately for later cluster assignment
selected_data = pd.concat(
    [df[["user_id"]], feature_data],
    axis=1
)

# ------------------------------------------------------------
# 5. Check missing values
# ------------------------------------------------------------

missing_values = feature_data.isnull().sum()

print("\nMissing values in selected features:")
print(missing_values)

if feature_data.isnull().sum().sum() > 0:
    raise ValueError(
        "Missing values detected. Review the cleaning step."
    )

# ------------------------------------------------------------
# 6. Check constant features
# ------------------------------------------------------------

constant_features = [
    col for col in selected_features
    if feature_data[col].nunique() <= 1
]

if constant_features:
    raise ValueError(
        f"Constant features detected: {constant_features}"
    )

# ------------------------------------------------------------
# 7. Generate feature selection audit
# ------------------------------------------------------------

audit_data = []

for col in df.columns:

    if col == "user_id":
        decision = "Excluded - Identifier"
        reason = "Used only to identify users"

    elif col in selected_features:
        decision = "Selected"
        reason = "Relevant app behavioural feature"

    elif col in [
        "engagement_score",
        "churn_risk_score"
    ]:
        decision = "Excluded - Pre-calculated score"
        reason = "Avoid score-driven clustering and redundancy"

    elif col in [
        "age", "gender", "country",
        "device_type", "app_version",
        "subscription_type", "marketing_source",
        "account_age_days", "rating_given",
        "rating_was_missing"
    ]:
        decision = "Excluded - Profile / auxiliary feature"
        reason = "Reserved for user profiling or data quality analysis"

    else:
        decision = "Excluded - Not selected"
        reason = "Not included in initial behavioural feature set"

    audit_data.append({
        "Feature": col,
        "Decision": decision,
        "Reason": reason
    })

audit_df = pd.DataFrame(audit_data)

audit_path = OUTPUT_DIR / "feature_selection_audit.csv"
audit_df.to_csv(audit_path, index=False)

# ------------------------------------------------------------
# 8. Save selected features
# ------------------------------------------------------------

selected_path = OUTPUT_DIR / "selected_features.csv"

selected_data.to_csv(
    selected_path,
    index=False
)

# ------------------------------------------------------------
# 9. Display final results
# ------------------------------------------------------------

print("\n" + "=" * 55)
print("FEATURE SELECTION COMPLETED SUCCESSFULLY")
print("=" * 55)

print("\nTotal users:", len(selected_data))
print("Selected behavioural features:", len(selected_features))

print("\nSelected features:")
for feature in selected_features:
    print("-", feature)

print("\nSelected dataset shape:", selected_data.shape)

print("\nSaved files:")
print("1.", selected_path)
print("2.", audit_path)

print("\nFeature selection completed!")

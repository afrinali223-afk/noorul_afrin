
import pandas as pd
import joblib
from pathlib import Path
from sklearn.cluster import KMeans

# ============================================================
# PROJECT 4: APP USER BEHAVIOUR SEGMENTATION
# STEP 7: K-MEANS CLUSTERING
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "outputs" / "scaled_features.csv"
CLEANED_FILE = BASE_DIR / "outputs" / "cleaned_dataset.csv"

OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------
# 1. Load datasets
# ------------------------------------------------------------

print("\nLoading scaled dataset...")

scaled_df = pd.read_csv(INPUT_FILE)
original_df = pd.read_csv(CLEANED_FILE)

user_ids = scaled_df["user_id"]

X = scaled_df.drop(columns=["user_id"])

print("Users loaded:", len(X))
print("Features used:", X.shape[1])

# ------------------------------------------------------------
# 2. Train K-Means model
# ------------------------------------------------------------

OPTIMAL_K = 3

print(f"\nTraining K-Means with K = {OPTIMAL_K}...")

kmeans = KMeans(
    n_clusters=OPTIMAL_K,
    random_state=42,
    n_init=10
)

cluster_labels = kmeans.fit_predict(X)

# ------------------------------------------------------------
# 3. Assign clusters to users
# ------------------------------------------------------------

clustered_users = pd.DataFrame({
    "user_id": user_ids,
    "cluster": cluster_labels
})

# Save user-level cluster assignments
assignment_path = OUTPUT_DIR / "cluster_assignments.csv"

clustered_users.to_csv(
    assignment_path,
    index=False
)

# ------------------------------------------------------------
# 4. Calculate cluster sizes
# ------------------------------------------------------------

cluster_sizes = (
    clustered_users["cluster"]
    .value_counts()
    .sort_index()
    .reset_index()
)

cluster_sizes.columns = [
    "cluster",
    "user_count"
]

cluster_sizes["percentage"] = (
    cluster_sizes["user_count"] / len(clustered_users) * 100
)

size_path = OUTPUT_DIR / "cluster_sizes.csv"

cluster_sizes.to_csv(
    size_path,
    index=False
)

# ------------------------------------------------------------
# 5. Generate behavioural profiles
# ------------------------------------------------------------

print("\nGenerating cluster behavioural profiles...")

# Join cluster labels with original, unscaled behavioural data
profile_data = original_df.merge(
    clustered_users,
    on="user_id",
    how="inner"
)

behaviour_features = X.columns.tolist()

cluster_profiles = (
    profile_data
    .groupby("cluster")[behaviour_features]
    .mean()
    .round(2)
)

profile_path = OUTPUT_DIR / "cluster_profiles.csv"

cluster_profiles.to_csv(profile_path)

# ------------------------------------------------------------
# 6. Save trained model
# ------------------------------------------------------------

model_path = MODEL_DIR / "kmeans_model.pkl"

joblib.dump(kmeans, model_path)

# ------------------------------------------------------------
# 7. Display results
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("K-MEANS CLUSTERING COMPLETED")
print("=" * 60)

print("\nCluster Sizes:")
print(cluster_sizes.round(2).to_string(index=False))

print("\nCluster Behavioural Profiles:")
print(cluster_profiles.to_string())

print("\nSaved files:")
print("1.", assignment_path)
print("2.", size_path)
print("3.", profile_path)
print("4.", model_path)

print("\nK-Means clustering completed successfully!")

import pandas as pd
from pathlib import Path

# ============================================================
# PROJECT 4: APP USER BEHAVIOUR SEGMENTATION
# STEP 8: DETAILED CLUSTER PROFILING
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
CLEANED_FILE = BASE_DIR / "outputs" / "cleaned_dataset.csv"
ASSIGNMENT_FILE = BASE_DIR / "outputs" / "cluster_assignments.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

# ------------------------------------------------------------
# 1. Load datasets
# ------------------------------------------------------------

print("\nLoading original data and cluster assignments...")

df = pd.read_csv(CLEANED_FILE)
assignments = pd.read_csv(ASSIGNMENT_FILE)

data = df.merge(
    assignments,
    on="user_id",
    how="inner",
    validate="one_to_one"
)

print("Merged dataset:", data.shape)

# ------------------------------------------------------------
# 2. Define features for detailed profiling
# ------------------------------------------------------------

behaviour_features = [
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

# These scores are used ONLY for interpretation.
additional_metrics = [
    "engagement_score",
    "churn_risk_score"
]

# ------------------------------------------------------------
# 3. Calculate cluster means and medians
# ------------------------------------------------------------

print("\nCalculating detailed cluster profiles...")

profile_features = (
    behaviour_features + additional_metrics
)

cluster_means = data.groupby("cluster")[
    profile_features
].mean().round(2)

cluster_medians = data.groupby("cluster")[
    profile_features
].median().round(2)

cluster_means.to_csv(
    OUTPUT_DIR / "cluster_detailed_means.csv"
)

cluster_medians.to_csv(
    OUTPUT_DIR / "cluster_detailed_medians.csv"
)

# ------------------------------------------------------------
# 4. Analyse support ticket distribution
# ------------------------------------------------------------

print("\nAnalysing support ticket distribution...")

support_distribution = pd.crosstab(
    data["cluster"],
    data["support_tickets_raised"]
)

support_percentage = pd.crosstab(
    data["cluster"],
    data["support_tickets_raised"],
    normalize="index"
) * 100

support_distribution.to_csv(
    OUTPUT_DIR / "support_ticket_cluster_counts.csv"
)

support_percentage.round(2).to_csv(
    OUTPUT_DIR / "support_ticket_cluster_percentages.csv"
)

# ------------------------------------------------------------
# 5. Analyse page-view distribution
# ------------------------------------------------------------

print("\nAnalysing page-view distribution...")

page_view_summary = data.groupby("cluster")[
    "pages_viewed_per_session"
].agg(
    ["count", "mean", "median", "min", "max", "std"]
).round(2)

page_view_summary.to_csv(
    OUTPUT_DIR / "page_view_cluster_summary.csv"
)

# ------------------------------------------------------------
# 6. Analyse original user ratings
# ------------------------------------------------------------

print("\nAnalysing observed user ratings...")

observed_ratings = data[
    data["rating_was_missing"] == 0
]

rating_summary = observed_ratings.groupby("cluster")[
    "rating_given"
].agg(
    ["count", "mean", "median"]
).round(2)

rating_summary.to_csv(
    OUTPUT_DIR / "rating_cluster_summary.csv"
)

# ------------------------------------------------------------
# 7. Create cluster size summary
# ------------------------------------------------------------

cluster_sizes = data["cluster"].value_counts().sort_index()

cluster_summary = pd.DataFrame({
    "user_count": cluster_sizes,
    "percentage": (
        cluster_sizes / len(data) * 100
    ).round(2)
})

cluster_summary.to_csv(
    OUTPUT_DIR / "cluster_size_summary_detailed.csv"
)

# ------------------------------------------------------------
# 8. Display results
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("DETAILED CLUSTER PROFILING COMPLETED")
print("=" * 65)

print("\nCLUSTER SIZE SUMMARY:")
print(cluster_summary)

print("\nCLUSTER MEAN PROFILES:")
print(cluster_means)

print("\nCLUSTER MEDIAN PROFILES:")
print(cluster_medians)

print("\nSUPPORT TICKET DISTRIBUTION:")
print(support_distribution)

print("\nSUPPORT TICKET PERCENTAGES:")
print(support_percentage.round(2))

print("\nPAGE VIEW SUMMARY:")
print(page_view_summary)

print("\nOBSERVED USER RATING SUMMARY:")
print(rating_summary)

print("\nAll profiling files saved in:", OUTPUT_DIR)
print("\nDetailed cluster profiling completed successfully!")


import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import joblib
import os

# --------------------------------------------------
# STEP 1: LOAD DATA
# --------------------------------------------------

print("Loading scaled dataset...")

scaled_df = pd.read_csv("outputs/scaled_features.csv")
cleaned_df = pd.read_csv("outputs/cleaned_dataset.csv")

features = scaled_df.drop(columns=["user_id"])

print(f"Users loaded: {len(features)}")
print(f"Features used: {features.shape[1]}")

# --------------------------------------------------
# STEP 2: TRAIN K-MEANS WITH K=4
# --------------------------------------------------

print("\nTraining K-Means with K = 4...")

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

cluster_labels = kmeans.fit_predict(features)

# --------------------------------------------------
# STEP 3: SAVE CLUSTER ASSIGNMENTS
# --------------------------------------------------

clustered_scaled = scaled_df.copy()
clustered_scaled["cluster"] = cluster_labels

assignments = cleaned_df.copy()
assignments["cluster"] = cluster_labels

assignments.to_csv(
    "outputs/cluster_assignments_k4.csv",
    index=False
)

# --------------------------------------------------
# STEP 4: CLUSTER SIZE ANALYSIS
# --------------------------------------------------

print("\nGenerating cluster sizes...")

cluster_sizes = pd.Series(cluster_labels).value_counts().sort_index()

cluster_size_df = pd.DataFrame({
    "cluster": cluster_sizes.index,
    "user_count": cluster_sizes.values
})

cluster_size_df["percentage"] = (
    cluster_size_df["user_count"] / len(cluster_labels) * 100
).round(2)

cluster_size_df.to_csv(
    "outputs/cluster_sizes_k4.csv",
    index=False
)

print("\nCluster Sizes:")
print(cluster_size_df.to_string(index=False))

# --------------------------------------------------
# STEP 5: CLUSTER BEHAVIOURAL PROFILES
# --------------------------------------------------

print("\nGenerating cluster behavioural profiles...")

selected_features = pd.read_csv("outputs/selected_features.csv")

selected_features["cluster"] = cluster_labels

cluster_means = selected_features.groupby("cluster").mean(
    numeric_only=True
)

cluster_medians = selected_features.groupby("cluster").median(
    numeric_only=True
)

cluster_means.to_csv("outputs/cluster_means_k4.csv")
cluster_medians.to_csv("outputs/cluster_medians_k4.csv")

print("\nCluster Mean Profiles:")
print(cluster_means.round(2).to_string())

# --------------------------------------------------
# STEP 6: ADD ADDITIONAL PROFILE METRICS
# --------------------------------------------------

print("\nGenerating detailed cluster profiles...")

profile_data = assignments.copy()

profile_metrics = [
    "engagement_score",
    "churn_risk_score"
]

available_metrics = [
    col for col in profile_metrics
    if col in profile_data.columns
]

profile_means = profile_data.groupby("cluster")[
    available_metrics
].mean()

profile_medians = profile_data.groupby("cluster")[
    available_metrics
].median()

profile_means.to_csv("outputs/additional_profile_means_k4.csv")
profile_medians.to_csv("outputs/additional_profile_medians_k4.csv")

# --------------------------------------------------
# STEP 7: OBSERVED RATINGS ANALYSIS
# --------------------------------------------------

if "rating_given" in profile_data.columns:

    print("\nAnalysing observed user ratings...")

    if "rating_was_missing" in profile_data.columns:

        observed_ratings = profile_data[
            profile_data["rating_was_missing"] == 0
        ].copy()

    else:

        observed_ratings = profile_data[
            profile_data["rating_given"].notna()
        ].copy()

    rating_summary = observed_ratings.groupby("cluster")[
        "rating_given"
    ].agg(["count", "mean", "median"])

    rating_summary.to_csv(
        "outputs/rating_summary_k4.csv"
    )

    print("\nObserved User Rating Summary:")
    print(rating_summary.round(2))

# --------------------------------------------------
# STEP 8: SAVE MODEL
# --------------------------------------------------

os.makedirs("models", exist_ok=True)

joblib.dump(
    kmeans,
    "models/kmeans_model_k4.pkl"
)

# --------------------------------------------------
# STEP 9: FINAL OUTPUT
# --------------------------------------------------

print("\n" + "=" * 60)
print("K=4 K-MEANS CLUSTERING COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nFiles saved:")
print("1. outputs/cluster_assignments_k4.csv")
print("2. outputs/cluster_sizes_k4.csv")
print("3. outputs/cluster_means_k4.csv")
print("4. outputs/cluster_medians_k4.csv")
print("5. outputs/additional_profile_means_k4.csv")
print("6. outputs/additional_profile_medians_k4.csv")
print("7. outputs/rating_summary_k4.csv (if ratings are available)")
print("8. models/kmeans_model_k4.pkl")


import pandas as pd
import os

# --------------------------------------------------
# STEP 1: LOAD K=4 CLUSTER ASSIGNMENTS
# --------------------------------------------------

print("Loading K=4 cluster assignments...")

df = pd.read_csv("outputs/cluster_assignments_k4.csv")

print("Total users:", len(df))
print("Number of clusters:", df["cluster"].nunique())

os.makedirs("outputs/business_insights", exist_ok=True)

# --------------------------------------------------
# STEP 2: SELECT RELEVANT BUSINESS METRICS
# --------------------------------------------------

print("\nPreparing behavioural metrics...")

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
    "support_tickets_raised",
    "engagement_score",
    "churn_risk_score"
]

available_features = [
    col for col in behaviour_features if col in df.columns
]

# --------------------------------------------------
# STEP 3: GENERATE CLUSTER BUSINESS PROFILES
# --------------------------------------------------

print("\nCalculating cluster-level business profiles...")

cluster_profiles = df.groupby("cluster")[
    available_features
].mean().round(2)

cluster_profiles.to_csv(
    "outputs/business_insights/cluster_business_profiles_k4.csv"
)

print("\nCLUSTER BUSINESS PROFILES:")
print(cluster_profiles.to_string())

# --------------------------------------------------
# STEP 4: CALCULATE CUSTOMER EXPERIENCE INDICATORS
# --------------------------------------------------

print("\nCalculating customer experience indicators...")

experience_summary = df.groupby("cluster").agg(
    total_users=("user_id", "count"),
    users_with_crashes=(
        "crash_events_last_30_days",
        lambda x: (x > 0).sum()
    ),
    users_with_support_tickets=(
        "support_tickets_raised",
        lambda x: (x > 0).sum()
    )
)

experience_summary["crash_user_percentage"] = (
    experience_summary["users_with_crashes"]
    / experience_summary["total_users"] * 100
).round(2)

experience_summary["support_ticket_user_percentage"] = (
    experience_summary["users_with_support_tickets"]
    / experience_summary["total_users"] * 100
).round(2)

experience_summary.to_csv(
    "outputs/business_insights/customer_experience_summary_k4.csv"
)

print("\nCUSTOMER EXPERIENCE SUMMARY:")
print(experience_summary.round(2).to_string())

# --------------------------------------------------
# STEP 5: BUSINESS ACTION MAPPING
# --------------------------------------------------

print("\nPreparing business action recommendations...")

business_actions = {
    0: {
        "observed_pattern":
            "Highest average crash events per user",
        "recommended_action":
            "Investigate app crashes, device compatibility and technical stability",
        "business_area":
            "Product and Technical Support"
    },

    1: {
        "observed_pattern":
            "Highest average support tickets per user",
        "recommended_action":
            "Review recurring complaints, improve support response and resolve common issues",
        "business_area":
            "Customer Support"
    },

    2: {
        "observed_pattern":
            "Lowest average page views with no observed crash or support tickets",
        "recommended_action":
            "Test content discovery suggestions and navigation improvements",
        "business_area":
            "Product and Engagement"
    },

    3: {
        "observed_pattern":
            "Highest average pages viewed per session",
        "recommended_action":
            "Study popular navigation paths and improve relevant content recommendations",
        "business_area":
            "Product and Marketing"
    }
}

action_rows = []

for cluster, details in business_actions.items():

    action_rows.append({
        "cluster": cluster,
        "user_count": int(
            (df["cluster"] == cluster).sum()
        ),
        "observed_pattern": details["observed_pattern"],
        "recommended_action": details["recommended_action"],
        "business_area": details["business_area"]
    })

action_df = pd.DataFrame(action_rows)

action_df.to_csv(
    "outputs/business_insights/business_action_mapping_k4.csv",
    index=False
)

print("\nBUSINESS ACTION MAPPING:")
print(action_df.to_string(index=False))

# --------------------------------------------------
# STEP 6: CUSTOMER-LEVEL CLUSTER IDENTIFICATION
# --------------------------------------------------

print("\nCreating customer-level cluster mapping...")

customer_mapping = df[["user_id", "cluster"]].copy()

customer_mapping.to_csv(
    "outputs/business_insights/customer_cluster_mapping_k4.csv",
    index=False
)

# --------------------------------------------------
# STEP 7: FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("BUSINESS INSIGHT GENERATION COMPLETED")
print("=" * 60)

print("\nFiles saved:")
print("1. cluster_business_profiles_k4.csv")
print("2. customer_experience_summary_k4.csv")
print("3. business_action_mapping_k4.csv")
print("4. customer_cluster_mapping_k4.csv")

print("\nBusiness insights analysis completed successfully!")

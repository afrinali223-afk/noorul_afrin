
# ==============================================================
# PROJECT 4: APP USER BEHAVIOR SEGMENTATION
# EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Save charts without opening windows
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# ==============================================================
# 1. PROJECT PATHS AND CHART SETTINGS
# ==============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "outputs" / "cleaned_dataset.csv"

CHART_DIR = BASE_DIR / "outputs" / "eda_visualizations"
SUMMARY_DIR = BASE_DIR / "outputs" / "eda_summaries"

CHART_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

# Professional multi-colour palette
COLORS = [
    "#16A085", "#F39C12", "#E76F51",
    "#6C5CE7", "#2A9D8F", "#E84393",
    "#3498DB", "#D4A017"
]
PALETTE = COLORS
sns.set_theme(style="whitegrid", context="notebook")

plt.rcParams.update({
    "figure.facecolor": "#FAFAFC",
    "axes.facecolor": "#FAFAFC",
    "axes.titleweight": "bold",
    "axes.titlecolor": "#263238",
    "axes.labelcolor": "#455A64",
    "savefig.facecolor": "#FAFAFC"
})


def save_chart(filename):
    """Save chart and release memory."""
    plt.tight_layout()
    plt.savefig(CHART_DIR / filename, dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved:", filename)


def add_labels(ax, horizontal=False):
    """Display values on bar charts."""
    for bar in ax.patches:
        if horizontal:
            value = bar.get_width()
            y = bar.get_y() + bar.get_height() / 2
            ax.text(value, y, f" {value:,.2f}",
                    va="center", fontsize=8)
        else:
            value = bar.get_height()
            x = bar.get_x() + bar.get_width() / 2
            ax.text(x, value, f"{value:,.2f}",
                    ha="center", va="bottom", fontsize=8)


def add_bar_labels(ax, horizontal=False, decimals=0):
    """Display formatted values on bar charts."""
    for bar in ax.patches:
        if horizontal:
            value = bar.get_width()
            y = bar.get_y() + bar.get_height() / 2
            ax.text(value, y, f" {value:,.{decimals}f}",
                    va="center", fontsize=8)
        else:
            value = bar.get_height()
            x = bar.get_x() + bar.get_width() / 2
            ax.text(x, value, f"{value:,.{decimals}f}",
                    ha="center", va="bottom", fontsize=8)


# ==============================================================
# 2. LOAD CLEANED DATASET
# ==============================================================

print("\n========== EDA ANALYSIS STARTED ==========")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")
print("Dataset Shape:", df.shape)
print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Records:", df.duplicated().sum())

if df.isnull().sum().sum() != 0:
    raise ValueError("Dataset contains missing values.")

# ==============================================================
# 3. DATASET OVERVIEW
# ==============================================================

overview = pd.DataFrame({
    "Metric": [
        "Total Users",
        "Total Columns",
        "Average Age",
        "Average Sessions Per Week",
        "Average Daily Active Minutes",
        "Average Engagement Score",
        "Average Churn Risk Score"
    ],
    "Value": [
        len(df),
        df.shape[1],
        round(df["age"].mean(), 2),
        round(df["sessions_per_week"].mean(), 2),
        round(df["daily_active_minutes"].mean(), 2),
        round(df["engagement_score"].mean(), 2),
        round(df["churn_risk_score"].mean(), 3)
    ]
})

overview.to_csv(
    SUMMARY_DIR / "dataset_overview.csv",
    index=False
)

df.describe(include="all").T.to_csv(
    SUMMARY_DIR / "complete_statistical_summary.csv"
)

print("\nDataset overview saved.")


# ==============================================================
# 4. DEMOGRAPHIC ANALYSIS
# ==============================================================

print("\nCreating demographic charts...")


# 4.1 AGE DISTRIBUTION

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="age",
    bins=20,
    kde=True,
    color=COLORS[0],
    edgecolor="white"
)

plt.axvline(
    df["age"].mean(),
    color=COLORS[2],
    linestyle="--",
    linewidth=2,
    label=f"Average Age: {df['age'].mean():.1f}"
)

plt.title("Age Distribution of App Users")
plt.xlabel("Age")
plt.ylabel("Number of Users")
plt.legend()

save_chart("01_age_distribution.png")


# 4.2 GENDER DISTRIBUTION - DONUT CHART

gender_counts = df["gender"].value_counts()

gender_counts.to_csv(
    SUMMARY_DIR / "gender_distribution.csv"
)

plt.figure(figsize=(7, 6))

plt.pie(
    gender_counts,
    labels=gender_counts.index,
    autopct="%1.1f%%",
    startangle=90,
    colors=COLORS[:len(gender_counts)],
    wedgeprops={
        "width": 0.42,
        "edgecolor": "white",
        "linewidth": 2
    }
)

plt.text(
    0, 0,
    f"{len(df):,}\nUsers",
    ha="center",
    va="center",
    fontsize=13,
    fontweight="bold"
)

plt.title("Gender Composition of App Users")

save_chart("02_gender_donut.png")


# 4.3 COUNTRY DISTRIBUTION

country_counts = df["country"].value_counts().sort_values()

country_counts.to_csv(
    SUMMARY_DIR / "country_distribution.csv"
)

plt.figure(figsize=(9, 6))

ax = sns.barplot(
    x=country_counts.values,
    y=country_counts.index,
    hue=country_counts.index,
    palette=COLORS,
    legend=False
)

add_labels(ax, horizontal=True)

plt.title("Country-wise User Distribution")
plt.xlabel("Number of Users")
plt.ylabel("Country")

save_chart("03_country_distribution.png")


# 4.4 DEVICE DISTRIBUTION

device_counts = df["device_type"].value_counts()

device_counts.to_csv(
    SUMMARY_DIR / "device_distribution.csv"
)

plt.figure(figsize=(8, 5))

ax = sns.barplot(
    x=device_counts.index,
    y=device_counts.values,
    hue=device_counts.index,
    palette=COLORS,
    legend=False
)

add_labels(ax)

plt.title("App Users by Device Type")
plt.xlabel("Device Type")
plt.ylabel("Number of Users")

save_chart("04_device_distribution.png")


# ==============================================================
# 5. SUBSCRIPTION AND MARKETING ANALYSIS
# ==============================================================

print("\nCreating subscription and marketing charts...")


# 5.1 SUBSCRIPTION DISTRIBUTION

subscription_counts = df["subscription_type"].value_counts()

subscription_counts.to_csv(
    SUMMARY_DIR / "subscription_distribution.csv"
)

plt.figure(figsize=(8, 5))

ax = sns.barplot(
    x=subscription_counts.index,
    y=subscription_counts.values,
    hue=subscription_counts.index,
    palette=COLORS,
    legend=False
)

add_labels(ax)

plt.title("Subscription Type Distribution")
plt.xlabel("Subscription Type")
plt.ylabel("Number of Users")

save_chart("05_subscription_distribution.png")


# 5.2 MARKETING SOURCE DISTRIBUTION

marketing_counts = df["marketing_source"].value_counts().sort_values()

marketing_counts.to_csv(
    SUMMARY_DIR / "marketing_source_distribution.csv"
)

plt.figure(figsize=(9, 5))

ax = sns.barplot(
    x=marketing_counts.values,
    y=marketing_counts.index,
    hue=marketing_counts.index,
    palette=COLORS,
    legend=False
)

add_labels(ax, horizontal=True)

plt.title("Users by Marketing Acquisition Source")
plt.xlabel("Number of Users")
plt.ylabel("Marketing Source")

save_chart("06_marketing_source.png")


# ==============================================================
# 6. APP USAGE AND BEHAVIOUR ANALYSIS
# ==============================================================

print("\nCreating app usage charts...")

usage_columns = [
    "sessions_per_week",
    "avg_session_duration_min",
    "daily_active_minutes",
    "feature_clicks_per_session",
    "notifications_opened_per_week",
    "in_app_search_count",
    "pages_viewed_per_session"
]

# 6.1 DISTRIBUTION OF APP USAGE METRICS

fig, axes = plt.subplots(4, 2, figsize=(13, 15))

axes = axes.flatten()

for i, column in enumerate(usage_columns):

    sns.histplot(
        data=df,
        x=column,
        bins=25,
        kde=True,
        color=COLORS[i % len(COLORS)],
        edgecolor="white",
        ax=axes[i]
    )

    axes[i].set_title(
        column.replace("_", " ").title(),
        fontweight="bold"
    )

    axes[i].set_xlabel("")
    axes[i].set_ylabel("Users")

axes[-1].axis("off")

fig.suptitle(
    "App Usage Behaviour Distribution",
    fontsize=16,
    fontweight="bold"
)

fig.tight_layout()

save_chart("07_app_usage_distributions.png")


# 6.2 USAGE SUMMARY

usage_summary = df[usage_columns].agg(
    ["mean", "median", "min", "max", "std"]
).T.round(2)

usage_summary.to_csv(
    SUMMARY_DIR / "app_usage_summary.csv"
)


# ==============================================================
# 7. ENGAGEMENT ANALYSIS
# ==============================================================

print("\nCreating engagement charts...")


# 7.1 ENGAGEMENT SCORE DISTRIBUTION

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="engagement_score",
    bins=25,
    kde=True,
    color=COLORS[3],
    edgecolor="white"
)

plt.axvline(
    df["engagement_score"].mean(),
    color=COLORS[2],
    linestyle="--",
    linewidth=2,
    label=f"Mean: {df['engagement_score'].mean():.2f}"
)

plt.title("Distribution of Engagement Scores")
plt.xlabel("Engagement Score")
plt.ylabel("Number of Users")
plt.legend()

save_chart("08_engagement_distribution.png")


# 7.2 ENGAGEMENT BY COUNTRY

country_engagement = (
    df.groupby("country")["engagement_score"]
    .mean()
    .sort_values()
)

country_engagement.to_csv(
    SUMMARY_DIR / "engagement_by_country.csv"
)

plt.figure(figsize=(9, 5))

ax = sns.barplot(
    x=country_engagement.values,
    y=country_engagement.index,
    hue=country_engagement.index,
    palette=COLORS,
    legend=False
)

plt.title("Average Engagement Score by Country")
plt.xlabel("Average Engagement Score")
plt.ylabel("Country")

save_chart("09_engagement_by_country.png")


# 7.3 ENGAGEMENT BY SUBSCRIPTION

subscription_engagement = (
    df.groupby("subscription_type")["engagement_score"]
    .mean()
)

subscription_engagement.to_csv(
    SUMMARY_DIR / "engagement_by_subscription.csv"
)

plt.figure(figsize=(8, 5))

ax = sns.barplot(
    x=subscription_engagement.index,
    y=subscription_engagement.values,
    hue=subscription_engagement.index,
    palette=COLORS,
    legend=False
)

add_labels(ax)

plt.title("Average Engagement by Subscription Type")
plt.xlabel("Subscription Type")
plt.ylabel("Average Engagement Score")

save_chart("10_engagement_by_subscription.png")


# ==============================================================
# 8. CHURN RISK ANALYSIS
# ==============================================================

print("\nCreating churn risk charts...")


# 8.1 PROVIDED CHURN RISK SCORE DISTRIBUTION

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="churn_risk_score",
    bins=25,
    kde=True,
    color=COLORS[1],
    edgecolor="white"
)

plt.title("Distribution of Provided Churn Risk Scores")
plt.xlabel("Churn Risk Score")
plt.ylabel("Number of Users")

save_chart("11_churn_risk_distribution.png")


# 8.2 ENGAGEMENT VS CHURN RISK

sample_df = df.sample(
    n=min(5000, len(df)),
    random_state=42
)

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=sample_df,
    x="engagement_score",
    y="churn_risk_score",
    hue="subscription_type",
    palette=COLORS,
    alpha=0.6,
    s=30
)

plt.title("Engagement Score vs Churn Risk Score")
plt.xlabel("Engagement Score")
plt.ylabel("Churn Risk Score")

save_chart("12_engagement_vs_churn.png")


# ==============================================================
# 9. LOGIN AND APP EXPERIENCE ANALYSIS
# ==============================================================

print("\nCreating app experience charts...")


# 9.1 DAYS SINCE LAST LOGIN

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="days_since_last_login",
    bins=25,
    kde=True,
    color=COLORS[4],
    edgecolor="white"
)

plt.title("Distribution of Days Since Last Login")
plt.xlabel("Days Since Last Login")
plt.ylabel("Number of Users")

save_chart("13_login_recency.png")


# 9.2 CRASH EVENTS

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="crash_events_last_30_days",
    hue="crash_events_last_30_days",
    palette=COLORS,
    legend=False
)

plt.title("App Crash Events in Last 30 Days")
plt.xlabel("Number of Crash Events")
plt.ylabel("Number of Users")

save_chart("14_crash_events.png")


# 9.3 SUPPORT TICKETS

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="support_tickets_raised",
    hue="support_tickets_raised",
    palette=COLORS,
    legend=False
)

plt.title("Distribution of Support Tickets")
plt.xlabel("Support Tickets Raised")
plt.ylabel("Number of Users")

save_chart("15_support_tickets.png")


# ==============================================================
# 10. RATINGS ANALYSIS
# ==============================================================

print("\nCreating ratings chart...")

# Only use ratings originally submitted by users.
observed_ratings = df.loc[
    df["rating_was_missing"] == 0,
    "rating_given"
]

rating_counts = observed_ratings.value_counts().sort_index()

rating_counts.to_csv(
    SUMMARY_DIR / "observed_rating_distribution.csv"
)

plt.figure(figsize=(8, 5))

ax = sns.countplot(
    x=observed_ratings,
    hue=observed_ratings,
    palette=COLORS,
    legend=False
)

add_labels(ax)

plt.title("Distribution of Original User Ratings")
plt.xlabel("Rating")
plt.ylabel("Number of Users")

save_chart("16_original_rating_distribution.png")


# ==============================================================
# 11. CORRELATION ANALYSIS
# ==============================================================

print("\nCreating correlation heatmap...")

correlation_columns = [
    "sessions_per_week",
    "avg_session_duration_min",
    "daily_active_minutes",
    "feature_clicks_per_session",
    "notifications_opened_per_week",
    "in_app_search_count",
    "pages_viewed_per_session",
    "crash_events_last_30_days",
    "support_tickets_raised",
    "days_since_last_login",
    "ads_clicked_last_30_days",
    "content_downloads",
    "social_shares",
    "churn_risk_score",
    "engagement_score"
]

correlation_matrix = df[correlation_columns].corr()

correlation_matrix.to_csv(
    SUMMARY_DIR / "correlation_matrix.csv"
)

plt.figure(figsize=(13, 10))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="vlag",
    center=0,
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap of App Behaviour Metrics")

save_chart("17_correlation_heatmap.png")


# ==============================================================
# 12. BUSINESS SUMMARY
# ==============================================================

business_summary = {
    "Total Users": len(df),
    "Average Age": round(df["age"].mean(), 2),
    "Largest Country": df["country"].value_counts().idxmax(),
    "Most Used Device": df["device_type"].value_counts().idxmax(),
    "Most Common Subscription": df["subscription_type"].value_counts().idxmax(),
    "Largest Marketing Source": df["marketing_source"].value_counts().idxmax(),
    "Average Sessions Per Week": round(df["sessions_per_week"].mean(), 2),
    "Average Daily Active Minutes": round(df["daily_active_minutes"].mean(), 2),
    "Average Engagement Score": round(df["engagement_score"].mean(), 2),
    "Average Churn Risk Score": round(df["churn_risk_score"].mean(), 3),
    "Users With Missing Original Rating": int(df["rating_was_missing"].sum())
}

business_df = pd.DataFrame(
    list(business_summary.items()),
    columns=["Metric", "Value"]
)

business_df.to_csv(
    SUMMARY_DIR / "eda_business_summary.csv",
    index=False
)


# ------------------------------------------------------------
# 12. DEEPER BEHAVIOURAL RELATIONSHIP ANALYSIS
# ------------------------------------------------------------

print("\nCreating deeper behavioural relationship charts...")

# Use a sample for faster plotting
relationship_sample = df.sample(
    n=min(5000, len(df)),
    random_state=42
)

# Important behavioural relationships
relationships = [
    (
        "sessions_per_week",
        "avg_session_duration_min",
        "Sessions per Week",
        "Average Session Duration (Minutes)",
        "Session Frequency vs Session Duration"
    ),
    (
        "daily_active_minutes",
        "engagement_score",
        "Daily Active Minutes",
        "Engagement Score",
        "Daily Activity vs Engagement"
    ),
    (
        "feature_clicks_per_session",
        "engagement_score",
        "Feature Clicks per Session",
        "Engagement Score",
        "Feature Interaction vs Engagement"
    ),
    (
        "pages_viewed_per_session",
        "avg_session_duration_min",
        "Pages Viewed per Session",
        "Average Session Duration (Minutes)",
        "Page Views vs Session Duration"
    ),
    (
        "in_app_search_count",
        "content_downloads",
        "In-App Search Count",
        "Content Downloads",
        "Search Activity vs Content Downloads"
    ),
    (
        "days_since_last_login",
        "engagement_score",
        "Days Since Last Login",
        "Engagement Score",
        "Login Recency vs Engagement"
    )
]

fig, axes = plt.subplots(2, 3, figsize=(17, 10))
axes = axes.flatten()

for ax, relationship in zip(axes, relationships):

    x_col, y_col, x_label, y_label, title = relationship

    sns.regplot(
        data=relationship_sample,
        x=x_col,
        y=y_col,
        scatter_kws={
            "alpha": 0.25,
            "s": 15,
            "color": PALETTE[0]
        },
        line_kws={
            "color": PALETTE[2],
            "linewidth": 2
        },
        ci=None,
        ax=ax
    )

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)

fig.suptitle(
    "Relationships Between Key App Behaviour Metrics",
    fontsize=17,
    fontweight="bold",
    y=1.02
)

fig.tight_layout()
save_chart("17_key_behavioural_relationships.png")


# Save exact correlation values for selected relationships
relationship_pairs = []

for relationship in relationships:

    x_col = relationship[0]
    y_col = relationship[1]

    correlation_value = df[x_col].corr(df[y_col])

    relationship_pairs.append({
        "Feature 1": x_col,
        "Feature 2": y_col,
        "Pearson Correlation": round(correlation_value, 3)
    })

pd.DataFrame(relationship_pairs).to_csv(
    SUMMARY_DIR / "key_behavioural_relationships.csv",
    index=False
)


# ------------------------------------------------------------
# 13. TECHNICAL ISSUES AND ENGAGEMENT ANALYSIS
# ------------------------------------------------------------

print("\nAnalysing technical issues and engagement...")

technical_metrics = [
    (
        "crash_events_last_30_days",
        "Crash Events in Last 30 Days"
    ),
    (
        "support_tickets_raised",
        "Support Tickets Raised"
    )
]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, metric in zip(axes, technical_metrics):

    x_col, x_label = metric

    sns.regplot(
        data=relationship_sample,
        x=x_col,
        y="engagement_score",
        scatter_kws={
            "alpha": 0.25,
            "s": 15,
            "color": PALETTE[3]
        },
        line_kws={
            "color": PALETTE[1],
            "linewidth": 2
        },
        ci=None,
        ax=ax
    )

    ax.set_title(
        f"{x_label} vs Engagement",
        fontweight="bold"
    )
    ax.set_xlabel(x_label)
    ax.set_ylabel("Engagement Score")

fig.suptitle(
    "Technical Experience and User Engagement",
    fontsize=16,
    fontweight="bold"
)

fig.tight_layout()
save_chart("18_technical_issues_vs_engagement.png")


# ------------------------------------------------------------
# 14. USER BEHAVIOUR ACROSS DIFFERENT USER GROUPS
# ------------------------------------------------------------

print("\nComparing behaviour across user groups...")

group_columns = [
    "country",
    "device_type",
    "subscription_type",
    "marketing_source"
]

group_profile_list = []

for group_col in group_columns:

    grouped = (
        df.groupby(group_col)
        .agg(
            total_users=("user_id", "count"),
            average_sessions=("sessions_per_week", "mean"),
            average_session_duration=(
                "avg_session_duration_min", "mean"
            ),
            average_daily_active_minutes=(
                "daily_active_minutes", "mean"
            ),
            average_feature_clicks=(
                "feature_clicks_per_session", "mean"
            ),
            average_engagement=("engagement_score", "mean"),
            average_churn_risk=("churn_risk_score", "mean")
        )
        .reset_index()
        .rename(columns={group_col: "group"})
    )

    grouped.insert(0, "group_type", group_col)

    group_profile_list.append(grouped)

all_group_profiles = pd.concat(
    group_profile_list,
    ignore_index=True
)

all_group_profiles = all_group_profiles.round(2)

all_group_profiles.to_csv(
    SUMMARY_DIR / "user_group_behaviour_profiles.csv",
    index=False
)


# Create separate engagement comparison charts
for group_col, filename, title in [
    (
        "device_type",
        "19_engagement_by_device.png",
        "Average Engagement by Device Type"
    ),
    (
        "marketing_source",
        "20_engagement_by_marketing_source.png",
        "Average Engagement by Marketing Source"
    )
]:

    group_means = (
        df.groupby(group_col)["engagement_score"]
        .mean()
        .sort_values()
        .reset_index()
    )

    plt.figure(figsize=(10, 5.5))

    ax = sns.barplot(
        data=group_means,
        x="engagement_score",
        y=group_col,
        hue=group_col,
        palette=PALETTE,
        legend=False
    )

    add_bar_labels(ax, horizontal=True, decimals=2)

    plt.title(title, pad=14)
    plt.xlabel("Average Engagement Score")
    plt.ylabel(group_col.replace("_", " ").title())

    save_chart(filename)


# ------------------------------------------------------------
# 15. FINAL EDA FINDINGS SUMMARY
# ------------------------------------------------------------

print("\nPreparing additional EDA summary tables...")

# Compare average behaviour by engagement level.
# These are exploratory bands, not final K-Means clusters.

df["exploratory_engagement_band"] = pd.qcut(
    df["engagement_score"].rank(method="first"),
    q=3,
    labels=[
        "Low Engagement",
        "Moderate Engagement",
        "High Engagement"
    ]
)

engagement_profile = (
    df.groupby("exploratory_engagement_band", observed=False)
    .agg(
        total_users=("user_id", "count"),
        average_sessions=("sessions_per_week", "mean"),
        average_session_duration=(
            "avg_session_duration_min", "mean"
        ),
        average_daily_active_minutes=(
            "daily_active_minutes", "mean"
        ),
        average_feature_clicks=(
            "feature_clicks_per_session", "mean"
        ),
        average_pages_viewed=(
            "pages_viewed_per_session", "mean"
        ),
        average_days_since_login=(
            "days_since_last_login", "mean"
        ),
        average_churn_risk=("churn_risk_score", "mean")
    )
    .round(2)
)

engagement_profile.to_csv(
    SUMMARY_DIR / "exploratory_engagement_profiles.csv"
)

print("Additional behavioural analysis completed.")

# ==============================================================
# 13. COMPLETION REPORT
# ==============================================================

print("\n" + "=" * 60)
print("EDA ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nTotal Users Analysed:", len(df))
print("Total Charts Created:",
      len(list(CHART_DIR.glob("*.png"))))

print("Total Summary Files Created:",
      len(list(SUMMARY_DIR.glob("*.csv"))))

print("\nCharts Folder:")
print(CHART_DIR)

print("\nSummary Folder:")
print(SUMMARY_DIR)

print("\nAll charts saved successfully!")
print("No chart windows opened.")

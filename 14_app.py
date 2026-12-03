# ============================================================
# APP USER BEHAVIOR SEGMENTATION - STREAMLIT DASHBOARD
# File: 14_app.py
# ============================================================

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ------------------------- PAGE SETUP -------------------------
st.set_page_config(
    page_title="App User Behavior | Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUTS = BASE_DIR / "outputs"
MODELS = BASE_DIR / "models"

FEATURES = [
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
]

CLUSTER_COLORS = ["#6C63FF", "#00B8A9", "#FF9F43", "#E85D75"]
CLUSTER_NAMES = {
    0: "Cluster 0 — Crash-affected users",
    1: "Cluster 1 — Support-ticket users",
    2: "Cluster 2 — Lower page-view users",
    3: "Cluster 3 — Higher page-view users",
}

# ------------------------- LIGHT THEME -------------------------
st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(135deg, #f7f8ff 0%, #f4fbfa 100%); }
    [data-testid="stHeader"] { background: rgba(255,255,255,0); }
    .main-title { font-size: 2.25rem; font-weight: 800; color: #25264a; }
    .sub-title { color: #667085; font-size: 1rem; margin-bottom: 1.2rem; }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e8eaf4; padding: 15px;
        border-radius: 14px; box-shadow: 0 3px 12px rgba(31,41,55,.04);
    }
    div[data-testid="stTabs"] button { font-weight: 650; }
    .note { background: #fff8e8; border-left: 4px solid #f4b942;
            padding: 12px 14px; border-radius: 8px; color: #59451a; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------- DATA LOADING -------------------------
@st.cache_data(show_spinner=False)
def read_csv(path_string):
    path = Path(path_string)
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_resource(show_spinner=False)
def read_model(path_string):
    path = Path(path_string)
    if path.exists():
        return joblib.load(path)
    return None


def find_first_existing(paths):
    for path in paths:
        if path.exists():
            return path
    return None


clean_path = find_first_existing([
    OUTPUTS / "cleaned_dataset.csv",
    BASE_DIR / "cleaned_dataset.csv",
])
assignment_path = find_first_existing([
    OUTPUTS / "cluster_assignments_k4.csv",
    BASE_DIR / "cluster_assignments_k4.csv",
])

if clean_path is None or assignment_path is None:
    st.error("I could not find the required project CSV files.")
    st.markdown(
        """
        **Please check that these files exist:**
        - `outputs/cleaned_dataset.csv`
        - `outputs/cluster_assignments_k4.csv`

        Keep `14_app.py` in the main project folder, alongside the `outputs` and `models` folders.
        """
    )
    st.stop()

data = read_csv(str(clean_path))
assignments = read_csv(str(assignment_path))

if data is None or assignments is None:
    st.error("The project data could not be read. Please check the CSV files.")
    st.stop()

if "user_id" not in data.columns or "user_id" not in assignments.columns:
    st.error("The required user_id column is missing from one of the project files.")
    st.stop()

cluster_column = "cluster" if "cluster" in assignments.columns else None
if cluster_column is None:
    st.error("The cluster column is missing from cluster_assignments_k4.csv.")
    st.stop()

if "cluster" in data.columns:
    data = data.drop(columns=["cluster"])

data["user_id"] = data["user_id"].astype(str)
assignments["user_id"] = assignments["user_id"].astype(str)
df = data.merge(assignments[["user_id", "cluster"]], on="user_id", how="inner")

if df.empty:
    st.error("No users matched between the cleaned dataset and cluster assignments.")
    st.stop()

missing_features = [f for f in FEATURES if f not in df.columns]
if missing_features:
    st.error("Some model features are missing: " + ", ".join(missing_features))
    st.stop()

df["cluster"] = pd.to_numeric(df["cluster"], errors="coerce")
df = df.dropna(subset=["cluster"])
df["cluster"] = df["cluster"].astype(int)

# ------------------------- SIDEBAR -------------------------
st.sidebar.title("📱 User Segmentation")
st.sidebar.caption("K-Means • K = 4 • 50,000 app users")
page = st.sidebar.radio(
    "Navigate dashboard",
    [
        "🏠 Executive Overview",
        "📊 Analytical Questions",
        "🧩 Cluster Explorer",
        "🧠 Machine Learning Lab",
        "👤 Customer Lookup",
        "💡 Business Insights",
        "ℹ️ Project Methodology",
    ],
)
st.sidebar.markdown("---")
st.sidebar.caption("Built with Python, Pandas, Scikit-learn & Streamlit")

# ------------------------- HELPER FUNCTIONS -------------------------
def safe_mean(column):
    if column in df.columns:
        return pd.to_numeric(df[column], errors="coerce").mean()
    return np.nan


def format_number(value, decimals=1):
    if pd.isna(value):
        return "N/A"
    return f"{value:,.{decimals}f}"


def cluster_profile():
    return df.groupby("cluster")[FEATURES].mean().round(2)


def chart_bar(series, title, xlabel="", ylabel="Users", color_list=None):
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = color_list if color_list else CLUSTER_COLORS[:len(series)]
    bars = ax.bar(series.index.astype(str), series.values, color=colors)
    ax.set_title(title, fontsize=13, weight="bold", pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:,.0f}",
            (bar.get_x() + bar.get_width() / 2, height),
            ha="center", va="bottom", fontsize=9,
        )
    fig.tight_layout()
    return fig


def chart_box(column, title, ylabel=None):
    plot_data = df[["cluster", column]].copy()
    plot_data[column] = pd.to_numeric(plot_data[column], errors="coerce")
    fig, ax = plt.subplots(figsize=(8, 4))
    groups = [
        plot_data.loc[plot_data["cluster"] == c, column].dropna().values
        for c in sorted(plot_data["cluster"].unique())
    ]
    ax.boxplot(groups, labels=[str(c) for c in sorted(plot_data["cluster"].unique())],
               patch_artist=True, showfliers=False)
    ax.set_title(title, fontsize=13, weight="bold", pad=12)
    ax.set_xlabel("K-Means cluster")
    ax.set_ylabel(ylabel or column.replace("_", " ").title())
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    return fig


def observed_rating_data():
    if "rating_given" not in df.columns:
        return pd.DataFrame()
    ratings = df.copy()
    if "rating_was_missing" in ratings.columns:
        ratings = ratings[ratings["rating_was_missing"] == 0]
    ratings["rating_given"] = pd.to_numeric(ratings["rating_given"], errors="coerce")
    return ratings.dropna(subset=["rating_given"])


# ------------------------- HEADER -------------------------
st.markdown('<div class="main-title">📱 App User Behavior Segmentation</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">An interactive analytics dashboard powered by K-Means clustering (K = 4)</div>',
    unsafe_allow_html=True,
)

# ------------------------- PAGE 1: OVERVIEW -------------------------
if page == "🏠 Executive Overview":
    st.subheader("Executive snapshot")
    total_users = len(df)
    cluster_count = df["cluster"].nunique()
    avg_sessions = safe_mean("sessions_per_week")
    avg_active = safe_mean("daily_active_minutes")
    avg_pages = safe_mean("pages_viewed_per_session")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total users", f"{total_users:,}")
    k2.metric("Clusters", cluster_count)
    k3.metric("Avg. sessions / week", format_number(avg_sessions))
    k4.metric("Avg. active min / day", format_number(avg_active))
    k5.metric("Avg. pages / session", format_number(avg_pages))

    st.markdown("### How are users distributed?")
    counts = df["cluster"].value_counts().sort_index()
    left, right = st.columns([1.15, 1])
    with left:
        st.pyplot(chart_bar(counts, "Users in each K-Means cluster", ylabel="Number of users"))
    with right:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.pie(
            counts.values,
            labels=[f"Cluster {i}" for i in counts.index],
            autopct="%1.1f%%",
            startangle=90,
            colors=CLUSTER_COLORS[:len(counts)],
            wedgeprops={"width": 0.42, "edgecolor": "white"},
        )
        ax.set_title("Cluster share", fontsize=13, weight="bold")
        fig.tight_layout()
        st.pyplot(fig)

    st.markdown("### Quick observations")
    profile = cluster_profile()
    obs1, obs2 = st.columns(2)
    with obs1:
        st.info(
            f"**Cluster 0:** {counts.get(0, 0):,} users. "
            "This group has the highest average crash events (about 1.31 per user)."
        )
        st.info(
            f"**Cluster 1:** {counts.get(1, 0):,} users. "
            "Every user in this cluster has at least one recorded support ticket."
        )
    with obs2:
        st.info(
            f"**Cluster 2:** {counts.get(2, 0):,} users. "
            "This group has the lowest average pages viewed per session (about 8.29)."
        )
        st.info(
            f"**Cluster 3:** {counts.get(3, 0):,} users. "
            "This group has the highest average pages viewed per session (about 19.70)."
        )

    st.markdown(
        '<div class="note"><b>Interpretation note:</b> These are behaviour-based clusters, '
        'not proven high/low engagement or churn categories. Engagement and churn scores '
        'were very similar across all four groups.</div>',
        unsafe_allow_html=True,
    )

# ------------------------- PAGE 2: ANALYTICAL QUESTIONS -------------------------
elif page == "📊 Analytical Questions":
    st.subheader("Analyst questions — explore the dataset")
    question = st.selectbox(
        "Choose an analytical question",
        [
            "1. How are the 50,000 users distributed across clusters?",
            "2. Which cluster experiences the most app crashes?",
            "3. Which cluster raises the most support tickets?",
            "4. Which cluster explores the most pages per session?",
            "5. Are login recency patterns different across clusters?",
            "6. Do session frequency and session duration differ by cluster?",
            "7. How do daily active minutes compare across clusters?",
            "8. Are user ratings different across clusters?",
            "9. Are engagement and churn scores meaningfully different across clusters?",
        ],
    )

    st.markdown(f"### {question}")
    if question.startswith("1"):
        counts = df["cluster"].value_counts().sort_index()
        st.pyplot(chart_bar(counts, "Cluster population", ylabel="Users"))
        st.dataframe(
            pd.DataFrame({
                "Cluster": counts.index,
                "Users": counts.values,
                "Percentage": (counts.values / len(df) * 100).round(2),
            }),
            use_container_width=True,
            hide_index=True,
        )
        st.write("**Finding:** Cluster 3 is the largest group (31.02%), while Cluster 1 is the smallest (16.78%).")

    elif question.startswith("2"):
        crash = df.groupby("cluster")["crash_events_last_30_days"].mean().sort_index()
        st.pyplot(chart_bar(crash, "Average crashes in the last 30 days", ylabel="Average crashes"))
        crash_users = df.assign(has_crash=df["crash_events_last_30_days"] > 0).groupby("cluster")["has_crash"].mean() * 100
        st.dataframe(pd.DataFrame({"Cluster": crash.index, "Average crashes": crash.values.round(2),
                                   "Users with ≥1 crash (%)": crash_users.values.round(2)}),
                     use_container_width=True, hide_index=True)
        st.write("**Finding:** Cluster 0 has the highest average crash count (1.31). Investigate app stability and device compatibility.")

    elif question.startswith("3"):
        tickets = df.groupby("cluster")["support_tickets_raised"].mean().sort_index()
        st.pyplot(chart_bar(tickets, "Average support tickets raised", ylabel="Average tickets"))
        ticket_users = df.assign(has_ticket=df["support_tickets_raised"] > 0).groupby("cluster")["has_ticket"].mean() * 100
        st.dataframe(pd.DataFrame({"Cluster": tickets.index, "Average tickets": tickets.values.round(2),
                                   "Users with tickets (%)": ticket_users.values.round(2)}),
                     use_container_width=True, hide_index=True)
        st.write("**Finding:** Cluster 1 is the strongest support-related segment: all users have at least one ticket.")

    elif question.startswith("4"):
        pages = df.groupby("cluster")["pages_viewed_per_session"].mean().sort_index()
        st.pyplot(chart_bar(pages, "Average pages viewed per session", ylabel="Pages"))
        st.write("**Finding:** Cluster 3 has the highest page-view average (19.70); Cluster 2 has the lowest (8.29).")

    elif question.startswith("5"):
        st.pyplot(chart_box("days_since_last_login", "Days since last login by cluster", "Days"))
        recency = df.groupby("cluster")["days_since_last_login"].agg(["mean", "median"]).round(2)
        st.dataframe(recency, use_container_width=True)
        st.write("**Finding:** Mean recency values are close (about 21.77–22.25 days), so login recency alone does not sharply distinguish these clusters.")

    elif question.startswith("6"):
        a, b = st.columns(2)
        with a:
            st.pyplot(chart_bar(df.groupby("cluster")["sessions_per_week"].mean().sort_index(),
                                "Average sessions per week", ylabel="Sessions"))
        with b:
            st.pyplot(chart_bar(df.groupby("cluster")["avg_session_duration_min"].mean().sort_index(),
                                "Average session duration", ylabel="Minutes"))
        st.write("**Finding:** Session frequency and duration are very similar across the four clusters.")

    elif question.startswith("7"):
        active = df.groupby("cluster")["daily_active_minutes"].mean().sort_index()
        st.pyplot(chart_bar(active, "Average daily active minutes", ylabel="Minutes"))
        st.write("**Finding:** Daily active time is similar across clusters (approximately 45 minutes).")

    elif question.startswith("8"):
        ratings = observed_rating_data()
        if ratings.empty:
            st.warning("Observed rating data is not available in the expected format.")
        else:
            rating_means = ratings.groupby("cluster")["rating_given"].mean().sort_index()
            st.pyplot(chart_bar(rating_means, "Average observed user rating by cluster", ylabel="Rating (1–5)"))
            st.caption("Only originally observed ratings are included; median-imputed ratings are excluded.")
            st.dataframe(rating_means.rename("Average observed rating").round(2), use_container_width=True)
            st.write("**Finding:** Average observed ratings are approximately 3.63 across all clusters.")

    else:
        available = [c for c in ["engagement_score", "churn_risk_score"] if c in df.columns]
        if not available:
            st.warning("Engagement/churn score columns are not available.")
        else:
            score = df.groupby("cluster")[available].mean().round(3)
            st.dataframe(score, use_container_width=True)
            for col in available:
                st.pyplot(chart_bar(score[col], f"Average {col.replace('_', ' ')} by cluster", ylabel="Score"))
            st.write("**Finding:** Engagement and churn scores are nearly identical across clusters. Avoid labelling a cluster as high-engagement or high-churn-risk based on these results.")

# ------------------------- PAGE 3: CLUSTER EXPLORER -------------------------
elif page == "🧩 Cluster Explorer":
    st.subheader("Explore the behaviour of each cluster")
    selected_cluster = st.selectbox("Select cluster", sorted(df["cluster"].unique()),
                                    format_func=lambda x: CLUSTER_NAMES.get(int(x), f"Cluster {x}"))
    subset = df[df["cluster"] == selected_cluster]
    st.caption(f"{len(subset):,} users • {len(subset) / len(df) * 100:.2f}% of all users")

    metrics = [
        ("sessions_per_week", "Sessions / week"),
        ("avg_session_duration_min", "Session duration (min)"),
        ("daily_active_minutes", "Active minutes / day"),
        ("pages_viewed_per_session", "Pages / session"),
        ("crash_events_last_30_days", "Crashes / 30 days"),
        ("support_tickets_raised", "Support tickets"),
    ]
    cols = st.columns(3)
    for i, (col, label) in enumerate(metrics):
        cols[i % 3].metric(label, format_number(subset[col].mean(), 2))

    st.markdown("### Behavioural profile")
    means = df.groupby("cluster")[FEATURES].mean().round(2)
    st.dataframe(means.T.rename(columns=lambda x: f"Cluster {x}"), use_container_width=True)

    chart_feature = st.selectbox(
        "Compare clusters by feature",
        FEATURES,
        index=FEATURES.index("pages_viewed_per_session"),
        format_func=lambda x: x.replace("_", " ").title(),
    )
    st.pyplot(chart_bar(df.groupby("cluster")[chart_feature].mean().sort_index(),
                        f"Average {chart_feature.replace('_', ' ')} by cluster",
                        ylabel=chart_feature.replace("_", " ").title()))

    st.markdown("### Distribution within selected cluster")
    distribution_feature = st.selectbox(
        "Choose a distribution to inspect",
        ["pages_viewed_per_session", "days_since_last_login", "crash_events_last_30_days",
         "support_tickets_raised", "sessions_per_week", "daily_active_minutes"],
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    values = pd.to_numeric(subset[distribution_feature], errors="coerce").dropna()
    ax.hist(values, bins=25, edgecolor="white", alpha=0.9)
    ax.set_title(f"{distribution_feature.replace('_', ' ').title()} distribution — Cluster {selected_cluster}",
                 fontsize=13, weight="bold")
    ax.set_xlabel(distribution_feature.replace("_", " ").title())
    ax.set_ylabel("Number of users")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig)

# ------------------------- PAGE 4: MACHINE LEARNING -------------------------
elif page == "🧠 Machine Learning Lab":
    st.subheader("K-Means machine learning")
    st.markdown(
        """
        This project uses **unsupervised learning**. K-Means groups users by similarity across
        13 scaled behavioural features. It does not predict a labelled outcome such as churn.
        """
    )

    model_path = MODELS / "kmeans_model_k4.pkl"
    scaler_path = MODELS / "standard_scaler.pkl"
    model = read_model(str(model_path))
    scaler = read_model(str(scaler_path))

    m1, m2, m3 = st.columns(3)
    m1.metric("Algorithm", "K-Means")
    m2.metric("Chosen K", "4")
    m3.metric("Input features", "13")

    st.markdown("### Model quality — cluster validation")
    validation = pd.DataFrame({
        "K": [3, 4, 5],
        "Silhouette score": [0.0656, 0.0609, 0.0602],
        "Davies-Bouldin index": [3.3653, 3.0953, 2.9565],
        "Calinski-Harabasz score": [3316.86, 3035.81, 2764.14],
    })
    st.dataframe(validation, use_container_width=True, hide_index=True)
    st.caption("K=3 had the best silhouette and Calinski-Harabasz scores; K=5 had the best (lowest) Davies-Bouldin index. K=4 is retained as the project target specified in the project guide.")
    st.warning("The K=4 silhouette score is low (0.0609), indicating substantial overlap and weak natural separation. The model is useful for exploratory profiling, not definitive user classification.")

    st.markdown("### PCA cluster visualisation")
    pca_image = OUTPUTS / "pca_visualizations" / "pca_k4_clusters.png"
    if pca_image.exists():
        st.image(str(pca_image), caption="PCA projection of K=4 clusters (2D view)")
    else:
        st.info("PCA image not found. Expected: outputs/pca_visualizations/pca_k4_clusters.png")
    st.caption("The first two principal components explain approximately 15.74% of the variance. The 2D projection shows substantial overlap.")

    st.markdown("### Assign a cluster to a new user")
    st.write("Enter behavioural values below. The saved StandardScaler and K=4 K-Means model will assign the nearest cluster.")
    if model is None or scaler is None:
        st.error("Saved ML files not found. Expected models/kmeans_model_k4.pkl and models/standard_scaler.pkl.")
    else:
        defaults = {
            "sessions_per_week": 8.0,
            "avg_session_duration_min": 13.0,
            "daily_active_minutes": 45.0,
            "feature_clicks_per_session": 12.0,
            "notifications_opened_per_week": 5.0,
            "in_app_search_count": 4.0,
            "pages_viewed_per_session": 12.0,
            "days_since_last_login": 22.0,
            "content_downloads": 3.0,
            "social_shares": 2.0,
            "ads_clicked_last_30_days": 1.0,
            "crash_events_last_30_days": 0.0,
            "support_tickets_raised": 0.0,
        }
        with st.form("new_user_form"):
            form_cols = st.columns(3)
            values = {}
            for i, feature in enumerate(FEATURES):
                with form_cols[i % 3]:
                    values[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        min_value=0.0,
                        value=float(defaults[feature]),
                        step=1.0,
                    )
            submitted = st.form_submit_button("🔍 Assign user to a cluster", use_container_width=True)
        if submitted:
            input_df = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
            try:
                scaled_input = scaler.transform(input_df)
                predicted_cluster = int(model.predict(scaled_input)[0])
                st.success(f"Model assigned this user to Cluster {predicted_cluster}.")
                st.info(CLUSTER_NAMES.get(predicted_cluster, f"Cluster {predicted_cluster}"))
                st.caption("This is a cluster assignment, not a churn prediction or a guarantee of future behaviour.")
            except Exception as exc:
                st.error(f"Prediction could not be completed: {exc}")

# ------------------------- PAGE 5: CUSTOMER LOOKUP -------------------------
elif page == "👤 Customer Lookup":
    st.subheader("Find an individual customer")
    user_id = st.text_input("Enter a user ID")
    if user_id.strip():
        match = df[df["user_id"].str.casefold() == user_id.strip().casefold()]
        if match.empty:
            st.warning("No matching user ID was found. Check the ID and try again.")
        else:
            row = match.iloc[0]
            cluster_id = int(row["cluster"])
            st.success(f"Customer belongs to Cluster {cluster_id}.")
            st.info(CLUSTER_NAMES.get(cluster_id, f"Cluster {cluster_id}"))
            show_cols = ["user_id", "cluster"] + [c for c in FEATURES if c in df.columns]
            extra_cols = [c for c in ["engagement_score", "churn_risk_score", "subscription_type",
                                      "device_type", "country"] if c in df.columns]
            st.dataframe(row[show_cols + extra_cols].to_frame("Customer value"), use_container_width=True)
            st.caption("Cluster assignment comes from the saved K=4 project results.")

    st.markdown("### Download customer lists")
    list_folder = OUTPUTS / "cluster_user_lists"
    if list_folder.exists():
        files = sorted(list_folder.glob("cluster_*_users.csv"))
        if files:
            for file in files:
                st.download_button(
                    f"Download {file.stem.replace('_', ' ').title()}",
                    data=file.read_bytes(),
                    file_name=file.name,
                    mime="text/csv",
                )
        else:
            st.info("No cluster user-list CSV files were found in outputs/cluster_user_lists.")
    else:
        st.info("Customer list folder not found: outputs/cluster_user_lists")

# ------------------------- PAGE 6: BUSINESS INSIGHTS -------------------------
elif page == "💡 Business Insights":
    st.subheader("Business insights and recommended actions")
    action_map = {
        0: ("App stability & crash investigation",
            "Cluster 0 averages about 1.31 crashes per user in the last 30 days.",
            "Investigate crash logs, app versions and device compatibility; prioritise stability testing."),
        1: ("Support experience improvement",
            "All users in Cluster 1 have at least one support ticket; average tickets are about 1.11.",
            "Review recurring complaint categories, resolution time and support journey friction."),
        2: ("Content discovery & navigation",
            "Cluster 2 has the lowest average pages viewed per session (about 8.29), with no recorded crashes or support tickets in the cluster profile.",
            "Test content discovery, search relevance and navigation improvements; measure whether page exploration changes."),
        3: ("Understand popular journeys & re-engagement",
            "Cluster 3 has the highest average pages viewed per session (about 19.70).",
            "Study popular navigation paths and test relevant follow-up content or re-engagement prompts."),
    }
    for cid in sorted(action_map):
        title, evidence, action = action_map[cid]
        with st.expander(f"Cluster {cid} — {title}", expanded=(cid == 0)):
            st.write("**Data observation:** " + evidence)
            st.write("**Suggested business action:** " + action)
    st.markdown(
        '<div class="note"><b>Important:</b> Recommendations are hypotheses based on observed patterns. '
        'The clustering analysis does not prove that these behaviours cause satisfaction, churn, or revenue changes.</div>',
        unsafe_allow_html=True,
    )

# ------------------------- PAGE 7: METHODOLOGY -------------------------
elif page == "ℹ️ Project Methodology":
    st.subheader("Project methodology")
    steps = [
        ("01", "Data understanding", "50,000 app-user records and 25 original columns."),
        ("02", "Data cleaning", "Duplicates checked, categorical whitespace cleaned, missing values imputed, and missing-rating flag retained."),
        ("03", "Feature selection", "13 behavioural features selected; user_id kept only for identification."),
        ("04", "Feature scaling", "StandardScaler applied before distance-based K-Means."),
        ("05", "Model selection", "Elbow method examined K=2 to K=10; K=3, K=4 and K=5 were compared."),
        ("06", "Clustering", "K-Means model trained with K=4 as required by the project guide."),
        ("07", "Profiling", "Cluster-level behavioural profiles and user-level cluster lists created."),
        ("08", "PCA", "Two-dimensional PCA projection used to inspect cluster overlap."),
        ("09", "Business interpretation", "Observed patterns translated into practical product and customer-experience actions."),
    ]
    for number, title, detail in steps:
        st.markdown(f"**{number} · {title}**  \n{detail}")
    st.markdown("### Features used by K-Means")
    st.write(", ".join(FEATURES))
    st.markdown("### Important modelling decisions")
    st.write("- `user_id` is an identifier and is not used as a clustering feature.")
    st.write("- `engagement_score` and `churn_risk_score` are excluded from model inputs and used only for post-cluster review.")
    st.write("- Median-imputed ratings are not treated as genuine user feedback; rating analysis uses originally observed ratings only.")
    st.write("- Cluster numbers are labels, not rankings. Cluster 0 is not automatically better than Cluster 3.")
    st.write("- K-Means is unsupervised: this dashboard assigns clusters; it does not predict churn.")

# ------------------------- FOOTER -------------------------
st.markdown("---")
st.caption("App User Behavior Segmentation • K-Means (K=4) • Exploratory decision-support dashboard")

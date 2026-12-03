
import pandas as pd
import os

# --------------------------------------------------
# STEP 1: LOAD CLUSTER ASSIGNMENTS
# --------------------------------------------------

print("Loading K=4 customer cluster assignments...")

df = pd.read_csv("outputs/cluster_assignments_k4.csv")

print("Total users:", len(df))
print("Total clusters:", df["cluster"].nunique())

# --------------------------------------------------
# STEP 2: CREATE OUTPUT FOLDER
# --------------------------------------------------

output_folder = "outputs/cluster_user_lists"

os.makedirs(output_folder, exist_ok=True)

# --------------------------------------------------
# STEP 3: EXTRACT USERS FROM EACH CLUSTER
# --------------------------------------------------

print("\nExtracting individual cluster user lists...")

for cluster in sorted(df["cluster"].unique()):

    cluster_users = df.loc[
        df["cluster"] == cluster,
        ["user_id", "cluster"]
    ].copy()

    filename = f"cluster_{cluster}_users.csv"

    filepath = os.path.join(output_folder, filename)

    cluster_users.to_csv(filepath, index=False)

    print(
        f"Cluster {cluster}: "
        f"{len(cluster_users)} users saved"
    )

# --------------------------------------------------
# STEP 4: CREATE CLUSTER SUMMARY
# --------------------------------------------------

summary = (
    df.groupby("cluster")
    .agg(user_count=("user_id", "count"))
    .reset_index()
)

summary["percentage"] = (
    summary["user_count"] / len(df) * 100
).round(2)

summary.to_csv(
    os.path.join(output_folder, "cluster_user_summary.csv"),
    index=False
)

print("\nCLUSTER USER SUMMARY:")
print(summary.to_string(index=False))

# --------------------------------------------------
# STEP 5: VALIDATE CUSTOMER ASSIGNMENTS
# --------------------------------------------------

print("\nVALIDATION:")

print("Total extracted users:", summary["user_count"].sum())

print(
    "Unique user IDs:",
    df["user_id"].nunique()
)

print(
    "Missing user IDs:",
    df["user_id"].isna().sum()
)

print(
    "Users assigned to multiple clusters:",
    df["user_id"].duplicated().sum()
)

# --------------------------------------------------
# STEP 6: COMPLETION
# --------------------------------------------------

print("\n" + "=" * 55)
print("CUSTOMER-LEVEL CLUSTER IDENTIFICATION COMPLETED")
print("=" * 55)

print("\nFiles saved in:", output_folder)

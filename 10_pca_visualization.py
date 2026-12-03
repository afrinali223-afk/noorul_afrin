
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import os

# --------------------------------------------------
# STEP 1: LOAD SCALED DATA AND CLUSTER ASSIGNMENTS
# --------------------------------------------------

print("Loading scaled features and K=4 cluster assignments...")

scaled_df = pd.read_csv("outputs/scaled_features.csv")
cluster_df = pd.read_csv("outputs/cluster_assignments_k4.csv")

features = scaled_df.drop(columns=["user_id"])
cluster_labels = cluster_df["cluster"]

print("Users loaded:", len(features))
print("Features used:", features.shape[1])

# --------------------------------------------------
# STEP 2: APPLY PCA
# --------------------------------------------------

print("\nApplying Principal Component Analysis...")

pca = PCA(n_components=2)

pca_data = pca.fit_transform(features)

pca_df = pd.DataFrame(
    pca_data,
    columns=["Principal Component 1", "Principal Component 2"]
)

pca_df["cluster"] = cluster_labels.values

# --------------------------------------------------
# STEP 3: EXPLAINED VARIANCE
# --------------------------------------------------

explained_variance = pca.explained_variance_ratio_

print("\nExplained Variance:")
print("Principal Component 1:",
      round(explained_variance[0] * 100, 2), "%")

print("Principal Component 2:",
      round(explained_variance[1] * 100, 2), "%")

print("Total Explained Variance:",
      round(sum(explained_variance) * 100, 2), "%")

# --------------------------------------------------
# STEP 4: CREATE PCA VISUALISATION
# --------------------------------------------------

print("\nCreating PCA scatter plot...")

os.makedirs("outputs/pca_visualizations", exist_ok=True)

plt.figure(figsize=(10, 7))

for cluster in sorted(pca_df["cluster"].unique()):

    cluster_data = pca_df[pca_df["cluster"] == cluster]

    plt.scatter(
        cluster_data["Principal Component 1"],
        cluster_data["Principal Component 2"],
        label=f"Cluster {cluster}",
        alpha=0.45,
        s=12
    )

plt.title("PCA Visualisation of K-Means Clusters (K=4)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    "outputs/pca_visualizations/pca_k4_clusters.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# STEP 5: SAVE PCA DATA
# --------------------------------------------------

pca_df.to_csv(
    "outputs/pca_visualizations/pca_coordinates_k4.csv",
    index=False
)

variance_df = pd.DataFrame({
    "Principal_Component": [
        "Principal Component 1",
        "Principal Component 2"
    ],
    "Explained_Variance_Percentage":
        explained_variance * 100
})

variance_df.to_csv(
    "outputs/pca_visualizations/pca_explained_variance.csv",
    index=False
)

# --------------------------------------------------
# STEP 6: COMPLETION
# --------------------------------------------------

print("\n" + "=" * 55)
print("PCA VISUALISATION COMPLETED SUCCESSFULLY")
print("=" * 55)

print("\nFiles saved:")
print("1. outputs/pca_visualizations/pca_k4_clusters.png")
print("2. outputs/pca_visualizations/pca_coordinates_k4.csv")
print("3. outputs/pca_visualizations/pca_explained_variance.csv")

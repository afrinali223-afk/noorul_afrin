
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.cluster import KMeans

# ============================================================
# PROJECT 4: APP USER BEHAVIOUR SEGMENTATION
# STEP 5: ELBOW METHOD
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "outputs" / "scaled_features.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------
# 1. Load scaled dataset
# ------------------------------------------------------------

print("\nLoading scaled dataset...")

df = pd.read_csv(INPUT_FILE)

print("Dataset loaded:", df.shape)

# Exclude user_id from clustering
X = df.drop(columns=["user_id"])

# ------------------------------------------------------------
# 2. Calculate WCSS for different K values
# ------------------------------------------------------------

print("\nCalculating WCSS using K-Means...")

k_values = range(2, 11)
wcss_values = []

for k in k_values:

    print(f"Testing K = {k}...")

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X)

    wcss_values.append(kmeans.inertia_)

# ------------------------------------------------------------
# 3. Save Elbow Method results
# ------------------------------------------------------------

elbow_results = pd.DataFrame({
    "Number_of_Clusters_K": list(k_values),
    "WCSS": wcss_values
})

csv_path = OUTPUT_DIR / "elbow_method_results.csv"

elbow_results.to_csv(
    csv_path,
    index=False
)

# ------------------------------------------------------------
# 4. Create Elbow Method chart
# ------------------------------------------------------------

print("\nCreating Elbow Method chart...")

plt.figure(figsize=(10, 6))

plt.plot(
    list(k_values),
    wcss_values,
    marker="o",
    linewidth=2,
    markersize=8,
    color="#16A085"
)

plt.title(
    "Elbow Method for Optimal Number of Clusters",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Number of Clusters (K)", fontsize=11)
plt.ylabel("WCSS (Within-Cluster Sum of Squares)", fontsize=11)

plt.xticks(list(k_values))
plt.grid(alpha=0.3)
plt.tight_layout()

chart_path = OUTPUT_DIR / "elbow_method.png"

plt.savefig(
    chart_path,
    dpi=220,
    bbox_inches="tight"
)

plt.close()

# ------------------------------------------------------------
# 5. Display results
# ------------------------------------------------------------

print("\nWCSS Results:")
print(elbow_results.to_string(index=False))

print("\n" + "=" * 55)
print("ELBOW METHOD ANALYSIS COMPLETED")
print("=" * 55)

print("\nSaved files:")
print("1.", csv_path)
print("2.", chart_path)

print("\nInspect the Elbow Method chart before choosing K.")

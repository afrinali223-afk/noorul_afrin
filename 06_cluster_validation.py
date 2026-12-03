
import pandas as pd
from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

# ============================================================
# PROJECT 4: APP USER BEHAVIOUR SEGMENTATION
# STEP 6: CLUSTER COUNT VALIDATION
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

X = df.drop(columns=["user_id"])

print("Dataset loaded:", X.shape)

# ------------------------------------------------------------
# 2. Compare candidate cluster counts
# ------------------------------------------------------------

candidate_k_values = [3, 4, 5]
results = []

for k in candidate_k_values:

    print(f"\nTraining K-Means with K = {k}...")

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X)

    print("Calculating evaluation metrics...")

    silhouette = silhouette_score(
        X,
        labels,
        sample_size=5000,
        random_state=42
    )

    davies_bouldin = davies_bouldin_score(
        X,
        labels
    )

    calinski_harabasz = calinski_harabasz_score(
        X,
        labels
    )

    results.append({
        "K": k,
        "WCSS": model.inertia_,
        "Silhouette_Score": silhouette,
        "Davies_Bouldin_Score": davies_bouldin,
        "Calinski_Harabasz_Score": calinski_harabasz
    })

# ------------------------------------------------------------
# 3. Save evaluation results
# ------------------------------------------------------------

results_df = pd.DataFrame(results)

output_path = OUTPUT_DIR / "cluster_validation_results.csv"

results_df.to_csv(output_path, index=False)

# ------------------------------------------------------------
# 4. Display results
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("CLUSTER COUNT VALIDATION RESULTS")
print("=" * 65)

print(results_df.round(4).to_string(index=False))

print("\nSaved:", output_path)

print("\nValidation completed successfully!")

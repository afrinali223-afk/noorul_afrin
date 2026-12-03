
import pandas as pd
import os

print("LOADING PROJECT EVALUATION RESULTS")
print("-" * 55)

# --------------------------------------------------
# STEP 1: LOAD EXISTING RESULTS
# --------------------------------------------------

validation = pd.read_csv(
    "outputs/cluster_validation_results.csv"
)

cluster_sizes = pd.read_csv(
    "outputs/cluster_sizes_k4.csv"
)

pca_variance = pd.read_csv(
    "outputs/pca_visualizations/pca_explained_variance.csv"
)

business_profiles = pd.read_csv(
    "outputs/business_insights/cluster_business_profiles_k4.csv"
)

# --------------------------------------------------
# STEP 2: EXTRACT K=4 VALIDATION RESULTS
# --------------------------------------------------

k4 = validation[validation["K"] == 4]

if k4.empty:
    raise ValueError("K=4 validation results not found.")

k4 = k4.iloc[0]

# --------------------------------------------------
# STEP 3: PCA SUMMARY
# --------------------------------------------------

total_pca_variance = (
    pca_variance["Explained_Variance_Percentage"].sum()
)

# --------------------------------------------------
# STEP 4: CREATE EVALUATION SUMMARY
# --------------------------------------------------

evaluation = [
    {
        "evaluation_area": "Data Quality and Preprocessing",
        "weight_percentage": 20,
        "result": "50000 records processed; 0 missing values after cleaning",
        "assessment": "Preprocessing completed successfully"
    },
    {
        "evaluation_area": "Feature Selection and Scaling",
        "weight_percentage": 15,
        "result": "13 behavioural features scaled using StandardScaler",
        "assessment": "Feature selection and scaling completed"
    },
    {
        "evaluation_area": "Cluster Quality and Separation",
        "weight_percentage": 25,
        "result": (
            f"Silhouette: {k4['Silhouette_Score']:.4f}; "
            f"Davies-Bouldin: {k4['Davies_Bouldin_Score']:.4f}; "
            f"Calinski-Harabasz: {k4['Calinski_Harabasz_Score']:.2f}"
        ),
        "assessment": "Weak cluster separation; substantial overlap"
    },
    {
        "evaluation_area": "Cluster Interpretability",
        "weight_percentage": 15,
        "result": "Four clusters identified and profiled",
        "assessment": "Clusters have identifiable activity and support patterns, but similar engagement and churn scores"
    },
    {
        "evaluation_area": "Business Relevance and Actionability",
        "weight_percentage": 15,
        "result": "Four customer action recommendations generated",
        "assessment": "Technical stability, support, content discovery and re-engagement opportunities identified"
    },
    {
        "evaluation_area": "Scalability and Performance",
        "weight_percentage": 10,
        "result": "K-Means applied to 50000 users and 13 features",
        "assessment": "Model completed successfully on the available dataset"
    }
]

evaluation_df = pd.DataFrame(evaluation)

# --------------------------------------------------
# STEP 5: PRINT CLUSTER AND PCA RESULTS
# --------------------------------------------------

print("\nK=4 CLUSTER SIZE SUMMARY:")
print(cluster_sizes.to_string(index=False))

print("\nPCA EXPLAINED VARIANCE:")
print(pca_variance.to_string(index=False))

print(
    "\nTotal variance explained by two PCA components:",
    round(total_pca_variance, 2), "%"
)

# --------------------------------------------------
# STEP 6: PRINT FINAL EVALUATION
# --------------------------------------------------

print("\nPROJECT EVALUATION SUMMARY:")
print(evaluation_df.to_string(index=False))

# --------------------------------------------------
# STEP 7: SAVE EVALUATION
# --------------------------------------------------

os.makedirs("outputs/project_evaluation", exist_ok=True)

evaluation_df.to_csv(
    "outputs/project_evaluation/project_evaluation_summary.csv",
    index=False
)

print("\n" + "=" * 55)
print("PROJECT EVALUATION COMPLETED")
print("=" * 55)

print(
    "\nSaved: outputs/project_evaluation/"
    "project_evaluation_summary.csv"
)


# =====================================================
# PROJECT 4: APP USER BEHAVIOR SEGMENTATION
# TASK 1: DATASET UNDERSTANDING
# =====================================================

# Step 1: Import Libraries

import pandas as pd
import numpy as np
from pathlib import Path

from pathlib import Path

BASE_DIR = Path(r"C:\Users\acer\OneDrive\Documents\project4-app behaviour")
#
# Step 2: Load Dataset

file_path = r"C:\Users\acer\OneDrive\Documents\project4-app behaviour\app_user_behavior_dataset.csv"

df = pd.read_csv(file_path)


# Step 3: Display First 5 Records

print("\n1. FIRST FIVE RECORDS")
print(df.head())

# Step 4: Check Dataset Dimensions

print("\n2. DATASET DIMENSIONS")
print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

# Step 5: Check Column Names

print("\n3. COLUMN NAMES")
print(df.columns.tolist())

# Step 6: Check Data Types

print("\n4. DATA TYPES")
print(df.dtypes)

# Step 7: Dataset Information

print("\n5. DATASET INFORMATION")
df.info()

# Step 8: Statistical Summary

print("\n6. STATISTICAL SUMMARY")
print(df.describe(include="all").T)

# Step 9: Check Missing Values

print("\n7. MISSING VALUES")
print(df.isnull().sum())

# Step 10: Check Duplicate Records

print("\n8. DUPLICATE RECORDS")
print("Total Duplicates:", df.duplicated().sum())

# Step 11: Check Unique User IDs

print("\n9. UNIQUE USER IDS")
print("Unique Users:", df["user_id"].nunique())

print("\n========== DATASET UNDERSTANDING COMPLETED ==========")


# ==========================================================
# 10. DATA QUALITY CHECK
# ==========================================================

print("\n========== DATA QUALITY CHECK ==========")

# 1. Missing Values
print("\n1. MISSING VALUE ANALYSIS")

missing_values = df.isnull().sum()

print(missing_values[missing_values > 0])

print("\nTotal Missing Values:", df.isnull().sum().sum())


# 2. Duplicate Records
print("\n2. DUPLICATE RECORD CHECK")

print("Duplicate Rows:", df.duplicated().sum())


# 3. Duplicate User IDs
print("\n3. DUPLICATE USER ID CHECK")

print("Duplicate User IDs:", df["user_id"].duplicated().sum())


# 4. Invalid Age Check
print("\n4. AGE VALIDATION")

print("Minimum Age:", df["age"].min())
print("Maximum Age:", df["age"].max())

print("Invalid Age Records:",
      ((df["age"] <= 0) | (df["age"] > 100)).sum())


# 5. Numerical Outlier Check using IQR
print("\n5. OUTLIER ANALYSIS")

numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

# User ID is an identifier, not a behavioural measurement
numeric_columns.remove("user_id")

for column in numeric_columns:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = ((df[column] < lower_limit) |
                (df[column] > upper_limit)).sum()

    print(f"{column}: {outliers} potential outliers")


# 6. Categorical Value Check
print("\n6. CATEGORICAL VALUE ANALYSIS")

categorical_columns = df.select_dtypes(
    include=["object", "str", "category"]
).columns

for column in categorical_columns:

    print(f"\n{column}")
    print(df[column].value_counts(dropna=False))


print("\n========== DATA QUALITY CHECK COMPLETED ==========")

# ==========================================================
# 11. DATA CLEANING AND PREPROCESSING
# ==========================================================

print("\n========== DATA CLEANING STARTED ==========")

# Create a copy of the original dataset
cleaned_df = df.copy()

# ----------------------------------------------------------
# 1. REMOVE DUPLICATE RECORDS
# ----------------------------------------------------------

cleaned_df.drop_duplicates(inplace=True)

# User IDs must uniquely identify users
if cleaned_df["user_id"].isnull().any():
    raise ValueError("Missing User IDs found. Manual investigation required.")

cleaned_df.drop_duplicates(
    subset="user_id",
    keep="first",
    inplace=True
)

print("\nDuplicate records removed.")


# ----------------------------------------------------------
# 2. CLEAN CATEGORICAL VALUES
# ----------------------------------------------------------

categorical_columns = cleaned_df.select_dtypes(
    include=["object", "str", "category"]
).columns

for column in categorical_columns:
    cleaned_df[column] = cleaned_df[column].str.strip()

print("Categorical values standardized.")


# ----------------------------------------------------------
# 3. HANDLE MISSING VALUES
# ----------------------------------------------------------

print("\nMissing values before cleaning:")
print(cleaned_df.isnull().sum()[cleaned_df.isnull().sum() > 0])

# Preserve missing-rating information
if "rating_given" in cleaned_df.columns:
    cleaned_df["rating_was_missing"] = (
        cleaned_df["rating_given"].isnull().astype(int)
    )

# Numerical columns: replace missing values with median
numeric_columns = cleaned_df.select_dtypes(
    include=np.number
).columns.tolist()

for column in numeric_columns:

    if column == "user_id":
        continue

    if cleaned_df[column].isnull().any():
        median_value = cleaned_df[column].median()
        cleaned_df[column] = cleaned_df[column].fillna(median_value)

# Categorical columns: replace missing values with mode
categorical_columns = cleaned_df.select_dtypes(
    include=["object", "str", "category"]
).columns

for column in categorical_columns:

    if cleaned_df[column].isnull().any():
        mode_value = cleaned_df[column].mode()

        if not mode_value.empty:
            cleaned_df[column] = cleaned_df[column].fillna(
                mode_value.iloc[0]
            )
        else:
            raise ValueError(
                f"Cannot determine a valid replacement for {column}"
            )

print("\nMissing values handled.")


# ----------------------------------------------------------
# 4. VALIDATE RATING VALUES
# ----------------------------------------------------------

if "rating_given" in cleaned_df.columns:

    invalid_ratings = ~cleaned_df["rating_given"].between(1, 5)

    print("\nInvalid rating records:", invalid_ratings.sum())

    if invalid_ratings.any():
        raise ValueError(
            "Rating values outside the expected 1–5 range found."
        )


# ----------------------------------------------------------
# 5. VERIFY DATA QUALITY AFTER CLEANING
# ----------------------------------------------------------

print("\n========== CLEANING VALIDATION ==========")

print("Final Dataset Shape:", cleaned_df.shape)

print("Total Missing Values:",
      cleaned_df.isnull().sum().sum())

print("Duplicate Records:",
      cleaned_df.duplicated().sum())

print("Duplicate User IDs:",
      cleaned_df["user_id"].duplicated().sum())

print("Missing Rating Indicators:")
print(cleaned_df["rating_was_missing"].value_counts())


# ----------------------------------------------------------
# 6. SAVE CLEANED DATASET
# ----------------------------------------------------------

output_dir = BASE_DIR / "outputs"
output_dir.mkdir(exist_ok=True)

output_path = output_dir / "cleaned_dataset.csv"

cleaned_df.to_csv(output_path, index=False)

print("\nCleaned dataset saved successfully!")
print("Saved Location:", output_path)

print("\n========== DATA CLEANING COMPLETED ==========")
print("Project folder exists:", BASE_DIR.exists())
import os

print("Dataset exists:", os.path.exists(file_path))
# ==========================================================
# 12. LOAD CLEANED DATASET FOR EDA
# ==========================================================

print("\n========== EDA STARTED ==========")

eda_df = pd.read_csv(output_path)

print("Cleaned Dataset Loaded Successfully!")
print("Dataset Shape:", eda_df.shape)

print("\nFirst Five Records:")
print(eda_df.head())
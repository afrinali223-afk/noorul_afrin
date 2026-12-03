
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import joblib

# ============================================================
# PROJECT 4: APP USER BEHAVIOUR SEGMENTATION
# STEP 4: FEATURE SCALING
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "outputs" / "selected_features.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------
# 1. Load selected features
# ------------------------------------------------------------

print("\nLoading selected features...")

df = pd.read_csv(INPUT_FILE)

print("Dataset loaded:", df.shape)

# Keep user IDs separate
user_ids = df["user_id"].copy()

features = df.drop(columns=["user_id"])

# ------------------------------------------------------------
# 2. Validate feature data
# ------------------------------------------------------------

if features.isnull().sum().sum() > 0:
    raise ValueError("Missing values found!")

if not np.isfinite(features.to_numpy()).all():
    raise ValueError("Infinite values found!")

# ------------------------------------------------------------
# 3. Apply StandardScaler
# ------------------------------------------------------------

print("\nApplying StandardScaler...")

scaler = StandardScaler()

scaled_array = scaler.fit_transform(features)

scaled_df = pd.DataFrame(
    scaled_array,
    columns=features.columns
)

# ------------------------------------------------------------
# 4. Verify scaling results
# ------------------------------------------------------------

print("\nChecking scaled feature statistics...")

print("\nFeature means:")
print(scaled_df.mean().round(4))

print("\nFeature standard deviations:")
print(scaled_df.std(ddof=0).round(4))

# ------------------------------------------------------------
# 5. Save scaled dataset
# ------------------------------------------------------------

scaled_df.insert(0, "user_id", user_ids)

scaled_path = OUTPUT_DIR / "scaled_features.csv"

scaled_df.to_csv(
    scaled_path,
    index=False
)

# ------------------------------------------------------------
# 6. Save fitted scaler
# ------------------------------------------------------------

scaler_path = MODEL_DIR / "standard_scaler.pkl"

joblib.dump(scaler, scaler_path)

# ------------------------------------------------------------
# 7. Completion summary
# ------------------------------------------------------------

print("\n" + "=" * 55)
print("FEATURE SCALING COMPLETED SUCCESSFULLY")
print("=" * 55)

print("\nTotal users:", len(scaled_df))
print("Scaled features:", len(features.columns))
print("Missing values:", scaled_df.isnull().sum().sum())

print("\nSaved files:")
print("1.", scaled_path)
print("2.", scaler_path)

print("\nFeature scaling completed!")

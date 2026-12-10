
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# --------------------------------
# 1. Set project paths
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_FILE = BASE_DIR / "data" / "raw" / "bank_marketing.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------
# 2. Load dataset
# --------------------------------

df = pd.read_csv(RAW_FILE)

print("Original dataset:", df.shape)

# --------------------------------
# 3. Check and handle duplicates
# --------------------------------

print("Exact duplicate rows:", df.duplicated().sum())

# Preserve records because there is no unique
# customer ID to confirm duplicate identities.

# --------------------------------
# 4. Remove unsuitable features
# --------------------------------

excluded_columns = [
    "duration",
    "contact",
    "day",
    "month",
    "campaign",
    "pdays"
]
# Remove only columns that actually exist
existing_columns = [
    col for col in excluded_columns
    if col in df.columns
]

df = df.drop(columns=existing_columns)

print("Removed columns:", existing_columns)
print("Remaining columns:", df.columns.tolist())

# --------------------------------
# 5. Separate features and target
# --------------------------------

X = df.drop(columns=["y"])
y = df["y"].map({"no": 0, "yes": 1})

if y.isnull().any():
    raise ValueError("Unexpected target values found.")

print("\nSelected features:", X.columns.tolist())

# --------------------------------
# 6. Identify column types
# --------------------------------

numeric_features = [
    "age",
    "balance",
    "previous"
]

categorical_features = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "poutcome"
]

# --------------------------------
# 7. Split training and testing data
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])

# --------------------------------
# 8. Numerical preprocessing
# --------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# --------------------------------
# 9. Categorical preprocessing
# --------------------------------

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# --------------------------------
# 10. Combine preprocessing
# --------------------------------

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Fit ONLY on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Apply learned transformations to test data
X_test_processed = preprocessor.transform(X_test)

# --------------------------------
# 11. Save processed data
# --------------------------------

feature_names = preprocessor.get_feature_names_out()

X_train_df = pd.DataFrame(
    X_train_processed,
    columns=feature_names
)

X_test_df = pd.DataFrame(
    X_test_processed,
    columns=feature_names
)

X_train_df.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
X_test_df.to_csv(PROCESSED_DIR / "X_test.csv", index=False)

y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False)

# Save preprocessing object
joblib.dump(
    preprocessor,
    MODEL_DIR / "preprocessor.joblib"
)

# --------------------------------
# 12. Display final information
# --------------------------------

print("\nPreprocessing completed successfully!")

print("Training data shape:", X_train_processed.shape)
print("Testing data shape:", X_test_processed.shape)

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True) * 100)

print("\nSaved files in:", PROCESSED_DIR)

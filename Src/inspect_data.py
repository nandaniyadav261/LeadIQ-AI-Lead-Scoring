
import pandas as pd
from pathlib import Path

# 1. Locate dataset
BASE_DIR = Path(__file__).resolve().parent.parent

file_path = BASE_DIR / "data" / "raw" / "bank_marketing.csv"

# 2. Load dataset
df = pd.read_csv(file_path)

# 3. Display dataset shape
print("\n--- DATASET SHAPE ---")
print(df.shape)

# 4. Display first five records
print("\n--- FIRST FIVE RECORDS ---")
print(df.head())

# 5. Display column names
print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

# 6. Display data types
print("\n--- DATA TYPES ---")
print(df.dtypes)

# 7. Check missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# 8. Check duplicate records
print("\n--- DUPLICATE RECORDS ---")
print(df.duplicated().sum())

# 9. Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe(include="all"))

# 10. Target distribution
print("\n--- TARGET DISTRIBUTION ---")
print(df["y"].value_counts())

print("\n--- TARGET PERCENTAGE ---")
print(df["y"].value_counts(normalize=True) * 100)

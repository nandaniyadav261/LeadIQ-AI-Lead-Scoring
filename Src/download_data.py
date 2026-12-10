
from ucimlrepo import fetch_ucirepo
import pandas as pd
from pathlib import Path

# Get project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Create raw data folder
DATA_DIR = BASE_DIR / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading dataset...")

# Download UCI dataset
bank_marketing = fetch_ucirepo(id=222)

# Extract features and target
X = bank_marketing.data.features
y = bank_marketing.data.targets

# Combine data
df = pd.concat([X, y], axis=1)

# Save as CSV
file_path = DATA_DIR / "bank_marketing.csv"

df.to_csv(file_path, index=False)

print("Dataset downloaded successfully!")
print("Shape:", df.shape)
print(df.head())

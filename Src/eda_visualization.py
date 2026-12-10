
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent

file_path = BASE_DIR / "data" / "raw" / "bank_marketing.csv"

df = pd.read_csv(file_path)

# Set visualization style
sns.set_theme(style="whitegrid")

# 1. Target distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="y")

plt.title("Customer Conversion Distribution")
plt.xlabel("Converted")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()

# 2. Age distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="age", bins=30, kde=True)

plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# 3. Conversion by job
plt.figure(figsize=(10, 5))
sns.countplot(
    data=df,
    x="job",
    hue="y"
)

plt.title("Customer Conversion by Job")
plt.xlabel("Job")
plt.ylabel("Number of Customers")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 4. Conversion by education
plt.figure(figsize=(8, 5))
sns.countplot(
    data=df,
    x="education",
    hue="y"
)

plt.title("Customer Conversion by Education")
plt.xlabel("Education")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()

plt.show()

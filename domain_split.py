
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Load cleaned dataset
df = pd.read_csv("datasets/PhiUSIIL_cleaned.csv")

X = df.drop(columns=["label"])
y = df["label"]
groups = df["Domain"].astype(str).str.lower()

# Create domain-aware stratified split
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

# Create training and testing datasets
train_data = df.iloc[train_idx].copy()
test_data = df.iloc[test_idx].copy()

# Save the new split
train_data.to_csv("datasets/PhiUSIIL_train.csv", index=False)
test_data.to_csv("datasets/PhiUSIIL_test.csv", index=False)

# Verify domain separation
train_domains = set(train_data["Domain"].str.lower())
test_domains = set(test_data["Domain"].str.lower())

print("DOMAIN-AWARE SPLIT RESULTS")
print("=" * 45)

print("Training shape:", train_data.shape)
print("Testing shape:", test_data.shape)

print("\nTraining label distribution:")
print(train_data["label"].value_counts())

print("\nTesting label distribution:")
print(test_data["label"].value_counts())

print("\nCommon domains:", len(train_domains.intersection(test_domains)))

print("\nTraining percentage:",
      round(len(train_data) / len(df) * 100, 2))

print("Testing percentage:",
      round(len(test_data) / len(df) * 100, 2))

print("\nDomain-aware splitting completed!")

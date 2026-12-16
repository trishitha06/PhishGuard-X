
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Load selected training data
train_data = pd.read_csv("datasets/PhiUSIIL_train_selected.csv")

# Load original training data to obtain domain groups
original_train = pd.read_csv("datasets/PhiUSIIL_train.csv")

# Verify that both files have matching rows
if len(train_data) != len(original_train):
    raise ValueError("Training files have different row counts!")

# Extract features, labels, and domain groups
X = train_data.drop(columns=["label"])
y = train_data["label"]
groups = original_train["Domain"].astype(str).str.lower()

# Create domain-aware training and validation split
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, val_idx = next(
    splitter.split(X, y, groups)
)

# Divide the data
X_train = X.iloc[train_idx].copy()
X_val = X.iloc[val_idx].copy()

y_train = y.iloc[train_idx].copy()
y_val = y.iloc[val_idx].copy()

# Verify domain separation
train_domains = set(groups.iloc[train_idx])
val_domains = set(groups.iloc[val_idx])

common_domains = train_domains.intersection(val_domains)

# Save training and validation datasets
X_train.to_csv("datasets/X_train_model.csv", index=False)
X_val.to_csv("datasets/X_val.csv", index=False)

y_train.to_csv("datasets/y_train.csv", index=False)
y_val.to_csv("datasets/y_val.csv", index=False)

# Display results
print("TRAINING AND VALIDATION SPLIT RESULTS")
print("=" * 45)

print("\nTraining features shape:", X_train.shape)
print("Validation features shape:", X_val.shape)

print("\nTraining labels:")
print(y_train.value_counts())

print("\nValidation labels:")
print(y_val.value_counts())

print("\nCommon domains:", len(common_domains))

print("\nTraining percentage:",
      round(len(X_train) / len(X) * 100, 2))

print("Validation percentage:",
      round(len(X_val) / len(X) * 100, 2))

print("\nValidation split completed successfully!")

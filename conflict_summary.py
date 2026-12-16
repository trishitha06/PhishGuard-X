
import pandas as pd

# Load training and validation data
X_train = pd.read_csv("datasets/X_train_model.csv")
X_val = pd.read_csv("datasets/X_val.csv")

y_train = pd.read_csv("datasets/y_train.csv").squeeze("columns")
y_val = pd.read_csv("datasets/y_val.csv").squeeze("columns")

features = list(X_train.columns)

# Attach labels
train = X_train.copy()
train["label"] = y_train.values

val = X_val.copy()
val["label"] = y_val.values

# Count distinct labels for each feature combination
train_conflicts = (
    train.groupby(features)["label"].nunique() > 1
)

val_conflicts = (
    val.groupby(features)["label"].nunique() > 1
)

# Find feature combinations common to both datasets
train_patterns = set(
    map(tuple, X_train.itertuples(index=False, name=None))
)

val_patterns = set(
    map(tuple, X_val.itertuples(index=False, name=None))
)

common_patterns = train_patterns.intersection(val_patterns)

# Check conflicting labels across datasets
train_labels = train.groupby(features)["label"].agg(set)
val_labels = val.groupby(features)["label"].agg(set)

cross_conflicts = 0
cross_matching = 0

for pattern in common_patterns:
    pattern = tuple(pattern)

    if train_labels[pattern] != val_labels[pattern]:
        cross_conflicts += 1
    else:
        cross_matching += 1

print("CONFLICT SUMMARY")
print("=" * 45)

print("\nTraining patterns with both labels:",
      int(train_conflicts.sum()))

print("Validation patterns with both labels:",
      int(val_conflicts.sum()))

print("\nCommon patterns across datasets:",
      len(common_patterns))

print("Common patterns with matching label sets:",
      cross_matching)

print("Common patterns with different label sets:",
      cross_conflicts)

print("\nSummary completed!")

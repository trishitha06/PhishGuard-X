
import pandas as pd

# Load training and validation data
X_train = pd.read_csv("datasets/X_train_model.csv")
X_val = pd.read_csv("datasets/X_val.csv")

y_train = pd.read_csv("datasets/y_train.csv").squeeze("columns")
y_val = pd.read_csv("datasets/y_val.csv").squeeze("columns")

# Generate hashes for feature combinations
train_hashes = pd.util.hash_pandas_object(
    X_train, index=False
)

val_hashes = pd.util.hash_pandas_object(
    X_val, index=False
)

# Combine feature hashes with their labels
train_check = pd.DataFrame({
    "feature_hash": train_hashes,
    "label": y_train
})

val_check = pd.DataFrame({
    "feature_hash": val_hashes,
    "label": y_val
})

# Group labels by feature combination
train_groups = train_check.groupby("feature_hash")["label"].agg(
    lambda values: set(values)
)

val_groups = val_check.groupby("feature_hash")["label"].agg(
    lambda values: set(values)
)

# Find common feature combinations
common_hashes = set(train_groups.index).intersection(
    set(val_groups.index)
)

# Check label agreement
same_label_count = 0
conflicting_label_count = 0

for feature_hash in common_hashes:
    train_labels = train_groups[feature_hash]
    val_labels = val_groups[feature_hash]

    if train_labels == val_labels:
        same_label_count += 1
    else:
        conflicting_label_count += 1

# Display results
print("DUPLICATE FEATURE LABEL ANALYSIS")
print("=" * 50)

print("\nUnique training feature combinations:",
      len(train_groups))

print("Unique validation feature combinations:",
      len(val_groups))

print("Common feature combinations:",
      len(common_hashes))

print("\nCommon combinations with matching label sets:",
      same_label_count)

print("Common combinations with conflicting label sets:",
      conflicting_label_count)

print("\nTraining feature combinations containing both labels:",
      sum(len(labels) > 1 for labels in train_groups))

print("Validation feature combinations containing both labels:",
      sum(len(labels) > 1 for labels in val_groups))

print("\nAnalysis completed!")

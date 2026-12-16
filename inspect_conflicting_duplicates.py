
import pandas as pd

# Load training and validation datasets
X_train = pd.read_csv("datasets/X_train_model.csv")
X_val = pd.read_csv("datasets/X_val.csv")

y_train = pd.read_csv("datasets/y_train.csv").squeeze("columns")
y_val = pd.read_csv("datasets/y_val.csv").squeeze("columns")

# Add labels to feature datasets
train_data = X_train.copy()
train_data["label"] = y_train.values

val_data = X_val.copy()
val_data["label"] = y_val.values

# Find feature combinations with conflicting labels
feature_columns = list(X_train.columns)

combined = pd.concat(
    [train_data, val_data],
    ignore_index=True
)

label_counts = combined.groupby(feature_columns, dropna=False)[
    "label"
].nunique()

conflicting_patterns = label_counts[label_counts > 1]

print("CONFLICTING FEATURE PATTERN ANALYSIS")
print("=" * 50)

print("\nNumber of conflicting patterns:",
      len(conflicting_patterns))

if len(conflicting_patterns) > 0:

    # Select the conflicting records
    conflict_records = combined.merge(
        conflicting_patterns.reset_index()[feature_columns],
        on=feature_columns,
        how="inner"
    )

    print("\nSample conflicting records:")
    print(conflict_records.head(10).to_string(index=False))

    # Save the records for further examination
    conflict_records.to_csv(
        "results/conflicting_feature_patterns.csv",
        index=False
    )

    print("\nSaved to:")
    print("results/conflicting_feature_patterns.csv")

else:
    print("\nNo conflicting patterns found.")

print("\nInspection completed!")

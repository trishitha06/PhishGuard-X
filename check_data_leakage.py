
import pandas as pd

# Load prepared training and validation data
X_train = pd.read_csv("datasets/X_train_model.csv")
X_val = pd.read_csv("datasets/X_val.csv")

y_train = pd.read_csv("datasets/y_train.csv").squeeze("columns")
y_val = pd.read_csv("datasets/y_val.csv").squeeze("columns")

print("DATA LEAKAGE AND FEATURE CHECK")
print("=" * 50)

# 1. Check duplicate feature rows within each dataset
print("\n1. Duplicate feature rows")

print("Training duplicates:", X_train.duplicated().sum())
print("Validation duplicates:", X_val.duplicated().sum())

# 2. Check identical feature rows across training and validation
train_rows = set(
    pd.util.hash_pandas_object(X_train, index=False)
)

val_rows = set(
    pd.util.hash_pandas_object(X_val, index=False)
)

common_rows = train_rows.intersection(val_rows)

print("\nIdentical feature rows across datasets:", len(common_rows))

# 3. Check constant features
print("\n2. Constant features")

constant_features = [
    col for col in X_train.columns
    if X_train[col].nunique() <= 1
]

print("Constant features:", constant_features)

# 4. Check feature correlation with target
print("\n3. Feature correlation with target")

correlation_data = X_train.copy()
correlation_data["label"] = y_train.values

correlations = (
    correlation_data.corr(numeric_only=True)["label"]
    .drop("label")
    .abs()
    .sort_values(ascending=False)
)

print(correlations)

# 5. Check highly correlated feature pairs
print("\n4. Highly correlated feature pairs")

feature_corr = X_train.corr().abs()

high_corr_pairs = []

for i in range(len(feature_corr.columns)):
    for j in range(i + 1, len(feature_corr.columns)):
        value = feature_corr.iloc[i, j]

        if value > 0.95:
            high_corr_pairs.append(
                (
                    feature_corr.columns[i],
                    feature_corr.columns[j],
                    round(value, 4)
                )
            )

if high_corr_pairs:
    for pair in high_corr_pairs:
        print(pair)
else:
    print("No feature pairs above 0.95 correlation.")

# 6. Confirm label mapping
print("\n5. Label mapping")
print("0 = Phishing")
print("1 = Legitimate")

print("\nTraining label counts:")
print(y_train.value_counts())

print("\nValidation label counts:")
print(y_val.value_counts())

print("\nAll checks completed!")

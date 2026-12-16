
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load datasets
X_train = pd.read_csv("datasets/X_train_model.csv")
X_val = pd.read_csv("datasets/X_val.csv")
y_val = pd.read_csv("datasets/y_val.csv").squeeze("columns")

# Load trained XGBoost model
model = joblib.load("models/xgboost_model.pkl")

# Identify training feature patterns
train_patterns = set(
    map(tuple, X_train.itertuples(index=False, name=None))
)

val_patterns = list(
    map(tuple, X_val.itertuples(index=False, name=None))
)

# Identify unseen patterns
unseen_mask = [
    pattern not in train_patterns
    for pattern in val_patterns
]

# Select unseen validation records
X_unseen = X_val.loc[unseen_mask]
y_unseen = y_val.loc[unseen_mask]

print("XGBOOST - UNSEEN FEATURE PATTERN EVALUATION")
print("=" * 55)

print("\nTotal validation records:", len(X_val))
print("Unseen validation records:", len(X_unseen))

if len(X_unseen) == 0:
    print("\nNo unseen patterns found.")

else:
    # Generate predictions
    y_pred = model.predict(X_unseen)

    # Calculate metrics
    print("\nUNSEEN PATTERN PERFORMANCE")
    print("-" * 40)

    print(f"Accuracy: {accuracy_score(y_unseen, y_pred):.4f}")

    print(
        "Phishing Precision:",
        f"{precision_score(y_unseen, y_pred, pos_label=0, zero_division=0):.4f}"
    )

    print(
        "Phishing Recall:",
        f"{recall_score(y_unseen, y_pred, pos_label=0, zero_division=0):.4f}"
    )

    print(
        "Phishing F1-score:",
        f"{f1_score(y_unseen, y_pred, pos_label=0, zero_division=0):.4f}"
    )

    print("\nClassification Report:")
    print(classification_report(
        y_unseen,
        y_pred,
        labels=[0, 1],
        target_names=["Phishing", "Legitimate"],
        zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_unseen,
        y_pred,
        labels=[0, 1]
    ))

print("\nEvaluation completed!")

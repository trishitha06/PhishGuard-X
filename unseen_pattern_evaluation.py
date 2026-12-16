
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

# Load training and validation datasets
X_train = pd.read_csv("datasets/X_train_model.csv")
X_val = pd.read_csv("datasets/X_val.csv")

y_val = pd.read_csv("datasets/y_val.csv").squeeze("columns")

# Load the previously trained model and scaler
model = joblib.load("models/logistic_regression.pkl")
scaler = joblib.load("models/logistic_scaler.pkl")

# Convert each feature row into a tuple
train_patterns = set(
    map(tuple, X_train.itertuples(index=False, name=None))
)

val_patterns = list(
    map(tuple, X_val.itertuples(index=False, name=None))
)

# Identify validation rows whose feature patterns
# do not appear in the training dataset
unseen_mask = [
    pattern not in train_patterns
    for pattern in val_patterns
]

# Select unseen validation records
X_unseen = X_val.loc[unseen_mask].copy()
y_unseen = y_val.loc[unseen_mask].copy()

# Display dataset information
print("UNSEEN FEATURE PATTERN EVALUATION")
print("=" * 50)

print("\nTotal validation records:", len(X_val))
print("Unseen validation records:", len(X_unseen))
print("Previously seen validation records:",
      len(X_val) - len(X_unseen))

if len(X_unseen) == 0:
    print("\nNo unseen feature combinations found.")

else:
    # Apply the already-fitted training scaler
    X_unseen_scaled = scaler.transform(X_unseen)

    # Predict using the existing trained model
    y_pred = model.predict(X_unseen_scaled)

    # Calculate metrics
    accuracy = accuracy_score(y_unseen, y_pred)
    precision = precision_score(
        y_unseen, y_pred, pos_label=0, zero_division=0
    )
    recall = recall_score(
        y_unseen, y_pred, pos_label=0, zero_division=0
    )
    f1 = f1_score(
        y_unseen, y_pred, pos_label=0, zero_division=0
    )

    print("\nUNSEEN PATTERN PERFORMANCE")
    print("-" * 40)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Phishing Precision: {precision:.4f}")
    print(f"Phishing Recall: {recall:.4f}")
    print(f"Phishing F1-score: {f1:.4f}")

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

    # Save predictions for further analysis
    results = X_unseen.copy()
    results["actual_label"] = y_unseen.values
    results["predicted_label"] = y_pred

    results.to_csv(
        "results/unseen_pattern_predictions.csv",
        index=False
    )

    print("\nPredictions saved to:")
    print("results/unseen_pattern_predictions.csv")

print("\nUnseen pattern evaluation completed!")

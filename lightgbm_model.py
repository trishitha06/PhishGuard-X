
import pandas as pd
import joblib

from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load training and validation datasets
X_train = pd.read_csv("datasets/X_train_model.csv")
X_val = pd.read_csv("datasets/X_val.csv")

y_train = pd.read_csv("datasets/y_train.csv").squeeze("columns")
y_val = pd.read_csv("datasets/y_val.csv").squeeze("columns")

# Initialize LightGBM
model = LGBMClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=-1,
    num_leaves=31,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)

# Train the model
print("Training LightGBM model...")
model.fit(X_train, y_train)

# Generate predictions
y_pred = model.predict(X_val)

# Calculate metrics
accuracy = accuracy_score(y_val, y_pred)
precision = precision_score(
    y_val, y_pred, pos_label=0, zero_division=0
)
recall = recall_score(
    y_val, y_pred, pos_label=0, zero_division=0
)
f1 = f1_score(
    y_val, y_pred, pos_label=0, zero_division=0
)

# Display results
print("\nLIGHTGBM - BASELINE RESULTS")
print("=" * 45)

print(f"\nAccuracy: {accuracy:.4f}")
print(f"Phishing Precision: {precision:.4f}")
print(f"Phishing Recall: {recall:.4f}")
print(f"Phishing F1-score: {f1:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_val,
    y_pred,
    labels=[0, 1],
    target_names=["Phishing", "Legitimate"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred, labels=[0, 1]))

# Save model
joblib.dump(model, "models/lightgbm_model.pkl")

print("\nLightGBM model saved successfully!")

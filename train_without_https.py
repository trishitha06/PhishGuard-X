
import pandas as pd
import joblib
import json

from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load training and validation data
X_train = pd.read_csv("datasets/X_train_model.csv")
X_val = pd.read_csv("datasets/X_val.csv")

y_train = pd.read_csv("datasets/y_train.csv").squeeze()
y_val = pd.read_csv("datasets/y_val.csv").squeeze()

# Load existing selected features
with open("models/lightgbm_top8_features.json", "r") as file:
    selected_features = json.load(file)

# Remove HTTPS
features_without_https = [
    feature for feature in selected_features
    if feature != "IsHTTPS"
]

X_train_reduced = X_train[features_without_https]
X_val_reduced = X_val[features_without_https]

print("LIGHTGBM WITHOUT HTTPS")
print("=" * 60)

print("Original features:", len(selected_features))
print("Features without HTTPS:", len(features_without_https))

# Train a fresh model with the same hyperparameters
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

model.fit(X_train_reduced, y_train)

# Validation predictions
y_pred = model.predict(X_val_reduced)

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

print("\nVALIDATION RESULTS - WITHOUT HTTPS")
print("-" * 60)

print(f"Accuracy:           {accuracy:.4f}")
print(f"Phishing Precision: {precision:.4f}")
print(f"Phishing Recall:    {recall:.4f}")
print(f"Phishing F1-score:  {f1:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred, labels=[0, 1]))

# Save diagnostic model
joblib.dump(model, "models/lightgbm_without_https.pkl")

with open("models/lightgbm_without_https_features.json", "w") as file:
    json.dump(features_without_https, file, indent=4)

print("\nDiagnostic model saved:")
print("models/lightgbm_without_https.pkl")

print("\nExperiment completed!")

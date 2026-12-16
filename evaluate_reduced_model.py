
import pandas as pd
import joblib
import json

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load validation data
X_val = pd.read_csv("datasets/X_val.csv")
y_val = pd.read_csv("datasets/y_val.csv").squeeze("columns")

# Load reduced model
model = joblib.load("models/lightgbm_top8.pkl")

# Load selected features
with open("models/lightgbm_top8_features.json", "r") as file:
    selected_features = json.load(file)

# Select required validation features
X_val_reduced = X_val[selected_features]

# Generate predictions
y_pred = model.predict(X_val_reduced)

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

print("REDUCED LIGHTGBM - VALIDATION RESULTS")
print("=" * 55)

print("Number of features:", len(selected_features))
print(f"Accuracy:           {accuracy:.4f}")
print(f"Phishing Precision: {precision:.4f}")
print(f"Phishing Recall:    {recall:.4f}")
print(f"Phishing F1-score:  {f1:.4f}")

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

# Save predictions
pd.DataFrame({
    "Actual_Label": y_val,
    "Predicted_Label": y_pred
}).to_csv(
    "results/reduced_model_validation_predictions.csv",
    index=False
)

print("\nValidation predictions saved successfully!")
print("Evaluation completed!")

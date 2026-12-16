
import pandas as pd
import joblib

from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load datasets
X_train = pd.read_csv("datasets/X_train_model.csv")
X_val = pd.read_csv("datasets/X_val.csv")

y_train = pd.read_csv("datasets/y_train.csv").squeeze("columns")
y_val = pd.read_csv("datasets/y_val.csv").squeeze("columns")

# Calculate class imbalance weight
negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_weight = negative_count / positive_count

# Initialize XGBoost
model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_weight,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

# Train model
print("Training XGBoost model...")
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
print("\nXGBOOST - BASELINE RESULTS")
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
joblib.dump(model, "models/xgboost_model.pkl")

print("\nXGBoost model saved successfully!")


import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load training and validation data
X_train = pd.read_csv("datasets/X_train_model.csv")
X_val = pd.read_csv("datasets/X_val.csv")

y_train = pd.read_csv("datasets/y_train.csv").squeeze("columns")
y_val = pd.read_csv("datasets/y_val.csv").squeeze("columns")

# Standardize numerical features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# Create Logistic Regression model
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

# Train model
model.fit(X_train_scaled, y_train)

# Predict validation labels
y_pred = model.predict(X_val_scaled)

# Calculate evaluation metrics
accuracy = accuracy_score(y_val, y_pred)
precision = precision_score(y_val, y_pred, pos_label=0)
recall = recall_score(y_val, y_pred, pos_label=0)
f1 = f1_score(y_val, y_pred, pos_label=0)

# Display results
print("LOGISTIC REGRESSION - BASELINE RESULTS")
print("=" * 45)

print(f"\nAccuracy:  {accuracy:.4f}")
print(f"Precision (Phishing): {precision:.4f}")
print(f"Recall (Phishing):    {recall:.4f}")
print(f"F1-score (Phishing):  {f1:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_val,
    y_pred,
    target_names=["Phishing", "Legitimate"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred))

# Save model and scaler
joblib.dump(model, "models/logistic_regression.pkl")
joblib.dump(scaler, "models/logistic_scaler.pkl")

print("\nModel saved successfully!")

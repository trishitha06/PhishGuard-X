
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

# --------------------------------------------------
# 1. LOAD FINAL TEST DATA
# --------------------------------------------------

print("LOADING FINAL TEST DATA")
print("=" * 60)

test_data = pd.read_csv(
    "datasets/PhiUSIIL_test_selected.csv"
)

# Separate features and labels
y_test = test_data["label"]
X_test = test_data.drop(columns=["label"])

print("Final test records:", len(test_data))
print("Test feature shape:", X_test.shape)

# --------------------------------------------------
# 2. LOAD TRAINED REDUCED MODEL
# --------------------------------------------------

model = joblib.load("models/lightgbm_top8.pkl")

with open(
    "models/lightgbm_top8_features.json",
    "r"
) as file:
    selected_features = json.load(file)

X_test_reduced = X_test[selected_features]

print("Selected features:", len(selected_features))

# --------------------------------------------------
# 3. GENERATE PREDICTIONS
# --------------------------------------------------

print("\nEvaluating final test dataset...")

y_pred = model.predict(X_test_reduced)

# --------------------------------------------------
# 4. CALCULATE PERFORMANCE METRICS
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred,
    pos_label=0,
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    pos_label=0,
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    pos_label=0,
    zero_division=0
)

# --------------------------------------------------
# 5. DISPLAY RESULTS
# --------------------------------------------------

print("\nFINAL TEST RESULTS - REDUCED LIGHTGBM")
print("=" * 60)

print(f"Accuracy:           {accuracy:.4f}")
print(f"Phishing Precision: {precision:.4f}")
print(f"Phishing Recall:    {recall:.4f}")
print(f"Phishing F1-score:  {f1:.4f}")

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Phishing", "Legitimate"],
    zero_division=0
))

print("\nConfusion Matrix:")

print(confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
))

# --------------------------------------------------
# 6. SAVE PREDICTIONS
# --------------------------------------------------

predictions = pd.DataFrame({
    "Actual_Label": y_test.values,
    "Predicted_Label": y_pred
})

predictions.to_csv(
    "results/final_test_predictions.csv",
    index=False
)

# Save metrics
metrics = pd.DataFrame([{
    "Model": "Reduced LightGBM",
    "Number_of_Features": len(selected_features),
    "Accuracy": accuracy,
    "Phishing_Precision": precision,
    "Phishing_Recall": recall,
    "Phishing_F1": f1
}])

metrics.to_csv(
    "results/final_test_metrics.csv",
    index=False
)

print("\nFinal predictions saved:")
print("results/final_test_predictions.csv")

print("\nFinal metrics saved:")
print("results/final_test_metrics.csv")

print("\nFINAL TEST EVALUATION COMPLETED!")

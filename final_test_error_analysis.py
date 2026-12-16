
import pandas as pd
import joblib
import json

# Load test dataset
test_data = pd.read_csv(
    "datasets/PhiUSIIL_test_selected.csv"
)

X_test = test_data.drop(columns=["label"])
y_test = test_data["label"]

# Load reduced model and feature list
model = joblib.load("models/lightgbm_top8.pkl")

with open("models/lightgbm_top8_features.json", "r") as file:
    selected_features = json.load(file)

X_test_reduced = X_test[selected_features]

# Generate predictions and probabilities
y_pred = model.predict(X_test_reduced)

probabilities = model.predict_proba(X_test_reduced)

phishing_index = list(model.classes_).index(0)
phishing_probability = probabilities[:, phishing_index]

# Create analysis dataframe
analysis = X_test_reduced.copy()

analysis["Actual_Label"] = y_test.values
analysis["Predicted_Label"] = y_pred
analysis["Phishing_Probability"] = phishing_probability

# Identify misclassified records
errors = analysis[
    analysis["Actual_Label"] != analysis["Predicted_Label"]
].copy()

# Categorize errors
errors["Error_Type"] = errors.apply(
    lambda row:
        "False Negative"
        if row["Actual_Label"] == 0
        else "False Positive",
    axis=1
)

print("FINAL TEST ERROR ANALYSIS")
print("=" * 55)

print("\nTotal test records:", len(analysis))
print("Total misclassified records:", len(errors))

print("\nERROR DISTRIBUTION")
print("-" * 40)

print(errors["Error_Type"].value_counts())

print("\nFALSE NEGATIVES")
print("(Phishing URLs classified as legitimate)")
print("-" * 40)

print(
    errors[errors["Error_Type"] == "False Negative"]
    ["Phishing_Probability"]
    .describe()
)

print("\nFALSE POSITIVES")
print("(Legitimate URLs classified as phishing)")
print("-" * 40)

print(
    errors[errors["Error_Type"] == "False Positive"]
    ["Phishing_Probability"]
    .describe()
)

# Save all errors
errors.to_csv(
    "results/final_test_errors.csv",
    index=False
)

print("\nMisclassified records saved to:")
print("results/final_test_errors.csv")

print("\nError analysis completed!")

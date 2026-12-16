
import pandas as pd
import joblib
import shap
import numpy as np

# Load validation data and trained model
X_val = pd.read_csv("datasets/X_val.csv")
y_val = pd.read_csv("datasets/y_val.csv").squeeze("columns")

model = joblib.load("models/lightgbm_model.pkl")

# Display class mapping
print("MODEL CLASS INFORMATION")
print("=" * 45)
print("Model classes:", model.classes_)
print("Dataset label mapping: 0 = Phishing, 1 = Legitimate")

# Select sample records
X_sample = X_val.sample(
    n=min(500, len(X_val)),
    random_state=42
)

y_sample = y_val.loc[X_sample.index]

# Get predicted probabilities
probabilities = model.predict_proba(X_sample)

print("\nPREDICTED PROBABILITY INFORMATION")
print("-" * 45)
print("Probability columns correspond to:", model.classes_)

# Calculate SHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

print("\nSHAP OUTPUT INFORMATION")
print("-" * 45)

if isinstance(shap_values, list):
    print("SHAP output type: List")
    print("Number of outputs:", len(shap_values))

    for i, values in enumerate(shap_values):
        print(
            f"Output {i}, class {model.classes_[i]}:",
            values.shape
        )

    phishing_shap = shap_values[
        list(model.classes_).index(0)
    ]

else:
    print("SHAP output type:", type(shap_values))
    print("SHAP shape:", shap_values.shape)

    if len(shap_values.shape) == 3:
        phishing_index = list(model.classes_).index(0)
        phishing_shap = shap_values[:, :, phishing_index]
    else:
        phishing_shap = shap_values

# Compare average predicted phishing probability
print("\nHTTPS FEATURE ANALYSIS")
print("-" * 45)

for value in sorted(X_sample["IsHTTPS"].dropna().unique()):
    mask = X_sample["IsHTTPS"] == value

    print(f"\nIsHTTPS = {value}")
    print("Records:", int(mask.sum()))
    print(
        "Actual phishing percentage:",
        round((y_sample[mask] == 0).mean() * 100, 2)
    )
    print(
        "Mean predicted phishing probability:",
        round(probabilities[mask.to_numpy(), list(model.classes_).index(0)].mean(), 4)
    )
    print(
        "Mean SHAP contribution:",
        round(phishing_shap[mask.to_numpy()].mean(), 4)
    )

print("\nSHAP interpretation verification completed!")

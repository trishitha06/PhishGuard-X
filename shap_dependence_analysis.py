
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# Load validation data
X_val = pd.read_csv("datasets/X_val.csv")

# Load trained model
model = joblib.load("models/lightgbm_model.pkl")

# Select reproducible sample
X_sample = X_val.sample(
    n=min(1000, len(X_val)),
    random_state=42
)

# Calculate SHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

# Convert to phishing-class SHAP values
if isinstance(shap_values, list):
    phishing_shap = shap_values[0]

elif len(shap_values.shape) == 3:
    phishing_shap = -shap_values[:, :, 1]

else:
    phishing_shap = -shap_values

# Top four features
top_features = [
    "IsHTTPS",
    "NoOfOtherSpecialCharsInURL",
    "DomainLength",
    "LetterRatioInURL"
]

# Generate dependence plots
for feature in top_features:

    print(f"Generating dependence plot: {feature}")

    plt.figure(figsize=(9, 6))

    shap.dependence_plot(
        feature,
        phishing_shap,
        X_sample,
        interaction_index=None,
        show=False
    )

    plt.title(
        f"SHAP Dependence Plot - {feature}"
    )

    plt.tight_layout()

    filename = (
        "results/shap_dependence_"
        + feature
        + ".png"
    )

    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

print("\nAll SHAP dependence plots generated successfully!")

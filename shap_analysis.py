
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# Load validation data
X_val = pd.read_csv("datasets/X_val.csv")

# Load trained LightGBM model
model = joblib.load("models/lightgbm_model.pkl")

print("Starting SHAP analysis...")

# Select a reproducible sample for explanation
X_sample = X_val.sample(
    n=min(1000, len(X_val)),
    random_state=42
)

# Create SHAP TreeExplainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer.shap_values(X_sample)


# Convert SHAP values to explain the phishing class (class 0)
if isinstance(shap_values, list):
    phishing_shap_values = shap_values[0]

elif len(shap_values.shape) == 3:
    phishing_shap_values = shap_values[:, :, 0]

else:
    # Binary LightGBM output explains class 1.
    # Negate it to explain class 0 (Phishing).
    phishing_shap_values = -shap_values


print("\nSHAP values calculated successfully!")

# Generate global SHAP summary plot
plt.figure(figsize=(10, 8))

shap.summary_plot(
    phishing_shap_values,
    X_sample,
    show=False
)

plt.title("SHAP Summary - Impact on Phishing Predictions")
plt.tight_layout()

plt.savefig(
    "results/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Generate global feature importance plot
plt.figure(figsize=(10, 8))

shap.summary_plot(
    phishing_shap_values,
    X_sample,
    plot_type="bar",
    show=False
)

plt.title("SHAP Feature Importance - LightGBM")
plt.tight_layout()

plt.savefig(
    "results/shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Save mean absolute SHAP values
mean_shap = pd.DataFrame({
    "Feature": X_sample.columns,
    "Mean_Absolute_SHAP": abs(phishing_shap_values).mean(axis=0)
})

mean_shap = mean_shap.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
)

mean_shap.to_csv(
    "results/shap_feature_importance.csv",
    index=False
)

print("\nTOP SHAP FEATURES")
print("=" * 45)
print(mean_shap.to_string(index=False))

print("\nSHAP analysis completed!")
print("Generated files:")
print("results/shap_summary.png")
print("results/shap_feature_importance.png")
print("results/shap_feature_importance.csv")

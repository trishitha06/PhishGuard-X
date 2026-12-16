
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load training features
X_train = pd.read_csv("datasets/X_train_model.csv")

# Load trained LightGBM model
model = joblib.load("models/lightgbm_model.pkl")

# Extract feature importance
importance = model.feature_importances_

# Create DataFrame
importance_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": importance
})

# Sort by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("LIGHTGBM FEATURE IMPORTANCE")
print("=" * 50)

print(importance_df.to_string(index=False))

# Save results
importance_df.to_csv(
    "results/lightgbm_feature_importance.csv",
    index=False
)

# Plot feature importance
plt.figure(figsize=(10, 8))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("URL Features")
plt.title("LightGBM - Feature Importance")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "results/lightgbm_feature_importance.png",
    dpi=300
)

plt.show()

print("\nFeature importance CSV and graph saved successfully!")

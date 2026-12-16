
import pandas as pd
import joblib
import json

from sklearn.base import clone

# Load training data
X_train = pd.read_csv("datasets/X_train_model.csv")
y_train = pd.read_csv("datasets/y_train.csv").squeeze("columns")

# Load original LightGBM model
original_model = joblib.load("models/lightgbm_model.pkl")

# Selected 8 features
selected_features = [
    "IsHTTPS",
    "NoOfOtherSpecialCharsInURL",
    "DomainLength",
    "LetterRatioInURL",
    "URLLength",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfSubDomain"
]

# Select features
X_train_reduced = X_train[selected_features]

print("REDUCED LIGHTGBM MODEL TRAINING")
print("=" * 50)
print("Training records:", len(X_train_reduced))
print("Selected features:", len(selected_features))

# Create and train a fresh model
reduced_model = clone(original_model)

reduced_model.fit(X_train_reduced, y_train)

# Save reduced model
joblib.dump(
    reduced_model,
    "models/lightgbm_top8.pkl"
)

# Save feature list
with open("models/lightgbm_top8_features.json", "w") as file:
    json.dump(selected_features, file, indent=4)

print("\nReduced model saved successfully!")
print("Model: models/lightgbm_top8.pkl")
print("Features: models/lightgbm_top8_features.json")

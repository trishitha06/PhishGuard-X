
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

print("LOADING DATA")
print("=" * 60)

X_train = pd.read_csv("datasets/X_train_model.csv")
X_val = pd.read_csv("datasets/X_val.csv")

y_train = pd.read_csv("datasets/y_train.csv").squeeze("columns")
y_val = pd.read_csv("datasets/y_val.csv").squeeze("columns")

# Load the existing trained LightGBM model
original_model = joblib.load("models/lightgbm_model.pkl")

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Original model loaded successfully!")

# --------------------------------------------------
# 2. DEFINE FEATURE GROUPS
# --------------------------------------------------

feature_groups = {
    "All 18 Features": [
        "IsHTTPS",
        "NoOfOtherSpecialCharsInURL",
        "DomainLength",
        "LetterRatioInURL",
        "URLLength",
        "NoOfDegitsInURL",
        "DegitRatioInURL",
        "NoOfSubDomain",
        "SpacialCharRatioInURL",
        "NoOfLettersInURL",
        "TLDLength",
        "NoOfQMarkInURL",
        "NoOfEqualsInURL",
        "NoOfAmpersandInURL",
        "HasObfuscation",
        "NoOfObfuscatedChar",
        "ObfuscationRatio",
        "IsDomainIP"
    ],

    "Top 10 SHAP Features": [
        "IsHTTPS",
        "NoOfOtherSpecialCharsInURL",
        "DomainLength",
        "LetterRatioInURL",
        "URLLength",
        "NoOfDegitsInURL",
        "DegitRatioInURL",
        "NoOfSubDomain",
        "SpacialCharRatioInURL",
        "NoOfLettersInURL"
    ],

    "Top 8 SHAP Features": [
        "IsHTTPS",
        "NoOfOtherSpecialCharsInURL",
        "DomainLength",
        "LetterRatioInURL",
        "URLLength",
        "NoOfDegitsInURL",
        "DegitRatioInURL",
        "NoOfSubDomain"
    ],

    "Top 5 SHAP Features": [
        "IsHTTPS",
        "NoOfOtherSpecialCharsInURL",
        "DomainLength",
        "LetterRatioInURL",
        "URLLength"
    ]
}

# --------------------------------------------------
# 3. TRAIN AND EVALUATE EACH MODEL
# --------------------------------------------------

results = []

print("\nFEATURE ABLATION EXPERIMENT")
print("=" * 60)

for group_name, features in feature_groups.items():

    print(f"\nEvaluating: {group_name}")
    print("-" * 50)

    X_train_subset = X_train[features]
    X_val_subset = X_val[features]

    # Create a fresh model with the same hyperparameters
    model = clone(original_model)

    # Train using selected features
    model.fit(X_train_subset, y_train)

    # Predict validation labels
    y_pred = model.predict(X_val_subset)

    # Calculate metrics for phishing class (0)
    accuracy = accuracy_score(y_val, y_pred)

    precision = precision_score(
        y_val, y_pred,
        pos_label=0,
        zero_division=0
    )

    recall = recall_score(
        y_val, y_pred,
        pos_label=0,
        zero_division=0
    )

    f1 = f1_score(
        y_val, y_pred,
        pos_label=0,
        zero_division=0
    )

    print("Number of features:", len(features))
    print(f"Accuracy:           {accuracy:.4f}")
    print(f"Phishing Precision: {precision:.4f}")
    print(f"Phishing Recall:    {recall:.4f}")
    print(f"Phishing F1-score:  {f1:.4f}")

    results.append({
        "Model": group_name,
        "Number of Features": len(features),
        "Validation Accuracy": accuracy,
        "Phishing Precision": precision,
        "Phishing Recall": recall,
        "Phishing F1-score": f1
    })

# --------------------------------------------------
# 4. COMPARE RESULTS
# --------------------------------------------------

comparison = pd.DataFrame(results)

print("\n\nFEATURE ABLATION COMPARISON")
print("=" * 90)

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

comparison.to_csv(
    "results/feature_ablation_comparison.csv",
    index=False
)

print("\nResults saved to:")
print("results/feature_ablation_comparison.csv")

print("\nFeature ablation experiment completed!")

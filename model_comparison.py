
import pandas as pd

results = {
    "Model": [
        "Logistic Regression",
        "LightGBM",
        "XGBoost"
    ],

    "Validation Accuracy": [
        0.9960,
        0.9975,
        0.9971
    ],

    "Phishing Precision": [
        0.9993,
        0.9994,
        0.9994
    ],

    "Phishing Recall": [
        0.9914,
        0.9947,
        0.9938
    ],

    "Phishing F1-score": [
        0.9953,
        0.9970,
        0.9966
    ],

    "Unseen Accuracy": [
        0.9910,
        0.9943,
        0.9931
    ],

    "Unseen Phishing Precision": [
        0.9981,
        0.9992,
        0.9988
    ],

    "Unseen Phishing Recall": [
        0.9928,
        0.9950,
        0.9942
    ],

    "Unseen Phishing F1-score": [
        0.9954,
        0.9971,
        0.9965
    ]
}

df = pd.DataFrame(results)

print("MODEL PERFORMANCE COMPARISON")
print("=" * 75)

print(df.to_string(index=False))

# Save comparison
df.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\nComparison saved to:")
print("results/model_comparison.csv")

print("\nModel comparison completed!")

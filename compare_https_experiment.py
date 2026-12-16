
import pandas as pd

results = [
    {
        "Model": "LightGBM - With HTTPS",
        "Features": 8,
        "Accuracy": 0.9977,
        "Phishing_Precision": 0.9995,
        "Phishing_Recall": 0.9951,
        "Phishing_F1": 0.9973
    },
    {
        "Model": "LightGBM - Without HTTPS",
        "Features": 7,
        "Accuracy": 0.9964,
        "Phishing_Precision": 0.9981,
        "Phishing_Recall": 0.9933,
        "Phishing_F1": 0.9957
    }
]

df = pd.DataFrame(results)

print("HTTPS FEATURE ABLATION COMPARISON")
print("=" * 65)

print(df.to_string(index=False))

df.to_csv(
    "results/https_ablation_comparison.csv",
    index=False
)

print("\nResults saved:")
print("results/https_ablation_comparison.csv")

print("\nComparison completed!")

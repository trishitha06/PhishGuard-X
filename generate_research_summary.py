
import pandas as pd

results = [
    {
        "Experiment": "Logistic Regression Baseline",
        "Features": 18,
        "Accuracy": 0.9960,
        "Phishing_Precision": 0.9993,
        "Phishing_Recall": 0.9914,
        "Phishing_F1": 0.9953
    },
    {
        "Experiment": "LightGBM Baseline",
        "Features": 18,
        "Accuracy": 0.9975,
        "Phishing_Precision": 0.9994,
        "Phishing_Recall": 0.9947,
        "Phishing_F1": 0.9970
    },
    {
        "Experiment": "XGBoost Baseline",
        "Features": 18,
        "Accuracy": 0.9971,
        "Phishing_Precision": 0.9994,
        "Phishing_Recall": 0.9938,
        "Phishing_F1": 0.9966
    },
    {
        "Experiment": "LightGBM Top 8 Features",
        "Features": 8,
        "Accuracy": 0.9977,
        "Phishing_Precision": 0.9995,
        "Phishing_Recall": 0.9951,
        "Phishing_F1": 0.9973
    },
    {
        "Experiment": "LightGBM Without HTTPS",
        "Features": 7,
        "Accuracy": 0.9964,
        "Phishing_Precision": 0.9981,
        "Phishing_Recall": 0.9933,
        "Phishing_F1": 0.9957
    },
    {
        "Experiment": "Final Test - LightGBM Top 8",
        "Features": 8,
        "Accuracy": 0.9977,
        "Phishing_Precision": 0.9994,
        "Phishing_Recall": 0.9954,
        "Phishing_F1": 0.9974
    }
]

df = pd.DataFrame(results)

print("PHISHGUARD-X RESEARCH SUMMARY")
print("=" * 75)

print(df.to_string(index=False))

df.to_csv(
    "results/research_experimental_summary.csv",
    index=False
)

print("\nSaved:")
print("results/research_experimental_summary.csv")

print("\nResearch summary generated successfully!")

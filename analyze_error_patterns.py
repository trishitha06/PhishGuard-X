
import pandas as pd

# Load error records
errors = pd.read_csv("results/final_test_errors.csv")

features = [
    "IsHTTPS",
    "NoOfOtherSpecialCharsInURL",
    "DomainLength",
    "LetterRatioInURL",
    "URLLength",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfSubDomain"
]

print("MISCLASSIFIED TEST RECORD FEATURE ANALYSIS")
print("=" * 65)

for error_type in ["False Negative", "False Positive"]:

    subset = errors[errors["Error_Type"] == error_type]

    print(f"\n{error_type}")
    print("-" * 65)
    print("Number of records:", len(subset))

    print("\nFeature averages:")
    print(subset[features].mean().round(4))

    print("\nFeature minimum and maximum:")
    print(subset[features].agg(["min", "max"]).round(4))

# Compare error groups
print("\nCOMPARISON OF ERROR GROUPS")
print("=" * 65)

comparison = errors.groupby("Error_Type")[features].mean().round(4)

print(comparison)

comparison.to_csv("results/error_feature_comparison.csv")

print("\nSaved: results/error_feature_comparison.csv")
print("\nError pattern analysis completed!")

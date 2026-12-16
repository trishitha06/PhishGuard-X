
import pandas as pd

data = pd.read_csv("results/http_https_mismatches.csv")

print("MISMATCH DOMAIN ANALYSIS")
print("=" * 60)

print("\nTotal mismatched records:", len(data))
print("Unique domains:", data["Domain"].nunique())

print("\nMost frequent domains:")
print(
    data["Domain"]
    .value_counts()
    .head(20)
    .to_string()
)

print("\nNumber of records per domain:")
print(
    data.groupby("Domain")
    .size()
    .describe()
    .round(2)
)

print("\nDomains with repeated records:")
repeated = data["Domain"].value_counts()
repeated = repeated[repeated > 1]

print(repeated.to_string())

print("\nMismatch domain analysis completed!")

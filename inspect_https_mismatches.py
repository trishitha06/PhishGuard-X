
import pandas as pd

data = pd.read_csv("datasets/PhiUSIIL_cleaned.csv")

# Identify HTTP URLs whose IsHTTPS feature is 1
mismatches = data[
    (data["IsHTTPS"] == 1) &
    (data["URL"].astype(str).str.startswith("http://", na=False))
].copy()

print("HTTPS FEATURE MISMATCH INSPECTION")
print("=" * 60)

print("Total mismatched records:", len(mismatches))

print("\nLabel distribution:")
print(mismatches["label"].value_counts().sort_index())

print("\nSample mismatched records:")
print(
    mismatches[["URL", "Domain", "IsHTTPS", "label"]]
    .head(20)
    .to_string(index=False)
)

# Save all mismatched records
mismatches[["URL", "Domain", "IsHTTPS", "label"]].to_csv(
    "results/http_https_mismatches.csv",
    index=False
)

print("\nAll mismatches saved to:")
print("results/http_https_mismatches.csv")

print("\nInspection completed!")

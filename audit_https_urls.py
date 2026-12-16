
import pandas as pd
from urllib.parse import urlsplit

data = pd.read_csv("datasets/PhiUSIIL_cleaned.csv")

print("HTTPS URL AUDIT")
print("=" * 60)

# Extract actual URL scheme
data["Actual_Scheme"] = data["URL"].astype(str).apply(
    lambda url: urlsplit(url if "://" in url else "//" + url).scheme.lower()
)

print("\nActual URL scheme distribution:")
print(data["Actual_Scheme"].value_counts(dropna=False))

print("\nHTTPS feature vs actual URL scheme:")
print(pd.crosstab(
    data["IsHTTPS"],
    data["Actual_Scheme"],
    margins=True
))

print("\nHTTPS feature vs label:")
print(pd.crosstab(data["IsHTTPS"], data["label"]))

print("\nSample records where IsHTTPS = 0:")
print(
    data.loc[data["IsHTTPS"] == 0, ["URL", "IsHTTPS", "label"]]
    .head(10)
    .to_string(index=False)
)

print("\nSample records where IsHTTPS = 1:")
print(
    data.loc[data["IsHTTPS"] == 1, ["URL", "IsHTTPS", "label"]]
    .head(10)
    .to_string(index=False)
)

print("\nAudit completed!")

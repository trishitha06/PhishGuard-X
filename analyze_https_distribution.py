
import pandas as pd

# Load the original cleaned dataset
data = pd.read_csv("datasets/PhiUSIIL_cleaned.csv")

print("HTTPS AND CLASS LABEL DISTRIBUTION")
print("=" * 60)

# Label mapping: 0 = Phishing, 1 = Legitimate
print("\nRaw counts:")
print(pd.crosstab(data["IsHTTPS"], data["label"]))

print("\nRow percentages:")
print(
    pd.crosstab(
        data["IsHTTPS"],
        data["label"],
        normalize="index"
    ).mul(100).round(2)
)

print("\nLabel distribution for each HTTPS value:")
for value in sorted(data["IsHTTPS"].dropna().unique()):
    subset = data[data["IsHTTPS"] == value]

    phishing = (subset["label"] == 0).sum()
    legitimate = (subset["label"] == 1).sum()

    print(f"\nIsHTTPS = {value}")
    print("Total records:", len(subset))
    print("Phishing:", phishing)
    print("Legitimate:", legitimate)

    if len(subset) > 0:
        print("Phishing percentage:", round(phishing / len(subset) * 100, 2))
        print("Legitimate percentage:", round(legitimate / len(subset) * 100, 2))

print("\nHTTPS distribution analysis completed!")

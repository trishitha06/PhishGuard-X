
import pandas as pd

file_path = "datasets/PhiUSIIL.csv"

df = pd.read_csv(file_path)

print("DATASET DUPLICATE ANALYSIS")
print("=" * 45)

# Check duplicate complete rows
duplicate_rows = df.duplicated().sum()

# Check duplicate URLs
duplicate_urls = df["URL"].duplicated().sum()

# Check URLs associated with conflicting labels
label_counts = df.groupby("URL")["label"].nunique()
conflicting_urls = (label_counts > 1).sum()

print("Total records:", len(df))
print("Duplicate complete rows:", duplicate_rows)
print("Duplicate URLs:", duplicate_urls)
print("URLs with conflicting labels:", conflicting_urls)

print("\nDuplicate URL examples:")
print(
    df[df["URL"].duplicated(keep=False)]
    [["URL", "label"]]
    .head(10)
    .to_string(index=False)
)

print("\nAnalysis completed.")

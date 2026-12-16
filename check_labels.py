
import pandas as pd

file_path = "datasets/PhiUSIIL.csv"

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nLabel percentages:")
print(df["label"].value_counts(normalize=True) * 100)

print("\nUnique label values:")
print(df["label"].unique())

print("\nSample URLs for each label:")

for label in sorted(df["label"].unique()):
    print(f"\nLabel: {label}")
    print(df[df["label"] == label]["URL"].head(5).to_string(index=False))

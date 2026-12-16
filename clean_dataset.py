
import pandas as pd
from pathlib import Path

# Load original dataset
input_file = Path("datasets/PhiUSIIL.csv")

df = pd.read_csv(input_file)

print("Original dataset shape:", df.shape)

# Remove duplicate URLs, keeping the first occurrence
df_cleaned = df.drop_duplicates(
    subset=["URL"],
    keep="first"
).copy()

print("Cleaned dataset shape:", df_cleaned.shape)

print("\nDuplicate URLs remaining:")
print(df_cleaned["URL"].duplicated().sum())

# Save cleaned dataset separately
output_file = Path("datasets/PhiUSIIL_cleaned.csv")

df_cleaned.to_csv(output_file, index=False)

print("\nCleaned dataset saved successfully!")
print("File:", output_file)

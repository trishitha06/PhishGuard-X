
import pandas as pd
from pathlib import Path

dataset_folder = Path("datasets")

files = {
    "PhiUSIIL": dataset_folder / "PhiUSIIL.csv",
    "PhishStorm": dataset_folder / "PhishStorm.csv"
}

for name, file_path in files.items():

    print("\n" + "=" * 60)
    print(f"DATASET: {name}")
    print("=" * 60)

    df = pd.read_csv(file_path, low_memory=False)

    print("\n1. Dataset shape:")
    print(df.shape)

    print("\n2. Column names:")
    print(df.columns.tolist())

    print("\n3. First 5 rows:")
    print(df.head())

    print("\n4. Data types:")
    print(df.dtypes)

    print("\n5. Missing values:")
    print(df.isnull().sum())

    print("\n6. Dataset information:")
    print(df.info())

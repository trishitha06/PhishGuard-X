
import pandas as pd

file_path = "datasets/PhiUSIIL_test_selected.csv"

# Read only the column headers
test_data = pd.read_csv(file_path, nrows=0)

print("FINAL TEST DATASET SCHEMA")
print("=" * 50)

print("\nAvailable columns:")
for column in test_data.columns:
    print(column)

print("\nTotal columns:", len(test_data.columns))

print("\nSchema inspection completed!")

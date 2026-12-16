
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

# Load cleaned dataset
file_path = Path("datasets/PhiUSIIL_cleaned.csv")
df = pd.read_csv(file_path)

print("Loaded dataset:", df.shape)

# Separate features and target
X = df.drop(columns=["label"])
y = df["label"]

# Perform stratified 80:20 split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Combine features and labels
train_data = X_train.copy()
train_data["label"] = y_train

test_data = X_test.copy()
test_data["label"] = y_test

# Save both datasets
train_data.to_csv("datasets/PhiUSIIL_train.csv", index=False)
test_data.to_csv("datasets/PhiUSIIL_test.csv", index=False)

print("\nTRAINING DATA")
print("Shape:", train_data.shape)
print(train_data["label"].value_counts())

print("\nTESTING DATA")
print("Shape:", test_data.shape)
print(test_data["label"].value_counts())

print("\nDataset splitting completed successfully!")

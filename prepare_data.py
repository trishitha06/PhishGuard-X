
import pandas as pd

# Load selected training and testing datasets
train_data = pd.read_csv("datasets/PhiUSIIL_train_selected.csv")
test_data = pd.read_csv("datasets/PhiUSIIL_test_selected.csv")

# Separate input features (X) and target labels (y)
X_train = train_data.drop(columns=["label"])
y_train = train_data["label"]

X_test = test_data.drop(columns=["label"])
y_test = test_data["label"]

# Display dataset information
print("DATA PREPARATION RESULTS")
print("=" * 45)

print("\nTraining feature shape:", X_train.shape)
print("Training target shape:", y_train.shape)

print("\nTesting feature shape:", X_test.shape)
print("Testing target shape:", y_test.shape)

# Display target label mapping
print("\nTarget label mapping:")
print("0 = Phishing")
print("1 = Legitimate")

# Display training class distribution
print("\nTraining class distribution:")
print(y_train.value_counts())

# Display testing class distribution
print("\nTesting class distribution:")
print(y_test.value_counts())

# Check feature data types
print("\nTraining feature data types:")
print(X_train.dtypes)

# Check whether all features are numeric
print("\nAre all training features numeric?",
      X_train.select_dtypes(exclude=["number"]).empty)

# Check missing values
print("\nMissing values in X_train:",
      X_train.isnull().sum().sum())

print("Missing values in X_test:",
      X_test.isnull().sum().sum())

# Verify training and testing feature consistency
print("\nAre training and testing columns identical?",
      list(X_train.columns) == list(X_test.columns))

print("\nData preparation completed successfully!")


import pandas as pd

# Load domain-aware training and testing datasets
train_data = pd.read_csv("datasets/PhiUSIIL_train.csv")
test_data = pd.read_csv("datasets/PhiUSIIL_test.csv")

# URL-based features available directly from the URL
url_features = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS"
]

# Keep only features that exist in both datasets
available_features = [
    col for col in url_features
    if col in train_data.columns and col in test_data.columns
]

# Add the target label
selected_columns = available_features + ["label"]

# Create selected training and testing datasets
train_selected = train_data[selected_columns].copy()
test_selected = test_data[selected_columns].copy()

# Display selected features
print("URL FEATURE SELECTION RESULTS")
print("=" * 45)

print("\nNumber of selected URL features:",
      len(available_features))

print("\nSelected URL features:")
for feature in available_features:
    print("-", feature)

print("\nTraining dataset shape:", train_selected.shape)
print("Testing dataset shape:", test_selected.shape)

print("\nTraining label distribution:")
print(train_selected["label"].value_counts())

print("\nTesting label distribution:")
print(test_selected["label"].value_counts())

# Check missing values
print("\nMissing values in training data:",
      train_selected.isnull().sum().sum())

print("Missing values in testing data:",
      test_selected.isnull().sum().sum())

# Save selected datasets
train_selected.to_csv(
    "datasets/PhiUSIIL_train_selected.csv",
    index=False
)

test_selected.to_csv(
    "datasets/PhiUSIIL_test_selected.csv",
    index=False
)

print("\nFeature selection completed successfully!")

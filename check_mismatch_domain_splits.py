
import pandas as pd

# Load domain-aware partitions
train = pd.read_csv("datasets/PhiUSIIL_train.csv")
test = pd.read_csv("datasets/PhiUSIIL_test.csv")

# Load mismatched records
mismatches = pd.read_csv("results/http_https_mismatches.csv")

mismatch_domains = set(mismatches["Domain"].dropna())

train_domains = set(train["Domain"].dropna())
test_domains = set(test["Domain"].dropna())

train_matches = mismatch_domains.intersection(train_domains)
test_matches = mismatch_domains.intersection(test_domains)

print("MISMATCH DOMAIN SPLIT ANALYSIS")
print("=" * 60)

print("Unique mismatch domains:", len(mismatch_domains))

print("\nDomains found in training:", len(train_matches))
print("Domains found in final test:", len(test_matches))

print("\nTraining-only mismatch domains:")
print(len(train_matches - test_matches))

print("\nTest-only mismatch domains:")
print(len(test_matches - train_matches))

print("\nDomains found in both partitions:")
print(len(train_matches.intersection(test_matches)))

print("\nDomain split audit completed!")

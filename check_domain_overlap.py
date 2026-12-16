
import pandas as pd

train = pd.read_csv("datasets/PhiUSIIL_train.csv")
test = pd.read_csv("datasets/PhiUSIIL_test.csv")

train_domains = set(train["Domain"].dropna().str.lower())
test_domains = set(test["Domain"].dropna().str.lower())

common_domains = train_domains.intersection(test_domains)

print("DOMAIN OVERLAP ANALYSIS")
print("=" * 45)

print("Unique training domains:", len(train_domains))
print("Unique testing domains:", len(test_domains))
print("Common domains:", len(common_domains))

print("\nPercentage of testing domains also in training:")

if len(test_domains) > 0:
    percentage = len(common_domains) / len(test_domains) * 100
    print(f"{percentage:.2f}%")

print("\nSample common domains:")
for domain in list(common_domains)[:10]:
    print(domain)

print("\nAnalysis completed.")

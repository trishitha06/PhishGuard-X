from pathlib import Path

dataset_folder = Path("datasets")

print("Checking dataset files...\n")

for file in dataset_folder.iterdir():
    if file.is_file():
        print(f"File: {file.name}")
        print(f"Size: {file.stat().st_size / (1024 * 1024):.2f} MB")
        print("-" * 40)
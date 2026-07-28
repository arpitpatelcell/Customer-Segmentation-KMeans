import os

folders = [
    "data/raw",
    "data/processed",
    "notebooks",
    "src",
    "images/eda",
    "images/clusters",
    "reports",
    "presentation",
    "models"
]

files = [
    "README.md",
    "requirements.txt",
    ".gitignore",
    "LICENSE",
    "src/__init__.py",
    "src/data_loader.py",
    "src/preprocess.py",
    "src/model.py",
    "src/visualize.py"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

for file in files:
    open(file, "a").close()

print("✅ Industry-level project structure created successfully!")
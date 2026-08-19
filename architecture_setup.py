import os

project_directory = os.getcwd()

# Define the folders
folders = [
    "configs",
    "data/datasets",
    "data/transforms",
    "modeling",
    "engine",
    "tools",
    "utils",
    "tests",
]

# Define the file paths
files = [
    "README.md",
    "requirements.txt",
    "configs/default_config.yaml",
    "data/__init__.py",
    "data/build.py",
    "data/datasets/__init__.py",
    "data/transforms/__init__.py",
    "modeling/__init__.py",
    "modeling/networks.py",
    "modeling/layers.py",
    "modeling/losses.py",
    "engine/__init__.py",
    "engine/trainer.py",
    "engine/inference.py",
    "tools/train_net.py",
    "utils/__init__.py",
    "tests/__init__.py",
]

# Create folders
for folder in folders:
    os.makedirs(os.path.join(project_directory, folder), exist_ok=True)

# Create files
for file_path in files:
    full_path = os.path.join(project_directory, file_path)
    with open(full_path, "w", encoding="utf-8") as f:
        pass  # Just create empty files

print(f"Successfully generated PyTorch production layout in: {project_directory}")

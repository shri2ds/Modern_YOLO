import yaml
import os

# 1. Define the path to your data.yaml
# Based on your error log, this is the location:
yaml_path = os.path.abspath("data/pothole_dataset/Pothole-ATIKUR-RAHMAN-CHITHOLIAN-1/data.yaml")
dataset_root = os.path.dirname(yaml_path)

print(f"Fixing YAML at: {yaml_path}")
print(f"Setting root to: {dataset_root}")

# 2. Read the file
with open(yaml_path, 'r') as f:
    data = yaml.safe_load(f)

# 3. Update with ABSOLUTE paths
# This removes any confusion about where the images are.
data['path'] = dataset_root  # Optional but good practice
data['train'] = os.path.join(dataset_root, "train", "images")
data['val']   = os.path.join(dataset_root, "valid", "images")
data['test']  = os.path.join(dataset_root, "test", "images")

# 4. Save it back
with open(yaml_path, 'w') as f:
    yaml.dump(data, f, sort_keys=False)

print("✅ data.yaml paths have been fixed to absolute paths!")
print("You can now run 'python train.py' again.")
import os
import random
import shutil

# ================= CONFIG =================
# Folder where your original images are stored
SOURCE_DIR = r"G:/trapdetection/dataset/train"  # <-- original folder with ied/ and normal/
# Folder where split dataset will be created
DEST_DIR = r"G:/trapdetection/workingdataset"  # <-- new destination
# Image extensions to include
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
# Split ratios
SPLIT_RATIO = {"train": 0.7, "val": 0.15, "test": 0.15}
# Class names (folder names in SOURCE_DIR)
CLASSES = ["ied", "normal"]
# Random seed for reproducibility
RANDOM_SEED = 42
# ==========================================

random.seed(RANDOM_SEED)

# Step 1: Create destination folder structure
for split in SPLIT_RATIO.keys():
    for cls in CLASSES:
        os.makedirs(os.path.join(DEST_DIR, split, cls), exist_ok=True)

# Step 2: Process each class
for cls in CLASSES:
    src_class_dir = os.path.join(SOURCE_DIR, cls)

    # Check source exists
    if not os.path.exists(src_class_dir):
        raise FileNotFoundError(f"Source folder does not exist: {src_class_dir}")

    # List all images
    images = [f for f in os.listdir(src_class_dir) if f.lower().endswith(IMAGE_EXTENSIONS)]
    random.shuffle(images)  # shuffle images

    total = len(images)
    train_end = int(SPLIT_RATIO["train"] * total)
    val_end = int((SPLIT_RATIO["train"] + SPLIT_RATIO["val"]) * total)

    split_map = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    # Copy images to destination folders
    for split, files in split_map.items():
        dest_class_dir = os.path.join(DEST_DIR, split, cls)
        for f in files:
            shutil.copy2(os.path.join(src_class_dir, f), os.path.join(dest_class_dir, f))
        print(f"[OK] {cls} → {split}: {len(files)} images")

print("\n✅ Dataset split completed successfully!")

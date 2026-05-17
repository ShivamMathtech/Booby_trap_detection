import os
import random
import shutil

# ---------------- CONFIG ----------------
SRC_IMAGES = "pseudo_images"
SRC_LABELS = "labels"

DEST_ROOT = "ied_detection"

TRAIN_RATIO = 0.8
RANDOM_SEED = 42
# --------------------------------------

random.seed(RANDOM_SEED)

# Destination folders
paths = [
    f"{DEST_ROOT}/images/train",
    f"{DEST_ROOT}/images/val",
    f"{DEST_ROOT}/labels/train",
    f"{DEST_ROOT}/labels/val",
]

for p in paths:
    os.makedirs(p, exist_ok=True)

# Collect image files
images = [f for f in os.listdir(SRC_IMAGES)
          if f.lower().endswith((".jpg", ".png", ".jpeg"))]

random.shuffle(images)

split_idx = int(len(images) * TRAIN_RATIO)
train_imgs = images[:split_idx]
val_imgs = images[split_idx:]

def copy_files(img_list, img_dst, lbl_dst):
    for img in img_list:
        img_src_path = os.path.join(SRC_IMAGES, img)
        lbl_src_path = os.path.join(SRC_LABELS, img.replace(".jpg", ".txt"))

        shutil.copy(img_src_path, img_dst)

        if os.path.exists(lbl_src_path):
            shutil.copy(lbl_src_path, lbl_dst)
        else:
            print(f"[WARN] Missing label for {img}")

# Copy train
copy_files(
    train_imgs,
    f"{DEST_ROOT}/images/train",
    f"{DEST_ROOT}/labels/train"
)

# Copy val
copy_files(
    val_imgs,
    f"{DEST_ROOT}/images/val",
    f"{DEST_ROOT}/labels/val"
)

# Create data.yaml
yaml_content = f"""
path: {DEST_ROOT}
train: images/train
val: images/val

names:
  0: ied
"""

with open(f"{DEST_ROOT}/data.yaml", "w") as f:
    f.write(yaml_content.strip())

print("✅ Dataset structure generated successfully!")
print(f"Train images: {len(train_imgs)}")
print(f"Val images: {len(val_imgs)}")

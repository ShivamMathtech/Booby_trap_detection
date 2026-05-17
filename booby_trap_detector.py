# =========================================
# IED Image Classification using YOLOv8
# =========================================

from ultralytics import YOLO
import os

# ----------------------------
# Step 1: Prepare Dataset
# ----------------------------
# YOLOv8 classification can train directly on folder structure:
# dataset/train/<class_name>/
# dataset/val/<class_name>/
# dataset/test/<class_name>/
dataset_path = "workingdataset"  # Change this if your dataset path is different

# Check folders
assert os.path.exists(dataset_path), f"{dataset_path} not found!"
print("Dataset folders found:")
for split in ["train", "val", "test"]:
    split_path = os.path.join(dataset_path, split)
    print(f"{split}: {os.listdir(split_path)}")

# ----------------------------
# Step 2: Create Classification Model
# ----------------------------
# Using a pretrained YOLOv8 classification model
model = YOLO("yolov8n-cls.pt")  # n = nano (fast), s = small, m = medium

# ----------------------------
# Step 3: Train the Model
# ----------------------------
# Note: Adjust epochs and batch size according to your dataset size
model.train(
    data=dataset_path,  # path to train/val folders 
    epochs=20,          # increase if dataset is large
    batch=16,           # adjust according to your GPU
    imgsz=224,          # resize images to 224x224
    pretrained=True,    # use pretrained weights
    name="ied_classifier"  # folder name to save results
)

# ----------------------------
# Step 4: Evaluate Model
# ----------------------------
# Evaluate on validation set
metrics = model.val()
print(metrics)

# ----------------------------
# Step 5: Test on Single Images
# ----------------------------
# Predict on a single test image
test_image = os.path.join(dataset_path, "test/ied/")  # replace with actual image path
for img_file in os.listdir(test_image):
    img_path = os.path.join(test_image, img_file)
    results = model.predict(img_path)
    results.show()  # display image with predicted label
    print(f"Predicted class for {img_file}: {results[0].probs}")

# ----------------------------
# Step 6: Save Trained Model
# ----------------------------
model_path = "ied_classifier.pt"
model.export(format="pt")  # export PyTorch model
print(f"Model saved as {model_path}")

print("=== Training Complete ===")

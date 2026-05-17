import cv2
import os
from ultralytics import YOLO

MODEL_PATH = "runs/classify/ied_classifier/weights/best.pt"
SRC_DIR = "G:/trapdetection/workingdataset/train/ied"
OUT_DIR = "pseudo_images"

os.makedirs(OUT_DIR, exist_ok=True)

model = YOLO(MODEL_PATH)

for img_name in os.listdir(SRC_DIR):
    img_path = os.path.join(SRC_DIR, img_name)
    img = cv2.imread(img_path)
    if img is None:
        continue

    results = model(img, verbose=False)
    r = results[0]

    if r.probs:
        conf = r.probs.top1conf.item()
        if conf > 0.90:
            cv2.imwrite(os.path.join(OUT_DIR, img_name), img)

import os
import cv2
from ultralytics import YOLO

# ---------------- CONFIG ----------------
MODEL = "yolov8n.pt"   # pretrained detector
SRC_IMG = "unlabeled_images"
DST_IMG = "ied_detection/images/train"
DST_LBL = "ied_detection/labels/train"

CONF_THRES = 0.75
IED_CLASSES = ["backpack", "suitcase", "handbag"]  # proxy IED shapes
# --------------------------------------

os.makedirs(DST_IMG, exist_ok=True)
os.makedirs(DST_LBL, exist_ok=True)

model = YOLO(MODEL)

for img_name in os.listdir(SRC_IMG):
    if not img_name.lower().endswith((".jpg", ".png")):
        continue

    img_path = os.path.join(SRC_IMG, img_name)
    img = cv2.imread(img_path)
    h, w, _ = img.shape

    results = model(img, verbose=False)[0]

    label_path = os.path.join(DST_LBL, img_name.replace(".jpg", ".txt"))
    label_file = open(label_path, "w")

    for box in results.boxes:
        cls_id = int(box.cls.item())
        cls_name = model.names[cls_id]
        conf = float(box.conf.item())

        if cls_name in IED_CLASSES and conf > CONF_THRES:
            x1, y1, x2, y2 = box.xyxy[0]
            cx = ((x1 + x2) / 2) / w
            cy = ((y1 + y2) / 2) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h

            label_file.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

    label_file.close()
    cv2.imwrite(os.path.join(DST_IMG, img_name), img)

print("✅ Pseudo-label generation complete")

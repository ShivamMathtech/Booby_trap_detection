import cv2
from ultralytics import YOLO
from collections import deque

# ---------------- CONFIG ----------------
MODEL_PATH = "runs/classify/ied_classifier/weights/best.pt"
VIDEO_SOURCE = "./test4.mp4"   # 0 for webcam
IED_CLASS_NAME = "ied"
CONF_THRESHOLD = 0.8
SMOOTHING_FRAMES = 7
# ----------------------------------------

print("[INFO] Loading model...")
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    print("❌ Cannot open video source")
    exit()

prediction_buffer = deque(maxlen=SMOOTHING_FRAMES)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    results = model(frame, verbose=False)
    r = results[0]

    detected_ied = False
    confidence = 0.0

    if r.probs is not None:
        cls_id = r.probs.top1
        confidence = r.probs.top1conf.item()
        class_name = model.names[cls_id]

        if class_name == IED_CLASS_NAME and confidence >= CONF_THRESHOLD:
            detected_ied = True

    prediction_buffer.append(detected_ied)
    final_decision = prediction_buffer.count(True) > len(prediction_buffer) // 2

    # ================= DISPLAY =================
    if final_decision:
        # Draw suspected region (center box)
        x1 = int(w * 0.25)
        y1 = int(h * 0.25)
        x2 = int(w * 0.75)
        y2 = int(h * 0.75)

        cv2.rectangle(frame, (x1, y1), (x2, y2),
                      (0, 0, 255), 4)

        cv2.putText(frame, "⚠ WARNING: IED DETECTED ⚠",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.3,
                    (0, 0, 255),
                    4)

        cv2.putText(frame, f"Confidence: {confidence:.2f}",
                    (30, 95),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    2)
    else:
        cv2.putText(frame, "STATUS: NORMAL",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 255, 0),
                    3)

    cv2.imshow("IED Detection System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

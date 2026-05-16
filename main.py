from ultralytics import YOLO
import cv2
import yaml

CONFIG_PATH = "tracker.yaml"


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def parse_video_source(raw_source) -> int | str:
    if str(raw_source).strip() == "0":
        return 0
    return raw_source


def open_video_capture(source: int | str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(source)
    if cap.isOpened():
        return cap

    print(f"[UYARI] '{source}' bulunamadı veya açılamadı!")
    print("[BİLGİ] Otomatik olarak bilgisayar kamerasına (0) geçiş yapılıyor...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[HATA] Ne video ne de kamera açılabildi! Lütfen bağlantıları kontrol edin.")
        raise SystemExit(1)
    return cap


def filter_boxes_by_class_conf(result, class_names: dict, class_conf: dict):
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return result

    keep_idx = []
    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i].item())
        conf = float(boxes.conf[i].item())
        cls_name = class_names[cls_id]
        threshold = class_conf.get(cls_name, class_conf.get("default", 0.40))
        if conf >= threshold:
            keep_idx.append(i)

    if len(keep_idx) < len(boxes):
        result.boxes = boxes[keep_idx]
    return result


config = load_config(CONFIG_PATH)
video_source = parse_video_source(config.get("video_path", 0))
model_path = config.get("model_path", "best.pt")

detect_conf = float(config.get("detect_conf", 0.30))
detect_iou = float(config.get("detect_iou", 0.50))
imgsz = int(config.get("imgsz", 1280))
class_conf = config.get("class_conf", {})

print(f"[BİLGİ] Görüntü kaynağı: {video_source}")
print(f"[BİLGİ] Tracker: {config.get('tracker_type', 'botsort')} | GMC: {config.get('gmc_method', 'sparseOptFlow')}")
print(f"[BİLGİ] Sınıf eşikleri: {class_conf}")

cap = open_video_capture(video_source)
model = YOLO(model_path)

for cls_name, threshold in class_conf.items():
    if cls_name not in model.names.values():
        print(f"[UYARI] '{cls_name}' model sınıflarında yok. Mevcut: {list(model.names.values())}")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30

out = cv2.VideoWriter("output_tracking.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

print("[BİLGİ] Takip sistemi başlatıldı. Çıkmak için 'q' tuşuna basın.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("[BİLGİ] Video sonuna gelindi veya bağlantı koptu.")
        break

    results = model.track(
        frame,
        persist=True,
        tracker=CONFIG_PATH,
        conf=detect_conf,
        iou=detect_iou,
        imgsz=imgsz,
    )

    result = filter_boxes_by_class_conf(results[0], model.names, class_conf)
    annotated_frame = result.plot()

    cv2.imshow("Otonom İKA Takip Sistemi", annotated_frame)
    out.write(annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

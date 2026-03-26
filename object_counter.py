## ====================================================================
## PERSISTENT OBJECT TRACKER (with Snapshots)
## ====================================================================
## This script remembers every unique object it has seen and saves
## a photo (snapshot) of each new discovery.
## ====================================================================

from ultralytics import YOLO
import cv2
import csv
import os
from datetime import datetime

# --- Configuration ---
SNAPSHOT_DIR = "snapshots_objects"
LOG_FILE = "persistent_objects.csv"
CONFIDENCE_THRESHOLD = 0.3
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

# Load YOLO model (Medium version has better "brain power" for similar objects)
model = YOLO('yolov8m.pt')

def find_camera():
    for index in range(10):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            print(f"[#] Camera found at index {index}")
            return cap
        cap.release()
    return None

cap = find_camera()
if not cap:
    print("[!] Error: Could not access webcam")
    exit()

# --- Memory ---
# seen_ids_per_class: { 'person': {1, 2}, 'chair': {3, 4, 5} }
seen_ids_per_class = {}
class_names = model.names

# CSV Setup
with open(LOG_FILE, "a", newline="") as f:
    f.seek(0, 2)
    if f.tell() == 0:
        csv.writer(f).writerow(["timestamp", "class_name", "track_id", "snapshot_file"])

print("-" * 50)
print(" NAKED EYE OBJECT TRACKER (with Snapshots) ")
print(f" Snapshots saved to: {SNAPSHOT_DIR}/")
print(" Press 'q' to quit ")
print("-" * 50)

while True:
    ret, frame = cap.read()
    if not ret: break

    # Run tracking on ALL classes
    # imgsz=1080 helps see much smaller details in the distance
    results = model.track(frame, persist=True, conf=CONFIDENCE_THRESHOLD, 
                          imgsz=1080, tracker="bytetrack.yaml", verbose=False)

    for r in results:
        if r.boxes.id is None: continue
        
        boxes = r.boxes.xyxy.cpu().numpy().astype(int)
        track_ids = r.boxes.id.cpu().numpy().astype(int)
        class_ids = r.boxes.cls.cpu().numpy().astype(int)

        for box, track_id, cls_id in zip(boxes, track_ids, class_ids):
            x1, y1, x2, y2 = box
            obj_name = class_names[cls_id]

            # 1. Initialize class set if new
            if obj_name not in seen_ids_per_class:
                seen_ids_per_class[obj_name] = set()
            
            # 2. If this is a NEW unique ID we've never seen...
            if track_id not in seen_ids_per_class[obj_name]:
                seen_ids_per_class[obj_name].add(track_id)
                
                # --- TAKE SNAPSHOT ---
                timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                snap_filename = f"{obj_name}_{track_id}_{timestamp_str}.jpg"
                snap_path = os.path.join(SNAPSHOT_DIR, snap_filename)
                
                # Crop the object (ensure indices are within frame)
                h, w, _ = frame.shape
                crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                
                if crop.size > 0:
                    cv2.imwrite(snap_path, crop)
                
                # --- LOG TO CSV ---
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                with open(LOG_FILE, "a", newline="") as f:
                    csv.writer(f).writerow([ts, obj_name, track_id, snap_filename])
                
                print(f" [+] Discovered: {obj_name} #{track_id}")

            # Visuals: Box + Name + Global Unique ID
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            label = f"{obj_name} #{track_id}"
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # UI Overlay: Dashboard
    y_offset = 30
    cv2.putText(frame, "TOTAL UNIQUE SEEN:", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    for name, ids in seen_ids_per_class.items():
        y_offset += 25
        cv2.putText(frame, f"- {name}: {len(ids)}", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Object Tracker", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"): break

cap.release()
cv2.destroyAllWindows()

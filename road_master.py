## ====================================================================
## ROAD MASTER PRO (Virtual Line + Speed + Snapshots)
## ====================================================================
from ultralytics import YOLO
import cv2
import os
import csv
import time
from datetime import datetime

# --- Configuration ---
ROAD_DISTANCE_METERS = 30 
LINE_Y_POSITION = 0.6     
SNAPSHOT_DIR = "traffic_snaps"
LOG_FILE = "traffic_report.csv"
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

model = YOLO('yolov8m.pt')

def find_camera():
    for i in range(10):
        cap = cv2.VideoCapture(i)
        if cap.isOpened(): return cap
    return None

cap = find_camera()
if not cap: exit()

# --- State ---
vehicle_data = {}   
total_count = 0
class_names = model.names

# CSV Setup
with open(LOG_FILE, "a", newline="") as f:
    f.seek(0, 2)
    if f.tell() == 0:
        csv.writer(f).writerow(["timestamp", "id", "type", "speed_kmh", "snapshot"])

print("-" * 50)
print(" ROAD MASTER PRO ENABLED ")
print(" - Virtual Line counting activated")
print("-" * 50)

while True:
    ret, frame = cap.read()
    if not ret: break
    h, w, _ = frame.shape
    line_y = int(h * LINE_Y_POSITION)
    current_time = time.time()

    results = model.track(frame, persist=True, conf=0.25, imgsz=1088, tracker="bytetrack.yaml", verbose=False)

    for r in results:
        if r.boxes.id is None: continue
        
        boxes = r.boxes.xyxy.cpu().numpy().astype(int)
        track_ids = r.boxes.id.cpu().numpy().astype(int)
        cls_ids = r.boxes.cls.cpu().numpy().astype(int)

        for box, t_id, cls_id in zip(boxes, track_ids, cls_ids):
            x1, y1, x2, y2 = box
            center_y = (y1 + y2) / 2
            obj_type = class_names[cls_id]

            if t_id not in vehicle_data:
                vehicle_data[t_id] = {'start_y': center_y, 'start_time': current_time, 'crossed': False}
            
            data = vehicle_data[t_id]

            if not data['crossed']:
                # Detect crossing the line
                if center_y > line_y:
                    data['crossed'] = True
                    total_count += 1
                    
                    # Final Speed
                    pixel_dist = abs(center_y - data['start_y'])
                    time_diff = current_time - data['start_time']
                    speed_kmh = 0
                    if time_diff > 0.5:
                        speed_kmh = ((pixel_dist / h) * ROAD_DISTANCE_METERS / time_diff) * 3.6
                    
                    # Snapshot
                    snap_name = f"trip_{t_id}_{obj_type}.jpg"
                    crop = frame[max(0, y1):y2, max(0, x1):x2]
                    if crop.size > 0:
                        cv2.imwrite(os.path.join(SNAPSHOT_DIR, snap_name), crop)
                    
                    # Log
                    with open(LOG_FILE, "a", newline="") as f:
                        csv.writer(f).writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), t_id, obj_type, f"{speed_kmh:.1f}", snap_name])
                    
                    print(f" [▶] {obj_type.upper()} #{t_id} crossed at {speed_kmh:.1f} km/h")

            # Draw
            color = (0, 255, 0) if data['crossed'] else (255, 255, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{obj_type} #{t_id}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # UI
    cv2.line(frame, (0, line_y), (w, line_y), (0, 0, 255), 3)
    cv2.putText(frame, f"TOTAL VEHICLES: {total_count}", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Road Master Pro", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()

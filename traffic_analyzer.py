## ====================================================================
## PRO TRAFFIC MASTER (Speed + Jam + Flow Analysis)
## ====================================================================
from ultralytics import YOLO
import cv2
import numpy as np
import time
from datetime import datetime

# --- Calibration ---
# How many meters of road do you see from the bottom to the top of the screen?
# Adjust this to get accurate km/h!
ROAD_DISTANCE_METERS = 30 
TRAFFIC_CLASSES = [2, 3, 5, 7] # car, motorcycle, bus, truck

# Use Medium model for better car/truck distinction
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
if not cap: exit()

# --- State ---
vehicle_data = {} # track_id -> { 'start_time', 'start_y', 'speed' }
confirmed_ids = set() # Just to count total unique vehicles

print("-" * 50)
print(" ROAD TRAFFIC MASTER ANALYZER ")
print(" Optimized for Distant Road Views ")
print(" Press 'q' to quit ")
print("-" * 50)

while True:
    ret, frame = cap.read()
    if not ret: break
    h, w, _ = frame.shape
    current_time = time.time()

    # Run Tracking with High Resolution (1088)
    # imgsz=1088 makes far-away cars much clearer to the AI
    results = model.track(frame, persist=True, classes=TRAFFIC_CLASSES, 
                          conf=0.25, imgsz=1088, tracker="bytetrack.yaml", verbose=False)

    active_vehicles = 0
    speeds = []

    for r in results:
        if r.boxes.id is None: continue
        
        boxes = r.boxes.xyxy.cpu().numpy().astype(int)
        track_ids = r.boxes.id.cpu().numpy().astype(int)
        
        active_vehicles = len(track_ids)

        for box, t_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box
            center_y = (y1 + y2) / 2
            confirmed_ids.add(t_id)

            # Speed Calc
            if t_id not in vehicle_data:
                vehicle_data[t_id] = {'start_time': current_time, 'start_y': center_y, 'speed': 0}
            else:
                data = vehicle_data[t_id]
                pixel_dist = abs(center_y - data['start_y'])
                time_elapsed = current_time - data['start_time']
                
                if time_elapsed > 1.0: # Need 1 second of data for stable speed
                    meters = (pixel_dist / h) * ROAD_DISTANCE_METERS
                    speed_kmh = (meters / time_elapsed) * 3.6
                    data['speed'] = speed_kmh
                    if speed_kmh > 2: # Ignore vibrations
                        speeds.append(speed_kmh)

            # Box Visuals
            curr_s = vehicle_data[t_id]['speed']
            # Color logic: Red = Stationary, Green = Fast
            color = (0, 255, 0) if curr_s > 10 else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{curr_s:.0f} km/h", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 2)

    # --- TRAFFIC ALGORITHM ---
    avg_speed = np.mean(speeds) if speeds else 0
    
    if active_vehicles >= 10 and avg_speed < 8:
        jam_status = "!!! TRAFFIC JAM !!!"
        jam_color = (0, 0, 255)
    elif active_vehicles >= 5 and avg_speed < 20:
        jam_status = "High Density / Slow"
        jam_color = (0, 165, 255)
    else:
        jam_status = "Normal Flow"
        jam_color = (0, 255, 0)

    # Dashboard
    overlay = frame.copy()
    cv2.rectangle(overlay, (0,0), (350, 130), (0,0,0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    cv2.putText(frame, f"STATUS: {jam_status}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, jam_color, 2)
    cv2.putText(frame, f"Avg Speed: {avg_speed:.1f} km/h", (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    cv2.putText(frame, f"Unique Vehicles Today: {len(confirmed_ids)}", (15, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    cv2.imshow("Road Pattern Master", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()

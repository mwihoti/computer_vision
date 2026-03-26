## ====================================================================
## SMART TRACKER V2 (RetinaFace + YOLO v8)
## ====================================================================
## This version is optimized for Arch Linux / Python 3.12.
## It uses DeepFace + RetinaFace for extreme accuracy at distance.
##
## Features:
## 1. RetinaFace: Best-in-class face detection for small/distant faces.
## 2. VGG-Face: Highly accurate face representation.
## 3. YOLO Body Tracking: Maintains identity even when face is hidden.
## ====================================================================

import os
# Suppress TensorFlow logging to keep terminal clean
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

from ultralytics import YOLO
from deepface import DeepFace
import cv2
import csv
import numpy as np
from datetime import datetime
import warnings

# Ignore minor TensorFlow warnings
warnings.filterwarnings("ignore")

# --- Configuration ---
SNAPSHOTS_DIR = "snapshots_v2"
LOG_FILE = "attendance_v2.csv"
CONFIDENCE_THRESHOLD = 0.25
# DISTANCE_METRIC: 'cosine' is best for face recognition
METRIC = "cosine"
# THRESHOLD: Lower is stricter. 0.4 is standard for VGG-Face + Cosine
MATCH_THRESHOLD = 0.4
# Use RetinaFace for detection (powerful but slower)
DETECTOR_BACKEND = "retinaface" 

os.makedirs(SNAPSHOTS_DIR, exist_ok=True)

# --- Load YOLO Model ---
model = YOLO("yolov8s.pt")

def find_camera():
    for index in range(10):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            print(f"[#] Camera found at index {index}")
            return cap
        cap.release()
    return None

cap = find_camera()
if cap is None:
    print("[!] Error: No webcam found.")
    exit()

# --- State ---
id_to_name = {}
known_face_db = [] # List of tuples: (name, encoding)
person_counter = 0

# CSV Setup
with open(LOG_FILE, "a", newline="") as f:
    f.seek(0, 2)
    if f.tell() == 0:
        csv.writer(f).writerow(["name", "yolo_id", "timestamp", "snapshot"])

print("=" * 60)
print("  SMART TRACKER V2 - HUB ATTENDANCE")
print("=" * 60)
print(f"  Detector: {DETECTOR_BACKEND.upper()}")
print(f"  Model:    VGG-Face")
print("  Press 'q' to quit")
print("-" * 60)
print("[*] Initializing models (first run may take a moment)...")

def verify_face(img_crop):
    """
    Attempts to identify a face in the crop.
    Returns: name (str) or None if new/not found.
    """
    try:
        # DeepFace.represent returns a list of encodings (in case of multiple faces)
        results = DeepFace.represent(
            img_path=img_crop,
            model_name="VGG-Face",
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=True, # We want to make sure it's actually a face
            align=True
        )
        
        if not results:
            return None
        
        # We take the first face found in the crop
        current_encoding = results[0]["embedding"]
        
        best_match = None
        min_dist = MATCH_THRESHOLD
        
        for name, saved_encoding in known_face_db:
            # Manually calculate cosine distance
            # Cosine distance = 1 - Cosine Similarity
            a = np.array(current_encoding)
            b = np.array(saved_encoding)
            dist = 1 - (np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            
            if dist < min_dist:
                min_dist = dist
                best_match = name
        
        return best_match, current_encoding
    except Exception:
        # No face detected in this crop
        return None, None

frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret: break
    frame_count += 1

    # Only process face logic every 5 frames to maintain FPS
    # YOLO body tracking runs every frame for smoothness
    results = model.track(frame, persist=True, classes=[0], conf=CONFIDENCE_THRESHOLD, 
                          tracker="bytetrack.yaml", verbose=False)

    for r in results:
        if r.boxes.id is None: continue
        
        boxes = r.boxes.xyxy.cpu().numpy().astype(int)
        track_ids = r.boxes.id.cpu().numpy().astype(int)
        confs = r.boxes.conf.cpu().numpy()

        for box, t_id, conf in zip(boxes, track_ids, confs):
            x1, y1, x2, y2 = box
            
            # Check if this body is already linked to a name
            name = id_to_name.get(t_id)

            # If unknown, try face identification every few frames
            if name is None and frame_count % 5 == 0:
                # Add margin to the crop for better face detection
                h, w, _ = frame.shape
                pad = 10
                crop = frame[max(0, y1-pad):min(h, y2+pad), max(0, x1-pad):min(w, x2+pad)]
                
                if crop.size > 0:
                    matched_name, new_encoding = verify_face(crop)
                    
                    if matched_name:
                        # Recognized!
                        id_to_name[t_id] = matched_name
                        name = matched_name
                    elif new_encoding is not None:
                        # It's a face, but not in our database -> New Person
                        person_counter += 1
                        name = f"Person_{person_counter}"
                        known_face_db.append((name, new_encoding))
                        id_to_name[t_id] = name
                        
                        # Logging
                        ts = datetime.now().strftime("%H:%M:%S")
                        snap_path = f"{name}_{datetime.now().strftime('%H%M%S')}.jpg"
                        cv2.imwrite(os.path.join(SNAPSHOTS_DIR, snap_path), crop)
                        with open(LOG_FILE, "a", newline="") as f:
                            csv.writer(f).writerow([name, t_id, datetime.now(), snap_path])
                        
                        print(f" [+] Verified: {name} (Distance check pass)")

            # Visuals
            color = (0, 255, 0) if name else (0, 255, 255)
            label = f"{name}" if name else f"Scanning... ID:{t_id}"
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Dashboard Overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (250, 50), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
    cv2.putText(frame, f"Verified: {person_counter}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Hub Attendance V2", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
print(f"\n[*] Session Closed. Total unique people: {person_counter}")

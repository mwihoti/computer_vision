## ====================================================================
## HYBRID ATTENDANCE TRACKER (Body + Face Tracking)
## ====================================================================
## This script solves the "far away" and "no face" problem.
##
## Logic:
## 1. Detect people at ANY distance using YOLO Body Tracking.
## 2. Assign every body a temporary "Guest ID".
## 3. As long as a guest is visible, keep looking for their face.
## 4. When a face matches a known person, "link" that body to that name.
## 5. If they look away or move far back, we already know who they are
##    because we are still tracking their body!
## ====================================================================

from ultralytics import YOLO
import face_recognition
import cv2
import os
import csv
import numpy as np
from datetime import datetime

# Settings
SNAPSHOTS_DIR = "snapshots_smart"
LOG_FILE = "attendance_smart.csv"
CONFIDENCE_THRESHOLD = 0.3
FACE_MATCH_TOLERANCE = 0.55  # slightly stricter for accuracy
PROCESS_EVERY_N_FRAMES = 2   # faster processing

os.makedirs(SNAPSHOTS_DIR, exist_ok=True)

# Load YOLO
model = YOLO("yolov8n.pt")

def find_camera():
    for index in range(10):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            print(f"Camera found at index {index}")
            return cap
        cap.release()
    return None

cap = find_camera()
if cap is None:
    print("Error: Could not find any available webcam")
    exit()

# State Management
# tracker_id_to_name: maps YOLO IDs (e.g. 5) to Face Names (e.g. "Person_1")
id_to_name = {} 
# known_faces: stores the fingerprints of people we've verified
known_face_encodings = []
known_face_names = []
# unique_count: total unique people verified by face
verified_people_count = 0

# CSV Setup
with open(LOG_FILE, "a", newline="") as f:
    f.seek(0, 2)
    if f.tell() == 0:
        writer = csv.writer(f)
        writer.writerow(["name", "yolo_id", "timestamp", "snapshot"])

print("=" * 60)
print("  HYBRID SMART TRACKER (Distance + Face Recognition)")
print("=" * 60)
print("  - Yellow Box: Person detected (Too far / Face not visible)")
print("  - Green Box:  Person IDENTIFIED by face")
print("  Press 'q' to quit")
print("=" * 60)

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret: break
    frame_count += 1

    # Detect and Track bodies (accurate at any distance)
    # persist=True makes YOLO remember bodies across frames
    results = model.track(frame, persist=True, classes=[0], conf=CONFIDENCE_THRESHOLD, verbose=False)

    for r in results:
        if r.boxes.id is None: continue
        
        # Get body boxes and YOLO tracking IDs
        boxes = r.boxes.xyxy.cpu().numpy().astype(int)
        track_ids = r.boxes.id.cpu().numpy().astype(int)
        confidences = r.boxes.conf.cpu().numpy()

        for box, track_id, conf in zip(boxes, track_ids, confidences):
            x1, y1, x2, y2 = box
            
            # 1. Have we already identified this specific body track?
            name = id_to_name.get(track_id)

            # 2. If not identified yet, try to find a face
            if name is None and frame_count % PROCESS_EVERY_N_FRAMES == 0:
                person_crop = frame[y1:max(y1+1, y2), x1:max(x1+1, x2)]
                if person_crop.size > 0:
                    rgb_crop = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
                    
                    # Look for face
                    face_locs = face_recognition.face_locations(rgb_crop)
                    if len(face_locs) > 0:
                        face_enc = face_recognition.face_encodings(rgb_crop, face_locs)[0]
                        
                        # Compare with known faces
                        match_index = -1
                        if known_face_encodings:
                            matches = face_recognition.compare_faces(known_face_encodings, face_enc, tolerance=FACE_MATCH_TOLERANCE)
                            if True in matches:
                                match_index = matches.index(True)
                        
                        if match_index != -1:
                            # We found a match in our database!
                            name = known_face_names[match_index]
                            id_to_name[track_id] = name
                        else:
                            # Brand New Person
                            verified_people_count += 1
                            name = f"Person_{verified_people_count}"
                            known_face_encodings.append(face_enc)
                            known_face_names.append(name)
                            id_to_name[track_id] = name
                            
                            # Log and Snap
                            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            snap_name = f"{name}_{datetime.now().strftime('%H%M%S')}.jpg"
                            cv2.imwrite(os.path.join(SNAPSHOTS_DIR, snap_name), person_crop)
                            with open(LOG_FILE, "a", newline="") as f:
                                csv.writer(f).writerow([name, track_id, ts, snap_name])
                            print(f" [+] Identified: {name} (Track ID: {track_id})")

            # 3. Draw UI
            if name:
                # IDENTIFIED (Green)
                color = (0, 255, 0)
                label = f"{name} ({conf:.0%})"
            else:
                # UNVERIFIED (Yellow) - We see them but don't know who they are yet
                color = (0, 255, 255)
                label = f"Verifying... ID:{track_id}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Global UI
    cv2.putText(frame, f"Verified People: {verified_people_count}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    cv2.imshow("Hybrid Attendance Tracker", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
print(f"\nSession Ended. Total unique people identified: {verified_people_count}")

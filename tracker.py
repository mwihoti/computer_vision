## ====================================================================
## SECTION 1: IMPORTS
## ====================================================================
## We import the tools we need:
## - YOLO: the object detection + tracking model
## - cv2 (OpenCV): for reading the camera and drawing on frames
## - os: for creating directories to store snapshots
## - csv: for saving attendance data to a file
## - datetime: for timestamping when each person was first seen
## ====================================================================

from ultralytics import YOLO
import cv2
import os
import csv
from datetime import datetime


## ====================================================================
## SECTION 2: CONFIGURATION
## ====================================================================
## These are settings you can tweak:
## - SNAPSHOTS_DIR: folder where person photos will be saved
## - LOG_FILE: CSV file that records attendance
## - CONFIDENCE_THRESHOLD: how confident the model must be (0.0 to 1.0)
##   Lower = more detections but more false positives
##   Higher = fewer detections but more accurate
## ====================================================================

SNAPSHOTS_DIR = "snapshots"
LOG_FILE = "attendance_tracker.csv"
CONFIDENCE_THRESHOLD = 0.3


## ====================================================================
## SECTION 3: CREATE SNAPSHOTS DIRECTORY
## ====================================================================
## os.makedirs creates the folder if it doesn't exist.
## exist_ok=True means "don't crash if it already exists"
## ====================================================================

os.makedirs(SNAPSHOTS_DIR, exist_ok=True)


## ====================================================================
## SECTION 4: LOAD THE YOLO MODEL
## ====================================================================
## 'yolov8n.pt' is the "nano" (smallest/fastest) model.
## It was trained on the COCO dataset which includes 80 object types.
## Class ID 0 = "person" — that's the one we care about.
## ====================================================================

model = YOLO("yolov8n.pt")


## ====================================================================
## SECTION 5: AUTO-DETECT CAMERA
## ====================================================================
## USB cameras can change their index (/dev/video0, /dev/video2, etc.)
## between reboots. This function tries indices 0-9 and returns the
## first working camera.
##
## cv2.VideoCapture(index) creates a camera connection.
## cap.isOpened() returns True if the connection succeeded.
## ====================================================================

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


## ====================================================================
## SECTION 6: TRACKING STATE
## ====================================================================
## seen_ids: a Python SET that stores every tracking ID we've seen.
##   - Sets automatically prevent duplicates
##   - If person #5 appears in 100 frames, the set only stores {5}
##   - This is how we avoid double-counting!
##
## We also write the CSV header if the file is new.
## ====================================================================

seen_ids = set()

with open(LOG_FILE, "a", newline="") as f:
    f.seek(0, 2)
    if f.tell() == 0:
        writer = csv.writer(f)
        writer.writerow(["track_id", "first_seen_timestamp", "snapshot_file"])

print("=" * 50)
print("  ROOM ATTENDANCE TRACKER (with snapshots)")
print("=" * 50)
print(f"Snapshots saved to: {SNAPSHOTS_DIR}/")
print(f"Attendance log: {LOG_FILE}")
print("Press 'q' to quit.")
print("=" * 50)
print()


## ====================================================================
## SECTION 7: MAIN LOOP
## ====================================================================
## This is where the magic happens, frame by frame:
##
## 1. cap.read() captures one frame from the webcam
##    - ret: True if frame was captured successfully
##    - frame: the actual image (a numpy array of pixels)
##
## 2. model.track() is the KEY DIFFERENCE from model():
##    - Instead of just detecting, it TRACKS objects across frames
##    - persist=True: keeps track IDs consistent across frames
##      (without this, IDs would reset every frame!)
##    - classes=[0]: only track class 0 ("person"), ignore others
##    - conf: minimum confidence threshold
##    - verbose=False: don't print YOLO's own output every frame
##
## 3. For each detection, we check if it has a tracking ID:
##    - r.boxes.id contains the tracking IDs (None if tracking failed)
##    - We check if this ID is NEW (not in seen_ids)
##    - If new: save snapshot, log to CSV, add to seen_ids
##
## 4. We draw bounding boxes and IDs on the frame for visualization
## ====================================================================

while True:
    ret, frame = cap.read()
    if not ret:
        break

    ## ------------------------------------------------------------------
    ## STEP 7a: RUN TRACKING
    ## ------------------------------------------------------------------
    ## model.track() does TWO things in one call:
    ##   1. Detects all objects in the frame (like model() does)
    ##   2. Assigns each detection a persistent tracking ID
    ##
    ## The tracker uses ByteTrack algorithm internally, which matches
    ## detections across frames based on position and motion.
    ## ------------------------------------------------------------------
    results = model.track(
        frame,
        persist=True,          # keep IDs consistent across frames
        classes=[0],           # only track people (class 0)
        conf=CONFIDENCE_THRESHOLD,
        verbose=False
    )

    for r in results:
        ## --------------------------------------------------------------
        ## STEP 7b: CHECK IF TRACKING IDs EXIST
        ## --------------------------------------------------------------
        ## Sometimes the tracker can't assign an ID (e.g., if a person
        ## appears for just 1 frame). In that case, r.boxes.id is None.
        ## We skip those — we only care about confirmed tracked people.
        ## --------------------------------------------------------------
        if r.boxes.id is None:
            continue

        ## --------------------------------------------------------------
        ## STEP 7c: PROCESS EACH TRACKED PERSON
        ## --------------------------------------------------------------
        ## We loop through each tracked person using zip():
        ##   - box: the bounding box coordinates [x1, y1, x2, y2]
        ##   - track_id: the unique ID assigned by the tracker
        ##   - conf: how confident the model is (0.0 to 1.0)
        ##
        ## box.xyxy[0] gives us the 4 corner coordinates:
        ##   x1, y1 = top-left corner
        ##   x2, y2 = bottom-right corner
        ## These define the rectangle around the detected person.
        ## --------------------------------------------------------------
        for box, track_id, conf in zip(r.boxes.xyxy, r.boxes.id, r.boxes.conf):
            track_id = int(track_id)
            x1, y1, x2, y2 = map(int, box)

            ## ----------------------------------------------------------
            ## STEP 7d: NEW PERSON DETECTED!
            ## ----------------------------------------------------------
            ## If this track_id is NOT in our seen_ids set, this is a
            ## NEW person we haven't counted yet.
            ##
            ## We do three things:
            ##   1. Crop their image from the frame and save as snapshot
            ##   2. Log their ID and timestamp to the CSV file
            ##   3. Add their ID to seen_ids so we don't count them again
            ##
            ## frame[y1:y2, x1:x2] is numpy array slicing:
            ##   - frame is a 3D array: [height, width, color_channels]
            ##   - [y1:y2, x1:x2] crops the rectangle of the person
            ## ----------------------------------------------------------
            if track_id not in seen_ids:
                seen_ids.add(track_id)
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                # Crop the person from the frame and save as image
                person_crop = frame[y1:y2, x1:x2]
                snapshot_filename = f"person_{track_id}_{datetime.now().strftime('%H%M%S')}.jpg"
                snapshot_path = os.path.join(SNAPSHOTS_DIR, snapshot_filename)
                cv2.imwrite(snapshot_path, person_crop)

                # Log to CSV
                with open(LOG_FILE, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([track_id, timestamp, snapshot_filename])

                print(f"  NEW PERSON #{track_id} detected at {timestamp}")
                print(f"  Snapshot saved: {snapshot_path}")
                print()

            ## ----------------------------------------------------------
            ## STEP 7e: DRAW BOUNDING BOX ON FRAME
            ## ----------------------------------------------------------
            ## cv2.rectangle draws a box around the person:
            ##   - (x1, y1) to (x2, y2) defines the rectangle
            ##   - (0, 255, 0) = green color in BGR format
            ##   - 2 = line thickness in pixels
            ##
            ## cv2.putText writes the person's ID above the box:
            ##   - f"ID:{track_id}" is the text to display
            ##   - (x1, y1 - 10) positions text 10px above the box
            ##   - cv2.FONT_HERSHEY_SIMPLEX = a clean font
            ##   - 0.7 = font scale, (0, 255, 0) = green, 2 = thickness
            ## ----------------------------------------------------------
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"ID:{track_id} ({conf:.0%})"
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    ## ------------------------------------------------------------------
    ## STEP 7f: DISPLAY UNIQUE COUNT ON SCREEN
    ## ------------------------------------------------------------------
    ## We show the total unique people count in the top-left corner.
    ## len(seen_ids) = how many unique IDs we've collected.
    ## ------------------------------------------------------------------
    count_text = f"Unique People: {len(seen_ids)}"
    cv2.putText(frame, count_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Attendance Tracker", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


## ====================================================================
## SECTION 8: CLEANUP
## ====================================================================
## When the loop ends (user pressed 'q' or camera disconnected):
##   - Release the camera so other apps can use it
##   - Close the OpenCV display window
##   - Print a final summary
## ====================================================================

cap.release()
cv2.destroyAllWindows()

print()
print("=" * 50)
print(f"  SESSION COMPLETE")
print(f"  Total unique people counted: {len(seen_ids)}")
print(f"  Snapshots saved in: {SNAPSHOTS_DIR}/")
print(f"  Attendance log: {LOG_FILE}")
print("=" * 50)

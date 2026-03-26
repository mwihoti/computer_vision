"""
Export YOLO models to ONNX format for use with the Rust CV pipeline.
Run this ONCE before building the Rust project:
    python export_onnx.py
"""
from ultralytics import YOLO

# Export YOLOv8m (used by object_counter and traffic_analyzer)
print("[*] Exporting yolov8m.pt -> yolov8m.onnx ...")
model_m = YOLO('yolov8m.pt')
model_m.export(format='onnx', imgsz=1088, simplify=True)
print("[✓] yolov8m.onnx ready")

# Export YOLOv8s (used by attendance/main)
print("[*] Exporting yolov8s.pt -> yolov8s.onnx ...")
model_s = YOLO('yolov8s.pt')
model_s.export(format='onnx', imgsz=640, simplify=True)
print("[✓] yolov8s.onnx ready")

print("\n[✓] All models exported! You can now build the Rust project:")
print("    cd rust_cv && cargo build --release")

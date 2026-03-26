// ====================================================================
// PERSISTENT OBJECT TRACKER (with Snapshots) — Rust Port
// ====================================================================
// Port of object_counter.py
// Remembers every unique object seen (all 80 COCO classes) and saves
// a snapshot of each new discovery.
// ====================================================================

use anyhow::Result;
use chrono::Local;
use opencv::core::{Mat, MatTraitConst, Scalar};
use opencv::highgui;
use opencv::imgcodecs;
use opencv::videoio::VideoCaptureTrait;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;

use room_attendance_cv::tracker::SimpleTracker;
use room_attendance_cv::utils;
use room_attendance_cv::yolo::YoloModel;

const SNAPSHOT_DIR: &str = "snapshots_objects_rust";
const LOG_FILE: &str = "persistent_objects_rust.csv";
const CONFIDENCE_THRESHOLD: f32 = 0.3;

fn main() -> Result<()> {
    // Create snapshot directory
    fs::create_dir_all(SNAPSHOT_DIR)?;

    // Initialize CSV (write header if file is new/empty)
    let csv_is_new = !std::path::Path::new(LOG_FILE).exists()
        || fs::metadata(LOG_FILE).map(|m| m.len() == 0).unwrap_or(true);
    if csv_is_new {
        let mut f = fs::File::create(LOG_FILE)?;
        writeln!(f, "timestamp,class_name,track_id,snapshot_file")?;
    }

    // Load YOLO model (Medium — export yolov8m.pt to yolov8m.onnx first!)
    println!("[*] Loading YOLOv8m ONNX model...");
    let mut model = YoloModel::new("../yolov8m.onnx", 1088)?;
    println!("[✓] Model loaded");

    // Find camera
    let mut cap = utils::find_camera()?;
    let mut tracker = SimpleTracker::new();

    // Memory: { "person" -> {1, 2}, "chair" -> {3, 4, 5} }
    let mut seen_ids_per_class: HashMap<String, HashSet<i32>> = HashMap::new();

    println!("{}", "-".repeat(50));
    println!(" NAKED EYE OBJECT TRACKER (Rust Edition)");
    println!(" Snapshots saved to: {}/", SNAPSHOT_DIR);
    println!(" Press 'q' to quit");
    println!("{}", "-".repeat(50));

    loop {
        let mut frame = Mat::default();

        // Try to read frame. If it fails, attempt to reconnect.
        if !cap.read(&mut frame).unwrap_or(false) || frame.empty() {
            println!("[!] Connection lost. Attempting to reconnect in 2 seconds...");
            std::thread::sleep(std::time::Duration::from_secs(2));
            if let Ok(new_cap) = utils::find_camera() {
                cap = new_cap;
                println!("[✓] Reconnected!");
            }
            continue;
        }

        // Run YOLO detection (all classes, no filter)
        let detections = model.detect(&frame, CONFIDENCE_THRESHOLD, None)?;

        // Update tracker
        let tracked = tracker.update(&detections);

        for obj in &tracked {
            let x1 = obj.x1 as i32;
            let y1 = obj.y1 as i32;
            let x2 = obj.x2 as i32;
            let y2 = obj.y2 as i32;
            let obj_name = YoloModel::class_name(obj.class_id).to_string();

            // 1. Initialize class set if new
            let ids = seen_ids_per_class
                .entry(obj_name.clone())
                .or_insert_with(HashSet::new);

            // 2. If this is a NEW unique ID we've never seen...
            if ids.insert(obj.id) {
                // --- TAKE SNAPSHOT ---
                let timestamp_str = Local::now().format("%Y%m%d_%H%M%S").to_string();
                let snap_filename = format!("{}_{}_{}_.jpg", obj_name, obj.id, timestamp_str);
                let snap_path = format!("{}/{}", SNAPSHOT_DIR, snap_filename);

                if let Ok(Some(crop)) = utils::safe_crop(&frame, x1, y1, x2, y2) {
                    let params = opencv::core::Vector::<i32>::new();
                    let _ = imgcodecs::imwrite(&snap_path, &crop, &params);
                }

                // --- LOG TO CSV ---
                let ts = Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
                let mut f = fs::OpenOptions::new().append(true).open(LOG_FILE)?;
                writeln!(f, "{},{},{},{}", ts, obj_name, obj.id, snap_filename)?;

                println!(" [+] Discovered: {} #{}", obj_name, obj.id);
            }

            // Visuals: Box + Name + ID
            let label = format!("{} #{}", obj_name, obj.id);
            utils::draw_box(
                &mut frame,
                x1, y1, x2, y2,
                &label,
                Scalar::new(255.0, 0.0, 0.0, 0.0),
            )?;
        }

        // UI Overlay: Dashboard
        let mut y_offset = 30;
        utils::draw_text(
            &mut frame,
            "TOTAL UNIQUE SEEN:",
            10, y_offset,
            0.7,
            Scalar::new(0.0, 0.0, 255.0, 0.0),
            2,
        )?;
        for (name, ids) in &seen_ids_per_class {
            y_offset += 25;
            let text = format!("- {}: {}", name, ids.len());
            utils::draw_text(
                &mut frame,
                &text,
                20, y_offset,
                0.6,
                Scalar::new(0.0, 255.0, 0.0, 0.0),
                2,
            )?;
        }

        highgui::imshow("Object Tracker (Rust)", &frame)?;
        if highgui::wait_key(1)? & 0xFF == 'q' as i32 {
            break;
        }
    }

    println!("\n[*] Final counts:");
    for (name, ids) in &seen_ids_per_class {
        println!("    {}: {} unique", name, ids.len());
    }

    Ok(())
}

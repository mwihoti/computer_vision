// ====================================================================
// ADVANCED HUB ATTENDANCE (Person Tracking + Snapshots) — Rust Port
// ====================================================================
// Port of main.py
//
// NOTE: The original uses DeepFace for gender analysis. DeepFace has
// no Rust equivalent, so this version does person tracking + counting
// + snapshots WITHOUT gender classification. To add gender analysis,
// you would need a separate ONNX gender classification model and
// a face detection model (e.g., RetinaFace exported to ONNX).
// ====================================================================

use anyhow::Result;
use chrono::Local;
use opencv::core::{Mat, MatTraitConst, Scalar};
use opencv::highgui;
use opencv::imgcodecs;
use opencv::imgproc;
use opencv::videoio::VideoCaptureTrait;
use std::collections::HashSet;
use std::fs;
use std::io::Write;

use room_attendance_cv::tracker::SimpleTracker;
use room_attendance_cv::utils;
use room_attendance_cv::yolo::YoloModel;

const SNAPSHOTS_DIR: &str = "people_snapshots_rust";
const LOG_FILE: &str = "attendance_rust.csv";

// COCO class 0 = person
const PERSON_CLASS: &[usize] = &[0];

/// Simple blur detection using Laplacian variance
/// (Same method as the Python version's is_blurry())
fn is_blurry(image: &Mat, threshold: f64) -> Result<bool> {
    let mut gray = Mat::default();
    imgproc::cvt_color(image, &mut gray, imgproc::COLOR_BGR2GRAY, 0, opencv::core::AlgorithmHint::ALGO_HINT_DEFAULT)?;

    let mut laplacian = Mat::default();
    imgproc::laplacian(
        &gray, &mut laplacian, opencv::core::CV_64F,
        1, 1.0, 0.0, opencv::core::BORDER_DEFAULT,
    )?;

    // Compute mean and stddev of Laplacian
    let mut mean_val = Mat::default();
    let mut stddev_val = Mat::default();
    opencv::core::mean_std_dev(&laplacian, &mut mean_val, &mut stddev_val, &opencv::core::no_array())?;

    // Variance = stddev^2  (stddev_val is a 1x1 Mat with the value)
    let stddev_ptr = stddev_val.at_2d::<f64>(0, 0)?;
    let variance = stddev_ptr * stddev_ptr;
    Ok(variance < threshold)
}

fn main() -> Result<()> {
    // Create snapshot directory
    fs::create_dir_all(SNAPSHOTS_DIR)?;

    // Initialize CSV
    let csv_is_new = !std::path::Path::new(LOG_FILE).exists()
        || fs::metadata(LOG_FILE).map(|m| m.len() == 0).unwrap_or(true);
    if csv_is_new {
        let mut f = fs::File::create(LOG_FILE)?;
        writeln!(f, "timestamp,person_id,snapshot")?;
    }

    // Load YOLO model (Small — same as original main.py)
    println!("[*] Loading YOLOv8s ONNX model...");
    let mut model = YoloModel::new("../yolov8s.onnx", 640)?;
    println!("[✓] Model loaded");

    let mut cap = utils::find_camera()?;
    let mut tracker = SimpleTracker::new();

    // State
    let mut processed_ids: HashSet<i32> = HashSet::new();

    println!("{}", "-".repeat(50));
    println!(" HUB ATTENDANCE TRACKER (Rust Edition)");
    println!(" Person detection + tracking + snapshots");
    println!(" (Gender analysis requires separate ONNX model)");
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

        // Track people only (class 0)
        let detections = model.detect(&frame, 0.3, Some(PERSON_CLASS))?;
        let tracked = tracker.update(&detections);

        for obj in &tracked {
            let x1 = obj.x1 as i32;
            let y1 = obj.y1 as i32;
            let x2 = obj.x2 as i32;
            let y2 = obj.y2 as i32;

            if processed_ids.contains(&obj.id) {
                // Already logged — show green box
                let label = format!("ID:{} | Logged", obj.id);
                utils::draw_box(
                    &mut frame,
                    x1, y1, x2, y2,
                    &label,
                    Scalar::new(0.0, 255.0, 0.0, 0.0),
                )?;
            } else {
                // Not yet logged — try to capture a clear snapshot
                let label = format!("Tracking ID:{}...", obj.id);
                utils::draw_box(
                    &mut frame,
                    x1, y1, x2, y2,
                    &label,
                    Scalar::new(0.0, 255.0, 255.0, 0.0),
                )?;

                // Check if we can take a good snapshot
                if let Ok(Some(crop)) = utils::safe_crop(&frame, x1, y1, x2, y2) {
                    let crop_size = (crop.rows() * crop.cols()) as usize;
                    if crop_size > 1000 {
                        // Check blur quality
                        let blurry = is_blurry(&crop, 40.0).unwrap_or(true);
                        if !blurry {
                            // Good quality frame — save snapshot + log
                            let ts = Local::now().format("%H%M%S").to_string();
                            let snap_name = format!("person_{}_{}.jpg", obj.id, ts);
                            let snap_path = format!("{}/{}", SNAPSHOTS_DIR, snap_name);

                            let params = opencv::core::Vector::<i32>::new();
                            let _ = imgcodecs::imwrite(&snap_path, &crop, &params);

                            // Log to CSV
                            let full_ts =
                                Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
                            let mut f =
                                fs::OpenOptions::new().append(true).open(LOG_FILE)?;
                            writeln!(f, "{},{},{}", full_ts, obj.id, snap_name)?;

                            println!(" [✓] Logged person ID {}", obj.id);
                            processed_ids.insert(obj.id);
                        }
                    }
                }
            }
        }

        // Dashboard overlay
        let total_text = format!("People logged: {}", processed_ids.len());
        utils::draw_text(
            &mut frame,
            &total_text,
            10, 30,
            0.8,
            Scalar::new(0.0, 255.0, 0.0, 0.0),
            2,
        )?;

        let tracking_text = format!("Currently tracking: {}", tracked.len());
        utils::draw_text(
            &mut frame,
            &tracking_text,
            10, 60,
            0.6,
            Scalar::new(255.0, 255.0, 255.0, 0.0),
            1,
        )?;

        highgui::imshow("Hub Attendance (Rust)", &frame)?;
        if highgui::wait_key(1)? & 0xFF == 'q' as i32 {
            break;
        }
    }

    println!("\n[*] Total unique people logged: {}", processed_ids.len());
    Ok(())
}

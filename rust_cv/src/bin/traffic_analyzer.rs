// ====================================================================
// PRO TRAFFIC MASTER (Speed + Jam + Flow Analysis) — Rust Port
// ====================================================================
// Port of traffic_analyzer.py
// Tracks vehicles, estimates speed from pixel displacement,
// and detects traffic jams.
// ====================================================================

use anyhow::Result;
use opencv::core::{Mat, MatTraitConst, Scalar};
use opencv::highgui;
use opencv::videoio::VideoCaptureTrait;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

use room_attendance_cv::tracker::SimpleTracker;
use room_attendance_cv::utils;
use room_attendance_cv::yolo::YoloModel;

// --- Calibration ---
// How many meters of road from bottom to top of screen?
const ROAD_DISTANCE_METERS: f32 = 30.0;

// COCO class IDs for vehicles: car=2, motorcycle=3, bus=5, truck=7
const TRAFFIC_CLASSES: &[usize] = &[2, 3, 5, 7];

/// Per-vehicle speed tracking data
struct VehicleData {
    start_time: Instant,
    start_y: f32,
    speed: f32,
}

fn main() -> Result<()> {
    // Load YOLO model
    println!("[*] Loading YOLOv8m ONNX model...");
    let mut model = YoloModel::new("../yolov8m.onnx", 1088)?;
    println!("[✓] Model loaded");

    let mut cap = utils::find_camera()?;
    let mut tracker = SimpleTracker::new();

    // State
    let mut vehicle_data: HashMap<i32, VehicleData> = HashMap::new();
    let mut confirmed_ids: HashSet<i32> = HashSet::new();

    println!("{}", "-".repeat(50));
    println!(" ROAD TRAFFIC MASTER ANALYZER (Rust Edition)");
    println!(" Optimized for Distant Road Views");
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
        let h = frame.rows() as f32;

        // Run YOLO detection (vehicles only)
        let detections = model.detect(&frame, 0.25, Some(TRAFFIC_CLASSES))?;

        // Update tracker
        let tracked = tracker.update(&detections);
        let active_vehicles = tracked.len();
        let mut speeds: Vec<f32> = Vec::new();

        for obj in &tracked {
            let x1 = obj.x1 as i32;
            let y1 = obj.y1 as i32;
            let x2 = obj.x2 as i32;
            let y2 = obj.y2 as i32;
            let center_y = (obj.y1 + obj.y2) / 2.0;
            confirmed_ids.insert(obj.id);

            // Speed calculation
            let entry = vehicle_data
                .entry(obj.id)
                .or_insert_with(|| VehicleData {
                    start_time: Instant::now(),
                    start_y: center_y,
                    speed: 0.0,
                });

            let time_elapsed = entry.start_time.elapsed().as_secs_f32();

            if time_elapsed > 1.0 {
                // Need 1 second of data for stable speed
                let pixel_dist = (center_y - entry.start_y).abs();
                let meters = (pixel_dist / h) * ROAD_DISTANCE_METERS;
                let speed_kmh = (meters / time_elapsed) * 3.6;
                entry.speed = speed_kmh;
                if speed_kmh > 2.0 {
                    // Ignore vibrations
                    speeds.push(speed_kmh);
                }
            }

            // Box coloring: Red = Stationary, Green = Fast
            let curr_speed = vehicle_data
                .get(&obj.id)
                .map(|d| d.speed)
                .unwrap_or(0.0);
            let color = if curr_speed > 10.0 {
                Scalar::new(0.0, 255.0, 0.0, 0.0) // Green = moving
            } else {
                Scalar::new(0.0, 0.0, 255.0, 0.0) // Red = stationary
            };

            let label = format!("{:.0} km/h", curr_speed);
            utils::draw_box(&mut frame, x1, y1, x2, y2, &label, color)?;
        }

        // --- TRAFFIC ALGORITHM ---
        let avg_speed = if speeds.is_empty() {
            0.0
        } else {
            speeds.iter().sum::<f32>() / speeds.len() as f32
        };

        let (jam_status, jam_color) = if active_vehicles >= 10 && avg_speed < 8.0 {
            ("!!! TRAFFIC JAM !!!", Scalar::new(0.0, 0.0, 255.0, 0.0))
        } else if active_vehicles >= 5 && avg_speed < 20.0 {
            (
                "High Density / Slow",
                Scalar::new(0.0, 165.0, 255.0, 0.0),
            )
        } else {
            ("Normal Flow", Scalar::new(0.0, 255.0, 0.0, 0.0))
        };

        // Dashboard overlay
        utils::draw_overlay_rect(&mut frame, 0, 0, 350, 130, 0.7)?;

        let status_text = format!("STATUS: {}", jam_status);
        utils::draw_text(&mut frame, &status_text, 15, 35, 0.8, jam_color, 2)?;

        let speed_text = format!("Avg Speed: {:.1} km/h", avg_speed);
        utils::draw_text(
            &mut frame,
            &speed_text,
            15, 75,
            0.7,
            Scalar::new(255.0, 255.0, 255.0, 0.0),
            1,
        )?;

        let count_text = format!("Unique Vehicles Today: {}", confirmed_ids.len());
        utils::draw_text(
            &mut frame,
            &count_text,
            15, 110,
            0.5,
            Scalar::new(200.0, 200.0, 200.0, 0.0),
            1,
        )?;

        highgui::imshow("Road Traffic Master (Rust)", &frame)?;
        if highgui::wait_key(1)? & 0xFF == 'q' as i32 {
            break;
        }
    }

    println!("\n[*] Total unique vehicles seen: {}", confirmed_ids.len());
    Ok(())
}

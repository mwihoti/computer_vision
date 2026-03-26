// ====================================================================
// YOLO v8 ONNX Inference Engine
// ====================================================================
// This replaces `from ultralytics import YOLO` + `model.track()`.
// It handles: model loading, preprocessing (letterbox + normalize),
// inference via ONNX Runtime, and postprocessing (NMS + coordinate scaling).
// ====================================================================

use anyhow::{Context, Result};
use ndarray::{Array4, ArrayViewD, Ix3};
use opencv::prelude::*;
use opencv::core::{Mat, Rect, Scalar, Size, CV_8UC3};
use opencv::imgproc;
use ort::{session::Session, value::Value};

/// COCO class names (80 classes) — same order as YOLOv8 output
pub const COCO_NAMES: [&str; 80] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
];

/// A single detection from YOLO
#[derive(Clone, Debug)]
pub struct YoloDetection {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub confidence: f32,
    pub class_id: usize,
}

/// Wraps an ONNX Runtime session for YOLOv8 inference
pub struct YoloModel {
    session: Session,
    input_size: u32,
}

impl YoloModel {
    /// Load a YOLOv8 ONNX model.
    /// `input_size` should match the export size (e.g. 640, 1088).
    pub fn new(model_path: &str, input_size: u32) -> Result<Self> {
        let session = Session::builder()
            .map_err(|e| anyhow::anyhow!("ort builder error: {:?}", e))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("ort thread error: {:?}", e))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow::anyhow!("ort model load error: {:?}", e))?;

        Ok(Self {
            session,
            input_size,
        })
    }

    /// Run detection on a single frame.
    /// Returns detections above `conf_threshold`.
    /// If `class_filter` is Some, only returns detections with those class IDs.
    pub fn detect(
        &mut self,
        frame: &Mat,
        conf_threshold: f32,
        class_filter: Option<&[usize]>,
    ) -> Result<Vec<YoloDetection>> {
        let (input_tensor, scale, pad_x, pad_y) = self.preprocess(frame)?;
        let input_value = Value::from_array(input_tensor)
            .map_err(|e| anyhow::anyhow!("ort tensor create error: {:?}", e))?;
        let outputs = self.session.run(
            ort::inputs!["images" => input_value]
        ).map_err(|e| anyhow::anyhow!("ort run error: {:?}", e))?;

        // YOLOv8 output: [1, 84, N] — we need [N, 84]
        let (shape, data) = outputs["output0"]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("ort extract error: {:?}", e))?;
        
        let output_raw = ArrayViewD::from_shape(
            shape.iter().map(|&x| x as usize).collect::<Vec<usize>>(),
            data
        )
            .context("Failed to create ndarray view from ort output")?;
        let output = output_raw.into_dimensionality::<Ix3>()
            .context("Output was not 3D")?;
        
        let num_classes = output.shape()[1] - 4; // 80 for COCO
        let num_detections = output.shape()[2];

        // Transpose: [1, 84, N] -> [N, 84]
        let mut detections_raw: Vec<YoloDetection> = Vec::new();

        for i in 0..num_detections {
            let cx = output[[0, 0, i]];
            let cy = output[[0, 1, i]];
            let w = output[[0, 2, i]];
            let h = output[[0, 3, i]];

            // Find best class
            let mut best_score: f32 = 0.0;
            let mut best_class: usize = 0;
            for c in 0..num_classes {
                let score = output[[0, 4 + c, i]];
                if score > best_score {
                    best_score = score;
                    best_class = c;
                }
            }

            if best_score < conf_threshold {
                continue;
            }

            // Apply class filter if provided
            if let Some(filter) = class_filter {
                if !filter.contains(&best_class) {
                    continue;
                }
            }

            // Convert center format to corner format and undo letterbox
            let x1 = (cx - w / 2.0 - pad_x) / scale;
            let y1 = (cy - h / 2.0 - pad_y) / scale;
            let x2 = (cx + w / 2.0 - pad_x) / scale;
            let y2 = (cy + h / 2.0 - pad_y) / scale;

            // Clamp to frame bounds
            let frame_w = frame.cols() as f32;
            let frame_h = frame.rows() as f32;

            detections_raw.push(YoloDetection {
                x1: x1.max(0.0).min(frame_w),
                y1: y1.max(0.0).min(frame_h),
                x2: x2.max(0.0).min(frame_w),
                y2: y2.max(0.0).min(frame_h),
                confidence: best_score,
                class_id: best_class,
            });
        }

        // Apply NMS
        let result = nms(&mut detections_raw, 0.45);
        Ok(result)
    }

    /// Preprocess: letterbox resize, normalize, BGR->RGB, HWC->CHW
    /// Returns: (input_tensor, scale, pad_x, pad_y) for coordinate recovery
    fn preprocess(&self, frame: &Mat) -> Result<(Array4<f32>, f32, f32, f32)> {
        let orig_h = frame.rows() as f32;
        let orig_w = frame.cols() as f32;
        let target = self.input_size as f32;

        // Compute scale to fit frame in target size
        let scale = (target / orig_w).min(target / orig_h);
        let new_w = (orig_w * scale) as i32;
        let new_h = (orig_h * scale) as i32;

        // Resize
        let mut resized = Mat::default();
        imgproc::resize(
            frame, &mut resized,
            Size::new(new_w, new_h),
            0.0, 0.0, imgproc::INTER_LINEAR,
        )?;

        // Letterbox padding (center the resized image)
        let pad_x = ((target as i32 - new_w) as f32 / 2.0).floor();
        let pad_y = ((target as i32 - new_h) as f32 / 2.0).floor();

        let mut padded = Mat::new_rows_cols_with_default(
            target as i32, target as i32,
            CV_8UC3,
            Scalar::new(114.0, 114.0, 114.0, 0.0),
        )?;

        // Copy resized into padded center
        let roi = Rect::new(pad_x as i32, pad_y as i32, new_w, new_h);
        let mut roi_mat = Mat::roi_mut(&mut padded, roi)?;
        resized.copy_to(&mut roi_mat)?;

        // Convert BGR to RGB
        let mut rgb = Mat::default();
        imgproc::cvt_color(&padded, &mut rgb, imgproc::COLOR_BGR2RGB, 0, opencv::core::AlgorithmHint::ALGO_HINT_DEFAULT)?;

        // Convert to float tensor: HWC [H, W, 3] u8 -> CHW [1, 3, H, W] f32
        let data = rgb.data_bytes()?;
        let sz = target as usize;
        let hw = sz * sz;
        let mut chw = vec![0.0f32; 3 * hw];

        for i in 0..hw {
            chw[i] = data[i * 3] as f32 / 255.0;         // R
            chw[hw + i] = data[i * 3 + 1] as f32 / 255.0; // G
            chw[2 * hw + i] = data[i * 3 + 2] as f32 / 255.0; // B
        }

        let tensor = Array4::from_shape_vec((1, 3, sz, sz), chw)
            .context("Failed to create input tensor")?;

        Ok((tensor, scale, pad_x, pad_y))
    }

    /// Get the class name for a class ID
    pub fn class_name(class_id: usize) -> &'static str {
        if class_id < COCO_NAMES.len() {
            COCO_NAMES[class_id]
        } else {
            "unknown"
        }
    }
}

/// Compute IoU (intersection over union) between two boxes
pub fn compute_iou(a: &YoloDetection, b: &YoloDetection) -> f32 {
    let x1 = a.x1.max(b.x1);
    let y1 = a.y1.max(b.y1);
    let x2 = a.x2.min(b.x2);
    let y2 = a.y2.min(b.y2);

    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    let area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    let union = area_a + area_b - inter;

    if union > 0.0 { inter / union } else { 0.0 }
}

/// Non-Maximum Suppression — removes overlapping boxes per class
fn nms(detections: &mut Vec<YoloDetection>, iou_threshold: f32) -> Vec<YoloDetection> {
    // Sort by confidence descending
    detections.sort_by(|a, b| b.confidence.partial_cmp(&a.confidence).unwrap_or(std::cmp::Ordering::Equal));

    let mut keep: Vec<YoloDetection> = Vec::new();
    let mut suppressed = vec![false; detections.len()];

    for i in 0..detections.len() {
        if suppressed[i] {
            continue;
        }
        keep.push(detections[i].clone());

        for j in (i + 1)..detections.len() {
            if suppressed[j] {
                continue;
            }
            // Only suppress within same class
            if detections[i].class_id == detections[j].class_id {
                let iou = compute_iou(&detections[i], &detections[j]);
                if iou > iou_threshold {
                    suppressed[j] = true;
                }
            }
        }
    }

    keep
}

// ====================================================================
// IoU-Based Object Tracker
// ====================================================================
// Replaces ByteTrack. Uses IoU matching to associate detections across
// frames and assign persistent track IDs.
// ====================================================================

use crate::yolo::{YoloDetection, compute_iou};

/// A tracked object with a persistent ID
#[derive(Clone, Debug)]
pub struct TrackedObject {
    pub id: i32,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub class_id: usize,
    pub confidence: f32,
    /// True only on the first frame this object appears
    pub is_new: bool,
}

/// Internal track state
#[derive(Clone, Debug)]
struct Track {
    id: i32,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    class_id: usize,
    confidence: f32,
    frames_since_update: u32,
    total_hits: u32,
}

/// Simple IoU-based tracker (similar to SORT without Kalman filter)
pub struct SimpleTracker {
    tracks: Vec<Track>,
    next_id: i32,
    max_age: u32,
    iou_threshold: f32,
    /// Minimum hits before a track is considered "confirmed"
    min_hits: u32,
}

impl SimpleTracker {
    pub fn new() -> Self {
        Self {
            tracks: Vec::new(),
            next_id: 1,
            max_age: 30,          // Remove tracks not seen for 30 frames
            iou_threshold: 0.25,  // Min IoU to match detection to track
            min_hits: 1,          // Confirm after 1 hit (immediate)
        }
    }

    /// Update tracker with new detections, return tracked objects
    pub fn update(&mut self, detections: &[YoloDetection]) -> Vec<TrackedObject> {
        let mut result = Vec::new();

        // --- Step 1: Build IoU cost matrix ---
        let num_tracks = self.tracks.len();
        let num_dets = detections.len();

        // IoU matrix: tracks x detections
        let mut iou_matrix = vec![vec![0.0f32; num_dets]; num_tracks];
        for t in 0..num_tracks {
            for d in 0..num_dets {
                let track_det = YoloDetection {
                    x1: self.tracks[t].x1,
                    y1: self.tracks[t].y1,
                    x2: self.tracks[t].x2,
                    y2: self.tracks[t].y2,
                    confidence: self.tracks[t].confidence,
                    class_id: self.tracks[t].class_id,
                };
                // Only compute IoU for same class
                if self.tracks[t].class_id == detections[d].class_id {
                    iou_matrix[t][d] = compute_iou(&track_det, &detections[d]);
                }
            }
        }

        // --- Step 2: Greedy matching (highest IoU first) ---
        let mut matched_tracks = vec![false; num_tracks];
        let mut matched_dets = vec![false; num_dets];

        // Collect all (iou, track_idx, det_idx) and sort descending
        let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
        for t in 0..num_tracks {
            for d in 0..num_dets {
                if iou_matrix[t][d] > self.iou_threshold {
                    pairs.push((iou_matrix[t][d], t, d));
                }
            }
        }
        pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        for (_, t_idx, d_idx) in &pairs {
            if matched_tracks[*t_idx] || matched_dets[*d_idx] {
                continue;
            }
            // Match!
            matched_tracks[*t_idx] = true;
            matched_dets[*d_idx] = true;

            let track = &mut self.tracks[*t_idx];
            let det = &detections[*d_idx];

            // Update track with new detection
            track.x1 = det.x1;
            track.y1 = det.y1;
            track.x2 = det.x2;
            track.y2 = det.y2;
            track.confidence = det.confidence;
            track.frames_since_update = 0;
            track.total_hits += 1;
        }

        // --- Step 3: Create new tracks for unmatched detections ---
        for d in 0..num_dets {
            if !matched_dets[d] {
                let det = &detections[d];
                self.tracks.push(Track {
                    id: self.next_id,
                    x1: det.x1,
                    y1: det.y1,
                    x2: det.x2,
                    y2: det.y2,
                    class_id: det.class_id,
                    confidence: det.confidence,
                    frames_since_update: 0,
                    total_hits: 1,
                });
                self.next_id += 1;
            }
        }

        // --- Step 4: Age unmatched tracks ---
        for t in 0..num_tracks {
            if !matched_tracks[t] {
                self.tracks[t].frames_since_update += 1;
            }
        }

        // --- Step 5: Collect output (confirmed tracks that were seen recently) ---
        for track in &self.tracks {
            if track.total_hits >= self.min_hits && track.frames_since_update == 0 {
                result.push(TrackedObject {
                    id: track.id,
                    x1: track.x1,
                    y1: track.y1,
                    x2: track.x2,
                    y2: track.y2,
                    class_id: track.class_id,
                    confidence: track.confidence,
                    is_new: track.total_hits == 1,
                });
            }
        }

        // --- Step 6: Remove dead tracks ---
        self.tracks.retain(|t| t.frames_since_update < self.max_age);

        result
    }
}

// ====================================================================
// Utility functions: camera discovery, drawing, CSV helpers
// ====================================================================

use anyhow::Result;
use opencv::prelude::*;
use opencv::core::{Mat, Point, Rect, Scalar};
use opencv::imgproc;
use opencv::videoio::{self, VideoCapture};

/// Try camera indices 0..9 and return the first one that opens
pub fn find_camera() -> Result<VideoCapture> {
    for index in 0..10 {
        // Use CAP_V4L2 for better stability on Linux
        let cap = VideoCapture::new(index, videoio::CAP_V4L2)?;
        if cap.is_opened()? {
            println!("[#] Camera found at index {}", index);
            return Ok(cap);
        }
    }
    anyhow::bail!("[!] Error: Could not access webcam (tried indices 0-9)")
}

/// Draw a bounding box with label on a frame
pub fn draw_box(
    frame: &mut Mat,
    x1: i32, y1: i32, x2: i32, y2: i32,
    label: &str,
    color: Scalar,
) -> Result<()> {
    imgproc::rectangle(
        frame,
        Rect::new(x1, y1, x2 - x1, y2 - y1),
        color,
        2,
        imgproc::LINE_8,
        0,
    )?;
    imgproc::put_text(
        frame,
        label,
        Point::new(x1, y1 - 10),
        imgproc::FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2,
        imgproc::LINE_8,
        false,
    )?;
    Ok(())
}

/// Draw text on frame at position
pub fn draw_text(
    frame: &mut Mat,
    text: &str,
    x: i32, y: i32,
    scale: f64,
    color: Scalar,
    thickness: i32,
) -> Result<()> {
    imgproc::put_text(
        frame,
        text,
        Point::new(x, y),
        imgproc::FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        imgproc::LINE_8,
        false,
    )?;
    Ok(())
}

/// Draw a semi-transparent overlay rectangle
pub fn draw_overlay_rect(
    frame: &mut Mat,
    x1: i32, y1: i32, x2: i32, y2: i32,
    alpha: f64,
) -> Result<()> {
    let overlay = frame.clone();
    imgproc::rectangle(
        frame,
        Rect::new(x1, y1, x2 - x1, y2 - y1),
        Scalar::new(0.0, 0.0, 0.0, 0.0),
        -1,
        imgproc::LINE_8,
        0,
    )?;
    let mut blended = Mat::default();
    opencv::core::add_weighted(&overlay, alpha, frame, 1.0 - alpha, 0.0, &mut blended, -1)?;
    *frame = blended;
    Ok(())
}

/// Crop a region from a frame, clamping to frame bounds.
/// Returns None if the cropped region is too small.
pub fn safe_crop(frame: &Mat, x1: i32, y1: i32, x2: i32, y2: i32) -> Result<Option<Mat>> {
    let h = frame.rows();
    let w = frame.cols();

    let cx1 = x1.max(0).min(w);
    let cy1 = y1.max(0).min(h);
    let cx2 = x2.max(0).min(w);
    let cy2 = y2.max(0).min(h);

    let cw = cx2 - cx1;
    let ch = cy2 - cy1;

    if cw < 5 || ch < 5 {
        return Ok(None);
    }

    let roi = Rect::new(cx1, cy1, cw, ch);
    let crop = Mat::roi(frame, roi)?;
    let mut owned = Mat::default();
    crop.copy_to(&mut owned)?;
    Ok(Some(owned))
}

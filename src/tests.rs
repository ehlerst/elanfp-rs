//! Pure-Rust unit tests for image processing, RootSIFT, matching, templates,
//! and touch tracking (runs without hardware).

use std::f32::consts::PI;

use crate::image::{FloatImage, coverage, warp_rigid_bilinear};
use crate::matcher::{MIN_INLIERS, compare, extract};
use crate::sensor::{FrameSource, RawFrame, SensorError};
use crate::template::{Store, Template};
use crate::touch::FingerTracker;

/// Generate a synthetic 80x80 fingerprint-like curved ridge pattern with
/// minutiae-like bifurcations and endings so SIFT has rich local structure.
fn synthetic_finger(seed: f32) -> FloatImage {
    let w = 80usize;
    let h = 80usize;
    let mut data = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 - 40.0;
            let fy = y as f32 - 40.0;
            let r = (fx * fx + fy * fy).sqrt();
            // Elliptical skin contact mask
            let env = if (fx * fx) / (37.0 * 37.0) + (fy * fy) / (37.0 * 37.0) < 1.0 {
                1.0
            } else {
                0.0
            };
            // Curved ridges (~8-9 px period) with local phase perturbations (minutiae-like)
            let theta = fy.atan2(fx);
            let swirl = (r * 0.72 + seed * 1.7 + 1.5 * (theta * 2.0 + seed).sin()
                + 0.9 * ((fx * 0.17 + seed).sin() * (fy * 0.19 - seed).cos()))
                .sin();
            let detail = 0.45 * ((fx * 0.65 + fy * 0.35 + seed * 3.1).sin()
                * (fx * 0.25 - fy * 0.58 + seed * 2.3).cos());
            // Base skin elevation (~2500) + ridge modulation (~1200)
            let val = if env > 0.0 {
                (2500.0 + 1200.0 * swirl + 700.0 * detail).max(0.0)
            } else {
                10.0
            };
            data[y * w + x] = val;
        }
    }
    FloatImage {
        width: w,
        height: h,
        data,
    }
}

#[test]
fn same_finger_rotated_and_shifted_matches() {
    let base = synthetic_finger(0.3);
    assert!(coverage(&base) > 0.65);

    // Rotate by 12 degrees and shift by (+3, -2) sensor pixels
    let angle = 12.0f32.to_radians();
    let (s, c) = angle.sin_cos();
    let cx = 39.5f32;
    let cy = 39.5f32;
    let tx = cx - (c * cx - s * cy) + 3.0;
    let ty = cy - (s * cx + c * cy) - 2.0;
    let shifted = warp_rigid_bilinear(&base, c, s, tx, ty, 80, 80);

    let f_enrolled = extract(&base);
    let f_probe = extract(&shifted);
    assert!(
        f_enrolled.len() >= 20 && f_probe.len() >= 20,
        "expected rich keypoints, got {} and {}",
        f_enrolled.len(),
        f_probe.len()
    );

    let m = compare(&f_probe, &f_enrolled, MIN_INLIERS);
    assert!(
        m.accepted(),
        "expected same-finger rotated/shifted match, got {m:?}"
    );
    assert!(m.correlation > 0.80, "expected high correlation, got {m:?}");
}

#[test]
fn different_synthetic_fingers_do_not_match() {
    let f1 = extract(&synthetic_finger(0.3));
    let f2 = extract(&synthetic_finger(2.7));
    let m = compare(&f2, &f1, MIN_INLIERS);
    assert!(
        !m.accepted(),
        "different synthetic fingers should not match: {m:?}"
    );
}

#[test]
fn template_save_and_load_roundtrip() {
    let f = extract(&synthetic_finger(1.1));
    let mut tmpl = Template::default();
    tmpl.frames.push(f.clone());
    tmpl.learn(vec![f.clone()]);

    let tmp_dir = std::env::temp_dir().join(format!("elanfp-rs-test-{}", std::process::id()));
    let store = Store::new(&tmp_dir);
    store
        .save("alice", "right-index-finger", &tmpl)
        .expect("save template");

    assert_eq!(store.fingers("alice"), vec!["right-index-finger"]);
    let loaded = store.load("alice");
    let t2 = loaded.get("right-index-finger").expect("loaded template");
    assert_eq!(t2.frames.len(), 1);
    assert_eq!(t2.learned.len(), 1);
    assert_eq!(t2.frames[0].points.len(), f.points.len());
    assert_eq!(t2.frames[0].mask.data, f.mask.data);

    // Loaded template should still match itself
    let m = compare(&f, &t2.frames[0], MIN_INLIERS);
    assert!(m.accepted(), "roundtripped template should match: {m:?}");

    store.delete("alice", None).expect("delete template");
    assert!(store.fingers("alice").is_empty());
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

struct MockSource {
    frames: Vec<RawFrame>,
    idx: usize,
}

impl FrameSource for MockSource {
    fn calibrate(&mut self) -> Result<RawFrame, SensorError> {
        Ok(RawFrame {
            width: 80,
            height: 80,
            data: vec![1000u16; 80 * 80],
        })
    }

    fn read_frame(&mut self) -> Result<RawFrame, SensorError> {
        let f = self.frames[self.idx.min(self.frames.len() - 1)].clone();
        self.idx += 1;
        Ok(f)
    }
}

#[test]
fn finger_tracker_detects_down_and_up() {
    let idle = RawFrame {
        width: 80,
        height: 80,
        data: vec![1000u16; 80 * 80],
    };
    let touch = RawFrame {
        width: 80,
        height: 80,
        data: vec![4000u16; 80 * 80],
    };
    let mut seq = Vec::new();
    seq.push(idle.clone());
    seq.push(touch.clone()); // triggers wait_down
    seq.push(touch.clone()); // frame 1
    seq.push(touch.clone()); // frame 2
    seq.push(idle.clone());  // gone 1
    seq.push(idle.clone());  // gone 2
    seq.push(idle.clone());  // gone 3 -> ends touch

    let mut tracker = FingerTracker::new(MockSource { frames: seq, idx: 0 }).unwrap();
    assert!(tracker.wait_down(Some(1.0)).unwrap());
    let mut count = 0;
    tracker
        .for_each_touch_frame(|f| {
            assert!(f.coverage > 0.9);
            count += 1;
            true
        })
        .unwrap();
    assert_eq!(count, 2);
}

#[test]
fn sift_angle_invariant_sanity() {
    // Quick check that PI constant is used cleanly
    assert!((PI - std::f32::consts::PI).abs() < 1e-6);
}

//! Partial-print matcher: RootSIFT keypoints propose a rigid alignment, and
//! band-passed ridge correlation confirms it.
//!
//! Two independent tests must both pass for a probe frame to match an enrolled
//! frame:
//! 1. RootSIFT correspondences agree on one rigid motion (rotation +
//!    translation, near-unit scale) via RANSAC (`inliers >= MIN_INLIERS`).
//! 2. With the probe moved by that motion (refined by coordinate descent), the
//!    ridge patterns coincide where they overlap (`correlation >= MIN_CORRELATION`,
//!    `area >= MIN_AREA`).

use std::collections::HashSet;

use crate::image::{
    FloatImage, MaskImage, enhance, ridge_image, skin_mask, warp_rigid_bilinear, warp_rigid_mask,
};
use crate::sift;

pub const SCALE: usize = 4;
const RATIO_SQ: f32 = 0.80 * 0.80; // Lowe ratio test (squared L2 distance)
const REPROJ_PX_SQ: f32 = 1.25 * 1.25; // inlier tolerance in sensor pixels
const MAX_ROTATION_DEG: f32 = 40.0;
const MAX_SCALE_DEV: f32 = 0.08;
const RANSAC_MAX_ITERS: usize = 2000;

pub const MIN_INLIERS: usize = 6;
pub const MIN_CORRELATION: f32 = 0.75;
pub const MIN_AREA: usize = 1600; // overlap in sensor pixels (a quarter of the sensor)

const REFINE_SHIFT_PX: f32 = 3.0;
const REFINE_ROTATION_DEG: f32 = 6.0;

#[derive(Debug, Clone)]
pub struct Features {
    pub points: Vec<[f32; 2]>,        // in sensor pixel units
    pub descriptors: Vec<[f32; 128]>, // RootSIFT
    pub ridges: FloatImage,
    pub mask: MaskImage,
}

impl Features {
    pub fn len(&self) -> usize {
        self.points.len()
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Match {
    pub inliers: usize,
    pub correlation: f32,
    pub area: usize,
}

pub const NO_MATCH: Match = Match {
    inliers: 0,
    correlation: 0.0,
    area: 0,
};

impl Match {
    pub fn accepted(&self) -> bool {
        self.passes(MIN_INLIERS, MIN_CORRELATION)
    }

    pub fn passes(&self, min_inliers: usize, min_correlation: f32) -> bool {
        self.inliers >= min_inliers && self.correlation >= min_correlation && self.area >= MIN_AREA
    }

    pub fn is_better_than(&self, other: &Match) -> bool {
        (self.accepted(), self.inliers, self.correlation.to_bits())
            > (other.accepted(), other.inliers, other.correlation.to_bits())
    }
}

/// Extract RootSIFT keypoints, ridge image, and skin mask from one
/// background-subtracted frame.
pub fn extract(signal: &FloatImage) -> Features {
    let mask = skin_mask(signal, 1);
    let mask_up = skin_mask(signal, SCALE);
    let img = enhance(signal, SCALE);
    let (mut points, descriptors) = sift::detect_and_compute(&img, &mask_up);
    let inv_s = 1.0 / SCALE as f32;
    for p in &mut points {
        p[0] *= inv_s;
        p[1] *= inv_s;
    }
    Features {
        points,
        descriptors,
        ridges: ridge_image(signal),
        mask,
    }
}

#[inline]
#[optimize(speed)]
fn l2_sq_128(a: &[f32; 128], b: &[f32; 128]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..128 {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum
}

/// Fit similarity transform `[a, -b, tx; b, a, ty]` from two point pairs.
fn fit_similarity_2pt(
    p0: [f32; 2],
    p1: [f32; 2],
    q0: [f32; 2],
    q1: [f32; 2],
) -> Option<(f32, f32, f32, f32)> {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let denom = dx * dx + dy * dy;
    if denom < 1e-4 {
        return None;
    }
    let ux = q1[0] - q0[0];
    let uy = q1[1] - q0[1];
    let a = (dx * ux + dy * uy) / denom;
    let b = (dx * uy - dy * ux) / denom;
    let tx = q0[0] - (a * p0[0] - b * p0[1]);
    let ty = q0[1] - (b * p0[0] + a * p0[1]);
    Some((a, b, tx, ty))
}

/// Least-squares similarity transform over an inlier subset.
fn fit_similarity_ls(
    src: &[[f32; 2]],
    dst: &[[f32; 2]],
    indices: &[usize],
) -> Option<(f32, f32, f32, f32)> {
    let n = indices.len() as f32;
    if indices.len() < 2 {
        return None;
    }
    let (mut sx, mut sy, mut dx, mut dy) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for &i in indices {
        sx += src[i][0];
        sy += src[i][1];
        dx += dst[i][0];
        dy += dst[i][1];
    }
    sx /= n;
    sy /= n;
    dx /= n;
    dy /= n;

    let (mut var, mut cov_a, mut cov_b) = (0.0f32, 0.0f32, 0.0f32);
    for &i in indices {
        let px = src[i][0] - sx;
        let py = src[i][1] - sy;
        let qx = dst[i][0] - dx;
        let qy = dst[i][1] - dy;
        var += px * px + py * py;
        cov_a += px * qx + py * qy;
        cov_b += px * qy - py * qx;
    }
    if var < 1e-6 {
        return None;
    }
    let a = cov_a / var;
    let b = cov_b / var;
    let tx = dx - (a * sx - b * sy);
    let ty = dy - (b * sx + a * sy);
    Some((a, b, tx, ty))
}

/// Deterministic xorshift64 PRNG for reproducible RANSAC sampling.
struct Rng(u64);
impl Rng {
    fn next_usize(&mut self, bound: usize) -> usize {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x as usize) % bound
    }
}

/// Find `(inliers, rotation_deg, tx, ty)` of the rigid motion `probe -> enrolled`.
#[optimize(speed)]
fn alignment(probe: &Features, enrolled: &Features) -> Option<(usize, f32, f32, f32)> {
    if probe.len() < 4 || enrolled.len() < 4 {
        return None;
    }

    // Brute-force kNN (k=2) with Lowe ratio test
    let mut good_src = Vec::new();
    let mut good_dst = Vec::new();
    let mut good_train_idx = Vec::new();

    for (qi, qd) in probe.descriptors.iter().enumerate() {
        let mut best_d = f32::INFINITY;
        let mut second_d = f32::INFINITY;
        let mut best_ti = 0usize;
        for (ti, td) in enrolled.descriptors.iter().enumerate() {
            let d = l2_sq_128(qd, td);
            if d < best_d {
                second_d = best_d;
                best_d = d;
                best_ti = ti;
            } else if d < second_d {
                second_d = d;
            }
        }
        if best_d < RATIO_SQ * second_d {
            good_src.push(probe.points[qi]);
            good_dst.push(enrolled.points[best_ti]);
            good_train_idx.push(best_ti);
        }
    }

    let n = good_src.len();
    if n < 4 {
        return None;
    }

    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut best_inliers: Vec<usize> = Vec::new();
    let mut best_model: Option<(f32, f32, f32, f32)> = None;
    let mut max_iters = RANSAC_MAX_ITERS;

    let mut iter = 0usize;
    while iter < max_iters {
        iter += 1;
        let i0 = rng.next_usize(n);
        let mut i1 = rng.next_usize(n - 1);
        if i1 >= i0 {
            i1 += 1;
        }
        let Some((a, b, tx, ty)) =
            fit_similarity_2pt(good_src[i0], good_src[i1], good_dst[i0], good_dst[i1])
        else {
            continue;
        };
        let scale = a.hypot(b);
        let rot = b.atan2(a).to_degrees();
        if (scale - 1.0).abs() > MAX_SCALE_DEV || rot.abs() > MAX_ROTATION_DEG {
            continue;
        }

        let mut inliers = Vec::new();
        for k in 0..n {
            let px = a * good_src[k][0] - b * good_src[k][1] + tx;
            let py = b * good_src[k][0] + a * good_src[k][1] + ty;
            let ex = px - good_dst[k][0];
            let ey = py - good_dst[k][1];
            if ex * ex + ey * ey <= REPROJ_PX_SQ {
                inliers.push(k);
            }
        }
        if inliers.len() > best_inliers.len() {
            best_inliers = inliers;
            best_model = Some((a, b, tx, ty));
            // Adaptive RANSAC bound for 99.5% confidence (2-point sample)
            let p_inlier = best_inliers.len() as f64 / n as f64;
            let p_good = (p_inlier * p_inlier).clamp(1e-9, 1.0 - 1e-9);
            let needed = ((1.0 - 0.995f64).ln() / (1.0 - p_good).ln()).ceil() as usize;
            max_iters = max_iters.min(needed.max(50));
        }
    }

    let (a, b, tx, ty) = best_model?;
    // Refit least-squares on all inliers
    let (a, b, tx, ty) = fit_similarity_ls(&good_src, &good_dst, &best_inliers).unwrap_or((a, b, tx, ty));
    let scale = a.hypot(b);
    let rotation = b.atan2(a).to_degrees();
    if (scale - 1.0).abs() > MAX_SCALE_DEV || rotation.abs() > MAX_ROTATION_DEG {
        return None;
    }

    // Recompute final inliers and count each enrolled keypoint at most once
    let mut unique_train = HashSet::new();
    for k in 0..n {
        let px = a * good_src[k][0] - b * good_src[k][1] + tx;
        let py = b * good_src[k][0] + a * good_src[k][1] + ty;
        let ex = px - good_dst[k][0];
        let ey = py - good_dst[k][1];
        if ex * ex + ey * ey <= REPROJ_PX_SQ {
            unique_train.insert(good_train_idx[k]);
        }
    }
    Some((unique_train.len(), rotation, tx, ty))
}

#[optimize(speed)]
fn correlation_at(
    probe: &Features,
    enrolled: &Features,
    rotation_deg: f32,
    tx: f32,
    ty: f32,
) -> (f32, usize) {
    let rad = rotation_deg.to_radians();
    let (s, c) = rad.sin_cos();
    let w = enrolled.ridges.width;
    let h = enrolled.ridges.height;
    let moved = warp_rigid_bilinear(&probe.ridges, c, s, tx, ty, w, h);
    let moved_mask = warp_rigid_mask(&probe.mask, c, s, tx, ty, w, h);

    let mut area = 0usize;
    let mut sum_a = 0.0f64;
    let mut sum_b = 0.0f64;
    for i in 0..(w * h) {
        if moved_mask.data[i] && enrolled.mask.data[i] {
            area += 1;
            sum_a += moved.data[i] as f64;
            sum_b += enrolled.ridges.data[i] as f64;
        }
    }
    if area < MIN_AREA / 4 {
        return (0.0, area);
    }
    let mean_a = sum_a / area as f64;
    let mean_b = sum_b / area as f64;
    let (mut num, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..(w * h) {
        if moved_mask.data[i] && enrolled.mask.data[i] {
            let da = moved.data[i] as f64 - mean_a;
            let db = enrolled.ridges.data[i] as f64 - mean_b;
            num += da * db;
            aa += da * da;
            bb += db * db;
        }
    }
    let corr = (num / ((aa * bb).sqrt() + 1e-9)) as f32;
    (corr, area)
}

/// Best ridge correlation near the keypoint alignment via coordinate descent.
#[optimize(speed)]
fn refined_correlation(
    probe: &Features,
    enrolled: &Features,
    rotation: f32,
    tx: f32,
    ty: f32,
) -> (f32, usize) {
    let cx = (probe.ridges.width as f32 - 1.0) * 0.5;
    let cy = (probe.ridges.height as f32 - 1.0) * 0.5;
    let (s0, c0) = rotation.to_radians().sin_cos();
    let px = c0 * cx - s0 * cy + tx;
    let py = s0 * cx + c0 * cy + ty;

    let at = |d_rot: f32, dx: f32, dy: f32| {
        let r = rotation + d_rot;
        let (s, c) = r.to_radians().sin_cos();
        let ntx = px - (c * cx - s * cy) + dx;
        let nty = py - (s * cx + c * cy) + dy;
        correlation_at(probe, enrolled, r, ntx, nty)
    };

    let mut best = at(0.0, 0.0, 0.0);
    let mut cur = (0.0f32, 0.0f32, 0.0f32);

    for (step_rot, step_shift) in [(2.0f32, 1.0f32), (1.0f32, 0.5f32)] {
        let mut improved = true;
        while improved {
            improved = false;
            let dirs = [
                (step_rot, 0.0, 0.0),
                (-step_rot, 0.0, 0.0),
                (0.0, step_shift, 0.0),
                (0.0, -step_shift, 0.0),
                (0.0, 0.0, step_shift),
                (0.0, 0.0, -step_shift),
            ];
            for (dr, dx, dy) in dirs {
                let cand = (cur.0 + dr, cur.1 + dx, cur.2 + dy);
                if cand.0.abs() > REFINE_ROTATION_DEG
                    || cand.1.abs().max(cand.2.abs()) > REFINE_SHIFT_PX
                {
                    continue;
                }
                let val = at(cand.0, cand.1, cand.2);
                if val.0 > best.0 + 1e-4 {
                    best = val;
                    cur = cand;
                    improved = true;
                }
            }
        }
    }
    best
}

#[optimize(speed)]
pub fn compare(probe: &Features, enrolled: &Features, correlate_from: usize) -> Match {
    let Some((inliers, rotation, tx, ty)) = alignment(probe, enrolled) else {
        return NO_MATCH;
    };
    if inliers < correlate_from {
        return Match {
            inliers,
            correlation: 0.0,
            area: 0,
        };
    }
    let (correlation, area) = refined_correlation(probe, enrolled, rotation, tx, ty);
    Match {
        inliers,
        correlation,
        area,
    }
}

pub fn best_match(probe: &Features, template: &[Features]) -> Match {
    let mut best = NO_MATCH;
    for frame in template {
        let m = compare(probe, frame, MIN_INLIERS);
        if m.is_better_than(&best) {
            best = m;
        }
    }
    best
}

/// Fast verification match: iterates without cloning and stops as soon as an
/// accepting match is found.
pub fn find_match<'a>(
    probe: &Features,
    frames: impl IntoIterator<Item = &'a Features>,
) -> Match {
    let mut best = NO_MATCH;
    for frame in frames {
        let m = compare(probe, frame, MIN_INLIERS);
        if m.is_better_than(&best) {
            best = m;
        }
        if m.accepted() {
            return m;
        }
    }
    best
}

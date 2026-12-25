//! Pure-Rust RootSIFT keypoint detector and 128-D descriptor.
//!
//! Implements Lowe's SIFT scale-space extrema detection, subpixel quadratic
//! localization, Hessian edge rejection, orientation assignment, 4x4x8
//! trilinearly interpolated descriptors, and RootSIFT normalization (L1 + sqrt).

use std::f32::consts::PI;

use crate::image::{FloatImage, GrayImage, MaskImage, gaussian_blur};

const OCTAVE_LAYERS: usize = 3;
const SIGMA: f32 = 1.6;
const INIT_SIGMA: f32 = 0.5;
const CONTRAST_THRESHOLD: f32 = 0.02;
const EDGE_THRESHOLD: f32 = 12.0;
const MAX_INTERP_STEPS: usize = 5;
const IMG_BORDER: isize = 5;

const ORI_HIST_BINS: usize = 36;
const ORI_SIG_FCTR: f32 = 1.5;
const ORI_RADIUS: f32 = 3.0 * ORI_SIG_FCTR;
const ORI_PEAK_RATIO: f32 = 0.8;

const DESCR_WIDTH: usize = 4;
const DESCR_HIST_BINS: usize = 8;
const DESCR_SCL_FCTR: f32 = 3.0;
const DESCR_MAG_THR: f32 = 0.2;

#[derive(Debug, Clone, Copy)]
struct Keypoint {
    x: f32,         // full-resolution x
    y: f32,         // full-resolution y
    scale_oct: f32, // sigma within octave
    angle: f32,     // radians in [0, 2*pi)
}

#[optimize(speed)]
fn downsample_2x(img: &FloatImage) -> FloatImage {
    let nw = img.width / 2;
    let nh = img.height / 2;
    let mut data = Vec::with_capacity(nw * nh);
    for y in 0..nh {
        let row = (y * 2) * img.width;
        for x in 0..nw {
            data.push(img.data[row + x * 2]);
        }
    }
    FloatImage {
        width: nw,
        height: nh,
        data,
    }
}

fn build_gaussian_pyramid(base: &FloatImage, n_octaves: usize) -> Vec<Vec<FloatImage>> {
    let n_layers = OCTAVE_LAYERS + 3;
    let k = 2.0f32.powf(1.0 / OCTAVE_LAYERS as f32);
    let mut sigmas = vec![0.0f32; n_layers];
    sigmas[0] = SIGMA;
    for i in 1..n_layers {
        let prev = k.powi((i - 1) as i32) * SIGMA;
        let curr = prev * k;
        sigmas[i] = (curr * curr - prev * prev).sqrt();
    }

    let mut pyr: Vec<Vec<FloatImage>> = Vec::with_capacity(n_octaves);
    for o in 0..n_octaves {
        let mut oct = Vec::with_capacity(n_layers);
        let first = if o == 0 {
            let s0 = (SIGMA * SIGMA - INIT_SIGMA * INIT_SIGMA).max(0.01).sqrt();
            gaussian_blur(base, s0)
        } else {
            downsample_2x(&pyr[o - 1][OCTAVE_LAYERS])
        };
        oct.push(first);
        for i in 1..n_layers {
            let blurred = gaussian_blur(&oct[i - 1], sigmas[i]);
            oct.push(blurred);
        }
        pyr.push(oct);
    }
    pyr
}

fn build_dog_pyramid(gpyr: &[Vec<FloatImage>]) -> Vec<Vec<FloatImage>> {
    gpyr.iter()
        .map(|oct| {
            oct.windows(2)
                .map(|pair| FloatImage {
                    width: pair[0].width,
                    height: pair[0].height,
                    data: pair[1]
                        .data
                        .iter()
                        .zip(pair[0].data.iter())
                        .map(|(&b, &a)| b - a)
                        .collect(),
                })
                .collect()
        })
        .collect()
}

/// Solve 3x3 linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_3x3(mut a: [[f32; 3]; 3], mut b: [f32; 3]) -> Option<[f32; 3]> {
    for col in 0..3 {
        let mut pivot = col;
        let mut max_v = a[col][col].abs();
        for row in (col + 1)..3 {
            let v = a[row][col].abs();
            if v > max_v {
                max_v = v;
                pivot = row;
            }
        }
        if max_v < 1e-12 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for row in (col + 1)..3 {
            let factor = a[row][col] / diag;
            for k in col..3 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0f32; 3];
    for i in (0..3).rev() {
        let mut s = b[i];
        for j in (i + 1)..3 {
            s -= a[i][j] * x[j];
        }
        x[i] = s / a[i][i];
    }
    Some(x)
}

fn refine_extremum(
    dog_oct: &[FloatImage],
    mut layer: usize,
    mut r: isize,
    mut c: isize,
) -> Option<(usize, f32, f32, f32)> {
    let w = dog_oct[0].width as isize;
    let h = dog_oct[0].height as isize;
    let mut xi = 0.0f32;
    let mut xr = 0.0f32;
    let mut xc = 0.0f32;

    let mut converged = false;
    for _ in 0..MAX_INTERP_STEPS {
        if layer < 1 || layer > OCTAVE_LAYERS || r < IMG_BORDER || r >= h - IMG_BORDER || c < IMG_BORDER || c >= w - IMG_BORDER {
            return None;
        }
        let prev = &dog_oct[layer - 1];
        let curr = &dog_oct[layer];
        let next = &dog_oct[layer + 1];
        let cu = c as usize;
        let ru = r as usize;

        let dx = 0.5 * (curr.get(cu + 1, ru) - curr.get(cu - 1, ru));
        let dy = 0.5 * (curr.get(cu, ru + 1) - curr.get(cu, ru - 1));
        let ds = 0.5 * (next.get(cu, ru) - prev.get(cu, ru));

        let v2 = 2.0 * curr.get(cu, ru);
        let dxx = curr.get(cu + 1, ru) + curr.get(cu - 1, ru) - v2;
        let dyy = curr.get(cu, ru + 1) + curr.get(cu, ru - 1) - v2;
        let dss = next.get(cu, ru) + prev.get(cu, ru) - v2;
        let dxy = 0.25
            * (curr.get(cu + 1, ru + 1) - curr.get(cu - 1, ru + 1)
                - curr.get(cu + 1, ru - 1)
                + curr.get(cu - 1, ru - 1));
        let dxs = 0.25
            * (next.get(cu + 1, ru) - next.get(cu - 1, ru)
                - prev.get(cu + 1, ru)
                + prev.get(cu - 1, ru));
        let dys = 0.25
            * (next.get(cu, ru + 1) - next.get(cu, ru - 1)
                - prev.get(cu, ru + 1)
                + prev.get(cu, ru - 1));

        let hess = [[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]];
        let sol = solve_3x3(hess, [-dx, -dy, -ds])?;
        xc = sol[0];
        xr = sol[1];
        xi = sol[2];

        if xc.abs() < 0.5 && xr.abs() < 0.5 && xi.abs() < 0.5 {
            converged = true;
            break;
        }
        if xc.abs() > 1e5 || xr.abs() > 1e5 || xi.abs() > 1e5 {
            return None;
        }
        c += xc.round() as isize;
        r += xr.round() as isize;
        let next_layer = layer as isize + xi.round() as isize;
        if next_layer < 1 || next_layer > OCTAVE_LAYERS as isize {
            return None;
        }
        layer = next_layer as usize;
    }

    if !converged {
        return None;
    }

    let curr = &dog_oct[layer];
    let prev = &dog_oct[layer - 1];
    let next = &dog_oct[layer + 1];
    let cu = c as usize;
    let ru = r as usize;

    let dx = 0.5 * (curr.get(cu + 1, ru) - curr.get(cu - 1, ru));
    let dy = 0.5 * (curr.get(cu, ru + 1) - curr.get(cu, ru - 1));
    let ds = 0.5 * (next.get(cu, ru) - prev.get(cu, ru));
    let contr = curr.get(cu, ru) + 0.5 * (dx * xc + dy * xr + ds * xi);
    if contr.abs() * (OCTAVE_LAYERS as f32) < CONTRAST_THRESHOLD {
        return None;
    }

    // Principal curvature / edge response check
    let v2 = 2.0 * curr.get(cu, ru);
    let dxx = curr.get(cu + 1, ru) + curr.get(cu - 1, ru) - v2;
    let dyy = curr.get(cu, ru + 1) + curr.get(cu, ru - 1) - v2;
    let dxy = 0.25
        * (curr.get(cu + 1, ru + 1) - curr.get(cu - 1, ru + 1)
            - curr.get(cu + 1, ru - 1)
            + curr.get(cu - 1, ru - 1));
    let tr = dxx + dyy;
    let det = dxx * dyy - dxy * dxy;
    if det <= 0.0 || tr * tr * EDGE_THRESHOLD >= (EDGE_THRESHOLD + 1.0).powi(2) * det {
        return None;
    }

    let scale_oct = SIGMA * 2.0f32.powf((layer as f32 + xi) / OCTAVE_LAYERS as f32);
    Some((layer, c as f32 + xc, r as f32 + xr, scale_oct))
}

fn compute_orientations(
    img: &FloatImage,
    x: f32,
    y: f32,
    scale_oct: f32,
) -> Vec<f32> {
    let radius = (ORI_RADIUS * scale_oct).round() as isize;
    let expf_scale = -1.0 / (2.0 * (ORI_SIG_FCTR * scale_oct).powi(2));
    let mut raw_hist = [0.0f32; ORI_HIST_BINS];
    let w = img.width as isize;
    let h = img.height as isize;
    let ix = x.round() as isize;
    let iy = y.round() as isize;

    for dy in -radius..=radius {
        let py = iy + dy;
        if py <= 0 || py >= h - 1 {
            continue;
        }
        for dx in -radius..=radius {
            let px = ix + dx;
            if px <= 0 || px >= w - 1 {
                continue;
            }
            let gx = img.get((px + 1) as usize, py as usize)
                - img.get((px - 1) as usize, py as usize);
            let gy = img.get(px as usize, (py + 1) as usize)
                - img.get(px as usize, (py - 1) as usize);
            let mag = (gx * gx + gy * gy).sqrt();
            let weight = ((dx * dx + dy * dy) as f32 * expf_scale).exp();
            let mut ori = gy.atan2(gx);
            if ori < 0.0 {
                ori += 2.0 * PI;
            }
            let bin = ((ori * ORI_HIST_BINS as f32 / (2.0 * PI)).round() as usize) % ORI_HIST_BINS;
            raw_hist[bin] += weight * mag;
        }
    }

    // Smooth histogram
    let mut hist = [0.0f32; ORI_HIST_BINS];
    for i in 0..ORI_HIST_BINS {
        let m2 = raw_hist[(i + ORI_HIST_BINS - 2) % ORI_HIST_BINS];
        let m1 = raw_hist[(i + ORI_HIST_BINS - 1) % ORI_HIST_BINS];
        let c = raw_hist[i];
        let p1 = raw_hist[(i + 1) % ORI_HIST_BINS];
        let p2 = raw_hist[(i + 2) % ORI_HIST_BINS];
        hist[i] = (m2 + p2) * (1.0 / 16.0) + (m1 + p1) * (4.0 / 16.0) + c * (6.0 / 16.0);
    }

    let max_val = hist.iter().copied().fold(0.0f32, f32::max);
    if max_val <= 0.0 {
        return Vec::new();
    }
    let thresh = max_val * ORI_PEAK_RATIO;
    let mut angles = Vec::new();
    for i in 0..ORI_HIST_BINS {
        let l = hist[(i + ORI_HIST_BINS - 1) % ORI_HIST_BINS];
        let c = hist[i];
        let r = hist[(i + 1) % ORI_HIST_BINS];
        if c > l && c > r && c >= thresh {
            let denom = l - 2.0 * c + r;
            let offset = if denom.abs() > 1e-12 {
                0.5 * (l - r) / denom
            } else {
                0.0
            };
            let mut bin = i as f32 + offset;
            if bin < 0.0 {
                bin += ORI_HIST_BINS as f32;
            } else if bin >= ORI_HIST_BINS as f32 {
                bin -= ORI_HIST_BINS as f32;
            }
            angles.push(bin * (2.0 * PI / ORI_HIST_BINS as f32));
        }
    }
    angles
}

#[optimize(speed)]
fn compute_descriptor(img: &FloatImage, kp: &Keypoint, oct_x: f32, oct_y: f32) -> [f32; 128] {
    let cos_t = kp.angle.cos();
    let sin_t = kp.angle.sin();
    let hist_width = DESCR_SCL_FCTR * kp.scale_oct;
    let radius = ((hist_width * 2.0f32.sqrt() * (DESCR_WIDTH as f32 + 1.0) * 0.5).round() as isize)
        .min(img.width.max(img.height) as isize);
    let exp_scale = -1.0 / (0.5 * (DESCR_WIDTH as f32).powi(2));
    let bins_per_rad = DESCR_HIST_BINS as f32 / (2.0 * PI);

    let mut hist = [[[0.0f32; DESCR_HIST_BINS]; DESCR_WIDTH]; DESCR_WIDTH];
    let w = img.width as isize;
    let h = img.height as isize;
    let ix = oct_x.round() as isize;
    let iy = oct_y.round() as isize;

    for dy in -radius..=radius {
        let py = iy + dy;
        if py <= 0 || py >= h - 1 {
            continue;
        }
        for dx in -radius..=radius {
            let px = ix + dx;
            if px <= 0 || px >= w - 1 {
                continue;
            }
            let c_rot = (dx as f32 * cos_t + dy as f32 * sin_t) / hist_width;
            let r_rot = (-dx as f32 * sin_t + dy as f32 * cos_t) / hist_width;
            let rbin = r_rot + (DESCR_WIDTH as f32 * 0.5) - 0.5;
            let cbin = c_rot + (DESCR_WIDTH as f32 * 0.5) - 0.5;
            if rbin <= -1.0 || rbin >= DESCR_WIDTH as f32 || cbin <= -1.0 || cbin >= DESCR_WIDTH as f32 {
                continue;
            }

            let gx = img.get((px + 1) as usize, py as usize)
                - img.get((px - 1) as usize, py as usize);
            let gy = img.get(px as usize, (py + 1) as usize)
                - img.get(px as usize, (py - 1) as usize);
            let mag = (gx * gx + gy * gy).sqrt();
            let weight = ((c_rot * c_rot + r_rot * r_rot) * exp_scale).exp();
            let mut ori = gy.atan2(gx) - kp.angle;
            while ori < 0.0 {
                ori += 2.0 * PI;
            }
            while ori >= 2.0 * PI {
                ori -= 2.0 * PI;
            }
            let obin = ori * bins_per_rad;

            let r0 = rbin.floor() as isize;
            let c0 = cbin.floor() as isize;
            let o0 = obin.floor() as isize;
            let dr = rbin - r0 as f32;
            let dc = cbin - c0 as f32;
            let do_ = obin - o0 as f32;
            let wmag = weight * mag;

            for rr in 0..=1isize {
                let ri = r0 + rr;
                if ri < 0 || ri >= DESCR_WIDTH as isize {
                    continue;
                }
                let wr = if rr == 0 { 1.0 - dr } else { dr };
                for cc in 0..=1isize {
                    let ci = c0 + cc;
                    if ci < 0 || ci >= DESCR_WIDTH as isize {
                        continue;
                    }
                    let wc = if cc == 0 { 1.0 - dc } else { dc };
                    for oo in 0..=1isize {
                        let oi = (o0 + oo).rem_euclid(DESCR_HIST_BINS as isize) as usize;
                        let wo = if oo == 0 { 1.0 - do_ } else { do_ };
                        hist[ri as usize][ci as usize][oi] += wmag * wr * wc * wo;
                    }
                }
            }
        }
    }

    let mut desc = [0.0f32; 128];
    let mut idx = 0;
    for r in 0..DESCR_WIDTH {
        for c in 0..DESCR_WIDTH {
            for o in 0..DESCR_HIST_BINS {
                desc[idx] = hist[r][c][o];
                idx += 1;
            }
        }
    }

    // Standard SIFT L2 normalize -> clamp at 0.2 -> L2 normalize
    let norm2: f32 = desc.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-7);
    let thr = norm2 * DESCR_MAG_THR;
    for v in &mut desc {
        if *v > thr {
            *v = thr;
        }
    }
    let norm2b: f32 = desc.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-7);
    for v in &mut desc {
        *v /= norm2b;
    }

    // RootSIFT: L1 normalize + elementwise sqrt
    let l1: f32 = desc.iter().map(|&v| v.abs()).sum::<f32>() + 1e-7;
    for v in &mut desc {
        *v = (*v / l1).max(0.0).sqrt();
    }
    desc
}

/// Detect keypoints and compute 128-D RootSIFT descriptors on `img`,
/// keeping only keypoints inside `mask`. Returns coordinates in full-image
/// pixels (caller divides by `SCALE` to get sensor pixels).
#[optimize(speed)]
pub fn detect_and_compute(
    img: &GrayImage,
    mask: &MaskImage,
) -> (Vec<[f32; 2]>, Vec<[f32; 128]>) {
    let min_dim = img.width.min(img.height);
    if min_dim < 16 {
        return (Vec::new(), Vec::new());
    }
    let n_octaves = ((min_dim as f32).log2().floor() as usize)
        .saturating_sub(3)
        .clamp(1, 5);

    let base = FloatImage {
        width: img.width,
        height: img.height,
        data: img.data.iter().map(|&v| v as f32 / 255.0).collect(),
    };

    let gpyr = build_gaussian_pyramid(&base, n_octaves);
    let dog = build_dog_pyramid(&gpyr);
    let prelim_thr = 0.5 * CONTRAST_THRESHOLD / OCTAVE_LAYERS as f32;

    let mut points = Vec::new();
    let mut descriptors = Vec::new();

    for (o, dog_oct) in dog.iter().enumerate() {
        let scale_mult = (1usize << o) as f32;
        let w = dog_oct[0].width as isize;
        let h = dog_oct[0].height as isize;
        if w <= 2 * IMG_BORDER || h <= 2 * IMG_BORDER {
            break;
        }
        for layer in 1..=OCTAVE_LAYERS {
            let prev = &dog_oct[layer - 1];
            let curr = &dog_oct[layer];
            let next = &dog_oct[layer + 1];

            for r in IMG_BORDER..(h - IMG_BORDER) {
                let ru = r as usize;
                for c in IMG_BORDER..(w - IMG_BORDER) {
                    let cu = c as usize;
                    let val = curr.get(cu, ru);
                    if val.abs() <= prelim_thr {
                        continue;
                    }
                    let is_max = val > 0.0;
                    let mut extremum = true;
                    'nbr: for dz in [prev, curr, next] {
                        for dr in -1isize..=1 {
                            for dc in -1isize..=1 {
                                let nv = dz.get((c + dc) as usize, (r + dr) as usize);
                                if (is_max && val < nv) || (!is_max && val > nv) {
                                    extremum = false;
                                    break 'nbr;
                                }
                            }
                        }
                    }
                    if !extremum {
                        continue;
                    }

                    let Some((ref_layer, oct_x, oct_y, scale_oct)) =
                        refine_extremum(dog_oct, layer, r, c)
                    else {
                        continue;
                    };

                    let fx = oct_x * scale_mult;
                    let fy = oct_y * scale_mult;
                    let mx = fx.round() as isize;
                    let my = fy.round() as isize;
                    if mx < 0 || my < 0 || mx >= mask.width as isize || my >= mask.height as isize {
                        continue;
                    }
                    if !mask.get(mx as usize, my as usize) {
                        continue;
                    }

                    let gimg = &gpyr[o][ref_layer];
                    for angle in compute_orientations(gimg, oct_x, oct_y, scale_oct) {
                        let kp = Keypoint {
                            x: fx,
                            y: fy,
                            scale_oct,
                            angle,
                        };
                        let desc = compute_descriptor(gimg, &kp, oct_x, oct_y);
                        points.push([kp.x, kp.y]);
                        descriptors.push(desc);
                    }
                }
            }
        }
    }

    (points, descriptors)
}

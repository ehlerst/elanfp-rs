//! Pure-Rust frame preprocessing: background subtraction, Gaussian blur,
//! morphological erosion, CLAHE, bicubic upscaling, ridge band-pass, and
//! rigid-motion affine warping.

use crate::sensor::RawFrame;

/// A pixel counts as "finger" when it reads this far above the background.
/// No-finger noise is ~25 counts; skin contact adds thousands.
pub const FINGER_DELTA: f32 = 800.0;

#[derive(Debug, Clone)]
pub struct FloatImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl FloatImage {
    #[inline]
    pub fn get(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.width + x]
    }
}

#[derive(Debug, Clone)]
pub struct MaskImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<bool>,
}

impl MaskImage {
    #[inline]
    pub fn get(&self, x: usize, y: usize) -> bool {
        self.data[y * self.width + x]
    }
}

#[derive(Debug, Clone)]
pub struct GrayImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// Reflect-101 border indexing (matches OpenCV `BORDER_DEFAULT`).
#[inline]
pub fn reflect101(mut idx: isize, len: usize) -> usize {
    let n = len as isize;
    if n <= 1 {
        return 0;
    }
    while idx < 0 || idx >= n {
        if idx < 0 {
            idx = -idx;
        }
        if idx >= n {
            idx = 2 * n - 2 - idx;
        }
    }
    idx as usize
}

/// Background-subtracted signal, float32, >= 0.
///
/// Row 0 glitches (reads fully bright) in roughly one frame in ten even with
/// nothing on the sensor, so it is replaced by row 1.
pub fn subtract(raw: &RawFrame, background: &FloatImage) -> FloatImage {
    let w = raw.width;
    let h = raw.height;
    let mut data = Vec::with_capacity(w * h);
    for (&r, &b) in raw.data.iter().zip(background.data.iter()) {
        data.push((r as f32 - b).max(0.0));
    }
    if h >= 2 {
        for x in 0..w {
            data[x] = data[w + x];
        }
    }
    FloatImage {
        width: w,
        height: h,
        data,
    }
}

/// Fraction of the sensor covered by skin, 0..1.
pub fn coverage(signal: &FloatImage) -> f32 {
    if signal.data.is_empty() {
        return 0.0;
    }
    let count = signal.data.iter().filter(|&&v| v > FINGER_DELTA).count();
    count as f32 / signal.data.len() as f32
}

/// Separable 2D Gaussian blur with reflect-101 border handling.
#[optimize(speed)]
pub fn gaussian_blur(img: &FloatImage, sigma: f32) -> FloatImage {
    if sigma <= 0.0 || img.width == 0 || img.height == 0 {
        return img.clone();
    }
    let radius = (3.0 * sigma).ceil().max(1.0) as isize;
    let klen = (2 * radius + 1) as usize;
    let mut kernel = Vec::with_capacity(klen);
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0f32;
    for i in -radius..=radius {
        let v = (-(i * i) as f32 * inv_2s2).exp();
        kernel.push(v);
        sum += v;
    }
    for v in &mut kernel {
        *v /= sum;
    }

    let w = img.width;
    let h = img.height;
    let mut tmp = vec![0.0f32; w * h];

    // Horizontal pass
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, k) in (-radius..=radius).enumerate() {
                let sx = reflect101(x as isize + k, w);
                acc += img.data[row + sx] * kernel[ki];
            }
            tmp[row + x] = acc;
        }
    }

    // Vertical pass
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, k) in (-radius..=radius).enumerate() {
                let sy = reflect101(y as isize + k, h);
                acc += tmp[sy * w + x] * kernel[ki];
            }
            out[row + x] = acc;
        }
    }

    FloatImage {
        width: w,
        height: h,
        data: out,
    }
}

/// 5x5 morphological erosion on a binary mask (out-of-bounds treated as true,
/// matching OpenCV's `BORDER_CONSTANT` default for erosion).
fn erode_5x5(mask: &MaskImage) -> MaskImage {
    let w = mask.width;
    let h = mask.height;
    let mut out = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut all = true;
            'outer: for dy in -2isize..=2 {
                let sy = y as isize + dy;
                if sy < 0 || sy >= h as isize {
                    continue;
                }
                let row = sy as usize * w;
                for dx in -2isize..=2 {
                    let sx = x as isize + dx;
                    if sx < 0 || sx >= w as isize {
                        continue;
                    }
                    if !mask.data[row + sx as usize] {
                        all = false;
                        break 'outer;
                    }
                }
            }
            out[y * w + x] = all;
        }
    }
    MaskImage {
        width: w,
        height: h,
        data: out,
    }
}

/// Binary skin mask, eroded by 5x5 so the contact edge is excluded,
/// optionally upscaled by `scale` using nearest-neighbor interpolation.
pub fn skin_mask(signal: &FloatImage, scale: usize) -> MaskImage {
    let blurred = gaussian_blur(signal, 2.0);
    let raw_mask = MaskImage {
        width: blurred.width,
        height: blurred.height,
        data: blurred.data.iter().map(|&v| v > FINGER_DELTA).collect(),
    };
    let eroded = erode_5x5(&raw_mask);
    if scale <= 1 {
        return eroded;
    }
    let nw = eroded.width * scale;
    let nh = eroded.height * scale;
    let mut data = vec![false; nw * nh];
    for y in 0..nh {
        let sy = y / scale;
        for x in 0..nw {
            let sx = x / scale;
            data[y * nw + x] = eroded.get(sx, sy);
        }
    }
    MaskImage {
        width: nw,
        height: nh,
        data,
    }
}

/// Linear-interpolated percentile (matches `numpy.percentile`).
pub fn percentile(values: &[f32], p: f32) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(|a, b| a.total_cmp(b));
    let pos = (p / 100.0) * (sorted.len() - 1) as f32;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f32;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Ridge pattern only: band-passed around the ridge period and scaled by local
/// contrast so pressure and moisture differences drop out.
pub fn ridge_image(signal: &FloatImage) -> FloatImage {
    let lo = percentile(&signal.data, 1.0);
    let hi = percentile(&signal.data, 99.0);
    let denom = (hi - lo).max(1.0);
    let g = FloatImage {
        width: signal.width,
        height: signal.height,
        data: signal
            .data
            .iter()
            .map(|&v| ((v - lo) / denom).clamp(0.0, 1.0))
            .collect(),
    };
    let b1 = gaussian_blur(&g, 1.0);
    let b2 = gaussian_blur(&g, 4.5);
    let r_data: Vec<f32> = b1
        .data
        .iter()
        .zip(b2.data.iter())
        .map(|(&a, &b)| a - b)
        .collect();
    let r2 = FloatImage {
        width: signal.width,
        height: signal.height,
        data: r_data.iter().map(|&v| v * v).collect(),
    };
    let energy = gaussian_blur(&r2, 4.5);
    let out: Vec<f32> = r_data
        .iter()
        .zip(energy.data.iter())
        .map(|(&rv, &ev)| rv / (ev + 1e-4).sqrt())
        .collect();
    FloatImage {
        width: signal.width,
        height: signal.height,
        data: out,
    }
}

/// Keys cubic interpolation weight (`a = -0.75`, matching OpenCV `INTER_CUBIC`).
#[inline]
fn cubic_weight(x: f32) -> f32 {
    let ax = x.abs();
    let a = -0.75f32;
    if ax <= 1.0 {
        ((a + 2.0) * ax - (a + 3.0)) * ax * ax + 1.0
    } else if ax < 2.0 {
        (((a * ax - 5.0 * a) * ax) + 8.0 * a) * ax - 4.0 * a
    } else {
        0.0
    }
}

/// Bicubic upscaling by an integer `scale` factor.
fn resize_bicubic(img: &FloatImage, scale: usize) -> FloatImage {
    let w = img.width;
    let h = img.height;
    let nw = w * scale;
    let nh = h * scale;
    let inv_s = 1.0 / scale as f32;

    // Separable horizontal then vertical pass
    let mut tmp = vec![0.0f32; nw * h];
    for y in 0..h {
        let row = y * w;
        let out_row = y * nw;
        for nx in 0..nw {
            let sx = (nx as f32 + 0.5) * inv_s - 0.5;
            let ix = sx.floor() as isize;
            let fx = sx - ix as f32;
            let mut acc = 0.0f32;
            for m in -1isize..=2 {
                let px = (ix + m).clamp(0, w as isize - 1) as usize;
                acc += img.data[row + px] * cubic_weight(fx - m as f32);
            }
            tmp[out_row + nx] = acc;
        }
    }

    let mut out = vec![0.0f32; nw * nh];
    for ny in 0..nh {
        let sy = (ny as f32 + 0.5) * inv_s - 0.5;
        let iy = sy.floor() as isize;
        let fy = sy - iy as f32;
        let out_row = ny * nw;
        for nx in 0..nw {
            let mut acc = 0.0f32;
            for m in -1isize..=2 {
                let py = (iy + m).clamp(0, h as isize - 1) as usize;
                acc += tmp[py * nw + nx] * cubic_weight(fy - m as f32);
            }
            out[out_row + nx] = acc;
        }
    }

    FloatImage {
        width: nw,
        height: nh,
        data: out,
    }
}

/// Contrast-Limited Adaptive Histogram Equalization (CLAHE) with bilinear tile
/// interpolation.
#[optimize(speed)]
fn clahe(img: &GrayImage, clip_limit: f32, tiles_x: usize, tiles_y: usize) -> GrayImage {
    let w = img.width;
    let h = img.height;
    let tw = (w + tiles_x - 1) / tiles_x;
    let th = (h + tiles_y - 1) / tiles_y;

    // Build clipped CDF lookup table for each tile
    let mut luts = vec![[0u8; 256]; tiles_x * tiles_y];
    for ty in 0..tiles_y {
        let y0 = ty * th;
        let y1 = ((ty + 1) * th).min(h);
        for tx in 0..tiles_x {
            let x0 = tx * tw;
            let x1 = ((tx + 1) * tw).min(w);
            let mut hist = [0u32; 256];
            let mut count = 0u32;
            for y in y0..y1 {
                let row = y * w;
                for x in x0..x1 {
                    hist[img.data[row + x] as usize] += 1;
                    count += 1;
                }
            }
            if count == 0 {
                continue;
            }
            let limit = ((clip_limit * count as f32 / 256.0).round() as u32).max(1);
            let mut excess = 0u32;
            for bin in &mut hist {
                if *bin > limit {
                    excess += *bin - limit;
                    *bin = limit;
                }
            }
            let add_all = excess / 256;
            let rem = (excess % 256) as usize;
            for bin in &mut hist {
                *bin += add_all;
            }
            if rem > 0 {
                let step = (256 / rem).max(1);
                let mut i = 0;
                let mut left = rem;
                while left > 0 {
                    hist[i % 256] += 1;
                    i += step;
                    left -= 1;
                }
            }
            let mut cdf = 0u32;
            let lut = &mut luts[ty * tiles_x + tx];
            for (v, &c) in hist.iter().enumerate() {
                cdf += c;
                lut[v] = ((cdf as f32 * 255.0 / count as f32).round().clamp(0.0, 255.0)) as u8;
            }
        }
    }

    // Bilinearly interpolate between the 4 nearest tile centers
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let fy = (y as f32 + 0.5) / th as f32 - 0.5;
        let ty0 = fy.floor().clamp(0.0, (tiles_y - 1) as f32) as usize;
        let ty1 = (ty0 + 1).min(tiles_y - 1);
        let wy = (fy - ty0 as f32).clamp(0.0, 1.0);

        let row = y * w;
        for x in 0..w {
            let fx = (x as f32 + 0.5) / tw as f32 - 0.5;
            let tx0 = fx.floor().clamp(0.0, (tiles_x - 1) as f32) as usize;
            let tx1 = (tx0 + 1).min(tiles_x - 1);
            let wx = (fx - tx0 as f32).clamp(0.0, 1.0);

            let v = img.data[row + x] as usize;
            let c00 = luts[ty0 * tiles_x + tx0][v] as f32;
            let c10 = luts[ty0 * tiles_x + tx1][v] as f32;
            let c01 = luts[ty1 * tiles_x + tx0][v] as f32;
            let c11 = luts[ty1 * tiles_x + tx1][v] as f32;

            let top = c00 * (1.0 - wx) + c10 * wx;
            let bot = c01 * (1.0 - wx) + c11 * wx;
            out[row + x] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
        }
    }

    GrayImage {
        width: w,
        height: h,
        data: out,
    }
}

/// Contrast-normalized, upscaled uint8 image for SIFT feature extraction.
///
/// Ridges are ~9 px apart on the 80x80 sensor, too fine for keypoint detectors,
/// hence the 4x upscale.
#[optimize(speed)]
pub fn enhance(signal: &FloatImage, scale: usize) -> GrayImage {
    let lo = percentile(&signal.data, 1.0);
    let hi = percentile(&signal.data, 99.0);
    if hi - lo < 1.0 {
        return GrayImage {
            width: signal.width * scale,
            height: signal.height * scale,
            data: vec![0u8; signal.width * scale * signal.height * scale],
        };
    }
    let norm = FloatImage {
        width: signal.width,
        height: signal.height,
        data: signal
            .data
            .iter()
            .map(|&v| ((v - lo) / (hi - lo)).clamp(0.0, 1.0))
            .collect(),
    };
    let up = resize_bicubic(&norm, scale);
    let blurred = gaussian_blur(&up, scale as f32 * 0.35);
    let gray = GrayImage {
        width: blurred.width,
        height: blurred.height,
        data: blurred
            .data
            .iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 255.0) as u8)
            .collect(),
    };
    clahe(&gray, 2.0, 4, 4)
}

/// Warp a float image by rigid motion `(cos, sin, tx, ty)` into `(out_w, out_h)`
/// using bilinear interpolation (0.0 outside source bounds).
#[optimize(speed)]
pub fn warp_rigid_bilinear(
    src: &FloatImage,
    cos_r: f32,
    sin_r: f32,
    tx: f32,
    ty: f32,
    out_w: usize,
    out_h: usize,
) -> FloatImage {
    let sw = src.width as isize;
    let sh = src.height as isize;
    let mut data = vec![0.0f32; out_w * out_h];

    for y in 0..out_h {
        let dy = y as f32 - ty;
        let row = y * out_w;
        for x in 0..out_w {
            let dx = x as f32 - tx;
            // Inverse of [[c, -s], [s, c]] is [[c, s], [-s, c]]
            let sx = cos_r * dx + sin_r * dy;
            let sy = -sin_r * dx + cos_r * dy;
            let x0 = sx.floor() as isize;
            let y0 = sy.floor() as isize;
            if x0 < 0 || y0 < 0 || x0 + 1 >= sw || y0 + 1 >= sh {
                continue;
            }
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;
            let x0u = x0 as usize;
            let y0u = y0 as usize;
            let v00 = src.get(x0u, y0u);
            let v10 = src.get(x0u + 1, y0u);
            let v01 = src.get(x0u, y0u + 1);
            let v11 = src.get(x0u + 1, y0u + 1);
            let top = v00 * (1.0 - fx) + v10 * fx;
            let bot = v01 * (1.0 - fx) + v11 * fx;
            data[row + x] = top * (1.0 - fy) + bot * fy;
        }
    }

    FloatImage {
        width: out_w,
        height: out_h,
        data,
    }
}

/// Warp a binary mask by rigid motion `(cos, sin, tx, ty)` into `(out_w, out_h)`
/// using nearest-neighbor sampling (`false` outside source bounds).
pub fn warp_rigid_mask(
    src: &MaskImage,
    cos_r: f32,
    sin_r: f32,
    tx: f32,
    ty: f32,
    out_w: usize,
    out_h: usize,
) -> MaskImage {
    let sw = src.width as isize;
    let sh = src.height as isize;
    let mut data = vec![false; out_w * out_h];

    for y in 0..out_h {
        let dy = y as f32 - ty;
        let row = y * out_w;
        for x in 0..out_w {
            let dx = x as f32 - tx;
            let sx = (cos_r * dx + sin_r * dy).round() as isize;
            let sy = (-sin_r * dx + cos_r * dy).round() as isize;
            if sx >= 0 && sy >= 0 && sx < sw && sy < sh {
                data[row + x] = src.get(sx as usize, sy as usize);
            }
        }
    }

    MaskImage {
        width: out_w,
        height: out_h,
        data,
    }
}

//! Enrolled templates, disk storage, and enroll / verify / learn policies.

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use tracing::warn;

use crate::image::{FloatImage, MaskImage};
use crate::matcher::{Features, Match, NO_MATCH, best_match, extract};
use crate::touch::Frame;

pub const ENROLL_TOUCHES: usize = 20;

pub const MIN_KEYPOINTS: usize = 25;
pub const ENROLL_COVERAGE: f32 = 0.85;
pub const ENROLL_SETTLED: f32 = 0.03;
pub const ENROLL_SPACING: f64 = 0.15;
pub const ENROLL_PER_TOUCH: usize = 3;

pub const VERIFY_COVERAGE: f32 = 0.60;
pub const VERIFY_MAX_FRAMES: usize = 8;
pub const VERIFY_SPACING: f64 = 0.05;
pub const VERIFY_MAX_SECONDS: f64 = 1.5;

pub const LEARN_INLIERS: usize = 8;
pub const LEARN_CORRELATION: f32 = 0.80;
pub const LEARN_REDUNDANT_INLIERS: usize = 25;
pub const MAX_LEARNED_FRAMES: usize = 90;

pub const FINGERS: &[&str] = &[
    "left-thumb",
    "left-index-finger",
    "left-middle-finger",
    "left-ring-finger",
    "left-little-finger",
    "right-thumb",
    "right-index-finger",
    "right-middle-finger",
    "right-ring-finger",
    "right-little-finger",
];

const MAGIC: &[u8; 8] = b"ELANFP01";
const FORMAT_VERSION: u32 = 1;

#[derive(Debug, Clone, Default)]
pub struct Template {
    pub frames: Vec<Features>,  // from enrollment, never dropped
    pub learned: Vec<Features>, // added by accepted touches
}

impl Template {
    pub fn all_frames(&self) -> Vec<Features> {
        let mut all = Vec::with_capacity(self.frames.len() + self.learned.len());
        all.extend(self.frames.iter().cloned());
        all.extend(self.learned.iter().cloned());
        all
    }

    pub fn learn(&mut self, features: Vec<Features>) {
        self.learned.extend(features);
        if self.learned.len() > MAX_LEARNED_FRAMES {
            let excess = self.learned.len() - MAX_LEARNED_FRAMES;
            self.learned.drain(0..excess);
        }
    }

    /// Atomically save template compressed with zlib (0600 permissions).
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut raw = Vec::new();
        raw.extend_from_slice(MAGIC);
        raw.extend_from_slice(&FORMAT_VERSION.to_le_bytes());

        let (h, w) = self
            .frames
            .first()
            .map(|f| (f.mask.height as u32, f.mask.width as u32))
            .unwrap_or((0, 0));
        raw.extend_from_slice(&h.to_le_bytes());
        raw.extend_from_slice(&w.to_le_bytes());
        raw.extend_from_slice(&(self.frames.len() as u32).to_le_bytes());
        raw.extend_from_slice(&(self.learned.len() as u32).to_le_bytes());

        for f in self.frames.iter().chain(self.learned.iter()) {
            write_features(&mut raw, f);
        }

        let tmp = path.with_extension("efp.tmp");
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)?;
        let mut enc = ZlibEncoder::new(file, Compression::default());
        enc.write_all(&raw)?;
        enc.finish()?;
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let file = fs::File::open(path)?;
        let mut dec = ZlibDecoder::new(file);
        let mut raw = Vec::new();
        dec.read_to_end(&mut raw)?;

        let mut cur: &[u8] = &raw;
        if cur.len() < 28 || &cur[..8] != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid template magic",
            ));
        }
        cur = &cur[8..];
        let version = read_u32(&mut cur)?;
        if version != FORMAT_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported template version {version}"),
            ));
        }
        let h = read_u32(&mut cur)? as usize;
        let w = read_u32(&mut cur)? as usize;
        let n_enrolled = read_u32(&mut cur)? as usize;
        let n_learned = read_u32(&mut cur)? as usize;

        let mut frames = Vec::with_capacity(n_enrolled);
        for _ in 0..n_enrolled {
            frames.push(read_features(&mut cur, w, h)?);
        }
        let mut learned = Vec::with_capacity(n_learned);
        for _ in 0..n_learned {
            learned.push(read_features(&mut cur, w, h)?);
        }
        Ok(Self { frames, learned })
    }
}

fn write_features(buf: &mut Vec<u8>, f: &Features) {
    buf.extend_from_slice(&(f.points.len() as u32).to_le_bytes());
    for p in &f.points {
        buf.extend_from_slice(&p[0].to_le_bytes());
        buf.extend_from_slice(&p[1].to_le_bytes());
    }
    for d in &f.descriptors {
        for &v in d {
            // Quantize RootSIFT [0, 1] into u16 for compact storage
            let q = (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
            buf.extend_from_slice(&q.to_le_bytes());
        }
    }
    for &r in &f.ridges.data {
        buf.extend_from_slice(&r.to_le_bytes());
    }
    // Bit-pack mask
    let mut byte = 0u8;
    let mut bit = 0u8;
    for &m in &f.mask.data {
        if m {
            byte |= 1 << bit;
        }
        bit += 1;
        if bit == 8 {
            buf.push(byte);
            byte = 0;
            bit = 0;
        }
    }
    if bit > 0 {
        buf.push(byte);
    }
}

fn read_u32(cur: &mut &[u8]) -> io::Result<u32> {
    if cur.len() < 4 {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof reading u32"));
    }
    let v = u32::from_le_bytes([cur[0], cur[1], cur[2], cur[3]]);
    *cur = &cur[4..];
    Ok(v)
}

fn read_u16(cur: &mut &[u8]) -> io::Result<u16> {
    if cur.len() < 2 {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof reading u16"));
    }
    let v = u16::from_le_bytes([cur[0], cur[1]]);
    *cur = &cur[2..];
    Ok(v)
}

fn read_f32(cur: &mut &[u8]) -> io::Result<f32> {
    if cur.len() < 4 {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof reading f32"));
    }
    let v = f32::from_le_bytes([cur[0], cur[1], cur[2], cur[3]]);
    *cur = &cur[4..];
    Ok(v)
}

fn read_features(cur: &mut &[u8], w: usize, h: usize) -> io::Result<Features> {
    let n_pts = read_u32(cur)? as usize;
    let mut points = Vec::with_capacity(n_pts);
    for _ in 0..n_pts {
        points.push([read_f32(cur)?, read_f32(cur)?]);
    }
    let mut descriptors = Vec::with_capacity(n_pts);
    for _ in 0..n_pts {
        let mut d = [0.0f32; 128];
        for slot in &mut d {
            *slot = read_u16(cur)? as f32 / 65535.0;
        }
        descriptors.push(d);
    }
    let mut ridges_data = Vec::with_capacity(w * h);
    for _ in 0..(w * h) {
        ridges_data.push(read_f32(cur)?);
    }
    let n_bytes = (w * h + 7) / 8;
    if cur.len() < n_bytes {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof reading mask"));
    }
    let packed = &cur[..n_bytes];
    *cur = &cur[n_bytes..];
    let mut mask_data = Vec::with_capacity(w * h);
    for i in 0..(w * h) {
        mask_data.push((packed[i / 8] & (1 << (i % 8))) != 0);
    }
    Ok(Features {
        points,
        descriptors,
        ridges: FloatImage {
            width: w,
            height: h,
            data: ridges_data,
        },
        mask: MaskImage {
            width: w,
            height: h,
            data: mask_data,
        },
    })
}

/// Templates on disk: `<root>/<username>/<finger>.efp`, readable by daemon user only.
#[derive(Debug, Clone)]
pub struct Store {
    root: PathBuf,
}

impl Store {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    fn user_dir(&self, username: &str) -> PathBuf {
        self.root.join(username)
    }

    fn path(&self, username: &str, finger: &str) -> PathBuf {
        self.user_dir(username).join(format!("{finger}.efp"))
    }

    pub fn fingers(&self, username: &str) -> Vec<String> {
        FINGERS
            .iter()
            .filter(|f| self.path(username, f).exists())
            .map(|f| (*f).to_string())
            .collect()
    }

    pub fn load(&self, username: &str) -> HashMap<String, Template> {
        let mut out = HashMap::new();
        for finger in self.fingers(username) {
            match Template::load(&self.path(username, &finger)) {
                Ok(t) => {
                    out.insert(finger, t);
                }
                Err(exc) => {
                    warn!("ignoring unreadable template {username}/{finger}: {exc}");
                }
            }
        }
        out
    }

    pub fn save(&self, username: &str, finger: &str, template: &Template) -> io::Result<()> {
        let dir = self.user_dir(username);
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&dir)?;
        template.save(&self.path(username, finger))
    }

    pub fn delete(&self, username: &str, finger: Option<&str>) -> io::Result<()> {
        let targets: Vec<String> = match finger {
            Some(f) => vec![f.to_string()],
            None => self.fingers(username),
        };
        for f in targets {
            let p = self.path(username, &f);
            if p.exists() {
                fs::remove_file(p)?;
            }
        }
        Ok(())
    }
}

/// Select settled, well-covered frames from one touch for enrollment/learning.
pub fn enroll_candidates(frames: &[Frame]) -> (Vec<Features>, bool) {
    let mut kept = Vec::new();
    let mut last_time: Option<f64> = None;
    let mut prev_cov: Option<f32> = None;
    let mut seen_covered = false;

    for frame in frames {
        let settled = prev_cov
            .map(|p| (frame.coverage - p).abs() <= ENROLL_SETTLED)
            .unwrap_or(false);
        prev_cov = Some(frame.coverage);
        if frame.coverage < ENROLL_COVERAGE {
            continue;
        }
        seen_covered = true;
        if !settled || kept.len() >= ENROLL_PER_TOUCH {
            continue;
        }
        if let Some(lt) = last_time {
            if frame.time - lt < ENROLL_SPACING {
                continue;
            }
        }
        let features = extract(&frame.signal);
        if features.len() < MIN_KEYPOINTS {
            continue;
        }
        kept.push(features);
        last_time = Some(frame.time);
    }
    (kept, seen_covered)
}

#[derive(Debug, Clone)]
pub struct TouchResult {
    pub kept: usize,
    pub known: Match,
    pub reason: &'static str,
}

pub struct Enroller {
    pub template: Template,
    pub touches: usize,
}

impl Enroller {
    pub fn new() -> Self {
        Self {
            template: Template::default(),
            touches: 0,
        }
    }

    pub fn add_touch(&mut self, frames: &[Frame]) -> TouchResult {
        let (kept, seen_covered) = enroll_candidates(frames);
        if kept.is_empty() {
            let reason = if seen_covered {
                "hold still a moment"
            } else {
                "press more firmly, covering the sensor"
            };
            return TouchResult {
                kept: 0,
                known: NO_MATCH,
                reason,
            };
        }
        let known = best_match(&kept[0], &self.template.frames);
        let n = kept.len();
        self.template.frames.extend(kept);
        self.touches += 1;
        TouchResult {
            kept: n,
            known,
            reason: "",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct VerifyResult {
    pub matched: bool,
    pub m: Match,
    pub frames_tried: usize,
}

impl VerifyResult {
    pub fn teaches(&self) -> bool {
        self.matched
            && self.m.passes(LEARN_INLIERS, LEARN_CORRELATION)
            && self.m.inliers < LEARN_REDUNDANT_INLIERS
    }
}

/// After an accepted touch, learn additional settled frames from the rest of the same touch.
pub fn learn_touch(rest: &[Frame], template: &mut Template, result: VerifyResult) -> usize {
    if !result.teaches() {
        return 0;
    }
    let (kept, _) = enroll_candidates(rest);
    let n = kept.len();
    template.learn(kept);
    n
}

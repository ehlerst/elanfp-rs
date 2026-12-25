//! Finger detection from the continuous frame stream.
//!
//! While nothing touches the sensor, the background is slowly blended with new
//! idle frames so thermal drift does not accumulate.

use std::time::Instant;

use crate::image::{FloatImage, coverage, subtract};
use crate::sensor::{FrameSource, SensorError};

pub const DOWN: f32 = 0.30; // coverage that starts a touch
pub const UP: f32 = 0.05; // coverage below which the finger is considered gone
pub const UP_FRAMES: usize = 3; // consecutive "gone" frames that end a touch
pub const BG_EVERY: usize = 16; // idle frames between background refreshes
pub const BG_BLEND: f32 = 0.25;

#[derive(Debug, Clone)]
pub struct Frame {
    pub signal: FloatImage,
    pub coverage: f32,
    pub time: f64, // seconds since tracker start
}

pub struct FingerTracker<S: FrameSource> {
    source: S,
    background: FloatImage,
    idle: usize,
    start: Instant,
}

impl<S: FrameSource> FingerTracker<S> {
    pub fn new(mut source: S) -> Result<Self, SensorError> {
        let bg = source.calibrate()?;
        let background = FloatImage {
            width: bg.width,
            height: bg.height,
            data: bg.data.into_iter().map(|v| v as f32).collect(),
        };
        Ok(Self {
            source,
            background,
            idle: 0,
            start: Instant::now(),
        })
    }

    /// Create a tracker using a previously captured bare-sensor background
    /// (prevents `fw < 0x0138` retries from calibrating while a finger is still
    /// resting on the sensor).
    pub fn with_background(source: S, background: FloatImage) -> Self {
        Self {
            source,
            background,
            idle: 0,
            start: Instant::now(),
        }
    }

    pub fn background(&self) -> FloatImage {
        self.background.clone()
    }

    pub fn read(&mut self) -> Result<Frame, SensorError> {
        let raw = self.source.read_frame()?;
        let signal = subtract(&raw, &self.background);
        let cov = coverage(&signal);
        if cov < UP {
            self.idle += 1;
            if self.idle % BG_EVERY == 0 {
                for (bg, &r) in self.background.data.iter_mut().zip(raw.data.iter()) {
                    *bg += BG_BLEND * (r as f32 - *bg);
                }
            }
        } else {
            self.idle = 0;
        }
        Ok(Frame {
            signal,
            coverage: cov,
            time: self.start.elapsed().as_secs_f64(),
        })
    }

    /// Block until a finger lands. Returns `Ok(false)` on timeout.
    pub fn wait_down(&mut self, timeout_secs: Option<f64>) -> Result<bool, SensorError> {
        let deadline = timeout_secs.map(|t| self.start.elapsed().as_secs_f64() + t);
        loop {
            let f = self.read()?;
            if f.coverage >= DOWN {
                return Ok(true);
            }
            if let Some(d) = deadline {
                if f.time >= d {
                    return Ok(false);
                }
            }
        }
    }

    /// Block until the finger lifts. Returns `Ok(false)` on timeout.
    pub fn wait_up(&mut self, timeout_secs: Option<f64>) -> Result<bool, SensorError> {
        let deadline = timeout_secs.map(|t| self.start.elapsed().as_secs_f64() + t);
        let mut gone = 0usize;
        while gone < UP_FRAMES {
            let f = self.read()?;
            if f.coverage < UP {
                gone += 1;
            } else {
                gone = 0;
            }
            if let Some(d) = deadline {
                if f.time >= d {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Stream frames of the current touch until the finger lifts, calling `on_frame`
    /// for each frame. Stops early if `on_frame` returns `false`.
    pub fn for_each_touch_frame<F>(&mut self, mut on_frame: F) -> Result<(), SensorError>
    where
        F: FnMut(Frame) -> bool,
    {
        let mut gone = 0usize;
        while gone < UP_FRAMES {
            let frame = self.read()?;
            if frame.coverage < UP {
                gone += 1;
                continue;
            }
            gone = 0;
            if !on_frame(frame) {
                break;
            }
        }
        Ok(())
    }
}

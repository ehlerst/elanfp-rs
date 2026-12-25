//! ELAN 04f3:0903 USB protocol: identification, calibration, and raw frame capture.
//!
//! Protocol facts (command bytes, endpoints, calibration handshake) come from
//! libfprint's `elan` driver and `juxuanu/elanfp`. Unlike libfprint, we never
//! use the firmware's wait-for-finger command: frames are streamed continuously
//! and skin contact is detected directly from the image (see `touch.rs`).

use std::fmt;
use std::thread;
use std::time::Duration;

use thiserror::Error;

use crate::usb::{UsbDevice, UsbError};

pub const VID: u16 = 0x04F3;
pub const PID: u16 = 0x0903;

const EP_CMD_OUT: u8 = 0x01;
const EP_CMD_IN: u8 = 0x83;
const EP_IMG_IN: u8 = 0x82;

const CMD_GET_SENSOR_DIM: &[u8] = &[0x00, 0x0c]; // -> 4 bytes
const CMD_GET_FW_VER: &[u8] = &[0x40, 0x19]; // -> 2 bytes
const CMD_GET_IMAGE: &[u8] = &[0x00, 0x09]; // -> width * height * 2 bytes on EP_IMG_IN
const CMD_CALIB_STATUS: &[u8] = &[0x40, 0x23]; // -> 1 byte: 0x01 busy, 0x03 done
const CMD_CALIB_MEAN: &[u8] = &[0x40, 0x24]; // -> 2 bytes
const CMD_STOP: &[u8] = &[0x00, 0x0b]; // no response

const DEFAULT_TIMEOUT_MS: u64 = 2000;

/// Minimum firmware version that supports `CMD_CALIB_STATUS` / `CMD_CALIB_MEAN`
/// (from libfprint's `elan.h`: `ELAN_MIN_CALIBRATION_FW`).
pub const MIN_CALIBRATION_FW: u16 = 0x0138;

/// Background mean must settle within this distance of the firmware's target.
const CALIB_MAX_DELTA: f64 = 500.0;
const CALIB_ATTEMPTS: usize = 40;

#[derive(Debug, Error)]
pub enum SensorError {
    #[error(transparent)]
    Usb(#[from] UsbError),

    #[error("calibration failed: background mean {mean:.0} vs target {target} (is a finger on the sensor?)")]
    Calibration { mean: f64, target: u16 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SensorInfo {
    pub fw_version: u16,
    pub width: usize,
    pub height: usize,
}

impl fmt::Display for SensorInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ELAN {VID:04x}:{PID:04x} fw 0x{:04x} {}x{}",
            self.fw_version, self.width, self.height
        )
    }
}

/// Raw sensor frame: uint16 pixels in row-major order (`y * width + x`).
#[derive(Debug, Clone)]
pub struct RawFrame {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u16>,
}

impl RawFrame {
    pub fn mean(&self) -> f64 {
        if self.data.is_empty() {
            return 0.0;
        }
        let sum: u64 = self.data.iter().map(|&v| v as u64).sum();
        sum as f64 / self.data.len() as f64
    }
}

/// Abstraction over live hardware or synthetic/recorded frame sources (for testing).
pub trait FrameSource {
    fn calibrate(&mut self) -> Result<RawFrame, SensorError>;
    fn read_frame(&mut self) -> Result<RawFrame, SensorError>;
}

pub struct Sensor {
    usb: UsbDevice,
    pub info: SensorInfo,
}

impl Sensor {
    pub fn open() -> Result<Self, SensorError> {
        let usb = UsbDevice::open(VID, PID, 0)?;
        let fw = Self::cmd_on(&usb, CMD_GET_FW_VER, 2, DEFAULT_TIMEOUT_MS)?;
        let dim = Self::cmd_on(&usb, CMD_GET_SENSOR_DIM, 4, DEFAULT_TIMEOUT_MS)?;
        let mut width = dim[2] as usize;
        let mut height = dim[0] as usize;
        // Some firmwares report the last index instead of the pixel count.
        if width % 2 == 1 && height % 2 == 1 {
            width += 1;
            height += 1;
        }
        let fw_version = ((fw[0] as u16) << 8) | (fw[1] as u16);
        let info = SensorInfo {
            fw_version,
            width,
            height,
        };
        Ok(Self { usb, info })
    }

    fn cmd_on(
        usb: &UsbDevice,
        cmd: &[u8],
        response_len: usize,
        timeout_ms: u64,
    ) -> Result<Vec<u8>, UsbError> {
        usb.write(EP_CMD_OUT, cmd, timeout_ms)?;
        if response_len == 0 {
            return Ok(Vec::new());
        }
        usb.read(EP_CMD_IN, response_len, timeout_ms)
    }

    fn cmd(&self, cmd: &[u8], response_len: usize) -> Result<Vec<u8>, UsbError> {
        Self::cmd_on(&self.usb, cmd, response_len, DEFAULT_TIMEOUT_MS)
    }

    pub fn calibration_mean(&self) -> Result<Option<u16>, SensorError> {
        if self.info.fw_version < MIN_CALIBRATION_FW {
            return Ok(None);
        }
        let b = self.cmd(CMD_CALIB_MEAN, 2)?;
        Ok(Some(((b[0] as u16) << 8) | (b[1] as u16)))
    }
}

impl FrameSource for Sensor {
    fn read_frame(&mut self) -> Result<RawFrame, SensorError> {
        let w = self.info.width;
        let h = self.info.height;
        self.usb.write(EP_CMD_OUT, CMD_GET_IMAGE, DEFAULT_TIMEOUT_MS)?;
        let raw = self.usb.read(EP_IMG_IN, w * h * 2, DEFAULT_TIMEOUT_MS)?;
        let mut data = Vec::with_capacity(w * h);
        for chunk in raw.chunks_exact(2) {
            data.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Ok(RawFrame {
            width: w,
            height: h,
            data,
        })
    }

    fn calibrate(&mut self) -> Result<RawFrame, SensorError> {
        let mut background = self.read_frame()?;
        let Some(mut target) = self.calibration_mean()? else {
            // Older firmwares (< 0x0138, e.g. 0x0135 on ASUS UX330UAK) do not
            // implement firmware calibration; use the bare-sensor frame directly.
            return Ok(background);
        };
        if (background.mean() - target as f64).abs() <= CALIB_MAX_DELTA {
            return Ok(background);
        }

        let mut seen_busy = false;
        for _ in 0..CALIB_ATTEMPTS {
            let status = self.cmd(CMD_CALIB_STATUS, 1)?[0];
            if status == 0x01 {
                seen_busy = true;
            } else if status == 0x03 && seen_busy {
                background = self.read_frame()?;
                target = self.calibration_mean()?.unwrap_or(target);
                if (background.mean() - target as f64).abs() <= CALIB_MAX_DELTA {
                    return Ok(background);
                }
                seen_busy = false;
            }
            thread::sleep(Duration::from_millis(50));
        }

        Err(SensorError::Calibration {
            mean: background.mean(),
            target,
        })
    }
}

impl Drop for Sensor {
    fn drop(&mut self) {
        let _ = self.usb.write(EP_CMD_OUT, CMD_STOP, 500);
    }
}

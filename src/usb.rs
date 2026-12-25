//! Pure-Rust synchronous USB bulk transfer wrapper over `nusb` (Linux usbfs).
//!
//! Zero C `libusb` dependency. Supports per-transfer timeouts so stalled USB
//! endpoints (e.g. after suspend/resume) fail cleanly instead of hanging.

use std::time::Duration;

use nusb::transfer::RequestBuffer;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum UsbError {
    #[error("cannot find USB device {vid:04x}:{pid:04x}")]
    NotFound { vid: u16, pid: u16 },

    #[error("USB I/O error ({what}): {source}")]
    Io {
        what: String,
        #[source]
        source: std::io::Error,
    },

    #[error("USB transfer error on endpoint 0x{endpoint:02x}: {source}")]
    Transfer {
        endpoint: u8,
        #[source]
        source: nusb::transfer::TransferError,
    },

    #[error("USB transfer timed out on endpoint 0x{endpoint:02x} after {timeout_ms}ms")]
    Timeout { endpoint: u8, timeout_ms: u64 },

    #[error("short {direction} on endpoint 0x{endpoint:02x}: {actual}/{expected}")]
    ShortTransfer {
        direction: &'static str,
        endpoint: u8,
        actual: usize,
        expected: usize,
    },
}

pub struct UsbDevice {
    _device: nusb::Device,
    interface: nusb::Interface,
    rt: tokio::runtime::Runtime,
}

impl UsbDevice {
    /// Open the first USB device matching `vid:pid` and claim `interface_num`.
    pub fn open(vid: u16, pid: u16, interface_num: u8) -> Result<Self, UsbError> {
        let dev_info = nusb::list_devices()
            .map_err(|e| UsbError::Io {
                what: "list USB devices".into(),
                source: e,
            })?
            .find(|d| d.vendor_id() == vid && d.product_id() == pid)
            .ok_or(UsbError::NotFound { vid, pid })?;

        let device = dev_info.open().map_err(|e| UsbError::Io {
            what: format!("open {vid:04x}:{pid:04x} (absent or no permission)"),
            source: e,
        })?;

        let interface = device
            .detach_and_claim_interface(interface_num)
            .map_err(|e| UsbError::Io {
                what: format!("claim interface {interface_num} (is fprintd using the sensor?)"),
                source: e,
            })?;

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .map_err(|e| UsbError::Io {
                what: "create USB runtime".into(),
                source: e,
            })?;

        Ok(Self {
            _device: device,
            interface,
            rt,
        })
    }

    /// Write all bytes to a bulk OUT endpoint.
    pub fn write(&self, endpoint: u8, data: &[u8], timeout_ms: u64) -> Result<(), UsbError> {
        let expected = data.len();
        let fut = self.interface.bulk_out(endpoint, data.to_vec());
        let completion = self
            .rt
            .block_on(async move {
                tokio::time::timeout(Duration::from_millis(timeout_ms), fut).await
            })
            .map_err(|_| UsbError::Timeout {
                endpoint,
                timeout_ms,
            })?;

        completion
            .status
            .map_err(|source| UsbError::Transfer { endpoint, source })?;

        let actual = completion.data.actual_length();
        if actual != expected {
            return Err(UsbError::ShortTransfer {
                direction: "write",
                endpoint,
                actual,
                expected,
            });
        }
        Ok(())
    }

    /// Read exactly `length` bytes from a bulk IN endpoint.
    pub fn read(&self, endpoint: u8, length: usize, timeout_ms: u64) -> Result<Vec<u8>, UsbError> {
        let fut = self.interface.bulk_in(endpoint, RequestBuffer::new(length));
        let completion = self
            .rt
            .block_on(async move {
                tokio::time::timeout(Duration::from_millis(timeout_ms), fut).await
            })
            .map_err(|_| UsbError::Timeout {
                endpoint,
                timeout_ms,
            })?;

        completion
            .status
            .map_err(|source| UsbError::Transfer { endpoint, source })?;

        if completion.data.len() != length {
            return Err(UsbError::ShortTransfer {
                direction: "read",
                endpoint,
                actual: completion.data.len(),
                expected: length,
            });
        }
        Ok(completion.data)
    }
}

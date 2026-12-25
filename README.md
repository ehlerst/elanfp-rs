# elanfp-rs

Pure-Rust fingerprint daemon for the **ELAN `04f3:0903`** capacitive sensor (found in ASUS ZenBook UX330UA/UX330UAK, UM431DA, UX431DA, and VivoBook laptops), implementing `fprintd`'s `net.reactivated.Fprint` D-Bus API.

This is a pure-Rust reimplementation of [`juxuanu/elanfp`](https://gitlab.com/juxuanu/elanfp) with **zero C/C++ runtime dependencies** (no `libfprint`, no OpenCV, no `libusb`, no Python, no GLib):

- **USB (`nusb`):** Pure-Rust Linux `usbfs` bulk transfers with per-transfer timeouts.
- **Image processing & RootSIFT (`src/image.rs`, `src/sift.rs`, `src/matcher.rs`):** Pure-Rust background subtraction, separable Gaussian blur, 5×5 erosion, bicubic upscaling, CLAHE, Lowe SIFT + RootSIFT descriptors, 2-point similarity RANSAC, and coordinate-descent ridge correlation.
- **D-Bus & PolicyKit (`zbus`):** Full `net.reactivated.Fprint.Manager` & `net.reactivated.Fprint.Device` interfaces so KDE Plasma lock screen, GNOME Settings, `pam_fprintd`, and `fprintd-*` tools work unmodified.

## Hardware Variants (`04f3:0903`)

Multiple physical ELAN sensors share USB ID `04f3:0903` with different dimensions and firmware revisions. `elanfp-rs` queries the sensor dynamically at open time:

| Example Laptop | Firmware | Sensor Size | Firmware Calibration (`0x40 0x23`/`0x24`) |
|---|---|---|---|
| ASUS ZenBook UX330UAK | `0x0135` | `96×96` | Not supported (`fw < 0x0138`); uses bare-sensor frame directly |
| ASUS ZenBook UM431DA / UX431DA | `>= 0x0138` | `80×80` | Supported (`ELAN_MIN_CALIBRATION_FW = 0x0138`) |

If your `04f3:0903` reports a different size or firmware version, `elanfp-rs info` will display it and the matcher adapts automatically to the reported dimensions.

## Build & Test

```bash
cargo test --release
cargo build --release
```

Binary is produced at `target/release/elanfp-rs`.

## Quick Hardware Test (No System Changes)

Give your user temporary access to the USB node (or run with `sudo`):

```bash
sudo ./target/release/elanfp-rs info
sudo ./target/release/elanfp-rs live
sudo ./target/release/elanfp-rs enroll /tmp/right-index.efp
sudo ./target/release/elanfp-rs verify /tmp/right-index.efp --learn
```

## Installing

### Arch Linux / CachyOS (`pacman` via `PKGBUILD`)

Build from source:

```bash
cd packaging/arch && makepkg -sic
```

Or install the prebuilt binary from GitHub Releases (no Rust toolchain needed, takes ~2 seconds):

```bash
cd packaging/arch && makepkg -p PKGBUILD-bin -sic
```

Uninstall cleanly anytime with `sudo pacman -Rns elanfp-rs` (or `elanfp-rs-bin`).

### Any Linux Distro (`Makefile`)

```bash
make build
sudo make install
# Optional: also enable fingerprint for sudo and polkit prompts
sudo make install-pam
```

Uninstall with `sudo make uninstall`.

Then enroll with standard `fprintd`:

```bash
fprintd-enroll
fprintd-verify
```

## Security Notes

Treat this as a convenience unlock factor with password fallback:
- The `04f3:0903` sensor only captures a small ~4.5 mm patch of skin (~80×80 px) and has no liveness/spoof detection.
- Templates are stored compressed in `/var/lib/elanfp-rs/<user>/<finger>.efp` with `0600` permissions inside `0700` directories.
- On KDE Plasma, keep password login for SDDM so KWallet auto-unlocks, and use fingerprint for screen unlock (`kde-fingerprint`), `sudo`, and `polkit`.

## Credits & License

Ported from [`juxuanu/elanfp`](https://gitlab.com/juxuanu/elanfp) (GPL-3.0-or-later); USB protocol commands originate from `libfprint`'s `elan` driver.

Licensed under **GPL-3.0-or-later** — see [LICENSE](LICENSE).

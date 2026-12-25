# elanfp-rs

Pure-Rust fingerprint daemon for the **ELAN `04f3:0903`** capacitive sensor (found in ASUS ZenBook UX330UA/UX330UAK, UM431DA, UX431DA, and VivoBook laptops), implementing `fprintd`'s `net.reactivated.Fprint` D-Bus API.

Documentation & comparison: **https://ehlerst.github.io/elanfp-rs/**

## Quickstart (Arch Linux / CachyOS)

Install the prebuilt binary from GitHub Releases (~2 seconds, no Rust toolchain needed):

```bash
git clone https://github.com/ehlerst/elanfp-rs.git
cd elanfp-rs/packaging/arch
makepkg -p PKGBUILD-bin -sic
```

*(Prefer compiling from source? Run `makepkg -sic` in `packaging/arch` instead.)*

Enroll your finger(s) and verify:

```bash
fprintd-enroll                        # default right-index-finger (20 presses)
fprintd-enroll -f left-index-finger   # optional: enroll additional fingers
fprintd-verify                        # verify against all enrolled fingers
sudo -k && sudo true                  # test sudo fingerprint prompt
```

### Where It Works & Where to Configure It

The Arch package installs a systemd drop-in for `fprintd.service` (`/usr/lib/systemd/system/fprintd.service.d/elanfp-rs.conf`) and a udev rule disabling USB autosuspend (`/usr/lib/udev/rules.d/50-elan-fingerprint.rules`):

- **KDE Plasma lock screen & GNOME Settings:** Works automatically via `fprintd` (`/usr/lib/pam.d/kde-fingerprint` on KDE).
- **`sudo` prompts:** Configured via `/etc/sudoers.d/50-elanfp-rs` and `/etc/pam.d/sudo-elanfp-rs` (10s timeout, then password fallback). Edit `timeout=10` there to change the wait time, or comment out `/etc/sudoers.d/50-elanfp-rs` to disable fingerprint for `sudo`.
- **Graphical `polkit` prompts:** Configured via `/etc/pam.d/polkit-1` (10s timeout, then password fallback).
- **SDDM login screen (`/etc/pam.d/sddm`):** Intentionally left password-only so `pam_kwallet5` can auto-unlock KWallet at boot. If you want SDDM fingerprint login anyway, add `-auth sufficient pam_fprintd.so` to `/etc/pam.d/sddm`.
- **Uninstall cleanly anytime:** `sudo pacman -Rns elanfp-rs-bin` (or `elanfp-rs`).

---

## Why elanfp-rs

This is a pure-Rust reimplementation of [`juxuanu/elanfp`](https://gitlab.com/juxuanu/elanfp) with **zero C/C++ runtime dependencies** (no `libfprint`, no OpenCV, no `libusb`, no Python, no GLib):

- **USB (`nusb`):** Pure-Rust Linux `usbfs` bulk transfers with per-transfer timeouts.
- **Image processing & RootSIFT (`src/image.rs`, `src/sift.rs`, `src/matcher.rs`):** Pure-Rust background subtraction, separable Gaussian blur, 5×5 erosion, bicubic upscaling, CLAHE, Lowe SIFT + RootSIFT descriptors, 2-point similarity RANSAC, and coordinate-descent ridge correlation.
- **D-Bus & PolicyKit (`zbus`):** Full `net.reactivated.Fprint.Manager` & `net.reactivated.Fprint.Device` interfaces so KDE Plasma lock screen, GNOME Settings, `pam_fprintd`, and `fprintd-*` tools work unmodified.

## Hardware Variants (`04f3:0903`)

Multiple physical ELAN sensors share USB ID `04f3:0903` with different dimensions and firmware revisions. `elanfp-rs` queries the sensor dynamically at open time:

| Example Laptop | Firmware | Sensor Size | Firmware Calibration (`0x40 0x23`/`0x24`) |
|---|---|---|---|
| ASUS ZenBook UX330UAK | `0x0135` | `96×96` | Not supported (`fw < 0x0138`); caches bare-sensor background across retries |
| ASUS ZenBook UM431DA / UX431DA | `>= 0x0138` | `80×80` | Supported (`ELAN_MIN_CALIBRATION_FW = 0x0138`) |

If your `04f3:0903` reports a different size or firmware version, `elanfp-rs info` will display it and the matcher adapts automatically to the reported dimensions.

## Other Linux Distros (`Makefile`)

```bash
make build
sudo make install
# Optional: also enable fingerprint for sudo and polkit prompts
sudo make install-pam
```

Uninstall with `sudo make uninstall`.

## Development & Local Hardware Test (No System Changes)

```bash
cargo test --release
cargo build --release
sudo ./target/release/elanfp-rs info
sudo ./target/release/elanfp-rs live
sudo ./target/release/elanfp-rs enroll /tmp/right-index.efp
sudo ./target/release/elanfp-rs verify /tmp/right-index.efp --learn
```

## Security Notes

Treat this as a convenience unlock factor with password fallback:
- The `04f3:0903` sensor only captures a small ~4.5 mm patch of skin (`80×80` or `96×96` px) and has no liveness/spoof detection.
- Templates are stored compressed in `/var/lib/elanfp-rs/<user>/<finger>.efp` with `0600` permissions inside `0700` directories.
- On KDE Plasma, keep password login for SDDM so KWallet auto-unlocks, and use fingerprint for screen unlock (`kde-fingerprint`), `sudo`, and `polkit`.

## Credits & License

Ported from [`juxuanu/elanfp`](https://gitlab.com/juxuanu/elanfp) (GPL-3.0-or-later); USB protocol commands originate from `libfprint`'s `elan` driver.

Licensed under **GPL-3.0-or-later** — see [LICENSE](LICENSE).

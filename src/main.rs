//! `elanfp-rs`: pure-Rust fingerprint daemon & CLI for the ELAN 04f3:0903 sensor.

mod daemon;
mod image;
mod matcher;
mod sensor;
mod sift;
mod template;
mod touch;
mod usb;

#[cfg(test)]
mod tests;

use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::{Parser, Subcommand};

use crate::matcher::{NO_MATCH, best_match, extract};
use crate::sensor::{FrameSource, Sensor};
use crate::template::{
    ENROLL_TOUCHES, Enroller, MIN_KEYPOINTS, Template, VERIFY_COVERAGE, VERIFY_MAX_FRAMES,
    VERIFY_MAX_SECONDS, VERIFY_SPACING, VerifyResult, learn_touch,
};
use crate::touch::FingerTracker;

#[derive(Parser)]
#[command(
    name = "elanfp-rs",
    version,
    about = "Pure-Rust fingerprint daemon for the ELAN 04f3:0903 sensor (fprintd D-Bus API)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run the fprintd-compatible D-Bus daemon
    Daemon {
        /// Development mode: use session bus, disable polkit, own user only
        #[arg(long)]
        session: bool,

        /// Exit after this many idle seconds (0 = never)
        #[arg(long, default_value_t = 0.0)]
        idle_exit: f64,

        /// Template storage directory (default: $STATE_DIRECTORY or /var/lib/elanfp-rs)
        #[arg(long)]
        state_dir: Option<PathBuf>,

        /// Verbose logging
        #[arg(short, long)]
        verbose: bool,
    },

    /// Identify the sensor and measure raw frame rate
    Info,

    /// Display a live skin-coverage bar in the terminal
    Live,

    /// Enroll a finger locally into a template file (for testing)
    Enroll {
        /// Output template path (e.g. data/right-index.efp)
        path: PathBuf,
    },

    /// Verify touches against a local template file (for testing)
    Verify {
        /// Template path
        path: PathBuf,

        /// Number of touches to test
        #[arg(short = 'n', long, default_value_t = 10)]
        touches: usize,

        /// Update template with accepted touches
        #[arg(long)]
        learn: bool,
    },
}

fn default_state_dir() -> PathBuf {
    if let Ok(sd) = std::env::var("STATE_DIRECTORY") {
        if let Some(first) = sd.split(':').next() {
            if !first.is_empty() {
                return PathBuf::from(first);
            }
        }
    }
    PathBuf::from("/var/lib/elanfp-rs")
}

#[optimize(size)]
fn cmd_info() -> Result<()> {
    let mut sensor = Sensor::open()?;
    println!("{}", sensor.info);
    let target = sensor.calibration_mean()?;
    let n = 30usize;
    let t0 = Instant::now();
    let mut last_mean = 0.0;
    for _ in 0..n {
        let f = sensor.read_frame()?;
        last_mean = f.mean();
    }
    let dt = t0.elapsed().as_secs_f64();
    match target {
        Some(t) => println!(
            "{n} frames in {dt:.2}s ({:.1} fps), mean {last_mean:.0} (target {t})",
            n as f64 / dt
        ),
        None => println!(
            "{n} frames in {dt:.2}s ({:.1} fps), mean {last_mean:.0} (fw < 0x0138: no fw calibration)",
            n as f64 / dt
        ),
    }
    Ok(())
}

#[optimize(size)]
fn cmd_live() -> Result<()> {
    let sensor = Sensor::open()?;
    println!("{} — press Ctrl-C to stop", sensor.info);
    let mut tracker = FingerTracker::new(sensor)?;
    let mut out = io::stdout();
    loop {
        let f = tracker.read()?;
        let bars = (f.coverage * 40.0).round() as usize;
        write!(
            out,
            "\rcoverage {:5.1}% [{}{}]",
            f.coverage * 100.0,
            "#".repeat(bars.min(40)),
            " ".repeat(40usize.saturating_sub(bars))
        )?;
        out.flush()?;
    }
}

#[optimize(size)]
fn cmd_enroll(path: PathBuf) -> Result<()> {
    let sensor = Sensor::open()?;
    println!(
        "{} — enrolling {ENROLL_TOUCHES} touches into {}",
        sensor.info,
        path.display()
    );
    let mut tracker = FingerTracker::new(sensor)?;
    let mut enroller = Enroller::new();

    while enroller.touches < ENROLL_TOUCHES {
        print!("touch {}/{ENROLL_TOUCHES}: ", enroller.touches + 1);
        io::stdout().flush()?;
        tracker.wait_down(None)?;
        let mut frames = Vec::new();
        tracker.for_each_touch_frame(|f| {
            frames.push(f);
            true
        })?;
        let res = enroller.add_touch(&frames);
        if res.kept == 0 {
            println!("not used ({})", res.reason);
        } else {
            println!(
                "kept {} frames (known: {} inliers, corr {:.2})",
                res.kept, res.known.inliers, res.known.correlation
            );
        }
    }

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    enroller.template.save(&path)?;
    println!(
        "saved {} enrolled frames to {}",
        enroller.template.frames.len(),
        path.display()
    );
    Ok(())
}

#[optimize(size)]
fn cmd_verify(path: PathBuf, touches: usize, learn: bool) -> Result<()> {
    let mut template = Template::load(&path)?;
    let sensor = Sensor::open()?;
    println!(
        "{} — loaded {} enrolled + {} learned frames",
        sensor.info,
        template.frames.len(),
        template.learned.len()
    );
    let mut tracker = FingerTracker::new(sensor)?;

    for i in 1..=touches {
        print!("touch {i}/{touches}: ");
        io::stdout().flush()?;
        tracker.wait_down(None)?;
        let refs = template.all_frames();
        let mut tried = 0usize;
        let mut best = NO_MATCH;
        let mut start_t: Option<f64> = None;
        let mut last_t: Option<f64> = None;
        let mut matched: Option<VerifyResult> = None;
        let mut rest = Vec::new();

        tracker.for_each_touch_frame(|frame| {
            if let Some(vr) = matched {
                if learn && vr.teaches() {
                    rest.push(frame);
                    return true;
                }
                return false;
            }
            let st = *start_t.get_or_insert(frame.time);
            if frame.time - st > VERIFY_MAX_SECONDS || tried >= VERIFY_MAX_FRAMES {
                return false;
            }
            if frame.coverage < VERIFY_COVERAGE {
                return true;
            }
            if let Some(lt) = last_t {
                if frame.time - lt < VERIFY_SPACING {
                    return true;
                }
            }
            let features = extract(&frame.signal);
            if features.len() < MIN_KEYPOINTS / 2 {
                return true;
            }
            tried += 1;
            last_t = Some(frame.time);
            let m = best_match(&features, &refs);
            if m.is_better_than(&best) {
                best = m;
            }
            if m.accepted() {
                matched = Some(VerifyResult {
                    matched: true,
                    m,
                    frames_tried: tried,
                });
                return learn;
            }
            true
        })?;

        if let Some(vr) = matched {
            let mut extra = String::new();
            if learn && vr.teaches() && !rest.is_empty() {
                let added = learn_touch(&rest, &mut template, vr);
                if added > 0 {
                    template.save(&path)?;
                    extra = format!(", learned +{added}");
                }
            }
            println!(
                "MATCH ({} inliers, corr {:.2}, area {}, frame {}{extra})",
                vr.m.inliers, vr.m.correlation, vr.m.area, vr.frames_tried
            );
        } else if tried > 0 {
            println!(
                "NO MATCH ({tried} frames, best {} inliers, corr {:.2}, area {})",
                best.inliers, best.correlation, best.area
            );
        } else {
            println!("too light or too brief");
        }
    }
    Ok(())
}

#[optimize(size)]
fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Daemon {
            session,
            idle_exit,
            state_dir,
            verbose,
        } => {
            let filter = if verbose { "elanfp_rs=info" } else { "elanfp_rs=warn" };
            tracing_subscriber::fmt()
                .with_env_filter(filter)
                .with_target(false)
                .init();
            let dir = state_dir.unwrap_or_else(default_state_dir);
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(daemon::run_daemon(session, idle_exit, dir))
        }
        Command::Info => cmd_info(),
        Command::Live => cmd_live(),
        Command::Enroll { path } => cmd_enroll(path),
        Command::Verify {
            path,
            touches,
            learn,
        } => cmd_verify(path, touches, learn),
    }
}

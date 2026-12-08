//! `LARP_FRAME_LOG=<path>`: one CSV row per present, for the benchmark's
//! per-frame statistics (average fps, 1 % and
//! 0.1 % lows, the worst frame). Nothing is done without it.
//!
//! Columns: `frame` (presents counted since the start, the same number
//! `cardzones` files the card's time under), `utc_us` (the present's wall
//! clock, microseconds since 1970), `ms` (time since the present before),
//! `pipe_wait_ms` (what title threads spent waiting for pipelines being
//! made since the present before, summed over threads), `pipe_waits`,
//! `pipes_loaded` / `pipes_compiled` (host pipelines created from a blob /
//! compiled since the present before).
//!
//! With `LARP_CARD_TIMES` too, `cardzones` writes `<path>.gpu.csv` at each
//! report: `frame,graphics_ms,compute_ms`, the card's busy time of the work
//! that landed between that frame's present and the next one's.
//!
//! The rows go through a buffer flushed with each frame line (every five
//! seconds); a run killed loses at most that last stretch.

use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

struct Out {
    rows: std::io::BufWriter<std::fs::File>,
    gpu: Option<std::io::BufWriter<std::fs::File>>,
    /// The counters at the present before.
    last: [u64; 4],
}

static OUT: Mutex<Option<Out>> = Mutex::new(None);
static TRIED: std::sync::Once = std::sync::Once::new();

/// Title threads' waits for pipelines being made: how many ended, and their
/// microseconds (`pipeline::make`).
pub(crate) static PIPE_WAITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static PIPE_WAIT_US: AtomicU64 = AtomicU64::new(0);

/// A title thread waited `waited` for a pipeline being made.
pub(crate) fn pipe_waited(waited: std::time::Duration) {
    PIPE_WAITS.fetch_add(1, Ordering::Relaxed);
    PIPE_WAIT_US.fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
}

fn counters() -> [u64; 4] {
    [
        PIPE_WAIT_US.load(Ordering::Relaxed),
        PIPE_WAITS.load(Ordering::Relaxed),
        crate::pipeline::blobs::LOADED.load(Ordering::Relaxed),
        crate::pipeline::blobs::MADE.load(Ordering::Relaxed),
    ]
}

fn open() {
    TRIED.call_once(|| {
        let Some(path) = std::env::var_os("LARP_FRAME_LOG").filter(|p| !p.is_empty()) else { return };
        let path = std::path::PathBuf::from(path);
        match std::fs::File::create(&path) {
            Ok(file) => {
                let mut rows = std::io::BufWriter::with_capacity(1 << 16, file);
                let _ = writeln!(rows, "frame,utc_us,ms,pipe_wait_ms,pipe_waits,pipes_loaded,pipes_compiled");
                let gpu = if crate::cardzones::times() {
                    let mut gpu_path = path.clone().into_os_string();
                    gpu_path.push(".gpu.csv");
                    std::fs::File::create(&gpu_path).ok().map(|f| {
                        let mut w = std::io::BufWriter::with_capacity(1 << 15, f);
                        let _ = writeln!(w, "frame,graphics_ms,compute_ms");
                        w
                    })
                } else {
                    None
                };
                tracing::info!(path = %path.display(), card = gpu.is_some(), "frame log: a row per present (LARP_FRAME_LOG)");
                *OUT.lock().unwrap_or_else(|e| e.into_inner()) = Some(Out { rows, gpu, last: counters() });
            }
            Err(e) => tracing::warn!(path = %path.display(), "frame log: not opened: {e}"),
        }
    });
}

/// Presents counted (as `cardzones` counts them: a present's frame is the
/// count before it).
static PRESENTS: AtomicU64 = AtomicU64::new(0);

/// At each present: `interval_us` the time since the present before (none
/// for the first).
pub(crate) fn present(interval_us: Option<u32>) {
    let frame = PRESENTS.fetch_add(1, Ordering::Relaxed);
    open();
    let mut out = OUT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(out) = out.as_mut() else { return };
    let now = counters();
    let d: [u64; 4] = std::array::from_fn(|i| now[i].saturating_sub(out.last[i]));
    out.last = now;
    let utc_us = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_micros() as u64);
    let ms = interval_us.map_or(0.0, |us| f64::from(us) / 1e3);
    let _ = writeln!(out.rows, "{frame},{utc_us},{ms:.3},{:.3},{},{},{}", d[0] as f64 / 1e3, d[1], d[2], d[3]);
}

/// The card's busy ms per landed frame (`cardzones::report`).
pub(crate) fn gpu_rows(rows: &[(u64, f64, f64)]) {
    let mut out = OUT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = out.as_mut().and_then(|o| o.gpu.as_mut()) else { return };
    for (frame, graphics, compute) in rows {
        let _ = writeln!(gpu, "{frame},{graphics:.3},{compute:.3}");
    }
}

/// With each frame line: what is buffered goes to the files.
pub(crate) fn flush() {
    let mut out = OUT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(out) = out.as_mut() {
        let _ = out.rows.flush();
        if let Some(gpu) = out.gpu.as_mut() {
            let _ = gpu.flush();
        }
    }
}

/// Whether the frame log is on (`LARP_FRAME_LOG` set).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_FRAME_LOG").is_some_and(|p| !p.is_empty()))
}

//! (local) `LARP_LIVE_DIR=<dir>`: live controls from files in a directory, read every 300 ms, for
//! finding which draws make a picture wrong while the game runs:
//! - `skip.txt`: shader hashes (16 hex digits each, anything else between them ignored); a draw or
//!   dispatch with any of them in its pipeline is dropped, as with `LARP_SKIP_PIPELINES`, but the
//!   list is re-read when the file changes.
//! - `dump` (any content): the draws of the next half second are listed in `drawn.txt`, one line
//!   per pipeline (its stages' hashes) with how many draws it had; the trigger file is removed.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::Duration;

static SKIP: RwLock<Vec<String>> = RwLock::new(Vec::new());
static ANY_SKIP: AtomicBool = AtomicBool::new(false);
static DUMPING: AtomicBool = AtomicBool::new(false);
static DRAWN: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

pub(crate) fn start() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let Some(dir) = std::env::var_os("LARP_LIVE_DIR").map(PathBuf::from) else {
            return;
        };
        let _ = std::fs::create_dir_all(&dir);
        tracing::info!(dir = %dir.display(), "live controls: skip.txt and dump read every 300 ms (local)");
        let _ = std::thread::Builder::new().name("larp live".into()).spawn(move || poll(&dir));
    });
}

fn hashes_in(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_ascii_hexdigit())
        .filter(|w| w.len() == 16)
        .map(str::to_ascii_lowercase)
        .collect()
}

fn poll(dir: &std::path::Path) {
    let mut last: Option<String> = None;
    loop {
        std::thread::sleep(Duration::from_millis(300));
        let text = std::fs::read_to_string(dir.join("skip.txt")).unwrap_or_default();
        if last.as_deref() != Some(text.as_str()) {
            let list = hashes_in(&text);
            tracing::info!(count = list.len(), hashes = ?list, "live controls: skip list read (local)");
            ANY_SKIP.store(!list.is_empty(), Relaxed);
            *SKIP.write().unwrap_or_else(|e| e.into_inner()) = list;
            last = Some(text);
        }
        let trigger = dir.join("dump");
        if trigger.exists() {
            let _ = std::fs::remove_file(&trigger);
            *DRAWN.lock().unwrap_or_else(|e| e.into_inner()) = Some(HashMap::new());
            DUMPING.store(true, Relaxed);
            std::thread::sleep(Duration::from_millis(500));
            DUMPING.store(false, Relaxed);
            let drawn = DRAWN.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let mut rows: Vec<(String, u64)> = drawn.into_iter().collect();
            rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let out: String = rows.iter().map(|(k, n)| format!("{n}\t{k}\n")).collect();
            let _ = std::fs::write(dir.join("drawn.txt"), out);
            tracing::info!(pipelines = rows.len(), "live controls: drawn.txt written (local)");
        }
    }
}

/// Whether the live list names `hash`.
pub(crate) fn skipped(hash: &str) -> bool {
    ANY_SKIP.load(Relaxed) && SKIP.read().unwrap_or_else(|e| e.into_inner()).iter().any(|h| h == hash)
}

/// A draw or dispatch about to run, while `dump` is listing them: `key` makes its line.
pub(crate) fn note(key: impl FnOnce() -> String) {
    if DUMPING.load(Relaxed) {
        let k = key();
        if let Some(map) = DRAWN.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            *map.entry(k).or_default() += 1;
        }
    }
}

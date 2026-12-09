//! (local) `LARP_LIVE_DIR=<dir>`: live controls from files in a directory, read every 300 ms, for
//! finding which draws make a picture wrong while the game runs:
//! - `skip.txt`: shader hashes (16 hex digits each, anything else between them ignored); a draw or
//!   dispatch with any of them in its pipeline is dropped, as with `LARP_SKIP_PIPELINES`, but the
//!   list is re-read when the file changes.
//! - `dump` (any content): the draws and dispatches of the next half second are listed in
//!   `drawn.txt`, one line per pipeline (its stages' hashes, `cs:` for compute) with how many it
//!   had; the trigger file is removed.
//! - `inspect.txt`: shader hashes; the next draw or dispatch of each writes the views it has bound
//!   (root slot, table entry, the title's view words, the host resource's format, size and levels)
//!   to `inspected.txt`, for its first 8 runs after each change of the file.
//! - `stock.txt`: shader hashes; a draw with a replaced pixel program among them runs the
//!   translator's own code for it in place of the replacement's (the program's quad mask variant
//!   with every pixel kept), so a replacement and the translation are flipped while the game
//!   runs. `dump` lists such draws as `stock:` lines.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::Duration;

static SKIP: RwLock<Vec<String>> = RwLock::new(Vec::new());
static ANY_SKIP: AtomicBool = AtomicBool::new(false);
static STOCK: RwLock<Vec<String>> = RwLock::new(Vec::new());
static ANY_STOCK: AtomicBool = AtomicBool::new(false);
static DUMPING: AtomicBool = AtomicBool::new(false);
static DRAWN: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);
static INSPECT: RwLock<Vec<String>> = RwLock::new(Vec::new());
static ANY_INSPECT: AtomicBool = AtomicBool::new(false);
static INSPECTED: Mutex<Vec<(String, u32)>> = Mutex::new(Vec::new());
/// Runs of each inspected hash written (a pass run once per level, say, is seen at each).
const INSPECT_RUNS: u32 = 8;
static DIR: OnceLock<PathBuf> = OnceLock::new();

pub(crate) fn start() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let Some(dir) = std::env::var_os("LARP_LIVE_DIR").map(PathBuf::from) else {
            return;
        };
        let _ = std::fs::create_dir_all(&dir);
        let _ = DIR.set(dir.clone());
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
    let mut last_inspect: Option<String> = None;
    let mut last_stock: Option<String> = None;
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
        let text = std::fs::read_to_string(dir.join("stock.txt")).unwrap_or_default();
        if last_stock.as_deref() != Some(text.as_str()) {
            let list = hashes_in(&text);
            tracing::info!(count = list.len(), hashes = ?list, "live controls: stock list read (local)");
            ANY_STOCK.store(!list.is_empty(), Relaxed);
            *STOCK.write().unwrap_or_else(|e| e.into_inner()) = list;
            last_stock = Some(text);
        }
        let text = std::fs::read_to_string(dir.join("inspect.txt")).unwrap_or_default();
        if last_inspect.as_deref() != Some(text.as_str()) {
            let list = hashes_in(&text);
            tracing::info!(count = list.len(), "live controls: inspect list read (local)");
            INSPECTED.lock().unwrap_or_else(|e| e.into_inner()).clear();
            ANY_INSPECT.store(!list.is_empty(), Relaxed);
            *INSPECT.write().unwrap_or_else(|e| e.into_inner()) = list;
            last_inspect = Some(text);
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

/// The first of `hashes` the inspect list names that has had fewer than `INSPECT_RUNS` runs
/// written since the list last changed (counted).
pub(crate) fn inspect_due<'a>(hashes: impl Iterator<Item = &'a str>) -> Option<String> {
    if !ANY_INSPECT.load(Relaxed) {
        return None;
    }
    let list = INSPECT.read().unwrap_or_else(|e| e.into_inner());
    let mut done = INSPECTED.lock().unwrap_or_else(|e| e.into_inner());
    for h in hashes {
        if !list.iter().any(|x| x == h) {
            continue;
        }
        match done.iter_mut().find(|(x, _)| x == h) {
            Some((_, n)) if *n >= INSPECT_RUNS => {}
            Some((_, n)) => {
                *n += 1;
                return Some(h.to_owned());
            }
            None => {
                done.push((h.to_owned(), 1));
                return Some(h.to_owned());
            }
        }
    }
    None
}

/// Appends an inspected pipeline's views to `inspected.txt`.
pub(crate) fn inspect_write(hash: &str, text: &str) {
    let Some(dir) = DIR.get() else {
        return;
    };
    use std::io::Write as _;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("inspected.txt")) {
        let _ = writeln!(f, "== {hash}\n{text}");
    }
    tracing::info!(hash, "live controls: inspected (local)");
}

/// Whether the live list names `hash`.
pub(crate) fn skipped(hash: &str) -> bool {
    ANY_SKIP.load(Relaxed) && SKIP.read().unwrap_or_else(|e| e.into_inner()).iter().any(|h| h == hash)
}

/// Whether the live `stock.txt` list names `hash`: its draws run the translator's code (the quad
/// mask variant, no pixel killed) in place of a replacement's.
pub(crate) fn stock(hash: &str) -> bool {
    ANY_STOCK.load(Relaxed) && STOCK.read().unwrap_or_else(|e| e.into_inner()).iter().any(|h| h == hash)
}

/// Whether the live controls are on (`LARP_LIVE_DIR`).
pub(crate) fn on() -> bool {
    DIR.get().is_some() || std::env::var_os("LARP_LIVE_DIR").is_some()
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

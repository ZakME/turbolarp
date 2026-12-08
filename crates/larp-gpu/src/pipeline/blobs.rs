//! Compiled host pipelines kept on disk, one cached blob each.
//!
//! Each host pipeline's own cache, `GetCachedBlob`, is kept in a file of
//! its own, named by a hash of all that its host description holds
//! ([`name`]: kind, root signature, the translated shaders' code, which
//! changes when a translation does, and the graphics state), and handed
//! back at creation as `D3D12_CACHED_PIPELINE_STATE`. A pipeline is
//! written when it is made, and again only when its blob did not serve
//! a creation (`STALE`: compiled again, the new blob written over it).
//!
//! The host's pipeline library, which this replaced, is written whole at
//! every save: 5.35 GB with the pipelines of earlier translations in it,
//! over 79 s under Proton, and a run that ended before a save did lost all
//! it had compiled (two runs compiled the same 2,500 one after
//! the other).
//!
//! - An entry's name is split into its first two hex digits and the rest.
//!   Native Windows uses a directory for the adapter, driver and PIX mode,
//!   or keeps blobs in process if that identity is unavailable.
//!   Each file has a header of ours (a tag, the blob's length and a hash
//!   of it), then the host's blob. A file that is short, of another tag or
//!   whose hash does not match is counted as damaged and taken as absent.
//! - Entries are written once, by one writer thread below normal priority
//!   fed by a channel, to a temporary name and renamed when complete: a
//!   file under an entry's name is always whole. The one lock shared with
//!   creation is the map of blobs still queued, held for a lookup, an
//!   insert or a removal and never over a disk call. What the queue holds
//!   when the process is killed is lost and compiled again by the next run.
//! - The host refuses a blob of another adapter, driver or vkd3d-proton
//!   build (`D3D12_ERROR_ADAPTER_NOT_FOUND`, `D3D12_ERROR_DRIVER_VERSION_MISMATCH`,
//!   also for a blob it finds damaged) or of another description
//!   (`E_INVALIDARG`): vkd3d-proton's `d3d12_cached_pipeline_state_validate`.
//!   The pipeline is then created without it, the code counted, and the
//!   entry replaced.
//!   Under vkd3d-proton each such host has a folder of its own
//!   ([`vkd3d_host`]), so only a blob it finds damaged is refused there.
//! - Under vkd3d-proton a pipeline made without a library has a
//!   `VkPipelineCache` of its own, and its blob holds that cache's data and
//!   the pipeline's SPIR-V, while vkd3d-proton keeps no cache of its own
//!   ([`prepare_host`]); with its own cache a blob holds no driver data.
//! - The list of the title's creations (`created`) is appended to by the
//!   writer (at most every 20 s, from the sweep), and at the end.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

#[cfg(test)]
#[path = "blobs/hardware_test.rs"]
mod hardware_test;
#[cfg(test)]
#[path = "blobs/tests.rs"]
mod tests;

/// The cache's folder for pipelines: driver blob directories under it, the
/// lists of the title's creations (`super::created`) beside them.
static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps compiled pipelines and the lists of the title's creations in
/// `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// The folder they are kept in, if any.
pub(crate) fn dir() -> Option<&'static PathBuf> {
    DIR.get()
}

/// The persistent properties of the device used to create native blobs.
#[derive(Clone, Copy)]
pub(crate) struct WindowsIdentity {
    pub(crate) adapter: [u8; 32],
    pub(crate) driver: u64,
    pub(crate) pix: bool,
}

static WINDOWS_IDENTITY: OnceLock<Option<WindowsIdentity>> = OnceLock::new();

/// Called once the native device and its capture mode have been selected.
pub(crate) fn set_windows_identity(identity: Option<WindowsIdentity>) {
    let _ = WINDOWS_IDENTITY.set(identity);
}

enum Scope<'a> {
    NativeWindows(Option<WindowsIdentity>),
    Wine { pix: bool, vkd3d: Option<&'a str> },
}

type Pending = Mutex<HashMap<String, Arc<[u8]>>>;

struct Store {
    entries: Option<PathBuf>,
    /// Entries awaiting the writer, or retained for this process when the
    /// native device's identity could not be established.
    pending: Arc<Pending>,
}

impl Store {
    fn new(root: &Path, scope: Scope<'_>) -> Self {
        let entries = match scope {
            Scope::NativeWindows(Some(identity)) => {
                let adapter = blake3::Hash::from_bytes(identity.adapter);
                let mode = if identity.pix { "pix" } else { "plain" };
                Some(root.join(format!("blobs-windows-v1-{adapter}-{:016x}-{mode}", identity.driver)))
            }
            Scope::NativeWindows(None) => None,
            Scope::Wine { pix: true, .. } => Some(root.join("blobs-pix")),
            Scope::Wine { pix: false, vkd3d: Some(host) } => Some(root.join(format!("blobs-{host}"))),
            Scope::Wine { pix: false, vkd3d: None } => Some(root.join("blobs")),
        };
        Self { entries, pending: Arc::default() }
    }

    fn on_disk(&self, name: &str) -> bool {
        if self.pending.lock().unwrap_or_else(|e| e.into_inner()).contains_key(name) {
            return true;
        }
        self.entries.as_ref().is_some_and(|dir| {
            std::fs::metadata(path_of(dir, name)).is_ok_and(|m| m.is_file() && m.len() > HEADER as u64)
        })
    }
}

fn store() -> Option<&'static Store> {
    static STORE: OnceLock<Store> = OnceLock::new();
    let dir = DIR.get()?;
    if !blobs_on() {
        return None;
    }
    let native = if crate::host::on_vkd3d() { None } else { Some(WINDOWS_IDENTITY.get()?) };
    Some(STORE.get_or_init(|| {
        let scope = match native {
            Some(identity) => Scope::NativeWindows(*identity),
            None => {
                let pix = crate::pix::capturing();
                let vkd3d = if pix { None } else { vkd3d_host() };
                Scope::Wine { pix, vkd3d }
            }
        };
        let store = Store::new(dir, scope);
        if let Some(entries) = &store.entries {
            tracing::debug!(folder = %entries.display(), "pipeline blobs: scoped entries");
        } else {
            tracing::warn!("pipeline blobs: the native adapter or driver identity is unavailable, blobs are kept in this process");
        }
        store
    }))
}

/// Whether compiled pipelines are kept on disk and loaded from there
/// (`LARP_PIPELINE_BLOBS=0` turns that off). Off, every pipeline is made
/// without a blob and none is kept, while the lists of the title's
/// creations are still read and written. Under Wine with Mesa RADV on
/// RDNA2, pipelines made from their blobs drew corrupted geometry and hung
/// the GPU where the same pipelines made anew did not (#732).
fn blobs_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = blobs_switch(std::env::var("LARP_PIPELINE_BLOBS").ok().as_deref());
        if !on {
            tracing::info!("pipeline blobs: off (LARP_PIPELINE_BLOBS=0), every pipeline is made anew");
        }
        on
    })
}

/// `LARP_PIPELINE_BLOBS`: `0` or `off` turns the blobs off; unset or any
/// other value keeps them.
fn blobs_switch(value: Option<&str>) -> bool {
    !value.map(str::trim).is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("off"))
}

/// Under vkd3d-proton, what it takes a cached blob by, as 16 hex digits:
/// a hash of the blob header's version, vendor and device, its build, its
/// shader interface key and the driver's cache UUID
/// (`struct vkd3d_pipeline_blob`, `d3d12_cached_pipeline_state_validate`:
/// a blob that differs in one of them is refused), read from the blob of
/// a pipeline of our own (`crate::indirect::own_pipeline`). `None` on
/// Windows, where a blob's layout is the driver's own, and if that
/// pipeline or its blob is not to be had.
///
/// The entries of each such host are in a folder of their own, so a run
/// of one neither is refused the other's nor writes its own over them:
/// the interface key differs by `VKD3D_CONFIG` (`fault`,
/// `descriptor_qa_checks`) and by the extensions left to vkd3d-proton
/// (`VKD3D_DISABLE_EXTENSIONS`), the UUID by driver version. In one folder,
/// 818 compute pipelines of one run were refused the blobs an earlier run
/// of another interface key had written under their names, and compiled
/// for 5 s each at the load.
fn vkd3d_host() -> Option<&'static str> {
    static HOST: OnceLock<Option<String>> = OnceLock::new();
    HOST.get_or_init(|| {
        if !crate::host::on_vkd3d() {
            return None;
        }
        let Some(pso) = crate::indirect::own_pipeline() else {
            tracing::warn!("pipeline blobs: no pipeline of ours to read the host from, the entries are in `blobs`");
            return None;
        };
        // SAFETY: a live pipeline; the header is copied out before the blob is let go.
        let header = unsafe { pso.GetCachedBlob() }.ok().and_then(|blob| {
            // SAFETY: the blob's own bytes, alive until it is released.
            let bytes =
                unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) };
            // Version, vendor, device (12 bytes), a checksum of the
            // contents (4), then build, interface key and UUID (32).
            (bytes.len() >= 48).then(|| [&bytes[..12], &bytes[16..48]].concat())
        });
        let Some(header) = header else {
            tracing::warn!("pipeline blobs: no cached blob of our own pipeline to read the host from, the entries are in `blobs`");
            return None;
        };
        // FNV-1a, 64 bits.
        let hash = header.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
        let word = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap_or_default());
        let host = format!("{hash:016x}");
        tracing::info!(
            folder = %format!("blobs-{host}"),
            build = %format!("{:x}", word(12)),
            interface_key = %format!("{:x}", word(20)),
            cache_uuid = %header[28..44].iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "pipeline blobs: this host's entries (vkd3d-proton's build, its shader interface key and the driver's cache UUID)"
        );
        Some(host)
    })
    .as_deref()
}

/// Appends the title's creations the list on disk lacks
/// (`super::created::save`), and says so.
pub(crate) fn save_created() {
    match super::created::save() {
        Some(Ok((new, listed))) if new > 0 => {
            tracing::debug!(new, listed, "pipeline creations: listed for the next start")
        }
        Some(Err(e)) => tracing::warn!(error = %e, "pipeline creations: the list for the next start is not saved"),
        _ => {}
    }
}

/// The option of vkd3d-proton's `VKD3D_CONFIG` that has it keep compiled
/// pipelines in the application's library.
const APP_CACHE: &str = "pipeline_library_app_cache";

/// Called before the host device is made: under Wine (vkd3d-proton), with
/// pipelines kept on disk, asks vkd3d-proton to keep no cache of its own,
/// so that a pipeline's cached blob holds what it is made from.
///
/// vkd3d-proton keeps a shader cache of its own (`vkd3d-proton.cache` in
/// the working folder) and then gives the application a library of names
/// only: it enforces `global_pipeline_cache` (`device_workarounds.c`,
/// "shader_cache is used, global_pipeline_cache is enforced"), with which
/// `CreatePipelineLibrary` stores neither the SPIR-V nor the driver's
/// compiled pipeline (`d3d12_device_CreatePipelineLibrary`). Its own cache
/// on an NVIDIA card holds shader module identifiers only (2,407 entries of
/// 200 bytes in one), which answer only while the driver's cache
/// still has the pipeline; else the DXIL is converted and compiled again.
/// Measured offline under Proton on the RTX 5090 with the driver's cache
/// off, 11 compute pipelines, made by one process and loaded by the next:
/// as before, a library of 1,816 bytes and every load as slow as a compile
/// (1.7-2.6 s for the 300 KB programs); with this option, 4.2 MB and each
/// load 1-23 ms. A pipeline made without a library then has a
/// `VkPipelineCache` of its own, and its cached blob holds that cache's
/// data and the pipeline's SPIR-V (`vkd3d_serialize_pipeline_state`).
/// vkd3d-proton reads `VKD3D_CONFIG` once, when the first
/// device is made, from this process's environment.
pub(crate) fn prepare_host() {
    if DIR.get().is_none() || !crate::host::on_vkd3d() {
        return;
    }
    let config = std::env::var("VKD3D_CONFIG").unwrap_or_default();
    if config.split([',', ';']).any(|o| o.trim() == APP_CACHE) {
        return;
    }
    let config = if config.trim().is_empty() { APP_CACHE.to_owned() } else { format!("{config},{APP_CACHE}") };
    // SAFETY: on Windows the standard library sets the variable under its
    // own lock with SetEnvironmentVariableW, which is safe to call while
    // other threads run; nothing holds a pointer into the environment.
    unsafe { std::env::set_var("VKD3D_CONFIG", &config) };
    tracing::info!(
        config,
        "vkd3d-proton: keeps compiled pipelines in their cached blobs, not in a cache of its own"
    );
}

/// Host pipelines made, and created from their blobs, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);
/// Pipelines created with their blob slowly enough to have been compiled
/// again ([`STALE`]), whose entry was replaced by the blob they now give.
pub(crate) static REFRESHED: AtomicU64 = AtomicU64::new(0);

/// A creation with a blob that takes longer than this was not served by the
/// blob's `VkPipelineCache` data: on the RTX 5090 such a hit takes under
/// 1 ms (1,505 of 1,505 compute pipelines of a run), a hit in the driver's
/// own disk cache 10-100 ms, a compile 0.1-20 s. The data had been written
/// in a process that gave static samplers other places (`super::pins`), or
/// by another driver; the driver's disk cache is no help past its file's
/// 4 GiB (its index holds 32-bit offsets: from there it appends compiled
/// code to the file and indexes none of it, so every later run compiles
/// again). The pipeline's cache now holds what was compiled, so its blob is
/// written over the old one and the next run is served by it.
///
/// 150 ms, above a disk-cache hit under the warm's 30 parallel creations (a
/// warm boot at 20 ms rewrote 1,104 entries the driver had served from disk,
/// each rewrite growing its blob), below any real compile.
const STALE: Duration = Duration::from_millis(150);

/// The pipeline creations running now: thread, what (load, make), the
/// pipeline, and since when (`crate::host::now_us`).
static CALLS: Mutex<Vec<(u32, &'static str, String, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Names the pipeline this thread makes next: its shaders.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// The pipeline this thread is making ([`label`]).
fn label_now() -> String {
    LABEL.with(|l| l.borrow().clone())
}

/// A creation of this thread, listed in [`CALLS`] until dropped.
struct Call(u32, u64, #[allow(dead_code)] larp_tracy::Zone);

fn call(what: &'static str, name: &str) -> Call {
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let label = LABEL.with(|l| l.borrow().clone());
    let zone = larp_tracy::Zone::at(match what {
        "load" => larp_tracy::location!("pipeline: load"),
        _ => larp_tracy::location!("pipeline: create"),
    });
    zone.text(format_args!("{label}"));
    CALLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((thread, what, format!("{name} {label}"), since));
    Call(thread, since, zone)
}

impl Drop for Call {
    fn drop(&mut self) {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| (c.0, c.3) != (self.0, self.1));
    }
}

/// For the report when the host device is removed: the pipeline creations
/// running at that moment.
pub(crate) fn removal_note() -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipelines: ");
    let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
    if calls.is_empty() {
        text.push_str("no creation running");
    }
    for (i, (thread, what, name, since)) in calls.iter().enumerate() {
        let _ = write!(
            text,
            "{}{what} of {name} running for {:.1} ms on thread {thread}",
            if i == 0 { "" } else { ", " },
            now.saturating_sub(*since) as f64 / 1000.0
        );
    }
    text
}

/// A pipeline's name on disk: the hash of what its host
/// description holds.
pub(crate) fn name(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root].into_iter().chain(code.iter().copied()).chain([state.as_bytes()]) {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().to_hex()[..32].to_owned()
}

/// The entry's file for the pipeline named `name` ([`name`], 32 hex
/// digits).
fn path_of(dir: &Path, name: &str) -> PathBuf {
    let split = name.len().min(2);
    dir.join(&name[..split]).join(&name[split..])
}

/// An entry's header: [`TAG`], the blob's length (u64, little-endian) and
/// the first 16 bytes of its blake3 hash; the blob follows.
const TAG: &[u8; 8] = b"VICBLOB1";
const HEADER: usize = 8 + 8 + 16;

fn header(blob: &[u8]) -> [u8; HEADER] {
    let mut header = [0u8; HEADER];
    header[..8].copy_from_slice(TAG);
    header[8..16].copy_from_slice(&(blob.len() as u64).to_le_bytes());
    header[16..].copy_from_slice(&blake3::hash(blob).as_bytes()[..16]);
    header
}

thread_local! {
    /// This thread makes a pipeline only for its blob ([`unless_on_disk`]),
    /// and whether [`pipeline`] passed one over because it had one.
    static WARMING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
}

/// `make`'s result and whether it was passed over: with `warming`, a
/// graphics or mesh pipeline [`pipeline`] is asked for on this thread
/// meanwhile is not created if its entry is on disk or queued for the
/// writer ([`Store::on_disk`]); `make` then sees the creation fail, and says
/// nothing of it ([`passed_over`]). For a pipeline made at the menu for
/// its blob alone (`super::make`): at a start after the first, every one.
pub(crate) fn unless_on_disk<T>(warming: bool, make: impl FnOnce() -> T) -> (T, bool) {
    WARMING.set((warming, false));
    let made = make();
    let (_, passed) = WARMING.replace((false, false));
    (made, passed)
}

/// How [`pipeline`]'s last creation on a thread went ([`last`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// Nothing created on this thread yet (or it failed).
    #[default]
    None,
    /// Created from its blob, which served it.
    Loaded,
    /// Created from its blob too slowly to have been served by it
    /// ([`STALE`]): its entry was written over with the blob it gives now.
    Rewritten,
    /// Compiled without a blob (none, a damaged one, or one the host
    /// refused), its blob then queued for the writer.
    Compiled,
}

thread_local! {
    /// What this thread's last [`pipeline`] call did, and the bytes of the
    /// blob it was created with or gave ([`last`]).
    static LAST: std::cell::Cell<(Outcome, u64)> = const { std::cell::Cell::new((Outcome::None, 0)) };
}

/// What the last [`pipeline`] call on this thread did, and the bytes of its
/// blob (about what the pipeline holds on the host's side while alive).
pub(crate) fn last() -> (Outcome, u64) {
    LAST.get()
}

/// Forgets this thread's last creation ([`last`]), before one that may not
/// reach [`pipeline`].
pub(crate) fn clear_last() {
    LAST.set((Outcome::None, 0));
}

/// Entries queued for the writer and not written yet.
pub(crate) fn queued() -> u64 {
    COUNTS.queue.load(Relaxed)
}

/// Waits until the writer's queue is empty, or `limit` has passed; whether
/// it is empty.
pub(crate) fn flush(limit: Duration) -> bool {
    let began = Instant::now();
    while COUNTS.queue.load(Relaxed) > 0 {
        if began.elapsed() >= limit {
            return false;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    true
}

/// Whether [`pipeline`] passed over the creation it was last asked for on
/// this thread ([`unless_on_disk`]): not a failure, and not to be tried
/// another way.
pub(crate) fn passed_over() -> bool {
    WARMING.get().1
}

/// If this thread is warming a non-compute pipeline (`unless_on_disk`) and its
/// blob is already on disk or queued for the writer, marks it passed over,
/// increments [`PASSED_OVER`], and returns `true`.
///
/// Lets [`super::host::HostPipeline::new`] bail out before calling
/// `ID3D12Device::CreateRootSignature` and building D3D12 PSO descriptors.
pub(crate) fn skip_if_on_disk(name: &str) -> bool {
    skip_if_on_disk_in(store(), name)
}

fn skip_if_on_disk_in(store: Option<&Store>, name: &str) -> bool {
    if naming_noted(name) {
        return true;
    }
    if WARMING.get().0 && store.is_some_and(|store| store.on_disk(name)) {
        WARMING.set((true, true));
        PASSED_OVER.fetch_add(1, Relaxed);
        return true;
    }
    false
}

thread_local! {
    /// The names [`naming`] collects on this thread, while it runs.
    static NAMES: std::cell::RefCell<Option<Vec<String>>> = const { std::cell::RefCell::new(None) };
}

/// The blob names `make` reaches on this thread (`HostPipeline::new`
/// computes a pipeline's names and stops there: nothing is created, read
/// or written), for `larp precompile --prune`.
pub(crate) fn naming<T>(make: impl FnOnce() -> T) -> (T, Vec<String>) {
    NAMES.with_borrow_mut(|n| *n = Some(Vec::new()));
    let made = make();
    let names = NAMES.with_borrow_mut(Option::take).unwrap_or_default();
    (made, names)
}

/// Inside [`naming`]: notes `name` and returns `true` (the creation then
/// stops). Outside it, `false`.
pub(crate) fn naming_noted(name: &str) -> bool {
    NAMES.with_borrow_mut(|n| n.as_mut().map(|n| n.push(name.to_owned())).is_some())
}

/// The folder this host's entries are in (`blobs-<vkd3d host>` under
/// Wine), if blobs are kept on disk.
pub(crate) fn entries_dir() -> Option<&'static Path> {
    store()?.entries.as_deref()
}

/// What [`read`] found for a pipeline.
enum Found {
    /// The host's blob.
    Blob(Arc<[u8]>),
    /// No entry.
    Absent,
    /// An entry that is short, of another tag or whose hash does not match.
    Damaged,
}

/// The entry named `name`: still in the writer's queue, or on disk.
fn read(store: &Store, name: &str) -> Found {
    if let Some(blob) = store.pending.lock().unwrap_or_else(|e| e.into_inner()).get(name) {
        return Found::Blob(blob.clone());
    }
    let Some(dir) = &store.entries else { return Found::Absent };
    let _zone = larp_tracy::zone!("pipeline blob: read");
    let began = Instant::now();
    let bytes = std::fs::read(path_of(dir, name));
    let found = match bytes {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Found::Absent,
        Err(_) => Found::Damaged,
        Ok(bytes) => {
            let whole = bytes.len() > HEADER
                && &bytes[..8] == TAG
                && u64::from_le_bytes(bytes[8..16].try_into().unwrap_or_default()) == (bytes.len() - HEADER) as u64
                && bytes[16..HEADER] == blake3::hash(&bytes[HEADER..]).as_bytes()[..16];
            if whole { Found::Blob(Arc::from(&bytes[HEADER..])) } else { Found::Damaged }
        }
    };
    COUNTS.read.add(began.elapsed());
    found
}

/// A time measured many times: how many, the total and the longest, in
/// microseconds.
struct Timed([AtomicU64; 3]);

impl Timed {
    const fn new() -> Timed {
        Timed([const { AtomicU64::new(0) }; 3])
    }

    fn add(&self, took: Duration) {
        let us = took.as_micros() as u64;
        self.0[0].fetch_add(1, Relaxed);
        self.0[1].fetch_add(us, Relaxed);
        self.0[2].fetch_max(us, Relaxed);
    }

    fn n(&self) -> u64 {
        self.0[0].load(Relaxed)
    }

    /// "<n> in <total> ms, longest <longest> ms".
    fn text(&self) -> String {
        let ms = |i: usize| self.0[i].load(Relaxed) as f64 / 1e3;
        format!("{} in {:.1} ms, longest {:.1} ms", self.n(), ms(1), ms(2))
    }
}

/// The kinds of pipeline [`pipeline`] is given.
const KINDS: [&str; 3] = ["compute", "graphics", "mesh"];

struct Counts {
    /// Pipelines whose entry was not on disk, was damaged, or was refused
    /// by the host (and created without it).
    absent: AtomicU64,
    damaged: AtomicU64,
    /// Entries written, and their bytes (header included); writes that
    /// failed; `GetCachedBlob` calls that failed.
    written: AtomicU64,
    written_bytes: AtomicU64,
    write_failed: AtomicU64,
    blob_failed: AtomicU64,
    /// Entries in the writer's queue now, and the most at once.
    queue: AtomicU64,
    queue_peak: AtomicU64,
    write: Timed,
    get_blob: Timed,
    read: Timed,
    /// Creation by kind ([`KINDS`]): with a blob (accepted), and without.
    with_blob: [Timed; 3],
    without: [Timed; 3],
    /// The bytes of the blobs pipelines were created with, by kind: what a
    /// pipeline kept alive holds on the host's side is about its blob.
    blob_bytes: [AtomicU64; 3],
}

static COUNTS: Counts = Counts {
    absent: AtomicU64::new(0),
    damaged: AtomicU64::new(0),
    written: AtomicU64::new(0),
    written_bytes: AtomicU64::new(0),
    write_failed: AtomicU64::new(0),
    blob_failed: AtomicU64::new(0),
    queue: AtomicU64::new(0),
    queue_peak: AtomicU64::new(0),
    write: Timed::new(),
    get_blob: Timed::new(),
    read: Timed::new(),
    with_blob: [const { Timed::new() }; 3],
    without: [const { Timed::new() }; 3],
    blob_bytes: [const { AtomicU64::new(0) }; 3],
};

/// Blobs the host refused at creation, by result code.
static REFUSED: Mutex<BTreeMap<i32, u64>> = Mutex::new(BTreeMap::new());

/// Pipelines not created because their entry was there ([`unless_on_disk`]).
pub(crate) static PASSED_OVER: AtomicU64 = AtomicU64::new(0);

/// The pipeline named `name`, of `kind`: by `create` with its cached blob
/// if there is one, else (or if the host refuses it) by `create(None)`,
/// its blob then queued for the writer. Returned at once in every case.
pub(crate) fn pipeline(
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    pipeline_in(store(), name, kind, create, cached_blob)
}

/// (local) Whether replacement compute programs with static samplers are made fresh at
/// each start and never created from a blob ([`pipeline_fresh`]). On NVIDIA, such blobs
/// brought back square shadows on the next start while a fresh build was right (larp #1554:
/// building only the compute pipelines with static samplers without their blob removed them;
/// #1607, #602: clean on the first compile, blocky from the second start on).
/// `LARP_FRESH_REPLACED=0` turns it off.
pub(crate) fn fresh_replaced() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_FRESH_REPLACED").map_or(true, |v| v.trim() != "0");
        tracing::info!(
            on,
            "pipeline blobs: replacement compute programs with static samplers are made fresh at each start,              not from their blobs (LARP_FRESH_REPLACED)"
        );
        on
    })
}

/// (local) Replacement compute pipelines made fresh ([`pipeline_fresh`]).
pub(crate) static FRESH: AtomicU64 = AtomicU64::new(0);

/// (local) The pipeline named `name` made without its blob, and none kept for it.
pub(crate) fn pipeline_fresh(
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    let n = FRESH.fetch_add(1, Relaxed) + 1;
    if n == 1 || n % 32 == 0 {
        tracing::info!(made = n, "pipeline blobs: replacement compute pipelines made fresh, not from blobs");
    }
    pipeline_in(None, name, kind, create, cached_blob)
}

thread_local! {
    /// See [`unpinned_now`].
    static UNPINNED_NOW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the pipeline this thread makes next has a static sampler state
/// with no pin at this start (`super::pins::all_pinned`): the driver gives
/// such a state a place by the order this run's workers meet it, which the
/// next start does not repeat, so the pipeline is compiled and no blob of it
/// is used or kept; from the next start on the state has its pin.
pub(crate) fn unpinned_now(on: bool) {
    UNPINNED_NOW.set(on);
}

fn pipeline_in<T>(
    store: Option<&Store>,
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<T>,
    cached_blob: impl FnOnce(&T) -> windows::core::Result<Arc<[u8]>>,
) -> windows::core::Result<T> {
    if kind != "compute" && skip_if_on_disk_in(store, name) {
        return Err(windows::core::Error::from(windows::Win32::Foundation::E_ABORT));
    }
    LAST.set((Outcome::None, 0));
    let kind = KINDS.iter().position(|&k| k == kind).unwrap_or(KINDS.len() - 1);
    let began = Instant::now();
    // (its blob left unused and as it is, and none kept)
    let unpinned = UNPINNED_NOW.get();
    let (found, replace) = match store.map_or(Found::Absent, |store| read(store, name)) {
        Found::Blob(_) if unpinned => {
            ("its blob unused: a static sampler state with no pin at this start".to_owned(), false)
        }
        Found::Blob(blob) => {
            let created = Instant::now();
            let made = {
                let _call = call("load", name);
                create(Some(&blob))
            };
            match made {
                Ok(pso) => {
                    let took = created.elapsed();
                    COUNTS.with_blob[kind].add(took);
                    LAST.set((Outcome::Loaded, blob.len() as u64));
                    if took >= STALE
                        && let Some(store) = store
                        && let Some(fresh) = host_blob(&pso, cached_blob)
                    {
                        REFRESHED.fetch_add(1, Relaxed);
                        LAST.set((Outcome::Rewritten, fresh.len() as u64));
                        keep(store, name, fresh, true);
                    }
                    COUNTS.blob_bytes[kind].fetch_add(blob.len() as u64, Relaxed);
                    LOADED.fetch_add(1, Relaxed);
                    crate::host::trail(|| {
                        format!(
                            "pipeline blobs: created {} from its blob in {:.1} ms",
                            label_now(),
                            began.elapsed().as_secs_f64() * 1e3
                        )
                    });
                    return Ok(pso);
                }
                Err(e) => {
                    let first = {
                        let mut refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
                        let first = refused.is_empty();
                        *refused.entry(e.code().0).or_default() += 1;
                        first
                    };
                    if first {
                        tracing::debug!(
                            error = %e,
                            "pipeline blobs: the host refused a cached blob (another driver, adapter or vkd3d-proton \
                             build, or a damaged blob), the pipeline is made without it and its entry replaced; the \
                             counts line has them by code"
                        );
                    }
                    (format!("its blob refused: {e}"), true)
                }
            }
        }
        Found::Absent => {
            COUNTS.absent.fetch_add(1, Relaxed);
            ("no blob".to_owned(), false)
        }
        Found::Damaged => {
            COUNTS.damaged.fetch_add(1, Relaxed);
            ("its blob damaged".to_owned(), true)
        }
    };
    let created = Instant::now();
    let pso = {
        let _call = call("make", name);
        create(None)?
    };
    COUNTS.without[kind].add(created.elapsed());
    MADE.fetch_add(1, Relaxed);
    crate::host::trail(|| {
        format!(
            "pipeline blobs: made {} in {:.1} ms ({found})",
            label_now(),
            began.elapsed().as_secs_f64() * 1e3
        )
    });
    LAST.set((Outcome::Compiled, 0));
    let Some(store) = store else { return Ok(pso) };
    if unpinned {
        return Ok(pso);
    }
    if let Some(blob) = host_blob(&pso, cached_blob) {
        LAST.set((Outcome::Compiled, blob.len() as u64));
        keep(store, name, blob, replace);
    }
    Ok(pso)
}

/// The host's blob of `pso` by `cached_blob`, counted; `None` (counted) if it gives none.
fn host_blob<T>(pso: &T, cached_blob: impl FnOnce(&T) -> windows::core::Result<Arc<[u8]>>) -> Option<Arc<[u8]>> {
    let asked = Instant::now();
    let getting = larp_tracy::zone!("pipeline blob: get from the host");
    let blob = cached_blob(pso);
    drop(getting);
    COUNTS.get_blob.add(asked.elapsed());
    match blob {
        Ok(blob) if !blob.is_empty() => Some(blob),
        Ok(_) => {
            COUNTS.blob_failed.fetch_add(1, Relaxed);
            None
        }
        Err(e) => {
            if COUNTS.blob_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, "pipeline blobs: the host gave none for a pipeline, it is compiled again by the next run");
            }
            None
        }
    }
}

fn cached_blob(pso: &ID3D12PipelineState) -> windows::core::Result<Arc<[u8]>> {
    // SAFETY: a live pipeline; the blob is copied out before it is released.
    let blob = unsafe { pso.GetCachedBlob()? };
    let size = unsafe { blob.GetBufferSize() };
    if size == 0 {
        return Ok(Arc::from([]));
    }
    // SAFETY: the nonempty blob owns these bytes until it is released.
    let bytes = unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), size) };
    Ok(Arc::from(bytes))
}

/// What the writer is given.
enum Job {
    /// An entry: written unless one is there already, or over it
    /// (`replace`: the one there was refused or damaged).
    Entry { dir: PathBuf, pending: Arc<Pending>, name: String, blob: Arc<[u8]>, replace: bool },
    /// The list of the title's creations, and the counts' line after it.
    Created,
}

/// Publishes the blob for this process and, when scoped, for later runs.
fn keep(store: &Store, name: &str, blob: Arc<[u8]>, replace: bool) {
    let mut pending = store.pending.lock().unwrap_or_else(|e| e.into_inner());
    pending.insert(name.to_owned(), blob.clone());
    let Some(dir) = &store.entries else { return };
    COUNTS.queue_peak.fetch_max(COUNTS.queue.fetch_add(1, Relaxed) + 1, Relaxed);
    if !send(Job::Entry {
        dir: dir.clone(),
        pending: store.pending.clone(),
        name: name.to_owned(),
        blob,
        replace,
    }) {
        pending.remove(name);
        COUNTS.queue.fetch_sub(1, Relaxed);
    }
}

/// The entries given to the writer and not written yet.
pub(crate) fn queued_writes() -> u64 {
    COUNTS.queue.load(Relaxed)
}

/// Removes a completed job's blob if a later job has not replaced it.
fn forget(pending: &Pending, name: &str, blob: &Arc<[u8]>) {
    let mut pending = pending.lock().unwrap_or_else(|e| e.into_inner());
    if pending.get(name).is_some_and(|entry| Arc::ptr_eq(entry, blob)) {
        pending.remove(name);
    }
    COUNTS.queue.fetch_sub(1, Relaxed);
}

/// Sends `job` to the writer, started on first use; whether it went.
fn send(job: Job) -> bool {
    static WRITER: OnceLock<Option<Mutex<Sender<Job>>>> = OnceLock::new();
    let writer = WRITER.get_or_init(|| {
        let (sender, jobs) = channel::<Job>();
        let spawned = std::thread::Builder::new().name("larp-pipeline-blobs".into()).spawn(move || {
            // Below the title's threads and ours that it waits for.
            // SAFETY: a plain call on our own thread.
            unsafe {
                use windows::Win32::System::Threading::*;
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            }
            for job in jobs {
                match job {
                    Job::Entry { dir, pending, name, blob, replace } => {
                        write(&dir, &name, &blob, replace);
                        forget(&pending, &name, &blob);
                    }
                    Job::Created => {
                        save_created();
                        say("a save of the list");
                    }
                }
            }
        });
        match spawned {
            Ok(_) => Some(Mutex::new(sender)),
            Err(e) => {
                tracing::warn!(error = %e, "pipeline blobs: no thread to write them, pipelines are not kept");
                None
            }
        }
    });
    writer
        .as_ref()
        .is_some_and(|sender| sender.lock().unwrap_or_else(|e| e.into_inner()).send(job).is_ok())
}

/// Writes the entry named `name` (the writer's thread): to a temporary
/// name beside it, renamed over it when whole.
fn write(dir: &Path, name: &str, blob: &[u8], replace: bool) {
    let _zone = larp_tracy::zone!("pipeline blob: write");
    let path = path_of(dir, name);
    if !replace && std::fs::metadata(&path).is_ok_and(|m| m.is_file() && m.len() > HEADER as u64) {
        return;
    }
    let began = Instant::now();
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let written = path
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| {
            use std::io::Write;
            let mut file = std::fs::File::create(&tmp)?;
            file.write_all(&header(blob))?;
            file.write_all(blob)
        })
        .and_then(|()| std::fs::rename(&tmp, &path));
    COUNTS.write.add(began.elapsed());
    match written {
        Ok(()) => {
            COUNTS.written.fetch_add(1, Relaxed);
            COUNTS.written_bytes.fetch_add((HEADER + blob.len()) as u64, Relaxed);
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            if COUNTS.write_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, path = %path.display(), "pipeline blobs: an entry was not written");
            }
        }
    }
}

/// Called once a second by the host's sweep: at most
/// every 20 s, when the title created pipelines the list lacks or
/// entries were written since the last time, the writer appends to the
/// list and says the counts.
pub(crate) fn save_soon() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static WRITTEN: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if now < LAST.load(Relaxed) + 20_000 {
        return;
    }
    let written = COUNTS.written.load(Relaxed);
    if !super::created::waiting() && WRITTEN.load(Relaxed) == written {
        return;
    }
    LAST.store(now, Relaxed);
    WRITTEN.store(written, Relaxed);
    send(Job::Created);
}

/// At the end (`end_title`): waits up to 2 s for the
/// writer's queue to be written, then says the counts.
pub(crate) fn end() {
    let began = Instant::now();
    while COUNTS.queue.load(Relaxed) > 0 && began.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(10));
    }
    say("the end");
}

/// The counts' line, said `at` a save of the list, the end, or the
/// diagnostics report.
fn say(at: &str) {
    let refused = {
        let refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
        let n: u64 = refused.values().sum();
        let codes: Vec<String> = refused.iter().map(|(code, n)| format!("{n} with {:#x}", *code as u32)).collect();
        if codes.is_empty() { "0".to_owned() } else { format!("{n} ({})", codes.join(", ")) }
    };
    let by_kind = |timed: &[Timed; 3]| {
        KINDS.iter().zip(timed).map(|(kind, t)| format!("{kind} {}", t.text())).collect::<Vec<_>>().join("; ")
    };
    let blob_mb = KINDS
        .iter()
        .zip(&COUNTS.blob_bytes)
        .map(|(kind, b)| format!("{kind} {:.0}", b.load(Relaxed) as f64 / 1e6))
        .collect::<Vec<_>>()
        .join("; ");
    let loaded: u64 = COUNTS.with_blob.iter().map(Timed::n).sum();
    let made: u64 = COUNTS.without.iter().map(Timed::n).sum();
    tracing::debug!(
        at,
        loaded_with_blob = loaded,
        made_without = made,
        no_entry = COUNTS.absent.load(Relaxed),
        damaged = COUNTS.damaged.load(Relaxed),
        refused = %refused,
        written = COUNTS.written.load(Relaxed),
        written_mb = format_args!("{:.1}", COUNTS.written_bytes.load(Relaxed) as f64 / 1e6),
        write_failed = COUNTS.write_failed.load(Relaxed),
        no_blob_from_host = COUNTS.blob_failed.load(Relaxed),
        queue_now = COUNTS.queue.load(Relaxed),
        queue_peak = COUNTS.queue_peak.load(Relaxed),
        writes = %COUNTS.write.text(),
        get_cached_blob = %COUNTS.get_blob.text(),
        reads = %COUNTS.read.text(),
        create_with_blob = %by_kind(&COUNTS.with_blob),
        create_without = %by_kind(&COUNTS.without),
        blob_mb = %blob_mb,
        "pipeline blobs since the start: pipelines created with their blob and made without one (no entry \
         on disk, a damaged entry, or a blob the host refused, by result code), entries written by the writer \
         thread and their MB, its queue now and at most, and the times: writes, GetCachedBlob, reads, creation \
         with a blob and without by kind, and the MB of the blobs created with by kind"
    );
}

/// The diagnostics report's line (`copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    say("the diagnostics report");
}

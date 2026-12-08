//! (local fps work) `LARP_TIMELINE=<path>`: a short event trace of the
//! title's frame chain, written as CSV once: `t_us,tid,kind,a,b`.
//! Recording starts `LARP_TIMELINE_AT` seconds (default 150) after the
//! world's first tick ([`tick_begin`]) and lasts `LARP_TIMELINE_FOR`
//! seconds (default 8). Nothing is recorded or costs more than one relaxed
//! load otherwise.
//!
//! Kinds (a, b):
//! - `tick0`/`tick1` the in-game tick (update thread) begins/ends
//! - `post` the render thread posts a frame token (token)
//! - `built` the update thread's frame-heap flip
//! - `exec0`/`exec1` a title ExecuteCommandLists (queue kind, lists)
//! - `sig` a title queue Signal (fence low bits, value)
//! - `pres0`/`pres1` the title's present
//! - `send` a host ExecuteCommandLists (host queue, fence value behind it)
//! - `land` a flight landed on the CPU (host queue, fence value)
//! - `fset` a title fence set at a landing (fence low bits, value)
//! - `sl0`/`sl1` a title Sleep (title RVA of the return, ms)
//! - `rec0`/`rec1` a burst of draws/dispatches recorded on a thread (draws in it)
//! - `gpu0`/`gpu1` card times around a host submission's lists (host queue, fence value)
//! - `ogpu0`/`ogpu1` card times around a send of the layer's own lists (host queue, site:
//!   `Host::own_exec` callers in host.rs; read 150 ms late, so the window's last ones are missing)

use std::cell::Cell;
use std::io::Write;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// 0: off or not yet; 1: armed (waiting for the window); 2: recording; 3: done.
static STATE: AtomicU8 = AtomicU8::new(0);
static FROM_NS: AtomicU64 = AtomicU64::new(u64::MAX);
static UNTIL_NS: AtomicU64 = AtomicU64::new(0);

struct Ev {
    t: u64,
    tid: u32,
    /// The processor the thread ran on when it noted the event (u16::MAX: none, the card's).
    cpu: u16,
    kind: &'static str,
    a: u64,
    b: u64,
}

static EVENTS: Mutex<Vec<Ev>> = Mutex::new(Vec::new());

fn epoch() -> &'static Instant {
    static E: OnceLock<Instant> = OnceLock::new();
    E.get_or_init(Instant::now)
}

fn now_ns() -> u64 {
    epoch().elapsed().as_nanos() as u64
}

fn config() -> Option<&'static (String, f64, f64)> {
    static C: OnceLock<Option<(String, f64, f64)>> = OnceLock::new();
    C.get_or_init(|| {
        let path = std::env::var("LARP_TIMELINE").ok().filter(|p| !p.is_empty())?;
        let at = std::env::var("LARP_TIMELINE_AT").ok().and_then(|v| v.parse().ok()).unwrap_or(150.0);
        let dur = std::env::var("LARP_TIMELINE_FOR").ok().and_then(|v| v.parse().ok()).unwrap_or(8.0);
        Some((path, at, dur))
    })
    .as_ref()
}

/// The world's tick: arms the window at its first call.
fn arm() {
    if STATE.load(Relaxed) != 0 {
        return;
    }
    let Some((_, at, dur)) = config() else {
        STATE.store(3, Relaxed);
        return;
    };
    let from = now_ns() + (at * 1e9) as u64;
    FROM_NS.store(from, Relaxed);
    UNTIL_NS.store(from + (dur * 1e9) as u64, Relaxed);
    STATE.store(1, Relaxed);
    EVENTS.lock().unwrap_or_else(|e| e.into_inner()).reserve(1 << 20);
}

#[inline]
fn on() -> bool {
    let s = STATE.load(Relaxed);
    if s == 1 || s == 2 {
        let t = now_ns();
        if t < FROM_NS.load(Relaxed) {
            return false;
        }
        if t >= UNTIL_NS.load(Relaxed) {
            if STATE.swap(3, Relaxed) == 2 {
                dump();
            }
            return false;
        }
        STATE.store(2, Relaxed);
        return true;
    }
    false
}

fn cpu() -> u16 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentProcessorNumber() as u16 }
}

fn tid() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// Records `kind` now on this thread.
#[inline]
pub fn ev(kind: &'static str, a: u64, b: u64) {
    if STATE.load(Relaxed) == 0 || STATE.load(Relaxed) == 3 {
        return;
    }
    if !on() {
        return;
    }
    let e = Ev { t: now_ns(), tid: tid(), cpu: cpu(), kind, a, b };
    EVENTS.lock().unwrap_or_else(|e| e.into_inner()).push(e);
}

/// The world's tick began (update thread).
pub fn tick_begin() {
    arm();
    ev("tick0", 0, 0);
}

thread_local! {
    /// This thread's burst of recorded draws: (first ns, last ns, count).
    static BURST: Cell<(u64, u64, u64)> = const { Cell::new((0, 0, 0)) };
}

/// A draw or dispatch was recorded on this thread.
#[inline]
pub fn draw() {
    let s = STATE.load(Relaxed);
    if s != 1 && s != 2 {
        return;
    }
    if !on() {
        return;
    }
    let t = now_ns();
    BURST.with(|b| {
        let (first, last, n) = b.get();
        if n > 0 && t.saturating_sub(last) < 200_000 {
            b.set((first, t, n + 1));
            return;
        }
        if n > 0 {
            let mut v = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
            let id = tid();
            let c = cpu();
            v.push(Ev { t: first, tid: id, cpu: c, kind: "rec0", a: n, b: 0 });
            v.push(Ev { t: last, tid: id, cpu: c, kind: "rec1", a: n, b: 0 });
        }
        b.set((t, t, 1));
    });
}

fn dump() {
    let Some((path, _, _)) = config() else { return };
    let events = std::mem::take(&mut *EVENTS.lock().unwrap_or_else(|e| e.into_inner()));
    let from = FROM_NS.load(Relaxed);
    let mut sorted = events;
    sorted.sort_by_key(|e| e.t);
    let Ok(f) = std::fs::File::create(path) else {
        tracing::warn!(path, "timeline: could not write");
        return;
    };
    let mut w = std::io::BufWriter::new(f);
    let _ = writeln!(w, "t_us,tid,kind,a,b,cpu");
    for e in &sorted {
        let _ = writeln!(w, "{:.1},{},{},{},{},{}", (e.t as f64 - from as f64) / 1000.0, e.tid, e.kind, e.a, e.b, e.cpu);
    }
    let _ = w.flush();
    tracing::info!(path, events = sorted.len(), "timeline: written (LARP_TIMELINE)");
}

// ---- GPU stamps: one timestamp before and after each host submission's lists, while recording.

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

const SLOTS: u32 = 1024;

struct QueueStamps {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    data: *const u64,
    begin: Vec<ID3D12CommandList>,
    end: Vec<ID3D12CommandList>,
    next: u32,
    /// (gpu ticks, qpc) at calibration; gpu ticks per second.
    calib: (u64, u64, u64),
    _alloc: ID3D12CommandAllocator,
}

// SAFETY: the pointer is into a mapped readback buffer the struct holds.
unsafe impl Send for QueueStamps {}

static STAMPS: Mutex<[Option<QueueStamps>; 3]> = Mutex::new([None, None, None]);
/// Slots sent and not read: (queue, slot, fence value).
static PENDING: Mutex<Vec<(usize, u32, u64)>> = Mutex::new(Vec::new());

fn qpc() -> (u64, u64) {
    let (mut c, mut f) = (0i64, 0i64);
    // SAFETY: plain queries.
    unsafe {
        windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut c);
        windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut f);
    }
    (c as u64, f as u64)
}

/// The QPC value at the epoch ([`epoch`]), taken together.
fn qpc_epoch() -> u64 {
    static Q: OnceLock<u64> = OnceLock::new();
    *Q.get_or_init(|| {
        let _ = epoch();
        let ns = now_ns();
        let (c, f) = qpc();
        c.saturating_sub(ns * f / 1_000_000_000)
    })
}

fn make(device: &ID3D12Device, queue: &ID3D12CommandQueue, ty: D3D12_COMMAND_LIST_TYPE) -> Option<QueueStamps> {
    let heap_type = if ty == D3D12_COMMAND_LIST_TYPE_COPY { D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP } else { D3D12_QUERY_HEAP_TYPE_TIMESTAMP };
    // SAFETY: plain object creation and recording on our own objects.
    unsafe {
        let mut heap: Option<ID3D12QueryHeap> = None;
        device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: heap_type, Count: SLOTS * 2, NodeMask: 0 },
                &mut heap,
            )
            .ok()?;
        let heap = heap?;
        let mut back: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(SLOTS) * 16,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut back,
            )
            .ok()?;
        let back = back?;
        let mut data = std::ptr::null_mut();
        back.Map(0, None, Some(&mut data)).ok()?;
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(ty).ok()?;
        let mut begin = Vec::with_capacity(SLOTS as usize);
        let mut end = Vec::with_capacity(SLOTS as usize);
        for slot in 0..SLOTS {
            let a: ID3D12GraphicsCommandList = device.CreateCommandList(0, ty, &alloc, None).ok()?;
            a.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, slot * 2);
            a.Close().ok()?;
            let b: ID3D12GraphicsCommandList = device.CreateCommandList(0, ty, &alloc, None).ok()?;
            b.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, slot * 2 + 1);
            b.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, slot * 2, 2, &back, u64::from(slot) * 16);
            b.Close().ok()?;
            begin.push(a.cast().ok()?);
            end.push(b.cast().ok()?);
        }
        let freq = queue.GetTimestampFrequency().ok()?;
        let (mut g, mut c) = (0u64, 0u64);
        queue.GetClockCalibration(&mut g, &mut c).ok()?;
        Some(QueueStamps { heap, back, data: data.cast(), begin, end, next: 0, calib: (g, c, freq), _alloc: alloc })
    }
}

/// While recording: sends `lists` to `queue` between a timestamp before and one after
/// (the host's ExecuteCommandLists), and notes the slot with the fence value `fence_next`
/// (the value the signal behind it will take). Returns false if it did not send (caller sends).
pub(crate) fn send_stamped(
    device: &ID3D12Device,
    queues: &[ID3D12CommandQueue],
    queue: usize,
    ty: D3D12_COMMAND_LIST_TYPE,
    lists: &[Option<ID3D12CommandList>],
    fence_next: u64,
) -> bool {
    send_stamped_on(device, &queues[queue], queue, ty, lists, fence_next)
}

/// [`send_stamped`] for any queue object; `queue` 2 is the copy queue.
pub(crate) fn send_stamped_on(
    device: &ID3D12Device,
    on: &ID3D12CommandQueue,
    queue: usize,
    ty: D3D12_COMMAND_LIST_TYPE,
    lists: &[Option<ID3D12CommandList>],
    fence_next: u64,
) -> bool {
    if STATE.load(Relaxed) != 2 || lists.is_empty() {
        return false;
    }
    let mut stamps = STAMPS.lock().unwrap_or_else(|e| e.into_inner());
    if stamps[queue].is_none() {
        stamps[queue] = make(device, on, ty);
        if stamps[queue].is_none() {
            return false;
        }
    }
    let Some(s) = stamps[queue].as_mut() else { return false };
    let slot = s.next % SLOTS;
    s.next += 1;
    let mut all: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(lists.len() + 2);
    all.push(Some(s.begin[slot as usize].clone()));
    all.extend(lists.iter().cloned());
    all.push(Some(s.end[slot as usize].clone()));
    // SAFETY: closed lists and our queue; a slot's lists run again only 1024 sends later.
    unsafe { on.ExecuteCommandLists(&all) };
    drop(stamps);
    PENDING.lock().unwrap_or_else(|e| e.into_inner()).push((queue, slot, fence_next));
    true
}

/// The layer's own sends stamped and not read: (queue, slot, site, sent at ns). Read
/// ([`landed`]) once they are old enough that the card has surely run them.
static OWN_PENDING: Mutex<Vec<(usize, u32, u32, u64)>> = Mutex::new(Vec::new());

/// While recording: the layer's own `lists` to `on` (host queue `queue`) between two
/// timestamps, read later as events `ogpu0`/`ogpu1` (queue, `site`). False: not sent.
pub(crate) fn exec_own(
    device: &ID3D12Device,
    on: &ID3D12CommandQueue,
    queue: usize,
    ty: D3D12_COMMAND_LIST_TYPE,
    lists: &[Option<ID3D12CommandList>],
    site: u32,
) -> bool {
    if STATE.load(Relaxed) != 2 || lists.is_empty() {
        return false;
    }
    let mut stamps = STAMPS.lock().unwrap_or_else(|e| e.into_inner());
    if stamps[queue].is_none() {
        stamps[queue] = make(device, on, ty);
        if stamps[queue].is_none() {
            return false;
        }
    }
    let Some(s) = stamps[queue].as_mut() else { return false };
    let slot = s.next % SLOTS;
    s.next += 1;
    let mut all: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(lists.len() + 2);
    all.push(Some(s.begin[slot as usize].clone()));
    all.extend(lists.iter().cloned());
    all.push(Some(s.end[slot as usize].clone()));
    // SAFETY: closed lists and our queue; a slot's lists run again only 1024 sends later.
    unsafe { on.ExecuteCommandLists(&all) };
    drop(stamps);
    OWN_PENDING.lock().unwrap_or_else(|e| e.into_inner()).push((queue, slot, site, now_ns()));
    true
}

/// Host queue `queue`'s fence reached `value`: the slots sent behind it are read as events
/// `gpu0`/`gpu1` (queue, fence value) at the card's times.
pub(crate) fn landed(queue: usize, value: u64) {
    let s = STATE.load(Relaxed);
    if s != 2 && s != 3 {
        return;
    }
    let ready: Vec<(usize, u32, u64)> = {
        let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let (r, keep): (Vec<_>, Vec<_>) = p.drain(..).partition(|&(q, _, v)| q == queue && v <= value);
        *p = keep;
        r
    };
    let own: Vec<(usize, u32, u32, u64)> = {
        let old = now_ns().saturating_sub(150_000_000);
        let mut p = OWN_PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let (r, keep): (Vec<_>, Vec<_>) = p.drain(..).partition(|&(q, _, _, at)| q == queue && at < old);
        *p = keep;
        r
    };
    if ready.is_empty() && own.is_empty() {
        return;
    }
    let stamps = STAMPS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(st) = stamps[queue].as_ref() else { return };
    let (_, f) = qpc();
    let q0 = qpc_epoch();
    let (g0, c0, freq) = st.calib;
    let to_ns = |g: u64| -> u64 {
        let dg = g as i128 - g0 as i128;
        let qpc = c0 as i128 + dg * f as i128 / freq as i128;
        ((qpc - q0 as i128).max(0) * 1_000_000_000 / f as i128) as u64
    };
    let mut v = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    for (q, slot, fence) in ready {
        // SAFETY: the slot's two values were resolved before the fence value.
        let (a, b) = unsafe { (st.data.add(slot as usize * 2).read_volatile(), st.data.add(slot as usize * 2 + 1).read_volatile()) };
        v.push(Ev { t: to_ns(a), tid: 0, cpu: u16::MAX, kind: "gpu0", a: q as u64, b: fence });
        v.push(Ev { t: to_ns(b), tid: 0, cpu: u16::MAX, kind: "gpu1", a: q as u64, b: fence });
    }
    for (q, slot, site, _) in own {
        // SAFETY: as above; sent 150 ms ago or more, run since.
        let (a, b) = unsafe { (st.data.add(slot as usize * 2).read_volatile(), st.data.add(slot as usize * 2 + 1).read_volatile()) };
        v.push(Ev { t: to_ns(a), tid: 0, cpu: u16::MAX, kind: "ogpu0", a: q as u64, b: u64::from(site) });
        v.push(Ev { t: to_ns(b), tid: 0, cpu: u16::MAX, kind: "ogpu1", a: q as u64, b: u64::from(site) });
    }
}

/// The copy queue's fence reached `value`: its stamped sends up to it are read (as queue 2).
pub(crate) fn copies_landed(value: u64) {
    landed(2, value);
}

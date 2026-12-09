//! The mouse on the title's world map (build 1.0.2.1; RVAs from the
//! preferred base `0x140000000`), with mouse and keyboard on (not
//! `LARP_CONTROLS=pad`; `LARP_MAP_MOUSE=0` turns this part off).
//!
//! Ported from Darner (`crates/darner-hle/src/mousehook.rs` and
//! `modules/gameinput.rs`, GPL-3.0, TrustNo1's Darner,
//! release v2026.12.04.01): the map hooks and the map's share of its UI mouse
//! state.
//!
//! While the map is open the mouse is let go (`gameinput::mouse` stops
//! reading it as the pad and takes it back when the map closes; the Windows
//! cursor stays hidden and inside the window, `LARP_MAP_CURSOR=1` shows it
//! as well) and:
//! - the map's own cursor follows the Windows cursor;
//! - a left click (no drag) presses A: a waypoint where the cursor is, or
//!   the blip under it;
//! - left or middle drag pans the map 1:1 under the cursor
//!   (`LARP_MAP_DRAG_SENS`, default 2.5; `LARP_MAP_DRAG_INVERT=1`);
//! - the wheel zooms around the cursor (`LARP_MAP_WHEEL_INVERT=1` turns
//!   it around); in an interior, wheel down leaves the interior view;
//! - a middle click presses X, a right click B (back), the side buttons LB
//!   and RB.
//!
//! Hooks: `MapInputHandler` update / bind / unbind / destructor (which
//! handler is live), the call that fetches the handler's `MapCam` (where the
//! cursor, drag and zoom are applied, on the title's own map thread), and
//! the call that centres the map's cursor (kept where the mouse is). Every
//! hook and helper waits for its prologue to match that build's bytes.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard};
use std::time::Instant;

use larp_loader::callhook::{self, Regs};
use windows_sys::Win32::Foundation::{HWND, RECT};
use windows_sys::Win32::UI::WindowsAndMessaging as wm;

/// What the map's clicks press on the pad in one poll (`gameinput::mouse` turns it into pad bits).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MapPad {
    pub a: bool,
    pub b: bool,
    pub x: bool,
    pub left_shoulder: bool,
    pub right_shoulder: bool,
    pub left_trigger: bool,
    pub right_trigger: bool,
}

const PREFERRED: usize = 0x1_4000_0000;

const MAP_MGR: usize = 0x074f_c260;
const MAP_INPUT_HANDLER_VTABLE: usize = 0x061b_ae50;
const MAP_UPDATE_ENTRY: usize = 0x0232_2ea0;
const MAP_UPDATE_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];
const MAP_BIND_INPUT: usize = 0x0232_3df0;
const MAP_BIND_PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40];
const MAP_UNBIND_INPUT: usize = 0x0232_2a20;
const MAP_UNBIND_PROLOGUE: [u8; 5] = [0x56, 0x48, 0x83, 0xec, 0x20];
const MAP_UNBIND_CHECK: [u8; 10] = [0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x83, 0x79, 0x48, 0x00];
const MAP_DTOR_ENTRY: usize = 0x0232_2dc0;
const MAP_DTOR_PROLOGUE: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x28];
const MAP_GET_CAM_SITE: usize = 0x0232_2ec3;
const MAP_GET_CAM_TARGET: usize = 0x0232_4020;
const MAP_CENTER_CURSOR_SITE: usize = 0x0232_3392;
const MAP_ADD_TARGET_DELTA: usize = 0x022d_aac0;
const MAP_ADD_TARGET_DELTA_PROLOGUE: [u8; 5] = [0x56, 0x48, 0x83, 0xec, 0x60];
const MAP_ZOOM_STEP_PIVOT: usize = 0x022d_af20;
const MAP_ZOOM_STEP_PIVOT_PROLOGUE: [u8; 12] = [0x48, 0x83, 0xec, 0x28, 0x48, 0x83, 0xb9, 0xc0, 0x01, 0x00, 0x00, 0x00];
const MAP_SCREEN_NORM_TO_WORLD: usize = 0x022d_a8c0;
const MAP_SCREEN_NORM_TO_WORLD_PROLOGUE: [u8; 8] = [0x56, 0x48, 0x83, 0xec, 0x30, 0x48, 0x89, 0xce];
const MAP_SET_INTERIOR_MODE: usize = 0x022d_a980;
const MAP_SET_INTERIOR_MODE_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48];
const MAP_ON_DRAG_POST: usize = 0x022c_9be0;
const MAP_ON_DRAG_POST_PROLOGUE: [u8; 8] = [0x56, 0x48, 0x83, 0xec, 0x40, 0xc4, 0xe2, 0x79];
const MAP_SET_CURSOR_NORM: usize = 0x0232_46d0;
const MAP_SET_CURSOR_NORM_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x50, 0xc5];
const MAP_INIT_CURSOR: usize = 0x0232_4060;
const MAP_INIT_CURSOR_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x48, 0x48, 0x89];
const MAP_SET_CURSOR_ACTIVE: usize = 0x0232_40c0;
const MAP_SET_CURSOR_ACTIVE_PROLOGUE: [u8; 8] = [0x48, 0x81, 0xc1, 0x59, 0x01, 0x00, 0x00, 0x45];
const MAP_MARK_PANNED: usize = 0x0232_4120;
const MAP_MARK_PANNED_PROLOGUE: [u8; 8] = [0x38, 0x91, 0x5b, 0x01, 0x00, 0x00, 0x75, 0x01];
const MAP_MGR_RESET_IDLE: usize = 0x022d_dfc0;
const MAP_MGR_RESET_IDLE_PROLOGUE: [u8; 8] = [0xc7, 0x81, 0xb8, 0x04, 0x00, 0x00, 0x00, 0x00];
/// The map counts as open while its handler updated this recently.
const MAP_UPDATE_STALE_US: u64 = 250_000;

const DEFAULT_MAP_DRAG_SENS: f32 = 2.5;
const MIN_MAP_DRAG_SENS: f32 = 0.05;
const MAX_MAP_DRAG_SENS: f32 = 50.0;
/// A press moves this far (squared, client pixels) before it is a drag.
const MAP_DRAG_THRESHOLD_SQ: i32 = 16;
/// A pulsed button is held at least this long and for this many polls of the pad.
const PULSE_MIN_US: u64 = 60_000;
const PULSE_MIN_POLLS: u32 = 2;
const PULSE_MAX_US: u64 = 150_000;

fn var_is(name: &str, value: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == value)
}

static ON: LazyLock<bool> =
    LazyLock::new(|| crate::modules::gameinput::mouse::mnk_enabled() && !var_is("LARP_MAP_MOUSE", "0"));
static SHOW_WINDOWS_CURSOR: LazyLock<bool> = LazyLock::new(|| var_is("LARP_MAP_CURSOR", "1"));
static WHEEL_INVERT: LazyLock<bool> = LazyLock::new(|| var_is("LARP_MAP_WHEEL_INVERT", "1"));
static DRAG_INVERT: LazyLock<bool> = LazyLock::new(|| var_is("LARP_MAP_DRAG_INVERT", "1"));
static DRAG_SENS: LazyLock<f32> = LazyLock::new(|| {
    std::env::var("LARP_MAP_DRAG_SENS")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(DEFAULT_MAP_DRAG_SENS)
        .clamp(MIN_MAP_DRAG_SENS, MAX_MAP_DRAG_SENS)
});

/// The image, once the map hooks are in (0: not hooked).
static BASE: AtomicUsize = AtomicUsize::new(0);
static MAP_CAM_AFTER: AtomicUsize = AtomicUsize::new(0);
static LIVE_MAP_HANDLER: AtomicUsize = AtomicUsize::new(0);
static LIVE_MAP_CAM: AtomicUsize = AtomicUsize::new(0);
static LAST_MAP_UPDATE_US: AtomicU64 = AtomicU64::new(0);
static ZOOM_OK: AtomicBool = AtomicBool::new(false);
static HELPERS_OK: AtomicBool = AtomicBool::new(false);
static RAYCAST_OK: AtomicBool = AtomicBool::new(false);
static LOGGED_ACTIVE: AtomicBool = AtomicBool::new(false);
static LOGGED_DRAG: AtomicBool = AtomicBool::new(false);
static LOGGED_ZOOM: AtomicBool = AtomicBool::new(false);

/// The Windows cursor over the window, as a share of its client area.
static CURSOR_NX: AtomicU32 = AtomicU32::new(0x3f00_0000);
static CURSOR_NY: AtomicU32 = AtomicU32::new(0x3f00_0000);
/// The mouse has moved on the open map: the map's cursor follows it.
static CURSOR_ACTIVE: AtomicBool = AtomicBool::new(false);
/// The last client position a mouse move reported (`u64::MAX`: none yet).
static LAST_MOVE_AT: AtomicU64 = AtomicU64::new(u64::MAX);
static WHEEL_DELTA: AtomicI32 = AtomicI32::new(0);
static DRAG_STEP: Mutex<Option<DragStep>> = Mutex::new(None);
static UI: Mutex<Ui> = Mutex::new(Ui::new());

thread_local! {
    /// Calls of the `MapCam` getter under way on this thread: their real return.
    static MAP_CAM_CALLS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn now_us() -> u64 {
    static START: LazyLock<Instant> = LazyLock::new(Instant::now);
    START.elapsed().as_micros() as u64
}

fn ptr_ok(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 3) == 0
}

/// The map camera's screen size (`MapCam::ScreenSize`, which the map's
/// cursor turns its normalised position into pixels with, and blips' pixels
/// back): the title answers with its interface size. The map renderer under
/// the camera (`[MapCam + 0x1c0]`) picks, projects and unprojects in its own
/// viewport's pixels (`+0x19a44`, two floats). Without the virtual HUD the two
/// are the same; with it the interface size is the virtual stage (10861x3055
/// for 5120x1440, screen edges, 50%), so every pick, the waypoint and the
/// snap to a blip landed at stage pixels in a viewport a fraction that size.
const MAP_SCREEN_SIZE: usize = 0x022d_a840;
const MAP_SCREEN_SIZE_PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30];
const MAP_CAM_RENDERER: u64 = 0x1c0;
const MAP_RENDERER_VIEWPORT: u64 = 0x19a44;

static SCREEN_SIZE_AFTER: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// The getter's return address, output and camera, per thread.
    static SCREEN_SIZE_CALLS: RefCell<Vec<(u64, u64, u64)>> = const { RefCell::new(Vec::new()) };
}

/// The size the map's cursor should use: the renderer's viewport when it has
/// a usable one, else the interface size the title gave.
fn map_cursor_size(interface: [f32; 2], viewport: [f32; 2]) -> [f32; 2] {
    let usable = |v: f32| v.is_finite() && (1.0..=16384.0).contains(&v);
    if usable(viewport[0]) && usable(viewport[1]) { viewport } else { interface }
}

unsafe extern "C" fn map_screen_size_before(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved volatile registers and return slot.
    let regs = unsafe { &mut *regs };
    let after = SCREEN_SIZE_AFTER.load(Ordering::Relaxed);
    if after == 0 || !ptr_ok(regs.rdx) {
        return;
    }
    SCREEN_SIZE_CALLS.with(|c| c.borrow_mut().push((regs.ret, regs.rdx, regs.rcx)));
    regs.ret = after as u64;
}

unsafe extern "C" fn map_screen_size_returned(_rax: u64, slot: *mut u64) {
    let Some((ret, out, cam)) = SCREEN_SIZE_CALLS.with(|c| c.borrow_mut().pop()) else {
        std::process::abort();
    };
    // SAFETY: the after stub's return-address slot.
    unsafe { *slot = ret };
    if !ptr_ok(cam) || (cam & 0x0f) != 0 {
        return;
    }
    // SAFETY: `out` is the caller's `[f32; 2]` (pointer-checked at entry); the
    // camera is the title's live `MapCam`, its renderer pointer checked first.
    unsafe {
        let renderer = ((cam + MAP_CAM_RENDERER) as *const u64).read_unaligned();
        if !ptr_ok(renderer) {
            return;
        }
        let at = (renderer + MAP_RENDERER_VIEWPORT) as *const f32;
        let viewport = [at.read_unaligned(), at.add(1).read_unaligned()];
        let out = out as *mut [f32; 2];
        let interface = out.read_unaligned();
        let size = map_cursor_size(interface, viewport);
        out.write_unaligned(size);
        CURSOR_STAGE.store(pack(interface), Ordering::Relaxed);
        CURSOR_VIEW.store(pack(size), Ordering::Relaxed);
    }
}

// The cursor's circle is the interface's: it is drawn where the cursor's
// stored point (`MapInputHandler + 0x140`, a bound property) lies in the
// authored 3840x2160 interface, which the title fits whole and centred into
// its interface size (the virtual stage). On stock the two are the same
// pixels; with the virtual HUD (5120x1440, edges, 50%: a 10861x3055 stage,
// the authored frame 1.414x and 2715 in) the centred cursor's 5430x1527 was
// drawn at 4900x1018 of 5120x1440. So the stored point is kept in authored
// units (what the circle reads) and turned back into the renderer's pixels
// at each place the map hands it to its renderer: the hover and select
// picks, the waypoint's unprojection, the renderer's own cursor, the region
// test and the zoom pivot's norm.

/// The interface size and the renderer viewport the getter last saw (f32 pairs; 0: none).
static CURSOR_STAGE: AtomicU64 = AtomicU64::new(0);
static CURSOR_VIEW: AtomicU64 = AtomicU64::new(0);
/// Every site below is in: only then is anything converted.
static CIRCLE_ON: AtomicBool = AtomicBool::new(false);

fn pack(v: [f32; 2]) -> u64 {
    u64::from(v[0].to_bits()) | u64::from(v[1].to_bits()) << 32
}

fn unpack(v: u64) -> [f32; 2] {
    [f32::from_bits(v as u32), f32::from_bits((v >> 32) as u32)]
}

fn cursor_spaces() -> Option<([f32; 2], [f32; 2])> {
    if !CIRCLE_ON.load(Ordering::Acquire) {
        return None;
    }
    let (stage, view) = (CURSOR_STAGE.load(Ordering::Relaxed), CURSOR_VIEW.load(Ordering::Relaxed));
    let (stage, view) = (unpack(stage), unpack(view));
    let ok = |v: [f32; 2]| v.iter().all(|x| x.is_finite() && *x >= 1.0);
    (ok(stage) && ok(view)).then_some((stage, view))
}

/// The authored 3840x2160 frame fitted whole and centred into the stage: its scale and offset.
fn authored_fit(stage: [f32; 2]) -> (f32, [f32; 2]) {
    let scale = (stage[0] / 3840.0).min(stage[1] / 2160.0);
    (scale, [(stage[0] - 3840.0 * scale) * 0.5, (stage[1] - 2160.0 * scale) * 0.5])
}

/// Renderer pixels to the authored units the cursor's circle is drawn in.
fn renderer_to_authored(px: [f32; 2], stage: [f32; 2], view: [f32; 2]) -> [f32; 2] {
    let (scale, offset) = authored_fit(stage);
    [0, 1].map(|i| (px[i] * stage[i] / view[i] - offset[i]) / scale)
}

/// The authored units back to renderer pixels.
fn authored_to_renderer(at: [f32; 2], stage: [f32; 2], view: [f32; 2]) -> [f32; 2] {
    let (scale, offset) = authored_fit(stage);
    [0, 1].map(|i| (at[i] * scale + offset[i]) * view[i] / stage[i])
}

/// # Safety
/// `at` is null or the title's `[f32; 2]` (a stack copy at every hooked site).
unsafe fn point_to_renderer(at: u64) {
    let Some((stage, view)) = cursor_spaces() else { return };
    if !ptr_ok(at) {
        return;
    }
    let point = at as *mut [f32; 2];
    // SAFETY: the caller's promise.
    unsafe { point.write_unaligned(authored_to_renderer(point.read_unaligned(), stage, view)) };
}

/// A call given the stored point's stack copy in `rdx`.
unsafe extern "C" fn cursor_point_rdx(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved registers; each site's rdx is a stack copy.
    unsafe { point_to_renderer((*regs).rdx) };
}

/// The hover pick, given its stack copy in `r8`.
unsafe extern "C" fn cursor_point_r8(regs: *mut Regs) {
    // SAFETY: as above, r8.
    unsafe { point_to_renderer((*regs).r8) };
}

static TO_AUTHORED_AFTER: AtomicUsize = AtomicUsize::new(0);
static NORM_AFTER: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// Return address and output of the norm-to-pixels call that stores the cursor.
    static TO_AUTHORED_CALLS: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
    /// Return address and output of the cursor's norm getter.
    static NORM_CALLS: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
}

fn take_return(stack: &'static std::thread::LocalKey<RefCell<Vec<(u64, u64)>>>, regs: &mut Regs, after: usize) {
    if after == 0 || !ptr_ok(regs.rdx) {
        return;
    }
    stack.with(|c| c.borrow_mut().push((regs.ret, regs.rdx)));
    regs.ret = after as u64;
}

unsafe extern "C" fn to_authored_before(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved registers.
    take_return(&TO_AUTHORED_CALLS, unsafe { &mut *regs }, TO_AUTHORED_AFTER.load(Ordering::Relaxed));
}

unsafe extern "C" fn to_authored_returned(_rax: u64, slot: *mut u64) {
    let Some((ret, out)) = TO_AUTHORED_CALLS.with(|c| c.borrow_mut().pop()) else {
        std::process::abort();
    };
    // SAFETY: the after stub's slot; `out` the caller's `[f32; 2]`, checked at entry.
    unsafe {
        *slot = ret;
        if let Some((stage, view)) = cursor_spaces() {
            let out = out as *mut [f32; 2];
            out.write_unaligned(renderer_to_authored(out.read_unaligned(), stage, view));
        }
    }
}

unsafe extern "C" fn norm_before(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved registers.
    take_return(&NORM_CALLS, unsafe { &mut *regs }, NORM_AFTER.load(Ordering::Relaxed));
}

unsafe extern "C" fn norm_returned(_rax: u64, slot: *mut u64) {
    let Some((ret, out)) = NORM_CALLS.with(|c| c.borrow_mut().pop()) else {
        std::process::abort();
    };
    // SAFETY: as above. The getter gave the stored point over the renderer size.
    unsafe {
        *slot = ret;
        if let Some((stage, view)) = cursor_spaces() {
            let out = out as *mut [f32; 2];
            let norm = out.read_unaligned();
            let px = authored_to_renderer([norm[0] * view[0], norm[1] * view[1]], stage, view);
            out.write_unaligned([px[0] / view[0], px[1] / view[1]]);
        }
    }
}

/// Call sites (rva, its target) handed the stored point's stack copy in rdx.
const CURSOR_POINT_RDX_SITES: [(usize, usize); 4] = [
    (0x0232_4757, 0x02a7_ebe0), // set cursor: the renderer's cursor
    (0x0232_3a05, 0x0232_41d0), // A: the blip under the cursor
    (0x0232_4198, 0x022d_a890), // the region under the cursor
    (0x0232_4f38, 0x02a7_eb60), // the cursor's world point (waypoint)
];
const CURSOR_HOVER_SITE: (usize, usize) = (0x0232_3009, 0x0232_4d50);
const CURSOR_STORE_SITE: (usize, usize) = (0x0232_46fc, 0x0232_4770);
const CURSOR_NORM_SITE: (usize, usize) = (0x0232_3bc6, 0x0232_4330);

/// # Safety
/// As `install`.
unsafe fn install_cursor_circle(base: usize) -> Result<(), String> {
    let to_authored = callhook::after_stub(to_authored_returned).map_err(|e| e.to_string())?;
    let norm = callhook::after_stub(norm_returned).map_err(|e| e.to_string())?;
    TO_AUTHORED_AFTER.store(to_authored, Ordering::Relaxed);
    NORM_AFTER.store(norm, Ordering::Relaxed);
    let sites: Vec<(usize, usize, callhook::Before)> = CURSOR_POINT_RDX_SITES
        .iter()
        .map(|&(s, t)| (s, t, cursor_point_rdx as callhook::Before))
        .chain([
            (CURSOR_HOVER_SITE.0, CURSOR_HOVER_SITE.1, cursor_point_r8 as callhook::Before),
            (CURSOR_NORM_SITE.0, CURSOR_NORM_SITE.1, norm_before as callhook::Before),
            // Last: the point is stored in authored units only once every reader converts.
            (CURSOR_STORE_SITE.0, CURSOR_STORE_SITE.1, to_authored_before as callhook::Before),
        ])
        .collect();
    // Every site is checked first, so a differing build gets none of them.
    for &(site, target, _) in &sites {
        // SAFETY: inside the mapped image.
        let code = unsafe { std::slice::from_raw_parts((base + site) as *const u8, 5) };
        if !callhook::is_call_to(code, base + site, base + target) {
            return Err(format!("{:#x} is not the expected call", PREFERRED + site));
        }
    }
    for (site, target, before) in sites {
        // SAFETY: the caller's promise; checked above and again by `redirect_call`.
        unsafe { callhook::redirect_call(base + site, base + target, before) }.map_err(|e| e.to_string())?;
    }
    CIRCLE_ON.store(true, Ordering::Release);
    Ok(())
}

/// With the virtual HUD: the map's cursor in the renderer's pixels, for the
/// pad and the mouse alike (not tied to the mouse being on).
unsafe fn install_virtual_hud(base: usize) {
    if std::env::var("LARP_EXPERIMENTAL_VIRTUAL_HUD").as_deref() != Ok("1")
        || larp_core::NATIVE_OUTPUT.get().is_none()
        || !bytes_match(base, MAP_UPDATE_ENTRY, &MAP_UPDATE_PROLOGUE)
        || !bytes_match(base, MAP_SCREEN_SIZE, &MAP_SCREEN_SIZE_PROLOGUE)
    {
        return;
    }
    let stub = match callhook::after_stub(map_screen_size_returned) {
        Ok(stub) => stub,
        Err(e) => {
            tracing::warn!(error = %e, "virtual HUD: map cursor size hook not placed");
            return;
        }
    };
    SCREEN_SIZE_AFTER.store(stub, Ordering::Relaxed);
    // SAFETY: the caller's promise; `hook_entry` checks the prologue.
    match unsafe { callhook::hook_entry(base + MAP_SCREEN_SIZE, &MAP_SCREEN_SIZE_PROLOGUE, map_screen_size_before) } {
        Ok(()) => tracing::info!("virtual HUD: map cursor in the map renderer's pixels (cursor size hook installed)"),
        Err(e) => {
            SCREEN_SIZE_AFTER.store(0, Ordering::Relaxed);
            tracing::warn!(error = %e, "virtual HUD: map cursor size hook not placed");
            return;
        }
    }
    // SAFETY: the caller's promise.
    match unsafe { install_cursor_circle(base) } {
        Ok(()) => tracing::info!("virtual HUD: map cursor circle in authored units (7 call sites)"),
        Err(e) => tracing::warn!(error = %e, "virtual HUD: map cursor circle hooks not placed (circle off its pick)"),
    }
}

fn image_size(base: usize) -> usize {
    // SAFETY: a mapped image keeps its headers.
    unsafe {
        let nt = base + ((base + 0x3c) as *const u32).read_unaligned() as usize;
        ((nt + 0x50) as *const u32).read_unaligned() as usize
    }
}

fn bytes_match(base: usize, rva: usize, expected: &[u8]) -> bool {
    if rva.saturating_add(expected.len()) > image_size(base) {
        return false;
    }
    // SAFETY: inside the mapped image, whose headers gave its size.
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) == expected }
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct AlignedVec4([f32; 4]);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct DragStep {
    prev_norm: [f32; 2],
    cur_norm: [f32; 2],
    dx_px: i32,
    dy_px: i32,
}

/// Whether the map's cursor is the mouse's this frame. A pad in use (anything
/// pressed in the last 300 ms, `gameinput::pad_active`) takes it back, until
/// the mouse really moves again: else the mouse's last place was written over
/// the pad's cursor every frame and the selector stayed where the mouse sat.
fn mouse_owns_cursor() -> bool {
    if crate::modules::gameinput::pad_active() {
        CURSOR_ACTIVE.store(false, Ordering::Relaxed);
        return false;
    }
    CURSOR_ACTIVE.load(Ordering::Relaxed)
}

/// A mouse-move message that moved the mouse (Wine also sends them when the
/// cursor is shown, clipped or warped, without the hand moving it).
fn really_moved(x: i32, y: i32) -> bool {
    let at = (u64::from(x as u32) << 32) | u64::from(y as u32);
    LAST_MOVE_AT.swap(at, Ordering::Relaxed) != at
}

fn cursor_norm() -> [f32; 2] {
    [
        f32::from_bits(CURSOR_NX.load(Ordering::Relaxed)),
        f32::from_bits(CURSOR_NY.load(Ordering::Relaxed)),
    ]
}

// ---------------------------------------------------------------------------
// The title's map.
// ---------------------------------------------------------------------------

unsafe fn widget_from_holder(holder: u64) -> Option<u64> {
    if !ptr_ok(holder) {
        return None;
    }
    // SAFETY: a validated widget holder (`0x14530dc70` reads `+0x10`).
    let w = unsafe { ((holder + 0x10) as *const u64).read_unaligned() };
    ptr_ok(w).then_some(w)
}

unsafe fn is_widget_visible(w: u64) -> bool {
    if !ptr_ok(w) {
        return false;
    }
    // SAFETY: a validated `fwuiWidget*`: vtable pointer and visibility bytes
    // as `0x14530e200` and `0x142a2b0b9..0x142a2b0c9` read them.
    unsafe {
        let vtbl = (w as *const u64).read_unaligned();
        if !ptr_ok(vtbl) {
            return false;
        }
        let flags = ((w + 0x148) as *const u32).read_unaligned();
        (flags & 0x400) == 0 && ((w + 0x153) as *const u8).read() == 1 && ((w + 0x155) as *const u8).read() == 1
    }
}

/// `handler` is the map's input handler, active and bound to input.
unsafe fn is_map_handler_bound(base: usize, handler: u64) -> bool {
    if base == 0 || !ptr_ok(handler) {
        return false;
    }
    // SAFETY: pointer-validated; vtable `0x1461bae50`, the root behaviour's
    // active byte (`+0x3c`) and the live input binding (`+0x48`).
    unsafe {
        if (handler as *const u64).read_unaligned() != (base + MAP_INPUT_HANDLER_VTABLE) as u64 {
            return false;
        }
        if ((handler + 0x3c) as *const u8).read() == 0 {
            return false;
        }
        ptr_ok(((handler + 0x48) as *const u64).read_unaligned())
    }
}

unsafe fn is_map_active_at(base: usize, handler: u64, map_cam_override: u64, recent_update: bool) -> bool {
    // SAFETY: the caller's base; pointers validated before each read.
    if !recent_update || !unsafe { is_map_handler_bound(base, handler) } {
        return false;
    }
    // SAFETY: `handler` was validated above, the `MapCam` is checked as a
    // visible widget with a viewport context at `+0x1c0`.
    unsafe {
        let map_cam = if ptr_ok(map_cam_override) && (map_cam_override & 0x0f) == 0 {
            map_cam_override
        } else {
            match widget_from_holder(((handler + 0x30) as *const u64).read_unaligned()) {
                Some(cam) => cam,
                None => return false,
            }
        };
        is_widget_visible(map_cam) && ptr_ok(((map_cam + 0x1c0) as *const u64).read_unaligned())
    }
}

/// Whether the title's interactive world map is open and updating (and the
/// F10 menu is closed).
pub fn is_map_active() -> bool {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 || crate::settings::is_open() {
        return false;
    }
    let handler = LIVE_MAP_HANDLER.load(Ordering::Acquire) as u64;
    let map_cam = LIVE_MAP_CAM.load(Ordering::Acquire) as u64;
    let last = LAST_MAP_UPDATE_US.load(Ordering::Acquire);
    let recent = last != 0 && now_us().saturating_sub(last) <= MAP_UPDATE_STALE_US;
    // SAFETY: `BASE` is set only for the matching build.
    unsafe { is_map_active_at(base, handler, map_cam, recent) }
}

/// `LARP_MAP_CURSOR=1`: the Windows cursor is shown on the open map, over the
/// map's own (off: a captured mouse's cursor stays hidden there).
pub(crate) fn shows_windows_cursor() -> bool {
    *SHOW_WINDOWS_CURSOR
}

fn forget_map() {
    LIVE_MAP_HANDLER.store(0, Ordering::Release);
    LIVE_MAP_CAM.store(0, Ordering::Release);
    LAST_MAP_UPDATE_US.store(0, Ordering::Release);
    CURSOR_ACTIVE.store(false, Ordering::Relaxed);
}

unsafe extern "C" fn map_update_entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved volatile registers.
    let handler = unsafe { (*regs).rcx };
    let base = BASE.load(Ordering::Acquire);
    if base == 0 || !ptr_ok(handler) {
        return;
    }
    // SAFETY: pointer-validated; vtable checked before the binding.
    unsafe {
        if (handler as *const u64).read_unaligned() != (base + MAP_INPUT_HANDLER_VTABLE) as u64 {
            return;
        }
        if is_map_handler_bound(base, handler) {
            LIVE_MAP_HANDLER.store(handler as usize, Ordering::Release);
            LAST_MAP_UPDATE_US.store(now_us(), Ordering::Release);
        } else if LIVE_MAP_HANDLER.load(Ordering::Relaxed) == handler as usize {
            forget_map();
        }
    }
}

unsafe extern "C" fn map_bind_entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved volatile registers.
    let handler = unsafe { (*regs).rcx };
    let base = BASE.load(Ordering::Acquire);
    if base == 0 || !ptr_ok(handler) {
        return;
    }
    // SAFETY: pointer-validated; vtable and live binding checked.
    unsafe {
        if (handler as *const u64).read_unaligned() != (base + MAP_INPUT_HANDLER_VTABLE) as u64
            || !is_map_handler_bound(base, handler)
        {
            return;
        }
        LIVE_MAP_HANDLER.store(handler as usize, Ordering::Release);
        LAST_MAP_UPDATE_US.store(now_us(), Ordering::Release);
        if let Some(cam) = widget_from_holder(((handler + 0x30) as *const u64).read_unaligned())
            && (cam & 0x0f) == 0
        {
            LIVE_MAP_CAM.store(cam as usize, Ordering::Release);
        }
    }
}

unsafe extern "C" fn map_unbind_or_dtor_entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved volatile registers.
    let handler = unsafe { (*regs).rcx as usize };
    if handler != 0 && LIVE_MAP_HANDLER.load(Ordering::Acquire) == handler {
        forget_map();
    }
}

/// Before the title centres the map's cursor: put it where the mouse is.
unsafe extern "C" fn map_center_cursor_before(regs: *mut Regs) {
    if crate::settings::is_open() || !mouse_owns_cursor() {
        return;
    }
    // SAFETY: `callhook`'s saved volatile registers at `call MAP_SET_CURSOR_NORM`.
    let regs = unsafe { &*regs };
    let base = BASE.load(Ordering::Acquire);
    if base == 0 || !ptr_ok(regs.rcx) || !ptr_ok(regs.rdx) {
        return;
    }
    let norm = cursor_norm();
    // SAFETY: `rdx` points to the call's `[f32; 4]` cursor buffer on the stack.
    unsafe {
        (regs.rdx as *mut [f32; 2]).write_unaligned(norm);
        if HELPERS_OK.load(Ordering::Relaxed) && ((regs.rcx + 0x159) as *const u8).read() == 0 {
            type SetCursorActiveFn = unsafe extern "C" fn(u64, u8);
            let set_active: SetCursorActiveFn = std::mem::transmute(base + MAP_SET_CURSOR_ACTIVE);
            set_active(regs.rcx, 1);
        }
    }
}

unsafe extern "C" fn map_get_cam_before(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved volatile registers and stack return slot.
    let regs = unsafe { &mut *regs };
    let after = MAP_CAM_AFTER.load(Ordering::Relaxed);
    if after == 0 {
        return;
    }
    MAP_CAM_CALLS.with(|c| c.borrow_mut().push(regs.ret));
    regs.ret = after as u64;
}

/// Client-pixel drag to a world delta for `MapCam::AddTargetDelta`, turned
/// by the map's heading and scaled by its zoom (`[MapCam + 0x314]`).
fn map_drag_world_delta(dx_px: i32, dy_px: i32, heading_deg: f32, zoom: f32, sens: f32, invert: bool) -> [f32; 2] {
    if dx_px == 0 && dy_px == 0 {
        return [0.0, 0.0];
    }
    let sign = if invert { -1.0 } else { 1.0 };
    let u = -(dx_px as f32) * sign;
    let v = (dy_px as f32) * sign;
    let safe_zoom = if zoom.is_finite() && zoom > 0.05 { zoom } else { 1.0 };
    let scale = sens / safe_zoom;
    let rad = if heading_deg.is_finite() { heading_deg.to_radians() } else { 0.0 };
    let (sin_h, cos_h) = rad.sin_cos();
    [(u * cos_h + v * sin_h) * scale, (v * cos_h - u * sin_h) * scale]
}

fn clamp_drag_ray_pair(prev_norm: [f32; 2], cur_norm: [f32; 2]) -> ([f32; 2], [f32; 2]) {
    let in_safe_viewport = |p: [f32; 2]| (0.02..=0.98).contains(&p[0]) && (0.12..=0.98).contains(&p[1]);
    if in_safe_viewport(prev_norm) && in_safe_viewport(cur_norm) {
        return (prev_norm, cur_norm);
    }
    let dnx = (cur_norm[0] - prev_norm[0]).clamp(-0.8, 0.8);
    let dny = (cur_norm[1] - prev_norm[1]).clamp(-0.7, 0.7);
    ([0.5 - 0.5 * dnx, 0.5 - 0.5 * dny], [0.5 + 0.5 * dnx, 0.5 + 0.5 * dny])
}

/// The world points under the drag's two cursor positions, through the
/// map's own screen-to-world call: the map moves exactly with the mouse.
unsafe fn raycast_map_drag_world_delta(
    base: usize,
    map_cam: u64,
    prev_norm: [f32; 2],
    cur_norm: [f32; 2],
    sens: f32,
    invert: bool,
) -> Option<[f32; 2]> {
    if !RAYCAST_OK.load(Ordering::Relaxed)
        || prev_norm == cur_norm
        || !prev_norm.iter().chain(cur_norm.iter()).all(|v| v.is_finite())
    {
        return None;
    }
    // SAFETY: `map_cam` is a live `MapCam*`; the call's prologue matched at install.
    unsafe {
        let vp_ctx = ((map_cam + 0x1c0) as *const u64).read_unaligned();
        if !ptr_ok(vp_ctx) {
            return None;
        }
        let z_plane = ((map_cam + 0x308) as *const f32).read_unaligned();
        if !z_plane.is_finite() {
            return None;
        }
        type NormToWorldFn = unsafe extern "C" fn(u64, *const [f32; 4], f32, *mut [f32; 4]) -> u8;
        let to_world: NormToWorldFn = std::mem::transmute(base + MAP_SCREEN_NORM_TO_WORLD);
        let (safe_prev, safe_cur) = clamp_drag_ray_pair(prev_norm, cur_norm);
        let a = AlignedVec4([safe_prev[0], safe_prev[1], 0.0, 0.0]);
        let b = AlignedVec4([safe_cur[0], safe_cur[1], 0.0, 0.0]);
        let mut wa = AlignedVec4([f32::NAN; 4]);
        let mut wb = AlignedVec4([f32::NAN; 4]);
        if to_world(vp_ctx, &a.0, z_plane, &mut wa.0) == 0 || to_world(vp_ctx, &b.0, z_plane, &mut wb.0) == 0 {
            return None;
        }
        let sign = if invert { -1.0 } else { 1.0 };
        let user_mul = (sens / DEFAULT_MAP_DRAG_SENS) * sign;
        let dx = (wa.0[0] - wb.0[0]) * user_mul;
        let dy = (wa.0[1] - wb.0[1]) * user_mul;
        if !dx.is_finite() || !dy.is_finite() || (dx == 0.0 && dy == 0.0) || dx.hypot(dy) > 8_000.0 {
            return None;
        }
        Some([dx, dy])
    }
}

/// Turns the map's cursor on if it is off, as `MapInputHandler::OnInputEvent` does.
unsafe fn ensure_map_cursor_ready(base: usize, handler: u64) {
    if !HELPERS_OK.load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: a live handler on the map's thread; prologues matched at install.
    unsafe {
        if ((handler + 0x159) as *const u8).read() == 0 {
            type InitCursorFn = unsafe extern "C" fn(u64);
            type SetCursorActiveFn = unsafe extern "C" fn(u64, u8);
            let init_cursor: InitCursorFn = std::mem::transmute(base + MAP_INIT_CURSOR);
            let set_active: SetCursorActiveFn = std::mem::transmute(base + MAP_SET_CURSOR_ACTIVE);
            init_cursor(handler);
            set_active(handler, 1);
        }
    }
}

/// Stops a pan the title is easing toward, so the drag wins.
unsafe fn cancel_map_pan_lerp(map_cam: u64) {
    // SAFETY: a live `MapCam*` on the map's thread.
    unsafe {
        if ((map_cam + 0x350) as *const u32).read_unaligned() != 0 {
            ((map_cam + 0x350) as *mut u32).write_unaligned(0);
            ((map_cam + 0x478) as *mut u32).write_unaligned(0);
        }
    }
}

/// Tells the map it was panned or zoomed (its idle timer, the "panned" flag).
unsafe fn notify_map_pan_or_zoom(base: usize, handler: u64) {
    if !HELPERS_OK.load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: pointers validated before each call; prologues matched at install.
    unsafe {
        let map_mgr = ((base + MAP_MGR) as *const u64).read_unaligned();
        if ptr_ok(map_mgr) {
            type ResetIdleFn = unsafe extern "C" fn(u64);
            let reset_idle: ResetIdleFn = std::mem::transmute(base + MAP_MGR_RESET_IDLE);
            reset_idle(map_mgr);
        }
        type MarkPannedFn = unsafe extern "C" fn(u64, u8);
        let mark_panned: MarkPannedFn = std::mem::transmute(base + MAP_MARK_PANNED);
        mark_panned(handler, 1);
    }
}

unsafe fn after_pan_or_zoom(base: usize, map_cam: u64, handler: u64) {
    if !HELPERS_OK.load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: the caller's live `MapCam*` and handler; prologues matched at install.
    unsafe {
        ((map_cam + 0x48b) as *mut u8).write(2);
        type OnDragPostFn = unsafe extern "C" fn(u64);
        let on_drag_post: OnDragPostFn = std::mem::transmute(base + MAP_ON_DRAG_POST);
        on_drag_post(map_cam);
        notify_map_pan_or_zoom(base, handler);
    }
}

fn take_map_inputs() -> (Option<DragStep>, i32) {
    (lock(&DRAG_STEP).take(), WHEEL_DELTA.swap(0, Ordering::AcqRel))
}

/// The map's `MapCam` getter returned (on the title's map thread): put the
/// map's cursor where the mouse is, and apply the drag and the wheel.
unsafe extern "C" fn map_cam_returned(rax: u64, slot: *mut u64) {
    let Some(ret) = MAP_CAM_CALLS.with(|c| c.borrow_mut().pop()) else {
        std::process::abort();
    };
    // SAFETY: `after_code`'s return-address slot on the stack.
    unsafe { *slot = ret };

    let base = BASE.load(Ordering::Acquire);
    if base == 0 || !ptr_ok(rax) || (rax & 0x0f) != 0 {
        let _ = take_map_inputs();
        return;
    }
    LIVE_MAP_CAM.store(rax as usize, Ordering::Release);
    let handler = LIVE_MAP_HANDLER.load(Ordering::Acquire) as u64;
    // SAFETY: both pointer-validated before the map's state is read.
    if !unsafe { is_map_active_at(base, handler, rax, true) } {
        let _ = take_map_inputs();
        return;
    }
    LAST_MAP_UPDATE_US.store(now_us(), Ordering::Release);
    if !LOGGED_ACTIVE.swap(true, Ordering::Relaxed) {
        tracing::info!("mouse and keyboard: the world map is open (mouse cursor, click, drag and wheel on it)");
    }
    // While the map is still opening, keep what was queued.
    // SAFETY: `rax` is a validated live `MapCam*`.
    if unsafe { ((rax + 0x450) as *const u32).read_unaligned() } != 0 {
        return;
    }
    let (drag_step, wheel_delta) = take_map_inputs();
    let mouse_cursor = mouse_owns_cursor();
    if !mouse_cursor && drag_step.is_none() && wheel_delta == 0 {
        return;
    }

    let _ = std::panic::catch_unwind(|| {
        // SAFETY: `handler` and `rax` are validated this frame, and every
        // helper's prologue matched at install.
        unsafe {
            if HELPERS_OK.load(Ordering::Relaxed) && mouse_cursor {
                ensure_map_cursor_ready(base, handler);
                // Keeps the cursor from locking onto a blip or pulling the map toward it.
                ((rax + 0x48b) as *mut u8).write(2);
                let norm = cursor_norm();
                type SetCursorNormFn = unsafe extern "C" fn(u64, *const [f32; 2]);
                type SetCursorActiveFn = unsafe extern "C" fn(u64, u8);
                let set_norm: SetCursorNormFn = std::mem::transmute(base + MAP_SET_CURSOR_NORM);
                let set_active: SetCursorActiveFn = std::mem::transmute(base + MAP_SET_CURSOR_ACTIVE);
                set_norm(handler, &norm);
                set_active(handler, 1);
            }

            if let Some(drag) = drag_step {
                ensure_map_cursor_ready(base, handler);
                cancel_map_pan_lerp(rax);
                let (sens, invert) = (*DRAG_SENS, *DRAG_INVERT);
                let world = raycast_map_drag_world_delta(base, rax, drag.prev_norm, drag.cur_norm, sens, invert)
                    .unwrap_or_else(|| {
                        let heading = ((rax + 0x238) as *const f32).read_unaligned();
                        let zoom = ((rax + 0x314) as *const f32).read_unaligned();
                        map_drag_world_delta(drag.dx_px, drag.dy_px, heading, zoom, sens, invert)
                    });
                if world[0].is_finite() && world[1].is_finite() && (world[0] != 0.0 || world[1] != 0.0) {
                    let delta = AlignedVec4([world[0], world[1], 0.0, 0.0]);
                    type AddTargetDeltaFn = unsafe extern "C" fn(u64, *const [f32; 4]) -> u8;
                    let add_delta: AddTargetDeltaFn = std::mem::transmute(base + MAP_ADD_TARGET_DELTA);
                    let _ = add_delta(rax, &delta.0);
                    after_pan_or_zoom(base, rax, handler);
                    if !LOGGED_DRAG.swap(true, Ordering::Relaxed) {
                        tracing::info!(
                            dx_px = drag.dx_px,
                            dy_px = drag.dy_px,
                            world_dx = world[0],
                            world_dy = world[1],
                            "mouse and keyboard: map dragged"
                        );
                    }
                }
            }

            if wheel_delta != 0 && ZOOM_OK.load(Ordering::Relaxed) {
                ensure_map_cursor_ready(base, handler);
                cancel_map_pan_lerp(rax);
                let in_interior = ((rax + 0x3cc) as *const u8).read() != 0;
                if in_interior {
                    // Wheel down in an interior's view: back to the world map.
                    if wheel_delta < 0 && HELPERS_OK.load(Ordering::Relaxed) {
                        let map_mgr = ((base + MAP_MGR) as *const u64).read_unaligned();
                        let locked = ptr_ok(map_mgr) && ((map_mgr + 0x486) as *const u8).read() != 0;
                        if !locked {
                            type SetInteriorFn = unsafe extern "C" fn(u64, u8, u8);
                            type SetCursorActiveFn = unsafe extern "C" fn(u64, u8);
                            let set_interior: SetInteriorFn = std::mem::transmute(base + MAP_SET_INTERIOR_MODE);
                            let set_active: SetCursorActiveFn = std::mem::transmute(base + MAP_SET_CURSOR_ACTIVE);
                            set_interior(rax, 0, 1);
                            set_active(handler, 1);
                            notify_map_pan_or_zoom(base, handler);
                        }
                    }
                } else {
                    let steps = (wheel_delta as f32 / 120.0).clamp(-12.0, 12.0);
                    let factor = 1.24_f32.powf(steps);
                    if factor.is_finite() && factor > 0.0 {
                        let [nx, ny] = cursor_norm();
                        let pivot = AlignedVec4([nx, ny, 0.0, 0.0]);
                        type ZoomStepPivotFn = unsafe extern "C" fn(u64, f32, *const [f32; 4]) -> u8;
                        let zoom_step: ZoomStepPivotFn = std::mem::transmute(base + MAP_ZOOM_STEP_PIVOT);
                        let _ = zoom_step(rax, factor, &pivot.0);
                        after_pan_or_zoom(base, rax, handler);
                        if !LOGGED_ZOOM.swap(true, Ordering::Relaxed) {
                            tracing::info!(wheel_delta, factor, nx, ny, "mouse and keyboard: map zoomed at the cursor");
                        }
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// The mouse on the map (the window's thread, and the pad's poll).
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Press {
    A,
    B,
    X,
    LeftShoulder,
    RightShoulder,
    LeftTrigger,
    RightTrigger,
}

#[derive(Clone, Copy, Debug)]
struct Pulse {
    press: Press,
    start_us: u64,
    polls: u32,
}

/// One mouse button held on the map: where it went down and was last seen.
#[derive(Clone, Copy, Debug)]
struct Held {
    origin: (i32, i32),
    last: (i32, i32),
    last_norm: [f32; 2],
    dragged: bool,
}

#[derive(Debug)]
struct Ui {
    /// The map was open at the last look.
    on_map: bool,
    lmb: Option<Held>,
    mmb: Option<Held>,
    /// Buttons held when the map opened: theirs until let go.
    swallow_lmb: bool,
    swallow_mmb: bool,
    swallow_rmb: bool,
    pulses: Vec<Pulse>,
}

impl Ui {
    const fn new() -> Self {
        Self {
            on_map: false,
            lmb: None,
            mmb: None,
            swallow_lmb: false,
            swallow_mmb: false,
            swallow_rmb: false,
            pulses: Vec::new(),
        }
    }

    fn push(&mut self, press: Press, now: u64) {
        self.pulses.retain(|p| p.press != press);
        self.pulses.push(Pulse {
            press,
            start_us: now,
            polls: 0,
        });
    }

    /// Follows the map opening and closing; true while it is open.
    fn sync(&mut self, on_map: bool) -> bool {
        if on_map != self.on_map {
            *self = Self::new();
            self.on_map = on_map;
            if on_map {
                // SAFETY: plain key state queries.
                let down = |vk: u16| unsafe {
                    windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState(i32::from(vk)) < 0
                };
                self.swallow_lmb = down(0x01);
                self.swallow_rmb = down(0x02);
                self.swallow_mmb = down(0x04);
            }
        }
        on_map
    }

    /// A move to `(x, y)`: the drag it makes, if any, from `prev_norm`.
    fn moved(&mut self, x: i32, y: i32, norm: [f32; 2]) -> Option<(i32, i32, [f32; 2])> {
        let mut out = None;
        for held in [self.lmb.as_mut(), self.mmb.as_mut()].into_iter().flatten() {
            let step = if held.dragged {
                Some((x - held.last.0, y - held.last.1, held.last_norm))
            } else {
                let (dx, dy) = (x - held.origin.0, y - held.origin.1);
                (dx * dx + dy * dy >= MAP_DRAG_THRESHOLD_SQ).then(|| {
                    held.dragged = true;
                    (dx, dy, held.last_norm)
                })
            };
            if held.dragged {
                held.last = (x, y);
                held.last_norm = norm;
            }
            // Both buttons dragging: one of them moves the map.
            if out.is_none() {
                out = step;
            }
        }
        out
    }
}

fn client_norm(hwnd: HWND, x: i32, y: i32) -> Option<[f32; 2]> {
    let mut rect = RECT::default();
    // SAFETY: a plain query on a live window.
    if unsafe { wm::GetClientRect(hwnd, &mut rect) } == 0 {
        return None;
    }
    let (w, h) = (rect.right - rect.left, rect.bottom - rect.top);
    (w > 0 && h > 0).then(|| [(x as f32 / w as f32).clamp(0.0, 1.0), (y as f32 / h as f32).clamp(0.0, 1.0)])
}

fn queue_drag(dx: i32, dy: i32, prev_norm: [f32; 2], cur_norm: [f32; 2]) {
    let mut step = lock(&DRAG_STEP);
    match step.as_mut() {
        Some(s) => {
            s.cur_norm = cur_norm;
            s.dx_px = s.dx_px.saturating_add(dx);
            s.dy_px = s.dy_px.saturating_add(dy);
        }
        None => {
            *step = Some(DragStep {
                prev_norm,
                cur_norm,
                dx_px: dx,
                dy_px: dy,
            })
        }
    }
}

/// The window's mouse messages (its thread). The title still gets them.
pub(crate) fn on_message(hwnd: HWND, message: u32, wparam: usize, lparam: isize) {
    if BASE.load(Ordering::Relaxed) == 0 {
        return;
    }
    let mut ui = lock(&UI);
    if !ui.sync(is_map_active()) {
        return;
    }
    let (x, y) = ((lparam & 0xffff) as i16 as i32, ((lparam >> 16) & 0xffff) as i16 as i32);
    let now = now_us();
    match message {
        wm::WM_MOUSEMOVE => {
            if !really_moved(x, y) {
                return;
            }
            let Some(norm) = client_norm(hwnd, x, y) else {
                return;
            };
            CURSOR_NX.store(norm[0].to_bits(), Ordering::Relaxed);
            CURSOR_NY.store(norm[1].to_bits(), Ordering::Relaxed);
            CURSOR_ACTIVE.store(true, Ordering::Relaxed);
            if let Some((dx, dy, prev_norm)) = ui.moved(x, y, norm)
                && (dx != 0 || dy != 0)
            {
                queue_drag(dx, dy, prev_norm, norm);
            }
        }
        wm::WM_LBUTTONDOWN | wm::WM_MBUTTONDOWN => {
            let norm = client_norm(hwnd, x, y).unwrap_or_else(cursor_norm);
            CURSOR_NX.store(norm[0].to_bits(), Ordering::Relaxed);
            CURSOR_NY.store(norm[1].to_bits(), Ordering::Relaxed);
            CURSOR_ACTIVE.store(true, Ordering::Relaxed);
            let held = Some(Held {
                origin: (x, y),
                last: (x, y),
                last_norm: norm,
                dragged: false,
            });
            if message == wm::WM_LBUTTONDOWN {
                if !ui.swallow_lmb {
                    ui.lmb = held;
                }
            } else if !ui.swallow_mmb {
                ui.mmb = held;
            }
        }
        wm::WM_LBUTTONUP => {
            ui.swallow_lmb = false;
            if let Some(held) = ui.lmb.take()
                && !held.dragged
            {
                ui.push(Press::A, now);
            }
        }
        wm::WM_MBUTTONUP => {
            ui.swallow_mmb = false;
            if let Some(held) = ui.mmb.take()
                && !held.dragged
            {
                ui.push(Press::X, now);
            }
        }
        wm::WM_RBUTTONDOWN => {
            if !ui.swallow_rmb {
                ui.push(Press::B, now);
            }
        }
        wm::WM_RBUTTONUP => ui.swallow_rmb = false,
        wm::WM_XBUTTONDOWN => match (wparam >> 16) & 0xffff {
            1 => ui.push(Press::LeftShoulder, now),
            2 => ui.push(Press::RightShoulder, now),
            _ => {}
        },
        wm::WM_MOUSEWHEEL => {
            let delta = i32::from(((wparam >> 16) & 0xffff) as i16);
            let delta = if *WHEEL_INVERT { -delta } else { delta };
            CURSOR_ACTIVE.store(true, Ordering::Relaxed);
            if ZOOM_OK.load(Ordering::Relaxed) {
                WHEEL_DELTA.fetch_add(delta, Ordering::Relaxed);
            } else if delta != 0 {
                // No zoom call: the triggers zoom, one notch a press.
                ui.push(if delta > 0 { Press::RightTrigger } else { Press::LeftTrigger }, now);
            }
        }
        _ => {}
    }
}

/// The window lost the focus: no button-up messages are coming.
pub(crate) fn on_focus_lost() {
    let mut ui = lock(&UI);
    let on_map = ui.on_map;
    *ui = Ui::new();
    ui.on_map = on_map;
    *lock(&DRAG_STEP) = None;
    WHEEL_DELTA.store(0, Ordering::Relaxed);
}

/// The map's share of one poll of the pad: the clicks' pulses.
pub(crate) fn pad() -> MapPad {
    let mut pad = MapPad::default();
    if BASE.load(Ordering::Relaxed) == 0 {
        return pad;
    }
    let mut ui = lock(&UI);
    if !ui.sync(is_map_active()) {
        return pad;
    }
    let now = now_us();
    ui.pulses.retain(|p| {
        let age = now.saturating_sub(p.start_us);
        age < PULSE_MAX_US && (age < PULSE_MIN_US || p.polls < PULSE_MIN_POLLS)
    });
    for p in &mut ui.pulses {
        p.polls += 1;
        match p.press {
            Press::A => pad.a = true,
            Press::B => pad.b = true,
            Press::X => pad.x = true,
            Press::LeftShoulder => pad.left_shoulder = true,
            Press::RightShoulder => pad.right_shoulder = true,
            Press::LeftTrigger => pad.left_trigger = true,
            Press::RightTrigger => pad.right_trigger = true,
        }
    }
    pad
}

/// Places the map hooks when the image is build 1.0.2.1.
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet. Every
/// hook's prologue is checked inside the image first, so another build
/// gets no hook.
pub unsafe fn install(base: usize) {
    // SAFETY: the caller's promise.
    unsafe { install_virtual_hud(base) };
    if !*ON {
        return;
    }
    if !bytes_match(base, MAP_UPDATE_ENTRY, &MAP_UPDATE_PROLOGUE)
        || !bytes_match(base, MAP_BIND_INPUT, &MAP_BIND_PROLOGUE)
        || !bytes_match(base, MAP_DTOR_ENTRY, &MAP_DTOR_PROLOGUE)
    {
        tracing::info!("mouse and keyboard: not build 1.0.2.1's map: no mouse on the map");
        return;
    }
    BASE.store(base, Ordering::Release);
    // SAFETY: the caller's promise; `hook_entry` checks the prologue.
    if let Err(e) = unsafe { callhook::hook_entry(base + MAP_UPDATE_ENTRY, &MAP_UPDATE_PROLOGUE, map_update_entered) } {
        BASE.store(0, Ordering::Release);
        tracing::warn!(error = %e, "mouse and keyboard: no mouse on the map (its update differs)");
        return;
    }
    // SAFETY: as above, each checked.
    unsafe {
        if let Err(e) = callhook::hook_entry(base + MAP_BIND_INPUT, &MAP_BIND_PROLOGUE, map_bind_entered) {
            tracing::warn!(error = %e, "mouse and keyboard: map bind hook not placed");
        }
        if bytes_match(base, MAP_UNBIND_INPUT, &MAP_UNBIND_CHECK)
            && let Err(e) = callhook::hook_entry(base + MAP_UNBIND_INPUT, &MAP_UNBIND_PROLOGUE, map_unbind_or_dtor_entered)
        {
            tracing::warn!(error = %e, "mouse and keyboard: map unbind hook not placed");
        }
        if let Err(e) = callhook::hook_entry(base + MAP_DTOR_ENTRY, &MAP_DTOR_PROLOGUE, map_unbind_or_dtor_entered) {
            tracing::warn!(error = %e, "mouse and keyboard: map destructor hook not placed");
        }
    }
    if !bytes_match(base, MAP_ADD_TARGET_DELTA, &MAP_ADD_TARGET_DELTA_PROLOGUE) {
        tracing::warn!("mouse and keyboard: the map's pan call differs: clicks only, no cursor, drag or wheel zoom");
        return;
    }
    let stub = match callhook::after_stub(map_cam_returned) {
        Ok(stub) => stub,
        Err(e) => {
            tracing::warn!(error = %e, "mouse and keyboard: map cursor, drag and zoom off (after_stub failed)");
            return;
        }
    };
    MAP_CAM_AFTER.store(stub, Ordering::Relaxed);
    // SAFETY: the caller's promise; `redirect_call` checks the call's target.
    if let Err(e) = unsafe { callhook::redirect_call(base + MAP_GET_CAM_SITE, base + MAP_GET_CAM_TARGET, map_get_cam_before) } {
        tracing::warn!(error = %e, "mouse and keyboard: map cursor, drag and zoom off (call site differs)");
        return;
    }
    let zoom_ok = bytes_match(base, MAP_ZOOM_STEP_PIVOT, &MAP_ZOOM_STEP_PIVOT_PROLOGUE);
    ZOOM_OK.store(zoom_ok, Ordering::Release);
    let raycast_ok = bytes_match(base, MAP_SCREEN_NORM_TO_WORLD, &MAP_SCREEN_NORM_TO_WORLD_PROLOGUE);
    RAYCAST_OK.store(raycast_ok, Ordering::Release);
    let helpers_ok = bytes_match(base, MAP_SET_INTERIOR_MODE, &MAP_SET_INTERIOR_MODE_PROLOGUE)
        && bytes_match(base, MAP_ON_DRAG_POST, &MAP_ON_DRAG_POST_PROLOGUE)
        && bytes_match(base, MAP_SET_CURSOR_NORM, &MAP_SET_CURSOR_NORM_PROLOGUE)
        && bytes_match(base, MAP_INIT_CURSOR, &MAP_INIT_CURSOR_PROLOGUE)
        && bytes_match(base, MAP_SET_CURSOR_ACTIVE, &MAP_SET_CURSOR_ACTIVE_PROLOGUE)
        && bytes_match(base, MAP_MARK_PANNED, &MAP_MARK_PANNED_PROLOGUE)
        && bytes_match(base, MAP_MGR_RESET_IDLE, &MAP_MGR_RESET_IDLE_PROLOGUE);
    HELPERS_OK.store(helpers_ok, Ordering::Release);
    let cursor_kept = helpers_ok
        // SAFETY: the caller's promise; `redirect_call` checks the call's target.
        && match unsafe {
            callhook::redirect_call(base + MAP_CENTER_CURSOR_SITE, base + MAP_SET_CURSOR_NORM, map_center_cursor_before)
        } {
            Ok(()) => true,
            Err(e) => {
                tracing::warn!(error = %e, "mouse and keyboard: map cursor centring hook not placed");
                false
            }
        };
    tracing::info!(
        at = format_args!("{:#x}", PREFERRED + MAP_GET_CAM_SITE),
        zoom_ok,
        raycast_ok,
        helpers_ok,
        cursor_kept,
        drag_sens = *DRAG_SENS,
        "mouse and keyboard: map mouse hooks installed (click = A, drag pans, wheel zooms, right click = B)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The map's own norm <-> pixel steps (`0x1423246d0` / `0x142325cf0`)
    /// with the size the hook hands them.
    fn pick_point(norm: [f32; 2], size: [f32; 2]) -> [f32; 2] {
        [norm[0] * size[0], norm[1] * size[1]]
    }

    #[test]
    fn virtual_hud_map_cursor_uses_the_renderer_viewport() {
        // 5120x1440, screen edges, 50%: the stage is held to 7680x4320 pixels.
        larp_gpu::hud_layout::ask_placement(1.0);
        larp_gpu::hud_layout::ask_scale(0.5);
        let stage = crate::modules::d3d12x::selected_virtual_size((5120, 1440)).unwrap();
        assert_eq!(stage, (10861, 3055));
        let interface = [stage.0 as f32, stage.1 as f32];
        let viewport = [5120.0, 1440.0];
        let size = map_cursor_size(interface, viewport);
        assert_eq!(size, viewport);
        // The centred cursor picks the middle of the map, a corner its corner.
        assert_eq!(pick_point([0.5, 0.5], size), [2560.0, 720.0]);
        assert_eq!(pick_point([1.0, 1.0], size), [5120.0, 1440.0]);
        // A blip projected at (3840, 360) snaps the cursor there, not to 0.35 x 0.12.
        assert_eq!([3840.0 / size[0], 360.0 / size[1]], [0.75, 0.25]);
        // Without the fix the centred cursor picked (5430, 1528) in a 5120x1440 viewport.
        assert!(pick_point([0.5, 0.5], interface)[0] > 5120.0);
        // 3440x1440 edges 100% (upstream's case): the stage 5160x2160, the same mapping.
        assert_eq!(pick_point([0.5, 0.5], map_cursor_size([5160.0, 2160.0], [3440.0, 1440.0])), [1720.0, 720.0]);
    }

    fn close(a: [f32; 2], b: [f32; 2]) -> bool {
        (a[0] - b[0]).abs() < 0.5 && (a[1] - b[1]).abs() < 0.5
    }

    /// Where the title draws the circle on a 5120x1440 output: the stored
    /// point in the authored frame, fitted into the stage, the stage over the output.
    fn circle_on_output(at: [f32; 2], stage: [f32; 2]) -> [f32; 2] {
        let (scale, offset) = authored_fit(stage);
        [0, 1].map(|i| (at[i] * scale + offset[i]) * [5120.0, 1440.0][i] / stage[i])
    }

    #[test]
    fn the_cursor_circle_sits_on_its_pick() {
        // The user's case: 5120x1440, screen edges, 50%; the renderer at the stage size.
        let stage = [10861.0, 3055.0];
        for view in [stage, [5120.0, 1440.0]] {
            for norm in [[0.5, 0.5], [0.0, 0.0], [1.0, 1.0], [0.25, 0.8]] {
                let px = [norm[0] * view[0], norm[1] * view[1]];
                let at = renderer_to_authored(px, stage, view);
                assert!(close(authored_to_renderer(at, stage, view), px), "{view:?} {norm:?}");
                let want = [norm[0] * 5120.0, norm[1] * 1440.0];
                assert!(close(circle_on_output(at, stage), want), "{view:?} {norm:?}: {:?}", circle_on_output(at, stage));
            }
        }
        // The centred cursor is the authored frame's middle.
        assert!(close(renderer_to_authored([5430.5, 1527.5], stage, stage), [1920.0, 1080.0]));
        // Before: the stored 5430x1527 was drawn at 4900x1018 (the user's screenshot).
        let before = circle_on_output([5430.5, 1527.5], stage);
        assert!((before[0] - 4900.0).abs() < 2.0 && (before[1] - 1018.0).abs() < 2.0, "{before:?}");
        // Stock (3840x2160 everywhere): nothing changes.
        let stock = [3840.0, 2160.0];
        assert_eq!(renderer_to_authored([1000.0, 700.0], stock, stock), [1000.0, 700.0]);
        assert_eq!(authored_to_renderer([1000.0, 700.0], stock, stock), [1000.0, 700.0]);
        // Centred placement at 50%: a 16:9 stage, only a scale.
        assert!(close(renderer_to_authored([3840.0, 2160.0], [7680.0, 4320.0], [7680.0, 4320.0]), [1920.0, 1080.0]));
    }

    #[test]
    fn no_renderer_viewport_keeps_the_interface_size() {
        let interface = [10861.0, 3055.0];
        assert_eq!(map_cursor_size(interface, [0.0, 0.0]), interface);
        assert_eq!(map_cursor_size(interface, [f32::NAN, 1440.0]), interface);
        assert_eq!(map_cursor_size(interface, [5120.0, 1e9]), interface);
    }

    #[test]
    fn a_mouse_message_without_movement_takes_no_cursor() {
        assert!(really_moved(100, 200));
        assert!(!really_moved(100, 200));
        assert!(really_moved(101, 200));
        assert!(really_moved(-5, 7));
        assert!(!really_moved(-5, 7));
    }

    #[test]
    fn a_short_press_is_no_drag() {
        let mut ui = Ui::new();
        ui.lmb = Some(Held {
            origin: (100, 100),
            last: (100, 100),
            last_norm: [0.5, 0.5],
            dragged: false,
        });
        assert_eq!(ui.moved(102, 102, [0.5, 0.5]), None);
        assert!(!ui.lmb.unwrap().dragged);
    }

    #[test]
    fn a_long_move_drags_from_the_origin_then_steps() {
        let mut ui = Ui::new();
        ui.lmb = Some(Held {
            origin: (100, 100),
            last: (100, 100),
            last_norm: [0.1, 0.1],
            dragged: false,
        });
        assert_eq!(ui.moved(105, 100, [0.2, 0.1]), Some((5, 0, [0.1, 0.1])));
        assert_eq!(ui.moved(107, 103, [0.3, 0.2]), Some((2, 3, [0.2, 0.1])));
    }

    #[test]
    fn the_drag_turns_with_the_map() {
        let d = map_drag_world_delta(10, 0, 0.0, 1.0, 1.0, false);
        assert!((d[0] + 10.0).abs() < 1e-4 && d[1].abs() < 1e-4);
        let d = map_drag_world_delta(10, 0, 90.0, 1.0, 1.0, false);
        assert!(d[0].abs() < 1e-3 && (d[1] - 10.0).abs() < 1e-3);
    }
}

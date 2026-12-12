//! NVIDIA Reflex 2 Frame Warp: at the title's present its picture is
//! turned to where the mouse aims by then, so the look shows a frame or
//! more sooner than the title draws it. Off until asked for ([`ask`]:
//! `LARP_FRAME_WARP=1`, or the layer's menu).
//!
//! The warp is NVIDIA's own: NGX feature 15 ("Latewarp"), the model
//! `nvngx_latewarp.dll`, made and evaluated through the core the upscaler
//! uses ([`crate::dlss`]). The file is not ours to ship: it is looked for
//! beside `larp.exe` and in the model folder (`LARP_DLSS_PATH`, or `dlss\`).
//! How the feature is driven (its parameters, the buffer the card reads the
//! cameras from, the gate in front of the warp) follows chasmlol's
//! ReShade add-on (github.com/chasmlol/reflex2-framewarp-reshade, MIT),
//! which worked them out.
//!
//! A warp needs, of each frame:
//!
//! - its picture, which is what the title presents ([`present`]), and
//!   where the interface is drawn into it, the picture before that
//!   (`crate::hudless`): the picture without the interface is what is
//!   warped, and the interface is put back where it was
//!   (`crate::mvfg::interface`). Where the interface is a plane of its own
//!   (`crate::planes`) it is laid over the warped picture as always;
//! - its depth and its camera, which the upscaler dispatch gives
//!   (`crate::dlssfg::dispatched`, which copies them for the warp too);
//! - how far the look has gone on since the camera the frame was drawn
//!   with. `larp-hle`'s look hook tells what it hands to the title
//!   ([`looked`]) and what the mouse does ([`mouse_moved`]); the tick that
//!   built the frame is followed from the update thread to the frame's
//!   dispatch ([`tick_begin`], [`frame_built`], [`frame_posted`], as
//!   `crate::reflex` follows it), and the look as it stood at each tick is
//!   kept ([`aim::Ticks`]). The turn is then the look handed since the
//!   frame's tick and the mouse's motion not handed yet.
//!
//! Nothing here is taken on faith: frame by frame the camera's turn is
//! weighed against the look handed ([`aim::Trust`]), which finds how many
//! ticks late the look is in the camera and whether the look turns the
//! camera at all. An axis is warped only while it is trusted: a cutscene,
//! a camera that follows a vehicle or a pitch at its stop lose the trust
//! in a few frames and are presented as they are.
//!
//! A camera behind the player swings about the player, not about its eye:
//! the arm it swings on is fitted to how the eye moves as the camera turns
//! ([`aim::Arm`]), and the aimed camera's eye is carried along on it
//! (`LARP_FRAME_WARP_ORBIT=0`: the camera turns about its eye).
//!
//! The warp runs on a list of ours on the graphics queue, in front of the
//! present's copy, which then shows the warped picture in place of the
//! title's. In front of the list the queue waits at a gate (a fence of
//! ours): a thread of ours ([`latcher`]) is woken when the card has run
//! everything before the warp, aims again with the look as it is then,
//! writes the cameras into the buffer the card reads them from and opens
//! the gate (`LARP_FRAME_WARP_LATCH=0`: no gate; the aim is the one of the
//! present call). A gate not opened in time is opened as it is.
//!
//! Frames are warped only while nothing generates frames (`crate::dlssfg`,
//! `crate::slfg`), and not where a frame is read back at once.

mod aim;

use std::ffi::{CString, c_void};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, mpsc};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATES,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12CommandAllocator, ID3D12Fence, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT,
    DXGI_SAMPLE_DESC,
};
use windows::core::Interface;

use crate::dlss::{Map, Params, result_text, succeeded};
use crate::host::{Host, transition};

/// `NVSDK_NGX_Feature_Reserved15`: Frame Warp.
const NGX_FEATURE_FRAME_WARP: i32 = 15;
/// NVIDIA's model.
const MODEL: &str = "nvngx_latewarp.dll";

/// The state our colour copy is in between the lists that use it, and the
/// one the warped picture is in: the two the present shows it from.
const COLOUR_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
const WARPED_REST: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_COPY_SOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0);

/// Evaluations that fail in a row before the warp is given up for the run.
const FAILURES_TO_GIVE_UP: u32 = 8;
/// The mouse's motion counts only while the title asked for the look this
/// lately (as `larp-hle`'s look hook has it).
const LIVE: Duration = Duration::from_millis(100);
/// A gate is opened as it is when the card has not come to it in this time.
const GATE_MOST_MS: u32 = 250;
/// The lists of ours that may wait for the card at once.
const SLOTS: usize = 4;

static ASKED: AtomicBool = AtomicBool::new(false);
/// Whether the warp can be made ([`prepare`]): the folder its model is in,
/// or why not.
static THERE: OnceLock<Result<String, String>> = OnceLock::new();
static GAVE_UP: OnceLock<String> = OnceLock::new();

/// Asks for the warp, or for none, from any thread at any time.
pub fn ask(on: bool) {
    ASKED.store(on, Relaxed);
}

/// Whether frames are to be warped: asked for, there, and not given up.
pub fn on() -> bool {
    ASKED.load(Relaxed) && matches!(THERE.get(), Some(Ok(_))) && GAVE_UP.get().is_none()
}

fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) if matches!(v.trim(), "0" | "off" | "false" | "no") => false,
        Ok(v) if matches!(v.trim(), "1" | "on" | "true" | "yes") => true,
        _ => default,
    }
}

/// `LARP_FRAME_WARP_LATCH=0`: no gate in front of the warp.
fn latch_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag("LARP_FRAME_WARP_LATCH", true))
}

/// `LARP_FRAME_WARP_ORBIT=0`: the aimed camera turns about its eye.
fn orbit_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag("LARP_FRAME_WARP_ORBIT", true))
}

/// The folder NVIDIA's model is in: the program's own, or the model folder.
fn model_place() -> Option<String> {
    let own = std::env::current_exe().ok().and_then(|exe| exe.parent().map(std::path::Path::to_path_buf));
    let named = crate::dlss::model_folder().map(std::path::PathBuf::from);
    own.into_iter().chain(named).find(|folder| folder.join(MODEL).is_file()).map(|folder| folder.display().to_string())
}

fn available() -> Result<String, String> {
    if crate::dlss::ngx().is_none() {
        return Err("NGX is not ready (DLSS's line says why)".to_owned());
    }
    if !crate::dlssfg::camera_hooked() {
        return Err("no hook for this build (the title's viewport records): no camera".to_owned());
    }
    model_place().ok_or_else(|| {
        format!(
            "{MODEL} is neither beside larp.exe nor in the model folder ({}); the file comes with a game that has \
             Reflex 2 Frame Warp",
            crate::dlss::model_folder().as_deref().unwrap_or("none: no dlss\\ folder, LARP_DLSS_PATH unset")
        )
    })
}

/// Looks whether the warp can be made, once NGX and the camera hook are
/// set up: the line to print.
pub fn prepare() -> String {
    match THERE.get_or_init(available) {
        Ok(place) => format!(
            "Frame Warp: {MODEL} in {place}; {}",
            if ASKED.load(Relaxed) { "on" } else { "off until asked for (LARP_FRAME_WARP=1, or the menu)" }
        ),
        Err(why) => format!("Frame Warp not there: {why}"),
    }
}

/// Why the last present was not warped, or that it was.
#[derive(Clone, Copy, PartialEq)]
#[repr(u32)]
enum Stand {
    Nothing,
    Warped,
    Generating,
    NoInputs,
    NoCamera,
    NoTick,
    NoLook,
    NotTrusted,
    Format,
    Far,
}

static STAND: AtomicU32 = AtomicU32::new(Stand::Nothing as u32);

/// For the settings menu: how the warp stands; empty while it is not asked
/// for.
pub fn status() -> String {
    if !ASKED.load(Relaxed) {
        return String::new();
    }
    let text = larp_core::i18n::text;
    match THERE.get() {
        None => return text("status.fg_needs_upscaler").to_owned(),
        Some(Err(why)) => return larp_core::i18n::format("status.not_there", &[why]),
        Some(Ok(_)) => {}
    }
    if let Some(why) = GAVE_UP.get() {
        return larp_core::i18n::format("status.not_there", &[why]);
    }
    let stand = STAND.load(Relaxed);
    let key = [
        (Stand::Warped, "status.frame_warp_active"),
        (Stand::Generating, "status.frame_warp_generating"),
        (Stand::NoInputs, "status.fg_needs_upscaler"),
        (Stand::NoLook, "status.frame_warp_no_look"),
        (Stand::NotTrusted, "status.frame_warp_waiting"),
    ]
    .into_iter()
    .find(|(of, _)| *of as u32 == stand)
    .map_or("status.frame_warp_idle", |(_, key)| key);
    text(key).to_owned()
}

fn give_up(why: String) {
    if GAVE_UP.set(why.clone()).is_ok() {
        tracing::error!("Frame Warp: off for this run ({why}); the title's frames are presented as they are");
    }
}

/// What the look hook hands to the title at one call of its look function.
pub struct Look {
    /// The heading and pitch (radians) the call hands to the title in all:
    /// the title's own (its stick) and the mouse's.
    pub handed: [f32; 2],
    /// Heading and pitch (radians) a count of the mouse turns the camera
    /// by, now.
    pub rate: [f32; 2],
    /// The mouse's counts the hook still holds for the camera behind this
    /// call.
    pub waiting: [i32; 2],
    /// Whether the mouse turns the camera at this call (not while a menu
    /// or a wheel has it).
    pub live: bool,
}

struct Looks {
    /// Heading and pitch handed to the title, summed since the start.
    handed: [f64; 2],
    /// The mouse's counts ([`ARRIVED`]) that are handed out or let go.
    consumed: [i64; 2],
    rate: [f64; 2],
    live: bool,
    last: Option<Instant>,
    /// Calls since the last line of the log.
    calls: u64,
}

static LOOKS: Mutex<Looks> =
    Mutex::new(Looks { handed: [0.0; 2], consumed: [0; 2], rate: [0.0; 2], live: false, last: None, calls: 0 });
/// The mouse's counts, summed since the start.
static ARRIVED: [AtomicI64; 2] = [const { AtomicI64::new(0) }; 2];

/// Whether the look hook is listened to: the warp is asked for.
pub fn listening() -> bool {
    ASKED.load(Relaxed)
}

/// The mouse moved by these counts (raw input, while it is captured).
pub fn mouse_moved(dx: i32, dy: i32) {
    ARRIVED[0].fetch_add(i64::from(dx), Relaxed);
    ARRIVED[1].fetch_add(i64::from(dy), Relaxed);
}

/// The look hook let go of the motion it had not handed out.
pub fn mouse_dropped() {
    if listening() {
        held(&LOOKS).consumed = [ARRIVED[0].load(Relaxed), ARRIVED[1].load(Relaxed)];
    }
}

/// The title's look function returned: what it was handed.
pub fn looked(look: &Look) {
    let arrived = [ARRIVED[0].load(Relaxed), ARRIVED[1].load(Relaxed)];
    let mut looks = held(&LOOKS);
    for axis in 0..2 {
        let handed = f64::from(look.handed[axis]);
        // (A call's worth; anything else is no look.)
        if handed.is_finite() && handed.abs() < 1.0 {
            looks.handed[axis] += handed;
        }
        looks.consumed[axis] = arrived[axis] - if look.live { i64::from(look.waiting[axis]) } else { 0 };
        if look.live {
            looks.rate[axis] = f64::from(look.rate[axis]);
        }
    }
    looks.live = look.live;
    looks.last = Some(Instant::now());
    looks.calls += 1;
}

/// The look as it stands now.
fn look_now() -> aim::Now {
    let looks = held(&LOOKS);
    let live = looks.live && looks.last.is_some_and(|last| last.elapsed() < LIVE);
    let waiting = [0, 1].map(|axis| {
        if live { (ARRIVED[axis].load(Relaxed) - looks.consumed[axis]) as f64 * looks.rate[axis] } else { 0.0 }
    });
    aim::Now { handed: looks.handed, waiting }
}

/// The ticks' numbers (the first is 1), the tick being run (0: none), the
/// last one whose heaps flipped and when (microseconds, [`now_us`]), the
/// one that built a frame the render thread has not begun, and the one
/// whose frame the render thread draws.
static TICK_LAST: AtomicU64 = AtomicU64::new(0);
static TICK: AtomicU64 = AtomicU64::new(0);
static FLIPPED: AtomicU64 = AtomicU64::new(0);
static FLIPPED_AT: AtomicU64 = AtomicU64::new(0);
static BUILT: AtomicU64 = AtomicU64::new(0);
static RENDERING: AtomicU64 = AtomicU64::new(0);
static TICKS: Mutex<aim::Ticks> = Mutex::new(aim::Ticks::new());
/// Frames the render thread began with no tick's frame waiting, taken for
/// the last tick's (since the last line of the log).
static OF_THE_LAST_TICK: AtomicU64 = AtomicU64::new(0);

/// Microseconds since the first call (never 0).
fn now_us() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_micros() as u64 + 1
}

/// The title's update thread is about to run a game tick.
pub(crate) fn tick_begin() {
    if ASKED.load(Relaxed) {
        TICK.store(TICK_LAST.fetch_add(1, Relaxed) + 1, Relaxed);
    }
}

/// The game tick [`tick_begin`] opened has returned.
pub(crate) fn tick_end() {
    TICK.store(0, Relaxed);
}

/// The update thread flips the frame heaps: the tick it is in has a frame
/// for the render thread, with the look handed to the title so far.
pub(crate) fn frame_built() {
    let tick = TICK.load(Relaxed);
    if tick != 0 && FLIPPED.swap(tick, Relaxed) != tick {
        let handed = held(&LOOKS).handed;
        held(&TICKS).set(tick, handed);
        FLIPPED_AT.store(now_us(), Relaxed);
        BUILT.store(tick, Relaxed);
    }
}

/// The render thread begins a frame (`token` 0: a new one, of the tick
/// that built one last; else a record shown again, of no tick). A new
/// frame with no tick's frame waiting is taken for the last tick's while
/// ticks run (one that flipped within the last quarter of a second): were
/// that a tick off, the lag found ([`aim::Trust`]) takes it up.
pub(crate) fn frame_posted(token: u64) {
    let built = BUILT.swap(0, Relaxed);
    let tick = if token != 0 {
        0
    } else if built != 0 {
        built
    } else if ASKED.load(Relaxed) && now_us().saturating_sub(FLIPPED_AT.load(Relaxed)) < 250_000 {
        OF_THE_LAST_TICK.fetch_add(1, Relaxed);
        FLIPPED.load(Relaxed)
    } else {
        0
    };
    RENDERING.store(tick, Relaxed);
}

/// The tick that built the frame the render thread draws (0: none known).
pub(crate) fn rendering() -> u64 {
    RENDERING.load(Relaxed)
}

/// A list of ours with its allocator, the buffer the card reads its
/// warp's cameras from (mapped for the run at `cameras`), and our fence's
/// value behind its last run.
struct Slot {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    buffer: ID3D12Resource,
    cameras: usize,
    sent: u64,
}

/// NGX's feature and the map it is evaluated with.
struct Feature {
    handle: usize,
    params: usize,
    size: [u32; 2],
}

impl Drop for Feature {
    fn drop(&mut self) {
        let Some(ngx) = crate::dlss::ngx() else { return };
        let _held = crate::dlss::lock();
        // SAFETY: a feature and a map of the core's, named by no list that
        // has not run (the owner waited for our fence).
        unsafe {
            (ngx.release)(self.handle as *mut c_void);
            (ngx.destroy)(self.params as *mut Params);
        }
    }
}

/// Our copy of the frame's colour and the warped picture.
struct Pictures {
    colour: ID3D12Resource,
    warped: ID3D12Resource,
    made_for: (u32, u32, i32),
}

/// A gate for [`latcher`] to open: when our fence reaches `reached` the
/// card stands at the gate; the warp is aimed again and its cameras are
/// written to `cameras`, `buffer`'s memory; the gate fence is signalled
/// with `open`.
struct Gate {
    fence: ID3D12Fence,
    reached: u64,
    gate: ID3D12Fence,
    open: u64,
    _buffer: ID3D12Resource,
    cameras: usize,
    drawn: aim::Drawn,
    latch: aim::Latch,
    arm: aim::V3,
}

// SAFETY: host objects that are free-threaded, an address in a buffer the
// gate holds, and plain values.
unsafe impl Send for Gate {}

/// The frame before, for what is weighed between two frames.
struct Before {
    tick: u64,
    to_world: aim::M4,
}

/// Everything the warp has, under one lock, used by the thread that
/// presents.
struct Warp {
    fence: ID3D12Fence,
    /// The value last signalled on `fence`.
    sent: u64,
    gate: ID3D12Fence,
    /// The value the gate fence was last asked to reach.
    gates: u64,
    slots: Vec<Slot>,
    pictures: Option<Arc<Pictures>>,
    feature: Option<Feature>,
    /// The size a feature could not be made for: not asked again.
    refused: Option<[u32; 2]>,
    /// Things lists of ours name, each until our fence passes its value;
    /// then until every submission of then has run (the present's copy
    /// reads the warped picture behind our list).
    retiring: Vec<(u64, Box<dyn std::any::Any>)>,
    before: Option<Before>,
    trust: aim::Trust,
    /// By lag, since the last line of the log: the sums of the heading the
    /// camera turned by times the heading looked, and of the heading
    /// looked squared (their quotient is how much of the look the camera
    /// turns by).
    turned_by_looked: [[f64; 2]; aim::LAGS],
    arm: aim::Arm,
    failures: u32,
    frame: u32,
    latcher: Option<mpsc::Sender<Gate>>,
}

// SAFETY: host objects that are free-threaded, used by whoever holds the
// lock, and plain values.
unsafe impl Send for Warp {}

static WARP: Mutex<Option<Warp>> = Mutex::new(None);

// Since the last line of the log: presents warped, and those not, by why.
static WARPED: AtomicU64 = AtomicU64::new(0);
static NOT: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
static FAILED: AtomicU64 = AtomicU64::new(0);
static WITH_INTERFACE: AtomicU64 = AtomicU64::new(0);
/// Gates opened with a new aim, opened late as they were, and the longest
/// turn (microradians) a warp was aimed by.
static LATCHED: AtomicU64 = AtomicU64::new(0);
static FORCED: AtomicU64 = AtomicU64::new(0);
static TURN_MOST: AtomicU64 = AtomicU64::new(0);

fn not(why: Stand) -> Option<ID3D12Resource> {
    NOT[why as usize].fetch_add(1, Relaxed);
    STAND.store(why as u32, Relaxed);
    None
}

impl Warp {
    fn new(host: &Host) -> Option<Warp> {
        // SAFETY: plain object creation.
        let (fence, gate) = unsafe {
            (
                host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok()?,
                host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok()?,
            )
        };
        let latcher = latch_wanted()
            .then(|| {
                let (sender, receiver) = mpsc::channel::<Gate>();
                std::thread::Builder::new().name("larp-frame-warp".into()).spawn(move || latcher(&receiver)).ok()?;
                Some(sender)
            })
            .flatten();
        Some(Warp {
            fence,
            sent: 0,
            gate,
            gates: 0,
            slots: Vec::new(),
            pictures: None,
            feature: None,
            refused: None,
            retiring: Vec::new(),
            before: None,
            trust: aim::Trust::default(),
            turned_by_looked: [[0.0; 2]; aim::LAGS],
            arm: aim::Arm::new(),
            failures: 0,
            frame: 0,
            latcher,
        })
    }

    /// Lets go of what the lists that have run named.
    fn retire_finished(&mut self) {
        // SAFETY: our fence.
        let finished = unsafe { self.fence.GetCompletedValue() };
        let mut i = 0;
        while i < self.retiring.len() {
            if self.retiring[i].0 <= finished {
                crate::host::retire(self.retiring.swap_remove(i).1);
            } else {
                i += 1;
            }
        }
    }

    /// Keeps `thing` until the list of ours run last has finished.
    fn retire(&mut self, thing: Box<dyn std::any::Any>) {
        self.retiring.push((self.sent, thing));
    }

    /// A slot whose list's last run has finished: one there is, or a new
    /// one while there are fewer than [`SLOTS`].
    fn slot(&mut self, host: &Host) -> Option<usize> {
        // SAFETY: our fence.
        let finished = unsafe { self.fence.GetCompletedValue() };
        if let Some(i) = self.slots.iter().position(|s| s.sent <= finished) {
            return Some(i);
        }
        if self.slots.len() >= SLOTS {
            return None;
        }
        // SAFETY: plain object creation; the buffer stays mapped while it
        // lives.
        let made = unsafe {
            (|| -> windows::core::Result<Slot> {
                let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: 256,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: D3D12_RESOURCE_FLAG_NONE,
                    ..Default::default()
                };
                let mut buffer: Option<ID3D12Resource> = None;
                host.device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )?;
                let buffer = buffer.ok_or_else(windows::core::Error::empty)?;
                let mut cameras = std::ptr::null_mut();
                buffer.Map(0, None, Some(&mut cameras))?;
                Ok(Slot { allocator, list, buffer, cameras: cameras as usize, sent: 0 })
            })()
        };
        match made {
            Ok(slot) => {
                self.slots.push(slot);
                Some(self.slots.len() - 1)
            }
            Err(e) => {
                tracing::warn!(error = %e, "Frame Warp: no host list");
                None
            }
        }
    }

    /// Our pictures for a frame of this size and format.
    fn pictures_for(&mut self, size: [u32; 2], format: DXGI_FORMAT) -> Option<Arc<Pictures>> {
        let key = (size[0], size[1], format.0);
        if let Some(p) = self.pictures.as_ref().filter(|p| p.made_for == key) {
            return Some(p.clone());
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let colour = crate::dlssfg::texture(&D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..desc }, COLOUR_REST)?;
        let warped = crate::dlssfg::texture(&desc, WARPED_REST)?;
        let made = Arc::new(Pictures { colour, warped, made_for: key });
        if let Some(old) = self.pictures.replace(made.clone()) {
            self.retire(Box::new(old));
        }
        Some(made)
    }

    /// A warp failed, for `why`: the frame is presented as it is, and
    /// after enough of them in a row the warp is given up.
    fn failed(&mut self, why: String) -> Option<ID3D12Resource> {
        FAILED.fetch_add(1, Relaxed);
        self.failures += 1;
        if self.failures >= FAILURES_TO_GIVE_UP {
            give_up(format!("{} warps in a row failed, the last one so: {why}", self.failures));
        } else {
            tracing::warn!("Frame Warp: {why}; the frame is presented as it is");
        }
        not(Stand::Nothing)
    }

    /// Waits until every list of ours has run (bounded: a removed device
    /// never signals).
    fn wait(&self) {
        let until = Instant::now() + Duration::from_secs(2);
        // SAFETY: our fence.
        while unsafe { self.fence.GetCompletedValue() } < self.sent && Instant::now() < until {
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    /// The frame of `tick` was drawn with the camera `to_world`: weighed
    /// against the frame before, for whether the look turns the camera and
    /// what the camera swings about.
    fn weigh(&mut self, tick: u64, to_world: &aim::M4) {
        if let Some(before) = &self.before {
            if tick > before.tick && tick - before.tick < 8 {
                let (was, is) = (aim::bearing(&before.to_world), aim::bearing(to_world));
                // Near straight up or down a heading says nothing.
                let level = was[1].abs() < 1.3 && is[1].abs() < 1.3;
                let turned = [if level { aim::wrap(is[0] - was[0]) } else { 0.0 }, is[1] - was[1]];
                let ticks = held(&TICKS);
                let handed: [Option<[f64; 2]>; aim::LAGS] = std::array::from_fn(|lag| {
                    let lag = lag as u64;
                    let (a, b) = (ticks.at(tick.checked_sub(lag)?)?, ticks.at(before.tick.checked_sub(lag)?)?);
                    Some([if level { a[0] - b[0] } else { 0.0 }, a[1] - b[1]])
                });
                drop(ticks);
                for (sums, handed) in self.turned_by_looked.iter_mut().zip(&handed) {
                    if let Some(looked) = handed {
                        sums[0] += turned[0] * looked[0];
                        sums[1] += looked[0] * looked[0];
                    }
                }
                self.trust.weigh(turned, &handed);
                if tick == before.tick + 1 {
                    self.arm.step(&before.to_world, to_world);
                } else {
                    self.arm.broken();
                }
            } else if tick != before.tick {
                // Ticks from another time: nothing of before holds.
                self.trust.clear();
                self.arm.broken();
            }
        }
        self.before = Some(Before { tick, to_world: *to_world });
    }
}

impl Drop for Warp {
    fn drop(&mut self) {
        // No gate is left that writes to a slot's buffer once our fence has
        // passed them all; the buffers go with the slots.
        self.wait();
        // The present's copy may still read the warped picture.
        if let Some(pictures) = self.pictures.take() {
            crate::host::retire(pictures);
        }
        for (_, thing) in self.retiring.drain(..) {
            crate::host::retire(thing);
        }
    }
}

/// Writes a warp's cameras where the card reads them.
///
/// # Safety
/// `cameras` is the mapped memory of a slot's buffer (256 bytes), live.
unsafe fn write_cameras(cameras: usize, buffer: &[f32; 32]) {
    // SAFETY: the caller's promise; upload memory takes any bytes.
    unsafe { std::ptr::copy_nonoverlapping(buffer.as_ptr(), cameras as *mut f32, 32) };
}

/// The thread that opens the gates: for each, in the order they were put
/// on the queue, it waits until the card stands at it, aims the warp again
/// and opens it.
fn latcher(gates: &mpsc::Receiver<Gate>) {
    use windows::Win32::System::Threading::{
        CreateEventW, GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL, WaitForSingleObject,
    };
    // SAFETY: plain calls on this thread; the event lives for the run.
    let event = unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
        CreateEventW(None, false, false, None)
    };
    while let Ok(gate) = gates.recv() {
        let until = Instant::now() + Duration::from_millis(u64::from(GATE_MOST_MS));
        // SAFETY: a live fence and our event.
        let mut at_gate = unsafe { gate.fence.GetCompletedValue() } >= gate.reached;
        if !at_gate
            && let Ok(event) = &event
            // SAFETY: as above.
            && unsafe { gate.fence.SetEventOnCompletion(gate.reached, *event) }.is_ok()
        {
            // (The event may still be set for a gate given up before: the
            // fence says whether this one is reached.)
            loop {
                let left = until.saturating_duration_since(Instant::now()).as_millis() as u32;
                // SAFETY: as above.
                at_gate = unsafe {
                    if left != 0 {
                        let _ = WaitForSingleObject(*event, left);
                    }
                    gate.fence.GetCompletedValue() >= gate.reached
                };
                if at_gate || left == 0 {
                    break;
                }
            }
        }
        if at_gate {
            let target = aim::turn(&gate.latch, &look_now())
                .map_or(gate.drawn.to_world, |turn| aim::turned(&gate.drawn.to_world, turn, gate.arm));
            // SAFETY: the gate holds the buffer; the card reads it only
            // behind the gate.
            unsafe { write_cameras(gate.cameras, &aim::cameras(&gate.drawn, &target).buffer) };
            LATCHED.fetch_add(1, Relaxed);
        } else {
            FORCED.fetch_add(1, Relaxed);
        }
        // SAFETY: our gate fence; values go up in the order of the gates.
        let _ = unsafe { gate.gate.Signal(gate.open) };
    }
}

/// The names of a texture's part, as the runtime looks them up.
struct Subrect {
    names: [CString; 4],
}

fn subrects() -> &'static [Subrect; 6] {
    static NAMES: OnceLock<[Subrect; 6]> = OnceLock::new();
    NAMES.get_or_init(|| {
        ["HudlessColor", "Depth", "Output", "Backbuffer", "UIColorAlpha", "NoWarpMask"].map(|key| Subrect {
            names: ["Subrect.Base.X", "Subrect.Base.Y", "Subrect.Width", "Subrect.Height"]
                .map(|part| CString::new(format!("Latewarp.{key}.{part}")).unwrap_or_default()),
        })
    })
}

/// Makes NGX's feature on `list` for pictures of `size`.
fn make_feature(list: &ID3D12GraphicsCommandList, size: [u32; 2]) -> Option<Feature> {
    let ngx = crate::dlss::ngx()?;
    let _held = crate::dlss::lock();
    let mut params = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { (ngx.allocate)(&mut params) };
    if !succeeded(result) || params.is_null() {
        tracing::error!(result = %result_text(result), "Frame Warp: no parameter map");
        return None;
    }
    let map = Map { params, layout: ngx.layout };
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"Latewarp.Output.Width", size[0]);
    map.set_u32(c"Latewarp.Output.Height", size[1]);
    let mut handle = std::ptr::null_mut();
    // SAFETY: an open list of ours, a map of the core's and its out pointer.
    let result = unsafe { (ngx.create)(list.as_raw(), NGX_FEATURE_FRAME_WARP, params, &mut handle) };
    if !succeeded(result) || handle.is_null() {
        // SAFETY: a map from `allocate`.
        unsafe { (ngx.destroy)(params) };
        tracing::error!(
            result = %result_text(result),
            size = format_args!("{}x{}", size[0], size[1]),
            "Frame Warp: NVIDIA's feature (NGX 15, {MODEL}) could not be made; the title's frames are presented as \
             they are"
        );
        return None;
    }
    tracing::info!(size = format_args!("{}x{}", size[0], size[1]), "Frame Warp: NVIDIA's feature (NGX 15) made");
    Some(Feature { handle: handle as usize, params: params as usize, size })
}

/// What one evaluation is told.
struct Evaluation<'a> {
    feature: &'a Feature,
    /// The picture that is warped.
    colour: &'a ID3D12Resource,
    depth: &'a ID3D12Resource,
    output: &'a ID3D12Resource,
    /// The part of the depth texture the frame uses.
    depth_size: [u32; 2],
    depth_inverted: bool,
    cameras: &'a aim::Cameras,
    /// The buffer the card reads the cameras from when it runs the warp,
    /// in place of those given here.
    buffer: Option<&'a ID3D12Resource>,
    frame: u32,
}

/// Evaluates the feature on `list`; the result code.
fn evaluate(list: &ID3D12GraphicsCommandList, e: &Evaluation) -> u32 {
    let Some(ngx) = crate::dlss::ngx() else { return 0xBAD0_0000 };
    let map = Map { params: e.feature.params as *mut Params, layout: ngx.layout };
    let size = e.feature.size;
    let _held = crate::dlss::lock();
    map.set_resource(c"Latewarp.Backbuffer", std::ptr::null_mut());
    map.set_resource(c"Latewarp.HudlessColor", e.colour.as_raw());
    map.set_resource(c"Latewarp.UIColorAlpha", std::ptr::null_mut());
    map.set_resource(c"Depth", e.depth.as_raw());
    map.set_resource(c"MotionVectors", std::ptr::null_mut());
    map.set_resource(c"Latewarp.NoWarpMask", std::ptr::null_mut());
    map.set_resource(c"Output", e.output.as_raw());
    for (subrect, part) in subrects().iter().zip([size, e.depth_size, size, size, size, [0, 0]]) {
        map.set_u32(&subrect.names[0], 0);
        map.set_u32(&subrect.names[1], 0);
        map.set_u32(&subrect.names[2], part[0]);
        map.set_u32(&subrect.names[3], part[1]);
    }
    map.set_pointer(c"Latewarp.MatrixBuffer", e.buffer.map_or(std::ptr::null(), |b| b.as_raw().cast_const()));
    map.set_pointer(c"Latewarp.WorldToViewMatrix", e.cameras.target_from_world.as_ptr().cast());
    map.set_pointer(c"Latewarp.ViewToClipMatrix", e.cameras.to_clip.as_ptr().cast());
    map.set_pointer(c"Latewarp.PrevRenderedWorldToViewMatrix", e.cameras.drawn_from_world.as_ptr().cast());
    map.set_pointer(c"Latewarp.PrevRenderedViewToClipMatrix", e.cameras.to_clip.as_ptr().cast());
    map.set_u32(c"Latewarp.DepthInverted", u32::from(e.depth_inverted));
    map.set_u32(c"Latewarp.EvalFlags", 0);
    map.set_u32(c"Latewarp.UsePremultiplyUIAlpha", 0);
    map.set_u32(c"Latewarp.IsRenderedFrame", 0);
    map.set_u32(c"Latewarp.FrameID", e.frame);
    // SAFETY: an open list of ours, a live feature and its map; the
    // cameras the map points to live until the call returns, which copies
    // them.
    unsafe { (ngx.evaluate)(list.as_raw(), e.feature.handle as *const c_void, map.params, std::ptr::null()) }
}

/// The formats the warped picture can be written in.
fn written(format: DXGI_FORMAT) -> bool {
    [DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT].contains(&format)
}

/// Nothing of this present is warped (`generating`: frame generation
/// shows it; else it is read back at once): the frames before are not what
/// the next is weighed against.
pub(crate) fn passed(generating: bool) {
    let mut slot = held(&WARP);
    if generating {
        if ASKED.load(Relaxed) {
            let _ = not(Stand::Generating);
        }
        // Nothing of ours is kept while frames are generated.
        if let Some(warp) = slot.take() {
            drop(warp);
            tracing::info!("Frame Warp: stands aside while frames are generated");
        }
    } else if let Some(warp) = slot.as_mut() {
        warp.before = None;
        warp.arm.broken();
    }
}

/// The title presents `shown` (a title texture's host copy of `size`, read
/// as `format`); `hudless` is the same before the interface was drawn into
/// it, where it was (`crate::hudless`). Some: the picture warped to where
/// the look is now, a texture of ours of the same size and format, written
/// by a list of ours already on the graphics queue: the caller shows it in
/// place of `shown`'s. None: the caller shows `shown` as it always did.
pub(crate) fn present(
    host: &Host,
    shown: &crate::resource::HostTexture,
    hudless: Option<&ID3D12Resource>,
    size: [u32; 2],
    format: DXGI_FORMAT,
) -> Option<ID3D12Resource> {
    if crate::dlssfg::generated_each() != 0 {
        // A frame the generator stepped aside for: its inputs are taken.
        passed(true);
        return None;
    }
    let mut slot = held(&WARP);
    if !on() {
        if let Some(warp) = slot.take() {
            drop(warp);
            // What the dispatches gathered for the warp alone.
            crate::dlssfg::forget_unless_generating();
            tracing::info!("Frame Warp: off; the title's frames are presented as they are");
        }
        return None;
    }
    let _zone = larp_tracy::zone!("Frame Warp: present");
    let inputs = crate::dlssfg::take_submitted();
    if slot.is_none() {
        let Some(made) = Warp::new(host) else {
            give_up("no fence".to_owned());
            return None;
        };
        tracing::info!(
            gate = made.latcher.is_some(),
            orbit = orbit_wanted(),
            "Frame Warp: on; the title's frames are turned to where the look is at their present"
        );
        *slot = Some(made);
    }
    let warp = slot.as_mut()?;
    warp.retire_finished();
    report(warp);
    let Some(inputs) = inputs else {
        warp.before = None;
        return not(Stand::NoInputs);
    };
    let Some(view) = inputs.view() else {
        warp.before = None;
        return not(Stand::NoCamera);
    };
    if inputs.tick == 0 {
        // A frame of no tick (a menu, a record shown again): nothing says
        // what look its camera has in it.
        warp.before = None;
        warp.arm.broken();
        return not(Stand::NoTick);
    }
    let drawn = aim::Drawn {
        to_world: view.to_world,
        from_world: view.from_world,
        to_clip: view.to_clip,
        from_clip: view.from_clip,
    };
    warp.weigh(inputs.tick, &drawn.to_world);
    if held(&LOOKS).last.is_none() {
        return not(Stand::NoLook);
    }
    let signs = warp.trust.signs();
    if signs == [0.0, 0.0] {
        return not(Stand::NotTrusted);
    }
    let Some(base) = inputs.tick.checked_sub(warp.trust.lag() as u64).and_then(|tick| held(&TICKS).at(tick)) else {
        return not(Stand::NoTick);
    };
    if !written(format) || warp.refused == Some(size) {
        return not(Stand::Format);
    }
    let latch = aim::Latch { base, signs, pitch: aim::bearing(&drawn.to_world)[1] };
    let arm = if orbit_wanted() { warp.arm.arm() } else { [0.0; 3] };
    let Some(turn) = aim::turn(&latch, &look_now()) else {
        return not(Stand::Far);
    };
    TURN_MOST.fetch_max((turn[0].hypot(turn[1]) * 1e6) as u64, Relaxed);
    let cameras = aim::cameras(&drawn, &aim::turned(&drawn.to_world, turn, arm));
    let pictures = warp.pictures_for(size, format)?;
    let Some(index) = warp.slot(host) else {
        return not(Stand::Nothing);
    };
    // The picture without the interface, where it fits the picture; the
    // interface is put back over the warped one.
    let hudless = hudless.filter(|h| {
        // SAFETY: a live resource.
        let d = unsafe { h.GetDesc() };
        (d.Width as u32, d.Height, d.Format) == (size[0], size[1], format) && crate::mvfg::interface_ready()
    });
    if warp.feature.as_ref().is_some_and(|f| f.size != size)
        && let Some(old) = warp.feature.take()
    {
        // No list that names it may still run when it is released.
        warp.wait();
        drop(old);
    }
    let gated = warp.latcher.is_some();
    let frame = warp.frame.wrapping_add(1);
    warp.frame = frame;
    let own = &warp.slots[index];
    let mut feature = warp.feature.take();
    let mut failure: Option<String> = None;
    // SAFETY: the slot's list, whose last run has finished, recorded and
    // closed here; the title's texture read where its layout holds a
    // copy's read or bracketed to where one does; our pictures, the depth
    // copy and the picture without the interface in their states of rest,
    // which they are left in; the slot's buffer, mapped.
    let recorded = unsafe {
        (|| -> windows::core::Result<()> {
            own.allocator.Reset()?;
            own.list.Reset(&own.allocator, None)?;
            let list = &own.list;
            if feature.is_none() {
                feature = make_feature(list, size);
            }
            if let Some(made) = &feature {
                let (read, unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE);
                crate::barriers::record_textures(list, &read);
                list.ResourceBarrier(&[transition(&pictures.colour, COLOUR_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
                list.CopyResource(&pictures.colour, &shown.texture);
                crate::barriers::record_textures(list, &unread);
                let mut to = vec![
                    transition(&pictures.colour, D3D12_RESOURCE_STATE_COPY_DEST, COLOUR_REST),
                    transition(&pictures.warped, WARPED_REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                ];
                let mut back = vec![transition(&pictures.warped, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, WARPED_REST)];
                if let Some(hudless) = hudless {
                    to.push(transition(hudless, D3D12_RESOURCE_STATE_COPY_DEST, COLOUR_REST));
                    back.push(transition(hudless, COLOUR_REST, D3D12_RESOURCE_STATE_COPY_DEST));
                }
                list.ResourceBarrier(&to);
                write_cameras(own.cameras, &cameras.buffer);
                let result = evaluate(
                    list,
                    &Evaluation {
                        feature: made,
                        colour: hudless.unwrap_or(&pictures.colour),
                        depth: inputs.depth(),
                        output: &pictures.warped,
                        depth_size: inputs.render,
                        depth_inverted: inputs.depth_inverted,
                        cameras: &cameras,
                        buffer: gated.then_some(&own.buffer),
                        frame,
                    },
                );
                if !succeeded(result) {
                    failure = Some(format!("an evaluation returned {}", result_text(result)));
                } else if let Some(hudless) = hudless {
                    match crate::mvfg::interface(
                        list,
                        &pictures.colour,
                        hudless,
                        std::slice::from_ref(&pictures.warped),
                        size,
                        format,
                    ) {
                        Ok(()) => {
                            WITH_INTERFACE.fetch_add(1, Relaxed);
                        }
                        Err(why) => {
                            static SAID: AtomicBool = AtomicBool::new(false);
                            if !SAID.swap(true, Relaxed) {
                                tracing::warn!("Frame Warp: the interface is not put back ({why}; said once)");
                            }
                        }
                    }
                }
                list.ResourceBarrier(&back);
            }
            own.list.Close()
        })()
    };
    if let Err(e) = &recorded {
        // The list is not run: nothing of it happened.
        warp.feature = feature;
        return warp.failed(format!("the list could not be recorded ({e})"));
    } else if feature.is_none() {
        // A refusal does not change by asking again.
        warp.refused = Some(size);
        give_up(format!("NVIDIA's feature could not be made for {}x{} (the log says with what result)", size[0], size[1]));
        return not(Stand::Nothing);
    }
    warp.feature = feature;
    // The gate, where one is kept: our fence says when the card stands at
    // it, and the thread that opens it is told before the queue is. A list
    // whose evaluation failed runs all the same, at no gate (it may be the
    // one the feature was made on, and it leaves every texture as it
    // found it); its picture is not shown.
    let gate = warp.latcher.as_ref().filter(|_| failure.is_none()).map(|_| (warp.sent + 1, warp.gates + 1));
    let after = warp.sent + if gate.is_some() { 2 } else { 1 };
    if let (Some((reached, open)), Some(latcher)) = (gate, &warp.latcher) {
        let told = latcher.send(Gate {
            fence: warp.fence.clone(),
            reached,
            gate: warp.gate.clone(),
            open,
            _buffer: own.buffer.clone(),
            cameras: own.cameras,
            drawn,
            latch,
            arm,
        });
        if told.is_err() {
            // The thread is gone: its gates would never open.
            // SAFETY: our gate fence.
            let _ = unsafe { warp.gate.Signal(open) };
        }
    }
    let ran = host.run_own_gated(
        &own.list,
        &warp.fence,
        after,
        gate.map(|(reached, open)| (reached, &warp.gate, open)),
    );
    if let Some((_, open)) = gate {
        warp.gates = open;
    }
    match ran {
        Ok(()) => {
            warp.sent = after;
            warp.slots[index].sent = after;
            // What the list names besides our own, until it has run.
            warp.retire(Box::new((inputs.copies(), shown.texture.clone(), hudless.cloned(), pictures.clone())));
            if let Some(why) = failure {
                return warp.failed(why);
            }
            warp.failures = 0;
            WARPED.fetch_add(1, Relaxed);
            STAND.store(Stand::Warped as u32, Relaxed);
            Some(pictures.warped.clone())
        }
        Err(e) => {
            // What reached the queue of it waits at no gate for long: the
            // thread opens the gate whether or not the card comes to it.
            tracing::warn!(error = %e, "Frame Warp: a list of ours did not run");
            // SAFETY: our fence; nothing behind a signal that was not made.
            warp.sent = warp.sent.max(unsafe { warp.fence.GetCompletedValue() });
            not(Stand::Nothing)
        }
    }
}

/// Every ten seconds while the warp is on: how it stands.
fn report(warp: &mut Warp) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    {
        let mut last = held(&LAST);
        let now = Instant::now();
        if last.is_some_and(|at| now.duration_since(at) < Duration::from_secs(10)) {
            return;
        }
        if last.replace(now).is_none() {
            return;
        }
    }
    let take = |counter: &AtomicU64| counter.swap(0, Relaxed);
    let not_of = |why: Stand| take(&NOT[why as usize]);
    let arm = warp.arm.arm();
    let gains = std::mem::take(&mut warp.turned_by_looked).map(|[by, squared]| {
        if squared > 1e-9 { format!("{:.2}", by / squared) } else { "-".to_owned() }
    });
    let (looks, live) = {
        let mut looks = held(&LOOKS);
        (std::mem::take(&mut looks.calls), looks.live)
    };
    tracing::info!(
        warped = take(&WARPED),
        with_interface_put_back = take(&WITH_INTERFACE),
        failed = take(&FAILED),
        not_trusted = not_of(Stand::NotTrusted),
        no_inputs = not_of(Stand::NoInputs),
        no_camera = not_of(Stand::NoCamera),
        no_tick = not_of(Stand::NoTick),
        no_look = not_of(Stand::NoLook),
        too_far = not_of(Stand::Far),
        format = not_of(Stand::Format),
        generating = not_of(Stand::Generating),
        other = not_of(Stand::Nothing),
        gates_aimed_again = take(&LATCHED),
        gates_opened_late = take(&FORCED),
        longest_turn_mrad = take(&TURN_MOST) as f64 / 1000.0,
        lag_ticks = warp.trust.lag(),
        trust_by_lag_heading_pitch = ?warp.trust.scores(),
        trust_on = aim::TRUST_ON,
        trust_most = aim::TRUST_MOST,
        camera_turn_per_look_by_lag = ?gains,
        frames_of_the_last_tick = take(&OF_THE_LAST_TICK),
        arm_right_up_back = format_args!("{:.2} {:.2} {:.2}", arm[0], arm[1], arm[2]),
        arm_fits_taken = std::mem::take(&mut warp.arm.taken),
        arm_fits_let_go = std::mem::take(&mut warp.arm.let_go),
        look_calls = looks,
        mouse_live = live,
        last_tick = TICK_LAST.load(Relaxed),
        "Frame Warp: last ten seconds"
    );
}

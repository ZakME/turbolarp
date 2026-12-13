//! NVIDIA Reflex 2 Frame Warp: at the title's present its picture is
//! turned to where the mouse or the stick aims by then, so the look shows a
//! frame or more sooner than the title draws it. Off until asked for
//! ([`ask`]: `LARP_FRAME_WARP=1`, or `2` for the pictures frame generation
//! shows as well, or the layer's menu).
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
//!   frame's tick and what is not handed yet: the mouse's motion that
//!   waits, or, of a stick, which the title reads itself, the turn it goes
//!   on making at the rate of the last look ([`aim::coasted`];
//!   `LARP_FRAME_WARP_STICK=0`: none).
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
//! A frame is not warped where it is read back at once, and at level 1
//! not while frames are generated. At level 2 the pictures `crate::dlssfg`
//! shows are warped as each is shown, on its lists ([`Lent`]): the
//! frame's own from its camera, a generated one from the camera its share
//! of the way between the two frames' cameras ([`aim::between`]), both to
//! the look of that moment (no gate there: the aim is the one of the show).
//! Where the interface is drawn into the title's picture, the generator is
//! then given the frame without it, and it is put back over every picture.
//! NVIDIA does not offer the warp with frame generation; Streamline's
//! (`crate::slfg`) makes its pictures out of our sight, and none is warped.

mod aim;
mod edge;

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

/// What is asked for: 0 nothing, 1 the warp of the title's frames, 2 that
/// of the pictures frame generation shows as well.
static ASKED: AtomicU32 = AtomicU32::new(0);
/// Whether the warp can be made ([`prepare`]): the folder its model is in,
/// or why not.
static THERE: OnceLock<Result<String, String>> = OnceLock::new();
static GAVE_UP: OnceLock<String> = OnceLock::new();

/// Asks for the warp of the title's frames (`level` 1), of those and the
/// pictures frame generation shows (2), or for none (0), from any thread at
/// any time.
pub fn ask(level: u32) {
    ASKED.store(level.min(2), Relaxed);
}

fn asked() -> bool {
    ASKED.load(Relaxed) != 0
}

/// Whether frames are to be warped: asked for, there, and not given up.
pub fn on() -> bool {
    asked() && matches!(THERE.get(), Some(Ok(_))) && GAVE_UP.get().is_none()
}

/// Whether the pictures frame generation shows are warped too
/// (`crate::dlssfg`, which then does the warping: [`Lent`]).
pub(crate) fn with_generated() -> bool {
    ASKED.load(Relaxed) >= 2 && on()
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

/// `LARP_FRAME_WARP_STICK=0`: a stick's turn is not carried on past the
/// title's last look.
fn stick_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag("LARP_FRAME_WARP_STICK", true))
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
            match ASKED.load(Relaxed) {
                0 => "off until asked for (LARP_FRAME_WARP=1, or the menu)",
                1 => "on",
                _ => "on, for generated frames too",
            }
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
    if !asked() {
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
    /// What the last call handed, and the seconds it came after the call
    /// before it: the rate a stick turns at ([`aim::coasted`]).
    step: [f64; 2],
    took: f64,
    /// Calls since the last line of the log.
    calls: u64,
}

static LOOKS: Mutex<Looks> = Mutex::new(Looks {
    handed: [0.0; 2],
    consumed: [0; 2],
    rate: [0.0; 2],
    live: false,
    last: None,
    step: [0.0; 2],
    took: 0.0,
    calls: 0,
});
/// The mouse's counts, summed since the start.
static ARRIVED: [AtomicI64; 2] = [const { AtomicI64::new(0) }; 2];

/// Whether the look hook is listened to: the warp is asked for.
pub fn listening() -> bool {
    asked()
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
    let now = Instant::now();
    let mut looks = held(&LOOKS);
    looks.took = looks.last.map_or(0.0, |last| now.duration_since(last).as_secs_f64());
    for axis in 0..2 {
        let handed = f64::from(look.handed[axis]);
        // (A call's worth; anything else is no look.)
        let handed = if handed.is_finite() && handed.abs() < 1.0 { handed } else { 0.0 };
        looks.handed[axis] += handed;
        looks.step[axis] = handed;
        looks.consumed[axis] = arrived[axis] - if look.live { i64::from(look.waiting[axis]) } else { 0 };
        if look.live {
            looks.rate[axis] = f64::from(look.rate[axis]);
        }
    }
    looks.live = look.live;
    looks.last = Some(now);
    looks.calls += 1;
}

/// The look as it stands now: what the title was handed, and what it has
/// not been handed yet. Of a mouse that is the motion that waits for the
/// next look; of a stick, which the title reads itself, the turn it goes
/// on making at the rate of the last look.
fn look_now() -> aim::Now {
    let looks = held(&LOOKS);
    let since = looks.last.map(|last| last.elapsed()).filter(|since| *since < LIVE);
    let waiting = match since {
        Some(_) if looks.live => {
            [0, 1].map(|axis| (ARRIVED[axis].load(Relaxed) - looks.consumed[axis]) as f64 * looks.rate[axis])
        }
        Some(since) if stick_wanted() => aim::coasted(looks.step, looks.took, since.as_secs_f64()),
        _ => [0.0; 2],
    };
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
    if asked() {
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
    } else if asked() && now_us().saturating_sub(FLIPPED_AT.load(Relaxed)) < 250_000 {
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

/// What is found out frame by frame, whoever shows the frames (the title's
/// present here, or frame generation): whether the look turns the camera,
/// and what the camera swings about.
struct Aiming {
    before: Option<Before>,
    trust: aim::Trust,
    /// By lag, since the last line of the log: the sums of the heading the
    /// camera turned by times the heading looked, and of the heading
    /// looked squared (their quotient is how much of the look the camera
    /// turns by).
    turned_by_looked: [[f64; 2]; aim::LAGS],
    arm: aim::Arm,
}

static AIMING: Mutex<Option<Aiming>> = Mutex::new(None);

/// Runs `with` on what is found out so far.
fn aiming<R>(with: impl FnOnce(&mut Aiming) -> R) -> R {
    with(held(&AIMING).get_or_insert_with(|| Aiming {
        before: None,
        trust: aim::Trust::default(),
        turned_by_looked: [[0.0; 2]; aim::LAGS],
        arm: aim::Arm::new(),
    }))
}

/// The next frame is not weighed against the one before: frames between
/// them were not seen.
fn forget_before() {
    aiming(|a| {
        a.before = None;
        a.arm.broken();
    });
}

impl Aiming {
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

/// A frame's aim: the camera it was drawn with and what its pictures are
/// turned by, whenever each is shown.
#[derive(Clone, Copy)]
pub(crate) struct Aimed {
    drawn: aim::Drawn,
    latch: aim::Latch,
    arm: aim::V3,
}

/// The frame a tick built (`tick`; 0: none known) with the camera `view` is
/// presented: weighed against the one before, and its aim, or why it has
/// none.
fn aimed(tick: u64, view: &crate::dlssfg::View) -> Result<Aimed, Stand> {
    if tick == 0 {
        // A frame of no tick (a menu, a record shown again): nothing says
        // what look its camera has in it.
        forget_before();
        return Err(Stand::NoTick);
    }
    let drawn = aim::Drawn {
        to_world: view.to_world,
        from_world: view.from_world,
        to_clip: view.to_clip,
        from_clip: view.from_clip,
    };
    let (signs, lag, arm) = aiming(|a| {
        a.weigh(tick, &drawn.to_world);
        (a.trust.signs(), a.trust.lag() as u64, a.arm.arm())
    });
    if held(&LOOKS).last.is_none() {
        return Err(Stand::NoLook);
    }
    if signs == [0.0, 0.0] {
        return Err(Stand::NotTrusted);
    }
    let Some(base) = tick.checked_sub(lag).and_then(|tick| held(&TICKS).at(tick)) else {
        return Err(Stand::NoTick);
    };
    Ok(Aimed {
        drawn,
        latch: aim::Latch { base, signs, pitch: aim::bearing(&drawn.to_world)[1] },
        arm: if orbit_wanted() { arm } else { [0.0; 3] },
    })
}

/// What a warp is made with. Without a file, as measured on a card
/// (2026-12-12, a pad, 27 frames a second generated to 106): with frame
/// generation a quarter of the turn and the camera turned where it stands
/// (the whole turn was 16 degrees and tore the picture; the eye carried on
/// an arm needs the depth of each picture, and a generated one has only
/// its frame's: holes in the player and a second player); a frame's own
/// picture alone, the whole turn on the arm, as before. Either way the
/// runtime is told each picture is a rendered frame
/// (`Latewarp.IsRenderedFrame`): it then fills the edge a turn brings into
/// view itself, where without it left the unturned frame there (a second
/// stop sign beside the first). Our own smear of that edge ([`edge`]) is
/// kept for a trial, off.
///
/// `warp.txt` in `LARP_FG_DUMP`'s folder gives them for a trial (re-read
/// twice a second; numbers left out stay as above): the most a picture is
/// turned by (radians; 0: no limit below [`aim::FAR`], beyond which nothing
/// is warped), what the turn is multiplied by, whether the eye is carried
/// on the fitted arm (0: turned where it stands), whether what the title
/// has not been handed yet counts (the waiting mouse, a stick's coasting),
/// how far the made-up edge is smeared ([`edge`]; 0: left as the runtime
/// makes it), `Latewarp.IsRenderedFrame`, `Latewarp.EvalFlags`.
/// And while a file `warplog` is there, a line for each picture into
/// `warp.csv`: time (us), share, the frame's base look, the look handed,
/// the look waiting, the turn made, the drawn heading and pitch, the arm.
struct Tune {
    read: Instant,
    given: Vec<f64>,
    log: Option<std::fs::File>,
}

static TUNE: Mutex<Option<Tune>> = Mutex::new(None);

const KNOBS: usize = 7;
const CAP: usize = 0;
const STRENGTH: usize = 1;
const ARM: usize = 2;
const WAITING: usize = 3;
const SMEAR: usize = 4;
const RENDERED: usize = 5;
const FLAGS: usize = 6;

/// The knobs of a warp (`generated`: of a picture frame generation shows),
/// and whether pictures are logged.
fn tune(generated: bool) -> ([f64; KNOBS], bool) {
    let mut knobs = if generated { [0.0, 0.25, 0.0, 1.0, 0.0, 1.0, 0.0] } else { [0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0] };
    let Some(folder) = crate::fgdump::folder() else { return (knobs, false) };
    let mut held = held(&TUNE);
    let stale = held.as_ref().is_none_or(|t| t.read.elapsed() > Duration::from_millis(500));
    if stale {
        let given = std::fs::read_to_string(folder.join("warp.txt"))
            .map(|text| text.split_whitespace().filter_map(|w| w.parse().ok()).collect())
            .unwrap_or_default();
        let wanted = folder.join("warplog").exists();
        let log = match (held.take().and_then(|t| t.log), wanted) {
            (Some(log), true) => Some(log),
            (None, true) => std::fs::OpenOptions::new().create(true).append(true).open(folder.join("warp.csv")).ok(),
            (_, false) => None,
        };
        *held = Some(Tune { read: Instant::now(), given, log });
    }
    let t = held.as_ref();
    if let Some(t) = t {
        for (to, from) in knobs.iter_mut().zip(&t.given) {
            *to = *from;
        }
    }
    (knobs, t.is_some_and(|t| t.log.is_some()))
}

fn tune_log(line: std::fmt::Arguments) {
    use std::io::Write;
    if let Some(log) = held(&TUNE).as_mut().and_then(|t| t.log.as_mut()) {
        let _ = writeln!(log, "{line}");
    }
}

/// The cameras a picture is warped with now. `share` 1: a frame's own
/// picture, turned from the frame's camera to where the look is. Less: a
/// picture generated that share of the way from the frame `before` to
/// `frame`, turned from the camera between the two. None: the picture is
/// shown as it is (the look is too far from it, or there is no frame
/// before).
fn cameras_now(before: Option<&Aimed>, frame: &Aimed, share: f64, generated: bool) -> Option<aim::Cameras> {
    let (drawn, latch) = if share >= 1.0 {
        (frame.drawn, frame.latch)
    } else {
        let before = before?;
        let drawn = aim::between(&before.drawn, &frame.drawn, share);
        let base = [0, 1].map(|axis| before.latch.base[axis] + (frame.latch.base[axis] - before.latch.base[axis]) * share);
        (drawn, aim::Latch { base, signs: frame.latch.signs, pitch: aim::bearing(&drawn.to_world)[1] })
    };
    let (k, logged) = tune(generated);
    let mut now = look_now();
    let waiting = now.waiting;
    if k[WAITING] < 1.0 {
        now.waiting = [0.0; 2];
    }
    let arm = if k[ARM] < 1.0 { [0.0; 3] } else { frame.arm };
    let turn = aim::turn(&latch, &now).map(|turn| {
        let mut turn = turn.map(|v| v * k[STRENGTH]);
        let length = turn[0].hypot(turn[1]);
        if k[CAP] > 0.0 && length > k[CAP] {
            turn = turn.map(|v| v * k[CAP] / length);
        }
        turn
    });
    if logged {
        let bearing = aim::bearing(&drawn.to_world);
        let turn = turn.unwrap_or([f64::NAN; 2]);
        tune_log(format_args!(
            "{},{share:.3},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.3},{:.3},{:.3}",
            now_us(),
            latch.base[0],
            latch.base[1],
            now.handed[0],
            now.handed[1],
            waiting[0],
            waiting[1],
            turn[0],
            turn[1],
            bearing[0],
            bearing[1],
            frame.arm[0],
            frame.arm[1],
            frame.arm[2],
        ));
    }
    let turn = turn?;
    TURN_MOST.fetch_max((turn[0].hypot(turn[1]) * 1e6) as u64, Relaxed);
    Some(aim::cameras(&drawn, &aim::turned(&drawn.to_world, turn, arm)))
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
/// Pictures frame generation made that were warped as they were shown.
static WARPED_GENERATED: AtomicU64 = AtomicU64::new(0);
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
    /// A picture frame generation shows ([`tune`]).
    generated: bool,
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
    let (k, _) = tune(e.generated);
    map.set_u32(c"Latewarp.EvalFlags", k[FLAGS] as u32);
    map.set_u32(c"Latewarp.UsePremultiplyUIAlpha", 0);
    map.set_u32(c"Latewarp.IsRenderedFrame", u32::from(k[RENDERED] >= 1.0));
    map.set_u32(c"Latewarp.FrameID", e.frame);
    // SAFETY: an open list of ours, a live feature and its map; the
    // cameras the map points to live until the call returns, which copies
    // them.
    let result = unsafe { (ngx.evaluate)(list.as_raw(), e.feature.handle as *const c_void, map.params, std::ptr::null()) };
    // The edge the turn brought into view, which the runtime leaves as the
    // frame was drawn: smeared from what is drawn further in ([`edge`]).
    if succeeded(result)
        && k[SMEAR] > 0.0
        && let Some(host) = crate::host::host()
    {
        // SAFETY: a plain query of a live texture.
        let format = unsafe { e.output.GetDesc() }.Format;
        if let Err(why) = edge::record(
            &host.device,
            list,
            e.colour,
            e.output,
            size,
            format,
            &e.cameras.buffer[..16],
            e.depth_inverted,
            k[SMEAR] as f32,
        ) {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!("Frame Warp: the made-up edge is not smeared ({why})");
            }
        }
    }
    result
}

/// The formats the warped picture can be written in.
fn written(format: DXGI_FORMAT) -> bool {
    [DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT].contains(&format)
}

/// Nothing of this present is warped (`generating`: frame generation
/// shows it; else it is read back at once): the frames before are not what
/// the next is weighed against.
pub(crate) fn passed(generating: bool) {
    if generating {
        // Where the generator's pictures are warped it says how they stand,
        // and weighs the frames itself ([`generated_frame`]). Streamline's
        // are made out of our sight.
        let too = with_generated() && !crate::slfg::live();
        if asked() && !too {
            let _ = not(Stand::Generating);
        }
        // Nothing of the card's is kept here while frames are generated.
        if let Some(warp) = held(&WARP).take() {
            drop(warp);
            tracing::info!(
                "Frame Warp: {}",
                if too {
                    "the pictures frame generation shows are warped as they are shown"
                } else {
                    "stands aside while frames are generated"
                }
            );
        }
        if !too {
            forget_before();
        }
    } else {
        forget_before();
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
    report();
    let Some(inputs) = inputs else {
        forget_before();
        return not(Stand::NoInputs);
    };
    let Some(view) = inputs.view() else {
        forget_before();
        return not(Stand::NoCamera);
    };
    let Aimed { drawn, latch, arm } = match aimed(inputs.tick, &view) {
        Ok(aimed) => aimed,
        Err(why) => return not(why),
    };
    if !written(format) || warp.refused == Some(size) {
        return not(Stand::Format);
    }
    let Some(cameras) = cameras_now(None, &Aimed { drawn, latch, arm }, 1.0, false) else {
        return not(Stand::Far);
    };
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
                        generated: false,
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

/// The title presents a frame that frames are generated to, while their
/// pictures are warped too ([`with_generated`]): the frame a tick built
/// (`tick`) with the camera `view`. Weighed as every frame is; its aim, for
/// the cameras of its pictures as each is shown ([`cameras_of_picture`]),
/// or none: its pictures are shown as they are.
pub(crate) fn generated_frame(tick: u64, view: &crate::dlssfg::View) -> Option<Aimed> {
    report();
    match aimed(tick, view) {
        Ok(aimed) => Some(aimed),
        Err(why) => {
            let _ = not(why);
            None
        }
    }
}

/// The cameras one of a frame's pictures is warped with, at the moment it
/// is shown: `share` 1 for the frame's own picture, less for one generated
/// that share of the way from the frame `before` to `frame`. None: it is
/// shown as it is.
pub(crate) fn cameras_of_picture(before: Option<&Aimed>, frame: &Aimed, share: f64) -> Option<aim::Cameras> {
    let cameras = cameras_now(before, frame, share, true);
    if cameras.is_none() {
        let _ = not(Stand::Far);
    }
    cameras
}

/// Our textures for the pictures another shows: the frame without its
/// interface, kept from the title's present to the show of its pictures,
/// and the warped picture. Both rest as frame generation's pictures do: a
/// copy's source that a pixel shader may read.
pub(crate) struct LentTextures {
    pub(crate) bare: ID3D12Resource,
    pub(crate) warped: ID3D12Resource,
    made_for: (u32, u32, i32),
}

/// A picture to warp as it is shown.
pub(crate) struct Picture<'a> {
    /// The picture, at rest as [`LentTextures`] are.
    pub(crate) source: &'a ID3D12Resource,
    /// The depth of the frame it was generated to, as a shader outside the
    /// pixel stage reads it, and the part of it the frame uses.
    pub(crate) depth: &'a ID3D12Resource,
    pub(crate) depth_size: [u32; 2],
    pub(crate) depth_inverted: bool,
    /// The frame with its interface and the same without (at rest as the
    /// picture is; the second may be the picture itself): the interface is
    /// put back over the warped picture, unmoved. None: the picture has no
    /// interface in it.
    pub(crate) interface: Option<(&'a ID3D12Resource, &'a ID3D12Resource)>,
}

/// The warp of pictures another shows on lists of its own (frame
/// generation's): NGX's feature and our textures. Whoever holds it keeps
/// it, and what [`Lent::textures`] hands back, until the lists that named
/// them have run.
#[derive(Default)]
pub(crate) struct Lent {
    feature: Option<Feature>,
    textures: Option<Arc<LentTextures>>,
    /// The size a feature could not be made for: not asked again.
    refused: Option<[u32; 2]>,
    frame: u32,
    failures: u32,
}

impl Lent {
    /// Whether it holds nothing of the card's.
    pub(crate) fn is_empty(&self) -> bool {
        self.feature.is_none() && self.textures.is_none()
    }

    /// Our textures for pictures of `size` and `format`, made where the
    /// ones held are for others; with them what they replace, for the
    /// caller to keep until its lists have run. None: such pictures are not
    /// warped.
    #[allow(clippy::type_complexity)]
    pub(crate) fn textures(
        &mut self,
        size: [u32; 2],
        format: DXGI_FORMAT,
    ) -> Option<(Arc<LentTextures>, Option<Box<dyn std::any::Any + Send>>)> {
        if !written(format) {
            let _ = not(Stand::Format);
            return None;
        }
        let key = (size[0], size[1], format.0);
        if let Some(held) = self.textures.as_ref().filter(|t| t.made_for == key) {
            return Some((held.clone(), None));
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
        let bare = crate::dlssfg::texture(&D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..desc }, WARPED_REST)?;
        let warped = crate::dlssfg::texture(&desc, WARPED_REST)?;
        let made = Arc::new(LentTextures { bare, warped, made_for: key });
        // The feature is for pictures of the size before.
        let replaced = (self.textures.replace(made.clone()), self.feature.take());
        Some((made, Some(Box::new(replaced))))
    }

    /// Records on `list` the warp of `picture` with `cameras` into
    /// `textures.warped` (`generated`: a picture the generator made, for
    /// the count). True: the warped picture is there, at rest, with its
    /// interface put back where one was given. False: the caller shows the
    /// picture as it is.
    ///
    /// # Safety
    /// `list` is open; the textures and the picture's are live, in the
    /// states named, and stay so until the list has run.
    pub(crate) unsafe fn record(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        textures: &LentTextures,
        picture: &Picture,
        cameras: &aim::Cameras,
        generated: bool,
    ) -> bool {
        let size = [textures.made_for.0, textures.made_for.1];
        let format = DXGI_FORMAT(textures.made_for.2);
        if !on() || self.refused == Some(size) {
            return false;
        }
        if self.feature.is_none() {
            self.feature = make_feature(list, size);
        }
        let Some(feature) = &self.feature else {
            // A refusal does not change by asking again.
            self.refused = Some(size);
            give_up(format!("NVIDIA's feature could not be made for {}x{} (the log says with what result)", size[0], size[1]));
            return false;
        };
        self.frame = self.frame.wrapping_add(1);
        // What is read besides the picture, each once.
        let read: Vec<&ID3D12Resource> = std::iter::once(picture.source)
            .chain(picture.interface.into_iter().flat_map(|(with, bare)| [with, bare]).filter(|t| *t != picture.source))
            .collect();
        let (mut to, mut back): (Vec<_>, Vec<_>) = read
            .iter()
            .map(|t| (transition(t, WARPED_REST, COLOUR_REST), transition(t, COLOUR_REST, WARPED_REST)))
            .unzip();
        to.push(transition(&textures.warped, WARPED_REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
        back.push(transition(&textures.warped, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, WARPED_REST));
        // SAFETY: the caller's promise; every texture is left as it was
        // found.
        let result = unsafe {
            list.ResourceBarrier(&to);
            let result = evaluate(
                list,
                &Evaluation {
                    feature,
                    colour: picture.source,
                    depth: picture.depth,
                    output: &textures.warped,
                    depth_size: picture.depth_size,
                    depth_inverted: picture.depth_inverted,
                    cameras,
                    buffer: None,
                    frame: self.frame,
                    generated: true,
                },
            );
            if succeeded(result)
                && let Some((with, bare)) = picture.interface
            {
                match crate::mvfg::interface(list, with, bare, std::slice::from_ref(&textures.warped), size, format) {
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
            result
        };
        if !succeeded(result) {
            FAILED.fetch_add(1, Relaxed);
            self.failures += 1;
            let why = format!("an evaluation returned {}", result_text(result));
            if self.failures >= FAILURES_TO_GIVE_UP {
                give_up(format!("{} warps in a row failed, the last one so: {why}", self.failures));
            } else {
                tracing::warn!("Frame Warp: {why}; the picture is shown as it is");
            }
            return false;
        }
        self.failures = 0;
        if generated { &WARPED_GENERATED } else { &WARPED }.fetch_add(1, Relaxed);
        STAND.store(Stand::Warped as u32, Relaxed);
        true
    }
}

/// Records on `list` the interface put back into `target`, a picture
/// generated from frames without it that is shown unwarped: where the frame
/// `with` its interface and the same `bare` differ, `with`'s.
///
/// # Safety
/// `list` is open; the three are live textures of `size` and `format` at
/// rest as [`LentTextures`] are, `target` one a compute shader may write.
pub(crate) unsafe fn interface_into(
    list: &ID3D12GraphicsCommandList,
    with: &ID3D12Resource,
    bare: &ID3D12Resource,
    target: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
) {
    // SAFETY: the caller's promise; each is left as it was found.
    unsafe {
        list.ResourceBarrier(&[
            transition(with, WARPED_REST, COLOUR_REST),
            transition(bare, WARPED_REST, COLOUR_REST),
            transition(target, WARPED_REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
        if let Err(why) = crate::mvfg::interface(list, with, bare, std::slice::from_ref(target), size, format) {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!("Frame Warp: the interface is not put back into a generated picture ({why}; said once)");
            }
        }
        list.ResourceBarrier(&[
            transition(with, COLOUR_REST, WARPED_REST),
            transition(bare, COLOUR_REST, WARPED_REST),
            transition(target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, WARPED_REST),
        ]);
    }
}

/// Every ten seconds while the warp is on: how it stands.
fn report() {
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
    let (arm, gains, lag, scores, fits) = aiming(|a| {
        let gains = std::mem::take(&mut a.turned_by_looked)
            .map(|[by, squared]| if squared > 1e-9 { format!("{:.2}", by / squared) } else { "-".to_owned() });
        let fits = (std::mem::take(&mut a.arm.taken), std::mem::take(&mut a.arm.let_go));
        (a.arm.arm(), gains, a.trust.lag(), a.trust.scores(), fits)
    });
    let (looks, live) = {
        let mut looks = held(&LOOKS);
        (std::mem::take(&mut looks.calls), looks.live)
    };
    tracing::info!(
        warped = take(&WARPED),
        generated_warped = take(&WARPED_GENERATED),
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
        lag_ticks = lag,
        trust_by_lag_heading_pitch = ?scores,
        trust_on = aim::TRUST_ON,
        trust_most = aim::TRUST_MOST,
        camera_turn_per_look_by_lag = ?gains,
        frames_of_the_last_tick = take(&OF_THE_LAST_TICK),
        arm_right_up_back = format_args!("{:.2} {:.2} {:.2}", arm[0], arm[1], arm[2]),
        arm_fits_taken = fits.0,
        arm_fits_let_go = fits.1,
        look_calls = looks,
        mouse_live = live,
        last_tick = TICK_LAST.load(Relaxed),
        "Frame Warp: last ten seconds"
    );
}

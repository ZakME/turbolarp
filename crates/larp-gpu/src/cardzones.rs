//! Where the card's time goes: as zones in the profiler (builds that are
//! its client, `larp_tracy::ON`), and in any build with
//! `LARP_CARD_TIMES` set as sums by what ran, printed with the frame
//! line ([`report`]). Nothing otherwise.
//!
//! A host list recorded while a profiler is connected, or with the sums
//! on, takes a timestamp
//! of the card's clock at its start ([`START`]) and wherever the work
//! recorded into it becomes another kind ([`mark`]): draws into another set of targets, dispatches of
//! another program, work of the layer's own, the title's next render
//! phase ([`title_records`]). Each of these places ends the host's render
//! pass anyway, or follows a call that did. The list's close takes the last
//! one and copies them all into a buffer of the list's that stays mapped.
//!
//! Nothing waits for them. When the list's flight lands
//! ([`landed`], the thread that lands flights) the values are there, and
//! each stretch between two of them goes to the profiler as a zone on the
//! row of the host queue that ran the list, inside a zone for the title's
//! phase where one was named.
//!
//! What a zone's length is: the time between two timestamps on one queue.
//! The card runs both queues at once, so a zone holds whatever the other
//! queue's work took from it.
//! A list holds at most [`limit`] marks; what it records past them is in
//! the last zone.
//!
//! The layer's own lists, those no title list is recorded into, take
//! timestamps the same way ([`layer`]): each is one kind of work under a
//! name of its own, its first timestamp at its start, the last at its
//! close ([`layer_close`]). They are the sends ahead of a submission's
//! lists on the graphics queue (uploads into texture objects, the texture
//! events' uploads, readback objects' bytes,
//! card copies brought up to date, copies between card copies), and among
//! its lists on its queue the title's waits recorded again, the state
//! preludes, the copies back behind the lists, the compare of card copies,
//! and the present's copy. Their marks are kept on the thread that
//! prepares the submission ([`LAYERS`]) and go with its flight
//! ([`layers_sent`]), whose landing lands them in the order the queues ran
//! them ([`layers_landed`]). The time between two lists' zones on a queue
//! is the card idle, or lists that take no timestamps: the copy queue's
//! (below), those of the layer's that are no flight's (the relay's fetch of card
//! copies' pieces, frame generation's), and every list of a submission
//! that was waited for at once, which lands nothing.
//!
//! The copy queue's lists take none. Its timestamps are a query heap of
//! their own kind, and under vkd3d-proton the copy queue is the card's
//! transfer-only queue family where it has one (`device.c`,
//! `VKD3D_QUEUE_FAMILY_TRANSFER`), while the runtime resets and reads a
//! timestamp heap with `vkCmdResetQueryPool` and
//! `vkCmdCopyQueryPoolResults` in the list's own command buffer
//! (`command.c`, `d3d12_command_list_EndQuery`, `_ResolveQueryData`),
//! commands Vulkan allows on graphics and compute queues only. With them
//! on the copy queue's lists the card stopped at the third frame on the
//! NVIDIA driver. What the copy queue costs the host queues is in the time
//! their submissions stand behind a wait for it ([`behind`]).
//!
//! The sums (`LARP_CARD_TIMES`, [`times`]): each stretch between two
//! timestamps is added to its mark's name when the list lands, by queue, and
//! the frame line is followed by the heaviest forty. Dispatches go under
//! their program, and with the sums on so do draws, under their pipeline's
//! programs (not their set of targets, the profiler's coarser zones): a
//! timestamp wherever the draws change pipeline. Under vkd3d-proton that
//! does not end its render pass: a timestamp whose index the list has not
//! used yet is written inside the open pass, its reset moved to the list's
//! start (`d3d12_command_list_EndQuery`). A stretch runs to the
//! next mark, so it holds what the title recorded after the work it is
//! named for (clears, copies, barriers) and the layer's own work there.
//! Marks a full list could not take are counted ([`FULL`]): their work is
//! in the stretch of the list's last mark. With the sums on, the time
//! between the end of one list and the start of the next on a queue goes
//! there too ([`BETWEEN`], [`between`]): what no timestamp accounts for.
//! It is told apart by how the next list came to the queue ([`sending`]):
//! between two lists of one submission, which the queue had together;
//! before a submission's first list, the part before the submission was
//! sent, where the queue had nothing to run, and the part after, where it
//! had the list and did not begin it, by the waits the queue was told to
//! make ahead of the submission ([`behind`]: for the copy queue's fence,
//! the other queue's, the relay's fetch), with how long the submission
//! had been sent when the list ahead of it ended: one sent long before
//! did not stand for work that was sent just ahead of it. What else stands where the queue
//! had the list: lists that take no timestamps, the host's own step from
//! one list to the next, and the read-back of the list before, which is
//! behind its last timestamp. That last is measured: one
//! close in [`PROBE_EVERY`] reads its timestamps back twice with a
//! timestamp between, and the report scales what the first took.
//!
//! `LARP_CARD_TIMES=phases` ([`phases`]): the same sums and table, from far
//! fewer timestamps. Each timestamp is a `vkCmdWriteTimestamp2` at
//! `ALL_COMMANDS` under vkd3d-proton, which lets nothing behind it start
//! before everything ahead of it has finished; at every pipeline change
//! (~1300 a frame) that cost about 12 ms a frame. In this mode a title list
//! takes one at its start, one wherever the title's render phase changes
//! ([`title_records`]) or work of the layer's own begins or ends in it
//! (marks named `layer: …`), and its close's; the layer's own lists take
//! theirs as before. All title work in a phase is one stretch under
//! [`TITLE`], so the sums by program are not there (the heaviest kinds are
//! the layer's and [`TITLE`]). Nor does a close read its timestamps back:
//! they live in blocks of a few shared heaps ([`pooled`]), and one small
//! list at the end of each submission sent ahead reads back every block its
//! lists wrote ([`resolve`]), a `ResolveQueryData` per run of neighbouring
//! blocks. The layer's own lists sent ahead to the graphics queue at once
//! still read theirs back at their close (there are few).

use crate::host::HostList;
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK, D3D12_QUERY_HEAP_DESC,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_TIMESTAMP, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12GraphicsCommandList, ID3D12QueryHeap,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

/// The mark at the start of a list ([`own`]): what the title records before
/// its first draw or dispatch there (clears, copies, barriers).
pub(crate) const START: &str = "list start, before a draw or dispatch";

/// What `LARP_CARD_TIMES` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// Unset, empty or 0: nothing summed.
    Off,
    /// Any other value (`1`): a timestamp at every change of work kind.
    Full,
    /// `phases`: timestamps at the title's render phases and the layer's
    /// own work only ([`phases`]).
    Phases,
}

/// [`Mode`] from the variable's value.
fn mode_of(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        None | Some("" | "0") => Mode::Off,
        Some(v) if v.eq_ignore_ascii_case("phases") || v.eq_ignore_ascii_case("phase") => Mode::Phases,
        Some(_) => Mode::Full,
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| mode_of(std::env::var("LARP_CARD_TIMES").ok().as_deref()))
}

/// Whether the card's time is summed by what ran (`LARP_CARD_TIMES`
/// set and not 0, either mode). Public for the title's render-phase hook,
/// which is installed for the sums as for the profiler.
pub fn times() -> bool {
    mode() != Mode::Off
}

/// Whether the sums are by the title's render phase only
/// (`LARP_CARD_TIMES=phases`): see the module's notes.
pub fn phases() -> bool {
    mode() == Mode::Phases
}

/// What the title's work goes under with [`phases`]: one name for all of
/// it; the table by phase tells it apart by the phase.
pub(crate) const TITLE: &str = "title work";

/// The key of [`TITLE`]'s marks (with the phase's, as any).
const TITLE_KEY: u64 = 0x7469_746c_6500;

/// What the names of the layer's own work start with ([`phase_of`]).
const LAYER: &str = "layer: ";

/// Whether lists take timestamps at all in this run.
#[inline(always)]
fn on() -> bool {
    larp_tracy::ON || times()
}

/// Whether a draw is marked by its pipeline and not by its targets.
#[inline(always)]
pub(crate) fn draws_by_pipeline() -> bool {
    mode() == Mode::Full
}

/// Marks a list keeps: one timestamp each and one at the close. By
/// pipeline a list marks far more often than for the profiler's zones; by
/// phase, a block of the shared heaps holds them ([`BLOCK`]).
fn limit() -> usize {
    match mode() {
        Mode::Full => 4095,
        Mode::Phases => BLOCK as usize - 2,
        Mode::Off => 255,
    }
}

/// Timestamps taken since the last report, and `ResolveQueryData` calls
/// recorded to read them back: what the sums cost, in the report.
static TAKEN: AtomicU64 = AtomicU64::new(0);
static RESOLVES: AtomicU64 = AtomicU64::new(0);

/// Marks not taken since the last report because their list was full.
static FULL: AtomicU64 = AtomicU64::new(0);

/// Frames presented since the last report: what the sums are divided by.
/// (The frame line's own count is of its last second only, and the line
/// and the report come every five.)
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// At each frame presented, `interval_us` the time since the present
/// before: the slowest of the report's window is kept ([`WORST`]).
#[inline(always)]
pub(crate) fn frame(interval_us: Option<u32>) {
    if times() {
        FRAMES.fetch_add(1, Ordering::Relaxed);
        // The work that landed since the present before is counted under
        // this number ([`sum`]): the slow stretch's own.
        let frame = PRESENTED.fetch_add(1, Ordering::Relaxed);
        if let Some(us) = interval_us {
            let mut worst = WORST.lock().unwrap_or_else(|e| e.into_inner());
            if us > worst.1 {
                let pipes = [
                    crate::framelog::PIPE_WAIT_US.load(Ordering::Relaxed),
                    crate::framelog::PIPE_WAITS.load(Ordering::Relaxed),
                ];
                let last = PIPES_AT_PRESENT.lock().map(|l| *l).unwrap_or([0; 2]);
                *worst = (frame, us, [pipes[0].saturating_sub(last[0]), pipes[1].saturating_sub(last[1])]);
            }
        }
        if let Ok(mut last) = PIPES_AT_PRESENT.lock() {
            *last = [
                crate::framelog::PIPE_WAIT_US.load(Ordering::Relaxed),
                crate::framelog::PIPE_WAITS.load(Ordering::Relaxed),
            ];
        }
    }
}

/// The slowest present interval since the last report: the frame number its
/// work is counted under, its microseconds, and the title threads' pipeline
/// waits in it (microseconds, waits ended).
static WORST: Mutex<(u64, u32, [u64; 2])> = Mutex::new((0, 0, [0; 2]));
/// The pipeline wait counters at the present before ([`frame`]).
static PIPES_AT_PRESENT: Mutex<[u64; 2]> = Mutex::new([0; 2]);
/// The card's time per landed frame since the last report, by queue and
/// phase ([`phase_of`]): the worst frame's breakdown, and each frame's busy
/// time for the frame log (`crate::framelog`).
static PER_FRAME: Mutex<Option<std::collections::BTreeMap<u64, [std::collections::HashMap<String, u64>; 2]>>> =
    Mutex::new(None);
/// The pipeline counters at the last report ([`report`]'s `card pipe:` row).
static PIPES_AT_REPORT: Mutex<[u64; 4]> = Mutex::new([0; 4]);

/// Frames presented since the start: which frame a landed list's phase
/// time is counted in ([`Phase`]), for the per-frame 95th percentile.
static PRESENTED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// What the title is recording on this thread ([`title_records`]).
    static SCOPE: Cell<Option<&'static str>> = const { Cell::new(None) };
}

/// Says what the title records on this thread from here on (`None`:
/// nothing named), and what was said before: the name of a zone around
/// the work recorded meanwhile. For a hook around a stretch of the
/// title's recording, which puts back what it got.
pub fn title_records(what: Option<&'static str>) -> Option<&'static str> {
    SCOPE.replace(what)
}

/// The timestamps of a list and where they are read.
struct Stamps {
    heap: ID3D12QueryHeap,
    /// Room for the heap's timestamps twice: a close reads them back into
    /// the first half, and a close that measures the read-back
    /// ([`PROBE_EVERY`]) into the second half first. A block of a shared
    /// heap ([`pooled`]): the heap's buffer, once, each timestamp at its
    /// index.
    back: ID3D12Resource,
    /// `back`, mapped for as long as it lives (a block's: at its first
    /// timestamp's place).
    at: *const u64,
    /// The heap's timestamps: the bytes of half of `back`, over 8 (a
    /// block's: [`BLOCK`]).
    count: u32,
    /// The first of them in `heap` (0 but for a block).
    base: u32,
    /// A block of a shared heap: given back when its list goes.
    pooled: bool,
}

// SAFETY: the pointer is into a mapped buffer the struct holds (every
// block of a shared heap holds the heap's buffer).
unsafe impl Send for Stamps {}

/// Timestamps in a block of the shared heaps ([`pooled`]).
const BLOCK: u32 = 64;
/// Blocks in a shared heap: 16384 timestamps, 128 KB read back.
const PAGE_BLOCKS: u32 = 256;

/// The blocks no list holds, lowest last.
static FREE: Mutex<Vec<Stamps>> = Mutex::new(Vec::new());

/// With [`phases`]: a block of [`BLOCK`] timestamps of a shared heap for a
/// list, and its place in the heap's read-back buffer. The list keeps it
/// for as long as it lives, as it keeps a heap of its own otherwise, so
/// that only its own recordings reset its timestamps: a range read back
/// that also covers the unused rest of a block holds only timestamps
/// written before (vkd3d-proton writes every one when a heap is first
/// used, `d3d12_command_queue_init_query_heap`), and the read-back, which
/// waits for its timestamps, never waits for another queue's.
fn pooled() -> Option<Stamps> {
    let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(block) = free.pop() {
        return Some(block);
    }
    let (heap, back, at) = made(PAGE_BLOCKS * BLOCK, 1)?;
    for b in (1..PAGE_BLOCKS).rev() {
        free.push(Stamps {
            heap: heap.clone(),
            back: back.clone(),
            // SAFETY: inside the mapped buffer of PAGE_BLOCKS * BLOCK.
            at: unsafe { at.add((b * BLOCK) as usize) },
            count: BLOCK,
            base: b * BLOCK,
            pooled: true,
        });
    }
    Some(Stamps { heap, back, at, count: BLOCK, base: 0, pooled: true })
}

/// A place in a list where its work became another kind.
struct Mark {
    scope: Option<&'static str>,
    name: Cow<'static, str>,
}

#[derive(Default)]
struct Marks {
    stamps: Option<Stamps>,
    /// Mark `i` is at timestamp `i`.
    marks: Vec<Mark>,
    /// Whether this recording takes timestamps: a profiler was connected
    /// at its first mark.
    on: bool,
    /// Timestamps the close copied out (0: none): one for each mark and
    /// the close's.
    closed: usize,
    /// The close measured its read-back ([`PROBE_EVERY`]): one more
    /// timestamp is behind those, taken after a read-back.
    probed: bool,
}

impl Drop for Marks {
    fn drop(&mut self) {
        if let Some(block) = self.stamps.take().filter(|s| s.pooled) {
            FREE.lock().unwrap_or_else(|e| e.into_inner()).push(block);
        }
    }
}

/// A host list's marks.
#[derive(Default)]
pub(crate) struct OnList {
    /// What the last mark was for (0: none since the reset).
    key: AtomicU64,
    marks: Mutex<Marks>,
    /// The named range open on the list (`LARP_GPU_MARKERS`).
    event: crate::gpumarks::Open,
}

impl OnList {
    fn marks(&self) -> std::sync::MutexGuard<'_, Marks> {
        self.marks.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// For a list taken into use again.
    pub(crate) fn reset(&self) {
        self.event.reset();
        if !on() {
            return;
        }
        self.key.store(0, Ordering::Relaxed);
        let mut m = self.marks();
        m.marks.clear();
        (m.on, m.closed, m.probed) = (false, 0, false);
    }
}

/// Discards any recorded marks on a list that is skipped without submission,
/// so `landed` does not read stale or unpopulated GPU timestamps for it.
pub(crate) fn discard(list: &HostList) {
    list.zones.reset();
}

/// A heap of `count` timestamps for a list and its read-back buffer: one
/// for each mark the list may take, the close's, and the one a close that
/// measures its read-back takes.
fn stamps(count: u32) -> Option<Stamps> {
    let (heap, back, at) = made(count, 2)?;
    Some(Stamps { heap, back, at, count, base: 0, pooled: false })
}

/// A heap of `count` timestamps and a read-back buffer for them `times`
/// over, mapped.
fn made(count: u32, times: u64) -> Option<(ID3D12QueryHeap, ID3D12Resource, *const u64)> {
    let device = &crate::host::host()?.device;
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(count) * 8 * times,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut at = std::ptr::null_mut();
    // SAFETY: plain object creation; a read-back buffer may stay mapped.
    unsafe {
        device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: count, NodeMask: 0 },
                &mut heap,
            )
            .ok()?;
        device
            .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            .ok()?;
        back.as_ref()?.Map(0, None, Some(&mut at)).ok()?;
    }
    crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &readback, back.as_ref()?);
    Some((heap?, back?, at.cast_const().cast()))
}

/// Before work of kind `what` (not 0) is recorded into `list`: a mark
/// named by `name` if the last one was for another kind or under another
/// phase of the title's. With the GPU markers on, a named range there too
/// ([`crate::gpumarks`]).
#[inline(always)]
pub(crate) fn mark(list: &HostList, what: u64, name: impl FnOnce() -> Cow<'static, str>) {
    let (zones, events) = (on(), crate::gpumarks::on());
    if !zones && !events {
        return;
    }
    if phases() {
        return mark_as(list, TITLE_KEY, || Cow::Borrowed(TITLE));
    }
    mark_as(list, what, name);
}

/// [`mark`] by `what` in either mode.
#[inline(always)]
fn mark_as(list: &HostList, what: u64, name: impl FnOnce() -> Cow<'static, str>) {
    let (zones, events) = (on(), crate::gpumarks::on());
    let scope = SCOPE.get();
    let key = (what ^ scope.map_or(0, |s| (s.as_ptr() as u64).rotate_left(32))) | 1;
    let zone = zones && list.zones.key.load(Ordering::Relaxed) != key;
    let event = events && !list.zones.event.is(key);
    if !zone && !event {
        return;
    }
    let name = name();
    if event {
        crate::gpumarks::mark(&list.list, &list.zones.event, key, scope, &name);
    }
    if zone {
        marked(&list.list, &list.zones, key, scope, name);
    }
}

/// [`mark`] for work of the layer's own, by its name.
#[inline(always)]
pub(crate) fn own(list: &HostList, name: &'static str) {
    if !on() {
        return;
    }
    if phases() && !name.starts_with(LAYER) {
        return mark_as(list, TITLE_KEY, || Cow::Borrowed(TITLE));
    }
    mark_as(list, name.as_ptr() as u64, || Cow::Borrowed(name));
}

/// A mark of `zones`, the marks of `list`, open.
fn marked(
    list: &ID3D12GraphicsCommandList,
    zones: &OnList,
    key: u64,
    scope: Option<&'static str>,
    name: Cow<'static, str>,
) {
    zones.key.store(key, Ordering::Relaxed);
    let mut m = zones.marks();
    if m.marks.is_empty() {
        m.on = times() || larp_tracy::connected();
        if m.on && m.stamps.is_none() {
            m.stamps = if phases() { pooled() } else { stamps(limit() as u32 + 2) };
            m.on = m.stamps.is_some();
        }
    }
    if !m.on {
        return;
    }
    if m.marks.len() == limit() {
        FULL.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let at = m.marks.len() as u32;
    if let Some(stamps) = &m.stamps {
        // SAFETY: an open list and its own heap (or block of one).
        unsafe { list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, stamps.base + at) };
        TAKEN.fetch_add(1, Ordering::Relaxed);
    }
    m.marks.push(Mark { scope, name });
}

/// At the close of `list`, behind everything recorded into it: the last
/// timestamp, and all of them into the list's buffer.
pub(crate) fn close(list: &HostList) {
    if crate::gpumarks::on() {
        crate::gpumarks::close(&list.list, &list.zones.event);
    }
    if !on() {
        return;
    }
    close_on(&list.list, &list.zones);
}

/// [`close`] of `list`, whose marks are `zones`.
fn close_on(list: &ID3D12GraphicsCommandList, zones: &OnList) {
    let mut m = zones.marks();
    let count = m.marks.len() as u32;
    if !m.on || count == 0 {
        return;
    }
    let Some(stamps) = &m.stamps else {
        return;
    };
    // One close in so many measures what the read-back takes: the same
    // read-back first, into the buffer's second half, and a timestamp
    // behind it. The read-back that counts then takes that timestamp too.
    // A block's read-back is its submission's ([`resolve`]), not measured.
    let pooled = stamps.pooled;
    let probed = !pooled && times() && PROBES.fetch_add(1, Ordering::Relaxed) % PROBE_EVERY == 0;
    TAKEN.fetch_add(1 + u64::from(probed), Ordering::Relaxed);
    // SAFETY: an open list, its own heap and read-back buffer.
    unsafe {
        list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, stamps.base + count);
        if !pooled {
            if probed {
                let half = u64::from(stamps.count) * 8;
                list.ResolveQueryData(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, &stamps.back, half);
                list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, count + 1);
            }
            list.ResolveQueryData(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1 + u32::from(probed), &stamps.back, 0);
            RESOLVES.fetch_add(1 + u64::from(probed), Ordering::Relaxed);
        }
    }
    (m.closed, m.probed) = (count as usize + 1, probed);
}

/// A closed list's block read back by the list itself ([`phases`]: the
/// layer's own lists sent ahead to the graphics queue at once, which the
/// submission's read-back may not follow on their queue).
fn resolve_own(list: &ID3D12GraphicsCommandList, zones: &OnList) {
    let m = zones.marks();
    let Some(stamps) = m.stamps.as_ref().filter(|s| s.pooled && m.closed > 0) else {
        return;
    };
    // SAFETY: an open list, the block's heap and read-back buffer.
    unsafe {
        list.ResolveQueryData(
            &stamps.heap,
            D3D12_QUERY_TYPE_TIMESTAMP,
            stamps.base,
            m.closed as u32,
            &stamps.back,
            u64::from(stamps.base) * 8,
        );
    }
    RESOLVES.fetch_add(1, Ordering::Relaxed);
}

/// What one submission reads back ([`resolve`]): ranges of a heap's
/// timestamps (first, count), each to its place in the heap's buffer.
pub(crate) struct Reads(Vec<(ID3D12QueryHeap, ID3D12Resource, u32, u32)>);

/// With [`phases`], as a submission whose flight lands is prepared on this
/// thread: the timestamps its lists `runs` and the layer's own lists among
/// them (not those sent ahead) wrote, to read back in one list behind all
/// of them ([`resolve`]). `None` with nothing to read, or in another mode.
pub(crate) fn reads(runs: &[&HostList]) -> Option<Reads> {
    if !phases() {
        return None;
    }
    // (heap, first, count) of each list's block; the heaps and buffers by
    // the heap's address.
    let mut blocks: Vec<(usize, u32, u32)> = Vec::with_capacity(runs.len() + 8);
    let mut pages: Vec<(usize, ID3D12QueryHeap, ID3D12Resource)> = Vec::new();
    let mut take = |m: &Marks| {
        let Some(s) = m.stamps.as_ref().filter(|s| s.pooled && m.on && m.closed > 0) else {
            return;
        };
        let key = s.heap.as_raw() as usize;
        if !pages.iter().any(|p| p.0 == key) {
            pages.push((key, s.heap.clone(), s.back.clone()));
        }
        blocks.push((key, s.base, m.closed as u32));
    };
    for run in runs.iter().filter(|r| !r.released()) {
        take(&run.zones.marks());
    }
    LAYERS.with(|layers| {
        for layer in layers.borrow().iter().filter(|l| !l.ahead) {
            take(&layer.zones.marks());
        }
    });
    if blocks.is_empty() {
        return None;
    }
    let reads = merge(blocks)
        .into_iter()
        .filter_map(|(key, first, count)| {
            let (_, heap, back) = pages.iter().find(|p| p.0 == key)?;
            Some((heap.clone(), back.clone(), first, count))
        })
        .collect();
    Some(Reads(reads))
}

/// Blocks `(heap, first, count)` as ranges to read back: those of one heap
/// that follow each other ([`BLOCK`] apart) as one range, from the first's
/// start to the last's count (the rest of each block between holds older
/// timestamps of the block's own list: read, not used).
fn merge(mut blocks: Vec<(usize, u32, u32)>) -> Vec<(usize, u32, u32)> {
    blocks.sort_unstable();
    let mut out: Vec<(usize, u32, u32)> = Vec::new();
    // The block the last range ends in.
    let mut last = u32::MAX;
    for (key, first, count) in blocks {
        match out.last_mut() {
            Some(r) if r.0 == key && first == last => r.2 = r.2.max(first + count - r.1),
            Some(r) if r.0 == key && first == last.wrapping_add(BLOCK) => r.2 = first + count - r.1,
            _ => out.push((key, first, count)),
        }
        last = first;
    }
    out
}

/// Records the read-backs `reads` into `list`, a list of the layer's own
/// that goes behind all of the submission's lists on its queue.
pub(crate) fn resolve(list: &ID3D12GraphicsCommandList, reads: &Reads) {
    for (heap, back, first, count) in &reads.0 {
        // SAFETY: an open list; the timestamps were written by lists ahead
        // of it on its queue (or long before, see `pooled`).
        unsafe {
            list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, *first, *count, back, u64::from(*first) * 8);
        }
    }
    RESOLVES.fetch_add(reads.0.len() as u64, Ordering::Relaxed);
}

/// A list's read-back of its timestamps is on the card behind its last
/// timestamp, in the time before the next list ([`between`]). One close in
/// this many measures it, on lists as they come.
const PROBE_EVERY: u64 = 8;

/// The closes since the start, for [`PROBE_EVERY`].
static PROBES: AtomicU64 = AtomicU64::new(0);

/// What the measured read-backs took since the last report, per host queue.
static READ_BACKS: [Mutex<Sum>; 2] = [const { Mutex::new(Sum { stretches: 0, ticks: 0, longest: 0 }) }; 2];

/// A list of the layer's own ([`layer`]), one recording of it: its one
/// mark, the host queue that runs it, and where among its submission's
/// lists it runs.
pub(crate) struct Layer {
    /// The list, for [`layer_close`] to find it by.
    list: usize,
    zones: OnList,
    queue: usize,
    /// Sent to the graphics queue at once, ahead of its submission's
    /// lists; else among them, on the submission's queue.
    ahead: bool,
    /// Among them: before the submission's title list of this place in
    /// the order they run (their number: behind all of them). Set by
    /// [`layers_before`].
    at: Option<usize>,
    /// Sent ahead: how it was sent, a submission of its own. Among the
    /// submission's lists, it is sent as they are.
    sent: Sending,
}

thread_local! {
    /// The layer's own lists recorded on this thread for the submission
    /// it prepares, in the order they were closed ([`layers_sent`] takes
    /// them).
    static LAYERS: RefCell<Vec<Layer>> = const { RefCell::new(Vec::new()) };
}

/// Layers whose runs were read, or will not be: their timestamps are
/// used again by the next [`layer`].
static SPARE: Mutex<Vec<Layer>> = Mutex::new(Vec::new());

/// At the start of `list`, a list of the layer's own, open and recorded
/// while a submission is prepared on this thread (or, the present's copy,
/// right before it): its first timestamp, under `name`. `ahead`: the list
/// goes to the graphics queue at once, ahead of the submission's lists;
/// else it runs among them. [`layer_close`] takes its last.
pub(crate) fn layer(list: &ID3D12GraphicsCommandList, ahead: bool, name: &'static str) {
    if crate::gpumarks::on() {
        crate::gpumarks::layer(list, name);
    }
    if !on() || !(times() || larp_tracy::connected()) {
        return;
    }
    let spare = SPARE.lock().unwrap_or_else(|e| e.into_inner()).pop();
    let mut layer = match spare {
        Some(layer) => layer,
        None => {
            // One mark, the close's, and a measured read-back's.
            let Some(stamps) = (if phases() { pooled() } else { stamps(3) }) else {
                return;
            };
            let zones = OnList::default();
            zones.marks().stamps = Some(stamps);
            Layer { list: 0, zones, queue: 0, ahead: false, at: None, sent: Sending::default() }
        }
    };
    layer.zones.reset();
    (layer.list, layer.queue, layer.ahead, layer.at) = (list.as_raw() as usize, crate::queues::GRAPHICS, ahead, None);
    layer.sent = Sending::default();
    marked(list, &layer.zones, name.as_ptr() as u64 | 1, None, Cow::Borrowed(name));
    LAYERS.with(|l| l.borrow_mut().push(layer));
}

/// Before `list`, a list of the layer's own that [`layer`] began, is
/// closed: [`close`] for it.
pub(crate) fn layer_close(list: &ID3D12GraphicsCommandList) {
    if crate::gpumarks::on() {
        crate::gpumarks::layer_close(list);
    }
    if !on() {
        return;
    }
    let at = list.as_raw() as usize;
    LAYERS.with(|layers| {
        if let Some(layer) = layers.borrow_mut().iter_mut().rev().find(|x| x.list == at && x.zones.marks().closed == 0) {
            close_on(list, &layer.zones);
            if layer.ahead && phases() {
                resolve_own(list, &layer.zones);
            }
            // (A send ahead goes to its queue right after its close.)
            if layer.ahead
                && times()
                && let Some(host) = crate::host::host()
            {
                layer.sent = Sending::now(host, crate::queues::GRAPHICS);
            }
        }
    });
}

/// A wait a host queue was told to make before it runs what is sent to it
/// from then on ([`behind`]): for the copy queue's fence.
pub(crate) const WAIT_COPY: u8 = 1;
/// For the other host queue's fence.
pub(crate) const WAIT_OTHER: u8 = 2;
/// The compute queue's, for the relay's fetch of card copies.
pub(crate) const WAIT_FETCH: u8 = 4;

/// The waits (`WAIT_`) put on each host queue since a submission's first
/// lists were last sent to it.
static WAITS: [AtomicU8; 2] = [const { AtomicU8::new(0) }; 2];

/// Host queue `queue` was told to make the wait `what` (a `WAIT_`): the
/// next submission sent to it stands behind it. With the sums on only.
pub(crate) fn behind(queue: usize, what: u8) {
    if times() {
        WAITS[queue].fetch_or(what, Ordering::Relaxed);
    }
}

/// What a submission stood behind, for the report: the waits `behind`
/// (`WAIT_` bits) put on its queue ahead of it.
fn behind_name(behind: u8) -> &'static str {
    match behind {
        0 => "no wait put on the queue",
        WAIT_COPY => "behind a wait for the copy queue",
        WAIT_OTHER => "behind a wait for the other queue",
        WAIT_FETCH => "behind a wait for the relay's fetch",
        _ => "behind waits of several kinds",
    }
}

/// How lists came to their queue: the submission they were sent as, by a
/// number of its own (0: none taken); what the queue's clock read before
/// the call that sent its first lists (0: not read); and the waits put on
/// the queue ahead of them (`WAIT_` bits).
#[derive(Clone, Copy, Default)]
pub(crate) struct Sending {
    submission: u64,
    clock: u64,
    behind: u8,
}

impl Sending {
    /// A submission about to go to host queue `queue`.
    fn now(host: &crate::host::Host, queue: usize) -> Self {
        static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
        Sending {
            submission: SUBMISSIONS.fetch_add(1, Ordering::Relaxed) + 1,
            clock: host.queue_clock(queue).map_or(0, |(now, _)| now),
            behind: WAITS[queue].swap(0, Ordering::Relaxed),
        }
    }
}

thread_local! {
    /// How the submission this thread prepares was sent, from its first
    /// lists' send on.
    static SENT: Cell<Sending> = const { Cell::new(Sending { submission: 0, clock: 0, behind: 0 }) };
}

/// Before lists of the submission this thread prepares go to host queue
/// `queue`: noted at the first of them, for the time between lists
/// ([`between`]). With the sums on only.
pub(crate) fn sending(host: &crate::host::Host, queue: usize) {
    if !times() {
        return;
    }
    if SENT.get().submission == 0 {
        SENT.set(Sending::now(host, queue));
    } else {
        // A wait put between a submission's sends holds lists inside it,
        // not the next submission.
        WAITS[queue].store(0, Ordering::Relaxed);
    }
}

/// What [`sending`] noted for the submission this thread prepared, for its
/// flight, which lands its lists with it ([`landed`]).
pub(crate) fn sent_at() -> Sending {
    SENT.take()
}

/// In a submission's preparing on host queue `queue`, once the lists of
/// the layer's own that run before its title list of place `run` (in the
/// order they run) are recorded: those not placed yet are placed there.
pub(crate) fn layers_before(run: usize, queue: usize) {
    if !on() {
        return;
    }
    LAYERS.with(|layers| {
        for layer in layers.borrow_mut().iter_mut().filter(|x| !x.ahead && x.at.is_none()) {
            (layer.at, layer.queue) = (Some(run), queue);
        }
    });
}

/// At the end of a submission's preparing on host queue `queue`, with
/// `runs` title lists: the lists of the layer's own it recorded, those not
/// placed yet behind every title list, in the order the queues run them
/// (the sends ahead first). For its flight, which lands them
/// ([`layers_landed`]).
pub(crate) fn layers_sent(runs: usize, queue: usize) -> Vec<Layer> {
    if !on() {
        return Vec::new();
    }
    layers_before(runs, queue);
    let mut layers = LAYERS.with(|l| std::mem::take(&mut *l.borrow_mut()));
    layers.sort_by_key(|l| (l.at.unwrap_or(0), !l.ahead));
    layers
}

/// At the end of a submission waited for at once, once it has run: the
/// lists of the layer's own it recorded are not read, as its title lists
/// are not.
pub(crate) fn layers_unread() {
    if !on() {
        return;
    }
    SENT.take();
    let layers = LAYERS.with(|l| std::mem::take(&mut *l.borrow_mut()));
    SPARE.lock().unwrap_or_else(|e| e.into_inner()).extend(layers);
}

/// As a flight lands, before its title list of place `run` in the order
/// they ran (`usize::MAX`: behind the last): its lists of the layer's own
/// that ran before it ([`layers_sent`]), each as [`landed`] lands a list.
/// `sent`: the flight's [`sent_at`].
pub(crate) fn layers_landed(layers: &mut Vec<Layer>, run: usize, sent: Sending) {
    if layers.is_empty() {
        return;
    }
    let n = layers.iter().take_while(|l| l.at.unwrap_or(0) <= run).count();
    let done: Vec<Layer> = layers.drain(..n).collect();
    for layer in &done {
        landed_on(layer.queue, &layer.zones, if layer.ahead { layer.sent } else { sent });
    }
    SPARE.lock().unwrap_or_else(|e| e.into_inner()).extend(done);
}

/// A host queue's row in the profiler, and when the profiler was last told
/// what the queue's clock reads.
struct Row {
    row: larp_tracy::CardRow,
    synced: Mutex<std::time::Instant>,
}

/// Host queue `queue`'s row, made at its first use; the profiler is told
/// the clock's reading again every second.
fn row(queue: usize) -> Option<&'static larp_tracy::CardRow> {
    static ROWS: [OnceLock<Option<Row>>; 2] = [const { OnceLock::new() }; 2];
    let host = crate::host::host()?;
    let row = ROWS[queue]
        .get_or_init(|| {
            let made = host.queue_clock(queue).and_then(|(now, hz)| {
                let name = ["card: graphics queue", "card: compute queue"][queue];
                larp_tracy::CardRow::new(name, now as i64, (1e9 / hz.max(1) as f64) as f32)
            });
            if made.is_none() {
                tracing::warn!(queue, "card time zones: none for this queue; its clock could not be read against ours");
            }
            made.map(|row| Row { row, synced: Mutex::new(std::time::Instant::now()) })
        })
        .as_ref()?;
    let mut synced = row.synced.lock().unwrap_or_else(|e| e.into_inner());
    if synced.elapsed().as_secs() >= 1
        && let Some((now, _)) = host.queue_clock(queue)
    {
        row.row.sync(now as i64);
        *synced = std::time::Instant::now();
    }
    Some(&row.row)
}

/// After the card ran `list` on host queue `queue`, lists in the order it
/// ran them: the list's zones, to the profiler. `sent`: how the list's
/// submission was sent ([`sent_at`]).
pub(crate) fn landed(queue: usize, list: &HostList, sent: Sending) {
    if !on() {
        return;
    }
    landed_on(queue, &list.zones, sent);
}

/// [`landed`] for a list whose marks are `zones`.
fn landed_on(queue: usize, zones: &OnList, sent: Sending) {
    let m = zones.marks();
    let Some(stamps) = m.stamps.as_ref().filter(|_| m.closed == m.marks.len() + 1) else {
        return;
    };
    // SAFETY: the mapped buffer the list's run copied `closed` timestamps
    // into; the run is over.
    let t = unsafe { std::slice::from_raw_parts(stamps.at, m.closed + usize::from(m.probed)) };
    if times() {
        sum(queue, &m.marks, t);
        // The list's end: its close, or behind the read-back a close that
        // measured it took first, so that the time to the next list holds
        // one read-back as any list's does.
        let mut end = t[m.closed - 1];
        if m.probed {
            READ_BACKS[queue].lock().unwrap_or_else(|e| e.into_inner()).add(t[m.closed].saturating_sub(end));
            end = end.max(t[m.closed]);
        }
        SPANS[queue].lock().unwrap_or_else(|e| e.into_inner()).spans.push(Span {
            start: t[0],
            end,
            sent,
            last: m.marks[m.marks.len() - 1].name.clone(),
        });
    }
    if !larp_tracy::ON || !larp_tracy::connected() {
        return;
    }
    let Some(row) = row(queue) else {
        return;
    };
    let same = |a: Option<&str>, b: Option<&str>| a.map(str::as_ptr) == b.map(str::as_ptr);
    let mut i = 0;
    while i < m.marks.len() {
        let scope = m.marks[i].scope;
        let end = (i + 1..m.marks.len()).find(|&j| !same(m.marks[j].scope, scope)).unwrap_or(m.marks.len());
        if let Some(scope) = scope {
            row.begin(scope, t[i] as i64);
        }
        for k in i..end {
            row.begin(&m.marks[k].name, t[k] as i64);
            row.end(t[k + 1] as i64);
        }
        if scope.is_some() {
            row.end(t[end] as i64);
        }
        i = end;
    }
}

/// What the card's time by what ran holds of one kind of work on one queue
/// since the last report: its stretches, their ticks, the longest one's.
#[derive(Default, Clone, Copy)]
struct Sum {
    stretches: u64,
    ticks: u64,
    longest: u64,
}

/// [`Sum`]s by mark name, per host queue.
static SUMS: [Mutex<Option<std::collections::HashMap<String, Sum>>>; 2] = [const { Mutex::new(None) }; 2];

/// Adds a landed list's stretches to the sums of `queue`.
fn sum(queue: usize, marks: &[Mark], t: &[u64]) {
    let mut sums = SUMS[queue].lock().unwrap_or_else(|e| e.into_inner());
    let sums = sums.get_or_insert_with(Default::default);
    let mut phases = PHASES[queue].lock().unwrap_or_else(|e| e.into_inner());
    let phases = phases.get_or_insert_with(Default::default);
    let frame = PRESENTED.load(Ordering::Relaxed);
    let mut per_frame = PER_FRAME.lock().unwrap_or_else(|e| e.into_inner());
    let this_frame = &mut per_frame.get_or_insert_with(Default::default).entry(frame).or_default()[queue];
    for (k, mark) in marks.iter().enumerate() {
        let ticks = t[k + 1].saturating_sub(t[k]);
        let phase = phase_of(mark);
        match this_frame.get_mut(phase) {
            Some(v) => *v += ticks,
            None => {
                this_frame.insert(phase.to_owned(), ticks);
            }
        }
        match phases.get_mut(phase) {
            Some(p) => p.add(frame, ticks),
            None => phases.entry(phase.to_owned()).or_default().add(frame, ticks),
        }
        let s = match sums.get_mut(mark.name.as_ref()) {
            Some(s) => s,
            None => sums.entry(mark.name.as_ref().to_owned()).or_default(),
        };
        s.stretches += 1;
        s.ticks += ticks;
        s.longest = s.longest.max(ticks);
        if work_on() {
            by_phase_add(queue, phase, mark.name.as_ref(), ticks);
        }
    }
}

/// What a stretch counts under in the table by phase ([`report`]): the
/// layer's own work by its name (marks named `layer: …`, in the title's
/// lists or in lists of the layer's), else the title's render phase it
/// was recorded in (the phase hook: `LARP_CARD_TIMES` or a profiler
/// build), else [`NO_PHASE`].
fn phase_of(mark: &Mark) -> &str {
    if mark.name.starts_with(LAYER) {
        return mark.name.as_ref();
    }
    mark.scope.unwrap_or(NO_PHASE)
}

/// The title's work recorded outside any render phase the hook named (all
/// of it for a build without the hook).
const NO_PHASE: &str = "title: no render phase named";

/// The time by phase ([`phase_of`]) on one queue since the last report:
/// all of it, and per frame presented (by the frame in which the list
/// landed, which lags its recording by about as much every frame) for the
/// 95th percentile.
#[derive(Default)]
struct Phase {
    ticks: u64,
    /// The frame `now` is of.
    frame: u64,
    now: u64,
    /// The sums of the frames before `frame` that had any.
    frames: Vec<u64>,
}

impl Phase {
    fn add(&mut self, frame: u64, ticks: u64) {
        if frame != self.frame {
            if self.now > 0 {
                self.frames.push(self.now);
            }
            (self.frame, self.now) = (frame, 0);
        }
        self.now += ticks;
        self.ticks += ticks;
    }

    /// The 95th percentile of the per-frame sums over `frames` frames
    /// (those without any at 0).
    fn p95(mut self, frames: usize) -> u64 {
        if self.now > 0 {
            self.frames.push(self.now);
        }
        let n = frames.max(self.frames.len());
        let rank = (n as f64 * 0.95).ceil() as usize; // 1-based, of n ascending
        let zeros = n - self.frames.len();
        if rank <= zeros {
            return 0;
        }
        self.frames.sort_unstable();
        self.frames[rank - zeros - 1]
    }
}

/// [`Phase`]s by name, per host queue.
static PHASES: [Mutex<Option<std::collections::HashMap<String, Phase>>>; 2] = [const { Mutex::new(None) }; 2];

/// When the last report was made: the frame's wall time in the table.
static REPORTED: Mutex<Option<std::time::Instant>> = Mutex::new(None);

/// What the host spent on the CPU per frame, from the frame line (its
/// last second): preparing submissions, waiting for the card, of the
/// preparing the copies, and copying back.
pub(crate) struct HostCpu {
    /// The frame line's ms a frame: the table's frame time at the first
    /// report, which has no report before it to time from.
    pub frame_ms: f64,
    pub prep_ms: f64,
    pub card_wait_ms: f64,
    pub copies_ms: f64,
    pub copy_back_ms: f64,
}

/// The name of the time on a queue between its lists ([`between`]).
const BETWEEN: &str = "between lists";

/// A list landed on a host queue: its first and last timestamp, how it was
/// sent, and the name of its last mark.
struct Span {
    start: u64,
    end: u64,
    sent: Sending,
    last: Cow<'static, str>,
}

/// A host queue's lists landed since the last report, and of those before
/// the one that reached furthest: its last timestamp, its last mark and
/// its submission.
struct Spans {
    spans: Vec<Span>,
    reach: u64,
    last: Cow<'static, str>,
    submission: u64,
}

/// [`Spans`] per host queue.
static SPANS: [Mutex<Spans>; 2] =
    [const { Mutex::new(Spans { spans: Vec::new(), reach: 0, last: Cow::Borrowed(""), submission: 0 }) }; 2];

/// The time on a host queue that no landed list's timestamps cover
/// ([`between`]).
#[derive(Default)]
struct Gaps {
    all: Sum,
    /// Between two lists of one submission.
    inside: Sum,
    /// Before a submission's first list, until the submission was sent:
    /// the queue had nothing to run.
    unsent: Sum,
    /// Before a submission's first list, from when it was sent; and by the
    /// waits put on the queue ahead of the submission (`WAIT_` bits).
    sent: Sum,
    sent_behind: [Sum; 8],
    /// Of `sent_behind`, the stretches before a submission sent less than
    /// [`SENT_LATE_MS`] before the list ahead of it ended, or after: what
    /// the queue was told to wait for may still have been running.
    sent_late: [Sum; 8],
    /// By the same waits: how long a submission had been sent when the
    /// list ahead of it ended, of those sent before that.
    sent_lead: [Sum; 8],
    /// Before a submission's first list, when it was sent not read.
    unknown: Sum,
    /// `inside` and `sent`, by the last kind of work before the stretch.
    after: std::collections::HashMap<String, Sum>,
}

impl Sum {
    fn add(&mut self, ticks: u64) {
        if ticks > 0 {
            self.stretches += 1;
            self.ticks += ticks;
            self.longest = self.longest.max(ticks);
        }
    }
}

/// A submission sent less than this before the list ahead of it ended is
/// counted apart ([`Gaps`]): the copies and the other queue's work it was
/// put behind are sent just ahead of it, and take about this long or less.
const SENT_LATE_MS: u64 = 1;

/// The time on host queue `queue` since the last report that no landed
/// list's timestamps cover: each stretch from the end of one list to the
/// start of the next, in the order of their timestamps, by how the next
/// came to the queue ([`Gaps`]). The clock at a send is read on the
/// sending thread before the call that sends, so what the host's own
/// queueing of the call takes counts as time the queue had the list.
/// `late`: [`SENT_LATE_MS`] in the queue's ticks.
fn between(queue: usize, late: u64) -> Gaps {
    let mut spans = SPANS[queue].lock().unwrap_or_else(|e| e.into_inner());
    let mut landed = std::mem::take(&mut spans.spans);
    landed.sort_unstable_by_key(|s| s.start);
    let mut gaps = Gaps::default();
    for s in landed {
        if spans.reach != 0 && s.start > spans.reach {
            let gap = s.start - spans.reach;
            gaps.all.add(gap);
            let had = if s.sent.submission != 0 && s.sent.submission == spans.submission {
                gaps.inside.add(gap);
                gap
            } else if s.sent.clock == 0 {
                gaps.unknown.add(gap);
                0
            } else {
                let cut = s.sent.clock.clamp(spans.reach, s.start);
                gaps.unsent.add(cut - spans.reach);
                gaps.sent.add(s.start - cut);
                let behind = usize::from(s.sent.behind & 7);
                gaps.sent_behind[behind].add(s.start - cut);
                let lead = spans.reach.saturating_sub(s.sent.clock);
                gaps.sent_lead[behind].add(lead);
                if lead < late {
                    gaps.sent_late[behind].add(s.start - cut);
                }
                s.start - cut
            };
            if had > 0 {
                match gaps.after.get_mut(spans.last.as_ref()) {
                    Some(sum) => sum.add(had),
                    None => gaps.after.entry(spans.last.as_ref().to_owned()).or_default().add(had),
                }
            }
        }
        if s.end >= spans.reach {
            (spans.reach, spans.last, spans.submission) = (s.end, s.last, s.sent.submission);
        }
    }
    gaps
}

/// With `LARP_CARD_TIMES`, behind the frame line: the card's time since
/// the last report by what ran, over the frames presented since. Per queue the sum of all
/// stretches a frame and the marks full lists did not take; then the
/// heaviest forty kinds of both queues with their milliseconds a frame,
/// stretches a frame and longest stretch, the time between lists
/// ([`between`]) among them but not in the queue's sum (all of it, its
/// parts, what the lists' read-backs took by those measured, and on the
/// graphics queue the three heaviest kinds of work that the time a list
/// was the queue's and not begun followed); then the draws
/// summed over all pipelines by the program of their last stage, the
/// heaviest thirty.
///
/// Before those, the machine-read table (one row a line):
/// `card frame:` the frame's wall time over the window and each queue's
/// busy and idle ms a frame; `card phase:` per queue each phase
/// ([`phase_of`]) with ms a frame, % of the frame and the per-frame 95th
/// percentile, heaviest first, idle among them; `card cpu:` the title's
/// calls and the host's own CPU figures (`cpu`) a frame.
pub(crate) fn report(cpu: &HostCpu) {
    if !times() {
        return;
    }
    let frames = FRAMES.swap(0, Ordering::Relaxed).max(1) as f64;
    let wall_ms = {
        let now = std::time::Instant::now();
        let mut at = REPORTED.lock().unwrap_or_else(|e| e.into_inner());
        at.replace(now).map(|before| (now - before).as_secs_f64() * 1e3)
    };
    // The table by phase: rows per queue, then totals.
    let mut busy_idle = [(0.0f64, 0.0f64); 2];
    let mut phase_rows: Vec<String> = Vec::new();
    let mut all: Vec<(f64, f64, f64, String)> = Vec::new();
    let mut queues = [(0.0, 0); 2];
    // The draws again by the program of their last stage: one pixel
    // program is in many pipelines, each too light for the forty.
    let mut last_stage: std::collections::HashMap<String, f64> = Default::default();
    // Per queue, by the waits put on it: how its submissions stood.
    let mut stood: Vec<String> = Vec::new();
    for queue in 0..2 {
        let hz = crate::host::host().and_then(|h| h.queue_clock(queue)).map(|(_, hz)| hz).filter(|&hz| hz != 0);
        let gaps = between(queue, hz.map_or(0, |hz| hz * SENT_LATE_MS / 1000));
        let Some(sums) = SUMS[queue].lock().unwrap_or_else(|e| e.into_inner()).take() else {
            continue;
        };
        let Some(hz) = hz else {
            continue;
        };
        let ms = |ticks: u64| ticks as f64 * 1e3 / hz as f64;
        queues[queue] = (sums.values().map(|s| ms(s.ticks)).sum::<f64>() / frames, sums.len());
        busy_idle[queue] = (queues[queue].0, ms(gaps.all.ticks) / frames);
        let frame_ms = wall_ms.map_or(cpu.frame_ms, |w| w / frames);
        let queue_name = ["graphics", "compute"][queue];
        let phases = PHASES[queue].lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut rows: Vec<(f64, f64, String)> = phases
            .into_iter()
            .map(|(name, p)| (ms(p.ticks) / frames, ms(p.p95(frames as usize)), name))
            .collect();
        rows.push((busy_idle[queue].1, 0.0, "idle: between lists".to_owned()));
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (mean, p95, name) in rows.into_iter().filter(|r| r.0 >= 0.005) {
            let pct = if frame_ms > 0.0 { mean * 100.0 / frame_ms } else { 0.0 };
            phase_rows.push(format!("card phase: queue={queue_name} ms={mean:.3} pct={pct:.1} p95={p95:.3} name=\"{name}\""));
        }
        let tag = ["", " (compute queue)"][queue];
        for (name, s) in &sums {
            if let Some(programs) = name.strip_prefix(DRAWS) {
                let last = programs.rsplit(" + ").next().unwrap_or(programs);
                *last_stage.entry(last.to_owned()).or_default() += ms(s.ticks) / frames;
            }
        }
        all.extend(
            sums.into_iter()
                .map(|(name, s)| (ms(s.ticks) / frames, s.stretches as f64 / frames, ms(s.longest), format!("{name}{tag}"))),
        );
        let mut gap = |s: Sum, name: String| {
            if s.stretches > 0 {
                all.push((ms(s.ticks) / frames, s.stretches as f64 / frames, ms(s.longest), name));
            }
        };
        gap(gaps.all, format!("{BETWEEN}{tag}"));
        gap(gaps.inside, format!("{BETWEEN}: lists of one submission{tag}"));
        gap(gaps.unsent, format!("{BETWEEN}: a submission not yet sent{tag}"));
        gap(gaps.sent, format!("{BETWEEN}: a submission sent and not begun{tag}"));
        for (behind, s) in gaps.sent_behind.into_iter().enumerate() {
            if s.stretches > 0 {
                let (late, lead) = (gaps.sent_late[behind], gaps.sent_lead[behind]);
                stood.push(format!(
                    "{}{tag} {:.3} ms in {:.1} stretches, of them {:.3} ms in {:.1} before a submission sent under \
                     {SENT_LATE_MS} ms before the list ahead of it ended or after; {:.1} were sent before that, by {:.2} \
                     ms on average and {:.2} at most",
                    behind_name(behind as u8),
                    ms(s.ticks) / frames,
                    s.stretches as f64 / frames,
                    ms(late.ticks) / frames,
                    late.stretches as f64 / frames,
                    lead.stretches as f64 / frames,
                    ms(lead.ticks) / lead.stretches.max(1) as f64,
                    ms(lead.longest),
                ));
            }
            gap(s, format!("{BETWEEN}: a submission sent and not begun, {}{tag}", behind_name(behind as u8)));
        }
        gap(gaps.unknown, format!("{BETWEEN}: when a submission was sent not read{tag}"));
        // What the read-backs of all the lists took, by those measured.
        let mut read = std::mem::take(&mut *READ_BACKS[queue].lock().unwrap_or_else(|e| e.into_inner()));
        (read.ticks, read.stretches) = (read.ticks * PROBE_EVERY, read.stretches * PROBE_EVERY);
        gap(read, format!("{BETWEEN}: the lists' read-backs of their timestamps, by one in {PROBE_EVERY} measured{tag}"));
        if queue == crate::queues::GRAPHICS {
            let mut after: Vec<(String, Sum)> = gaps.after.into_iter().collect();
            after.sort_by_key(|(_, s)| std::cmp::Reverse(s.ticks));
            for (name, s) in after.into_iter().take(3) {
                gap(s, format!("{BETWEEN}: a list the queue had and not begun, after {name}"));
            }
        }
    }
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    let heaviest: Vec<String> =
        all.iter().take(40).map(|(ms, n, longest, name)| format!("{name} {ms:.3} ({n:.1}, {longest:.3})")).collect();
    let mut last_stage: Vec<(String, f64)> = last_stage.into_iter().collect();
    last_stage.sort_by(|a, b| b.1.total_cmp(&a.1));
    let draws: Vec<String> = last_stage.iter().take(30).map(|(name, ms)| format!("{name} {ms:.3}")).collect();
    let draws = if phases() {
        "none (LARP_CARD_TIMES=phases: the title's work is one kind per phase)".to_owned()
    } else {
        format!("the heaviest thirty of {} as ms a frame: {}", last_stage.len(), draws.join("; "))
    };
    tracing::info!(
        "the card's time by what ran (LARP_CARD_TIMES={}), per frame over {frames:.0} frames: graphics queue {:.2} ms in {} kinds, compute \
         queue {:.2} ms in {} kinds, {:.1} marks not taken (list full), {:.1} timestamps taken, {:.1} read-backs \
         recorded; the heaviest as ms a frame (stretches a frame, the longest stretch in ms): {}; the draws of all \
         pipelines by their last stage's program (the pixel program where there is one): {}",
        if phases() { "phases" } else { "1" },
        queues[0].0,
        queues[0].1,
        queues[1].0,
        queues[1].1,
        FULL.swap(0, Ordering::Relaxed) as f64 / frames,
        TAKEN.swap(0, Ordering::Relaxed) as f64 / frames,
        RESOLVES.swap(0, Ordering::Relaxed) as f64 / frames,
        heaviest.join("; "),
        draws
    );
    report_work(frames);
    let frame_ms = wall_ms.map_or(cpu.frame_ms, |w| w / frames);
    tracing::info!(
        "card frame: frames={frames:.0} frame_ms={frame_ms:.3} graphics_busy_ms={:.3} graphics_idle_ms={:.3} \
         compute_busy_ms={:.3} compute_idle_ms={:.3}",
        busy_idle[0].0,
        busy_idle[0].1,
        busy_idle[1].0,
        busy_idle[1].1,
    );
    for row in &phase_rows {
        tracing::info!("{row}");
    }
    // (local) LARP_SHADER_NATIVE_F16=ab: the report above was of one phase; the next is of the other
    // (`crate::pipeline::f16_ab`).
    if crate::pipeline::f16_ab() {
        let (made, refused) = crate::pipeline::f16_alts();
        let was = crate::pipeline::f16_flip();
        tracing::info!(
            "card f16 ab: phase={} frames={frames:.0} frame_ms={frame_ms:.3} graphics_busy_ms={:.3} compute_busy_ms={:.3}              variants={made} refused={refused}",
            if was { "f16" } else { "normal" },
            busy_idle[0].0,
            busy_idle[1].0,
        );
    }
    {
        use crate::framewaits::{Call, call_ms};
        tracing::info!(
            "card cpu: title_execute_ms={:.3} title_present_ms={:.3} title_frame_event_wait_ms={:.3} \
             title_queue_wait_call_ms={:.3} larp_prep_ms={:.3} larp_copies_ms={:.3} larp_card_wait_ms={:.3} \
             larp_copy_back_ms={:.3}",
            call_ms(Call::Execute, frames),
            call_ms(Call::Present, frames),
            call_ms(Call::EventWait, frames) + call_ms(Call::EventPoll, frames),
            call_ms(Call::Wait, frames),
            cpu.prep_ms,
            cpu.copies_ms,
            cpu.card_wait_ms,
            cpu.copy_back_ms,
        );
    }
    worst_report(frames);
    crate::framewaits::report(frames);
    crate::tablefill::report(frames);
    crate::descriptor::stage::ways::report(frames);
    if !stood.is_empty() {
        tracing::info!(
            "the time submissions stood sent and not begun (LARP_CARD_TIMES), per frame over {frames:.0} frames, by the \
             waits put on their queue ahead of them: {}",
            stood.join("; ")
        );
    }
}

/// The rest of the machine-read table: `card pipe:` the title threads' waits
/// for pipelines being made and the pipelines created over the window, per
/// frame; `card worst:` the window's slowest present interval (its frame
/// number, ms, the card's busy ms per queue of the work that landed in it,
/// the pipeline waits in it), then `card worst phase:` rows, its time by
/// phase per queue, heaviest first. The per-frame busy times go to the
/// frame log (`crate::framelog`).
fn worst_report(frames: f64) {
    let now = [
        crate::framelog::PIPE_WAIT_US.load(Ordering::Relaxed),
        crate::framelog::PIPE_WAITS.load(Ordering::Relaxed),
        crate::pipeline::blobs::LOADED.load(Ordering::Relaxed),
        crate::pipeline::blobs::MADE.load(Ordering::Relaxed),
    ];
    let last = std::mem::replace(&mut *PIPES_AT_REPORT.lock().unwrap_or_else(|e| e.into_inner()), now);
    let d: [u64; 4] = std::array::from_fn(|i| now[i].saturating_sub(last[i]));
    tracing::info!(
        "card pipe: frames={frames:.0} wait_ms={:.3} waits={:.2} loaded={:.2} compiled={:.2} wait_ms_total={:.1} waits_total={} loaded_total={} compiled_total={}",
        d[0] as f64 / 1e3 / frames,
        d[1] as f64 / frames,
        d[2] as f64 / frames,
        d[3] as f64 / frames,
        d[0] as f64 / 1e3,
        d[1],
        d[2],
        d[3],
    );
    let (frame, us, pipes) = std::mem::replace(&mut *WORST.lock().unwrap_or_else(|e| e.into_inner()), (0, 0, [0; 2]));
    let per_frame = PER_FRAME.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let hz: [Option<u64>; 2] =
        std::array::from_fn(|q| crate::host::host().and_then(|h| h.queue_clock(q)).map(|(_, hz)| hz).filter(|&hz| hz != 0));
    let ms = |q: usize, ticks: u64| hz[q].map_or(0.0, |hz| ticks as f64 * 1e3 / hz as f64);
    if crate::framelog::on() {
        let rows: Vec<(u64, f64, f64)> = per_frame
            .iter()
            .map(|(f, q)| (*f, ms(0, q[0].values().sum()), ms(1, q[1].values().sum())))
            .collect();
        crate::framelog::gpu_rows(&rows);
    }
    if us == 0 {
        return;
    }
    let empty: [std::collections::HashMap<String, u64>; 2] = Default::default();
    let queues = per_frame.get(&frame).unwrap_or(&empty);
    let busy = [0, 1].map(|q| ms(q, queues[q].values().sum()));
    tracing::info!(
        "card worst: frame={frame} frame_ms={:.3} graphics_busy_ms={:.3} compute_busy_ms={:.3} pipe_wait_ms={:.3} pipe_waits={}",
        f64::from(us) / 1e3,
        busy[0],
        busy[1],
        pipes[0] as f64 / 1e3,
        pipes[1],
    );
    for (q, queue_name) in ["graphics", "compute"].into_iter().enumerate() {
        let mut rows: Vec<(f64, &String)> = queues[q].iter().map(|(name, t)| (ms(q, *t), name)).collect();
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (value, name) in rows.into_iter().filter(|r| r.0 >= 0.05).take(12) {
            tracing::info!("card worst phase: queue={queue_name} ms={value:.3} name=\"{name}\"");
        }
    }
}

/// What the name of a graphics pipeline's work starts with ([`pipeline`];
/// [`report`] finds the draws by it).
const DRAWS: &str = "draws: ";

/// What a pipeline's work goes under: its programs, each by [`program`]
/// and joined by " + ". Made once per pipeline and kept.
pub(crate) fn pipeline(p: &crate::pipeline::host::HostPipeline) -> Cow<'static, str> {
    Cow::Borrowed(p.card_name.get_or_init(|| {
        let programs: Vec<Cow<'static, str>> = p.stages.iter().map(|s| program(s.shader.stage, &s.shader.hash)).collect();
        let text = match (p.compute, programs.is_empty()) {
            (true, true) => "dispatches".to_owned(),
            (true, false) => programs.join(" + "),
            (false, true) => "draws".to_owned(),
            (false, false) => format!("{DRAWS}{}", programs.join(" + ")),
        };
        Box::leak(text.into_boxed_str())
    }))
}

/// A program's name in a mark: the name the names file gives its hash
/// (`LARP_SHADER_NAMES`: a file of lines `hash<TAB>name`, read once),
/// else its stage and hash. With the sums on, the stage and hash follow a
/// name: the sums are read to find a program by.
pub(crate) fn program(stage: &str, hash: &str) -> Cow<'static, str> {
    static NAMES: OnceLock<std::collections::HashMap<String, String>> = OnceLock::new();
    let names = NAMES.get_or_init(|| {
        let text = std::env::var_os("LARP_SHADER_NAMES").and_then(|path| std::fs::read_to_string(path).ok());
        text.iter()
            .flat_map(|t| t.lines())
            .filter_map(|line| {
                let mut columns = line.split('\t');
                let (hash, name) = (columns.next()?, columns.next()?);
                (!name.is_empty()).then(|| (hash.to_owned(), name.to_owned()))
            })
            .collect()
    });
    match names.get(hash) {
        Some(name) if times() => Cow::Owned(format!("{name} [{stage} {hash}]")),
        Some(name) => Cow::Owned(name.clone()),
        None => Cow::Owned(format!("{stage} {hash}")),
    }
}

#[cfg(test)]
mod tests {
    use super::{BLOCK, Mark, Mode, NO_PHASE, Phase, merge, mode_of, phase_of};
    use std::borrow::Cow;

    #[test]
    fn phase_sums_by_frame_and_p95() {
        let sums = || {
            let mut p = Phase::default();
            // Frame f has f ticks, in two stretches for even frames.
            for f in 1..=20u64 {
                if f % 2 == 0 {
                    p.add(f, f / 2);
                    p.add(f, f / 2);
                } else {
                    p.add(f, f);
                }
            }
            p
        };
        assert_eq!(sums().ticks, 210);
        // Over 20 frames: rank 19 of 1..=20.
        assert_eq!(sums().p95(20), 19);
        // Over 40, 20 of them without any: rank 38 of 40, 18.
        assert_eq!(sums().p95(40), 18);
        // Over 100: rank 95, 80 zeros below, 15. Over 400: among the zeros.
        assert_eq!(sums().p95(100), 15);
        assert_eq!(sums().p95(400), 0);
    }

    #[test]
    fn layer_work_goes_by_its_name() {
        let own = Mark { scope: Some("phase 35: g-buffer"), name: Cow::Borrowed("layer: preludes") };
        let title = Mark { scope: Some("phase 35: g-buffer"), name: Cow::Borrowed("draws: x") };
        let none = Mark { scope: None, name: Cow::Borrowed("dispatches") };
        assert_eq!(phase_of(&own), "layer: preludes");
        assert_eq!(phase_of(&title), "phase 35: g-buffer");
        assert_eq!(phase_of(&none), NO_PHASE);
    }

    #[test]
    fn modes_from_the_variable() {
        assert_eq!(mode_of(None), Mode::Off);
        assert_eq!(mode_of(Some("")), Mode::Off);
        assert_eq!(mode_of(Some("0")), Mode::Off);
        assert_eq!(mode_of(Some("1")), Mode::Full);
        assert_eq!(mode_of(Some("yes")), Mode::Full);
        assert_eq!(mode_of(Some("phases")), Mode::Phases);
        assert_eq!(mode_of(Some("Phases")), Mode::Phases);
        assert_eq!(mode_of(Some("phase")), Mode::Phases);
    }

    #[test]
    fn neighbouring_blocks_read_back_together() {
        let b = BLOCK;
        // Heap 1: blocks 0, 1, 2 (one range to block 2's count) and 5
        // alone; heap 2: block 1; a block twice (a list sent twice) once.
        let blocks = vec![(1, 2 * b, 3), (2, b, 7), (1, 0, 5), (1, 5 * b, 2), (1, b, 9), (1, 5 * b, 2)];
        assert_eq!(merge(blocks), vec![(1, 0, 2 * b + 3), (1, 5 * b, 2), (2, b, 7)]);
        assert_eq!(merge(vec![(1, 3 * b, 4)]), vec![(1, 3 * b, 4)]);
        assert!(merge(Vec::new()).is_empty());
    }
}

/// `LARP_CARD_TIMES=1` diagnostics: what each program recorded, by the
/// title's render phase, for the table by phase and program
/// ([`report_work`]): calls (draws or dispatches, direct or indirect),
/// thread groups and threads of direct dispatches, vertices or indices
/// times instances of direct draws, and how many of the calls came behind
/// a barrier group of the title's recorded since the call before on the
/// thread.
#[derive(Default, Clone, Copy)]
struct Work {
    calls: u64,
    direct: u64,
    groups: u64,
    threads: u64,
    prims: u64,
    after_barrier: u64,
}

type WorkKey = (Option<&'static str>, &'static str);

static WORK: Mutex<Option<std::collections::HashMap<WorkKey, Work>>> = Mutex::new(None);
/// Barrier groups of the title's recorded, by phase.
static BARRIERS: Mutex<Option<std::collections::HashMap<Option<&'static str>, u64>>> = Mutex::new(None);
/// The times by phase and mark name, per queue (full mode).
static BY_PHASE: [Mutex<Option<std::collections::HashMap<(String, String), Sum>>>; 2] =
    [const { Mutex::new(None) }; 2];

thread_local! {
    static LAST_WORK: Cell<Option<WorkKey>> = const { Cell::new(None) };
    static BARRIER_SINCE: Cell<bool> = const { Cell::new(false) };
}

#[inline(always)]
fn work_on() -> bool {
    mode() == Mode::Full
}

fn work_add(key: WorkKey, f: impl FnOnce(&mut Work)) {
    let mut w = WORK.lock().unwrap_or_else(|e| e.into_inner());
    f(w.get_or_insert_with(Default::default).entry(key).or_default());
}

/// A draw or dispatch of `p` bound (full mode only).
#[inline(always)]
pub(crate) fn work_call(p: &crate::pipeline::host::HostPipeline) {
    if !work_on() {
        return;
    }
    let Cow::Borrowed(name) = pipeline(p) else { return };
    let key = (SCOPE.get(), name);
    LAST_WORK.set(Some(key));
    let barrier = BARRIER_SINCE.replace(false);
    work_add(key, |w| {
        w.calls += 1;
        w.after_barrier += u64::from(barrier);
    });
}

/// A direct dispatch of `groups` thread groups of `group` threads each by
/// the program last bound on this thread.
#[inline(always)]
pub(crate) fn work_groups(groups: [u32; 3], group: Option<[u32; 3]>) {
    if !work_on() {
        return;
    }
    let Some(key) = LAST_WORK.get() else { return };
    let n: u64 = groups.iter().map(|&g| u64::from(g)).product();
    let per: u64 = group.map_or(0, |g| g.iter().map(|&g| u64::from(g)).product());
    work_add(key, |w| {
        w.direct += 1;
        w.groups += n;
        w.threads += n * per;
    });
}

/// A direct draw of `count` vertices or indices times instances.
#[inline(always)]
pub(crate) fn work_prims(count: u64) {
    if !work_on() {
        return;
    }
    let Some(key) = LAST_WORK.get() else { return };
    work_add(key, |w| {
        w.direct += 1;
        w.prims += count;
    });
}

/// A barrier group call of the title's recorded on this thread.
#[inline(always)]
pub(crate) fn work_barrier() {
    if !work_on() {
        return;
    }
    BARRIER_SINCE.set(true);
    let mut b = BARRIERS.lock().unwrap_or_else(|e| e.into_inner());
    *b.get_or_insert_with(Default::default).entry(SCOPE.get()).or_default() += 1;
}

fn by_phase_add(queue: usize, phase: &str, name: &str, ticks: u64) {
    let mut m = BY_PHASE[queue].lock().unwrap_or_else(|e| e.into_inner());
    let s = m.get_or_insert_with(Default::default).entry((phase.to_owned(), name.to_owned())).or_default();
    s.stretches += 1;
    s.ticks += ticks;
    s.longest = s.longest.max(ticks);
}

/// The table by phase and program (full mode): `card prog:` rows, every
/// (queue, phase, mark) at 0.01 ms a frame or more, with the work counts
/// per frame; and `card barriers:` per phase.
fn report_work(frames: f64) {
    if !work_on() {
        return;
    }
    let work = WORK.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut by_name: std::collections::HashMap<(&str, &str), Work> = Default::default();
    for ((scope, name), w) in &work {
        by_name.insert((scope.unwrap_or(NO_PHASE), name), *w);
    }
    for queue in 0..2 {
        let Some(hz) = crate::host::host().and_then(|h| h.queue_clock(queue)).map(|(_, hz)| hz).filter(|&hz| hz != 0)
        else {
            continue;
        };
        let rows = BY_PHASE[queue].lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut rows: Vec<_> = rows.into_iter().collect();
        rows.sort_by_key(|(_, s)| std::cmp::Reverse(s.ticks));
        for ((phase, name), s) in rows {
            let ms = s.ticks as f64 * 1e3 / hz as f64 / frames;
            if ms < 0.01 {
                continue;
            }
            let w = by_name.get(&(phase.as_str(), name.as_str())).copied().unwrap_or_default();
            tracing::info!(
                "card prog: queue={} ms={ms:.3} stretches={:.1} longest={:.3} calls={:.1} direct={:.1} groups={:.0} \
                 threads={:.0} prims={:.0} after_barrier={:.1} phase=\"{phase}\" name=\"{name}\"",
                ["graphics", "compute"][queue],
                s.stretches as f64 / frames,
                s.longest as f64 * 1e3 / hz as f64,
                w.calls as f64 / frames,
                w.direct as f64 / frames,
                w.groups as f64 / frames,
                w.threads as f64 / frames,
                w.prims as f64 / frames,
                w.after_barrier as f64 / frames,
            );
        }
    }
    let barriers = BARRIERS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    for (scope, n) in barriers {
        tracing::info!("card barriers: calls={:.1} phase=\"{}\"", n as f64 / frames, scope.unwrap_or(NO_PHASE));
    }
}

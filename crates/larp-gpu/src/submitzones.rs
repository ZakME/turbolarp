//! The submit path's zones in the profiler (builds that are its client,
//! `larp_tracy::ON`; nothing otherwise): the title's queue calls and
//! present, the frame event wait, the layer's places around a submission
//! ([`enter`]), the stages of a submission one after another inside it
//! ([`submission`], [`to`]), and the waits and host calls inside those
//! ([`within`], [`host`]).
//!
//! A place entered is a zone until its guard goes; a stage is a zone from
//! its [`to`] until the next one or the end of the place it is in. A place
//! entered inside a stage is a zone inside the stage's, its own stages end
//! with it, and the stage goes on after it: zones end in the order they
//! began.
//! A reader of the trace finds the frames by "the title's present".

use std::cell::{Cell, RefCell};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use larp_tracy::Zone;

/// `LARP_SUBMIT_TIMES=1` (local fps work): the time spent in each place and
/// stage of the submit path is summed without a profiler and reported with
/// the frame line ([`report`]), per frame. Nothing otherwise.
fn times_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_SUBMIT_TIMES").is_some_and(|v| v == "1"))
}

const PLACES: usize = Place::FrameWait as usize + 1;
const PLACE_NAMES: [&str; PLACES] = [
    "lock", "plan", "blocked", "sweep", "begin", "ask_once", "steps", "preludes", "flush", "snapshots",
    "pieces_send", "texture_send", "small_send", "card_before", "execute", "after", "sync", "queue", "join",
    "most", "land", "release", "present", "signal", "wait", "frame_wait",
];
/// Microseconds per place (exclusive: a place entered inside another stops the outer's clock).
static TIMES: [AtomicU64; PLACES] = [const { AtomicU64::new(0) }; PLACES];
/// Entries per place.
static ENTRIES: [AtomicU64; PLACES] = [const { AtomicU64::new(0) }; PLACES];
/// Microseconds per [`Kind`] (inclusive), and their counts.
static KIND_TIMES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

thread_local! {
    /// The place whose clock runs on this thread, and since when.
    static CUR: Cell<Option<(Place, Instant)>> = const { Cell::new(None) };
}

fn charge() -> Option<Place> {
    let cur = CUR.with(Cell::take);
    if let Some((p, t)) = cur {
        TIMES[p as usize].fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        return Some(p);
    }
    None
}

fn start(p: Place) {
    ENTRIES[p as usize].fetch_add(1, Ordering::Relaxed);
    CUR.with(|c| c.set(Some((p, Instant::now()))));
}

fn resume(p: Place) {
    CUR.with(|c| c.set(Some((p, Instant::now()))));
}

/// The sums since the last report, per frame, as one log line.
pub(crate) fn report(frames: f64) {
    if !times_on() || frames <= 0.0 {
        return;
    }
    let mut rows: Vec<(f64, f64, &str)> = (0..PLACES)
        .map(|i| {
            let us = TIMES[i].swap(0, Ordering::Relaxed) as f64;
            let n = ENTRIES[i].swap(0, Ordering::Relaxed) as f64;
            (us / 1000.0 / frames, n / frames, PLACE_NAMES[i])
        })
        .filter(|r| r.0 >= 0.005)
        .collect();
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    let total: f64 = rows.iter().map(|r| r.0).sum();
    let kinds: Vec<String> = ["landings", "lock", "host"]
        .iter()
        .enumerate()
        .map(|(i, n)| {
            let us = KIND_TIMES[2 * i].swap(0, Ordering::Relaxed) as f64;
            let c = KIND_TIMES[2 * i + 1].swap(0, Ordering::Relaxed) as f64;
            format!("{n}={:.3}ms/{:.1}", us / 1000.0 / frames, c / frames)
        })
        .collect();
    let line: Vec<String> = rows.iter().map(|(ms, n, name)| format!("{name}={ms:.3}ms/{n:.1}")).collect();
    tracing::info!(
        "submit times (LARP_SUBMIT_TIMES) per frame: total {total:.3} ms: {}; within: {}",
        line.join(" "),
        kinds.join(" ")
    );
}

/// A timed [`Kind`] (inclusive), until it goes.
pub(crate) struct KindTimer(Option<(usize, Instant)>, Zone);

impl Drop for KindTimer {
    fn drop(&mut self) {
        if let Some((k, t)) = self.0.take() {
            KIND_TIMES[2 * k].fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
            KIND_TIMES[2 * k + 1].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// A place or stage that has a zone.
#[derive(Clone, Copy)]
pub(crate) enum Place {
    // `Host::submit`, stage by stage.
    /// Waiting for the submission lock.
    Lock,
    /// `plan_card_order`.
    Plan,
    /// `late_blocked` and the settle or wait it asks for.
    Blocked,
    /// The sweep, with the settle made for it.
    Sweep,
    /// `make_waiting`, `shadow::preparing`.
    Begin,
    /// The one write-watch asking, its rechecks and the settles they ask for.
    AskOnce,
    /// `run_deferred` of each list (with its planned fills' wait).
    Steps,
    /// `prelude` of each list.
    Preludes,
    /// `Batch::flush`.
    Flush,
    /// `ask_once_end`, `take_snapshots`, the settle for card results.
    Snapshots,
    PiecesSend,
    TextureSend,
    SmallSend,
    CardBefore,
    /// The host's `ExecuteCommandLists` of the lists, its `Signal`, the
    /// card clock's signal.
    Execute,
    /// After the send: the ranges the flight declares, until the return.
    After,
    /// A submission that is waited for: from its execute to the return.
    Sync,
    // Outside `Host::submit`.
    /// The title's `ExecuteCommandLists`, outside what is below.
    Queue,
    /// `execute_late` around its submission: joining the line of flights.
    Join,
    /// `execute_late` after the join: the settle or wait it asks for
    /// (fewer than 256 lists in the air; bottom-of-pipe writes).
    Most,
    /// `land`: landed flights' lists reset and kept.
    Land,
    /// `queue::release_held`, outside the submissions it makes.
    Release,
    /// The title's present, outside the above.
    Present,
    /// The title's queue `Signal`.
    Signal,
    /// The title's queue `Wait`.
    Wait,
    /// The frame event wait (`frame::wait`, sleeping to the tick).
    FrameWait,
}

/// A wait or host call inside a place ([`within`]).
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// Waiting for flights to land, or for the card.
    Landings,
    /// Waiting for the submission lock outside a submission.
    Lock,
    /// A host call of the layer's own: list resets and closes,
    /// `ExecuteCommandLists`, `UpdateTileMappings`, signals.
    Host,
}

thread_local! {
    /// The zone of the stage this thread is in.
    static STAGE: RefCell<Option<Zone>> = const { RefCell::new(None) };
}

fn of(place: Place) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match place {
        Place::Lock => at!("submit: the submission lock"),
        Place::Plan => at!("submit: plan_card_order"),
        Place::Blocked => at!("submit: late_blocked"),
        Place::Sweep => at!("submit: sweep"),
        Place::Begin => at!("submit: make_waiting"),
        Place::AskOnce => at!("submit: the write-watch asking"),
        Place::Steps => at!("submit: steps (copies, refreshes, fills)"),
        Place::Preludes => at!("submit: preludes"),
        Place::Flush => at!("submit: flushes"),
        Place::Snapshots => at!("submit: snapshots"),
        Place::PiecesSend => at!("submit: pieces_send"),
        Place::TextureSend => at!("submit: texture_send"),
        Place::SmallSend => at!("submit: small_send"),
        Place::CardBefore => at!("submit: card_before"),
        Place::Execute => at!("submit: execute and signal"),
        Place::After => at!("submit: after the send"),
        Place::Sync => at!("submit: waited-for submission"),
        Place::Queue => at!("the title's ExecuteCommandLists"),
        Place::Join => at!("execute_late: join the line"),
        Place::Most => at!("execute_late: the wait under 256 lists"),
        Place::Land => at!("land: lists reset"),
        Place::Release => at!("release_held"),
        Place::Present => at!("the title's present"),
        Place::Signal => at!("the title's queue Signal"),
        Place::Wait => at!("the title's queue Wait"),
        Place::FrameWait => at!("frame event wait"),
    })
}

/// A place's zone and the stage it interrupts, until the guard goes.
#[must_use]
pub(crate) struct Opened {
    zone: Option<Zone>,
    outer: Option<Zone>,
    /// With the sums on: the place whose clock this one stopped.
    timed: Option<Option<Place>>,
}

/// In `place` until the guard goes.
pub(crate) fn enter(place: Place) -> Opened {
    let timed = times_on().then(|| {
        let outer = charge();
        start(place);
        outer
    });
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, timed };
    }
    let zone = of(place);
    let outer = STAGE.with(|s| s.take());
    Opened { zone: Some(zone), outer, timed }
}

/// `Host::submit` until the guard goes: its first stage is the lock.
pub(crate) fn submission() -> Opened {
    let timed = times_on().then(|| {
        let outer = charge();
        start(Place::Lock);
        outer
    });
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, timed };
    }
    let zone = larp_tracy::zone!("submission");
    let outer = STAGE.with(|s| s.replace(Some(of(Place::Lock))));
    Opened { zone: Some(zone), outer, timed }
}

impl Drop for Opened {
    fn drop(&mut self) {
        if let Some(outer) = self.timed.take() {
            charge();
            if let Some(p) = outer {
                resume(p);
            }
        }
        if !larp_tracy::ON {
            return;
        }
        // Its last stage, then itself, then the stage it interrupted
        // goes on: zones end in the order they began.
        drop(STAGE.with(|s| s.take()));
        drop(self.zone.take());
        let outer = self.outer.take();
        STAGE.with(|s| *s.borrow_mut() = outer);
    }
}

/// The next stage of a submission (or the next part of a place).
pub(crate) fn to(place: Place) {
    if times_on() {
        charge();
        start(place);
    }
    if !larp_tracy::ON {
        return;
    }
    drop(STAGE.with(|s| s.take()));
    let next = of(place);
    STAGE.with(|s| *s.borrow_mut() = Some(next));
}

/// A wait or host call, a zone until it goes.
pub(crate) fn within(kind: Kind) -> KindTimer {
    use larp_tracy::location as at;
    let timed = times_on().then(|| (kind as usize, Instant::now()));
    if !larp_tracy::connected() {
        return KindTimer(timed, Zone::off());
    }
    KindTimer(
        timed,
        Zone::at(match kind {
            Kind::Landings => at!("wait: landings or the card"),
            Kind::Lock => at!("wait: the submission lock"),
            Kind::Host => at!("host call"),
        }),
    )
}

/// `f`, a host call of the layer's own ([`Kind::Host`]).
pub(crate) fn host<R>(f: impl FnOnce() -> R) -> R {
    let _host = within(Kind::Host);
    f()
}

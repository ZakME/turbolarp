//! The submit worker (`LARP_SUBMIT_WORKER=1`; local port from a community perf
//! tree, where it is on by default, off here unless set): the title's
//! queue calls hand their heavy part to one thread of ours and return.
//!
//! What the title's call still does itself (`crate::queue`): everything
//! that reads the title's command list objects, which it may reset as soon
//! as `ExecuteCommandLists` returns: which lists wait for memory values
//! (`crate::list::cut_list`), the host sides taken from them
//! (`crate::list::detach`, `crate::list::detach_parts`), frame generation's
//! note of an upscaler dispatch among them. What the worker does, in the
//! order the title called, over all its queues at once (one line, so the
//! order between queues is the title's too): the queue's holding of what
//! comes after an unmet wait, the host submission (`Host::submit`: plan,
//! sweep, refreshes of title memory, uploads, snapshots, the card's
//! compares, `ExecuteCommandLists` and signals on the host queues), the
//! title's queue signals and waits, and the look at what other queues hold.
//!
//! Why reading title memory later is allowed: the console's GPU reads it
//! when the list runs, after the call has returned, and the title may
//! change what a list reads only once a fence says the list has run. A
//! fence moves only when the worker has run the signal (which is behind
//! the submission in the line, as on the queue), so the title can never
//! see work done that the worker has not yet sent.
//!
//! Where the line is waited for ([`flush`]): a present (it shows what was
//! submitted before it, and runs what queues still hold), a blocking fence
//! wait with no event, a queue's suspend, and the last release of a queue
//! or of a fence (what is in the line names them).
//!
//! The worker never waits for a fence: a wait on a title queue for a value
//! not reached holds what comes after it on that queue
//! (`crate::queue`'s `Held`) and the worker goes on, so a signal given
//! after the wait (on another queue, or by the CPU) is reached.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Once, OnceLock};

use larp_core::ordered::Ordered;

static LINE: Ordered<Job> = Ordered::new();

/// Since the last frame-rate line: [0] the title's `ExecuteCommandLists`
/// calls, [1] their microseconds (the whole call, on the title's thread),
/// [2] jobs run by the worker, [3] the worker's busy microseconds, [4]
/// flushes that waited, [5] their microseconds, [6] the depth found by each
/// job given (summed, for a mean), [7] jobs given.
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

thread_local! {
    /// On the worker's thread: a flush there would wait for itself.
    static ON_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// (local) Whether the worker takes calls now: always with `=1`; with
/// `=ab:<seconds>` it is switched on and off every that many seconds
/// ([`ab`]), for a comparison inside one run.
static LIVE: AtomicBool = AtomicBool::new(true);
/// Whether the worker's thread was started (a flush before it is nothing).
static STARTED: AtomicBool = AtomicBool::new(false);

/// `LARP_SUBMIT_WORKER`: (asked, A/B period in seconds).
fn asked() -> (bool, Option<u64>) {
    static ASKED: OnceLock<(bool, Option<u64>)> = OnceLock::new();
    *ASKED.get_or_init(|| {
        let set = std::env::var_os("LARP_SUBMIT_WORKER").and_then(|v| v.to_str().map(|v| v.trim().to_ascii_lowercase()));
        match set.as_deref() {
            Some("1" | "on" | "true" | "yes") => (true, None),
            Some(v) if v.starts_with("ab") => {
                let secs = v.trim_start_matches("ab").trim_start_matches([':', '=']).parse::<u64>().ok();
                (true, Some(secs.filter(|&s| s >= 2).unwrap_or(10)))
            }
            _ => (false, None),
        }
    })
}

/// Whether the worker runs the title's queue calls: with
/// `LARP_SUBMIT_WORKER=1` (or `on`/`true`/`yes`, or `ab:<seconds>`, see
/// [`LIVE`]), and only with submissions sent ahead (`crate::host::late`),
/// whose lists are taken from the title's at the call; without that the
/// host lists are run in place and waited for.
fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let (asked, ab) = asked();
        let on = asked && crate::host::late();
        if asked && !on {
            tracing::warn!("submit worker: LARP_SUBMIT_WORKER=1 needs submissions sent ahead (no LARP_GPU_TIMING); off");
        }
        tracing::info!(on, ab_seconds = ?ab, "perf: the title's queue calls on a submit worker thread (LARP_SUBMIT_WORKER)");
        on
    })
}

/// Whether the worker takes the title's queue calls now.
pub(crate) fn on() -> bool {
    enabled() && LIVE.load(Ordering::Acquire)
}

/// (local) `LARP_SUBMIT_WORKER=ab:<seconds>`: switches the worker every
/// period and logs each period's presents a second (the first second after
/// a switch left out), worker on and off in turn.
fn ab(period: u64) {
    let mut on = LIVE.load(Ordering::Acquire);
    loop {
        std::thread::sleep(std::time::Duration::from_secs(1));
        let (f0, t0) = (crate::queue::presented(), std::time::Instant::now());
        std::thread::sleep(std::time::Duration::from_secs(period.saturating_sub(1)));
        let (frames, secs) = (crate::queue::presented() - f0, t0.elapsed().as_secs_f64());
        tracing::info!(
            worker = on,
            frames,
            secs = format_args!("{secs:.1}"),
            fps = format_args!("{:.2}", frames as f64 / secs),
            "submit worker A/B phase (LARP_SUBMIT_WORKER=ab)"
        );
        on = !on;
        LIVE.store(on, Ordering::Release);
    }
}

/// One title queue call's work, for the worker's thread.
struct Job(Box<dyn FnOnce()>);
// SAFETY: a job holds the host sides taken from the title's lists and the
// addresses of the title's queue and fence objects. The layer already runs
// the same things on other threads (what a queue holds behind a wait is
// sent by whichever thread looks at it: a title thread, the value watcher,
// the landing helper); queues and fences are not freed while the line
// names them ([`flush`] at their last release).
unsafe impl Send for Job {}

/// Gives `work` to the worker, behind everything given before it.
pub(crate) fn give(work: impl FnOnce() + 'static) {
    static WORKER: Once = Once::new();
    WORKER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("larp-submit".into()).spawn(worker) {
            crate::host::fail(format_args!("submit worker: no thread ({e})"));
        }
        STARTED.store(true, Ordering::Release);
        if let (_, Some(period)) = asked() {
            let _ = std::thread::Builder::new().name("larp-submit-ab".into()).spawn(move || ab(period));
        }
    });
    let (_, ahead) = LINE.give(Job(Box::new(work)));
    STATS[6].fetch_add(ahead, Ordering::Relaxed);
    STATS[7].fetch_add(1, Ordering::Relaxed);
}

fn worker() {
    crate::host::frame_thread();
    // (local) At the priority of the title's threads that make its frames
    // (HIGHEST in the title's process at normal class): the worker does the
    // submissions their thread did, and at normal it was put behind them on
    // the fast cores, the card waiting for work it had not sent yet.
    #[cfg(windows)]
    // SAFETY: the calling thread's own priority.
    unsafe {
        use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST};
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
    larp_tracy::thread_name("larp: submit worker");
    ON_WORKER.with(|w| w.set(true));
    loop {
        let job = {
            let _idle = crate::stall::doing(crate::stall::Doing::Idle, 0);
            LINE.take()
        };
        let started = std::time::Instant::now();
        // A job that panics must not leave a present waiting for good.
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(job.0)).is_err() {
            static ONCE: AtomicBool = AtomicBool::new(false);
            if !ONCE.swap(true, Ordering::Relaxed) {
                tracing::error!("submit worker: a queue call's work panicked; the line goes on");
            }
        }
        STATS[2].fetch_add(1, Ordering::Relaxed);
        STATS[3].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        LINE.finished();
    }
}

/// Waits until the worker has run everything given before the call (on
/// the worker's own thread: nothing, it runs in order already). Never
/// called with a lock the worker's jobs take (the submission lock,
/// `crate::queue`'s `RELEASING`).
pub(crate) fn flush() {
    // (local) Not `on()`: with the A/B switch off, what the worker was given
    // before still goes ahead of a call run in place.
    if !STARTED.load(Ordering::Acquire) || ON_WORKER.with(|w| w.get()) {
        return;
    }
    let started = std::time::Instant::now();
    if LINE.flush() {
        STATS[4].fetch_add(1, Ordering::Relaxed);
        STATS[5].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// The title's `ExecuteCommandLists` call that began at `since` returns.
pub(crate) fn executed(since: std::time::Instant) {
    STATS[0].fetch_add(1, Ordering::Relaxed);
    STATS[1].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// The frame-rate line's: per frame, the title's submissions and the time
/// its calls took, and with the worker its depth, busy time and the
/// presents' waits for it.
pub(crate) fn line(frames: f64) {
    let s = STATS.each_ref().map(|s| s.swap(0, Ordering::Relaxed));
    let most = LINE.take_most();
    if s[0] == 0 && s[2] == 0 {
        return;
    }
    let per = |v: u64| v as f64 / frames;
    let ms = |v: u64| v as f64 / 1000.0 / frames;
    if !on() {
        tracing::info!(
            "submit worker: off; title ECL per frame {:.1} calls, {:.3} ms (title side)",
            per(s[0]),
            ms(s[1]),
        );
        return;
    }
    tracing::info!(
        "submit worker: title ECL per frame {:.1} calls, {:.3} ms (title side); worker per frame {:.1} jobs, \
         busy {:.3} ms; depth mean {:.2} at a give, most {most}; flushes that waited per frame {:.2}, {:.3} ms",
        per(s[0]),
        ms(s[1]),
        per(s[2]),
        ms(s[3]),
        if s[7] > 0 { s[6] as f64 / s[7] as f64 } else { 0.0 },
        per(s[4]),
        ms(s[5]),
    );
}

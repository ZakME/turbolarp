//! Measuring a change while the title runs: switches that flip back and
//! forth in one run, so that both sides are measured in the same scene.
//!
//! `LARP_AB=<seconds>,<FLAG>[,<FLAG>..]` (the names of on/off flags read
//! through [`crate::perf_flags::env_bool`] that can be flipped, see
//! [`FLIPPABLE`]). Every
//! `<seconds>` the next phase begins, at a present: flag number `n` is on in
//! the phases whose number has bit `n`, so all combinations follow one
//! another, over and over. Each phase's frame times are logged at its end
//! (the frames of its first second left out), with the draws a frame and
//! the process's CPU time a frame. A flag named here does not go by its own
//! variable any more.
//!
//! Why: two runs of a title on a PC differ by 30 % or more in what they
//! draw and where they stand, so a change that is worth a few percent
//! cannot be told from one run to the next. Phases a few seconds apart in
//! one scene can: `tools/ab.py` pairs each phase with the one next to it
//! that differs by one flag only, and gives the median gain with a sign
//! test and a 95 % interval.
//!
//! A flag flips at a present, while the title's other threads go on, so only
//! a flag whose every read is a free choice between two paths that are both
//! right can be named: [`FLIPPABLE`] lists them. `LARP_OPT_COPY_BATCH` is
//! read twice in one submission (`pieces_send` is skipped at one read and
//! `small_and_heap_send` takes it over at the other), and
//! `LARP_OPT_LIST_REUSE` and `LARP_OPT_VIEW_MIRROR` keep what they decided
//! in a structure (`dirty`, `has_away`, `strides_held`): a flip between two
//! reads could skip or repeat an upload for a frame, so they are refused
//! until each is read once per operation.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// The flags that can be flipped while the title runs: `LARP_FAST_HEAP_TABLES`
/// only probes a cache (off, the probe is skipped), and each read of
/// `LARP_OPT_RELEASE_HELD` picks between two ways to release that are both
/// right at that moment (a recheck a caller left to the pass holding
/// `RELEASING` is honoured whatever the flag reads by then, so a flip cannot
/// lose it).
/// `LARP_OPT_STATE_DEDUP` only leaves out a set of the value the list has
/// (the value kept is the same on or off), and `LARP_OPT_SKIP_UNTOUCHED_LISTS`
/// is read once for each list of a submission (an empty list sent or left
/// out: both right).
const FLIPPABLE: [&str; 4] =
    ["LARP_FAST_HEAP_TABLES", "LARP_OPT_RELEASE_HELD", "LARP_OPT_STATE_DEDUP", "LARP_OPT_SKIP_UNTOUCHED_LISTS"];

struct Asked {
    seconds: f64,
    switches: Vec<String>,
}

fn parse(text: &str) -> Option<Asked> {
    let mut parts = text.split(',').map(str::trim);
    let seconds = parts.next()?.parse::<f64>().ok().filter(|s| *s > 1.0)?;
    let switches: Vec<String> = parts
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    (!switches.is_empty() && switches.iter().all(|s| FLIPPABLE.contains(&s.as_str())))
        .then_some(Asked { seconds, switches })
}

fn asked() -> Option<&'static Asked> {
    static ASKED: OnceLock<Option<Asked>> = OnceLock::new();
    ASKED
        .get_or_init(|| {
            let text = std::env::var("LARP_AB").ok()?;
            let asked = parse(&text);
            if asked.is_none() {
                tracing::warn!(
                    "LARP_AB={text:?} ignored: it is <seconds above 1>,<flag>[,<flag>] with flags among {FLIPPABLE:?}"
                );
            }
            asked
        })
        .as_ref()
}

/// The switches that are on now, a bit each.
static BITS: AtomicU32 = AtomicU32::new(0);

/// Whether `switch` is on now, if it is one of those that flip.
pub(crate) fn pick(switch: &str) -> Option<bool> {
    let asked = asked()?;
    let bit = asked.switches.iter().position(|s| s == switch)?;
    Some(BITS.load(Relaxed) >> bit & 1 != 0)
}

/// What the run has seen of the phase under way.
struct Phase {
    started: std::time::Instant,
    number: u64,
    began: std::time::Instant,
    last: std::time::Instant,
    drawn: u64,
    frames: Vec<f32>,
    draws: u64,
    /// The process's CPU time (ms) and the time, when the first counted frame
    /// of the phase ended.
    cpu_from: Option<(f64, std::time::Instant)>,
}

/// The process's CPU time so far, user and kernel, all threads, in
/// milliseconds.
fn process_cpu_ms() -> f64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: out parameters of a query on the current process.
    if unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut created,
            &mut exited,
            &mut kernel,
            &mut user,
        )
    } == 0
    {
        return 0.0;
    }
    let ms = |t: FILETIME| {
        ((u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime)) as f64 / 1e4
    };
    ms(kernel) + ms(user)
}

/// The frames' mean, median and ninth decile.
fn summary(frames: &mut [f32]) -> (f32, f32, f32) {
    if frames.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mean = frames.iter().sum::<f32>() / frames.len() as f32;
    frames.sort_by(f32::total_cmp);
    (
        mean,
        frames[frames.len() / 2],
        frames[frames.len() * 9 / 10],
    )
}

/// The title's present ends on this thread: counts the frame in the phase
/// under way, and begins the next phase when its time has come.
pub(crate) fn presented() {
    let Some(asked) = asked() else {
        return;
    };
    static PHASE: Mutex<Option<Phase>> = Mutex::new(None);
    let now = std::time::Instant::now();
    let drawn = crate::draw::drawn();
    let mut phase = PHASE.lock().unwrap_or_else(|e| e.into_inner());
    let p = phase.get_or_insert_with(|| Phase {
        started: now,
        number: 0,
        began: now,
        last: now,
        drawn,
        frames: Vec::new(),
        draws: 0,
        cpu_from: None,
    });
    if (now - p.began).as_secs_f64() > 1.0 {
        p.frames.push((now - p.last).as_secs_f32() * 1000.0);
        p.draws += drawn.saturating_sub(p.drawn);
        if p.cpu_from.is_none() {
            p.cpu_from = Some((process_cpu_ms(), now));
        }
    }
    (p.last, p.drawn) = (now, drawn);
    let number = ((now - p.started).as_secs_f64() / asked.seconds) as u64;
    if number == p.number {
        return;
    }
    let bits = |number: u64| (number % (1 << asked.switches.len())) as u32;
    let (was, will) = (bits(p.number), bits(number));
    let (mean, median, most) = summary(&mut p.frames);
    // The CPU the process used from the end of the first counted frame to
    // now, a frame (the frames counted after the first one) and as cores.
    let (cpu_frame, cores) = match p.cpu_from {
        Some((cpu, at)) if p.frames.len() > 1 => {
            let used = process_cpu_ms() - cpu;
            (
                used / (p.frames.len() - 1) as f64,
                used / ((now - at).as_secs_f64() * 1000.0).max(1.0),
            )
        }
        _ => (0.0, 0.0),
    };
    let on: Vec<&str> = asked
        .switches
        .iter()
        .enumerate()
        .filter(|(n, _)| was >> n & 1 != 0)
        .map(|(_, s)| s.as_str())
        .collect();
    tracing::info!(
        "A/B test: phase {} bits {was} on [{}]: {} frames, mean {mean:.1} ms, median {median:.1}, p90 {most:.1}, {:.0} draws a frame, cpu {cpu_frame:.1} ms a frame ({cores:.2} cores of the process); the next begins after frame {}",
        p.number,
        on.join(" "),
        p.frames.len(),
        p.draws as f64 / p.frames.len().max(1) as f64,
        crate::queue::presented()
    );
    BITS.store(will, Relaxed);
    (p.number, p.began, p.draws, p.cpu_from) = (number, now, 0, None);
    p.frames.clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_and_seconds_are_read_and_frames_summed_up() {
        let a = parse("10, LARP_FAST_HEAP_TABLES,LARP_OPT_RELEASE_HELD").unwrap();
        assert_eq!(
            (a.seconds, a.switches),
            (
                10.0,
                vec![
                    "LARP_FAST_HEAP_TABLES".to_string(),
                    "LARP_OPT_RELEASE_HELD".to_string()
                ]
            )
        );
        assert!(parse("10").is_none());
        assert!(parse("x,LARP_FAST_HEAP_TABLES").is_none());
        assert!(parse("0,LARP_FAST_HEAP_TABLES").is_none());
        // Read twice in one submission, or held in a structure: refused.
        assert!(parse("6,LARP_OPT_COPY_BATCH").is_none());
        assert!(parse("6,LARP_FAST_HEAP_TABLES,LARP_OPT_LIST_REUSE").is_none());
        assert_eq!(summary(&mut [30.0, 10.0, 20.0]), (20.0, 20.0, 30.0));
        assert_eq!(summary(&mut []), (0.0, 0.0, 0.0));
        assert_eq!(pick("LARP_NONE_SUCH"), None);
    }
}

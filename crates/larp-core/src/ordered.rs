//! A line of work run in the order it was given, by one thread that takes
//! it ([`Ordered::take`] then [`Ordered::finished`]), with a wait for
//! everything given up to a point ([`Ordered::flush`]).
//!
//! `larp-gpu`'s submit worker (`LARP_SUBMIT_WORKER`, on by default) runs the title's
//! queue calls (submissions, signals, waits) on it: the title's call
//! returns once its work is in the line, and a present waits for the line
//! before it shows anything. Pure `std`, so its order and flush rules are
//! tested on any host.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard};

struct State<T> {
    items: VecDeque<T>,
    /// Items given so far (the ticket of the last one).
    given: u64,
    /// Items run to their end so far ([`Ordered::finished`]).
    done: u64,
    /// The most items given and not finished at once since
    /// [`Ordered::take_most`] last looked.
    most: u64,
}

/// See the module. One taker: [`Ordered::take`] and [`Ordered::finished`]
/// are called in pairs, by one thread.
pub struct Ordered<T> {
    state: Mutex<State<T>>,
    /// Told when an item is given.
    given: Condvar,
    /// Told when an item is finished.
    done: Condvar,
}

impl<T> Default for Ordered<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Ordered<T> {
    pub const fn new() -> Self {
        Ordered {
            state: Mutex::new(State {
                items: VecDeque::new(),
                given: 0,
                done: 0,
                most: 0,
            }),
            given: Condvar::new(),
            done: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<T>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Puts `item` at the end of the line: its ticket (1 for the first),
    /// and how many items were given and not finished before it.
    pub fn give(&self, item: T) -> (u64, u64) {
        let mut state = self.lock();
        let ahead = state.given - state.done;
        state.items.push_back(item);
        state.given += 1;
        state.most = state.most.max(ahead + 1);
        let ticket = state.given;
        drop(state);
        self.given.notify_one();
        (ticket, ahead)
    }

    /// The taker: the first item of the line, waiting for one. It counts as
    /// not finished until [`Ordered::finished`].
    pub fn take(&self) -> T {
        let mut state = self.lock();
        loop {
            if let Some(item) = state.items.pop_front() {
                return item;
            }
            state = self.given.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The taker: the first item of the line, if there is one, without
    /// waiting.
    pub fn try_take(&self) -> Option<T> {
        self.lock().items.pop_front()
    }

    /// The taker has run the item it took last to its end.
    pub fn finished(&self) {
        let mut state = self.lock();
        debug_assert!(state.done < state.given, "finished more items than were given");
        state.done = (state.done + 1).min(state.given);
        drop(state);
        self.done.notify_all();
    }

    /// Waits until every item given before the call has finished; whether
    /// it had to wait. Never call it on the taker's thread with an item
    /// taken and not finished: that waits for good.
    pub fn flush(&self) -> bool {
        let mut state = self.lock();
        let until = state.given;
        if state.done >= until {
            return false;
        }
        while state.done < until {
            state = self.done.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        true
    }

    /// Items given and not finished now (in the line, or being run).
    pub fn depth(&self) -> u64 {
        let state = self.lock();
        state.given - state.done
    }

    /// The most items given and not finished at once since the last call,
    /// and starts counting again from the depth now.
    pub fn take_most(&self) -> u64 {
        let mut state = self.lock();
        let now = state.given - state.done;
        std::mem::replace(&mut state.most, now)
    }

    /// Items given so far, and items finished so far.
    pub fn counts(&self) -> (u64, u64) {
        let state = self.lock();
        (state.given, state.done)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn items_run_in_the_order_given() {
        let line: Ordered<u32> = Ordered::new();
        for i in 0..5 {
            assert_eq!(line.give(i), (u64::from(i) + 1, u64::from(i)));
        }
        for i in 0..5 {
            assert_eq!(line.take(), i);
            line.finished();
        }
        assert_eq!(line.counts(), (5, 5));
        assert_eq!(line.try_take(), None);
    }

    #[test]
    fn a_flush_with_nothing_given_does_not_wait() {
        let line: Ordered<u32> = Ordered::new();
        assert!(!line.flush());
        line.give(1);
        assert_eq!(line.take(), 1);
        line.finished();
        assert!(!line.flush());
    }

    #[test]
    fn the_most_counts_items_being_run() {
        let line: Ordered<u32> = Ordered::new();
        line.give(1);
        line.give(2);
        line.give(3);
        assert_eq!(line.take(), 1);
        // Taken and not finished: still counted.
        assert_eq!(line.depth(), 3);
        line.finished();
        assert_eq!(line.depth(), 2);
        assert_eq!(line.take_most(), 3);
        // From the depth now.
        assert_eq!(line.take_most(), 2);
    }

    /// One taker thread and several givers: each giver's items run in its
    /// order, every item once, and a flush returns only once everything
    /// given before it ran (what a present relies on).
    #[test]
    fn a_flush_waits_for_everything_given_before_it() {
        let line: Arc<Ordered<(usize, u64)>> = Arc::new(Ordered::new());
        let ran: Arc<[AtomicU64; 4]> = Arc::new(std::array::from_fn(|_| AtomicU64::new(0)));
        const EACH: u64 = 2000;
        let taker = {
            let (line, ran) = (line.clone(), ran.clone());
            std::thread::spawn(move || {
                for _ in 0..4 * EACH {
                    let (giver, n) = line.take();
                    // In the giver's order: the one before it ran last.
                    assert_eq!(ran[giver].load(Ordering::SeqCst), n);
                    if n % 97 == 0 {
                        std::thread::yield_now();
                    }
                    ran[giver].store(n + 1, Ordering::SeqCst);
                    line.finished();
                }
            })
        };
        let givers: Vec<_> = (0..4)
            .map(|g| {
                let (line, ran) = (line.clone(), ran.clone());
                std::thread::spawn(move || {
                    for n in 0..EACH {
                        line.give((g, n));
                        if n % 250 == 249 {
                            line.flush();
                            // Everything this giver gave has run.
                            assert_eq!(ran[g].load(Ordering::SeqCst), n + 1);
                        }
                    }
                })
            })
            .collect();
        for g in givers {
            g.join().unwrap();
        }
        taker.join().unwrap();
        assert!(ran.iter().all(|r| r.load(Ordering::SeqCst) == EACH));
        assert_eq!(line.counts(), (4 * EACH, 4 * EACH));
    }

    /// A wait given ahead of the signal it waits for does not hold the line
    /// up: the taker parks what waits (as a queue holds what it is given
    /// behind an unmet wait) and runs on, so the signal behind it is reached.
    #[test]
    fn a_wait_ahead_of_its_signal_does_not_stop_the_line() {
        enum Op {
            Wait(u64),
            Run(u32),
            Signal(u64),
        }
        let line: Ordered<Op> = Ordered::new();
        line.give(Op::Wait(1));
        line.give(Op::Run(7));
        line.give(Op::Signal(1));
        let mut fence = 0;
        let mut parked: Vec<Op> = Vec::new();
        let mut ran = Vec::new();
        while let Some(op) = line.try_take() {
            match op {
                Op::Wait(v) if fence < v => parked.push(Op::Wait(v)),
                Op::Run(n) if !parked.is_empty() => parked.push(Op::Run(n)),
                Op::Run(n) => ran.push(n),
                Op::Signal(v) => {
                    fence = v;
                    for p in parked.drain(..) {
                        if let Op::Run(n) = p {
                            ran.push(n);
                        }
                    }
                }
                Op::Wait(_) => {}
            }
            line.finished();
        }
        assert_eq!(ran, [7]);
        assert!(!line.flush());
    }
}

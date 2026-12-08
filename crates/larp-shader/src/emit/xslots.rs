//! The exchange dwords of a console wave64 program run as two host waves of 32
//! (`lower::Lower::exchange_halves`): which of two dword pairs an exchange uses, and where a
//! group barrier must stand before its stores.
//!
//! The plain exchange is store / barrier / load / barrier: the second barrier keeps the next
//! exchange's store from overwriting the pair before every thread loaded it (write after
//! read). With two pairs (`LARP_W64_XCHG_DB`) an exchange uses a pair no thread can still be
//! reading, and the second barrier goes: a pair is "dirty" from the loads of an exchange until
//! the next group barrier any thread passes after them (every thread passes the same barriers
//! in the same order, so a thread past that barrier knows every other thread finished the
//! loads before it). An exchange takes a clean pair; with both dirty it puts a barrier before
//! its stores (the old trailing one, moved), which cleans both.
//!
//! The state follows the IR blocks as the lowering emits them: a block starts with the union
//! of its predecessors' end states, and as dirty where a predecessor is not lowered yet (a
//! back edge) or the state is not known. Inside a block the lowering emits in the order the
//! threads run (the lowering's own diamonds and lane loops hold no barrier). An exchange
//! emitted elsewhere (into a block lowered earlier) uses a third pair with both barriers, as
//! before, and touches nothing of this state.

/// Whether a group of `group` threads gets the planned exchange (and the merged one): only a
/// group of one console wave. The plan puts the barriers by the way the wave went (a barrier
/// before the stores where the pairs left dirty need it, merged rounds where the block holds
/// them), so two console waves of one group that go different ways meet a different number of
/// barriers where the plain exchange (two each) had them meet the same number; the host's
/// barriers count arrivals, not places, so every later barrier then pairs a wave's with
/// another's of a different place, and the title's own meetings between its console waves
/// (its `s_barrier`s, the LDS meetings) no longer order its group memory (`j6-w64xchg`: the
/// boat's water surface gone with both switches). The two host waves of one console wave
/// always go the same way, so with one console wave per group the counts never part.
pub(crate) fn applies(group: u32) -> bool {
    group <= 64
}

/// The pairs a block's exchanges alternate between (pair `PAIRS` is the one for exchanges
/// made in a block lowered earlier).
pub(crate) const PAIRS: usize = 4;

/// The pairs' state at one point: which may still be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Dirty(pub [bool; PAIRS]);

impl Dirty {
    pub const ALL: Dirty = Dirty([true; PAIRS]);
    fn union(self, o: Dirty) -> Dirty {
        Dirty(std::array::from_fn(|k| self.0[k] || o.0[k]))
    }
}

/// The planner of one program's exchanges.
#[derive(Debug, Clone)]
pub(crate) struct Slots {
    now: Dirty,
    /// Each IR block's state where its lowering ended.
    ends: Vec<Option<Dirty>>,
}

impl Slots {
    pub fn new(blocks: usize) -> Slots {
        Slots {
            now: Dirty::default(),
            ends: vec![None; blocks],
        }
    }

    /// The lowering starts IR block `b`, whose predecessors (those that run) are `preds`;
    /// the entry block (no predecessor) starts clean (nothing exchanged yet).
    pub fn start(&mut self, preds: &[usize]) {
        let mut d = Dirty::default();
        for &q in preds {
            d = d.union(self.ends.get(q).copied().flatten().unwrap_or(Dirty::ALL));
        }
        self.now = d;
    }

    /// The lowering of IR block `b` ended (its exit included).
    pub fn end(&mut self, b: usize) {
        if let Some(e) = self.ends.get_mut(b) {
            *e = Some(self.now);
        }
    }

    /// A group barrier at the current point: every pair is clean behind it.
    pub fn barrier(&mut self) {
        self.now = Dirty::default();
    }

    /// `n` pairs (1 or 2) for an exchange at the current point, the lowest clean ones (so the
    /// ways into a join tend to leave the same pairs dirty), and whether a barrier must stand
    /// before its stores (fewer than `n` clean: the barrier cleans them all). The caller puts
    /// a barrier after the stores, then calls [`Self::loaded`].
    pub fn take(&mut self, n: usize) -> (bool, Vec<usize>) {
        let mut clean: Vec<usize> = (0..PAIRS).filter(|&k| !self.now.0[k]).take(n).collect();
        let lead = clean.len() < n;
        if lead {
            self.barrier();
            clean = (0..n).collect();
        }
        (lead, clean)
    }

    /// The barrier between an exchange's stores and its loads passed, and the loads of
    /// `pairs` were made: those pairs are dirty until the next barrier.
    pub fn loaded(&mut self, pairs: &[usize]) {
        self.barrier();
        for &p in pairs {
            self.now.0[p] = true;
        }
    }
}

#[cfg(test)]
mod tests {
    //! The planner against the plain exchange, on programs of blocks (branches, joins, loops)
    //! run along random paths: in every run each exchange's loads must see what its own
    //! stores wrote, whatever order the threads take between two barriers, and so give the
    //! old path's results for every value pattern.
    use super::*;

    /// One step of a test program's block.
    #[derive(Debug, Clone, Copy)]
    enum Step {
        /// an exchange of one value (a ballot, an any, a reduction, a lane read)
        One,
        /// an exchange of two values in one round
        Two,
        /// a group barrier of something else (an LDS meeting, the title's barrier)
        Barrier,
    }

    /// A program: blocks in lowering order, each with its steps and successors.
    struct Prog {
        blocks: Vec<(Vec<Step>, Vec<usize>)>,
    }

    impl Prog {
        fn preds(&self, b: usize) -> Vec<usize> {
            (0..self.blocks.len())
                .filter(|&q| self.blocks[q].1.contains(&b))
                .collect()
        }
    }

    /// What the lowering emits for one step: (barrier before, pairs stored, barrier after
    /// the stores, pairs loaded, trailing barrier).
    #[derive(Debug, Clone)]
    enum Emit {
        Ex {
            lead: bool,
            pairs: Vec<usize>,
            trail: bool,
        },
        Barrier,
    }

    /// Plans every block as the lowering does (double-buffered when `db`).
    fn plan(p: &Prog, db: bool) -> Vec<Vec<Emit>> {
        let mut s = Slots::new(p.blocks.len());
        let mut out = Vec::new();
        for b in 0..p.blocks.len() {
            s.start(&p.preds(b));
            let mut v = Vec::new();
            for st in &p.blocks[b].0 {
                v.push(match (st, db) {
                    (Step::Barrier, _) => {
                        s.barrier();
                        Emit::Barrier
                    }
                    (Step::One, false) => Emit::Ex {
                        lead: false,
                        pairs: vec![0],
                        trail: true,
                    },
                    (Step::Two, false) => Emit::Ex {
                        lead: false,
                        pairs: vec![0, 1],
                        trail: true,
                    },
                    (Step::One, true) | (Step::Two, true) => {
                        let (lead, pairs) = s.take(if matches!(st, Step::One) { 1 } else { 2 });
                        s.loaded(&pairs);
                        Emit::Ex {
                            lead,
                            pairs,
                            trail: false,
                        }
                    }
                });
            }
            s.end(b);
            out.push(v);
        }
        out
    }

    /// A small deterministic generator.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// Runs the plan along a path of blocks for a group of `waves` console waves (each two
    /// host waves), between barriers in the order `order` picks (0: every store before any
    /// load of the epoch, 1: every load before any store, 2: by host wave, random), and
    /// returns what every exchange gave each host wave.
    fn run(
        plan: &[Vec<Emit>],
        path: &[usize],
        waves: usize,
        values: &[u32],
        order: u64,
        rng: &mut Rng,
    ) -> Vec<(usize, usize, usize, u32)> {
        // an access: (host wave, is store, pair, half, the exchanged value's number)
        type Access = (usize, bool, usize, usize, usize);
        let mut lds = vec![0xDEAD_BEEFu32; 2 * PAIRS * waves];
        let mut got = Vec::new();
        let mut epoch: Vec<Access> = Vec::new();
        let mut n = 0usize;
        let flush = |epoch: &mut Vec<Access>,
                     lds: &mut Vec<u32>,
                     got: &mut Vec<(usize, usize, usize, u32)>,
                     rng: &mut Rng| {
            match order {
                0 => epoch.sort_by_key(|e| !e.1),
                1 => epoch.sort_by_key(|e| e.1),
                _ => {
                    for i in (1..epoch.len()).rev() {
                        let j = rng.below(i as u64 + 1) as usize;
                        epoch.swap(i, j);
                    }
                }
            }
            for &(w, store, pair, half, k) in epoch.iter() {
                // host wave w is half w % 2 of console wave w / 2
                let at = 2 * PAIRS * (w / 2) + 2 * pair + half;
                if store {
                    lds[at] = values[k % values.len()] ^ (w as u32).wrapping_mul(0x9E37_79B9);
                } else {
                    got.push((k, w, half, lds[at]));
                }
            }
            epoch.clear();
        };
        for &b in path {
            for e in &plan[b] {
                match e {
                    Emit::Barrier => flush(&mut epoch, &mut lds, &mut got, rng),
                    Emit::Ex { lead, pairs, trail } => {
                        if *lead {
                            flush(&mut epoch, &mut lds, &mut got, rng);
                        }
                        for w in 0..2 * waves {
                            for (j, &pair) in pairs.iter().enumerate() {
                                epoch.push((w, true, pair, w % 2, n + j));
                            }
                        }
                        flush(&mut epoch, &mut lds, &mut got, rng);
                        for w in 0..2 * waves {
                            for (j, &pair) in pairs.iter().enumerate() {
                                for half in 0..2 {
                                    epoch.push((w, false, pair, half, n + j));
                                }
                            }
                        }
                        n += pairs.len();
                        if *trail {
                            flush(&mut epoch, &mut lds, &mut got, rng);
                        }
                    }
                }
            }
        }
        flush(&mut epoch, &mut lds, &mut got, rng);
        got.sort_unstable();
        got
    }

    /// A random structured program: a chain of blocks with if/else diamonds and loops.
    fn program(rng: &mut Rng) -> Prog {
        let mut blocks: Vec<(Vec<Step>, Vec<usize>)> = Vec::new();
        let steps = |rng: &mut Rng| -> Vec<Step> {
            (0..rng.below(5))
                .map(|_| match rng.below(6) {
                    0 => Step::Two,
                    1 => Step::Barrier,
                    _ => Step::One,
                })
                .collect()
        };
        let parts = 2 + rng.below(5);
        for _ in 0..parts {
            match rng.below(3) {
                0 => {
                    // straight
                    let b = blocks.len();
                    blocks.push((steps(rng), vec![b + 1]));
                }
                1 => {
                    // if/else: head, then, else, (join is the next part's first block)
                    let h = blocks.len();
                    blocks.push((steps(rng), vec![h + 1, h + 2]));
                    blocks.push((steps(rng), vec![h + 3]));
                    blocks.push((steps(rng), vec![h + 3]));
                }
                _ => {
                    // loop: header, body (back to the header or on)
                    let h = blocks.len();
                    blocks.push((steps(rng), vec![h + 1]));
                    blocks.push((steps(rng), vec![h, h + 2]));
                }
            }
        }
        let last = blocks.len();
        blocks.push((steps(rng), vec![]));
        let _ = last;
        Prog { blocks }
    }

    /// A random path through `p` from its entry to its exit (loops taken up to 3 times).
    fn path(p: &Prog, rng: &mut Rng) -> Vec<usize> {
        let mut out = vec![0];
        let mut b = 0;
        let mut trips = 0;
        while !p.blocks[b].1.is_empty() {
            let succ = &p.blocks[b].1;
            let next = if succ.len() == 2 && succ[0] < b {
                // a loop's latch: back while trips last
                if trips < 3 && rng.below(2) == 0 {
                    trips += 1;
                    succ[0]
                } else {
                    trips = 0;
                    succ[1]
                }
            } else {
                succ[rng.below(succ.len() as u64) as usize]
            };
            out.push(next);
            b = next;
        }
        out
    }

    /// Race freedom, the property that makes the results equal: in each run, every
    /// exchange's loads stand in the epoch right after its stores', and no other exchange
    /// stores that pair in either epoch.
    fn races(plan: &[Vec<Emit>], path: &[usize]) -> Option<String> {
        // (epoch of stores, pairs) per exchange in run order
        let mut ex: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut epoch = 0usize;
        for &b in path {
            for e in &plan[b] {
                match e {
                    Emit::Barrier => epoch += 1,
                    Emit::Ex { lead, pairs, trail } => {
                        if *lead {
                            epoch += 1;
                        }
                        ex.push((epoch, pairs.clone()));
                        epoch += 1;
                        if *trail {
                            epoch += 1;
                        }
                    }
                }
            }
        }
        for (k, (wk, pk)) in ex.iter().enumerate() {
            for (j, (wj, pj)) in ex.iter().enumerate() {
                if j != k && pk.iter().any(|p| pj.contains(p)) && (*wj == *wk || *wj == *wk + 1) {
                    return Some(format!(
                        "exchange {j} stores in epoch {wj} over exchange {k} (stores {wk}, loads {})",
                        wk + 1
                    ));
                }
            }
        }
        None
    }

    #[test]
    fn double_buffered_matches_plain_on_random_programs() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        let mut saved = 0usize;
        let mut total = 0usize;
        for _ in 0..3000 {
            let p = program(&mut rng);
            let old = plan(&p, false);
            let new = plan(&p, true);
            for _ in 0..8 {
                let path = path(&p, &mut rng);
                assert_eq!(races(&old, &path), None, "the plain path races");
                if let Some(r) = races(&new, &path) {
                    panic!("{r}\nprogram {:?}\npath {path:?}\nplan {new:?}", p.blocks);
                }
                // results across value patterns (ballot masks of one half, alternating,
                // all-ones, zero, random) and thread orders: equal as multisets
                let pats: [Vec<u32>; 5] = [
                    vec![0],
                    vec![u32::MAX],
                    vec![0x5555_5555, 0xAAAA_AAAA],
                    vec![1, 0x8000_0000, 0xFFFF],
                    (0..7).map(|_| rng.next() as u32).collect(),
                ];
                for vals in &pats {
                    for waves in [1, 2] {
                        for order in 0..3 {
                            let mut r1 = Rng(rng.next() | 1);
                            let mut r2 = Rng(rng.next() | 1);
                            let a = run(&old, &path, waves, vals, order, &mut r1);
                            let b = run(&new, &path, waves, vals, order, &mut r2);
                            assert_eq!(
                                a, b,
                                "results differ: program {:?} path {path:?}",
                                p.blocks
                            );
                        }
                    }
                }
                let count = |pl: &[Vec<Emit>]| -> usize {
                    path.iter()
                        .flat_map(|&b| &pl[b])
                        .map(|e| match e {
                            Emit::Barrier => 1,
                            Emit::Ex { lead, trail, .. } => {
                                1 + usize::from(*lead) + usize::from(*trail)
                            }
                        })
                        .sum()
                };
                let (o, n) = (count(&old), count(&new));
                assert!(n <= o, "more barriers than before");
                saved += o - n;
                total += o;
            }
        }
        assert!(
            saved * 5 > total,
            "too few barriers saved: {saved} of {total}"
        );
    }

    /// The barriers on two ways through a branch, plain and planned: the plain exchange's
    /// count (two per exchange) is the same on both ways, the plan's is not, which is why it
    /// applies to groups of one console wave alone (`applies`).
    #[test]
    fn divergent_console_waves_part_barrier_counts() {
        use Step::*;
        // 0: head [One]; 1: then [One, One]; 2: else [Two]; 3: join [One]
        let p = Prog {
            blocks: vec![
                (vec![One], vec![1, 2]),
                (vec![One, One], vec![3]),
                (vec![Two], vec![3]),
                (vec![One], vec![]),
            ],
        };
        let count = |pl: &[Vec<Emit>], path: &[usize]| -> usize {
            path.iter()
                .flat_map(|&b| &pl[b])
                .map(|e| match e {
                    Emit::Barrier => 1,
                    Emit::Ex { lead, trail, .. } => 1 + usize::from(*lead) + usize::from(*trail),
                })
                .sum()
        };
        // (the plain exchange of two values: two rounds of two barriers, as without the merge)
        let plain = |path: &[usize]| -> usize {
            path.iter()
                .flat_map(|&b| &p.blocks[b].0)
                .map(|st| match st {
                    Barrier => 1,
                    One => 2,
                    Two => 4,
                })
                .sum()
        };
        let new = plan(&p, true);
        let (a, b) = ([0, 1, 3], [0, 2, 3]);
        assert_eq!(plain(&a), plain(&b));
        assert_ne!(count(&new, &a), count(&new, &b));
        assert!(applies(64) && applies(36) && !applies(128) && !applies(1024));
    }

    #[test]
    fn straight_runs_take_one_barrier_each() {
        let mut s = Slots::new(1);
        s.start(&[]);
        let mut leads = 0;
        for n in [1, 1, 2, 1, 2, 2, 1, 1, 2, 1] {
            let (lead, pairs) = s.take(n);
            assert_eq!(pairs.len(), n);
            leads += usize::from(lead);
            s.loaded(&pairs);
        }
        assert_eq!(leads, 0);
    }

    #[test]
    fn back_edges_and_unknown_preds_start_dirty() {
        let mut s = Slots::new(3);
        s.start(&[]);
        let (_, pairs) = s.take(1);
        s.loaded(&pairs);
        s.end(0);
        // block 1: preds 0 and 2 (2 not lowered yet: a back edge)
        s.start(&[0, 2]);
        assert!(s.take(1).0);
        // block 2 from block 0 alone: pair 0 dirty, the others clean
        s.start(&[0]);
        assert_eq!(s.take(2), (false, vec![1, 2]));
    }
}

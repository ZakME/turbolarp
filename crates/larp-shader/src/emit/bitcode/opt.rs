//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::HashMap;

use super::{
    Attr, Bin, Cast, Const, Func, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred,
    successors,
};
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Intra-block Wave32 dead / redundant `dx.op.barrier` elimination
/// (`LARP_W32_BARRIER_OPT`): drops covered adjacent barriers, read-after-read
/// TGSM-only `barrier(9)` between LDS loads, and dead trailing TGSM-only
/// `barrier(9)` before `Term::Ret`.
pub const BARRIERS: u32 = 128;
/// Native SM 6.2 16-bit float (`half`) lowering where the host supports it.
pub const NATIVE_F16: u32 = 1024;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST | NATIVE_F16;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// Native SM 6.2 16-bit integer or half-float values (`half` or `i16`).
    pub native_16bit: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    Bin(u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there,
/// and comparisons (by their operands) with a known outcome.
#[derive(Default)]
struct Facts {
    bits: HashMap<V, bool>,
    compares: HashMap<(u8, V, V), bool>,
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// Decodes IEEE-754 binary16 bits into `f32` (preserving Inf/NaN classification).
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = mant.leading_zeros() - 21;
            let e = 127 - 14 - shift;
            let m = (mant << (shift + 13)) & 0x7F_FFFF;
            sign | (e << 23) | m
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13) | u32::from(mant != 0)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

/// Root address space of a pointer operand traced through `Op::Gep` chains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PtrRoot {
    /// Initialized constant table global (immutable).
    ConstGlobal,
    /// Thread-group shared memory global (`space == 3`, LDS/TGSM).
    SharedGlobal,
    /// Any other pointer (conservative).
    Unknown,
}

/// Intra-block `dx.op.barrier(mode)` state machine for [`BARRIERS`]:
/// 1. Adjacent covered barrier: `B1(m1) -> [Effect::Pure*] -> B2(m2)` with
///    `(m2 & m1) == m2` drops `B2`.
/// 2. Read-after-read TGSM-only middle barrier:
///    `B_anchor(m & 9 == 9) -> [>=1 LDS load] -> B_mid(9) -> [>=1 LDS load] -> B_end(m & 9 == 9) | Ret`
///    (with only pure ops, proven read-only SRV loads, or lane ops in between) drops `B_mid`.
/// 3. Dead trailing TGSM-only barrier before `Term::Ret`:
///    `B_tail(mode)` with `(mode & 1) != 0 && (mode & !(1 | 8)) == 0` (explicitly
///    excluding UAV/device fence bits `2 | 4` and fence-only `mode == 8`) followed
///    only by pure ops / const-table loads / proven read-only SRV reads / non-LDS
///    non-atomic sink stores and ending in `Term::Ret` drops `B_tail`.
#[derive(Default)]
struct BarrierState {
    adj: Option<u64>,
    rar: RarState,
    dead_tail: Option<usize>,
}

#[derive(Default, Clone, Copy)]
enum RarState {
    #[default]
    None,
    AfterAnchor {
        anchor_mode: u64,
        saw_lds_load: bool,
    },
    AfterMid {
        anchor_mode: u64,
        mid_mode: u64,
        mid_pos: usize,
        saw_lds_load: bool,
    },
    TailBeforeRet {
        mid_pos: usize,
    },
}

impl BarrierState {
    fn reset(&mut self) {
        self.adj = None;
        self.rar = RarState::None;
        self.dead_tail = None;
    }

    fn is_group_tgsm_only(mode: u64) -> bool {
        (mode & 1) != 0 && (mode & !(1 | 8)) == 0
    }

    fn on_load(&mut self, root: PtrRoot) {
        self.adj = None;
        match root {
            PtrRoot::ConstGlobal => {}
            PtrRoot::SharedGlobal => {
                self.dead_tail = None;
                match &mut self.rar {
                    RarState::AfterAnchor { saw_lds_load, .. }
                    | RarState::AfterMid { saw_lds_load, .. } => *saw_lds_load = true,
                    RarState::TailBeforeRet { .. } | RarState::None => {}
                }
            }
            PtrRoot::Unknown => self.reset(),
        }
    }

    fn on_readonly_srv_read(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterAnchor { anchor_mode, saw_lds_load } => {
                RarState::AfterAnchor { anchor_mode, saw_lds_load }
            }
            RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
                if mid_mode & (2 | 4) == 0 =>
            {
                RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }

    fn on_lanes(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterAnchor { anchor_mode, saw_lds_load } => {
                RarState::AfterAnchor { anchor_mode, saw_lds_load }
            }
            RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
                if Self::is_group_tgsm_only(mid_mode) =>
            {
                RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }

    fn on_non_lds_sink_store(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterMid { mid_mode, mid_pos, saw_lds_load: true, .. }
                if Self::is_group_tgsm_only(mid_mode) =>
            {
                RarState::TailBeforeRet { mid_pos }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED | BARRIERS) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..4 {
                let mut changed = self.merge(passes);
                if passes & FOLD != 0 {
                    changed |= self.prune();
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, learned: &mut Learned, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, learned, depth - 1);
                self.learn(b, true, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, learned, depth - 1);
                self.learn(b, false, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, learned, depth - 1);
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    learned.compares.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (x, y) = match (&self.consts[x as usize].1, &self.consts[y as usize].1) {
                    (Const::Float(x), Const::Float(y)) => (f32::from_bits(*x), f32::from_bits(*y)),
                    (Const::Half(x), Const::Half(y)) => (f16_to_f32(*x), f16_to_f32(*y)),
                    _ => return None,
                };
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                None
            }
            Op::Select(c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                let mut inner = false;
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t).is_some_and(|k| k.1 == 1)
                    && self.int_k(f).is_some_and(|k| k.1 == 0)
                {
                    return Some(c);
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        let to_half = matches!(self.types[ty.0 as usize], TypeDef::Half);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Int(bits) if to_half && self.int_bits(from) == Some(16) => {
                                Some(self.f16(bits as u16))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            Const::Half(bits) if self.int_bits(ty) == Some(16) => {
                                Some(self.i16(bits))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(f, ref args) => {
                let (is_bin, is_tert) = {
                    let name = self.funcs[f as usize].name.as_str();
                    (
                        name == "dx.op.binary.i32" && args.len() == 3,
                        name == "dx.op.tertiary.i32" && args.len() == 4,
                    )
                };
                if is_bin {
                    let (op_v, a, b) = (args[0], args[1], args[2]);
                    let (_, op) = self.int_k(op_v)?;
                    if !matches!(op, 37..=40) {
                        return None;
                    }
                    if a == b {
                        return Some(a);
                    }
                    let (ka, kb) = (
                        self.int_k(a).map(|k| k.1 as u32),
                        self.int_k(b).map(|k| k.1 as u32),
                    );
                    if let (Some(x), Some(y)) = (ka, kb) {
                        let r = match op {
                            37 => (x as i32).max(y as i32) as u32,
                            38 => (x as i32).min(y as i32) as u32,
                            39 => x.max(y),
                            _ => x.min(y),
                        };
                        return Some(self.i32(r));
                    }
                    let (abs, dyn_v) = match (ka, kb) {
                        (Some(k), None) => (k, b),
                        (None, Some(k)) => (k, a),
                        _ => return None,
                    };
                    let smin = i32::MIN as u32;
                    let smax = i32::MAX as u32;
                    match (op, abs) {
                        (37, k) if k == smax => Some(self.i32(smax)),
                        (37, k) if k == smin => Some(dyn_v),
                        (38, k) if k == smin => Some(self.i32(smin)),
                        (38, k) if k == smax => Some(dyn_v),
                        (39, u32::MAX) => Some(self.i32(u32::MAX)),
                        (39, 0) => Some(dyn_v),
                        (40, 0) => Some(self.i32(0)),
                        (40, u32::MAX) => Some(dyn_v),
                        _ => None,
                    }
                } else if is_tert {
                    let (op_v, w, off, val) = (args[0], args[1], args[2], args[3]);
                    let (_, op) = self.int_k(op_v)?;
                    if !matches!(op, 51 | 52) {
                        return None;
                    }
                    let (kw, ko, kv) = (
                        self.int_k(w).map(|k| k.1 as u32),
                        self.int_k(off).map(|k| k.1 as u32),
                        self.int_k(val).map(|k| k.1 as u32),
                    );
                    if kw == Some(0) {
                        return Some(self.i32(0));
                    }
                    if let (Some(wk), Some(ok), Some(v)) = (kw, ko, kv)
                        && ok < 32
                        && wk <= 32 - ok
                    {
                        let r = if wk == 32 {
                            v
                        } else if op == 51 {
                            (((v << (32 - wk - ok)) as i32) >> (32 - wk)) as u32
                        } else {
                            (v << (32 - wk - ok)) >> (32 - wk)
                        };
                        return Some(self.i32(r));
                    }
                    None
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// What kind of instruction `i` is for merging.
    pub(super) fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            let Op::Call(f, _) = &self.insts[i as usize].op else {
                return false;
            };
            let name = self.funcs[*f as usize].name.as_str();
            let name = name.strip_prefix("dx.op.").unwrap_or(name);
            name.starts_with("bufferStore") || name.starts_with("rawBufferStore") || name.starts_with("atomic")
        })
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool) -> bool {
        let call = |v: V, name: &str| -> Option<&[V]> {
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (self.funcs[*f as usize].name == name).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        let name = self.funcs[*f as usize].name.as_str();
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        if !(name.starts_with("rawBufferLoad") || name.starts_with("bufferLoad")) {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, "dx.op.annotateHandle")?;
            let made = call(*annotated.get(1)?, "dx.op.createHandleFromBinding")?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].map(u64::from);
            Some(tables.contains(&field(0)?) && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    fn key(&self, i: u32) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => Key::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => {
                if self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && args.len() == 3
                    && self.int_k(args[0]).is_some_and(|(_, op)| matches!(op, 37..=40))
                    && args[2] < args[1]
                {
                    Key::Call(*f, vec![args[0], args[2], args[1]])
                } else {
                    Key::Call(*f, args.clone())
                }
            }
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// Traces a pointer operand through `Op::Gep` chains (bounded depth) to
    /// identify its underlying global address space.
    fn ptr_root(&self, mut ptr: V) -> PtrRoot {
        for _ in 0..16 {
            match ptr {
                V::Inst(g) => match &self.insts[g as usize].op {
                    Op::Gep(_, base, _) => ptr = *base,
                    _ => return PtrRoot::Unknown,
                },
                V::Global(g) => {
                    let global = &self.globals[g as usize];
                    if global.init.is_some() {
                        return PtrRoot::ConstGlobal;
                    }
                    if global.space == 3 {
                        return PtrRoot::SharedGlobal;
                    }
                    return PtrRoot::Unknown;
                }
                _ => return PtrRoot::Unknown,
            }
        }
        PtrRoot::Unknown
    }

    /// Constant `mode` argument of a `dx.op.barrier(80, mode)` call.
    fn barrier_mode(&self, f: u32, args: &[V]) -> Option<u64> {
        if self.funcs[f as usize].name != "dx.op.barrier" {
            return None;
        }
        if args.first().and_then(|&op| self.int_k(op)).map(|k| k.1) != Some(80) {
            return None;
        }
        args.get(1).and_then(|&m| self.int_k(m)).map(|k| k.1)
    }

    /// Whether a `dx.op.*` read call is proven to target a read-only SRV (never a UAV).
    fn is_readonly_srv_read(&self, i: u32, f: u32, args: &[V], every_buf_ro: bool) -> bool {
        if self.fixed_read(i, every_buf_ro) {
            return true;
        }
        let name = self.funcs[f as usize].name.as_str();
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        let is_srv_op = name.starts_with("sample")
            || name.starts_with("textureGather")
            || name.starts_with("textureLoad")
            || name.starts_with("bufferLoad")
            || name.starts_with("rawBufferLoad");
        if !is_srv_op {
            return false;
        }
        // Check handle annotation: bit 0x1000 marks a UAV; absent means SRV.
        let Some(&V::Inst(ann)) = args.get(1) else {
            return false;
        };
        let Op::Call(af, aargs) = &self.insts[ann as usize].op else {
            return false;
        };
        if self.funcs[*af as usize].name != "dx.op.annotateHandle" {
            return false;
        }
        let Some(&V::Const(props)) = aargs.get(2) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
            return false;
        };
        match fields.first().map(|&idx| &self.consts[idx as usize].1) {
            Some(Const::Int(kind)) => (*kind & 0x1000) == 0,
            _ => false,
        }
    }

    /// Whether a `dx.op.*` call is a non-atomic, non-LDS sink store (stage outputs or
    /// buffer/texture stores) that does not read LDS and is unaffected by a TGSM-only barrier.
    fn is_non_lds_sink_store(&self, f: u32) -> bool {
        let name = self.funcs[f as usize].name.as_str();
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        name.starts_with("storeOutput")
            || name.starts_with("storeVertexOutput")
            || name.starts_with("storePrimitiveOutput")
            || name == "emitIndices"
            || name.starts_with("bufferStore")
            || name.starts_with("rawBufferStore")
            || name.starts_with("textureStore")
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`], [`FIXED`] and [`BARRIERS`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let no_buf_stores = if passes & (FIXED | BARRIERS) != 0 {
            !self.stores_to_buffers()
        } else {
            false
        };
        let fixed = (passes & FIXED != 0).then_some(no_buf_stores);
        // [`table_near`]: each instruction's place in the blocks' layout order.
        let near = table_near();
        let mut pos = vec![0u32; if near.is_some() { self.insts.len() } else { 0 }];
        if near.is_some() {
            let mut k = 0u32;
            for &b in &tree.order {
                for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    pos[i as usize] = k;
                    k += 1;
                }
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        // (and for [`table_near`], what a deeper block's own one stood in for)
        let mut known: HashMap<Key, V> = HashMap::new();
        // The reads of the block being walked since its last store.
        let mut read: HashMap<Key, V> = HashMap::new();
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(Vec<(Key, Option<V>)>, Learned),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(keys, learned) => {
                    for (k, was) in keys.into_iter().rev() {
                        match was {
                            Some(was) => known.insert(k, was),
                            None => known.remove(&k),
                        };
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, &mut learned, 8);
            }
            let known_bit = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => v,
            };
            read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                let mut joins: HashMap<Vec<(usize, V)>, V> = HashMap::new();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = incoming
                        .iter()
                        .map(|&(v, from)| (from, resolve(&repl, v)))
                        .collect();
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            let mut barriers = BarrierState::default();
            let mut dropped_kept = false;
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    let bit = known_bit(&facts, v);
                    changed |= bit != v;
                    bit
                });
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => fixed.is_some_and(|every| self.fixed_read(i, every)),
                    _ => false,
                };
                if unchanging && let Some(key) = self.key(i) {
                    // [`table_near`]: a host table's read far above is read again here (and
                    // the handles and bounds made from it are made again from this one).
                    let close = |first: V| match (near, first) {
                        (Some(n), V::Inst(f)) if class == Effect::Reads && self.fixed_read(i, false) => {
                            pos[i as usize].saturating_sub(pos[f as usize]) <= n
                        }
                        _ => true,
                    };
                    let was = known.get(&key).copied();
                    if let Some(first) = was
                        && close(first)
                    {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    known.insert(key.clone(), V::Inst(i));
                    added.push((key, was));
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Some(key) = self.key(i)
                {
                    if let Some(&first) = read.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    read.insert(key, V::Inst(i));
                }
                if passes & BARRIERS != 0 {
                    match &self.insts[i as usize].op {
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                            barriers.reset();
                        }
                        Op::Load(ptr) => {
                            let root = self.ptr_root(*ptr);
                            barriers.on_load(root);
                        }
                        Op::Call(f, args) => {
                            let f = *f;
                            if self.funcs[f as usize].name == "dx.op.barrier" {
                                if let Some(mode) = self.barrier_mode(f, args) {
                                    // 1. Adjacent covered barrier: drop B2 if prev covers all its bits.
                                    if let Some(prev) = barriers.adj
                                        && (mode & prev) == mode
                                    {
                                        changed = true;
                                        continue;
                                    }
                                    // 2. RAR TGSM-only middle barrier bounded on the right by a covering group+TGSM barrier.
                                    if let RarState::AfterMid {
                                        anchor_mode,
                                        mid_mode,
                                        mid_pos,
                                        saw_lds_load: true,
                                    } = barriers.rar
                                        && (mode & 9) == 9
                                        && BarrierState::is_group_tgsm_only(mid_mode)
                                        && (mid_mode & anchor_mode) == mid_mode
                                        && (mid_mode & mode) == mid_mode
                                    {
                                        kept[mid_pos] = u32::MAX;
                                        dropped_kept = true;
                                        changed = true;
                                    }
                                    let pos = kept.len();
                                    barriers.adj = Some(mode);
                                    barriers.dead_tail =
                                        BarrierState::is_group_tgsm_only(mode).then_some(pos);
                                    barriers.rar = if (mode & 9) == 9 {
                                        match barriers.rar {
                                            RarState::AfterAnchor {
                                                anchor_mode,
                                                saw_lds_load: true,
                                            } if BarrierState::is_group_tgsm_only(mode)
                                                && (mode & anchor_mode) == mode =>
                                            {
                                                RarState::AfterMid {
                                                    anchor_mode,
                                                    mid_mode: mode,
                                                    mid_pos: pos,
                                                    saw_lds_load: false,
                                                }
                                            }
                                            _ => RarState::AfterAnchor {
                                                anchor_mode: mode,
                                                saw_lds_load: false,
                                            },
                                        }
                                    } else {
                                        RarState::None
                                    };
                                } else {
                                    barriers.reset();
                                }
                            } else {
                                match class {
                                    Effect::Pure => {}
                                    Effect::Reads => {
                                        if self.is_readonly_srv_read(i, f, args, no_buf_stores) {
                                            barriers.on_readonly_srv_read();
                                        } else {
                                            barriers.reset();
                                        }
                                    }
                                    Effect::Lanes => barriers.on_lanes(),
                                    Effect::Writes => {
                                        if self.is_non_lds_sink_store(f) {
                                            barriers.on_non_lds_sink_store();
                                        } else {
                                            barriers.reset();
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if class == Effect::Writes {
                    read.clear();
                }
                kept.push(i);
            }
            if passes & BARRIERS != 0 && matches!(self.blocks[b].term, Some(Term::Ret)) {
                if let RarState::AfterMid {
                    mid_mode,
                    mid_pos,
                    saw_lds_load: true,
                    ..
                } = barriers.rar
                    && BarrierState::is_group_tgsm_only(mid_mode)
                {
                    kept[mid_pos] = u32::MAX;
                    dropped_kept = true;
                    changed = true;
                } else if let RarState::TailBeforeRet { mid_pos } = barriers.rar {
                    kept[mid_pos] = u32::MAX;
                    dropped_kept = true;
                    changed = true;
                }
                if let Some(pos) = barriers.dead_tail
                    && kept[pos] != u32::MAX
                {
                    kept[pos] = u32::MAX;
                    dropped_kept = true;
                    changed = true;
                }
            }
            if dropped_kept {
                kept.retain(|&x| x != u32::MAX);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = known_bit(&facts, resolve(&repl, c));
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(added, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let native16 = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.native_16bit |= native16(inst.ty);
                for_each_operand(&inst.op, |v| {
                    let ot = self.type_of(v);
                    u.int64 |= wide(ot);
                    u.native_16bit |= native16(ot);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn barrier_modes(&self) -> Vec<u64> {
        let mut modes = Vec::new();
        for blk in &self.blocks {
            for &i in &blk.body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && let Some(mode) = self.barrier_mode(*f, args)
                {
                    modes.push(mode);
                }
            }
        }
        modes
    }
}

#[cfg(test)]
mod barrier_opt_tests {
    use super::*;
    use crate::emit::shader::Shader;

    fn emit_barrier(s: &mut Shader, b: usize, mode: u32) {
        let m = s.m.i32(mode);
        let void = s.t.void;
        s.op(b, "barrier", Attr::NoDuplicate, void, 80, &[m]);
    }

    #[test]
    fn adj_covered_barrier_dropped_and_stronger_kept() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let a = s.m.i32(3);
        let c = s.m.i32(5);
        emit_barrier(&mut s, b, 11); // group + UAV + TGSM
        let _sum = s.m.bin(b, Bin::Add, a, c);
        emit_barrier(&mut s, b, 9); // covered by 11 across pure ALU -> drop
        emit_barrier(&mut s, b, 15); // adds device bit 4 (not covered by 11) -> keep
        s.m.terminate(b, Term::Ret);
        s.m.optimise(BARRIERS);
        assert_eq!(s.m.barrier_modes(), vec![11, 15]);
    }

    #[test]
    fn rar_lds_middle_barrier_dropped_and_intervening_store_kept() {
        // Positive: B(9) -> LDS load -> B(9) -> LDS load -> B(9) -> store -> Ret
        // Middle B(9) is RAR and dropped; trailing B(9) is followed by LDS store so kept.
        let mut s = Shader::new(false);
        s.lds_dwords = 4;
        let b = s.entry;
        let lds = s.lds();
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let p0 = s.m.element(b, lds, zero);
        let p1 = s.m.element(b, lds, one);
        s.m.store(b, p0, one);
        emit_barrier(&mut s, b, 9);
        let x = s.m.load(b, p0);
        emit_barrier(&mut s, b, 9); // RAR middle -> drop
        let y = s.m.load(b, p1);
        let sum = s.m.bin(b, Bin::Add, x, y);
        emit_barrier(&mut s, b, 9); // WAR before store -> keep
        s.m.store(b, p0, sum);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(BARRIERS);
        assert_eq!(s.m.barrier_modes(), vec![9, 9]);

        // Negative: B(9) -> LDS load -> LDS store -> B(9) -> LDS load -> Ret
        // Store between reads makes second B(9) a live RAW sync -> both must stay.
        let mut neg = Shader::new(false);
        neg.lds_dwords = 4;
        let b = neg.entry;
        let lds = neg.lds();
        let zero = neg.m.i32(0);
        let one = neg.m.i32(1);
        let p0 = neg.m.element(b, lds, zero);
        let p1 = neg.m.element(b, lds, one);
        emit_barrier(&mut neg, b, 9);
        let x = neg.m.load(b, p0);
        neg.m.store(b, p1, x);
        emit_barrier(&mut neg, b, 9); // live RAW -> must keep
        let _y = neg.m.load(b, p1);
        neg.m.terminate(b, Term::Ret);
        neg.m.optimise(BARRIERS);
        assert_eq!(neg.m.barrier_modes(), vec![9, 9]);
    }

    #[test]
    fn dead_trailing_tgsm_barrier_dropped_while_uav_and_fence_only_kept() {
        // Positive: trailing B(9) before Ret with no subsequent LDS read/write is dropped.
        let mut s = Shader::new(false);
        s.lds_dwords = 4;
        let b = s.entry;
        let lds = s.lds();
        let zero = s.m.i32(0);
        let p0 = s.m.element(b, lds, zero);
        s.m.store(b, p0, zero);
        emit_barrier(&mut s, b, 9); // live before load
        let v = s.m.load(b, p0);
        emit_barrier(&mut s, b, 9); // dead tail before Ret -> drop
        let uav = s.root_uav_handle(0);
        let undef = s.m.undef(s.t.i32);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let void = s.t.void;
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, undef, v, undef, undef, undef, mask, align]);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(BARRIERS);
        assert_eq!(s.m.barrier_modes(), vec![9]);

        // Negative 1: trailing B(11) has UAV fence bit 2 -> must stay.
        let mut uav_b = Shader::new(false);
        let b = uav_b.entry;
        emit_barrier(&mut uav_b, b, 11);
        uav_b.m.terminate(b, Term::Ret);
        uav_b.m.optimise(BARRIERS);
        assert_eq!(uav_b.m.barrier_modes(), vec![11]);

        // Negative 2: trailing B(8) is fence-only (no group sync bit 0) -> must stay.
        let mut fence_only = Shader::new(false);
        let b = fence_only.entry;
        emit_barrier(&mut fence_only, b, 8);
        fence_only.m.terminate(b, Term::Ret);
        fence_only.m.optimise(BARRIERS);
        assert_eq!(fence_only.m.barrier_modes(), vec![8]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds_half_i16_bitcasts_and_half_compares() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i16t = m.int(16);
        let f16t = m.half();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let sink_ty = m.func_ty(void, vec![f16t, i16t, i1t, i1t, i1t]);
        let sink = m.function("test.sink", sink_ty, None, false);

        let b = m.new_block();
        let one_i16 = m.i16(0x3C00);
        let two_h = m.f16(0x4000);
        let nan_h = m.f16(0x7E00);
        let one_h = m.f16(0x3C00);
        let sub_h = m.f16(0x0001);
        let zero_h = m.f16(0x0000);
        let h_from_i = m.cast(b, Cast::Bitcast, one_i16, f16t);
        let i_from_h = m.cast(b, Cast::Bitcast, two_h, i16t);
        let lt = m.cmp(b, pred::OLT, one_h, two_h);
        let nan_ord = m.cmp(b, pred::ORD, nan_h, two_h);
        let sub_gt = m.cmp(b, pred::OGT, sub_h, zero_h);
        m.call(b, sink, vec![h_from_i, i_from_h, lt, nan_ord, sub_gt]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | DEAD);
        let Some(sink_call) = m.blocks[b].body.iter().copied().find(|&i| {
            matches!(&m.insts[i as usize].op, Op::Call(_, args) if args.len() == 5)
        }) else {
            panic!("missing sink call");
        };
        let Op::Call(_, args) = &m.insts[sink_call as usize].op else {
            unreachable!();
        };
        let args = args.clone();
        assert_eq!(args[0], m.f16(0x3C00));
        assert_eq!(args[1], m.i16(0x4000));
        assert_eq!(args[2], m.bool(true));
        assert_eq!(args[3], m.bool(false));
        assert_eq!(args[4], m.bool(true));
    }

    #[test]
    fn tracks_native_16bit_usage_and_clears_when_dead() {
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let a = m.f16(0x3C00);
        let c = m.f16(0x4000);
        let _dead = m.bin(b, Bin::Add, a, c);
        m.terminate(b, Term::Ret);

        assert!(m.usage().native_16bit);
        m.optimise(DEAD);
        assert!(!m.usage().native_16bit);
    }
}

/// `LARP_SHADER_TABLE_NEAR=N`: [`FIXED`] gives an earlier read of one of the host's own tables
/// (the lists of view slots, the views' shifts and strides) for a later one only when at most
/// `N` instructions of the layout stand between them; a later read further down reads the
/// table again. Unset (or 0): every earlier one, as before.
fn table_near() -> Option<u32> {
    static N: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("LARP_SHADER_TABLE_NEAR").ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0)
    })
}

//! What is known of an f32 value from how it was made: whether it can be a NaN, an
//! infinity of either sign, a zero (or an f32 denormal, which a host may read as one),
//! or have its sign bit set. The lowering asks before it guards a legacy multiply
//! (`0 × anything = +0`): without a zero against an infinity or a NaN, and without a
//! zero product of the wrong sign, the guard changes nothing.
//!
//! Each rule holds for every input; what is not known is not claimed. Joins (phis)
//! are not followed: a loop's are completed after the code that reads them. A value the
//! lowering knows more of than its instructions say (a maximum whose zeros are ordered
//! by a select on the bits) it records with [`Module::assume`].

use super::{Cast, Const, Module, Op, V};

/// Facts of an f32: a set of these bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Facts(pub u8);

impl Facts {
    /// Not a NaN.
    pub const NOT_NAN: u8 = 1;
    /// Not +infinity.
    pub const NOT_PINF: u8 = 2;
    /// Not -infinity.
    pub const NOT_NINF: u8 = 4;
    /// The sign bit is clear (a NaN aside): +0 and up.
    pub const NONNEG: u8 = 8;
    /// Neither a zero nor an f32 denormal.
    pub const NONZERO: u8 = 16;
    pub const FINITE: u8 = Self::NOT_NAN | Self::NOT_PINF | Self::NOT_NINF;

    pub fn has(self, bits: u8) -> bool {
        self.0 & bits == bits
    }

    pub fn finite(self) -> bool {
        self.has(Self::FINITE)
    }

    /// Of an f32 with these bits.
    pub fn of_bits(x: u32) -> Self {
        let f = f32::from_bits(x);
        let mut r = 0;
        if !f.is_nan() {
            r |= Self::NOT_NAN;
        }
        if f != f32::INFINITY {
            r |= Self::NOT_PINF;
        }
        if f != f32::NEG_INFINITY {
            r |= Self::NOT_NINF;
        }
        if x >> 31 == 0 {
            r |= Self::NONNEG;
        }
        if f.is_normal() || f.is_infinite() || f.is_nan() {
            r |= Self::NONZERO;
        }
        Self(r)
    }

    fn meet(self, o: Self) -> Self {
        Self(self.0 & o.0)
    }
}

/// How deep [`Module::float_facts`] follows operands.
const DEPTH: u32 = 16;

impl Module {
    /// Records facts of `v` its instructions do not show.
    pub fn assume(&mut self, v: V, facts: Facts) {
        if let V::Inst(i) = v {
            self.assumed.insert(i, facts);
        }
    }

    /// What is known of f32 value `v`.
    pub fn float_facts(&self, v: V) -> Facts {
        self.facts_at(v, DEPTH)
    }

    fn facts_at(&self, v: V, depth: u32) -> Facts {
        if depth == 0 {
            return Facts::default();
        }
        let d = depth - 1;
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Float(bits) => Facts::of_bits(bits),
                _ => Facts::default(),
            },
            V::Inst(i) => {
                let own = self.assumed.get(&i).copied().unwrap_or_default();
                let made = self.made_facts(i, d);
                Facts(own.0 | made.0)
            }
            _ => Facts::default(),
        }
    }

    fn made_facts(&self, i: u32, d: u32) -> Facts {
        let f = |v: V| self.facts_at(v, d);
        match &self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, x) => match *x {
                V::Const(c) => match self.consts[c as usize].1 {
                    Const::Int(n) => Facts::of_bits(n as u32),
                    _ => Facts::default(),
                },
                // A float read back from its i32 form.
                V::Inst(j) => match self.insts[j as usize].op {
                    Op::Cast(Cast::Bitcast, y) => f(y),
                    _ => Facts::default(),
                },
                _ => Facts::default(),
            },
            Op::Cast(Cast::UiToFp, _) => Facts(Facts::FINITE | Facts::NONNEG),
            Op::Cast(Cast::SiToFp, _) => Facts(Facts::FINITE),
            Op::Select(_, t, e) => f(*t).meet(f(*e)),
            Op::Bin(op, a, b) if self.is_float(*a) => {
                let (fa, fb) = (f(*a), f(*b));
                match op {
                    // -0 - x is -x exactly (the lowering's negation).
                    super::Bin::Sub if matches!(*a, V::Const(c) if matches!(self.consts[c as usize].1, Const::Float(0x8000_0000))) => {
                        let mut r = fb.0 & (Facts::NOT_NAN | Facts::NONZERO);
                        if fb.has(Facts::NOT_PINF) {
                            r |= Facts::NOT_NINF;
                        }
                        if fb.has(Facts::NOT_NINF) {
                            r |= Facts::NOT_PINF;
                        }
                        Facts(r)
                    }
                    super::Bin::Add if fa.has(Facts::NONNEG) && fb.has(Facts::NONNEG) => {
                        Facts(Facts::NONNEG | Facts::NOT_NINF)
                    }
                    super::Bin::Mul if a == b || fa.has(Facts::NONNEG) && fb.has(Facts::NONNEG) => {
                        Facts(Facts::NONNEG | Facts::NOT_NINF)
                    }
                    _ => Facts::default(),
                }
            }
            Op::Call(func, args) if self.funcs[*func as usize].name.starts_with("dx.op.") => {
                let Some(code) = args.first().and_then(|&c| self.int_value(c)) else {
                    return Facts::default();
                };
                let arg = |k: usize| args.get(k).map_or(Facts::default(), |&v| f(v));
                match code {
                    // FAbs
                    6 => {
                        let x = arg(1);
                        let mut r = Facts::NONNEG | Facts::NOT_NINF | (x.0 & (Facts::NOT_NAN | Facts::NONZERO));
                        if x.has(Facts::NOT_PINF | Facts::NOT_NINF) {
                            r |= Facts::NOT_PINF;
                        }
                        Facts(r)
                    }
                    // Saturate: [0, 1], a NaN gives 0 (the sign of a zero is the host's).
                    7 => Facts(Facts::FINITE),
                    // Cos, Sin, Frc and the roundings of a finite value are finite.
                    12 | 13 | 22 | 26 | 27 | 28 | 29 => Facts(arg(1).0 & Facts::FINITE),
                    // Exp: 2^x is +0 and up.
                    21 => Facts(Facts::NONNEG | Facts::NOT_NINF | (arg(1).0 & Facts::NOT_NAN)),
                    // FMax, FMin: a NaN operand gives the other.
                    35 | 36 => {
                        let (x, y) = (arg(1), arg(2));
                        let nn = (x.0 | y.0) & Facts::NOT_NAN;
                        let both = x.0 & y.0 & (Facts::NOT_PINF | Facts::NOT_NINF | Facts::NONNEG | Facts::NONZERO);
                        // The bound one non-NaN operand puts on the result.
                        let bound = if code == 35 { Facts::NOT_NINF } else { Facts::NOT_PINF };
                        let one = |z: Facts| z.has(Facts::NOT_NAN | bound);
                        let r = nn | both | if one(x) || one(y) { bound } else { 0 };
                        Facts(r)
                    }
                    // FMad: a non-negative product plus a non-negative value.
                    46 => {
                        let (x, y, z) = (arg(1), arg(2), arg(3));
                        let prod = args.get(1) == args.get(2) || x.has(Facts::NONNEG) && y.has(Facts::NONNEG);
                        if prod && z.has(Facts::NONNEG) { Facts(Facts::NONNEG | Facts::NOT_NINF) } else { Facts::default() }
                    }
                    _ => Facts::default(),
                }
            }
            _ => Facts::default(),
        }
    }

    fn is_float(&self, v: V) -> bool {
        matches!(self.types[self.type_of(v).0 as usize], super::TypeDef::Float)
    }
}

/// How a legacy multiply `a × b` (plus an accumulator) is lowered, by what is known of
/// its operands (`Lower::legacy_mul` says why each form is exact).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LegacyForm {
    /// The plain product (and sum).
    Plain,
    /// The product plus +0, then the sum.
    AddZero,
    /// The product, +0 where operand 0 (`a`) or 1 (`b`) compares equal to zero.
    Guard(u8),
    /// The product, +0 where either operand compares equal to zero.
    Full,
}

impl LegacyForm {
    /// `fc`: the accumulator's facts, if there is one; `large`: an operand is a finite
    /// literal of magnitude at least 1.
    pub fn of(fa: Facts, fb: Facts, fc: Option<Facts>, large: bool, mode: crate::emit::LegacyMul) -> Self {
        use crate::emit::LegacyMul;
        let nonzero = |f: Facts| f.has(Facts::NONZERO);
        let special = (nonzero(fa) || fb.finite()) && (nonzero(fb) || fa.finite());
        let signed = nonzero(fa) && nonzero(fb) || fa.has(Facts::NONNEG) && fb.has(Facts::NONNEG);
        if mode == LegacyMul::Fast || special && (signed || mode == LegacyMul::Finite) {
            return Self::Plain;
        }
        if special {
            if fc.is_some_and(|f| f.has(Facts::NONZERO) || f.has(Facts::NONNEG)) {
                return Self::Plain;
            }
            if large {
                return Self::AddZero;
            }
        }
        if nonzero(fa) {
            return Self::Guard(1);
        }
        if nonzero(fb) {
            return Self::Guard(0);
        }
        Self::Full
    }
}

#[cfg(test)]
mod tests {
    use super::Facts;

    #[test]
    fn constants() {
        assert!(Facts::of_bits(1.5f32.to_bits()).has(Facts::FINITE | Facts::NONZERO | Facts::NONNEG));
        assert!(!Facts::of_bits(0x8000_0000).has(Facts::NONNEG));
        assert!(!Facts::of_bits(0).has(Facts::NONZERO));
        assert!(!Facts::of_bits(1).has(Facts::NONZERO));
        assert!(!Facts::of_bits(0x7F80_0000).finite());
        assert!(!Facts::of_bits(0x7FC0_0000).finite());
    }

    /// Every form `LegacyForm::of` picks, over operands and accumulators from a set of
    /// edge values with the facts of each as exact as they can be, gives the legacy
    /// result's bits (a NaN for a NaN), and so does every form it picks from less
    /// knowledge of them, with a host that keeps f32 denormals and one
    /// that flushes them (in its compares as in its arithmetic).
    #[test]
    fn legacy_forms_are_exact() {
        use super::LegacyForm;
        use crate::emit::LegacyMul;
        let mut vals: Vec<u32> = vec![
            0, 1, 0x7F_FFFF, 0x80_0000, 0x0080_0001, 0x1000_0000, 0x3400_0000, 0x3F00_0000, 0x3F80_0000,
            0x3FC0_0000, 0x4000_0000, 0x5F00_0000, 0x7F7F_FFFF, 0x7F80_0000, 0x7FC0_0000, 0x7F80_0001,
            0x2000_0000, 0x1F80_0000, 0x0C00_0000,
        ];
        vals.extend(vals.clone().iter().map(|v| v | 0x8000_0000));
        let flush = |f: f32, ftz: bool| if ftz && f.is_subnormal() { f32::from_bits(f.to_bits() & 0x8000_0000) } else { f };
        let same = |x: f32, y: f32| x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan();
        for ftz in [false, true] {
            let mul = |a: f32, b: f32| flush(flush(a, ftz) * flush(b, ftz), ftz);
            let addf = |a: f32, b: f32| flush(flush(a, ftz) + flush(b, ftz), ftz);
            let is0 = |a: f32| flush(a, ftz) == 0.0;
            for &a in &vals {
                for &b in &vals {
                    for c in std::iter::once(None).chain(vals.iter().map(|&c| Some(c))) {
                        let (af, bf) = (f32::from_bits(a), f32::from_bits(b));
                        let cf = c.map(f32::from_bits);
                        let legacy = if is0(af) || is0(bf) { 0.0 } else { mul(af, bf) };
                        let want = cf.map_or(legacy, |c| addf(legacy, c));
                        let large = [af, bf].iter().any(|x| x.is_finite() && x.abs() >= 1.0);
                        // Every weaker knowledge too: any subset of the true facts.
                        let (ea, eb) = (Facts::of_bits(a).0, Facts::of_bits(b).0);
                        let ec = c.map(|c| Facts::of_bits(c).0);
                        for (ka, kb, kc, kl) in (0..32u8).flat_map(|ka| (0..32u8).flat_map(move |kb| (0..2u8).flat_map(move |kc| [(ka, kb, kc, false), (ka, kb, kc, true)]))) {
                        if kl && !large {
                            continue;
                        }
                        let form = LegacyForm::of(
                            Facts(ea & ka),
                            Facts(eb & kb),
                            ec.map(|e| Facts(if kc == 1 { e } else { 0 })),
                            kl,
                            LegacyMul::Exact,
                        );
                        let p = mul(af, bf);
                        let m = match form {
                            LegacyForm::Plain => p,
                            LegacyForm::AddZero => addf(p, 0.0),
                            LegacyForm::Guard(0) => if is0(af) { 0.0 } else { p },
                            LegacyForm::Guard(_) => if is0(bf) { 0.0 } else { p },
                            LegacyForm::Full => legacy,
                        };
                        let got = cf.map_or(m, |c| addf(m, c));
                        assert!(same(got, want), "{a:#x} * {b:#x} + {c:x?} ftz={ftz} {form:?}: {got:?} want {want:?}");
                        }
                    }
                }
            }
        }
    }
}

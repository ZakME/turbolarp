//! The f32-to-f16 narrowing of the lowering (`lower::Lower::f16_bits`) checked over
//! every f32 bit pattern: its operations as Rust, against the bit-by-bit rounding it
//! replaced (`reference`), to nearest even and toward zero, with the host's float
//! operations keeping f32 denormals and flushing them.
//!
//! Over 2^32 inputs: `cargo test --release -p larp-shader f16_narrowing -- --ignored`.

/// The narrowing as the lowering emitted it before: integer operations only.
fn reference(x: u32, rtz: bool) -> u32 {
    let sign = (x >> 16) & 0x8000;
    let a = x & 0x7FFF_FFFF;
    let rebased = a.wrapping_sub(0x3800_0000);
    let normal = if rtz {
        rebased >> 13
    } else {
        let lsb = (rebased >> 13) & 1;
        rebased.wrapping_add(0xFFF).wrapping_add(lsb) >> 13
    };
    let big = if rtz { 0x7BFF } else { 0x7C00 };
    let normal = if normal >= 0x7C00 { big } else { normal };
    let normal = if a == 0x7F80_0000 { 0x7C00 } else { normal };
    let e = a >> 23;
    let s = 126u32.wrapping_sub(e);
    let s = if s > 31 { 31 } else { s };
    let mant = (a & 0x7F_FFFF) | 0x80_0000;
    let mant = if e == 0 { 0 } else { mant };
    let q = mant >> s;
    let den = if rtz {
        q
    } else {
        let s1 = s.wrapping_sub(1);
        let half = (mant >> s1) & 1;
        let below = (1u32 << s1).wrapping_sub(1);
        let rest = u32::from(mant & below != 0);
        let tie = rest | (q & 1);
        q + (half & tie)
    };
    let r = if a < 0x3880_0000 { den } else { normal };
    let r = if a > 0x7F80_0000 { ((a >> 13) & 0x3FF) | 0x7E00 } else { r };
    r | sign
}

/// A host float operand: an f32 denormal reads as a zero of its sign where the host
/// flushes them.
fn host_in(f: f32, ftz: bool) -> f32 {
    if ftz && f.is_subnormal() { f32::from_bits(f.to_bits() & 0x8000_0000) } else { f }
}

/// The narrowing as the lowering emits it now (`lower::Lower::f16_bits`), operation by
/// operation.
fn emitted(x: u32, rtz: bool, ftz: bool) -> u32 {
    let sign = (x >> 16) & 0x8000;
    let a = x & 0x7FFF_FFFF;
    let af = host_in(f32::from_bits(a), ftz);
    let (normal, den) = if rtz {
        let normal = a.wrapping_add(0xC800_0000) >> 13;
        let normal = normal.min(0x7BFF);
        let normal = if a == 0x7F80_0000 { 0x7C00 } else { normal };
        // `fptoui` of a product below 2^10, exact.
        let den = (af * 16_777_216.0) as u32;
        (normal, den)
    } else {
        let lsb = (a >> 13) & 1;
        let normal = a.wrapping_add(0xC800_0FFF).wrapping_add(lsb) >> 13;
        let normal = normal.min(0x7C00);
        // 0.5 + a rounds `a` to nearest even in units of 2^-24, 0.5's ulp.
        let den = (af + 0.5).to_bits().wrapping_sub(0x3F00_0000);
        (normal, den)
    };
    let r = if a < 0x3880_0000 { den } else { normal };
    let r = if a > 0x7F80_0000 { ((a >> 13) & 0x3FF) | 0x7E00 } else { r };
    r | sign
}

#[test]
fn f16_narrowing_samples() {
    // Every exponent with a spread of mantissas, both signs.
    for e in 0..256u32 {
        for m in [0u32, 1, 0xFFF, 0x1000, 0x1FFF, 0x2000, 0x3FFF, 0x5000, 0x40_0000, 0x7F_E000, 0x7F_FFFF] {
            for s in [0, 0x8000_0000] {
                let x = s | e << 23 | m;
                for rtz in [false, true] {
                    for ftz in [false, true] {
                        assert_eq!(emitted(x, rtz, ftz), reference(x, rtz), "{x:#010x} rtz={rtz} ftz={ftz}");
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "2^32 inputs: run in release"]
fn f16_narrowing_exhaustive() {
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).min(16) as u64;
    let chunk = (1u64 << 32) / threads;
    let bad: u64 = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || {
                    let mut bad = 0u64;
                    for x in t * chunk..(t + 1) * chunk {
                        let x = x as u32;
                        for rtz in [false, true] {
                            let want = reference(x, rtz);
                            for ftz in [false, true] {
                                if emitted(x, rtz, ftz) != want {
                                    if bad < 8 {
                                        eprintln!("{x:#010x} rtz={rtz} ftz={ftz}");
                                    }
                                    bad += 1;
                                }
                            }
                        }
                    }
                    bad
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).sum()
    });
    assert_eq!(bad, 0);
}

/// After the lowering's rounding, any host conversion of the f16 value back is not
/// needed: the result is the bits. This checks the claim the other way: every result
/// widens to the exact rounding of the input (to nearest even) as Rust's own
/// conversion through f64 gives, for finite inputs.
#[test]
#[ignore = "2^32 inputs: run in release"]
fn f16_narrowing_matches_ieee() {
    fn half_to_f64(h: u32) -> f64 {
        let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
        let e = (h >> 10) & 0x1F;
        let m = f64::from(h & 0x3FF);
        match e {
            0 => s * m * 2f64.powi(-24),
            31 => s * f64::INFINITY,
            _ => s * (1.0 + m / 1024.0) * 2f64.powi(e as i32 - 15),
        }
    }
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).min(16) as u64;
    let chunk = (1u64 << 32) / threads;
    let bad: u64 = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || {
                    let mut bad = 0u64;
                    for x in t * chunk..(t + 1) * chunk {
                        let x = x as u32;
                        let f = f32::from_bits(x);
                        if !f.is_finite() || f.is_subnormal() {
                            continue;
                        }
                        let got = half_to_f64(emitted(x, false, false));
                        // The two neighbours of `f` among halves; nearest wins, ties to even.
                        let v = f64::from(f);
                        let h = emitted(x, false, false);
                        let ok = if got.is_infinite() {
                            v.abs() >= 65520.0
                        } else {
                            let ulp = if (h >> 10) & 0x1F == 0 {
                                2f64.powi(-24)
                            } else {
                                2f64.powi(((h >> 10) & 0x1F) as i32 - 25)
                            };
                            let d = (v - got).abs();
                            d < ulp / 2.0 || (d == ulp / 2.0 && h & 1 == 0)
                        };
                        if !ok {
                            bad += 1;
                        }
                    }
                    bad
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).sum()
    });
    assert_eq!(bad, 0);
}

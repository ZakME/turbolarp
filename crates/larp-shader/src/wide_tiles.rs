//! The title's lists of 16 x 16 screen tiles on a scene wider than 4096 pixels
//! (`LARP_DISPLAY_WIDE`, 5120x1440 for 32:9).
//!
//! The raster classification (CS_WriteRasterClassificationResults, b8f3f7979d6bbc50 and
//! 4e9b58cc637d9272) sorts the screen's tiles into the lists of their classes, one typed
//! buffer at table 0 +0x780, a tile a word: `x | y << 8 | class word << 16`, its x and y in
//! tiles. The programs that run over a list (the directional shadow's traces and cascades,
//! the RT shadows' tiled forms, the tiled lighting...) take their tile's first pixel from it
//! as `(w & 0xff) << 4` and `((w >> 8) & 0xff) << 4`. The console's widest scene is 3840
//! (240 tiles), so 8 bits are enough there; at 5120 a row has 320 tiles, and the tiles from
//! x 256 on are written as tile x - 256 of the next row: everything right of pixel 4096 is
//! left with what the lists' programs wrote there last (a vertical seam at x = 4096, the
//! sun's shadow and the tiled lighting cut off).
//!
//! With [`on`] (set by the runner for a wide output over 4096 pixels: its height is always
//! 1440, 90 rows of tiles) the word is `x | y << 9 | class word << 16`, x 9 bits (up to 7680
//! pixels) and y 7 (up to 2048): the class word keeps its 16 bits, which the lists' programs
//! read (bit 14 and others are set by the classification's writers). The console programs
//! that make and read the words have their fields changed in their code before it is
//! translated ([`patch`], from `NativeProgram::patched_code`, on every path that builds a
//! program's IR); our replacements of such programs (`shaders/replace/`, `tile_word.hlsli`)
//! are compiled a second time with `LARP_WIDE_TILES` and that form is loaded instead
//! (`larp-gpu` `shader_replace`). The shader cache keys each program whose code is changed on
//! the changes ([`crate::emit::rules_for`]), so a 16:9 run and a wide one never share its
//! translation.
//!
//! The sites, found in the code (not by hash: not every program of the title is known here):
//! - a reader: `buffer_load_format_x vW` through a descriptor loaded from table offset 0x780
//!   (`s_load_dwordx4 s[n:n+3], s[t:t+1], 0x780`), `v_readfirstlane_b32 sR, vW`, then both
//!   `s_bfe_u32 _, sR, 0x80000` (x) and `s_bfe_u32 _, sR, 0x80008` (y) before sR is written
//!   again: the literals become 0x90000 and 0x70009; or per lane, `v_bfe_u32 _, vW, 0, 8` and
//!   `v_bfe_u32 _, vW, 8, 8` (VOP3, inline constants), which become (0, 9) and (9, 7). Every
//!   reader of the lists among the saved programs has one of these two forms; a load with only
//!   one of x and y is left alone.
//! - a writer: `buffer_store_format_xyzw v[d:d+3]` through such a descriptor, `vd` the result
//!   of a `v_or3_b32` of a `v_lshlrev_b32 _, 8, _` and a `v_lshlrev_b32 _, 16, _` (and the
//!   x): the shift by 8 becomes one by 9.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use crate::gfx10::{self, Encoding, Fields, Instruction, Operand};

static ON: AtomicBool = AtomicBool::new(false);

/// Makes the lists' words wide (or not) for the programs translated from now on. Called once
/// by the runner before any program is translated.
pub fn set(on: bool) {
    ON.store(on, Relaxed);
}

/// Whether the lists' words are wide in this run.
pub fn on() -> bool {
    ON.load(Relaxed)
}

/// The table offset of the lists' typed buffer's descriptor.
const LIST_DESCRIPTOR: i32 = 0x780;
/// `s_bfe_u32` field literals (offset in bits 0-4, width in bits 16-22): the console's x and
/// y, and ours.
const X_FIELD: u32 = 0x0008_0000;
const Y_FIELD: u32 = 0x0008_0008;
const WIDE_X_FIELD: u32 = 0x0009_0000;
const WIDE_Y_FIELD: u32 = 0x0007_0009;
/// Inline constant operand codes of 0, 7, 8, 9 and 16.
const CONST_0: u8 = 128;
const CONST_7: u8 = 128 + 7;
const CONST_8: u8 = 128 + 8;
const CONST_9: u8 = 128 + 9;
const CONST_16: u8 = 128 + 16;
/// How far after a load its readfirstlane and field reads, and before a store the words'
/// making, are looked for (the readers do it in the next few instructions; the writers make
/// the word before their loop over the classes).
const READ_WINDOW: usize = 24;
const WRITE_WINDOW: usize = 96;

/// One dword of the code changed: its byte offset, the title's word and ours.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Site {
    pub at: usize,
    pub stock: u32,
    pub ours: u32,
}

/// The sites of `code` (a program's GFX10 code as stored) whatever [`on`] says; empty for a
/// program that neither makes nor reads the lists' words, or whose code does not decode.
pub fn sites(code: &[u8], wave64: bool) -> Vec<Site> {
    let Ok(insts) = gfx10::decode(code) else {
        return Vec::new();
    };
    let fields: Vec<Fields> = insts.iter().map(|i| i.fields(wave64)).collect();
    let mut out = Vec::new();
    // The descriptors loaded from the list's table offset, by first SGPR, as the code runs
    // in order (the sites are in straight-line stretches after the loads).
    let mut list_rsrc: Vec<bool> = vec![false; 128];
    for (n, (inst, f)) in insts.iter().zip(&fields).enumerate() {
        let name = inst.name().unwrap_or("");
        // what an SGPR write leaves there is no longer the descriptor
        if let Some(Operand::Scalar { code, dwords }) = sgpr_dst(f) {
            for s in code..code.saturating_add(dwords).min(128) {
                list_rsrc[s as usize] = false;
            }
        }
        if let Fields::Smem { data: Some(Operand::Scalar { code, .. }), offset, .. } = f {
            if name == "s_load_dwordx4" && *offset == LIST_DESCRIPTOR && (*code as usize) < 128 {
                list_rsrc[*code as usize] = true;
            }
            continue;
        }
        let Fields::Buffer { data: Some(Operand::Vector { reg, dwords }), rsrc: Operand::Scalar { code: rsrc, .. }, .. } =
            f
        else {
            continue;
        };
        if !list_rsrc.get(*rsrc as usize).copied().unwrap_or(false) {
            continue;
        }
        match name {
            "buffer_load_format_x" => out.extend(reader(&insts, &fields, n, *reg)),
            "buffer_store_format_xyzw" if *dwords == 4 => out.extend(writer(&insts, &fields, n, *reg)),
            _ => {}
        }
    }
    out.sort_by_key(|s| s.at);
    out.dedup();
    out
}

/// `code` with the sites changed when [`on`]: how many.
pub(crate) fn patch(code: &mut [u8], wave64: bool) -> usize {
    if !on() {
        return 0;
    }
    let sites = sites(code, wave64);
    let mut done = 0;
    for s in &sites {
        let Some(bytes) = code.get_mut(s.at..s.at + 4) else {
            continue;
        };
        if u32::from_le_bytes(bytes.try_into().expect("4 bytes")) == s.stock {
            bytes.copy_from_slice(&s.ours.to_le_bytes());
            done += 1;
        }
    }
    done
}

/// The scalar registers an instruction writes, if any (not its carry or lane-mask results).
fn sgpr_dst(f: &Fields) -> Option<Operand> {
    match f {
        Fields::Sop { dst, .. } => *dst,
        Fields::Valu(v) => v.dst,
        Fields::Smem { data, .. } => *data,
        _ => None,
    }
    .filter(|o| matches!(o, Operand::Scalar { .. }))
}

/// Whether the instruction writes SGPR `code`.
fn writes_sgpr(f: &Fields, code: u8) -> bool {
    matches!(sgpr_dst(f), Some(Operand::Scalar { code: c, dwords }) if c <= code && code < c.saturating_add(dwords))
}

/// Whether the instruction writes VGPR `reg`.
fn writes_vgpr(f: &Fields, reg: u8) -> bool {
    let dst = match f {
        Fields::Valu(v) => v.dst,
        Fields::Buffer { data, .. } => *data,
        Fields::Ds { dst, .. } => *dst,
        Fields::Flat { dst, .. } => *dst,
        _ => None,
    };
    matches!(dst, Some(Operand::Vector { reg: r, dwords }) if r <= reg && reg < r.saturating_add(dwords))
}

fn is_vgpr(o: &Operand, reg: u8) -> bool {
    matches!(o, Operand::Vector { reg: r, dwords: 1 } if *r == reg)
}

/// The field reads of the reader whose list word is loaded into `vw` at instruction `n`: in
/// the first lane's copy (`v_readfirstlane_b32 sR, vW`, then `s_bfe_u32` with the literal
/// fields), or per lane (`v_bfe_u32 _, vW, 0, 8` and `v_bfe_u32 _, vW, 8, 8`, VOP3 with
/// inline constants). Both of x and y, in one form, or nothing.
fn reader(insts: &[Instruction], fields: &[Fields], n: usize, vw: u8) -> Vec<Site> {
    let end = (n + 1 + READ_WINDOW).min(insts.len());
    let (mut vx, mut vy) = (None, None);
    let mut sr = None;
    for m in n + 1..end {
        let Fields::Valu(v) = &fields[m] else {
            if writes_vgpr(&fields[m], vw) {
                break;
            }
            continue;
        };
        let reads_vw = v.src.first().is_some_and(|o| is_vgpr(o, vw));
        match insts[m].name() {
            Some("v_readfirstlane_b32") if reads_vw && sr.is_none() => {
                if let Some(Operand::Scalar { code, dwords: 1 }) = v.dst {
                    sr = Some((m, code));
                }
            }
            Some("v_bfe_u32")
                if reads_vw
                    && insts[m].encoding == Encoding::Vop3
                    && insts[m].words.len() == 2
                    && v.neg == 0
                    && v.abs == 0 =>
            {
                let word = insts[m].words[1];
                let at = insts[m].offset + 4;
                // src1 bits 9-17, src2 bits 18-26
                let with = |src1: u8, src2: u8| (word & !(0x3ffff << 9)) | u32::from(src1) << 9 | u32::from(src2) << 18;
                match (v.src.get(1), v.src.get(2)) {
                    (Some(Operand::Const(CONST_0)), Some(Operand::Const(CONST_8))) => {
                        vx = Some(Site { at, stock: word, ours: with(CONST_0, CONST_9) })
                    }
                    (Some(Operand::Const(CONST_8)), Some(Operand::Const(CONST_8))) => {
                        vy = Some(Site { at, stock: word, ours: with(CONST_9, CONST_7) })
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        if writes_vgpr(&fields[m], vw) {
            break;
        }
    }
    if let (Some(x), Some(y)) = (vx, vy) {
        return vec![x, y];
    }
    let Some((m, sr)) = sr else {
        return Vec::new();
    };
    let (mut x, mut y) = (None, None);
    for k in m + 1..(m + 1 + READ_WINDOW).min(insts.len()) {
        if insts[k].name() == Some("s_bfe_u32")
            && insts[k].encoding == Encoding::Sop2
            && insts[k].words.len() == 2
            && let Fields::Sop { src, .. } = &fields[k]
            && matches!(src.first(), Some(Operand::Scalar { code, dwords: 1 }) if *code == sr)
        {
            let at = insts[k].offset + 4;
            match src.get(1) {
                Some(Operand::Literal(X_FIELD)) => x = Some(Site { at, stock: X_FIELD, ours: WIDE_X_FIELD }),
                Some(Operand::Literal(Y_FIELD)) => y = Some(Site { at, stock: Y_FIELD, ours: WIDE_Y_FIELD }),
                _ => {}
            }
        }
        if writes_sgpr(&fields[k], sr) {
            break;
        }
    }
    match (x, y) {
        (Some(x), Some(y)) => vec![x, y],
        _ => Vec::new(),
    }
}

/// The shift of the y of the word the writer at instruction `n` stores from `vd`.
fn writer(insts: &[Instruction], fields: &[Fields], n: usize, vd: u8) -> Vec<Site> {
    let start = n.saturating_sub(WRITE_WINDOW);
    // the v_or3_b32 that makes vd (the copies into vd+1..vd+3 are of it)
    let Some(or3) = (start..n).rev().find(|&m| writes_vgpr(&fields[m], vd)) else {
        return Vec::new();
    };
    if insts[or3].name() != Some("v_or3_b32") {
        return Vec::new();
    }
    let Fields::Valu(v) = &fields[or3] else {
        return Vec::new();
    };
    let srcs: Vec<u8> = v
        .src
        .iter()
        .filter_map(|o| match o {
            Operand::Vector { reg, dwords: 1 } => Some(*reg),
            _ => None,
        })
        .collect();
    if srcs.len() != 3 || v.neg != 0 || v.abs != 0 {
        return Vec::new();
    }
    // each source's last writer before the v_or3_b32, if a left shift by a constant
    let shift_of = |reg: u8| -> Option<(usize, u8)> {
        let m = (start..or3).rev().find(|&m| writes_vgpr(&fields[m], reg))?;
        if insts[m].name() != Some("v_lshlrev_b32") {
            return None;
        }
        let Fields::Valu(s) = &fields[m] else {
            return None;
        };
        match s.src.first() {
            Some(Operand::Const(c)) if s.sdwa.is_none() && s.dpp.is_none() => Some((m, *c)),
            _ => None,
        }
    };
    let shifts: Vec<Option<(usize, u8)>> = srcs.iter().map(|&r| shift_of(r)).collect();
    let by8: Vec<usize> = shifts.iter().flatten().filter(|s| s.1 == CONST_8).map(|s| s.0).collect();
    let by16 = shifts.iter().flatten().filter(|s| s.1 == CONST_16).count();
    let [m] = by8[..] else {
        return Vec::new();
    };
    if by16 != 1 {
        return Vec::new();
    }
    // src0 of v_lshlrev_b32: bits 0-8 of the first dword (VOP2) or of the second (VOP3)
    let inst = &insts[m];
    let (word, at) = match inst.encoding {
        Encoding::Vop2 if !inst.words.is_empty() => (0, inst.offset),
        Encoding::Vop3 if inst.words.len() >= 2 => (1, inst.offset + 4),
        _ => return Vec::new(),
    };
    let stock = inst.words[word];
    if stock & 0x1ff != u32::from(CONST_8) {
        return Vec::new();
    }
    vec![Site { at, stock, ours: (stock & !0x1ff) | u32::from(CONST_9) }]
}

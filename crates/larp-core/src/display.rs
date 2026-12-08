//! A display wider than 16:9 (`LARP_DISPLAY_WIDE=WxH`, 5120x1440 for a
//! 32:9 one) and where the title's interface goes on it
//! (`LARP_UI_LETTERBOX`). Read by the runner (which patches the image for
//! the size, `apps/larp` `wide.rs`), the display mode the console reports
//! (`larp_gpu::dxgi`), the present (`larp_gpu::host`, `larp_gpu::planes`),
//! the interface composite's placement (`larp_gpu::draw`) and the settings
//! (`larp_hle::settings`, which leave the title's own output size alone).
//!
//! Ported from VIctory-NVIDIA-RT (`VICTORY_DISPLAY_WIDE`,
//! `VICTORY_UI_LETTERBOX`; `native_1440p::wide_of`, `compose::ui_band`).

use std::sync::OnceLock;

/// The height every wide size has: the patched fields of the title's
/// output were worked out for 1440 lines.
pub const WIDE_HEIGHT: u32 = 1440;
/// The narrowest and widest width taken (a multiple of 8 between).
pub const WIDE_MIN_WIDTH: u32 = 2560;
pub const WIDE_MAX_WIDTH: u32 = 7680;

/// The variable's value read as a wide size: a width of 2560 to 7680, a
/// multiple of 8, by 1440 (`5120x1440`); an error names anything else.
pub fn parse_wide(asked: &str) -> Result<(u32, u32), String> {
    let size = asked.trim().split_once(['x', 'X']).and_then(|(w, h)| {
        Some((w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?))
    });
    match size {
        Some((w, WIDE_HEIGHT)) if (WIDE_MIN_WIDTH..=WIDE_MAX_WIDTH).contains(&w) && w % 8 == 0 => Ok((w, WIDE_HEIGHT)),
        _ => Err(format!(
            "LARP_DISPLAY_WIDE={asked}: not a size the output can be patched to (a width of {WIDE_MIN_WIDTH} to {WIDE_MAX_WIDTH}, a multiple of 8, by {WIDE_HEIGHT}: 5120x1440); the output stays the title's own"
        )),
    }
}

/// `LARP_DISPLAY_WIDE` as asked: `Ok(None)` unset or empty, the error of
/// [`parse_wide`] for a value that is no wide size.
pub fn wide_asked() -> Result<Option<(u32, u32)>, String> {
    match std::env::var("LARP_DISPLAY_WIDE") {
        Ok(v) if !v.trim().is_empty() => parse_wide(&v).map(Some),
        _ => Ok(None),
    }
}

/// The wide size of this run, read once: `None` without
/// `LARP_DISPLAY_WIDE`, or with a value that is not a wide size (the
/// runner says so, [`wide_asked`]).
pub fn wide() -> Option<(u32, u32)> {
    static WIDE: OnceLock<Option<(u32, u32)>> = OnceLock::new();
    *WIDE.get_or_init(|| wide_asked().ok().flatten())
}

/// A `LARP_UI_LETTERBOX` value as an aspect: `WxH` or a bare ratio;
/// `None` for `0`, a non-positive, non-finite or unreadable value
/// (the interface stretched).
pub fn parse_aspect(v: &str) -> Option<f32> {
    let v = v.trim();
    match v.split_once(['x', 'X', ':']) {
        Some((w, h)) => Some(w.trim().parse::<f32>().ok()? / h.trim().parse::<f32>().ok()?),
        None => v.parse::<f32>().ok(),
    }
    .filter(|a| a.is_finite() && *a > 0.0)
}

/// The aspect the title's interface is kept at, in the middle of a wide
/// picture: only with [`wide`] and a `LARP_UI_LETTERBOX` aspect (e.g. `16x9`);
/// unset or `0` leaves the interface as the title lays it out over the whole
/// width (with the legacy UI flag off it lays out for the wide mode itself:
/// its corners at the screen's corners, not stretched). Read once.
pub fn ui_aspect() -> Option<f32> {
    static ASPECT: OnceLock<Option<f32>> = OnceLock::new();
    *ASPECT.get_or_init(|| {
        wide()?;
        match std::env::var("LARP_UI_LETTERBOX") {
            Ok(v) if !v.trim().is_empty() => parse_aspect(&v),
            _ => None,
        }
    })
}

/// The pixels of a `width` x `height` picture the interface fills when it
/// is kept at `aspect`: (left edge, band width), rounded to whole pixels
/// and centred; `None` when the picture is no wider than the band.
pub fn band(aspect: f32, width: u32, height: u32) -> Option<(u32, u32)> {
    if width == 0 || height == 0 || !aspect.is_finite() || aspect <= 0.0 {
        return None;
    }
    let band = ((height as f32 * aspect).round() as u32).max(1);
    if band >= width {
        return None;
    }
    Some(((width - band) / 2, band))
}

/// [`band`] at this run's [`ui_aspect`].
pub fn ui_band(width: u32, height: u32) -> Option<(u32, u32)> {
    band(ui_aspect()?, width, height)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_sizes() {
        assert_eq!(parse_wide("5120x1440").unwrap(), (5120, 1440));
        assert_eq!(parse_wide(" 3440 X 1440 ").unwrap(), (3440, 1440));
        assert_eq!(parse_wide("2560x1440").unwrap(), (2560, 1440));
        assert_eq!(parse_wide("7680x1440").unwrap(), (7680, 1440));
        for bad in ["", "5120", "5120x1080", "1920x1440", "5121x1440", "7688x1440", "widex1440", "5120x1440x2"] {
            assert!(parse_wide(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn aspects() {
        assert!((parse_aspect("16x9").unwrap() - 16.0 / 9.0).abs() < 1e-6);
        assert!((parse_aspect("21:9").unwrap() - 21.0 / 9.0).abs() < 1e-6);
        assert!((parse_aspect("1.5").unwrap() - 1.5).abs() < 1e-6);
        for none in ["0", "-1", "nan", "inf", "16x0", "wide"] {
            assert!(parse_aspect(none).is_none(), "{none}");
        }
    }

    #[test]
    fn bands() {
        // 32:9 with a 16:9 interface: 2560 wide, 1280 from the left.
        assert_eq!(band(16.0 / 9.0, 5120, 1440), Some((1280, 2560)));
        // 21:9.
        assert_eq!(band(16.0 / 9.0, 3440, 1440), Some((440, 2560)));
        // No wider than the band: nothing to keep.
        assert_eq!(band(16.0 / 9.0, 2560, 1440), None);
        assert_eq!(band(16.0 / 9.0, 0, 1440), None);
    }
}

//! A wider field of view than the title's (`larp_game::hooks::CameraFov`):
//! the settings' `fov`, its row of the menu, or `LARP_FOV`.
//!
//! The value is a multiplier of the vertical field of view each camera
//! frame carries (1 is stock). It is applied where the title turns the
//! rendered camera frame into its game viewport (`CViewport`'s propagate,
//! the hook in `apps/larp` `hooks.rs` `camera_fov`): the frame's field of
//! view is scaled for that one call and put back after, so the viewport's
//! projection, its frustum (culling, LOD, streaming), the render records
//! the render thread copies from it (rays, the upscaler's and frame
//! generation's camera) all see the same wider camera, and the camera
//! system's own state never does. Read at every frame: a change from the
//! menu shows at the next frame.
//!
//! Left alone: the first-person view (the title's view mode 2), whose own
//! field of view is its eyes'. Every other rendered camera is scaled,
//! cutscenes and aiming included (a scope's zoom stays a zoom: the
//! multiplier keeps it in proportion).

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// The multiplier's f32 bits; 1.0 to start with.
static SCALE: AtomicU32 = AtomicU32::new(0x3F80_0000);
/// Whether the hook is placed (the status line says so if not).
static HOOKED: AtomicBool = AtomicBool::new(false);
/// Whether the first scaled frame has been logged.
static SEEN: AtomicBool = AtomicBool::new(false);

/// The least and the most multiplier taken.
pub const RANGE: std::ops::RangeInclusive<f64> = 0.5..=2.0;
/// The widest vertical field of view, in degrees, a scaled frame gets.
const MAX_DEGREES: f32 = 120.0;
/// The title's view mode for its first-person view.
const FIRST_PERSON: u32 = 2;

/// The option's value (`crate::settings`): the multiplier, `None` for stock.
pub fn set(scale: Option<f64>) {
    let s = scale.filter(|s| RANGE.contains(s)).unwrap_or(1.0) as f32;
    let was = f32::from_bits(SCALE.swap(s.to_bits(), Ordering::AcqRel));
    if was != s {
        tracing::info!("fov: vertical field of view x{s:.2}");
        SEEN.store(false, Ordering::Relaxed);
    }
}

/// The multiplier now.
pub fn scale() -> f32 {
    f32::from_bits(SCALE.load(Ordering::Acquire))
}

/// The hook is placed (`apps/larp` `hooks.rs` `camera_fov`).
pub fn hooked() {
    HOOKED.store(true, Ordering::Release);
}

/// The menu's line for the option.
pub fn status() -> String {
    let s = scale();
    if !HOOKED.load(Ordering::Acquire) {
        return "No camera hook for this game build: the field of view is the title's.".to_owned();
    }
    if (s - 1.0).abs() < 1e-4 {
        String::new()
    } else {
        format!("Gameplay and cutscene cameras at {:.0}% of the title's vertical field of view (not first person).", s * 100.0)
    }
}

/// The field of view a camera frame is to be drawn with: `degrees` (the
/// frame's vertical field of view) scaled, or `None` to leave it
/// (stock, the first-person view, or a value that is not a field of view).
pub fn scaled(degrees: f32, view_mode: Option<u32>) -> Option<f32> {
    let s = scale();
    if (s - 1.0).abs() < 1e-4 || view_mode == Some(FIRST_PERSON) || !(degrees > 1.0 && degrees < 179.0) {
        return None;
    }
    let out = (degrees * s).clamp(1.0, MAX_DEGREES.max(degrees));
    if !SEEN.swap(true, Ordering::Relaxed) {
        tracing::info!("fov: camera frame {degrees:.2} deg drawn at {out:.2} deg (x{s:.2})");
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: Option<f32>, b: f32) -> bool {
        a.is_some_and(|a| (a - b).abs() < 1e-3)
    }

    #[test]
    fn scales_third_person_and_leaves_first_person_and_stock() {
        set(None);
        assert_eq!(scaled(50.0, Some(1)), None);
        set(Some(1.2));
        assert!(near(scaled(50.0, Some(1)), 60.0));
        assert!(near(scaled(50.0, None), 60.0));
        assert_eq!(scaled(50.0, Some(FIRST_PERSON)), None);
        // Capped, and a wide frame is never narrowed.
        assert_eq!(scaled(110.0, Some(0)), Some(120.0));
        set(Some(1.5));
        assert_eq!(scaled(130.0, Some(0)), Some(130.0));
        // Not a field of view.
        assert_eq!(scaled(f32::NAN, Some(0)), None);
        // Out of range: stock.
        set(Some(5.0));
        assert_eq!(scaled(50.0, Some(0)), None);
        set(None);
    }
}

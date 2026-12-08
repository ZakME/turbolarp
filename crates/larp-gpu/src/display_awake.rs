//! Keeps the display awake only while the presentation window is foreground.
//!
//! Uses `SetThreadExecutionState(ES_CONTINUOUS | ES_DISPLAY_REQUIRED)` on the
//! window-owning thread (via [`crate::alt_enter`]), scoped to [`super::host`]'s
//! presentation HWND — not every window of the process. Cleared on focus loss,
//! minimize, and destroy. No timer or polling loop.

use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::Foundation::HWND;
use windows::Win32::System::Power::{ES_CONTINUOUS, ES_DISPLAY_REQUIRED, SetThreadExecutionState};
use windows::Win32::UI::WindowsAndMessaging::{
    GetForegroundWindow, IsIconic, SIZE_MINIMIZED, WA_INACTIVE, WM_ACTIVATE, WM_DESTROY, WM_NCDESTROY,
    WM_SIZE,
};

/// Posted when the presentation HWND is first known so the window thread can
/// apply the display request (the render thread must not own that state).
pub(crate) const WM_APP_DISPLAY_AWAKE: u32 = 0x8000 + 0x4E;

/// Whether this thread currently holds an `ES_DISPLAY_REQUIRED` request.
static DISPLAY_REQUIRED: AtomicBool = AtomicBool::new(false);

/// Pure policy: require the display only for the shown, foreground, non-minimized window.
pub(crate) fn want_display_required(shown: bool, foreground: bool, minimized: bool) -> bool {
    shown && foreground && !minimized
}

fn apply(want: bool) {
    if DISPLAY_REQUIRED.load(Ordering::Relaxed) == want {
        return;
    }
    let flags = if want {
        ES_CONTINUOUS | ES_DISPLAY_REQUIRED
    } else {
        ES_CONTINUOUS
    };
    // SAFETY: documented flags for this thread's display-only request.
    let previous = unsafe { SetThreadExecutionState(flags) };
    if previous.0 == 0 {
        tracing::warn!("display power request could not be updated");
        return;
    }
    DISPLAY_REQUIRED.store(want, Ordering::Relaxed);
    tracing::info!(display_required = want, "display power: presentation window keep-awake updated");
}

fn sync_for_hwnd(hwnd: HWND, shown_in: usize) {
    let shown = shown_in != 0 && hwnd.0 as usize == shown_in;
    if !shown {
        apply(false);
        return;
    }
    // SAFETY: inspects the desktop's foreground / iconic state for our HWND.
    let foreground = unsafe { GetForegroundWindow() } == hwnd;
    let minimized = unsafe { IsIconic(hwnd) }.as_bool();
    apply(want_display_required(true, foreground, minimized));
}

/// Called from the shared window message path for every message. Only the
/// presentation HWND ([`shown_in`]) can turn the display request on.
pub(crate) fn on_window_message(hwnd: *mut std::ffi::c_void, message: u32, wparam: usize, shown_in: usize) {
    if shown_in == 0 || hwnd as usize != shown_in {
        return;
    }
    let hwnd = HWND(hwnd);
    match message {
        WM_APP_DISPLAY_AWAKE => sync_for_hwnd(hwnd, shown_in),
        WM_ACTIVATE => {
            let active = (wparam & 0xFFFF) != WA_INACTIVE as usize;
            // SAFETY: iconic query on the presentation window.
            let minimized = unsafe { IsIconic(hwnd) }.as_bool();
            apply(want_display_required(true, active, minimized));
        }
        WM_SIZE => {
            if wparam as u32 == SIZE_MINIMIZED {
                apply(false);
            } else {
                sync_for_hwnd(hwnd, shown_in);
            }
        }
        WM_DESTROY | WM_NCDESTROY => apply(false),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn display_request_needs_shown_foreground_and_not_minimized() {
        assert!(super::want_display_required(true, true, false));
        assert!(!super::want_display_required(true, true, true));
        assert!(!super::want_display_required(true, false, false));
        assert!(!super::want_display_required(false, true, false));
    }
}

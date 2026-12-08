//! Named ranges on the host's lists (`LARP_GPU_MARKERS=1`, or with
//! `LARP_PIX`): `BeginEvent` and `EndEvent` on the D3D12 list, which PIX,
//! Nsight Graphics, Nsight Systems' D3D12 trace and RenderDoc show as the
//! frame's passes, and which DRED's breadcrumbs keep as the place where a
//! removed device's work was.
//!
//! A range opens where [`crate::cardzones`] marks the list: where its work
//! becomes another kind (draws into another set of targets, a dispatch of
//! another program, work of the layer's own) or the title's next render
//! phase begins. It runs to the next such place or to the list's close,
//! so a list's ranges never nest and never cross its close. The layer's own
//! lists are one range each, from their start to their close.
//!
//! The text is the event's legacy form (metadata 0: a null-terminated
//! UTF-16 string), which every one of those tools reads and none needs
//! `WinPixEventRuntime.dll` for. Nothing is recorded without the switch.

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList;
use windows::core::Interface;

/// The event's data is a null-terminated UTF-16 string
/// (`WINPIX_EVENT_UNICODE_VERSION`).
const UNICODE: u32 = 0;

/// Whether lists take named ranges in this run: `LARP_GPU_MARKERS` set and
/// not 0, or PIX's capture library asked for (`LARP_PIX`), whose captures
/// are hard to read without them.
#[inline(always)]
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let marks = std::env::var("LARP_GPU_MARKERS").ok();
        let on = match marks.as_deref() {
            Some(value) => !value.is_empty() && value != "0",
            None => std::env::var_os("LARP_PIX").is_some(),
        };
        if on {
            tracing::info!("GPU markers (LARP_GPU_MARKERS): named ranges on the host's lists");
        }
        on
    })
}

/// `text` as the event's data: UTF-16, null-terminated.
fn wide(scope: Option<&str>, name: &str) -> Vec<u16> {
    let mut out: Vec<u16> = Vec::with_capacity(name.len() + scope.map_or(0, |s| s.len() + 3) + 1);
    if let Some(scope) = scope {
        out.extend(scope.encode_utf16());
        out.extend(" / ".encode_utf16());
    }
    out.extend(name.encode_utf16());
    out.push(0);
    out
}

/// Opens a range named `name` (under the title's phase `scope`, where one
/// is named) on `list`.
fn begin(list: &ID3D12GraphicsCommandList, scope: Option<&str>, name: &str) {
    let text = wide(scope, name);
    let bytes = (text.len() * 2) as u32;
    // SAFETY: an open list; the runtime copies the data before it returns.
    unsafe { list.BeginEvent(UNICODE, Some(text.as_ptr().cast()), bytes) };
}

/// The range open on a host list: the key of the mark that opened it (0:
/// none). Kept with the list's marks ([`crate::cardzones::OnList`]).
#[derive(Default)]
pub(crate) struct Open(AtomicU64);

impl Open {
    /// Whether the range open now is the one for `key`.
    #[inline(always)]
    pub(crate) fn is(&self, key: u64) -> bool {
        self.0.load(Ordering::Relaxed) == key
    }

    /// For a list taken into use again: what was open went with its last
    /// recording.
    pub(crate) fn reset(&self) {
        self.0.store(0, Ordering::Relaxed);
    }
}

/// At a mark of `list` for `key`: closes the range open there and opens
/// one for the mark.
pub(crate) fn mark(list: &ID3D12GraphicsCommandList, open: &Open, key: u64, scope: Option<&str>, name: &str) {
    if open.0.swap(key, Ordering::Relaxed) != 0 {
        // SAFETY: an open list with a range open on it.
        unsafe { list.EndEvent() };
    }
    begin(list, scope, name);
}

/// At the close of `list`: closes the range open there.
pub(crate) fn close(list: &ID3D12GraphicsCommandList, open: &Open) {
    if open.0.swap(0, Ordering::Relaxed) != 0 {
        // SAFETY: an open list with a range open on it.
        unsafe { list.EndEvent() };
    }
}

thread_local! {
    /// The layer's own lists with a range open on this thread, by pointer
    /// ([`layer`], [`layer_close`]).
    static LAYERS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// At the start of a list of the layer's own: one range for all of it.
pub(crate) fn layer(list: &ID3D12GraphicsCommandList, name: &str) {
    begin(list, None, name);
    LAYERS.with(|l| l.borrow_mut().push(list.as_raw() as usize));
}

/// Before a list of the layer's own is closed: closes the range [`layer`]
/// opened on it, if it did.
pub(crate) fn layer_close(list: &ID3D12GraphicsCommandList) {
    let at = list.as_raw() as usize;
    let had = LAYERS.with(|l| {
        let mut l = l.borrow_mut();
        l.iter().rposition(|&x| x == at).map(|i| l.swap_remove(i)).is_some()
    });
    if had {
        // SAFETY: an open list with the range `layer` opened on it.
        unsafe { list.EndEvent() };
    }
}

#[cfg(test)]
mod tests {
    use super::wide;

    #[test]
    fn text_is_null_terminated_utf16_under_its_phase() {
        let text = wide(Some("Shadows"), "draws");
        assert_eq!(text.last(), Some(&0));
        assert_eq!(String::from_utf16(&text[..text.len() - 1]).unwrap(), "Shadows / draws");
        assert_eq!(String::from_utf16(&wide(None, "present copy")[..12]).unwrap(), "present copy");
    }
}

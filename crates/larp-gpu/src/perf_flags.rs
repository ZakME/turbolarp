//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! Every optimization defaults to ON; set `<FLAG>=0` or `<FLAG>=off` to
//! disable it for A/B testing without rebuilding. Those read by
//! [`env_opt_in`] are not measured here yet and default to OFF (`<FLAG>=1`
//! or `on` turns them on).
//!
//! disable it for A/B testing without rebuilding. To measure one in a single
//! run, name it in `LARP_AB` (see `crate::ab`): it then flips on and off
//! while the title runs.

use std::sync::OnceLock;

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    if let Some(on) = crate::ab::pick(var) {
        return on;
    }
    *cell.get_or_init(|| {
        let on = std::env::var_os(var)
            .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"));
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

#[inline]
pub(crate) fn opt_skip_untouched_lists() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_SKIP_UNTOUCHED_LISTS",
        "skip submitting untouched title command lists",
    )
}

/// Fixed-function state the title sets again with the value the list
/// already has (topology, viewports, scissors, blend factor, stencil
/// reference, depth bounds) is not sent to the host list again. Off, every
/// set is sent, as before (the value kept is the same either way, so the
/// flag may flip while the title runs: `crate::ab`).
#[inline]
pub(crate) fn opt_state_dedup() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_STATE_DEDUP", "skip fixed-function state set to the value it has")
}

/// An optimization not yet measured on this tree: OFF unless `<FLAG>` is `1`
/// or `on`.
#[inline]
pub(crate) fn env_opt_in(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = std::env::var_os(var).is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("on"));
        tracing::info!(on, "perf: {label} ({var}, opt-in)");
        on
    })
}

#[inline]
pub(crate) fn fast_heap_tables() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_FAST_HEAP_TABLES", "fast heap table cache")
}

#[inline]
pub(crate) fn opt_copy_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_COPY_BATCH", "copy-upload batching & coalescing")
}

#[inline]
pub(crate) fn opt_view_mirror() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_VIEW_MIRROR", "descriptor view mirror fast path")
}

#[inline]
pub(crate) fn opt_list_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_LIST_REUSE", "command-list reset/recycle fast path")
}

#[inline]
pub(crate) fn opt_slot_blocks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_opt_in(&ON, "LARP_OPT_SLOT_BLOCKS", "blocks of dynamic descriptor slots per thread")
}

#[inline]
pub(crate) fn opt_release_held() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_RELEASE_HELD",
        "non-blocking release_held + bounded COM reaper",
    )
}

/// The mip handles' uploads into textures no drain has sent yet on the copy
/// queue (`crate::host` `mips_send`), not on the graphics queue.
#[inline]
pub(crate) fn mips_copy_queue() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_MIPS_COPY_QUEUE", "mip handles' uploads on the copy queue")
}

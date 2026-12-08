//! The title's `Sleep`, passed to the host with the call's place in the
//! title noted for the frame's waits (`larp_gpu::framewaits`): its
//! polls sleep where its render thread ends a frame and where one of its
//! pools has run out, and only the place tells those apart.
#![allow(non_snake_case)]

use crate::{HleModule, hle_export, runtime};

/// `Sleep(ms)`: the return address is the place, and it is on the stack
/// only here, before any frame of ours.
#[unsafe(naked)]
extern "system" fn Sleep(_ms: u32) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym sleep_from)
}

/// (local fps work) `LARP_SLEEP_SHORTEN=<place>=<ms>[,...]`: the title's
/// `Sleep` from these places (the return address's offset in the image, hex)
/// sleeps `ms` instead (0: gives up the rest of the time slice only). For
/// fixed throttles on the frame's path, such as the 1 ms sleep of the thread
/// that hands the recording threads their work (+0x3a1a214).
fn shortened(place: usize, ms: u32) -> u32 {
    static TABLE: std::sync::OnceLock<Vec<(usize, u32)>> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let Ok(text) = std::env::var("LARP_SLEEP_SHORTEN") else { return Vec::new() };
        let table: Vec<(usize, u32)> = text
            .split(',')
            .filter_map(|item| {
                let (at, to) = item.trim().split_once('=')?;
                let at = usize::from_str_radix(at.trim().trim_start_matches("0x"), 16).ok()?;
                Some((at, to.trim().parse().ok()?))
            })
            .collect();
        tracing::info!(?table, "title sleeps shortened (LARP_SLEEP_SHORTEN)");
        table
    });
    table.iter().find(|&&(at, _)| at == place).map_or(ms, |&(_, to)| to.min(ms))
}

/// `Sleep(ms)` called from `caller`.
extern "system" fn sleep_from(ms: u32, caller: usize) {
    // An offset past the image's end is a caller above the title, and
    // reads as one.
    let place = runtime::main_image().and_then(|base| caller.checked_sub(base)).unwrap_or(0);
    let ms = shortened(place, ms);
    // SAFETY: plain wait.
    larp_gpu::framewaits::title_sleep(place, ms, || unsafe { windows_sys::Win32::System::Threading::Sleep(ms) });
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "waits",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports: vec![hle_export!(Sleep)],
    }
}

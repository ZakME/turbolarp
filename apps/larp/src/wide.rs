//! A display wider than 16:9 (`LARP_DISPLAY_WIDE=WxH`): the retail Series X
//! image is patched in memory, before the title runs, so that the title
//! itself makes a `W`x1440 output (its camera, culling, motion vectors and
//! rays all for the wide picture): the SDR display mode's size, the
//! scanout pool for two buffers of it, the scene at the whole output and
//! Settings' preview viewport (`larp_hle::display::wide_patches`). Every
//! place is compared with the stock bytes first; if one differs, nothing
//! is written. Ported from VIctory-NVIDIA-RT (`native_1440p::prepare_sized`).

/// Patches the image at `base` for `size` (`larp_core::display::wide`).
/// True if all four places were patched. Call before the title runs.
pub fn prepare(blake3_hex: &str, base: usize, size: (u32, u32), series_s: bool) -> bool {
    use larp_hle::display::{RETAIL_BUILD, wide_patches};
    let (w, h) = size;
    let refuse = |why: &str| {
        tracing::warn!("display: LARP_DISPLAY_WIDE={w}x{h} not applied: {why}");
        println!("display        LARP_DISPLAY_WIDE={w}x{h} not applied: {why}");
        false
    };
    if series_s {
        return refuse("the wide output is only known for the Series X profile (--console series-x)");
    }
    if blake3_hex != RETAIL_BUILD {
        return refuse("the wide output is only known for the retail build 1.0.2.1");
    }
    let Some(patches) = wide_patches(w, h) else {
        return refuse("no scanout pool size for it");
    };
    // SAFETY: the mapped title image, at RVAs of this exact build (its hash).
    let differs = patches
        .iter()
        .find(|p| unsafe { std::slice::from_raw_parts((base + p.rva) as *const u8, p.stock.len()) } != p.stock);
    if let Some(p) = differs {
        return refuse(&format!("the {} at title+{:#x} is not the stock one", p.what, p.rva));
    }
    for p in &patches {
        // SAFETY: as above, each place compared; no title code runs yet.
        if let Err(e) = unsafe { larp_loader::patch(base + p.rva, &p.stock, &p.ours) } {
            // (only a protection change can fail here: the bytes were compared)
            tracing::warn!("display: the {} at title+{:#x} not patched: {e}", p.what, p.rva);
            println!("display        the {} at title+{:#x} not patched: {e} (the output is not wide)", p.what, p.rva);
            return false;
        }
        tracing::info!(rva = format_args!("{:#x}", p.rva), stock = ?p.stock, ours = ?p.ours, "display: {} patched for {w}x{h}", p.what);
    }
    let pool = u32::from_le_bytes(patches[1].ours[1..5].try_into().unwrap_or_default());
    println!(
        "display        {w}x{h} SDR (LARP_DISPLAY_WIDE): mode, scanout pool {pool:#x} ({} MiB), scene scale 1.0, Settings viewport patched",
        pool >> 20
    );
    match larp_core::display::ui_aspect() {
        Some(aspect) => match larp_core::display::ui_band(w, h) {
            Some((left, band)) => println!(
                "display        interface kept at {aspect:.3}:1 in the middle: {band} px from x {left} (LARP_UI_LETTERBOX; unset or 0 leaves it full width)"
            ),
            None => println!("display        interface over the whole width (no wider than LARP_UI_LETTERBOX's aspect)"),
        },
        None => println!("display        interface stretched over the whole width (LARP_UI_LETTERBOX=0)"),
    }
    true
}

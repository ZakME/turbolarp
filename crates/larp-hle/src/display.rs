//! Sizes the title's display memory takes at an output size of ours
//! (`larp_core::display`, `LARP_DISPLAY_WIDE`).

use larp_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};

/// The title's UI/scanout pool for an output of `width` x `height` with no
/// legacy 4K interface surfaces (the stock Series X layout, `mov ecx,
/// 0x04000000` at 3840x2160): two RGBA8 scanout buffers tiled as the
/// console tiles them (`SW_64KB_D_X`), each padded to 64 KiB, the pair
/// rounded up to 2 MiB. Exact, as the title asserts that no more than
/// 2 MiB of the pool is left unused. As VIctory-NVIDIA-RT's
/// `native_1440p::prepare_sized`. `None` for a size the tiling refuses or
/// a pool past 4 GiB.
pub fn scanout_pool_bytes(width: u32, height: u32) -> Option<u32> {
    let texture = Texture::new(&TextureDesc {
        dimension: Dimension::Tex2d,
        width,
        height,
        depth_or_array: 1,
        mips: 1,
        format: 28, // R8G8B8A8_UNORM
        samples: 1,
        swizzle: Swizzle::SW_64KB_D_X,
    })
    .ok()?;
    u32::try_from((texture.size.next_multiple_of(64 * 1024) * 2).next_multiple_of(2 << 20)).ok()
}

/// The retail Series X build (1.0.2.1) the wide output's patches are for.
pub const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
/// The Series X SDR display mode (3840x2160 at 60/1), the third of the
/// title's three: width, height, refresh numerator and denominator.
pub const SDR_MODE: usize = 0x0615_C100;
const STOCK_SDR_MODE: [u8; 16] = [0x00, 0x0f, 0, 0, 0x70, 0x08, 0, 0, 0x3c, 0, 0, 0, 0x01, 0, 0, 0];
/// The Series X UI/scanout pool's size: `mov ecx, 0x04000000`.
pub const SCANOUT_POOL: usize = 0x0247_AD4A;
const STOCK_SCANOUT_POOL: [u8; 5] = [0xb9, 0, 0, 0, 0x04];
/// The temporal scene scale's floor: `mov dword [rcx+0x90], 2/3`'s
/// immediate; the render scale is the larger of it and the scale asked
/// for (`vmaxss`), so at 1.0 the scene is the output's size.
pub const TEMPORAL_SCALE: usize = 0x028F_1E7E;
/// Settings' preview viewport size load, `vmovsd xmm1, [rip+disp]` of the
/// legacy UI size (3840x2160): aimed at the SDR mode instead.
pub const UI_VIEWPORT_LOAD: usize = 0x0580_48D4;
const STOCK_UI_VIEWPORT_LOAD: [u8; 8] = [0xc5, 0xfb, 0x10, 0x0d, 0x10, 0xf0, 0x13, 0x05];

/// One place patched: its RVA, the stock bytes checked first, and ours.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Patch {
    pub what: &'static str,
    pub rva: usize,
    pub stock: Vec<u8>,
    pub ours: Vec<u8>,
}

/// The four patches of the retail Series X image for a wide output of
/// `width` x `height` (`larp_core::display::parse_wide`'s sizes): the SDR
/// display mode's size, the scanout pool for two buffers of it, the scene
/// at the whole output, and Settings' preview viewport reading the mode.
/// VIctory-NVIDIA-RT's `native_1440p::prepare_sized` (its DLSS parts left
/// out). `None` if the pool cannot be sized.
pub fn wide_patches(width: u32, height: u32) -> Option<[Patch; 4]> {
    let mut mode = STOCK_SDR_MODE;
    mode[..4].copy_from_slice(&width.to_le_bytes());
    mode[4..8].copy_from_slice(&height.to_le_bytes());
    let pool = scanout_pool_bytes(width, height)?;
    let mut reserve = STOCK_SCANOUT_POOL;
    reserve[1..].copy_from_slice(&pool.to_le_bytes());
    let mut load = STOCK_UI_VIEWPORT_LOAD;
    let displacement = (SDR_MODE as i64 - (UI_VIEWPORT_LOAD as i64 + 8)) as i32;
    load[4..].copy_from_slice(&displacement.to_le_bytes());
    Some([
        Patch { what: "SDR display mode", rva: SDR_MODE, stock: STOCK_SDR_MODE.to_vec(), ours: mode.to_vec() },
        Patch { what: "scanout pool", rva: SCANOUT_POOL, stock: STOCK_SCANOUT_POOL.to_vec(), ours: reserve.to_vec() },
        Patch {
            what: "temporal scene scale",
            rva: TEMPORAL_SCALE,
            stock: (2.0f32 / 3.0).to_le_bytes().to_vec(),
            ours: 1.0f32.to_le_bytes().to_vec(),
        },
        Patch {
            what: "Settings viewport load",
            rva: UI_VIEWPORT_LOAD,
            stock: STOCK_UI_VIEWPORT_LOAD.to_vec(),
            ours: load.to_vec(),
        },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_patches_for_32_9() {
        let [mode, pool, scale, load] = wide_patches(5120, 1440).unwrap();
        assert_eq!(mode.ours, [0x00, 0x14, 0, 0, 0xa0, 0x05, 0, 0, 0x3c, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(pool.ours, [0xb9, 0, 0, 0xc0, 0x03]);
        assert_eq!(scale.stock, [0xab, 0xaa, 0x2a, 0x3f]);
        assert_eq!(scale.ours, 1.0f32.to_le_bytes());
        // The load's target is the SDR mode.
        let disp = i32::from_le_bytes(load.ours[4..].try_into().unwrap());
        assert_eq!((UI_VIEWPORT_LOAD + 8).wrapping_add_signed(disp as isize), SDR_MODE);
        assert_eq!(load.ours[..4], STOCK_UI_VIEWPORT_LOAD[..4]);
        // The stock load's target was the legacy size, elsewhere.
        let stock = i32::from_le_bytes(STOCK_UI_VIEWPORT_LOAD[4..].try_into().unwrap());
        assert_eq!((UI_VIEWPORT_LOAD + 8).wrapping_add_signed(stock as isize), 0x0A94_38EC);
        for p in [&mode, &pool, &scale, &load] {
            assert_eq!(p.stock.len(), p.ours.len(), "{}", p.what);
        }
    }

    /// The stock bytes are the retail image's own, with the image at
    /// `LARP_TEST_IMAGE` (the title's executable; never in the repository);
    /// without it, nothing is checked.
    #[test]
    fn stock_bytes_are_the_retail_image() {
        let Some(path) = std::env::var_os("LARP_TEST_IMAGE") else { return };
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(blake3::hash(&bytes).to_hex().as_str(), RETAIL_BUILD);
        let u16_at = |o: usize| u16::from_le_bytes(bytes[o..o + 2].try_into().unwrap()) as usize;
        let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        let pe = u32_at(0x3c);
        let sections = pe + 24 + u16_at(pe + 20);
        let offset = |rva: usize| {
            (0..u16_at(pe + 6))
                .map(|i| sections + 40 * i)
                .find(|&s| (u32_at(s + 12)..u32_at(s + 12) + u32_at(s + 16).max(u32_at(s + 8))).contains(&rva))
                .map(|s| rva - u32_at(s + 12) + u32_at(s + 20))
                .unwrap()
        };
        for p in wide_patches(5120, 1440).unwrap() {
            let at = offset(p.rva);
            assert_eq!(bytes[at..at + p.stock.len()], p.stock[..], "{}", p.what);
        }
    }

    #[test]
    fn scanout_pools() {
        // The stock Series X pool: two 3840x2160 buffers.
        assert_eq!(scanout_pool_bytes(3840, 2160), Some(0x0400_0000));
        // 32:9: 40 x 12 tiles of 64 KiB a buffer, 30 MiB each.
        assert_eq!(scanout_pool_bytes(5120, 1440), Some(0x03C0_0000));
        // 21:9 and 16:9 at 1440 lines.
        assert_eq!(scanout_pool_bytes(3440, 1440), Some(0x02A0_0000));
        assert_eq!(scanout_pool_bytes(2560, 1440), Some(0x01E0_0000));
        for w in (2560..=7680).step_by(8) {
            let pool = scanout_pool_bytes(w, 1440).unwrap();
            assert_eq!(pool % (2 << 20), 0);
            assert!(u64::from(pool) >= 2 * u64::from(w) * 1440 * 4, "{w}");
        }
    }
}

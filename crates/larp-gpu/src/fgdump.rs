//! `LARP_FG_DUMP=<folder>`: what frame generation is given, written out to
//! look at. A file named `now` in the folder starts a dump of the next
//! [`FRAMES`] title frames: for each, `fg-<n>.txt` (every number the
//! generator is told) and the textures it reads and writes as raw texels,
//! `fg-<n>-<name>-<width>x<height>-f<format>-p<row pitch>.raw` (rows at
//! the pitch): the title's frame, its depth and motion vectors, the colour
//! without the interface if there is one, and the first generated frame.
//! While a file named `params.txt` is in the folder, the generator is given
//! the motion vectors' scale and the jitter by its numbers, and the vectors
//! dilated ([`params`]).
//! The texels are read back on frame generation's own list and written
//! [`WAIT`] generations later, when that list has long run.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATES, ID3D12Device,
    ID3D12GraphicsCommandList, ID3D12Resource,
};

/// Title frames a dump holds.
const FRAMES: u32 = 4;
/// Generations between a read-back's recording and its writing.
const WAIT: u32 = 12;

pub(crate) fn folder() -> Option<&'static PathBuf> {
    static FOLDER: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOLDER
        .get_or_init(|| {
            let folder = std::env::var_os("LARP_FG_DUMP").map(PathBuf::from)?;
            let _ = std::fs::create_dir_all(&folder);
            tracing::info!(folder = %folder.display(), "frame generation: a file named now in the folder dumps its inputs (LARP_FG_DUMP)");
            Some(folder)
        })
        .as_ref()
}

struct Waiting {
    left: u32,
    name: String,
    buffer: ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Waiting {}

static LEFT: AtomicU32 = AtomicU32::new(0);
static NUMBER: AtomicU32 = AtomicU32::new(0);
static CALLS: AtomicU32 = AtomicU32::new(0);
static WAITING: Mutex<Vec<Waiting>> = Mutex::new(Vec::new());

static PARAMS: Mutex<Option<[f32; 7]>> = Mutex::new(None);

/// While a file named `params.txt` is in the folder, its numbers (four at
/// least): what the motion vectors' scale to pixels is multiplied by for
/// `DLSSG.MvecScaleX` and `Y`; what the jitter in pixels is multiplied by
/// for `DLSSG.JitterOffsetX` and `Y`; the radius the vectors are dilated by
/// (`crate::fgdilate`, 0: not); `DLSSG.MvecDilated`; `DLSSG.DepthInverted`
/// (below 0: the title's). To find by trial what NGX does with them.
pub(crate) fn params() -> Option<[f32; 7]> {
    *PARAMS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Once for each generation: writes the read-backs that have waited, and
/// says whether this generation is dumped (its number).
pub(crate) fn frame() -> Option<u32> {
    let folder = folder()?;
    {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        for w in waiting.iter_mut() {
            w.left = w.left.saturating_sub(1);
        }
        let mut i = 0;
        while i < waiting.len() {
            if waiting[i].left == 0 {
                let w = waiting.swap_remove(i);
                write(folder, &w);
            } else {
                i += 1;
            }
        }
    }
    if LEFT.load(Relaxed) == 0 {
        // (The file is looked for every 16th generation.)
        if CALLS.fetch_add(1, Relaxed) % 16 != 0 {
            return None;
        }
        let read = std::fs::read_to_string(folder.join("params.txt")).ok().and_then(|text| {
            let v: Vec<f32> = text.split_whitespace().filter_map(|w| w.parse().ok()).collect();
            let mut all = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0];
            (v.len() >= 4).then(|| {
                for (to, from) in all.iter_mut().zip(&v) {
                    *to = *from;
                }
                all
            })
        });
        *PARAMS.lock().unwrap_or_else(|e| e.into_inner()) = read;
        let now = folder.join("now");
        if !now.exists() {
            return None;
        }
        let _ = std::fs::remove_file(&now);
        LEFT.store(FRAMES, Relaxed);
    }
    LEFT.fetch_sub(1, Relaxed);
    Some(NUMBER.fetch_add(1, Relaxed))
}

/// The numbers of dumped generation `n`.
pub(crate) fn text(n: u32, text: &str) {
    if let Some(folder) = folder() {
        let _ = std::fs::write(folder.join(format!("fg-{n}.txt")), text);
    }
}

/// Records a read-back of `texture`, which rests in `state`, into `list`.
pub(crate) fn texture(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    n: u32,
    name: &str,
    texture: &ID3D12Resource,
    state: D3D12_RESOURCE_STATES,
) {
    let moved = state.0 & D3D12_RESOURCE_STATE_COPY_SOURCE.0 == 0;
    // SAFETY: an open list and a live texture in `state`, left in it.
    unsafe {
        if moved {
            list.ResourceBarrier(&[crate::host::transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        }
        let read = crate::capture::read_back(device, list, texture);
        if moved {
            list.ResourceBarrier(&[crate::host::transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state)]);
        }
        if let Some((buffer, footprint)) = read {
            let f = footprint.Footprint;
            WAITING.lock().unwrap_or_else(|e| e.into_inner()).push(Waiting {
                left: WAIT,
                name: format!("fg-{n}-{name}-{}x{}-f{}-p{}.raw", f.Width, f.Height, f.Format.0, f.RowPitch),
                buffer,
                footprint,
            });
        }
    }
}

fn write(folder: &std::path::Path, w: &Waiting) {
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy ran long ago; the mapping spans the whole buffer.
    unsafe {
        if w.buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let len = w.buffer.GetDesc().Width as usize;
        let bytes = std::slice::from_raw_parts(data.cast::<u8>(), len);
        let _ = std::fs::write(folder.join(&w.name), bytes);
        w.buffer.Unmap(0, None);
    }
}

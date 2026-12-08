//! Sampler pins (`LARP_SAMPLER_PINS`, on unless `0`):
//! one small compute pipeline for every static sampler state the title's
//! pipelines have used, made first, alone and in one order, right after
//! the host device, and kept for the whole run. The NVIDIA driver then
//! gives every such state the same place in every process, so a pipeline
//! made in one run is found in the driver's cache by the next.
//!
//! Why: with `VK_EXT_descriptor_heap` vkd3d-proton hands each static
//! sampler to the driver as an embedded sampler (`pEmbeddedSampler`,
//! `d3d12_root_signature_init_static_samplers`), and the driver keeps
//! embedded samplers in a table of its own, gives a state its place there
//! when the process first meets it, and compiles that place into the
//! pipeline and its cache key (11-30, cache-precomp2: none of 424 slow
//! compute pipelines with static samplers found in the cache another
//! process had filled, 46 of 49 without them found). The places followed
//! the order 30 pipeline workers happened to first meet the states in,
//! which the layer's own pipelines and a rebuild's timing shift, so a run
//! after a rebuild (and some others) compiled most of the 2,700 compute
//! pipelines of the warm again, 1-3 s each: 6 to 8 minutes of "being made"
//! with every blob on disk and no shader translated, the driver's cache
//! file growing by hundreds of MB each time. The pipelines' own blobs did
//! not help: their `VkPipelineCache` data is keyed with the places of the
//! run that wrote them (a fast run still had 1,183 of 2,688 compute
//! pipelines miss their blob's data, and found them in the driver's cache
//! only because an earlier run had met the states in the same order).
//!
//! - The states are kept in `sampler-states.bin` beside the pipelines'
//!   lists, 40 bytes each ([`State`]), in the order first seen, and only
//!   ever appended to: a state seen for the first time takes the next place
//!   after every state already there, and those keep theirs.
//! - Every host pipeline's static samplers are noted ([`note`]) as it is
//!   described, including those passed over for their blob, so the first
//!   run with this has the whole list's states by the end of its warm.
//! - The pins are made in [`make`], before any pipeline of the title's or
//!   the layer's, and kept: a place the driver frees with the last pipeline
//!   using its state would be given again in another order.
//!
//! The first run after the file is first written compiles once more (the
//! places are new); every run after it finds them, whatever order the
//! workers meet the states in and whatever the build.

use std::collections::HashSet;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::*;

/// The file of states, beside the pipelines' lists (`super::blobs::dir`).
const FILE: &str = "sampler-states.bin";

/// What tells two static samplers apart for vkd3d-proton and the driver (not
/// the register, the space or the visibility): filter, address U/V/W, mip LOD
/// bias (bits), max anisotropy, comparison, border colour, min and max LOD
/// (bits).
pub(crate) type State = [u32; 10];

const STATE_BYTES: usize = 40;

/// `LARP_SAMPLER_PINS` (on unless `0`). On Windows too: NVIDIA's D3D12
/// driver also gives each static sampler state a place by the order the
/// process first meets it and compiles the place into a pipeline and its
/// cached blob, and it takes the blob in a later run whatever the places are
/// then. A pipeline created from its blob then sampled through other
/// samplers on the starts whose workers met the states in another order
/// (measured: a shadow lookup's `SampleCmp` gave the texel's depth instead of
/// the comparison, so shaded glass was lit by the sun; also stretched and
/// tiled ground textures, blocky shadows at the start, dark skin).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_SAMPLER_PINS").is_none_or(|v| v != "0"))
}

/// The states pinned at this start ([`make`]).
static PINNED: OnceLock<HashSet<State>> = OnceLock::new();

/// Whether every one of `samplers` has a pin made at this start: only then
/// does the driver give its state the place the next start gives it too,
/// and only then is the pipeline's blob used and kept
/// (`super::blobs::unpinned_now`).
pub(crate) fn all_pinned(samplers: &[D3D12_STATIC_SAMPLER_DESC]) -> bool {
    if samplers.is_empty() || !on() {
        return true;
    }
    PINNED.get().is_some_and(|p| samplers.iter().all(|d| p.contains(&state_of(d))))
}

/// A static sampler's state.
pub(crate) fn state_of(d: &D3D12_STATIC_SAMPLER_DESC) -> State {
    [
        d.Filter.0 as u32,
        d.AddressU.0 as u32,
        d.AddressV.0 as u32,
        d.AddressW.0 as u32,
        d.MipLODBias.to_bits(),
        d.MaxAnisotropy,
        d.ComparisonFunc.0 as u32,
        d.BorderColor.0 as u32,
        d.MinLOD.to_bits(),
        d.MaxLOD.to_bits(),
    ]
}

/// The states known (on disk, or noted since) and the file new ones are
/// appended to.
struct Known {
    seen: HashSet<State>,
    file: Option<std::fs::File>,
}

static KNOWN: Mutex<Option<Known>> = Mutex::new(None);

/// The pins, kept for the whole run.
static PINS: Mutex<Vec<(ID3D12RootSignature, ID3D12PipelineState)>> = Mutex::new(Vec::new());

fn path() -> Option<PathBuf> {
    super::blobs::dir().map(|d| d.join(FILE))
}

/// The states in `bytes`, in order, once each (a torn last one left out).
pub(crate) fn parse(bytes: &[u8]) -> Vec<State> {
    let mut seen = HashSet::new();
    bytes
        .chunks_exact(STATE_BYTES)
        .map(|c| std::array::from_fn(|i| u32::from_le_bytes(c[i * 4..i * 4 + 4].try_into().unwrap_or_default())))
        .filter(|s: &State| seen.insert(*s))
        .collect()
}

pub(crate) fn encode(s: &State) -> [u8; STATE_BYTES] {
    let mut out = [0; STATE_BYTES];
    for (i, v) in s.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

/// Notes the states of a host pipeline's static samplers: one not known
/// yet is appended to the file, for the pins of the next run.
pub(crate) fn note(samplers: &[D3D12_STATIC_SAMPLER_DESC]) {
    if samplers.is_empty() || !on() {
        return;
    }
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    let Some(known) = known.as_mut() else { return };
    for d in samplers {
        let s = state_of(d);
        if !known.seen.insert(s) {
            continue;
        }
        if let Some(file) = known.file.as_mut()
            && let Err(e) = file.write_all(&encode(&s))
        {
            tracing::warn!(error = %e, "sampler pins: a new static sampler state is not written, the next run has no pin for it");
            known.file = None;
        }
    }
}

/// Whether a filter compares (its reduction type: `D3D12_DECODE_FILTER_REDUCTION`).
fn compares(filter: u32) -> bool {
    (filter >> 7) & 3 == 1
}

fn source(comparison: bool) -> String {
    let (decl, read) = if comparison {
        ("Texture2D<float> t : register(t0);\nSamplerComparisonState s : register(s0);", "t.SampleCmpLevelZero(s, uv, 0.5).xxxx")
    } else {
        ("Texture2D<float4> t : register(t0);\nSamplerState s : register(s0);", "t.SampleLevel(s, uv, 0.0)")
    };
    format!(
        "RWStructuredBuffer<float4> o : register(u0);\n\
         {decl}\n\
         [numthreads(1, 1, 1)]\n\
         void main(uint3 i : SV_DispatchThreadID) {{\n\
             float2 uv = float2(i.xy) * 0.5;\n\
             o[i.x] = {read};\n\
         }}\n"
    )
}

/// Right after the host device is made, before any other pipeline: makes
/// a pin for every state in the file, in its order, keeps them, and from
/// then on notes new states ([`note`]).
pub(crate) fn make(device: &ID3D12Device) {
    if !on() {
        return;
    }
    let Some(path) = path() else { return };
    let states = std::fs::read(&path).map(|b| parse(&b)).unwrap_or_default();
    let began = Instant::now();
    let (mut made, mut longest) = (0usize, 0f64);
    let mut pinned: HashSet<State> = HashSet::new();
    if !states.is_empty() {
        use windows::core::s;
        let plain = crate::host::compile(&source(false), s!("main"), s!("cs_5_1"));
        let comparing = crate::host::compile(&source(true), s!("main"), s!("cs_5_1"));
        let mut pins = PINS.lock().unwrap_or_else(|e| e.into_inner());
        for s in &states {
            let code = match if compares(s[0]) { &comparing } else { &plain } {
                Ok(code) => code,
                Err(e) => {
                    tracing::warn!(error = %e, "sampler pins: the pin shader did not compile, no pins");
                    break;
                }
            };
            let one = Instant::now();
            match pin(device, s, code) {
                Ok(p) => {
                    pins.push(p);
                    pinned.insert(*s);
                    made += 1;
                }
                Err(e) => tracing::warn!(error = %e, state = ?s, "sampler pins: a pin was not made"),
            }
            longest = longest.max(one.elapsed().as_secs_f64() * 1e3);
        }
    }
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .inspect_err(|e| tracing::warn!(error = %e, path = %path.display(), "sampler pins: the states file is not open for new states"))
        .ok();
    // A torn last state (a run killed mid-write) is cut off, so that what is
    // appended stays aligned.
    if let Some(f) = &file
        && let Ok(len) = f.metadata().map(|m| m.len())
        && len % STATE_BYTES as u64 != 0
    {
        let _ = f.set_len(len - len % STATE_BYTES as u64);
    }
    let _ = PINNED.set(pinned);
    *KNOWN.lock().unwrap_or_else(|e| e.into_inner()) = Some(Known { seen: states.iter().copied().collect(), file });
    tracing::info!(
        states = states.len(),
        made,
        ms = began.elapsed().as_millis() as u64,
        longest_ms = format_args!("{longest:.1}"),
        "sampler pins: made before any other pipeline, in the file's order, so the driver gives every static sampler state the place it had in earlier runs"
    );
}

/// The pin of state `s`: a compute pipeline whose one static sampler has it.
fn pin(device: &ID3D12Device, s: &State, code: &[u8]) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
    let f = |bits: u32| f32::from_bits(bits);
    let sampler = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(s[0] as i32),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(s[1] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(s[2] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(s[3] as i32),
        MipLODBias: f(s[4]),
        MaxAnisotropy: s[5],
        ComparisonFunc: D3D12_COMPARISON_FUNC(s[6] as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(s[7] as i32),
        MinLOD: f(s[8]),
        MaxLOD: f(s[9]),
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let range = |kind, at| D3D12_DESCRIPTOR_RANGE1 {
        RangeType: kind,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
        OffsetInDescriptorsFromTableStart: at,
    };
    let ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0), range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1)];
    let params = [D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                NumDescriptorRanges: ranges.len() as u32,
                pDescriptorRanges: ranges.as_ptr(),
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }];
    let (root, _) = super::host::root_signature(device, &params, std::slice::from_ref(&sampler), true)?;
    // SAFETY: the description points at the live code and root signature
    // through the call.
    let pso = unsafe {
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        })
    }?;
    Ok((root, pso))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn states_round_trip_in_order_once_each() {
        let a: State = [0x55, 1, 1, 1, 0, 16, 0, 0, 0, f32::MAX.to_bits()];
        let b: State = [0x95, 3, 3, 3, 0, 1, 2, 1, 0, 0];
        let mut bytes = [encode(&a), encode(&b), encode(&a)].concat();
        bytes.extend([1, 2, 3]); // a torn last state
        assert_eq!(parse(&bytes), vec![a, b]);
    }

    #[test]
    fn comparison_filters() {
        assert!(compares(D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR.0 as u32));
        assert!(compares(D3D12_FILTER_COMPARISON_ANISOTROPIC.0 as u32));
        assert!(!compares(D3D12_FILTER_MIN_MAG_MIP_LINEAR.0 as u32));
        assert!(!compares(D3D12_FILTER_MINIMUM_MIN_MAG_MIP_LINEAR.0 as u32));
    }
}

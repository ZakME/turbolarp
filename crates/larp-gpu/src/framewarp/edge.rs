//! The edge a warp has to make up. When a picture is turned, the strip
//! that comes into view at the screen's edge was never drawn, and NVIDIA's
//! runtime leaves the picture as it was drawn there: the unturned frame
//! shows in the strip, beside the turned one (a second stop sign, a second
//! pair of legs where the player stood). Here that strip is filled with
//! what is drawn further in, smeared along the way the picture moved.
//!
//! Which pixels are made up is worked out from the cameras the warp ran
//! with, as chasmlol's ReShade add-on does for its edge blur
//! (github.com/chasmlol/reflex2-framewarp-reshade, MIT): a pixel is made up
//! where the place it came from lies outside the drawn picture. Only those
//! pixels are written, from the picture that was warped (read where the
//! pixels further in came from), so the warped picture itself is never
//! read: one pass, in place.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

const SOURCE: &str = r"
Texture2D<float4> drawn : register(t0);
RWTexture2D<float4> warped : register(u0);
cbuffer C : register(b0) { row_major float4x4 to_drawn; float2 size; float far_z; float strength; };
// Where the picture's pixel at `at` came from in the drawn picture (pixels).
float2 came_of(float2 at) {
    float2 ndc = float2(at.x / size.x * 2.0 - 1.0, 1.0 - at.y / size.y * 2.0);
    float4 from = mul(float4(ndc, far_z, 1.0), to_drawn);
    float2 c = from.w > 1e-6 ? from.xy / from.w : ndc * 4.0;
    return float2((c.x + 1.0) * 0.5 * size.x, (1.0 - c.y) * 0.5 * size.y);
}
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(size))) return;
    float2 at = float2(id.xy) + 0.5;
    float2 came = came_of(at);
    float2 moved = came - at;
    float shift = length(moved);
    // How far outside the drawn picture this pixel came from.
    float over = max(max(-came.x, came.x - size.x), max(-came.y, came.y - size.y));
    if (over <= 0.0 || shift < 0.5) return;
    float2 inward = -moved / shift;
    float reach = min(over * (0.5 + strength) + 2.0, 240.0);
    float noise = frac(52.9829189 * frac(dot(at, float2(0.06711056, 0.00583715))));
    float3 sum = 0.0;
    float weight = 0.0;
    for (int i = 0; i < 16; i++) {
        float2 p = at + inward * (over + reach * (i + noise) / 16.0);
        int2 q = clamp(int2(came_of(p)), int2(0, 0), int2(size) - 1);
        float w = 1.0 - 0.04 * i;
        sum += drawn[q].rgb * w;
        weight += w;
    }
    warped[id.xy] = float4(sum / weight, 1.0);
}
";

struct Shared {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
}
/// Tables of views in the heap, used in turn: a list sent some frames ago
/// may still read its own.
const TABLES: u32 = 16;
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

fn shared(device: &ID3D12Device) -> Result<&'static Shared, String> {
    static SHARED: OnceLock<Result<Shared, String>> = OnceLock::new();
    SHARED.get_or_init(|| make(device)).as_ref().map_err(Clone::clone)
}

fn make(device: &ID3D12Device) -> Result<Shared, String> {
    let range = |kind, at| D3D12_DESCRIPTOR_RANGE {
        RangeType: kind,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: at,
    };
    let ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0), range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1)];
    let params = [
        crate::host::root_param_constants(0, 20),
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: ranges.len() as u32,
                    pDescriptorRanges: ranges.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        NumStaticSamplers: 0,
        pStaticSamplers: std::ptr::null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    // SAFETY: the description points at the live parameters and ranges; the
    // blob's bytes are used before it is dropped; plain creations and queries.
    unsafe {
        let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
            .map_err(|e| format!("its root signature ({e})"))?;
        let blob = blob.ok_or("its root signature (no blob)")?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        let root: ID3D12RootSignature =
            device.CreateRootSignature(0, bytes).map_err(|e| format!("its root signature ({e})"))?;
        let views: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: 2 * TABLES,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .map_err(|e| format!("its heap ({e})"))?;
        let code = crate::host::compile(SOURCE, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .map_err(|e| format!("it did not compile ({e})"))?;
        let pipeline: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
            .map_err(|e| format!("its pipeline ({e})"))?;
        Ok(Shared {
            cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
            gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
            step: device.GetDescriptorHandleIncrementSize(kind),
            views,
            root,
            pipeline,
            next: AtomicU32::new(0),
        })
    }
}

#[repr(C)]
struct Constants {
    to_drawn: [f32; 16],
    size: [f32; 2],
    far_z: f32,
    strength: f32,
}

/// Records the fill of the made-up edge of `warped` (in the state a shader
/// writes it in, and left so) into `list`: `drawn` is the picture that was
/// warped (readable by a shader), `to_drawn` takes the warped picture's
/// clip space to the drawn one's (the warp's own, [`super::aim::Cameras`]'
/// buffer). The list's descriptor heaps and compute root signature are
/// ours after it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    drawn: &ID3D12Resource,
    warped: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    to_drawn: &[f32],
    depth_inverted: bool,
    strength: f32,
) -> Result<(), String> {
    let shared = shared(device)?;
    let mut constants = Constants {
        to_drawn: [0.0; 16],
        size: [size[0] as f32, size[1] as f32],
        // (A point far away: the turn moves it as it moves the picture.)
        far_z: if depth_inverted { 0.0 } else { 1.0 },
        strength,
    };
    constants.to_drawn.copy_from_slice(&to_drawn[..16]);
    // SAFETY: live textures; plain creations; an open list; our heap, root
    // signature and pipeline live for the run.
    unsafe {
        let table = shared.next.fetch_add(1, Relaxed) % TABLES * 2;
        let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: shared.cpu + ((table + i) * shared.step) as usize };
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: drawn.GetDesc().Format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        };
        device.CreateShaderResourceView(drawn, Some(&srv), at(0));
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        device.CreateUnorderedAccessView(warped, None::<&ID3D12Resource>, Some(&uav), at(1));
        // (Behind the warp's own writes of the picture.)
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
            },
        }]);
        list.SetDescriptorHeaps(&[Some(shared.views.clone())]);
        list.SetComputeRootSignature(&shared.root);
        list.SetPipelineState(&shared.pipeline);
        list.SetComputeRoot32BitConstants(0, 20, std::ptr::from_ref(&constants).cast(), 0);
        list.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: shared.gpu + u64::from(table * shared.step) });
        list.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
    }
    Ok(())
}

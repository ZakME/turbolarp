//! The motion vectors frame generation is given, dilated: each pixel takes
//! the vector of the nearest thing within `radius` pixels of it (by the
//! depth the vectors were made with). The title's vectors are one sample a
//! pixel: a thin thing (an aerial, a wire, the edge of a car) is a pixel
//! wide in them and two or three in the picture, whose soft edge pixels
//! then carry the ground's vector and are moved with the ground in the
//! generated frame, a copy of the edge on each side of it.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::host::transition;

const SOURCE: &str = r"
Texture2D<float> depth : register(t0);
Texture2D<float2> vectors : register(t1);
RWTexture2D<float2> dilated : register(u0);
cbuffer C : register(b0) { uint2 size; int radius; uint inverted; };
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= size)) return;
    int2 best = int2(id.xy);
    float nearest = depth[id.xy];
    for (int y = -radius; y <= radius; y++) {
        for (int x = -radius; x <= radius; x++) {
            int2 p = clamp(int2(id.xy) + int2(x, y), int2(0, 0), int2(size) - 1);
            float d = depth[p];
            if (inverted != 0 ? d > nearest : d < nearest) { nearest = d; best = p; }
        }
    }
    dilated[id.xy] = vectors[best];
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
const TABLES: u32 = 8;
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

struct Output(u64, u32, ID3D12Resource);
// SAFETY: as above.
unsafe impl Send for Output {}

/// The dilated vectors, at rest readable by shaders; made again when the
/// vectors' size changes.
static OUTPUT: Mutex<Option<Output>> = Mutex::new(None);

fn shared(device: &ID3D12Device) -> Result<&'static Shared, String> {
    static SHARED: OnceLock<Result<Shared, String>> = OnceLock::new();
    SHARED.get_or_init(|| make(device)).as_ref().map_err(Clone::clone)
}

fn make(device: &ID3D12Device) -> Result<Shared, String> {
    let range = |kind, count, at| D3D12_DESCRIPTOR_RANGE {
        RangeType: kind,
        NumDescriptors: count,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: at,
    };
    let ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0), range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 2)];
    let params = [
        crate::host::root_param_constants(0, 4),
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
                NumDescriptors: 3 * TABLES,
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

/// The format a shader reads `format` in.
fn read_as(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match format {
        DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_D24_UNORM_S8_UINT => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_D16_UNORM => DXGI_FORMAT_R16_UNORM,
        DXGI_FORMAT_R16G16_TYPELESS => DXGI_FORMAT_R16G16_FLOAT,
        DXGI_FORMAT_R32G32_TYPELESS => DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        other => other,
    }
}

/// Records the dilation of `vectors` by `depth` (both readable by shaders,
/// and left so) into `list`: the dilated vectors, readable by shaders, for
/// the caller to keep until the list has run. `size` is the part of the
/// vectors in use. The list's descriptor heaps and compute root signature
/// are ours after it.
pub(crate) fn record(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    vectors: &ID3D12Resource,
    size: [u32; 2],
    radius: u32,
    inverted: bool,
) -> Result<ID3D12Resource, String> {
    let shared = shared(device)?;
    // SAFETY: live textures; plain queries and creations; an open list; our
    // heap, root signature and pipeline live for the run.
    unsafe {
        let (d, v) = (depth.GetDesc(), vectors.GetDesc());
        let output = {
            let mut held = OUTPUT.lock().unwrap_or_else(|e| e.into_inner());
            match held.as_ref() {
                Some(Output(w, h, texture)) if (*w, *h) == (v.Width, v.Height) => texture.clone(),
                _ => {
                    let desc = D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: v.Width,
                        Height: v.Height,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_R16G16_FLOAT,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        ..Default::default()
                    };
                    let mut made: Option<ID3D12Resource> = None;
                    device
                        .CreateCommittedResource(
                            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            None,
                            &mut made,
                        )
                        .map_err(|e| format!("its texture ({e})"))?;
                    let made = made.ok_or("its texture (none)")?;
                    if let Some(Output(_, _, old)) = held.replace(Output(v.Width, v.Height, made.clone())) {
                        crate::host::retire(Retired(old));
                    }
                    made
                }
            }
        };
        let table = shared.next.fetch_add(1, Relaxed) % TABLES * 3;
        let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: shared.cpu + ((table + i) * shared.step) as usize };
        let srv = |texture: &ID3D12Resource, format: DXGI_FORMAT, i: u32| {
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: read_as(format),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            };
            device.CreateShaderResourceView(texture, Some(&desc), at(i));
        };
        srv(depth, d.Format, 0);
        srv(vectors, v.Format, 1);
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R16G16_FLOAT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        device.CreateUnorderedAccessView(&output, None::<&ID3D12Resource>, Some(&uav), at(2));
        let constants = [size[0], size[1], radius.min(4), u32::from(inverted)];
        list.ResourceBarrier(&[transition(
            &output,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
        list.SetDescriptorHeaps(&[Some(shared.views.clone())]);
        list.SetComputeRootSignature(&shared.root);
        list.SetPipelineState(&shared.pipeline);
        list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
        list.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: shared.gpu + u64::from(table * shared.step) });
        list.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        list.ResourceBarrier(&[transition(
            &output,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )]);
        Ok(output)
    }
}

struct Retired(#[allow(dead_code)] ID3D12Resource);
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Retired {}

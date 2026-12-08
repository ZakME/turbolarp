//! (local fps work) `LARP_DRIVER_BG=ecores`: the card driver's background
//! compile threads ("D3D Background Thread N": NVIDIA's shader compiler, at
//! idle priority, four of them at full load for a minute or more after a
//! start while it optimises shaders) are bound to the host's slower cores
//! (the lowest efficiency class), so they do not take hardware threads of
//! the faster cores from the title's threads, which the layer binds there
//! (`larp_hle` placement). Idle priority does not keep them off: a busy
//! sibling hardware thread slows the title's thread on the same core all
//! the same. A thread of ours looks for new ones every two seconds.
//! A host whose cores are all of one class binds nothing.

#[cfg(windows)]
#[link(name = "kernel32", kind = "raw-dylib")]
unsafe extern "system" {
    fn GetSystemCpuSetInformation(info: *mut u8, len: u32, ret: *mut u32, process: *mut core::ffi::c_void, flags: u32) -> i32;
    fn GetThreadDescription(thread: *mut core::ffi::c_void, desc: *mut *mut u16) -> i32;
    fn LocalFree(mem: *mut core::ffi::c_void) -> *mut core::ffi::c_void;
}

/// The logical processors of the lowest efficiency class, as a mask (group
/// 0), when the host has more than one class.
#[cfg(windows)]
fn slow_mask() -> Option<usize> {
    let mut len = 0u32;
    // SAFETY: asks the size only.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut len, std::ptr::null_mut(), 0) };
    if len == 0 {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    // SAFETY: `buf` holds `len` bytes.
    if unsafe { GetSystemCpuSetInformation(buf.as_mut_ptr(), len, &mut len, std::ptr::null_mut(), 0) } == 0 {
        return None;
    }
    // SYSTEM_CPU_SET_INFORMATION: Size (0), Type (4), Id (8), Group (12),
    // LogicalProcessorIndex (14), CoreIndex (15), LastLevelCacheIndex (16),
    // NumaNodeIndex (17), EfficiencyClass (18).
    let mut sets = Vec::new();
    let mut off = 0usize;
    while off + 19 <= len as usize {
        let size = u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]) as usize;
        if size == 0 {
            break;
        }
        let group = u16::from_le_bytes([buf[off + 12], buf[off + 13]]);
        if group == 0 {
            sets.push((buf[off + 14], buf[off + 18]));
        }
        off += size;
    }
    let lowest = sets.iter().map(|s| s.1).min()?;
    let highest = sets.iter().map(|s| s.1).max()?;
    if lowest == highest {
        return None;
    }
    let mask = sets.iter().filter(|s| s.1 == lowest && s.0 < 64).fold(0usize, |m, s| m | (1 << s.0));
    (mask != 0).then_some(mask)
}

/// Binds the driver's background threads not seen before to `mask`.
#[cfg(windows)]
fn bind_new(mask: usize, seen: &mut std::collections::HashSet<u32>) {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcessId, OpenThread, SetThreadAffinityMask};
    // SAFETY: a plain query.
    let process = unsafe { GetCurrentProcessId() };
    // SAFETY: a snapshot of every thread, walked with a sized entry.
    let ids: Vec<u32> = unsafe {
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snapshot == INVALID_HANDLE_VALUE {
            return;
        }
        let mut entry = THREADENTRY32 { dwSize: size_of::<THREADENTRY32>() as u32, ..std::mem::zeroed() };
        let mut ids = Vec::new();
        let mut more = Thread32First(snapshot, &mut entry) != 0;
        while more {
            if entry.th32OwnerProcessID == process {
                ids.push(entry.th32ThreadID);
            }
            more = Thread32Next(snapshot, &mut entry) != 0;
        }
        CloseHandle(snapshot);
        ids
    };
    for id in ids {
        if seen.contains(&id) {
            continue;
        }
        // THREAD_SET_INFORMATION | THREAD_QUERY_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION.
        // SAFETY: a thread of this process; the handle is closed below.
        let thread = unsafe { OpenThread(0x0020 | 0x0040 | 0x0800, 0, id) };
        if thread.is_null() {
            continue;
        }
        let mut desc: *mut u16 = std::ptr::null_mut();
        // SAFETY: our handle; the description is freed with LocalFree.
        let name = unsafe {
            if GetThreadDescription(thread, &mut desc) >= 0 && !desc.is_null() {
                let mut n = 0;
                while *desc.add(n) != 0 && n < 256 {
                    n += 1;
                }
                let s = String::from_utf16_lossy(std::slice::from_raw_parts(desc, n));
                LocalFree(desc.cast());
                s
            } else {
                String::new()
            }
        };
        // A thread with no name yet may get one later: looked at again.
        if !name.is_empty() {
            seen.insert(id);
        }
        if name.starts_with("D3D Background Thread") {
            // SAFETY: our handle, a mask inside the process's.
            let was = unsafe { SetThreadAffinityMask(thread, mask) };
            tracing::info!(
                thread = id,
                name = %name,
                mask = format_args!("{mask:#x}"),
                ok = was != 0,
                "driver background thread bound to the slower cores (LARP_DRIVER_BG=ecores)"
            );
        }
        // SAFETY: ours.
        unsafe { CloseHandle(thread) };
    }
}

/// Starts the watching thread when `LARP_DRIVER_BG=ecores`.
#[cfg(windows)]
pub fn start() {
    if std::env::var("LARP_DRIVER_BG").map_or(true, |v| v.trim() != "ecores") {
        return;
    }
    let Some(mask) = slow_mask() else {
        tracing::info!("LARP_DRIVER_BG=ecores: the host's cores are all of one class; nothing bound");
        return;
    };
    tracing::info!(mask = format_args!("{mask:#x}"), "LARP_DRIVER_BG=ecores: driver background threads go to these processors");
    let _ = std::thread::Builder::new().name("larp-driver-bg".into()).spawn(move || {
        let mut seen = std::collections::HashSet::new();
        loop {
            bind_new(mask, &mut seen);
            std::thread::sleep(std::time::Duration::from_secs(2));
        }
    });
}

// scratch (xl-opt): translate every container of a created-shaders.bin on N threads,
// write <id>.dxil into OUT; ids given after OUT restrict the set.
use std::sync::atomic::{AtomicUsize, Ordering};
fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap();
    let out = std::path::PathBuf::from(args.next().unwrap());
    let only: Vec<String> = args.collect();
    if let Some(w) = std::env::var("XLATE_WAVE")
        .ok()
        .and_then(|s| s.parse().ok())
    {
        larp_shader::emit::set_host_max_wave(w);
    }
    let threads: usize = std::env::var("XLATE_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let bytes = std::fs::read(&path).unwrap();
    let mut at = 8;
    let mut all = Vec::new();
    while at + 4 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        if at + 4 + len > bytes.len() {
            break;
        }
        all.push(&bytes[at + 4..at + 4 + len]);
        at += 4 + len;
    }
    std::fs::create_dir_all(&out).unwrap();
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(c) = all.get(i) else { break };
                let id = blake3::hash(c).to_hex()[..16].to_owned();
                if !only.is_empty() && !only.contains(&id) { continue; }
                match std::panic::catch_unwind(|| larp_shader::emit::translate(c)) {
                    Ok(Ok(sh)) => {
                        std::fs::write(out.join(format!("{id}.dxil")), &sh.dxil).unwrap();
                        let h = &sh;
                        let tab = |s: &u8| *s == larp_shader::emit::SLOT_TABLES;
                        let cost = h.user_data_dwords() as usize + 2 * h.root_cbvs.len()
                            + h.root_srvs.iter().map(|s| if tab(s) { 1 } else { 2 }).sum::<usize>()
                            + 2 * h.root_uavs.len();
                        println!("{id} ok {:?} cost={cost} ud={} cbv={} srv={} uav={} creads={} tcbv={} rootcost={}", sh.stage, h.user_data_dwords(), h.root_cbvs.len(), h.root_srvs.len(), h.root_uavs.len(), h.constant_reads.len(), h.table_cbvs.len(), h.root_cost());
                    }
                    Ok(Err(e)) => println!("{id} err {e:?}"),
                    Err(_) => println!("{id} panic"),
                }
            });
        }
    });
}

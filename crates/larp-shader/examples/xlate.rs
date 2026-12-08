//! Translates a sample of the containers of a `created-shaders.bin`
//! (`VICPSHD1`, then each container behind its u32 length) and prints, per
//! container, its hash, the time taken and a hash of the result.
//!
//! `xlate FILE [COUNT] [STRIDE] [SKIP]`; `XLATE_WAVE=32` translates for a
//! 32-lane host (as on NVIDIA), `XLATE_THREADS=N` translates on N threads at
//! once, `XLATE_ONLY=h1,h2` takes only the containers with those hashes.
//! Builds with `cargo build --release -p larp-shader --example xlate`.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("created-shaders.bin");
    let count: usize = args.next().map_or(300, |s| s.parse().unwrap());
    let stride: usize = args.next().map_or(1, |s| s.parse().unwrap());
    let skip: usize = args.next().map_or(0, |s| s.parse().unwrap());
    if let Some(w) = std::env::var("XLATE_WAVE").ok().and_then(|s| s.parse().ok()) {
        larp_shader::emit::set_host_max_wave(w);
    }
    let threads: usize = std::env::var("XLATE_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let bytes = std::fs::read(&path).unwrap();
    assert!(bytes.starts_with(b"VICPSHD1"));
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
    eprintln!("{} containers", all.len());
    // `XLATE_ONLY=hash,hash`: only the containers with these hashes.
    let only: Vec<String> = std::env::var("XLATE_ONLY").map(|s| s.split(',').map(str::to_owned).collect()).unwrap_or_default();
    let picked: Vec<&[u8]> = all
        .iter()
        .filter(|c| only.is_empty() || only.contains(&blake3::hash(c).to_hex()[..16].to_owned()))
        .skip(skip)
        .step_by(stride.max(1))
        .take(count)
        .copied()
        .collect();
    let next = AtomicUsize::new(0);
    let lines = Mutex::new(Vec::new());
    let wall = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(c) = picked.get(i) else { break };
                let id = blake3::hash(c).to_hex()[..16].to_owned();
                let t = Instant::now();
                let r = larp_shader::emit::translate(c);
                let ms = t.elapsed().as_secs_f64() * 1e3;
                let out = match &r {
                    Ok(s) => blake3::hash(format!("{s:?}").as_bytes()).to_hex()[..16].to_owned(),
                    Err(e) => format!("err:{}", &blake3::hash(format!("{e:?}").as_bytes()).to_hex()[..12]),
                };
                lines.lock().unwrap().push((id, ms, out));
            });
        }
    });
    let wall = wall.elapsed().as_secs_f64();
    let lines = lines.into_inner().unwrap();
    let mut times: Vec<f64> = lines.iter().map(|l| l.1).collect();
    for (id, ms, out) in &lines {
        println!("{id} {ms:.2} {out}");
    }
    times.sort_by(f64::total_cmp);
    let n = times.len();
    if n > 0 {
        let sum: f64 = times.iter().sum();
        eprintln!(
            "n={n} threads={threads} wall={wall:.1}s rate={:.1}/s total={sum:.0}ms median={:.2} p90={:.2} p99={:.2} max={:.2}",
            n as f64 / wall,
            times[n / 2],
            times[(n * 90 / 100).min(n - 1)],
            times[(n * 99 / 100).min(n - 1)],
            times[n - 1]
        );
    }
}

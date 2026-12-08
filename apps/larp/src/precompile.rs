//! `larp precompile`: every shader container of the game's files translated
//! into the shader cache as a run translates it (pixel programs' quad mask
//! variants too), the creations no run has listed yet added to the
//! pipelines' list, and then (unless `--no-pipelines`) every listed
//! pipeline created into its blob: kept if its blob serves, else compiled
//! and written anew (`larp_gpu::pipeline::precompile`). `--quads all`
//! creates every listed graphics pipeline's quad mask variant too;
//! `--prune` then counts (and with `--yes` deletes) the blobs of this
//! host's folder that nothing listed reaches.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::Result;
use larp_hle::modules::d3d12x::{precompile, precompile::Outcome, precompile::Session, shader_replace};

use crate::shader::{MAX_FILE, sources};

/// Whether `path` is read when the game folder is given whole without
/// `--all`: the shader archive, and the programs (raw containers).
fn wanted(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_ascii_lowercase();
    name == "shaders.rpf" || name.ends_with(".exe") || name.ends_with(".dll")
}

/// What `--prune` does.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Prune {
    No,
    DryRun,
    Delete,
}

#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
pub fn run(
    paths: Vec<PathBuf>,
    all: bool,
    jobs: Option<usize>,
    variants: usize,
    records: bool,
    limit: Option<usize>,
    pipelines: bool,
    quads: precompile::Quads,
    prune: Prune,
    prune_only: bool,
) -> Result<()> {
    let given = !paths.is_empty();
    let paths = crate::default_paths(paths)?;
    let started = Instant::now();
    let cfg = larp_core::Config::load()?;
    // As a run: the same folders, our replacements.
    // Pipelines where a run keeps them: LARP_PIPELINE_CACHE_DIR, else the
    // cache's `pipelines` (a settings.ini `pipeline_cache_dir` is the
    // title's, read by `run` only).
    let env = std::env::var_os("LARP_PIPELINE_CACHE_DIR");
    let pipeline_dir = match larp_core::config::pipelines_override(env.as_deref(), None) {
        Some((dir, _)) => larp_core::config::cache_dir_at(&dir)?,
        None => cfg.cache_subdir("pipelines")?,
    };
    larp_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?, pipeline_dir);
    shader_replace::open().map_err(anyhow::Error::msg)?;
    let session = Session::start().map_err(anyhow::Error::msg)?;
    println!("cache        {}", cfg.cache_dir.display());
    let threads = jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get())).max(1);
    if prune_only {
        drop(session);
        return run_prune(threads, prune, started);
    }
    let seen = Mutex::new(HashSet::new());
    let found = AtomicUsize::new(0);
    let duplicates = AtomicUsize::new(0);
    let corrupt = AtomicUsize::new(0);
    let translated = Mutex::new(BTreeMap::<(&'static str, bool), usize>::new());
    let failed = Mutex::new(BTreeMap::<String, (usize, String)>::new());
    let mut files = 0;
    for root in &paths {
        for entry in walkdir::WalkDir::new(root).into_iter().filter_map(Result::ok) {
            let path = entry.path();
            // A file named on the command line is always read.
            let named = given && path == root.as_path();
            if !entry.file_type().is_file()
                || entry.metadata().map_or(0, |m| m.len()) > MAX_FILE
                || !(named || all || wanted(path))
            {
                continue;
            }
            let Ok(data) = std::fs::read(path) else { continue };
            let mut jobs = sources(&data);
            if jobs.is_empty() {
                continue;
            }
            // `--limit N`: N of the file's containers, spread evenly over it (a sample of
            // every kind, for checking the pass without translating everything).
            if let Some(limit) = limit
                && jobs.len() > limit
            {
                let stride = jobs.len().div_ceil(limit.max(1));
                jobs = jobs.into_iter().step_by(stride).collect();
            }
            files += 1;
            println!("{:>6.0} s  {}: {} containers", started.elapsed().as_secs_f64(), path.display(), jobs.len());
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..threads.min(jobs.len()) {
                    s.spawn(|| {
                        while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                            let Some(bytes) = job.bytes() else {
                                corrupt.fetch_add(1, Ordering::Relaxed);
                                continue;
                            };
                            let n = found.fetch_add(1, Ordering::Relaxed) + 1;
                            if !lock(&seen).insert(blake3::hash(&bytes)) {
                                duplicates.fetch_add(1, Ordering::Relaxed);
                                continue;
                            }
                            match session.take(&bytes) {
                                Outcome::Translated { stage, listed } => {
                                    *lock(&translated).entry((stage, listed)).or_default() += 1;
                                }
                                Outcome::Failed(why) => {
                                    let why = why.lines().next().unwrap_or_default().chars().take(160).collect();
                                    lock(&failed)
                                        .entry(why)
                                        .or_insert_with(|| (0, format!("{}{}", path.display(), job.label())))
                                        .0 += 1;
                                }
                            }
                            if n.is_multiple_of(2000) {
                                println!("{:>6.0} s  {n} containers", started.elapsed().as_secs_f64());
                            }
                        }
                    });
                }
            });
        }
    }
    let translated_at = started.elapsed().as_secs_f64();
    let summary = session.finish(variants, records).map_err(anyhow::Error::msg)?;
    let translated = translated.into_inner().unwrap_or_else(|e| e.into_inner());
    let failed = failed.into_inner().unwrap_or_else(|e| e.into_inner());
    let ok: usize = translated.values().sum();
    let bad: usize = failed.values().map(|f| f.0).sum();
    println!();
    println!("files        {files} with containers");
    println!(
        "containers   {} found, {} distinct ({} repeats, {} corrupt records)",
        found.load(Ordering::Relaxed),
        ok + bad,
        duplicates.load(Ordering::Relaxed),
        corrupt.load(Ordering::Relaxed)
    );
    println!(
        "translated   {ok} ({} made now, {} from the cache; {} replaced by our own code), {bad} do not, {translated_at:.0} s",
        summary.cache_misses, summary.cache_hits, summary.replaced
    );
    println!(
        "quad masks   {} pixel programs' variants translated, {} do not",
        summary.quad_variants, summary.quad_failed
    );
    for ((stage, listed), n) in &translated {
        println!("  {n:>7}  {stage}, {}", if *listed { "in a listed creation" } else { "in no listed creation" });
    }
    for (why, (n, example)) in &failed {
        println!("  {n:>7}  failed: {why}  (e.g. {example})");
    }
    println!(
        "compute      {} in no listed creation: {} records added; left out: {} the structure builder's, {} wave64 only (refused on this host)",
        summary.compute_unlisted, summary.compute_records, summary.compute_builder, summary.compute_wave64
    );
    for (stage, n) in &summary.graphics_unlisted {
        println!(
            "graphics     {stage}: {n} in no listed creation, {} with a sibling in one (same effect, stage, signatures)",
            summary.graphics_covered.get(stage).copied().unwrap_or(0)
        );
    }
    println!(
        "             {} creations made of them in their siblings' places (at most {variants} each)",
        summary.graphics_records
    );
    if records {
        println!(
            "list         {} creations before, {} written, {} now (prewarmed at the next start)",
            summary.records_before, summary.written, summary.records_after
        );
    } else {
        println!("list         unchanged (--no-records), {} creations", summary.records_before);
    }
    if pipelines {
        println!();
        println!("{:>6.0} s  creating every listed pipeline on {threads} threads", started.elapsed().as_secs_f64());
        let tell = |done: usize, of: usize, p: &precompile::Pipelines| {
            println!(
                "{:>6.0} s  {done} / {of} pipelines: {} from blob, {} rewritten, {} compiled, {} failed",
                started.elapsed().as_secs_f64(),
                p.from_blob,
                p.rewritten,
                p.compiled,
                p.failed
            );
        };
        println!("quad masks   {quads:?} variants");
        let p = precompile::make_pipelines(threads, quads, &tell);
        println!(
            "pipelines    {} listed + {} quad mask variants; left out: {} with a shader not stored, {} by switches",
            p.listed, p.quad_variants, p.without_shader, p.left_out
        );
        println!(
            "             {} from blob ok, {} rewritten (blob slower than STALE), {} compiled new (no blob, damaged or \
             refused), {} failed; blobs {:.0} MB; {} not written; {:.0} s",
            p.from_blob,
            p.rewritten,
            p.compiled,
            p.failed,
            p.blob_bytes as f64 / 1e6,
            p.unwritten,
            p.seconds
        );
    } else {
        println!("pipelines    not created (--no-pipelines)");
    }
    if prune != Prune::No {
        return run_prune(threads, prune, started);
    }
    println!("done in {:.0} s", started.elapsed().as_secs_f64());
    Ok(())
}

fn run_prune(threads: usize, prune: Prune, started: Instant) -> Result<()> {
    let remove = prune == Prune::Delete;
    println!(
        "{:>6.0} s  naming every listed pipeline's blob and every quad mask variant's ({})",
        started.elapsed().as_secs_f64(),
        if remove { "deleting the rest" } else { "dry run: --yes deletes" }
    );
    let p = precompile::prune(threads, remove).map_err(anyhow::Error::msg)?;
    let gb = |b: u64| b as f64 / 1e9;
    println!("prune        {}", p.dir.display());
    println!(
        "             {} names reached ({} creations gave none), {} of them on disk, {:.2} GB kept",
        p.referenced,
        p.unnamed,
        p.referenced_on_disk,
        gb(p.kept_bytes)
    );
    println!(
        "             {} entries reached by nothing, {:.2} GB: {}",
        p.stale,
        gb(p.stale_bytes),
        if remove {
            format!("{} deleted ({:.2} GB)", p.removed, gb(p.removed_bytes))
        } else {
            "not deleted (dry run)".to_owned()
        }
    );
    println!("             {} other files left alone; {:.0} s", p.others, p.seconds);
    println!("done in {:.0} s", started.elapsed().as_secs_f64());
    Ok(())
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

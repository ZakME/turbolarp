//! The offline precompiler (`larp precompile`): every console shader
//! container the game's files hold is translated into the shader cache as
//! the runtime translates it (same function, same key: the host device is
//! made only for the key's host-dependent parts, its view heap limit and
//! wave width), and creations the title has not made in any run yet are
//! added to the list of its creations (`created`), so that the next
//! start's prewarm (`make::listed`) compiles their host pipelines into the
//! blobs and the driver's cache before the menu, instead of a draw or
//! dispatch in play waiting for them.
//!
//! - Compute: a pipeline is its one shader (the host root signature comes
//!   from the translation, not from the title's), so every compute
//!   container that translates, is not the structure builder's and is not
//!   refused by this host (`WaveSize(64)` on 32 lanes), gets a plain
//!   compute record.
//! - Graphics: a pipeline needs the title's render state, which no container
//!   holds. A vertex, pixel or mesh container no record names gets the
//!   records of its siblings: containers of the same effect (the source
//!   hash in its entry name, `<technique>_<hash>_Wrapped`), of the same
//!   hardware stage and with the same input, output and patch signatures,
//!   with it in their place, at most `variants` distinct creations each.
//!   Those are the creations the title makes of the effect's other
//!   permutations; one it makes of this one is likely among them.
//! - Quad mask variants: every pixel container that translates (and is not
//!   replaced by our own code) has its quad mask variant translated too
//!   (`Shader::quad_translated`'s translation, same cache key), which a run
//!   otherwise translates on the title's thread at the first draw that
//!   asks for it.
//!
//! Then [`make_pipelines`] creates every listed pipeline (and every quad
//! mask variant a run's draw asked for) as a run does (`HostPipeline::new`,
//! `super::blobs::pipeline`), with no passing over of those whose blob is on
//! disk: a blob that serves its creation is left as it is; one that does
//! not (none, damaged, refused, or slower than `STALE`: thin, written while
//! the driver's own cache answered) is compiled and written anew, so that a
//! run creates every pipeline from its blob alone.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use larp_shader::{Container, FourCC, HwStage};

use super::Shader;
use super::blobs::Outcome as Made;
use super::created::{self, Listed};
use super::host::HostPipeline;
use super::make::Pending;

/// Which quad mask variants [`make_pipelines`] creates beside the listed
/// pipelines (`larp precompile --quads`, `LARP_PRECOMPILE_QUADS`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Quads {
    /// Those a run's draw asked for (`quad-pipelines.txt`), and those of
    /// every listed pipeline in the state class of one so asked
    /// (`GraphicsState::quad_class`), as a run foresees them.
    #[default]
    Seen,
    /// Those, and the variant of every listed graphics pipeline with a
    /// pixel stage: whatever quad mask a draw of it sets, its variant's
    /// blob is on disk.
    All,
}

impl Quads {
    /// `seen` (or `gbuffer`, the classes seen) or `all`.
    pub fn parse(s: &str) -> Option<Quads> {
        match s.trim().to_ascii_lowercase().as_str() {
            "seen" | "gbuffer" | "default" => Some(Quads::Seen),
            "all" => Some(Quads::All),
            _ => None,
        }
    }
}

/// The quad mask variant of the listed creation `listed` (its `shaders`
/// resolved), as a run makes it: the variant ([`Pending::quad_of`]) of
/// the title's pipeline ([`Pending::new`]), whose
/// [`Pending::host_inputs`] are what `HostPipeline::new` is given, so its
/// blob is the one a run's draw asks for.
pub(crate) fn quad_variant(shaders: Vec<Arc<Shader>>, listed: &Listed) -> Pending {
    Pending::quad_of(&Arc::new(Pending::new(shaders, listed.graphics())))
}

/// Whether a creation of `shaders` has a pixel stage.
fn has_pixel(shaders: &[Arc<Shader>]) -> bool {
    shaders.iter().any(|s| s.stage == "pixel")
}

/// What became of one container.
pub enum Outcome {
    /// Translated into the cache (or taken from it), or replaced by our
    /// own code; and whether a record of the title's names it already.
    Translated { stage: &'static str, listed: bool },
    /// Does not translate, for this reason.
    Failed(String),
}

/// A container no record names, kept for [`Session::finish`].
struct Unlisted {
    full: blake3::Hash,
    short: String,
    container: Vec<u8>,
    stage: &'static str,
    /// Effect, hardware stage and signatures; `None` for compute.
    sibling: Option<Sibling>,
}

/// What a container must share with a recorded one to take its place.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Sibling {
    effect: String,
    hw: u8,
    signatures: [u8; 32],
}

/// One offline pass over the containers given to [`Session::take`].
pub struct Session {
    listed: HashSet<String>,
    records: usize,
    unlisted: Mutex<Vec<Unlisted>>,
    /// Compute containers left without a record: the structure builder's,
    /// refused by this host.
    builder: AtomicU64,
    wave64: AtomicU64,
    replaced: AtomicU64,
    /// Pixel containers' quad mask variants translated, and not.
    quads: [AtomicU64; 2],
    hits_before: (u64, u64),
}

/// What [`Session::finish`] added.
#[derive(Debug, Default)]
pub struct Summary {
    /// Creations the list held before.
    pub records_before: usize,
    /// Compute containers no record named, given one; left out as the
    /// structure builder's, as refused by this host (wave64 only).
    pub compute_unlisted: usize,
    pub compute_records: usize,
    pub compute_builder: u64,
    pub compute_wave64: u64,
    /// Graphics containers no record named, by stage; those with a sibling
    /// in a record; the creations made of them.
    pub graphics_unlisted: BTreeMap<&'static str, usize>,
    pub graphics_covered: BTreeMap<&'static str, usize>,
    pub graphics_records: usize,
    /// Creations written to the list (new keys), and its length then.
    pub written: usize,
    pub records_after: usize,
    /// Translations found in the cache, and made now.
    pub cache_hits: u64,
    pub cache_misses: u64,
    /// Programs replaced by our own code.
    pub replaced: u64,
    /// Pixel programs' quad mask variants translated (into the cache, or
    /// found there), and those that do not translate.
    pub quad_variants: u64,
    pub quad_failed: u64,
}

/// The containers' hardware stage, as a stage name of the title's.
fn stage_of(container: &[u8]) -> Option<(HwStage, &'static str)> {
    let c = Container::parse(container).ok()?;
    let programs = larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok()?;
    programs.iter().find_map(|p| {
        let name = match p.stage {
            HwStage::Cs => "compute",
            HwStage::Ps => "pixel",
            HwStage::Ms => "mesh",
            HwStage::Vs | HwStage::Gs | HwStage::Es | HwStage::Ls => "vertex",
            HwStage::Hs => return None,
        };
        Some((p.stage, name))
    })
}

/// Whether the container is the structure builder's (`super::of_builder`).
fn builder(container: &[u8]) -> bool {
    Container::parse(container)
        .ok()
        .and_then(|c| larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok())
        .is_some_and(|programs| programs.iter().any(larp_shader::spill::is_spilled))
}

/// The effect of a container: the source hash of its entry name
/// (`<technique>_<hash>_Wrapped`), with its hardware stage and the digest of
/// its signature parts.
fn sibling(container: &[u8], hw: HwStage) -> Option<Sibling> {
    const END: &[u8] = b"_Wrapped";
    let end = container.windows(END.len()).position(|w| w == END)?;
    let start = container[..end]
        .iter()
        .rposition(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
        .map_or(0, |i| i + 1);
    let name = std::str::from_utf8(&container[start..end]).ok()?;
    let (_, effect) = name.rsplit_once('_')?;
    let c = Container::parse(container).ok()?;
    let mut digest = blake3::Hasher::new();
    for part in [FourCC::ISG1, FourCC::OSG1, FourCC::PSG1] {
        let data = c.part(part).map_or(&[][..], |p| p.data);
        digest.update(&(data.len() as u64).to_le_bytes());
        digest.update(data);
    }
    Some(Sibling { effect: effect.to_owned(), hw: hw as u8, signatures: *digest.finalize().as_bytes() })
}

impl Session {
    /// Makes the host device (the translations' key reads it) and reads the
    /// list of the title's creations. The shader and pipeline cache folders
    /// must be set first (`larp_hle::modules::d3d12x::use_shader_cache`).
    pub fn start() -> Result<Session, String> {
        super::blobs::dir().ok_or("no pipeline cache folder")?;
        crate::host::host().ok_or("no host D3D12 device")?;
        crate::descriptor::host::probe_view_limit();
        let list = created::list();
        let listed = list.iter().flat_map(|l| l.shaders.iter().map(|(_, h)| h.clone())).collect();
        Ok(Session {
            listed,
            records: list.len(),
            unlisted: Mutex::new(Vec::new()),
            builder: AtomicU64::new(0),
            wave64: AtomicU64::new(0),
            replaced: AtomicU64::new(0),
            quads: [const { AtomicU64::new(0) }; 2],
            hits_before: crate::shader_cache::counts(),
        })
    }

    /// Translates `container` as the runtime would (`Shader::translated`),
    /// into the cache. From any thread.
    pub fn take(&self, container: &[u8]) -> Outcome {
        let full = blake3::hash(container);
        let short = full.to_hex()[..16].to_owned();
        let Some((hw, stage)) = stage_of(container) else {
            return Outcome::Failed("no console program (no DXIL part, or one that does not read)".into());
        };
        let mut without = false;
        let mut done = super::translate(container, false);
        if done.is_err()
            && let Some(t) = super::untranslated(container, &short, stage)
        {
            done = Ok(t);
            without = true;
        }
        let mut t = match done {
            Ok(t) => t,
            Err(e) => return Outcome::Failed(e),
        };
        let replaced = crate::shader_replace::apply(&short, stage, &mut t.host).is_some();
        if replaced {
            self.replaced.fetch_add(1, Relaxed);
        }
        if without && !replaced {
            return Outcome::Failed("does not translate, and its replacement was refused".into());
        }
        // Its quad mask variant, as `Shader::quad_translated` makes it (a
        // replaced program has none).
        if stage == "pixel" && !replaced && !without {
            let ok = super::translate(container, true).is_ok();
            self.quads[usize::from(!ok)].fetch_add(1, Relaxed);
        }
        let listed = self.listed.contains(&short);
        if !listed {
            let sibling = match stage {
                "compute" => {
                    if builder(container) {
                        self.builder.fetch_add(1, Relaxed);
                        return Outcome::Translated { stage, listed };
                    }
                    if !replaced
                        && larp_shader::emit::host_uses_wave32()
                        && super::required_wave(&t.host.dxil) == Some(64)
                    {
                        self.wave64.fetch_add(1, Relaxed);
                        return Outcome::Translated { stage, listed };
                    }
                    None
                }
                _ => sibling(container, hw),
            };
            // (a graphics container without an effect name is kept only to be counted)
            let keep = stage == "compute" || sibling.is_some();
            self.unlisted.lock().unwrap_or_else(|e| e.into_inner()).push(Unlisted {
                full,
                short,
                container: if keep { container.to_vec() } else { Vec::new() },
                stage,
                sibling,
            });
        }
        Outcome::Translated { stage, listed }
    }

    /// Adds the creations of the unlisted containers to the list, at most
    /// `variants` per graphics container (0: none), and writes it.
    pub fn finish(self, variants: usize, records: bool) -> Result<Summary, String> {
        let mut s = Summary {
            records_before: self.records,
            compute_builder: self.builder.load(Relaxed),
            compute_wave64: self.wave64.load(Relaxed),
            replaced: self.replaced.load(Relaxed),
            quad_variants: self.quads[0].load(Relaxed),
            quad_failed: self.quads[1].load(Relaxed),
            ..Summary::default()
        };
        let (hits, misses) = crate::shader_cache::counts();
        s.cache_hits = hits - self.hits_before.0;
        s.cache_misses = misses - self.hits_before.1;
        let unlisted = self.unlisted.into_inner().unwrap_or_else(|e| e.into_inner());

        // The recorded containers' siblings: where each sits in which record.
        let bytes = created::container_bytes();
        let mut of_hash: HashMap<String, Sibling> = HashMap::new();
        created::each_container(&bytes, |short, container| {
            if let Some((hw, stage)) = stage_of(container)
                && stage != "compute"
                && let Some(sib) = sibling(container, hw)
            {
                of_hash.insert(short, sib);
            }
        });
        let list = created::list();
        let mut slots: HashMap<&Sibling, Vec<(usize, usize)>> = HashMap::new();
        for (r, listed) in list.iter().enumerate() {
            for (slot, (_, hash)) in listed.shaders.iter().enumerate() {
                if let Some(sib) = of_hash.get(hash) {
                    slots.entry(sib).or_default().push((r, slot));
                }
            }
        }
        let mut stored = created::ListedShaders::new(&bytes);
        let mut keys: HashSet<String> = HashSet::new();
        for u in &unlisted {
            if u.stage == "compute" {
                s.compute_unlisted += 1;
                if records {
                    let shader = super::shader_hashed("compute", &u.container, u.full);
                    if created::note_listed(&Listed::compute(&u.short), &[shader]).is_some() {
                        s.compute_records += 1;
                    }
                }
                continue;
            }
            *s.graphics_unlisted.entry(u.stage).or_default() += 1;
            let Some(places) = u.sibling.as_ref().and_then(|sib| slots.get(sib)) else { continue };
            *s.graphics_covered.entry(u.stage).or_default() += 1;
            if !records || variants == 0 {
                continue;
            }
            let mut made = 0;
            for &(r, slot) in places {
                if made == variants {
                    break;
                }
                let listed = list[r].with_shader(slot, &u.short);
                let shaders: Option<Vec<_>> = listed
                    .shaders
                    .iter()
                    .enumerate()
                    .map(|(i, (stage, hash))| {
                        if i == slot {
                            Some(super::shader_hashed(stage, &u.container, u.full))
                        } else {
                            stored.resolve(stage, hash)
                        }
                    })
                    .collect();
                let Some(shaders) = shaders else { continue };
                let key = listed.key();
                if !keys.insert(key) {
                    continue;
                }
                if created::note_listed(&listed, &shaders).is_some() {
                    made += 1;
                    s.graphics_records += 1;
                }
            }
        }
        if records {
            match created::save() {
                Some(Ok((written, total))) => {
                    s.written = written;
                    s.records_after = total;
                }
                Some(Err(e)) => return Err(format!("the list of creations was not written: {e}")),
                None => s.records_after = s.records_before,
            }
        } else {
            s.records_after = s.records_before;
        }
        Ok(s)
    }
}

/// What [`make_pipelines`] did.
#[derive(Debug, Default)]
pub struct Pipelines {
    /// Creations the list holds, and quad mask variants of them asked for
    /// by a run's draw (`created::quads`) or of a pipeline in the state
    /// class of one so asked (`GraphicsState::quad_class`).
    pub listed: usize,
    pub quad_variants: usize,
    /// Left out: a shader not in the store; skipped or left out by the
    /// run's switches (`LARP_SKIP_PIPELINES`, `LARP_LEAVE_OUT`).
    pub without_shader: usize,
    pub left_out: usize,
    /// Created from a blob that served the creation; created from a blob
    /// too slowly ([`super::blobs`]' `STALE`), its entry written anew;
    /// compiled with no usable blob (none, damaged, refused), its blob
    /// written; refused by the host or not translated.
    pub from_blob: u64,
    pub rewritten: u64,
    pub compiled: u64,
    pub failed: u64,
    /// The bytes of the blobs the pipelines were created from or gave.
    pub blob_bytes: u64,
    /// Entries still not written when the writer's wait ended.
    pub unwritten: u64,
    pub seconds: f64,
}

/// At most this many blobs wait for the writer before the workers wait for
/// it: what is waiting is held in memory.
const WRITER_BACKLOG: u64 = 1024;

/// Creates every pipeline the list names (graphics, mesh and compute), and
/// the quad mask variant of each a run's draw asked for, on `jobs` threads,
/// as a run creates them (`HostPipeline::new`): from the blob on disk,
/// else (or when it does not serve) compiled and written. Each is released
/// as soon as it is made; its blob is then the writer's, which the workers
/// do not outrun by more than [`WRITER_BACKLOG`]. `tell(done, of)` is
/// called every 1,000. Call after [`Session::finish`] (the list it wrote)
/// on a process with the cache folders set (`Session::start`).
pub fn make_pipelines(jobs: usize, quads: Quads, tell: &(dyn Fn(usize, usize, &Pipelines) + Sync)) -> Pipelines {
    let began = Instant::now();
    let list = created::list();
    let (work, out) = work_list(&list, quads);
    make_work(jobs, &list, work, &out, began, tell)
}

/// (record, its shaders, quad mask variant)
type Work = Vec<(usize, Vec<Arc<Shader>>, bool)>;

/// What [`make_pipelines`] creates of `list`, with the quad mask variants
/// `quads` asks for.
fn work_list(list: &[Listed], quads: Quads) -> (Work, Pipelines) {
    let bytes = created::container_bytes();
    let with_variant = created::quads();
    let mut stored = created::ListedShaders::new(&bytes);
    let mut out = Pipelines { listed: list.len(), ..Pipelines::default() };
    // The state classes of the pipelines a draw asked a variant of: every
    // listed pipeline of one of them gets its variant too, as a run
    // foresees it at the pipeline's first draw (`super::make` `foresee_quad`).
    let classes: HashSet<u64> = if with_variant.is_empty() {
        HashSet::new()
    } else {
        list.iter()
            .filter(|l| with_variant.contains(&l.key()))
            .filter_map(|l| l.graphics().map(|g| g.quad_class()))
            .collect()
    };
    let mut work: Work = Vec::with_capacity(list.len());
    for (i, listed) in list.iter().enumerate() {
        let shaders: Option<Vec<Arc<Shader>>> =
            listed.shaders.iter().map(|(stage, hash)| stored.resolve(stage, hash)).collect();
        let Some(shaders) = shaders else {
            out.without_shader += 1;
            continue;
        };
        if super::skipped_shader(&shaders).is_some() || super::make::left_out(&shaders).is_some() {
            out.left_out += 1;
            continue;
        }
        let compute = matches!(shaders.as_slice(), [only] if only.stage == "compute");
        let variant = !compute
            && ((quads == Quads::All && has_pixel(&shaders))
                || (!with_variant.is_empty()
                    && (with_variant.contains(&listed.key())
                        || listed.graphics().is_some_and(|g| classes.contains(&g.quad_class())))));
        if variant {
            out.quad_variants += 1;
            work.push((i, shaders.clone(), true));
        }
        work.push((i, shaders, false));
    }
    (work, out)
}

fn make_work(
    jobs: usize,
    list: &[Listed],
    work: Work,
    out: &Pipelines,
    began: Instant,
    tell: &(dyn Fn(usize, usize, &Pipelines) + Sync),
) -> Pipelines {
    let of = work.len();
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let counts: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    let snapshot = |counts: &[AtomicU64; 5], out: &Pipelines| Pipelines {
        from_blob: counts[0].load(Relaxed),
        rewritten: counts[1].load(Relaxed),
        compiled: counts[2].load(Relaxed),
        failed: counts[3].load(Relaxed),
        blob_bytes: counts[4].load(Relaxed),
        listed: out.listed,
        quad_variants: out.quad_variants,
        without_shader: out.without_shader,
        left_out: out.left_out,
        unwritten: super::blobs::queued(),
        seconds: began.elapsed().as_secs_f64(),
    };
    std::thread::scope(|s| {
        for i in 0..jobs.clamp(1, 64).min(of.max(1)) {
            let mut builder = std::thread::Builder::new().name(format!("larp-precompile-{i}"));
            if let Some(stack) = super::make::worker_stack() {
                builder = builder.stack_size(stack);
            }
            let (work, next, done, counts) = (&work, &next, &done, &counts);
            let spawned = builder.spawn_scoped(s, move || {
                while let Some((r, shaders, quad)) = work.get(next.fetch_add(1, Relaxed)) {
                    while super::blobs::queued() > WRITER_BACKLOG {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    super::blobs::clear_last();
                    let made = make_one(&list[*r], shaders, *quad);
                    let (outcome, blob) = super::blobs::last();
                    match (&made, outcome) {
                        (Some(_), Made::Loaded) => counts[0].fetch_add(1, Relaxed),
                        (Some(_), Made::Rewritten) => counts[1].fetch_add(1, Relaxed),
                        (Some(_), Made::Compiled) => counts[2].fetch_add(1, Relaxed),
                        _ => counts[3].fetch_add(1, Relaxed),
                    };
                    counts[4].fetch_add(if made.is_some() { blob } else { 0 }, Relaxed);
                    // Released here: what is left of it is its blob.
                    drop(made);
                    let n = done.fetch_add(1, Relaxed) + 1;
                    if n.is_multiple_of(1000) {
                        tell(n, of, &snapshot(counts, out));
                    }
                }
            });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "precompile: a pipeline worker was not started");
            }
        }
    });
    // Every blob written before the process ends.
    super::blobs::flush(Duration::from_secs(600));
    snapshot(&counts, out)
}

/// The host pipeline of the listed creation `listed` (`shaders` resolved),
/// or its quad mask variant as a run makes it ([`quad_variant`]).
fn make_one(listed: &Listed, shaders: &[Arc<Shader>], quad: bool) -> Option<HostPipeline> {
    if quad {
        let variant = quad_variant(shaders.to_vec(), listed);
        let (shaders, graphics, quad) = variant.host_inputs();
        HostPipeline::new(shaders, graphics, quad)
    } else {
        let graphics = listed.graphics();
        HostPipeline::new(shaders, graphics.as_deref(), false)
    }
}

/// What [`prune`] found (and removed, with `remove`).
#[derive(Debug, Default)]
pub struct Pruned {
    /// The folder pruned (`blobs-<host>`).
    pub dir: std::path::PathBuf,
    /// Blob names the list and every quad mask variant ([`Quads::All`] and
    /// [`Quads::Seen`]) reach, and those of them on disk.
    pub referenced: usize,
    pub referenced_on_disk: usize,
    pub kept_bytes: u64,
    /// Creations that gave no name (a shader not stored or not translated).
    pub unnamed: usize,
    /// Entries no name reaches: count and bytes; removed (with `remove`).
    pub stale: usize,
    pub stale_bytes: u64,
    pub removed: usize,
    pub removed_bytes: u64,
    /// Files in the folder that are not entries (temporaries), left alone.
    pub others: usize,
    pub seconds: f64,
}

/// The entries of this host's blob folder ([`super::blobs::entries_dir`],
/// nothing else) that no listed pipeline nor quad mask variant of one
/// reaches (old translations, old states): counted, and deleted with
/// `remove`. The names are reached as a run reaches them
/// (`HostPipeline::new` up to the blob's name, `super::blobs::naming`:
/// nothing created, read or written), on `jobs` threads. Call on a process
/// with the cache folders set (`Session::start`).
pub fn prune(jobs: usize, remove: bool) -> Result<Pruned, String> {
    let began = Instant::now();
    let dir = super::blobs::entries_dir().ok_or("no blob folder (blobs off, or no pipeline cache folder)")?;
    let pipelines = super::blobs::dir().ok_or("no pipeline cache folder")?;
    // Never anything outside the pipeline cache's own blobs-* folders.
    if dir.parent() != Some(pipelines.as_path())
        || !dir.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("blobs"))
    {
        return Err(format!("{} is not a blob folder of {}", dir.display(), pipelines.display()));
    }
    let list = created::list();
    let (work, _) = work_list(&list, Quads::All);
    let names: Mutex<HashSet<String>> = Mutex::new(HashSet::with_capacity(work.len() * 2));
    let unnamed = AtomicUsize::new(0);
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for i in 0..jobs.clamp(1, 64) {
            let mut builder = std::thread::Builder::new().name(format!("larp-prune-{i}"));
            if let Some(stack) = super::make::worker_stack() {
                builder = builder.stack_size(stack);
            }
            let (list, work, next, names, unnamed) = (&list, &work, &next, &names, &unnamed);
            let spawned = builder.spawn_scoped(s, move || {
                while let Some((r, shaders, quad)) = work.get(next.fetch_add(1, Relaxed)) {
                    let (_, found) = super::blobs::naming(|| make_one(&list[*r], shaders, *quad));
                    if found.is_empty() {
                        unnamed.fetch_add(1, Relaxed);
                    }
                    names.lock().unwrap_or_else(|e| e.into_inner()).extend(found);
                }
            });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "prune: a naming worker was not started");
            }
        }
    });
    let names = names.into_inner().unwrap_or_else(|e| e.into_inner());
    let mut out = Pruned {
        dir: dir.to_path_buf(),
        referenced: names.len(),
        unnamed: unnamed.into_inner(),
        ..Pruned::default()
    };
    let entry = |prefix: &str, rest: &str| {
        prefix.len() == 2
            && rest.len() == 30
            && prefix.bytes().chain(rest.bytes()).all(|b| b.is_ascii_hexdigit())
    };
    let read = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for sub in read.filter_map(Result::ok) {
        let prefix = sub.file_name().to_string_lossy().into_owned();
        if !sub.file_type().is_ok_and(|t| t.is_dir()) {
            out.others += 1;
            continue;
        }
        let Ok(files) = std::fs::read_dir(sub.path()) else { continue };
        for file in files.filter_map(Result::ok) {
            let rest = file.file_name().to_string_lossy().into_owned();
            let Ok(meta) = file.metadata() else { continue };
            if !meta.is_file() || !entry(&prefix, &rest) {
                out.others += 1;
                continue;
            }
            let name = format!("{prefix}{rest}");
            if names.contains(&name) {
                out.referenced_on_disk += 1;
                out.kept_bytes += meta.len();
                continue;
            }
            out.stale += 1;
            out.stale_bytes += meta.len();
            if remove && std::fs::remove_file(file.path()).is_ok() {
                out.removed += 1;
                out.removed_bytes += meta.len();
            }
        }
    }
    out.seconds = began.elapsed().as_secs_f64();
    Ok(out)
}

# findings

notes from chasing visual bugs, mostly with the live tool (`series-x-live.cmd`, see `LARP_LIVE_DIR` in
`docs/environment-variables.md` and the how-to at the bottom).

## black ground, blocky glow, pink/white glass, bands in the sky

all one setting. `LARP_SHADER_LEGACY_MUL=fast` came in with a perf env and turns the console's legacy multiply
(`v_mul_legacy_f32`, where 0 times anything is 0, even 0 x inf and 0 x NaN) into a plain multiply. on pc a plain
multiply gives NaN for 0 x inf, and the NaNs showed up as:

- black patches on wet/damp ground near water. bisected live to the wet variant of the tiled lighting
  (`TL_PS_PBR_MATERIAL_STANDARD_WETNESS`), which does more reciprocal/sqrt math than the dry one.
- a blocky, grid looking glow around bright highlights (sun glints on car glass, headlights, traffic lights). one NaN
  pixel takes a whole block with it at every bloom level, so the blocks double in size per level.
- glass turning pink or frosted white.
- a dark vertical band in the sky and a thin one across the sun.

the packaged launcher now uses `finite`: the zero guard stays only where a zero can actually meet an inf or a NaN
(the same rule llvm's amdgpu backend uses for its own legacy multiply). no fps difference worth caring about and all
of the above is fixed. `exact` also works and guards the sign of zero too. don't use `fast`.

## cube maps are read as cube arrays

on the console a cube view and a cube-array view are the same descriptor, and a view can pick one cube out of an
array by its first face. larp read every cube as a plain `TextureCube`, which on pc can't take that first face, and
handed the console's cube-array views to it anyway (undefined on pc). cube reads are now cube-array reads (the
console's face operand is 8 x slice + face) and every cube view is made as a one-cube array. 4 replacement shaders
use `TextureCubeArray` to match. this turned out not to be the glass bug, but it's how the hardware works.

## ray reconstruction

- off by default. turn it on with `series-x-rr.cmd`.
- the #930 port fed it the wrong "hit distance" (`t331`, the depth of the ray's start, not the hit) and only got the
  camera from a pass that its own default denoiser set stops, so RR ran without either. the camera now comes from
  the g-buffer pass and the hit distance from `t388` (metres along the reflection ray, -1 on a miss, mapped to
  `LARP_RR_HIT_MISS`).
- at native res with the game's own denoisers on, RR's picture matches DLSS SR (in-run flips with `LARP_RR_AB=10`
  and screenshot diffs at the animation noise floor) and it costs more fps. the game's reflection denoiser is good,
  RR only gets work if that's switched off.
- don't drop the reflection history together with a per-frame camera cut when RR is on: that stops the RT reflection
  rays, glass reflections vanish and the scene goes bright. the default set (`spatial`) keeps the history.

## how to hunt one of these

1. run once with `-ShaderSave` so the console shaders (with their names) get saved.
2. launch `series-x-live.cmd` and stand still looking at the broken thing.
3. create a file called `dump` in the `live` folder. `drawn.txt` lists every draw and dispatch of the next half
   second.
4. `python tools/live-names.py live <shader-save folder> "regex"` names them.
5. put suspect hashes in `live/skip.txt` (re-read every 300 ms) and take screenshots. bisect groups until one shader
   is left. skipping a producer only freezes its last output, so a skip that changes nothing isn't proof.
6. `live/inspect.txt` makes a shader write every view it has bound to `inspected.txt`.
7. read it: `cargo run --release -p larp-shader --example isadump -- <hash>.<stage>.cdxil full`.

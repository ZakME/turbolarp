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
- glass turning pink or frosted white (some of it. the glass that kept coming back was the sampler thing below).
- a dark vertical band in the sky and a thin one across the sun.

the packaged launcher now uses `finite`: the zero guard stays only where a zero can actually meet an inf or a NaN
(the same rule llvm's amdgpu backend uses for its own legacy multiply). no fps difference worth caring about and all
of the above is fixed. `exact` also works and guards the sign of zero too. don't use `fast`.

## white/pink glass, stretched ground, blocky shadows, dark skin, but only on some launches

this one looked random: one launch fine, the next one the glass vase is glowing white, the snake tank is pink, the
ground has stretched colour streaks, shadows are 16x16 blocks for the first seconds, or the character's face goes
dark. gone at night for the glass. a fresh compile was always fine.

cause: nvidia gives every distinct static sampler state a place in a table, first come first served, and bakes that
place into a compiled pipeline and into its cached blob. larp compiles pipelines on a bunch of worker threads, so
the order the 25 states get met in is different every launch, and the driver takes the cached blob anyway. so a
pipeline loaded from cache samples through somebody else's sampler, no error. for the glass that meant the sun
shadow lookup (`SampleCmp`) returned the raw depth from the shadow map instead of 0 or 1 (4 taps added up to 4 x the
depth, like 1.86), so glass standing in shade got about half the sun in its "light scattered inside the glass"
term. white vase, and pink where the glass has a tint. wrap/clamp getting swapped gives the ground streaks.

fix: the sampler pins (`LARP_SAMPLER_PINS`, `crates/larp-gpu/src/pipeline/pins.rs`) were only on under wine. they
make one tiny pipeline per sampler state, first thing, in a fixed order, so every state gets the same place every
launch. they're on for windows now, and cached pipelines with static samplers get rebuilt once (first launch after
this is slow, then back to normal). upstream larp fixed the same thing on its side later (`pipeline/samplers.rs`).

how it got found, since the usual skip/bisect went nowhere (the glass shaders were fine, they were just being fed a
broken sampler):

- stripes: rebuild the shader so every 8 px stripe drops one lighting term, then read the stripes from the raw hdr
  target of a captured frame, not from a screenshot (bloom and dlss smear them). that said "in-glass scatter".
- debug stripes: make some stripes write the shader's own inputs (the constants it read, the shadow map texel, the
  depth it compared) straight into the image. everything it was given was right and the comparison result was not.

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

## frame generation: copies of thin edges (open)

- with dlss frame gen, a thin thing that sits still on screen over moving ground (the aerials on a truck you're
  driving, a car's outline from the side) gets a faint copy of itself on each side in the generated frames. line the
  edge up with the direction the ground moves and it goes away.
- `series-x-fgdump.cmd` + a file called `now` in the `fgdump` folder dumps exactly what dlss-g is handed for 4
  frames. checked from a dump: depth plus the camera matrices reproduce the game's motion vectors to within
  0.03 px on 50-77 px of motion, and the vectors match the real frame-to-frame motion in pixels. so the inputs are
  right.
- `DLSSG.MvecScale` on the ngx path wants the scale to pixels (1.0 here). nvidia's header says "normalize to
  [-1,1]" but giving it 1/width made everything worse, in any sign, and scored the same as no motion at all. leave
  it.
- upstream's #3838 fix is for the streamline path only, the ngx path never had that bug.
- current theory: the aerial is 1 px wide in the motion vectors and 2-3 px wide in the picture, so its soft edge
  pixels carry the road's vector. `params.txt` in the dump folder can dilate the vectors before dlss-g reads them
  (`1 1 0.00078125 -0.0013888889 1 1` at 1440p: original scale and jitter, radius 1, told as dilated). not tested
  yet.

## reflex 2 frame warp (untested)

- `LARP_FRAME_WARP=1` (`2` for generated frames too) or the F10 row. nvidia's `nvngx_latewarp.dll` (ngx feature 15,
  the one THE FINALS ships) is handed the finished frame, its depth and two cameras, the one the frame was drawn with
  and the one the mouse or stick aims at now, and gives back the frame turned to the second. parameter names and the late latch come from chasmlol's
  reshade add-on (github.com/chasmlol/reflex2-framewarp-reshade). written blind: it type checks, the camera maths has
  unit tests, nothing has run on a card yet.
- the depth and the drawn camera are the copies frame generation already takes at the upscaler, so the layer's
  upscaler has to be on. the aimed camera is the drawn one plus the look the game was handed since the tick that
  frame was built in (read by the look hook, mouse or stick), plus what it has not been handed yet: for the mouse the
  counts still waiting, for the stick the last look's rate carried on for up to 50 ms (`LARP_FRAME_WARP_STICK=0` for
  none; letting go of the stick can overshoot).
- pad: the look hook used to go in only for mouse and keyboard. with frame warp on at startup it now goes in on a pad
  too, read only (it tells frame warp what the game's own look made of the stick and changes nothing). turn the
  setting on, then restart once. if the game smooths the stick's camera so it doesn't turn by exactly what the look
  hands on, `camera_turn_per_look_by_lag` won't be near 1 and nothing gets warped: that is the first thing to look at
  on a pad.
- nobody tells the layer which tick a frame shows or which way the game's camera turns for a look, so it measures
  it: every shown frame, the camera's turn since the last one is set against the look handed in between, for a lag of
  0 to 3 ticks and both signs. an axis is only warped once one of those has agreed for a while
  (`trust_by_lag_heading_pitch` in the log reaching `trust_on`). `camera_turn_per_look_by_lag` should sit near 1.00
  or -1.00 for the lag it picked; if it doesn't the game is not turning the camera by what it is handed and nothing
  gets warped (`not_trusted` counts those frames).
- third person: the camera swings on an arm around the car or the character, so the eye moves when it turns. the arm
  is fitted from the last frames (`arm_right_up_back`); `LARP_FRAME_WARP_ORBIT=0` turns the camera where it stands.
- the hud: on the series x preset the frame before the interface is drawn is what gets warped and the interface is
  put back unmoved after (the same capture frame generation uses, `LARP_FG_HUDLESS`). on series s the interface is
  its own plane and never was in the frame.
- late latch: the card is made to wait right before the warp, a thread aims again with the newest mouse, rewrites
  the cameras and lets it go (`gates_aimed_again`; `gates_opened_late` are waits given up after 250 ms).
  `LARP_FRAME_WARP_LATCH=0` aims once at present.
- with frame generation (`LARP_FRAME_WARP=2`, the "on with frame generation" choice): every picture is warped right
  before it is shown, on the list that copies it to the screen. the frame's own picture from its camera, a generated
  one from the camera its share of the way between the last frame's camera and this one's, both to the look of that
  moment, with the frame's depth (`generated_warped` in the log). no late latch there. on the series x preset dlss-g
  is then given the frame without the hud as its picture, so the generated frames come out without one, and the hud
  is put back over each after the warp. only dlss-g on the layer's own path: fsr/ditto/mvfg frames keep their hud in
  the picture so they are left alone on series x, and streamline's frames are made where the layer can't see them.
  nvidia says the two don't go together, the reshade add-on does it anyway, and so does this.
- not done: filling the edges that turn into view beyond what nvidia's model does (the add-on's edge blur), keeping
  the gun or the car unwarped (`Latewarp.NoWarpMask`, the add-on masks everything nearer than a set distance), the
  add-on's draw ahead and debug views.
- if it does nothing read the `Frame Warp: last ten seconds` line in `play.log`: `no_inputs` = upscaler off,
  `no_camera` = the camera hook saw nothing, `no_tick` = the frame could not be tied to a game tick, `no_look` = the
  look hook is not in (not build 1.0.2.1, or on a pad and frame warp was off when the game started), `format` = the
  swap chain's format is not one it writes.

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
8. swap it live: start with `series-x-live.cmd -Replace <folder>` (a full copy of `bin\shader-replace` plus your
   rebuilt `<hash>.pixel.dxil`), then put the hash in `live/stock.txt` to run larp's own translation of it and empty
   the file to go back to yours. same launch, same frame, a few hundred ms apart. if both look the same the shader
   isn't the problem, it's what it's being fed (that's how the sampler bug above got cornered).

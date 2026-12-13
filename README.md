# turbolarp

A Windows build of [larp](https://github.com/larpcity/larp), the compatibility layer that runs Xbox Series games on PC from your own copies. This one is tuned for fps and fewer stutters on NVIDIA cards. The tuning so far was done against one of the heaviest open world games out right now, which makes a good worst case to work from.

**No game files, code or assets are in here.** You need your own copy of the game.

## what's different

- the game's AMD-only memory zeroing loops get patched to normal code (big cpu saving on intel)
- 3 swap chain buffers so the gpu doesn't wait on the screen
- nvidia's background shader compile threads get pushed onto the e-cores
- less stutter when npc cars drive into or out of view
- streaming workers run at low priority so they don't steal cores from rendering
- the hand written sun shadow shader is built at full optimization (needs a 621.x nvidia driver, older ones can run out of memory compiling it)
- dlss ray reconstruction is there but off by default, use `series-x-rr.cmd` for it
- nvidia reflex 2 frame warp (experimental, off by default): each frame is turned to the newest mouse or stick look right before it is shown, generated frames too if you ask for it. needs your own `nvngx_latewarp.dll` in `bin\dlss\`, see below
- a few A/B and profiling launchers for testing changes (card times, frame log, timeline)

Everything is switched in `package/bin/launch.ps1`, and each line says what it does and how to turn it off.

## heads up

- first launch translates and compiles every shader, so expect a long load the first time
- only tested on an RTX 5070 Ti / i7-12700K with nvidia driver 621.47
- windows only, and amd cards aren't tested at all with these changes

## building

You need the Rust toolchain (version pinned in `rust-toolchain.toml`) and the Windows SDK (for dxc, which compiles the shader replacements).

```
set RUSTFLAGS=-C target-cpu=x86-64-v3
cargo build --release -p larp
```

That gives you `target\release\larp.exe` and `target\shader-replace\`.

## setting it up

The easiest way is to start from an upstream larp release zip (it has the D3D12 runtime, DLSS and FSR files the exe needs), then:

1. drop the built `larp.exe` and the `shader-replace` folder into its `bin\`
2. copy everything from `package\` over the top (launchers, `options.ini`, `bin\launch.ps1`)
3. run `configure.cmd` once and point it at your game folder
4. run `series-x.cmd`

### frame warp (experimental)

NVIDIA Reflex 2 Frame Warp, driven the way [chasmlol's ReShade add-on](https://github.com/chasmlol/reflex2-framewarp-reshade) worked out. It runs now: tried on one nvidia card with a pad and dlss frame generation, see the notes under the steps.

1. take `nvngx_latewarp.dll` from a game that ships Frame Warp (THE FINALS has it) and put it in `bin\dlss\` or beside `larp.exe`. it is NVIDIA's file, it is not in this repo
2. in the game press `F10` and turn on **NVIDIA Reflex 2 Frame Warp**, it sits under Latency next to NVIDIA Reflex (or uncomment the `LARP_FRAME_WARP` line in `bin\launch.ps1`)
3. it needs an NVIDIA card with DLSS and the upscaler on (DLSS or FSR). mouse and pad both work
4. on a pad, turn it on and then restart the game once: the hook that reads the stick's look only goes in at startup
5. **on** stands aside while frame generation runs. **on with frame generation** (`LARP_FRAME_WARP=2`) also turns every generated frame as it is shown. that needs DLSS frame generation through turbolarp's own path, not Streamline. NVIDIA doesn't offer the two together, so expect rough edges

what the first runs on a card showed:

- with frame generation it turns each picture by a quarter of what the look has moved on, about its own eye. the full turn was 16 degrees at a ~28 fps base and tore the picture up, and swinging the camera around the player needs depth a generated frame doesn't have (holes in the character, a second character)
- the edge a turn brings into view is filled by nvidia's runtime (it only does that when each picture is flagged as a rendered frame; without the flag it shows the unturned frame there, so everything at the edge appears twice)
- frame generation at 4x was smooth with it. at 5x and 6x the generated frames near the end of each real frame get dropped whenever the real frame times wobble, and it looks choppy at 150 fps on the counter. stay at 4x or lower unless your base frame rate is steady
- plain mode (**on**, no frame generation) has not been looked at on a card yet

`logs\play.log` says at startup whether it can work (`dlss  Frame Warp: ...`) and every ten seconds what it did (`Frame Warp: last ten seconds`). More in `docs/environment-variables.md` and `docs/findings.md`.

Want to contribute? Read `CONTRIBUTING.md` first.

Controls, settings and troubleshooting are the same as upstream, see the `docs` folder (`docs/upstream-README.md` is larp's own readme).

## credits and license

- [VIctory](https://github.com/Marvisak/VIctory), the original project
- [larp](https://github.com/larpcity/larp) (was gamingwithhomie/larp) and everyone who contributes to it
- my buddy's perf fork this started from

GPL-3.0-or-later, same as larp. See `LICENSE`.

Not affiliated with or endorsed by the game's developer or publisher.

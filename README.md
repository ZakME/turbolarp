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

The [releases](https://github.com/ZakME/turbolarp/releases) have a FULL zip that is the whole folder, ready to run (the D3D12 runtime, DLSS and FSR files in it come from upstream's release). Extract it and go to step 3.

From your own build, the easiest way is to start from an upstream larp release zip (it has the D3D12 runtime, DLSS and FSR files the exe needs), then:

1. drop the built `larp.exe` and the `shader-replace` folder into its `bin\`
2. copy everything from `package\` over the top (launchers, `options.ini`, `bin\launch.ps1`)
3. run `configure.cmd` once and point it at your game folder
4. run `series-x.cmd`

Want to contribute? Read `CONTRIBUTING.md` first.

Controls, settings and troubleshooting are the same as upstream, see the `docs` folder (`docs/upstream-README.md` is larp's own readme).

## credits and license

- [VIctory](https://github.com/Marvisak/VIctory), the original project
- [larp](https://github.com/larpcity/larp) (was gamingwithhomie/larp) and everyone who contributes to it
- my buddy's perf fork this started from

GPL-3.0-or-later, same as larp. See `LICENSE`.

Not affiliated with or endorsed by the game's developer or publisher.

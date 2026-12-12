# Starts the game with the program in this folder, in its window, and waits for it to end. Started by
# series-x.cmd (the game sees an Xbox Series X) and series-s.cmd (which passes -SeriesS); both hand on
# -Intro, which keeps the game's intro video.
#
# The game's folder is read from game-dir.txt (configure.cmd writes it), the frame-rate cap and the
# stream budget from options.ini, both in the package's folder, at each launch. The shader cache, the
# game's saves and settings, and the log stay there too: cache\, data\, logs\play.log (written anew at
# each launch).
param([switch]$Intro, [switch]$SeriesS, [switch]$NoRR, [switch]$RR, [switch]$CardTimes, [switch]$SubmitAB, [switch]$Timeline,
      [switch]$FrameLog, [switch]$ShaderSave, [switch]$NativeF16, [switch]$F16AB, [switch]$HeapIndexAB,
      [switch]$Live, [string]$Replace, [switch]$FgDump)
$ErrorActionPreference = 'Stop'
$bin = $PSScriptRoot
$here = Split-Path -Parent $bin

$gameFile = Join-Path $here 'game-dir.txt'
if (-not (Test-Path $gameFile)) { throw 'no game-dir.txt: run configure.cmd first' }
$gameDir = (Get-Content $gameFile -TotalCount 1).Trim()
$title = Join-Path $gameDir 'game_scarlett_master.exe'
if (-not (Test-Path $title)) { throw "no game at ${title}: run configure.cmd again" }

# options.ini: `key = value` lines, `;` starts a comment. A key left out keeps the value below.
$ini = Join-Path $here 'options.ini'
$opt = @{ frame_rate = '60'; stream_budget = 'default' }
if (Test-Path $ini) {
    foreach ($line in Get-Content $ini) {
        $t = ($line -replace '[;#].*$', '').Trim()
        if (-not $t) { continue }
        $k, $v = $t -split '=', 2 | ForEach-Object { $_.Trim().ToLowerInvariant() }
        if ($null -eq $v -or -not $opt.ContainsKey($k)) { throw "${ini}: not an option: $line" }
        $opt[$k] = $v
    }
}
if ($opt['frame_rate'] -notin '30', '40', '60') {
    throw "${ini}: frame_rate is 30, 40 or 60, not $($opt['frame_rate'])"
}
if ($opt['stream_budget'] -notmatch '^(default|[1-9][0-9]{0,6})$') {
    throw "${ini}: stream_budget is default or a number of MB (as 2000), not $($opt['stream_budget'])"
}

# Only these switches: none taken over from the shell this is started in.
Get-ChildItem env:LARP_* | ForEach-Object { Remove-Item "env:$($_.Name)" }
$env:LARP_CACHE_DIR = Join-Path $here 'cache'
$env:LARP_DATA_DIR = Join-Path $here 'data'
$env:LARP_FRAME_RATE = $opt['frame_rate']
$env:LARP_DLSS_PATH = Join-Path $bin 'dlss'
$env:LARP_FSR_PATH = Join-Path $bin 'fsr'
$env:LARP_DS_TRIGGERS = '1'
$env:LARP_PROMPTS = 'auto'
$env:LARP_TRAINER = '1'
# (fork) the perf fork's defaults
# 'fast' (plain multiplies) made 0 x inf a NaN: black wet ground, blocky glow on bright lights, pink/white glass,
# bands in the sky. 'finite' keeps the zero guard only where a zero can meet an inf or a NaN (docs/findings.md).
$env:LARP_SHADER_LEGACY_MUL = 'finite'   # the shader cache keys on it: the first launch after a change translates every shader again
$env:LARP_HEAP_COALESCE = '0'          # heap write coalescer off (it made ~1 frame a second take ~50 ms)
$env:LARP_SUBRENDER_WORKERS = '5'      # 5 recording threads, keeps the title's async compute
$env:LARP_COMPUTE_QUEUE = '1'          # title compute lists on a real D3D12 compute queue
$env:LARP_FENCE_ON_CARD = '1'          # title fence waits behind in-flight work wait on the GPU, not the CPU
$env:LARP_SHADER_PRELOAD = '0'         # no serial shader preload before the pipelines (+9 s warm, ~5 min cold, no fps)
# (local) carried over from an earlier build
$env:LARP_BORDERLESS_EXACT = '1'       # borderless at the monitor's exact height (no 1439-row rescale)
$env:LARP_DISPLAY_MODE = 'borderless'  # start in borderless fullscreen (Alt+Enter still toggles)
$env:LARP_NVIDIA_SHADOW_REPLACE = '1'  # hand-written sun-shadow cascades (191ecaed); else 16x16 blocks. Since 2026-12-07 the
                                       # -O3 build in shader-replace (driver 621.47; the -Od one, for 616-620's compiler OOM,
                                       # took 4.5 ms a frame; not included)
# $env:LARP_UPSCALER_SCALE = '0.75'    # (off 2026-12-07: settings.ini upscaler_mode = native, DLSS renders at 2560x1440)
# (local, fps work 2026-12-07)
$env:LARP_ZERO_LOOPS = '1'             # the game's clzero (AMD-only) zeroing loops patched to native code: ~79k exceptions/s gone
$env:LARP_SWAP_BUFFERS = '3'           # 3 swap chain buffers: no GPU stall waiting for the 120 Hz screen to free a buffer
$env:LARP_DRIVER_BG = 'ecores'         # NVIDIA's background shader-compile threads on the E-cores, off the game's P-cores
$env:LARP_SUBMIT_WORKER = '0'          # '1': the game's queue calls hand the layer's submission work to a worker thread (ported
                                       # from a community perf fork). Off: in-run A/B 2026-12-07 at native 1440p + RR showed no
                                       # fps gain (29.3 vs 29.2 still, 25.3 vs 25.2 driving) and a few more spikes.
$env:LARP_HEAP_SPLIT = '1'             # heap feed copies its bytes outside the one feed lock the game's threads fight over
                                       # (car enter/leave spikes); '0' = the old way
$env:LARP_DSTORAGE_PRIORITY = 'lowest' # streaming workers yield cores to the render threads (live A/B +1.7 fps, not settled,
                                       # no pop-in seen); remove for normal priority
# (local) DLSS Ray Reconstruction (larp PR #576, ported): NVIDIA's denoiser over the title's ray tracing, in place of
# DLSS SR. Off by default: series-x-rr.cmd passes -RR for it.
$UseRR = $RR -and -not $NoRR
if ($UseRR) { $env:LARP_RR = '1' }
# (local) series-x-cardtimes.cmd passes -CardTimes: GPU time per shader program and render phase in the log
# ("card prog:" lines), for profiling. Costs some fps while on.
if ($CardTimes) { $env:LARP_CARD_TIMES = '1' }
# Optional: uncomment to enable MFGUnlocker (DLSS FG on RTX 30-series) or HDR10 output:
# $env:LARP_MFG_UNLOCKER = '1'
# $env:LARP_HDR = '1'
# Optional: NVIDIA Reflex 2 Frame Warp (experimental, untested; also in the F10 menu). Each frame is turned to the newest
# mouse or stick look right before it is shown. Needs your own nvngx_latewarp.dll (from a game that ships Frame Warp) in
# bin\dlss and the upscaler on. '1' stands aside while frames are generated, '2' warps the generated frames too.
# Uncomment the line to turn it on.
# $env:LARP_FRAME_WARP = '2'

$logs = Join-Path $here 'logs'
New-Item -ItemType Directory -Force $env:LARP_CACHE_DIR, $env:LARP_DATA_DIR, $logs | Out-Null
$log = Join-Path $logs 'play.log'
# (local) series-x-swab.cmd passes -SubmitAB: the submit worker switched on and off every 10 s in one run, each
# phase's fps in the log ("submit worker A/B phase"), and every frame's time in logs\frames.csv.
if ($SubmitAB) {
    $env:LARP_SUBMIT_WORKER = 'ab:10'
    $env:LARP_FRAME_LOG = Join-Path $logs 'frames.csv'
}
# (local) series-x-timeline.cmd passes -Timeline: an event trace of the frame chain (title threads, the layer's
# submissions, the card's times) from 90 s to 150 s after the world starts, in logs\timeline.csv (written at the
# window's end: a short hitch then), and every frame's time in logs\frames.csv. For one-frame spikes.
if ($Timeline) {
    $env:LARP_TIMELINE = Join-Path $logs 'timeline.csv'
    $env:LARP_TIMELINE_AT = '90'
    $env:LARP_TIMELINE_FOR = '60'
    $env:LARP_FRAME_LOG = Join-Path $logs 'frames.csv'
}
# (local) series-x-framelog.cmd passes -FrameLog: every frame's time in logs\frames.csv, nothing else changed.
if ($FrameLog) { $env:LARP_FRAME_LOG = Join-Path $logs 'frames.csv' }
# (local) -ShaderSave: every shader the run uses, as the console gave it (.cdxil) and as translated (.dxil), into
# shader-save\ beside this package, for working on the heaviest ones offline.
if ($ShaderSave) { $env:LARP_SHADER_SAVE = Join-Path $here 'shader-save' }
# (local) -Live (series-x-live.cmd): live controls in the live folder, for finding the shader behind a broken look
# while playing: a file named dump lists the next half second's draws in drawn.txt, and skip.txt (shader hashes)
# drops those draws, re-read every 300 ms. tools\live-names.py names the hashes from a -ShaderSave folder.
if ($Live) { $env:LARP_LIVE_DIR = Join-Path $here 'live' }
# (local) -Replace <folder>: replacement shaders from that folder instead of bin\shader-replace (LARP_SHADER_REPLACE;
# make it a full copy of bin\shader-replace plus the test shaders, it is read once per run). With -Live, a hash put
# in live\stock.txt flips that shader back to the translation while playing.
if ($Replace) { $env:LARP_SHADER_REPLACE = $Replace }
# -FgDump (series-x-fgdump.cmd): what frame generation is given, dumped into the fgdump folder (LARP_FG_DUMP). A file
# named "now" there dumps the next 4 frames; a file params.txt there changes what the generator is told, live.
if ($FgDump) { $env:LARP_FG_DUMP = Join-Path $here 'fgdump' }
# (local) -NativeF16: the console's half-precision math as native 16-bit shader ops (larp PR #759) instead of
# converting each half to and from 32-bit. Offline on the 17 heaviest shaders: f8425d3c -59% instructions,
# 71883e40 -21%, the phase 67 mesh shaders -11%. The shader cache keys on it: the first launch either way after a
# switch translates and compiles its shaders again (both sets stay cached after).
if ($NativeF16) { $env:LARP_SHADER_NATIVE_F16 = '1' }
# (local) -F16AB (series-x-f16ab.cmd, with -CardTimes): in one run, the 9 heaviest compute shaders switch between their normal and
# native-half versions at every card report ("card f16 ab:" lines say which), so both are timed at the same place
# and hour. Graphics shaders stay normal. Normal shaders come from the cache; the half versions are made each launch.
if ($F16AB) { $env:LARP_SHADER_NATIVE_F16 = 'ab' }
# (local) -HeapIndexAB (series-x-heapab.cmd): the heap buffer pass's look-up of watched ranges by index switched on
# and off every 10 s, each phase's fps logged ("heap pass index A/B phase"). Default: on.
if ($HeapIndexAB) { $env:LARP_HEAP_PASS_INDEX = 'ab' }
Set-Location $here
$args_ = @('run', "`"$title`"", '--execute')
if ($SeriesS) { $args_ += @('--console', 'series-s') }
if ($opt['stream_budget'] -ne 'default') { $args_ += @('--stream-budget', $opt['stream_budget']) }
$args_ += '--'
if (-not $Intro) { $args_ += '-skipToIIS' }
Write-Host "game: $title, as an Xbox Series $(if ($SeriesS) { 'S' } else { 'X' })"
Write-Host "ray reconstruction: $(if ($UseRR) { 'on' } else { 'off (DLSS SR)' })"
Write-Host "options.ini: $($opt['frame_rate']) frames a second, stream budget $($opt['stream_budget'])"
Write-Host "log:  $log"
$p = Start-Process -FilePath (Join-Path $bin 'larp.exe') -ArgumentList $args_ -NoNewWindow -PassThru `
    -RedirectStandardOutput $log -RedirectStandardError "$log.err"
$null = $p.Handle
$p.WaitForExit()
Get-Content "$log.err" | Add-Content $log
Remove-Item -LiteralPath "$log.err"
# (local) a diagnostic run's log is kept beside: logs\play-<when>-<what>.log
if ($CardTimes -or $SubmitAB -or $Timeline -or $FrameLog -or $HeapIndexAB) {
    $what = @(if ($CardTimes) { 'cardtimes' }; if ($FrameLog) { 'framelog' }; if ($Timeline) { 'timeline' };
              if ($SubmitAB) { 'swab' }; if ($NativeF16) { 'f16' }; if ($F16AB) { 'f16ab' }; if ($HeapIndexAB) { 'heapab' }; if ($UseRR) { 'rr' }) -join '-'
    Copy-Item -LiteralPath $log (Join-Path $logs "play-$(Get-Date -Format yyyyMMdd-HHmm)-$what.log")
    if ($env:LARP_FRAME_LOG -and (Test-Path $env:LARP_FRAME_LOG)) {
        Copy-Item -LiteralPath $env:LARP_FRAME_LOG (Join-Path $logs "frames-$(Get-Date -Format yyyyMMdd-HHmm)-$what.csv")
    }
}
Write-Host "exit $($p.ExitCode)"
exit $p.ExitCode

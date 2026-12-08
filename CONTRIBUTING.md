# contributing

PRs are welcome, including ones written with AI. Plenty of this repo was. But the bar is frontier level work, and the work gets checked, not the model name you put on it. If it reads like a small local model guessing, it gets closed without a long back and forth.

## the rules

1. **one change per PR.** If it changes behaviour, it goes behind a `LARP_*` switch so it can be turned off and A/B'd.
2. **prove you ran it.** Every PR needs the `larp` and `build` lines from the top of your `logs\play.log`. The `larp` line has to show your PR's commit (not `-dirty`, not `unknown`). Then:
   - **perf changes:** on vs off numbers from the same run, with the switch flipping every 10-20 s (see how `LARP_HEAP_PASS_INDEX=ab` does it), or same-save boots in A-B-B-A order. Separate play sessions don't count, because time of day and where you spawn swing fps more than most changes do.
   - **visual fixes:** before and after screenshots at the same spot and time of day, F9 panel visible.
   - **crash fixes:** the crash's log, and a run that gets past it.
3. **show the root cause.** What was wrong and how you know: log lines, counters, profiler output. "should fix it" isn't evidence.
4. **answer the questions in the PR template yourself.** They're about the code you touched. If the answers don't match the code, the PR gets closed.
5. **say what didn't work.** Most real fixes have a dead end or two. If yours went perfect first try, say how you checked.
6. **PR titles start with `lf:`** and then say what it does in plain words.
7. **no game files**, dumps, keys, saves, or anything that unlocks paid stuff (DLC, memberships).

## using AI

Claude Code, Codex, whatever, it's fine. Say which model or tool in the PR. Stuff that gets a PR closed fast:

- a confident root cause with nothing behind it
- function names, switches or log lines that don't exist
- "tested: yes" with no numbers
- one PR touching 30 files for a one line problem
- comments in the code talking to the reviewer

## building

```
set RUSTFLAGS=-C target-cpu=x86-64-v3
cargo build --release -p larp
```

Commit before you build your test exe so the `larp` log line shows a real commit.

## tools for testing

The launchers in `package\` pass these to `bin\launch.ps1`:

- `series-x-cardtimes.cmd`: GPU time per shader and render phase in the log (`card prog:` / `card phase:` lines). Costs some fps while on.
- `series-x-framelog.cmd`: every frame's time in `logs\frames.csv`.
- `series-x-timeline.cmd`: an event trace of the frame chain for 60 s, starting 90 s after you load in, in `logs\timeline.csv`.

All of them run without ray reconstruction, same as `series-x.cmd`. Logs from a test launcher get kept as `logs\play-<time>-<what>.log` so the next launch doesn't overwrite them.

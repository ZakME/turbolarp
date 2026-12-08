<!-- title: lf: what it does, in plain words. see CONTRIBUTING.md. -->

## what this changes

One change. The switch that turns it off: `LARP_...`

## why

What was wrong and how you showed it. Paste the log lines, counters or profiler output, don't just describe them.

## proof of run

The `larp` and `build` lines from the top of your `logs\play.log` (the `larp` line should show this PR's commit):

```
larp           ...
build          ...
```

Switch on vs off, and how you measured it (in-run A/B or same-save A-B-B-A boots):

| | fps | 1% low | other |
|---|---|---|---|
| off | | | |
| on | | | |

Visual changes: before/after screenshots, same spot, same time of day.

## questions about your change

Answer these from the code you touched, not in general.

1. What in this code path still has to run when your change kicks in, and what breaks if it doesn't?
2. What does your change assume stays true (an order, a lock, a lifetime, something a comment promises), and where is that guaranteed?
3. What did you try first that didn't work, or how did you check it worked the first time?

## tested on

GPU / driver / CPU / Windows build:

## written with

Model or tool used, or "by hand":

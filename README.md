# Vibration Trend Classification and Onset Estimation

[![Competition](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/3122004cang-ux/makefun-vibration-20261130/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/3122004cang-ux/makefun-vibration-20261130/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the [make.fun](https://make.fun) bounty
"Vibration Trend Classification and Onset Estimation" ($20, winner takes all).

## What it does

`main.py` reads one irregularly sampled vibration series and reports its
underlying trend plus the start of any lasting or temporary change:

- `sustained_rise` — the baseline keeps rising through the end
- `step_stable` — the baseline moves to a persistent higher plateau
- `spike_recovery` — a genuine multi-reading elevation that then recovers
- `no_change` — the baseline stays essentially unchanged
- `insufficient_data` — fewer than 15 active readings, an active span
  under 14 days, or a clear upward departure only at the very end

## How it works

Pure Python 3.13 standard library, deterministic, offline, no network.

1. Low inactive (floor) readings are separated from active readings by
   the largest ratio gap in the sorted values.
2. Isolated sensor glitches are flagged against their neighbours and
   excluded from the shape judgement (they still count as active).
3. A change-point scan on 7-reading binned medians proposes splits,
   including a spike-oriented candidate for elevations followed by an
   inactive gap.
4. Each split is confirmed against the rules (pre/post reading counts
   and spans, the new level genuinely above the old range).
5. The onset is found by walking back along the local slope from the
   split; steps and spikes use the mid-level crossing instead.
6. Step vs rise is decided by whether a single climb starting near the
   pre-change level covers most of the change within a few days or a
   few readings.

## Run

```sh
python3 main.py <input.json> <output.json>
```

Input is one JSON line, `{"timestamps": [...], "values": [...]}`.
Output is one JSON line, `{"label": ..., "onset_time": ...}`.
It also honours `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` for the
make.fun harness (one `.in` file per case, matching `.out` file).

## Verification

- 8/8 public dev examples pass.
- 22/22 synthetic stress cases pass (rises, steps, spikes, gaps,
  glitches, transients, rules A/B/C), plus a 10-seed sweep at 94%.
- 30000-point cases run in about 0.6 s, inside the 1.2 s cap.

## License

MIT — see `LICENSE`.

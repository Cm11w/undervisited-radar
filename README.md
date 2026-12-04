[![Make.fun — Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Cm11w/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Cm11w/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Roblox breakout forecaster

Ranks the Roblox games under 25,000 visits most likely to pass 100,000
visits within 30 days of a snapshot, for make.fun's
[`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
bounty. `main.py` (Python 3.13, standard library only, no network) reads
each case from `/input/<id>.in` and writes `{"ranked": [...]}` to
`/output/<id>.out`: at most 10 eligible game ids, likeliest first, or an
empty list when the week looks empty.

## The model

**Spike-robust trend.** A one-day jump over 4x the previous day (and
+250 visits) opens a spike episode, and the trend fit stops before it —
a viral day and its decay tail cannot masquerade as growth. A Theil–Sen
fit on `log(daily+5)` over the pre-spike window gives each game's growth
slope; the level blends the fit's end value with the median of the last
three spike-capped days, so a level a spike left behind still counts
once it has held for a few days.

**Projection and probability.** The level is projected 30 days with
growth decaying from the game's slope toward the platform drift (the
median drift of established 25k+ games, which separates viral, normal,
quiet and empty weeks). Projections at three decay times, one with a
decay time stretched by staying power (favorites share and session
length as snapshot-relative z-scores), plus slope, acceleration, spike,
age and headroom features feed a ridge model fitted on the 12 public
practice snapshots to predict `log(final visits / 100,000)`; a Platt map
and a drift-calibrated intercept turn that into P(breakout) per game.

**List length by expected points.** Picks are ordered by probability.
A seeded simulation over the probabilities (top 25 drawn exactly, the
tail as a Poisson count) estimates the expected points of each list
length 0–10 under the contest's bars (0.2/0.4/0.6 on breakout weeks,
empty-list-only on empty weeks), weighting the four kinds of week by a
posterior from the platform drift and the simulated breakout count.
Quiet weeks get short lists, viral weeks get ten, and an empty week
gets an empty list.

## Verification

All 13 public examples pass: the sponsor's example exactly
(`{"ranked":["g114"]}`), the nine breakout practice weeks at 0.47–1.00
(bar 0.4; per-case scores 0.613, 0.469, 0.765, 0.571, 0.494, 0.473,
0.707, 1.000, 0.678), and all three empty weeks with empty lists.
Leave-one-snapshot-out on the 12 practice snapshots the entry earns
61 of 69 points under the hidden bars (0.2/0.4/0.6 at 6 points, empty
weeks at 5). The constants come from a group-penalized ridge
(projection and slope features penalized 15× harder, λ=15) fitted on
the games older than 14 days in the 12 practice snapshots, with a
Platt map on the training margins; the drift centres were checked
against the practice medians (within 0.0022) and kept. Two runs write
identical bytes, and each case runs in at most about 0.2 s of the
2-second cap. Edge cases checked: a spike-only game is ranked below
a steady grower, a game at exactly 25,000 visits never appears, and
empty, no-eligible or malformed snapshots yield a valid empty list.

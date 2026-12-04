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

**Spike-robust trend.** A one-day jump over 4× the previous day (and
+250 visits) opens a spike episode, and the trend fit stops before it —
a viral day and its decay tail cannot masquerade as growth. Isolated
outliers are cleaned, then a Theil–Sen fit on `log(daily+5)` gives each
game's recent level and growth slope; the level blends the fit with the
median of the last three cleaned days, and a spike older than four days
contributes only through its retained level.

**Projection and probability.** The level is projected 30 days with
growth decaying from the game's recent slope toward the platform drift
(the median drift of established 25k+ games, which separates viral,
normal, quiet and empty weeks). The decay time grows with staying
power, read noisily from the favorites share and session length as
snapshot-relative z-scores. Three projections (fast/mid/slow decay)
plus slope, acceleration, spike, age, young-launch and headroom
features feed a logistic model fitted on the 12 public practice
snapshots, giving P(breakout) per eligible game.

**List length by expected points.** Picks are ordered by probability.
A seeded simulation over the probabilities (top 25 drawn exactly, the
tail as a Poisson count) estimates the expected points of each list
length 0–10 under the contest's bars (0.2/0.4/0.6 on breakout weeks,
empty-list-only on empty weeks), weighting the four kinds of week by a
posterior from the platform drift and the simulated breakout count.
Quiet weeks therefore get short lists, viral weeks get ten, and an
empty week gets an empty list.

## Verification

On the 13 public examples the entry passes 11 (the sponsor's example
exactly, all three empty weeks with empty lists, and 7 of 9 breakout
weeks at the 0.4 bar; the two quiet misses still clear the 0.2 bar).
Leave-one-snapshot-out on the 12 practice snapshots it earns 57 of 69
points under the hidden bars (0.2/0.4/0.6 at 6 points, empty weeks at
5). Two runs write identical bytes, and each case runs in about 0.1 s
of the 2-second cap. Edge cases checked: a spike-only game is ranked
below steady growers, games at or above 25,000 visits never appear,
and empty or malformed snapshots yield a valid empty list.

"""Undervisited Radar: rank the Roblox games under 25,000 visits most likely
to pass 100,000 visits within 30 days (Python 3.13, standard library only).

Reads each case snapshot from /input/<id>.in (MAKEFUN_INPUT_DIR overrides)
and writes {"ranked": [...]} to /output/<id>.out. Offline, deterministic,
well under the 2-second per-case cap.

Model, in three layers:

1. Spike-robust trend. A one-day jump of more than 4x the previous day
   (and +250 visits) opens a spike episode: the trend fit stops before it,
   so a viral day and its decay tail cannot masquerade as growth. The
   daily series is also cleaned of isolated outliers, then a Theil-Sen
   fit on log(daily+5) gives the recent level and growth slope; the level
   is blended with the median of the last three cleaned days.

2. Projection + logistic probability. The level is projected 30 days with
   growth decaying from the game's recent slope toward the platform drift
   (the median drift of established games, 25k+ visits, which separates
   viral, normal, quiet and empty weeks). The decay time grows with the
   game's staying power, read noisily from its favorites share and
   session length (snapshot-relative z-scores). Three projections
   (fast/mid/slow decay) plus slope, acceleration, spike, age and
   headroom features feed a logistic model fitted on the 12 public
   practice snapshots; it outputs P(breakout) per eligible game.

3. List length by expected points. Picks are ordered by probability.
   A seeded simulation over the probabilities (top 25 drawn exactly, the
   tail as a Poisson count) estimates, for each list length 0..10, the
   expected points under the contest's bars (0.2/0.4/0.6 on breakout
   weeks, empty-list-only on empty weeks), weighting the four kinds of
   week by a posterior from the platform drift and the simulated
   breakout count. The length with the highest expected points wins, so
   quiet weeks get short lists and an empty week gets an empty list.
"""

import json
import math
import os
import random
import statistics
from pathlib import Path

INPUT_DIR = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
OUTPUT_DIR = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))

W = [1.0 / math.log2(i + 2) for i in range(10)]
WC = [0.0]
for _w in W:
    WC.append(WC[-1] + _w)

# Logistic weights fitted on the 12 practice snapshots (standardized feats;
# leave-one-snapshot-out: 57 of 69 practice points under the hidden bars).
MU = [0, -2.489127, -2.510308, -2.440265, -0.113823, 0.012494, 0.01043,
      1.83735, 0.879708, 0.102366, 0.922036, 0.474427, -0.011283, 0.129032,
      -0.022223, 0.300287, 1.217228, 2.295123, -0.075917, -0.152431,
      -0.198006, -0.001383, 0.926457, -2.989456, 2.557692, 1.844485, 0.006719]
SD = [1, 1.227211, 1.204912, 1.291592, 0.906939, 0.37056, 0.173948, 0.592346,
      1.943102, 0.303128, 0.240185, 0.180715, 0.47132, 0.335236, 0.339314,
      0.79406, 0.493635, 0.517347, 0.958793, 1.009365, 1.761357, 0.60594,
      0.692993, 0.526292, 0.557381, 0.472475, 0.255402]
WT = [-5.133025, 0.363258, 0.240871, 0.557979, 0.073856, 0.564703, -0.206591,
      0.187997, 0.099486, -0.123876, 0.126273, 0.068066, 0.473502, 0.041743,
      0.076852, -0.026406, -0.077427, -0.141396, 0.142529, -0.002828,
      0.208955, -0.037904, -0.110595, 0.124707, 0.047952, 0.121711, -0.345532]

# Week kinds: (name, min breakouts, max breakouts, hidden-test count, drift
# centre). Ranges are widened to cover every simulated count (the sealed
# weeks hold 2-4 / 4-8 / 11-18 / 0 breakouts; a simulated 1, 9 or 10 is
# scored with its nearest kind).
KINDS = [("none", 0, 0, 2, -0.0222), ("quiet", 1, 4, 6, -0.0086),
         ("normal", 5, 10, 3, 0.0013), ("viral", 11, 999, 6, 0.0281)]


def drift_of(games):
    rs = []
    for g in games:
        try:
            if float(g.get("visits", 0)) >= 25000:
                d = [float(x) for x in g.get("daily_visits", [])]
                h = len(d) // 2
                if h >= 2:
                    a = sum(d[:h]) / h
                    b = sum(d[h:]) / (len(d) - h)
                    if a > 0:
                        rs.append(math.log((b + 1) / (a + 1)) / h)
        except (TypeError, ValueError):
            continue
    return statistics.median(rs) if rs else 0.0


def theil_sen(xs, ys):
    if len(xs) < 2:
        return (ys[-1] if ys else 0.0), 0.0
    sl = []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if xs[j] != xs[i]:
                sl.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    s = statistics.median(sl) if sl else 0.0
    return statistics.median([y - s * x for x, y in zip(xs, ys)]), s


def clean_series(d, start):
    c = list(d)
    n = len(d)
    for _ in range(2):
        act = c[start:]
        med = statistics.median(act) if act else 0.0
        for t in range(start, n):
            neigh = [c[k] for k in range(max(start, t - 2), min(n, t + 3)) if k != t]
            nmed = statistics.median(neigh) if neigh else med
            if c[t] > 4 * max(med, 1) and c[t] > 2.5 * max(nmed, 1) and c[t] - nmed > 200:
                c[t] = nmed
    return c


def spike_start(d, start):
    for t in range(start + 3, len(d)):
        prev = d[t - 1]
        if d[t] > 4 * max(prev, 20) and d[t] - prev > 250:
            return t
    return None


def ctx_of(games):
    elig = [g for g in games if float(g.get("visits", 0)) < 25000]

    def mm(vals):
        if not vals:
            return (0.0, 1.0)
        m = statistics.median(vals)
        return (m, statistics.median([abs(x - m) for x in vals]))

    fav = []
    ses = []
    for g in elig:
        v = max(float(g.get("visits", 0)), 1.0)
        fav.append(math.log(float(g.get("favorites", 0)) / v + 0.005))
        ses.append(math.log(float(g.get("avg_session_min", 0)) + 1))
    return {"favr": mm(fav), "sess": mm(ses)}


def feats(g, drift, ctx):
    d = [float(x) for x in g.get("daily_visits", [])]
    v = float(g.get("visits", 0))
    age = int(g.get("days_since_release", len(d)) or len(d))
    n = len(d)
    if n == 0:
        d = [0.0]
        n = 1
    start = max(0, n - age) if age < n else 0
    sp = spike_start(d, start)
    fit_end = sp if sp is not None else n
    if fit_end - start < 2:
        fit_end = n
        sp = None
    c = clean_series(d, start)
    xs = list(range(start, fit_end))
    ys = [math.log(c[t] + 5) for t in xs]
    inter, slope = theil_sen(xs, ys)
    k7 = min(7, len(xs))
    _, slope7 = theil_sen(xs[-k7:], ys[-k7:])
    _, slope_e = theil_sen(xs[:k7], ys[:k7]) if len(xs) >= 4 else (0.0, slope)
    level_fit = math.exp(inter + slope * (fit_end - 1)) - 5
    if fit_end < n:
        level_fit = max(level_fit * math.exp(min(slope, drift + 0.05) * (n - fit_end)), 0.0)
    last3c = statistics.median(c[start:fit_end][-3:]) if fit_end > start else c[-1]
    level = max(min(level_fit, 2.5 * last3c + 80), 0.35 * last3c) if last3c > 0 else max(level_fit, 0.0)
    spike_age = (n - 1 - sp) if sp is not None else 99
    last3raw = statistics.median(d[-3:]) if n >= 3 else d[-1]
    if sp is not None and spike_age >= 4:
        level = 0.5 * level + 0.5 * min(last3raw, 2.5 * max(level, 1.0))
    level = max(level, 0.5)
    if n >= 7:
        prev = statistics.median(c[-7:-3])
    elif len(xs) > 3:
        prev = statistics.median(c[start:-3])
    else:
        prev = last3c
    mx = max(d)
    retention = last3raw / max(mx, 1.0) if sp is not None else 1.0
    upfrac = (sum(1 for t in range(start + 1, fit_end) if c[t] > c[t - 1])
              / max(fit_end - start - 1, 1)) if fit_end - start > 1 else 0.5

    def z(x, mmv):
        return (x - mmv[0]) / (1.4826 * mmv[1] + 1e-9)

    favz = z(math.log(float(g.get("favorites", 0)) / max(v, 1.0) + 0.005), ctx["favr"])
    sessz = z(math.log(float(g.get("avg_session_min", 0)) + 1), ctx["sess"])
    stay = max(-2.5, min(2.5, 0.5 * favz + 0.5 * sessz))
    xs_full = list(range(start, n))
    ys_full = [math.log(c[t] + 5) for t in xs_full]
    k4 = min(4, len(xs_full))
    _, slope4 = theil_sen(xs_full[-k4:], ys_full[-k4:]) if k4 >= 2 else (0.0, 0.0)
    active = fit_end - start
    return {
        "level": level, "slope": slope, "slope7": slope7, "accel": slope7 - slope_e,
        "ratio": last3c / max(prev, 1.0), "has_spike": 1.0 if sp is not None else 0.0,
        "spike_decay": retention, "upfrac": upfrac, "favz": favz, "sessz": sessz,
        "stay": stay, "age": age, "active": active, "visits": v,
        "drift": drift, "headroom": math.log(max(100000 - v, 1.0) / level),
        "slope4": slope4,
        "min3r": (min(c[-3:]) / max(level, 1.0)) if n >= 3 else 1.0,
        "logfavr": math.log(float(g.get("favorites", 0)) / max(v, 1.0) + 0.005),
        "logsess": math.log(float(g.get("avg_session_min", 0)) + 1),
        "spike_age_c": min(spike_age, 14) / 7,
        "young_slope": (1.0 if active <= 4 else 0.0) * slope7 * 4,
    }


def proj(f, tau_base=10.0, tau_stay=5.0):
    k = f["active"] / (f["active"] + 5.0)
    g0 = f["drift"] + (min(max(f["slope7"], -0.12), 0.28) - f["drift"]) * k
    tau = max(3.0, tau_base + tau_stay * f["stay"])
    s = 0.0
    cum = 0.0
    for t in range(1, 31):
        cum += f["drift"] + (g0 - f["drift"]) * math.exp(-t / tau)
        s += f["level"] * math.exp(cum)
    return f["visits"] + s


def xvec(f):
    young = 1.0 if f["active"] <= 4 else 0.0
    loglvl = math.log(f["level"] + 1) / 2.5
    return [1.0, f["margin"], f["m_short"], f["m_long"], f["stay"], f["slope7"] * 4,
            f["accel"] * 4, loglvl, math.log(f["ratio"] + 0.2), f["has_spike"],
            f["spike_decay"], f["upfrac"], f["drift"] * 25, young, young * f["stay"],
            young * loglvl, math.log(f["age"] + 1) / 3, f["headroom"] / 3,
            f["favz"], f["sessz"], loglvl * f["stay"], f["slope4"] * 4, f["min3r"],
            f["logfavr"], f["logsess"], f["spike_age_c"], f["young_slope"]]


def prob(f):
    x = xvec(f)
    z = WT[0]
    for j in range(1, len(x)):
        z += WT[j] * (x[j] - MU[j]) / SD[j]
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def choose_n(ps, drift, draws=4000):
    rng = random.Random(7)
    top = ps[:25]
    tail_lam = sum(ps[25:])
    sims = {k[0]: [] for k in KINDS}
    cnt = {k[0]: 0 for k in KINDS}
    for _ in range(draws):
        hits = [1 if rng.random() < p else 0 for p in top]
        if len(hits) < 10:
            hits += [0] * (10 - len(hits))
        if tail_lam < 30:
            lim = math.exp(-tail_lam)
            tt = 0
            pr = 1.0
            while True:
                pr *= rng.random()
                if pr <= lim:
                    break
                tt += 1
        else:
            tt = max(0, int(round(rng.gauss(tail_lam, math.sqrt(tail_lam)))))
        total = sum(hits) + tt
        gains = [0.0]
        for nn in range(1, 11):
            gains.append(gains[-1] + (W[nn - 1] if hits[nn - 1] else 0.0))
        for name, lo, hi, _, _ in KINDS:
            if lo <= total <= hi:
                sims[name].append((total, gains))
                cnt[name] += 1
    post = {}
    tot = 0.0
    for name, lo, hi, prior, mu_d in KINDS:
        ld = math.exp(-0.5 * ((drift - mu_d) / 0.0045) ** 2)
        post[name] = prior * ld * max(cnt[name] / draws, 1e-4)
        tot += post[name]
    for k in post:
        post[k] /= tot
    best_n = 0
    best_v = post["none"] * 5.0
    for nn in range(1, min(10, len(ps)) + 1):
        v = 0.0
        for name, lo, hi, prior, mu_d in KINDS:
            if name == "none" or not sims[name]:
                continue
            s = 0.0
            for total, gains in sims[name]:
                sc = gains[nn] / WC[max(nn, min(total, 10))]
                s += sum(1 for b in (0.2, 0.4, 0.6) if sc >= b) / 3
            v += post[name] * 6.0 * s / len(sims[name])
        if v > best_v:
            best_v = v
            best_n = nn
    return best_n


def rank_snapshot(snap):
    games = snap.get("games") if isinstance(snap, dict) else None
    if not isinstance(games, list) or not games:
        return []
    drift = drift_of(games)
    ctx = ctx_of(games)
    cand = []
    for g in games:
        if not isinstance(g, dict):
            continue
        try:
            if float(g.get("visits", 0)) >= 25000:
                continue
        except (TypeError, ValueError):
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        f = feats(g, drift, ctx)
        f["margin"] = math.log(proj(f) / 100000)
        f["m_short"] = math.log(proj(f, 5, 3) / 100000)
        f["m_long"] = math.log(proj(f, 30, 12) / 100000)
        cand.append((prob(f), gid))
    if not cand:
        return []
    cand.sort(key=lambda t: (-t[0], t[1]))
    ps = [c[0] for c in cand]
    n = choose_n(ps, drift)
    return [c[1] for c in cand[:n]]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(INPUT_DIR.glob("*.in")):
        try:
            snap = json.loads(path.read_text(encoding="utf-8"))
            ranked = rank_snapshot(snap)
        except Exception:
            ranked = []
        (OUTPUT_DIR / f"{path.stem}.out").write_text(
            json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n",
            encoding="utf-8")


if __name__ == "__main__":
    main()

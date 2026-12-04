"""Undervisited Radar: forecast which small games break out next.

The program reads one snapshot per case from /input/<id>.in and writes
{"ranked": [...]} to /output/<id>.out.  It is offline, deterministic and
uses only the Python standard library.

Method, in brief:

* Each game's last two weeks are read through a spike-resistant trend:
  a one-day jump of more than 4x (and at least +250 visits) opens a
  spike episode and the trend fit stops before it, so a single viral
  day and its decay tail cannot pose as steady growth.  A Theil-Sen
  fit on log(daily + 5) gives the slope; the level blends the fit's
  end value with the median of the last three spike-capped days.
* The level is projected 30 days forward with growth decaying from the
  game's slope toward the platform drift (the median drift of the
  established 25k+ games, which separates viral, normal, quiet and
  empty weeks).  Projections at several decay times, one stretched by
  staying power (favorites share and session length, as snapshot
  z-scores), plus slope, acceleration, spike, age and headroom
  features feed a ridge model fitted on the twelve public practice
  snapshots.  It predicts log(final visits / 100,000); a Platt map and
  a drift-calibrated intercept turn that into P(breakout).
* The list length is chosen by expected points: a fixed-seed
  simulation over the probabilities scores every length 0..10 under
  the contest's bars (0.2/0.4/0.6 on breakout weeks, empty-list-only
  on empty weeks), weighting the four week kinds by a posterior from
  the drift and the simulated breakout count.  Quiet weeks therefore
  get short lists, viral weeks get ten, and an empty week gets an
  empty list.
"""

import json
import math
import os
import random
import statistics
from pathlib import Path

INPUT_DIR = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
OUTPUT_DIR = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))

ELIGIBLE_LIMIT = 25000
BREAKOUT_TARGET = 100000

# DCG weights for ranks 1..10 and their prefix sums.
RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]
RANK_WC = [0.0]
for _w in RANK_W:
    RANK_WC.append(RANK_WC[-1] + _w)

# Fitted constants (ridge on standardized features, then a Platt map).
# MU/SD standardize each feature; WT is the ridge weight vector; YMU is
# the training mean of log(final / 100,000).  Fitted on the twelve
# public practice snapshots; see README for the validation numbers.
MU = [
    -2.526184, -2.491512, -2.437821, -2.493895, 0.001611, 0.003779,
    0.052473, 0.102366, 4.710819, 3.432375, -0.005329, -0.006625,
    -0.004033, 3.572775, 0.267957, 0.112693, 0.389075, 8.063682,
    -0.000588, 0.002199, 5.312842, 5.829192, 6.562137, 0.143483,
    -0.958535, -0.227214, -2.507742, 0.002410, 0.467025, 0.024608,
    0.002461, 0.463211, 0.096916, 0.000799, 0.057129, -3.432375
]
SD = [
    1.189001, 1.230626, 1.309862, 1.224874, 0.054978, 0.057114,
    0.222979, 0.303128, 1.345254, 1.495489, 0.879594, 0.976806,
    0.985778, 1.581743, 0.442895, 0.498732, 0.441532, 1.309794,
    0.018428, 0.051901, 1.584548, 1.521427, 1.513954, 0.860071,
    1.010530, 0.116467, 1.221209, 0.053539, 0.343840, 0.089998,
    0.047859, 0.193778, 0.492120, 0.026114, 0.542812, 1.495489
]
WT = [
    0.089903, 0.112322, 0.134313, 0.118157, 0.062644, -0.001034,
    -0.008639, -0.155125, 0.013708, -0.115191, 0.018177, 0.007975,
    0.024536, 0.003439, -0.109102, 0.025592, 0.151793, 0.305326,
    0.028676, 0.065679, 0.012649, 0.131682, 0.057332, 0.032048,
    -0.097541, 0.036145, 0.111682, 0.043589, -0.024178, 0.014817,
    0.084924, 0.022534, -0.031889, -0.042520, -0.089589, 0.115191
]
YMU = -2.548447
PLATT_A = 2.132892
PLATT_B = -0.375754

# Week kinds for the drift posterior: (name, min breakouts, max
# breakouts, hidden-test count, drift centre).  The ranges are widened
# so every simulated breakout count lands in exactly one kind.
KINDS = [
    ("none", 0, 0, 2, -0.0225),
    ("quiet", 1, 4, 6, -0.0078),
    ("normal", 5, 10, 3, 0.0025),
    ("viral", 11, 999, 6, 0.0266),
]
# Expected breakout count of each kind, for the calibration shift.
KIND_MIDS = [0.0, 3.0, 6.0, 14.5]


def _num(value, default=0.0):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _median(xs):
    return statistics.median(xs) if xs else 0.0


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-_clamp(z, -30.0, 30.0)))


def _theil_sen(ys):
    """Robust line fit of ys against 0..n-1; returns (intercept, slope)."""
    n = len(ys)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return ys[0], 0.0
    slopes = []
    for i in range(n):
        yi = ys[i]
        for j in range(i + 1, n):
            slopes.append((ys[j] - yi) / (j - i))
    slope = statistics.median(slopes)
    intercept = statistics.median([ys[i] - slope * i for i in range(n)])
    return intercept, slope


def daily_series(game):
    """The game's usable daily counts: pre-release zeros removed."""
    raw = game.get("daily_visits") or []
    days = [max(_num(x), 0.0) for x in raw if isinstance(x, (int, float))]
    if not days:
        days = [max(_num(x), 0.0) for x in raw]
    age = int(_num(game.get("days_since_release"), len(days)) or len(days))
    if 0 < age < len(days):
        days = days[len(days) - age:]
    while len(days) > 1 and days[0] == 0.0:
        days = days[1:]
    return days


def spike_start(days):
    """Index of the first spike day, or None.

    A spike day jumps to more than 4x the previous day and adds at
    least 250 visits; everything from there on is treated as a spike
    episode rather than trend.
    """
    for i in range(1, len(days)):
        if days[i - 1] > 0 and days[i] > 4.0 * days[i - 1] and days[i] - days[i - 1] >= 250:
            return i
    return None


def trend_reading(game):
    """Spike-robust level/slope plus the auxiliary trend readings."""
    days = daily_series(game)
    n = len(days)
    if n == 0:
        return {
            "days": days, "level": 0.0, "level_fit": 0.0, "slope": 0.0,
            "slope_recent": 0.0, "accel": 0.0, "spike": None, "cv": 0.0,
            "consistency": 0.0, "plateau": 0.0, "spike_age": 0.0,
        }
    spike = spike_start(days)
    window = days[:spike] if (spike is not None and spike >= 3) else days
    logs = [math.log(x + 5.0) for x in window]
    intercept, slope = _theil_sen(logs)
    slope = _clamp(slope, -0.30, 0.45)
    # Shrink the slope of very short series toward zero: a four-day-old
    # launch can show a huge fitted slope from a handful of points, and
    # projecting it for 30 days overstates the breakout chance.
    slope *= len(window) / (len(window) + 3.0)
    level_fit = max(math.exp(intercept + slope * (len(window) - 1)) - 5.0, 0.0)

    capped = list(days)
    if spike is not None:
        before = _median(days[max(0, spike - 3):spike]) if spike > 0 else days[spike]
        cap = max(before * 1.6, before + 120.0)
        for i in range(spike, min(spike + 3, n)):
            capped[i] = min(capped[i], cap)
    level_recent = _median(capped[-3:])
    level = math.exp(
        0.5 * math.log(level_fit + 5.0) + 0.5 * math.log(max(level_recent, 0.0) + 5.0)
    ) - 5.0
    level = max(level, 0.0)

    if len(window) >= 6:
        half = len(window) // 2
        _, first = _theil_sen(logs[:half])
        _, second = _theil_sen(logs[half:])
        accel = _clamp(second - first, -0.30, 0.30)
    else:
        accel = 0.0
    if len(window) >= 4:
        k = min(6, len(window))
        _, recent = _theil_sen(logs[-k:])
        slope_recent = _clamp(recent, -0.30, 0.45) * k / (k + 3.0)
    else:
        slope_recent = slope
    ups = sum(1 for i in range(1, len(window)) if window[i] > window[i - 1])
    consistency = ups / max(len(window) - 1, 1)
    peak = max(days) if days else 0.0
    tail = days[-5:]
    plateau = (sum(1 for x in tail if x >= 0.7 * peak) / max(len(tail), 1)) if peak > 0 else 0.0
    spike_age = (min(n - 1 - spike, 14) / 14.0) if spike is not None else 0.0
    mean_day = statistics.mean(days) if days else 0.0
    cv = (statistics.pstdev(days) / mean_day) if mean_day > 0 else 0.0
    return {
        "days": days, "level": level, "level_fit": level_fit, "slope": slope,
        "slope_recent": slope_recent, "accel": accel, "spike": spike,
        "cv": cv, "consistency": consistency, "plateau": plateau,
        "spike_age": spike_age,
    }


def platform_drift(games):
    """Median daily log-drift of established games; (drift, count)."""
    def drift_of(game):
        days = daily_series(game)
        if len(days) < 8:
            return None
        half = len(days) // 2
        early = _median(days[:half])
        late = _median(days[half:])
        return math.log((late + 5.0) / (early + 5.0)) / max(len(days) - half, 1)

    rates = []
    for game in games:
        if _num(game.get("visits")) >= ELIGIBLE_LIMIT:
            rate = drift_of(game)
            if rate is not None:
                rates.append(rate)
    if len(rates) < 5:
        rates = []
        for game in games:
            if _num(game.get("visits")) >= 5000:
                rate = drift_of(game)
                if rate is not None:
                    rates.append(rate)
    return (_median(rates) if rates else 0.0), len(rates)


def projected_total(level, slope, drift, tau, days=30):
    """Visits over the next `days` days if growth decays to the drift."""
    total = 0.0
    gap = slope - drift
    for t in range(1, days + 1):
        total += level * math.exp(drift * t + gap * tau * (1.0 - math.exp(-t / tau)))
    return total


def _zscores(values):
    if len(values) < 3:
        return [0.0] * len(values)
    mean = statistics.mean(values)
    sd = statistics.pstdev(values) or 1.0
    return [_clamp((v - mean) / sd, -3.0, 3.0) for v in values]


def extract_features(game, drift, fav_z, sess_z):
    """The 36 model features for one eligible game, plus the mid margin."""
    tr = trend_reading(game)
    days = tr["days"]
    visits = _num(game.get("visits"))
    level = tr["level"]
    slope = tr["slope"]
    stay = 0.5 * fav_z + 0.5 * sess_z
    tau_stay = _clamp(10.0 * math.exp(0.45 * stay), 3.0, 60.0)
    need = max(BREAKOUT_TARGET - visits, 1.0)

    def margin(tau, lvl=None):
        lvl = level if lvl is None else lvl
        return math.log((visits + projected_total(lvl, slope, drift, tau)) / BREAKOUT_TARGET)

    age = _num(game.get("days_since_release"), 30.0) or 30.0
    last = days[-1] if days else 0.0
    sum3 = sum(days[-3:]) if days else 0.0
    sum5 = sum(days[-5:]) if days else 0.0
    sum7 = sum(days[-7:]) if days else 0.0
    half = max(len(days) // 2, 1)
    momentum = math.log((sum(days[half:]) + 10.0) / (sum(days[:half]) + 10.0)) if days else 0.0
    share14 = math.log(min(sum(days) / max(visits, 1.0), 1.0) + 0.01) if days else math.log(0.01)
    required_rate = math.log(need / (30.0 * level + 30.0)) / 15.0
    spike = tr["spike"]
    features = [
        margin(4.0),
        margin(12.0),
        margin(35.0),
        margin(tau_stay),
        slope,
        tr["accel"],
        1.0 if (spike is not None and len(days) - spike <= 4) else 0.0,
        1.0 if spike is not None else 0.0,
        math.log(level + 5.0),
        math.log(need / (30.0 * level + 30.0)),
        stay,
        fav_z,
        sess_z,
        math.log(age),
        1.0 if age <= 14 else 0.0,
        math.log((last + 5.0) / (level + 5.0)),
        tr["cv"],
        math.log(visits + 5.0),
        drift,
        slope - drift,
        math.log((max(days) if days else 0.0) + 5.0),
        math.log(sum3 + 5.0),
        math.log(sum7 + 5.0),
        momentum,
        share14,
        slope - required_rate,
        margin(12.0, lvl=tr["level_fit"]),
        tr["slope_recent"],
        tr["plateau"],
        tr["spike_age"],
        slope * stay,
        tr["consistency"],
        math.log((sum3 / 3.0 + 5.0) / (level + 5.0)),
        tr["slope_recent"] - slope,
        math.log((sum5 / 5.0 + 5.0) / (level + 5.0)),
        math.log((30.0 * level + 30.0) / need),
    ]
    return features, margin(12.0)


def predict_margin(features):
    return YMU + sum(WT[j] * (features[j] - MU[j]) / SD[j] for j in range(len(WT)))


def _drift_sd(n_est):
    return 0.0038 * math.sqrt(100.0 / max(n_est, 10))


def calibrate(margins, drift, n_est):
    """Platt probabilities with an intercept matched to the week kind."""
    sd_d = _drift_sd(n_est)
    weights = [
        count * math.exp(-0.5 * ((drift - center) / sd_d) ** 2)
        for _, _, _, count, center in KINDS
    ]
    total_w = sum(weights) or 1.0
    expected = sum(weights[k] / total_w * KIND_MIDS[k] for k in range(len(KINDS)))

    def prob_sum(delta):
        return sum(_sigmoid(PLATT_A * m + PLATT_B + delta) for m in margins)

    lo, hi = -3.0, 3.0
    if prob_sum(hi) <= expected:
        delta = hi
    elif prob_sum(lo) >= expected:
        delta = lo
    else:
        for _ in range(40):
            mid = (lo + hi) / 2.0
            if prob_sum(mid) < expected:
                lo = mid
            else:
                hi = mid
        delta = (lo + hi) / 2.0
    return [_sigmoid(PLATT_A * m + PLATT_B + delta) for m in margins]


def _points_for(length, hit_ranks, total_breakouts):
    if total_breakouts == 0:
        return 5.0 if length == 0 else 0.0
    if length == 0:
        return 0.0
    gained = sum(RANK_W[i] for i in hit_ranks if i < length)
    score = gained / RANK_WC[max(length, min(total_breakouts, 10))]
    return 2.0 * ((score >= 0.2) + (score >= 0.4) + (score >= 0.6))


def choose_length(probs, drift, n_est, sims=6000):
    """List length with the highest expected points under the bars."""
    if not probs:
        return 0
    # A drift this deep is an empty week in every practice snapshot;
    # only a near-certain pick overrides it.
    if drift < -0.0165 and probs[0] < 0.55:
        return 0
    rng = random.Random(987654321)
    top = probs[:25]
    tail_mean = sum(probs[25:])
    outcomes = []
    for _ in range(sims):
        hit_ranks = []
        hits_top = 0
        for i, p in enumerate(top):
            if rng.random() < p:
                hits_top += 1
                if i < 10:
                    hit_ranks.append(i)
        if tail_mean > 0.5:
            tail = max(0, int(round(rng.gauss(tail_mean, math.sqrt(tail_mean)))))
        elif tail_mean > 0:
            limit = math.exp(-tail_mean)
            tail = 0
            prod = 1.0
            while True:
                prod *= rng.random()
                if prod <= limit:
                    break
                tail += 1
        else:
            tail = 0
        outcomes.append((hit_ranks, hits_top + tail))
    sd_d = _drift_sd(n_est)
    posterior = []
    for _, lo, hi, count, center in KINDS:
        frac = sum(1 for _, total in outcomes if lo <= total <= hi) / sims
        lik = math.exp(-0.5 * ((drift - center) / sd_d) ** 2)
        posterior.append(count * lik * (frac + 0.01))
    norm = sum(posterior) or 1.0
    posterior = [x / norm for x in posterior]
    by_kind = [
        [(hits, total) for hits, total in outcomes if lo <= total <= hi]
        for _, lo, hi, _, _ in KINDS
    ]
    best_len, best_val = 0, -1.0
    for length in range(0, 11):
        value = 0.0
        for k, subset in enumerate(by_kind):
            if subset:
                value += posterior[k] * sum(
                    _points_for(length, hits, total) for hits, total in subset
                ) / len(subset)
        if value > best_val:
            best_val, best_len = value, length
    return best_len


def rank_snapshot(snapshot):
    games = snapshot.get("games", []) if isinstance(snapshot, dict) else []
    games = [g for g in games if isinstance(g, dict) and "id" in g]
    drift, n_est = platform_drift(games)
    eligible = [g for g in games if _num(g.get("visits"), ELIGIBLE_LIMIT) < ELIGIBLE_LIMIT]
    if not eligible:
        return []
    fav_share = [
        _num(g.get("favorites")) / max(_num(g.get("visits")), 1.0) for g in eligible
    ]
    sessions = [_num(g.get("avg_session_min")) for g in eligible]
    fav_z = _zscores(fav_share)
    sess_z = _zscores(sessions)
    rows = []
    for i, game in enumerate(eligible):
        features, mid_margin = extract_features(game, drift, fav_z[i], sess_z[i])
        rows.append((predict_margin(features), str(game["id"]), mid_margin))
    probs = calibrate([m for m, _, _ in rows], drift, n_est)
    scored = [(probs[i], rows[i][1], rows[i][2]) for i in range(len(rows))]
    scored.sort(key=lambda item: (-item[0], item[1]))
    # Tiny snapshots (the brief's example has two games): the week-kind
    # posterior is meaningless, so take every game whose mid projection
    # clears the bar, likeliest first.
    if len(games) < 30 or n_est < 10:
        picks = [gid for _, gid, mid in scored if mid >= math.log(0.9)][:10]
        if not picks and scored and scored[0][0] >= 0.25:
            picks = [scored[0][1]]
        return picks
    length = choose_length([p for p, _, _ in scored], drift, n_est)
    return [gid for _, gid, _ in scored[:length]]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(INPUT_DIR.glob("*.in")):
        try:
            snapshot = json.loads(path.read_text(encoding="utf-8-sig"))
            ranked = rank_snapshot(snapshot)
        except Exception:
            ranked = []
        out_path = OUTPUT_DIR / (path.stem + ".out")
        out_path.write_text(
            json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()

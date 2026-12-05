#!/usr/bin/env python3
"""Undervisited Radar: rank the games likeliest to reach 100,000 visits.

Approach
--------
For every eligible game (under 25,000 total visits) we estimate the
probability that its visits reach 100,000 within the 30 days after the
snapshot, with a small logistic model fitted on the kit's 12 practice
snapshots.  The features are:

  * recent level: mean of the last 3 (winsorized) daily counts;
  * growth: log-linear slope of the daily counts over the game's active
    days (days since release), shrunk toward flat for short histories,
    plus the recent-vs-early window growth factor;
  * spike discount: a single-day spike is capped at 3x the median day,
    and the max/median ratio enters as a negative feature;
  * staying power: favorites share and average session length
    (session length capped at 25 minutes);
  * need: how many days at the recent rate it would take to reach
    100,000 visits from the current total;
  * noise: residual scatter around the log-linear trend;
  * week drift: the median log-linear slope of the established
    (ineligible) games, which separates viral/normal/quiet weeks from
    weeks where nothing breaks out.

The expected number of breakouts is the sum of the probabilities.  When
the platform drift is clearly negative and the expected count is low,
the week is a no-breakout week and we answer with an empty list (the
only passing answer then).  Otherwise we output up to 10 ids, ranked by
probability, with the list length set to the expected breakout count so
a quiet week is not diluted by extra wrong picks.

Deterministic: no randomness, no network, standard library only.
Reads MAKEFUN_INPUT_DIR (default /input) and writes MAKEFUN_OUTPUT_DIR
(default /output), one *.out per *.in.
"""

import json
import math
import os
import sys

TARGET = 100000
ELIGIBLE_MAX = 25000
MAX_PICKS = 10

# Logistic model fitted on the kit's 12 practice snapshots.
# Feature order:
#   1, slope_eff*10, log(need), fav*10, log(sess capped at 25),
#   log(k), resid, drift*20, log(last3), log(growth), log(spike)
WEIGHTS = [
    -4.94622, 0.496531, -0.608515, 0.300123, 0.382798,
    -0.224084, -0.203481, 0.559491, 0.614716, 0.546646, -0.362887,
]
MEANS = [
    0.0, 0.082531, 6.8051, 0.524672, 2.443215,
    2.353294, 0.19751, -0.019808, 4.641882, 0.11695, 0.648472,
]
SDS = [
    1.0, 0.571951, 1.558236, 0.29847, 0.594932,
    0.62198, 0.101363, 0.374597, 1.528807, 0.673174, 0.798512,
]

# A week with median established-game slope below this, and a low
# expected breakout count, is treated as a no-breakout week.
DRIFT_EMPTY = -0.017
DRIFT_EMPTY_MAX_EXPECTED = 4.0
MIN_PROB = 0.05


def _num(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _daily_counts(game):
    raw = game.get("daily_visits") or []
    out = []
    for value in raw:
        try:
            out.append(max(0, int(float(value))))
        except (TypeError, ValueError):
            out.append(0)
    return out


def _series_stats(daily, days_since_release):
    """Slope, noise, level and spike statistics of a game's daily counts.

    Only the days since release carry signal; earlier days are 0 by
    construction.  A single-day spike is winsorized at 3x the median.
    """
    n = len(daily)
    if n == 0:
        return 0.0, 0.25, 0.0, 1.0, 1.0, 0
    k = min(max(1, int(days_since_release)), n)
    act = daily[-k:]
    nonzero = sorted(v for v in act if v > 0)
    med = nonzero[len(nonzero) // 2] if nonzero else 0
    cap = 3 * med if med else 0
    w = [min(v, cap) if cap else v for v in act]
    m = len(w)
    xs = range(m)
    ys = [math.log(max(1, v)) for v in w]
    mx = sum(xs) / m
    my = sum(ys) / m
    den = sum((x - mx) ** 2 for x in xs)
    slope = 0.0
    if den:
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    if m >= 3:
        resid = math.sqrt(
            sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys)) / m
        )
    else:
        # Too few points to judge noise; assume a noisy short history.
        resid = 0.35
    recent = sum(w[-3:]) / min(3, m)
    early = sum(w[:3]) / min(3, m)
    growth = recent / max(1.0, early)
    spike = (max(act) / med) if med else 1.0
    return slope, resid, recent, growth, spike, k


def _probability(game, drift):
    daily = _daily_counts(game)
    visits = game.get("visits")
    if visits is None:
        visits = sum(daily)
    visits = max(0, int(_num(visits, sum(daily))))
    favorites = max(0, int(_num(game.get("favorites"), 0)))
    sess = _num(game.get("avg_session_min"), 0.0)
    days = max(1, int(_num(game.get("days_since_release"), len(daily) or 1)))
    slope, resid, recent, growth, spike, k = _series_stats(daily, days)
    slope_eff = slope * k / (k + 4.0)
    need = (TARGET - visits) / max(1.0, recent)
    fav_ratio = favorites / max(1, visits)
    raw = [
        1.0,
        slope_eff * 10.0,
        math.log(max(1.0, need)),
        fav_ratio * 10.0,
        math.log(max(0.5, min(25.0, sess))),
        math.log(max(1, k)),
        resid,
        drift * 20.0,
        math.log(max(1.0, recent)),
        math.log(max(0.05, growth)),
        math.log(max(1.0, spike)),
    ]
    logit = 0.0
    for weight, value, mean, sd in zip(WEIGHTS, raw, MEANS, SDS):
        logit += weight * (value - mean) / sd
    logit = max(-30.0, min(30.0, logit))
    return 1.0 / (1.0 + math.exp(-logit))


def _drift(games):
    """Median daily-growth slope of the established (>=25k) games."""
    slopes = []
    for game in games:
        daily = _daily_counts(game)
        visits = game.get("visits")
        if visits is None:
            visits = sum(daily)
        if _num(visits, 0) < ELIGIBLE_MAX:
            continue
        days = max(1, int(_num(game.get("days_since_release"), len(daily) or 1)))
        slope, _, _, _, _, _ = _series_stats(daily, days)
        slopes.append(slope)
    if not slopes:
        return 0.0
    slopes.sort()
    return slopes[len(slopes) // 2]


def rank(snapshot):
    games = snapshot.get("games") or []
    if not isinstance(games, list):
        return []
    drift = _drift(games)
    scored = []
    for game in games:
        if not isinstance(game, dict):
            continue
        daily = _daily_counts(game)
        visits = game.get("visits")
        if visits is None:
            visits = sum(daily)
        if _num(visits, 0) >= ELIGIBLE_MAX:
            continue
        gid = game.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        scored.append((gid, _probability(game, drift)))
    if not scored:
        return []
    expected = sum(prob for _, prob in scored)
    if drift < DRIFT_EMPTY and expected < DRIFT_EMPTY_MAX_EXPECTED:
        return []
    count = max(1, min(MAX_PICKS, int(round(expected))))
    scored.sort(key=lambda item: (-item[1], item[0]))
    picks = [gid for gid, prob in scored[:count] if prob >= MIN_PROB]
    if not picks:
        picks = [scored[0][0]]
    return picks


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        try:
            with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
                snapshot = json.load(fh)
        except (OSError, ValueError):
            snapshot = {}
        try:
            picks = rank(snapshot if isinstance(snapshot, dict) else {})
        except Exception:
            picks = []
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

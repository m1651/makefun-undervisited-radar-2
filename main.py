#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot (/input/<id>.in) and writes a ranked shortlist of at most
10 eligible game ids (/output/<id>.out).

Method: every eligible game (visits < 25,000) gets 14 shape features from its
14-day history (recent level, log-linear growth, fit residuals, favorites
share, session length, age, spike size, a 30-day exponential projection, ...).
Six of those features are also expressed as within-snapshot percentile ranks,
which makes the model robust to the week type. Two small linear models fitted
on the kit's 12 public practice snapshots score each game -- a logistic model
for "will it break out" and a ridge model for the log of its 30-day gain --
and the games are ranked by the average of the two models' rank positions.

The week type is read off the established games (>= 25,000 visits): when the
whole platform drifts down, almost nothing breaks out, so the program answers
with an empty list; when the platform drifts up sharply, it is a viral week
and a full list of 10 is warranted; in between it names only its top 3, since
a short list scores far better than a long one when only a few games break out.

The fitted weights below come from the 12 practice snapshots shipped in the
kit (their outcomes are public). The program is deterministic: no randomness,
no network, no clock reads.
"""

import json
import math
import os
import sys

# --- fitted on the kit's 12 practice snapshots (see module docstring) ---
MU = [4.750243, 0.016294, 0.218736, 0.052467, 13.89871, 3.572775, 8.059432,
      2.145991, 2.070771, 1.557994, 4.722762, 0.010575, 0.095484, 0.240648,
      0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
SD = [1.56017, 0.101134, 0.212211, 0.029847, 7.748136, 1.581743, 1.316321,
      2.686022, 2.740095, 7.740784, 1.532383, 0.299681, 0.293882, 0.441594,
      0.290169, 0.290169, 0.290169, 0.290169, 0.290169, 0.290169]
LOG_W = [0.146604, 0.235171, -0.55192, 0.123671, -0.012772, 0.062045,
         -0.020388, -0.018428, -0.175966, -0.027932, 0.290835, 0.039852,
         -0.193924, 0.310207, 0.23139, 0.064397, 0.240146, 0.166595,
         0.033352, 0.328893]
LOG_B0 = -4.068109
RIDGE_W = [-0.023864, 0.286405, -0.576218, 0.004935, -0.060761, 0.147159,
           -0.144234, 0.239587, 0.090151, -0.05474, 1.847487, 0.126558,
           -0.276156, -0.073076, -0.281003, 0.075341, 0.045736, 0.123086,
           -0.012258, 0.146429]
RIDGE_B0 = 8.00947

PCT_IDX = [0, 1, 3, 4, 9, 10]  # features also used as within-week percentiles


def shape_features(game):
    """Fourteen numbers describing one game's 14-day history."""
    series = game.get("daily_visits") or []
    age = game.get("days_since_release", 14)
    try:
        age = int(age)
    except (TypeError, ValueError):
        age = 14
    active = max(1, min(age, len(series)))
    days = series[-active:]
    n = len(days)
    if n == 0:
        return None
    xs = list(range(n))
    logs = [math.log(v if v > 1 else 1) for v in days]
    xm = sum(xs) / n
    ym = sum(logs) / n
    denom = sum((x - xm) ** 2 for x in xs) or 1.0
    slope = sum((x - xm) * (y - ym) for x, y in zip(xs, logs)) / denom
    fitted = [ym + slope * (x - xm) for x in xs]
    rmse = math.sqrt(sum((y - p) ** 2 for y, p in zip(logs, fitted)) / n)
    recent = days[-3:]
    level = sum(recent) / len(recent)
    earlier = days[:-3]
    prev_mean = sum(earlier) / len(earlier) if earlier else 0.0
    if prev_mean > 0:
        growth = level / prev_mean
    else:
        growth = 9.0 if level > 0 else 0.0
    visits = game.get("visits", 0) or 0
    fav_share = (game.get("favorites", 0) or 0) / visits if visits else 0.0
    fit_last = math.exp(ym + slope * (n - 1 - xm))
    # slope of just the last three days
    tail = days[-3:]
    tail_slope = 0.0
    if len(tail) >= 2:
        tx = list(range(len(tail)))
        ty = [math.log(v if v > 1 else 1) for v in tail]
        txm = sum(tx) / len(tx)
        tym = sum(ty) / len(ty)
        tden = sum((x - txm) ** 2 for x in tx) or 1.0
        tail_slope = sum((x - txm) * (y - tym)
                         for x, y in zip(tx, ty)) / tden
    # 30-day projection: keep growing at the fitted log slope, capped
    rate = max(-0.05, min(0.30, slope))
    projected = 0.0
    pace = fit_last
    for _ in range(30):
        projected += pace
        pace *= (1.0 + rate)
    return [
        math.log1p(level),                       # recent daily level
        slope,                                   # log-linear daily growth
        rmse,                                    # noisiness of the fit
        fav_share,                               # favorites per visit
        float(game.get("avg_session_min", 0) or 0),  # session length
        math.log(age if age > 0 else 1),         # age in days
        math.log(visits if visits > 0 else 1),   # total visits so far
        min(growth, 9.0),                        # recent vs earlier level
        max(days) / level if level > 0 else 0.0,  # spike size
        (visits + projected) / 100000.0,         # projected share of 100k
        math.log1p(fit_last),                   # fitted level on the last day
        tail_slope,                              # last-three-days slope
        1.0 if active <= 3 else 0.0,            # brand-new launch
        math.log1p(level) * max(slope, 0.0),    # level x growth interaction
    ]


def platform_drift(games):
    """Last-3-days over first-3-days total visits of established games."""
    big = [g for g in games if (g.get("visits", 0) or 0) >= 25000]
    if not big:
        return 1.0
    width = min(len(g.get("daily_visits") or []) for g in big)
    if width < 6:
        return 1.0
    totals = [0.0] * width
    for g in big:
        for i, v in enumerate((g.get("daily_visits") or [])[:width]):
            totals[i] += v
    early = sum(totals[:3]) / 3.0
    late = sum(totals[-3:]) / 3.0
    if early <= 0:
        return 1.0
    return late / early


def rank_positions(scores):
    """Rank 0 = best (highest score); ties broken by position for stability."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    ranks = [0] * len(scores)
    for rank, i in enumerate(order):
        ranks[i] = rank
    return ranks


def pick_ids(snapshot):
    games = snapshot.get("games") or []
    eligible = [g for g in games if (g.get("visits", 0) or 0) < 25000]
    feats = []
    ids = []
    for g in eligible:
        f = shape_features(g)
        if f is not None:
            feats.append(f)
            ids.append(str(g.get("id")))
    if not ids:
        return []
    # No signal at all (every eligible game has zero recent visits): any
    # ranking would be arbitrary, and an arbitrary pick can only lose points
    # in a week where nothing breaks out, so answer with an empty list.
    best_level = 0.0
    for g in eligible:
        series = g.get("daily_visits") or []
        if series:
            best_level = max(best_level, sum(series[-3:]) / len(series[-3:]))
    if best_level <= 0:
        return []
    count = len(ids)
    # within-snapshot percentile ranks for the chosen features
    for k, j in enumerate(PCT_IDX):
        order = sorted(range(count), key=lambda i: feats[i][j])
        for rank, i in enumerate(order):
            feats[i].append(rank / (count - 1) if count > 1 else 0.5)
    # standardise, then score with both fitted models
    log_scores = []
    ridge_scores = []
    for f in feats:
        z = [(x - mu) / sd for x, mu, sd in zip(f, MU, SD)]
        raw = LOG_B0 + sum(w * v for w, v in zip(LOG_W, z))
        raw = max(-30.0, min(30.0, raw))
        log_scores.append(1.0 / (1.0 + math.exp(-raw)))
        ridge_scores.append(RIDGE_B0 + sum(w * v for w, v in zip(RIDGE_W, z)))
    combined = [0.5 * a + 0.5 * b for a, b in
                zip(rank_positions(log_scores), rank_positions(ridge_scores))]
    order = sorted(range(count), key=lambda i: (combined[i], ids[i]))
    drift = platform_drift(games)
    if drift < 0.90:
        limit = 0    # platform shrinking: a week where nothing breaks out
    elif drift >= 1.15:
        limit = 10   # viral week: many breakouts, take a full list
    else:
        limit = 3    # quiet/normal week: a short list scores far better
    return [ids[i] for i in order[:limit]]


def find_case():
    """Locate the snapshot to read and where to write the answer."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    in_dir = "/input"
    out_dir = "/output"
    names = sorted(os.listdir(in_dir)) if os.path.isdir(in_dir) else []
    ins = [n for n in names if n.endswith(".in")]
    if ins:
        stem = ins[0][:-3]
        return os.path.join(in_dir, ins[0]), os.path.join(out_dir, stem + ".out")
    if len(sys.argv) >= 2:
        stem = os.path.splitext(os.path.basename(sys.argv[1]))[0]
        return sys.argv[1], os.path.join(out_dir, stem + ".out")
    raise SystemExit("no input snapshot found under /input")


def main():
    in_path, out_path = find_case()
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = pick_ids(snapshot)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()

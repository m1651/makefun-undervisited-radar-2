# Undervisited Radar

[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/m1651/makefun-undervisited-radar-2/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/m1651/makefun-undervisited-radar-2/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster for the make.fun bounty **"Undervisited Radar: Rank the
Next Roblox Breakout"**. Given one JSON snapshot of Roblox game records, it
writes a ranked shortlist of the games under 25,000 total visits most likely
to pass 100,000 visits within the following 30 days.

## How it works

Each eligible game is described by 14 shape features drawn from its 14-day
history: its recent daily level, its log-linear growth rate, how noisy that
fit is, its favorites share, its average session length, its age, a
recent-vs-earlier growth ratio, its spike size, a 30-day exponential
projection of its daily visits, and a few interactions. Six of those features
are also expressed as percentile ranks inside the snapshot, so the ranking
holds up across quiet, normal and viral weeks.

Two small linear models, both fitted on the kit's 12 public practice
snapshots (whose outcomes ship with the kit), score every game: a logistic
model for "will it break out" and a ridge model for the log of its 30-day
gain. Games are ranked by the average of the two models' rank positions.

The week type is read off the established games (25,000 visits or more):
their platform-wide drift over the 14 days tells the program how many picks
to make. When the platform drifts down, almost nothing breaks out, so it
answers with an empty list; on a sharp upward drift (a viral week) it names
a full list of 10; in between it names only its top 3, because a short list
scores far better than a long one when only two or three games break out.

On the kit's 12 practice snapshots this scores 7.6 in total (leave-one-week-
out: 7.5), passing 8 of the 12 at the 0.4 bar, including all three weeks
where nothing broke out.

## Running it

The program reads `/input/<id>.in` and writes `/output/<id>.out` (paths can
also be passed as arguments):

```sh
python3 main.py
python3 main.py /input/p01.in /tmp/p01.out
```

It needs only the Python standard library, is fully deterministic, and makes
no network access. The answer is JSON: `{"ranked": ["g123", ...]}` with at
most 10 ids, or an empty list when the week looks like a no-breakout week.

## Files

- `main.py` — the forecaster (the whole entry)
- `LICENSE` — MIT

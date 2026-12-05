# Undervisited Radar

Entry for the make.fun competition "Undervisited Radar: Rank the Next Roblox Breakout".

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/sata333/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/sata333/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

## Approach

`main.py` (Python 3.13, standard library only, deterministic) scores every
eligible game (under 25,000 visits) with a small logistic model fitted on
the kit's 12 practice snapshots, estimating the probability that the game
reaches 100,000 visits within 30 days after the snapshot.

Per game it uses the recent daily level, the log-linear growth slope over
its active days (shrunk toward flat for short histories), the recent-vs-early
growth factor, a spike discount (single-day spikes are winsorized and
penalised), staying-power signals (favorites share, session length), how
many days at the recent rate it would take to reach 100,000, and the
noise around the trend. The platform-wide drift — the median growth slope
of the established games — classifies the week kind: when drift is clearly
negative and the expected breakout count is low, the answer is an empty
list, the only passing answer for a no-breakout week. Otherwise the list
length matches the expected number of breakouts (up to 10), ranked by
breakout probability, so quiet weeks are not diluted by extra wrong picks.

## Run

```sh
MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
```

## Local results

On the kit's 13 public examples the entry passes 11 of 13 at the 0.4 bar
(ex1 plus 10 of the 12 practice snapshots, including empty lists on all
three no-breakout weeks). The two misses are quiet weeks scoring 0.23 and
0.39, which still clear the 0.2 bar.

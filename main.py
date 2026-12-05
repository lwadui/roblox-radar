#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out: at most 10 eligible game ids (visits < 25,000) most
likely to pass 100,000 visits within 30 days, likeliest first.

Method
------
1. Per-game breakout probability from a logistic regression fitted on the
   12 public practice snapshots (1,453 eligible games, 68 breakouts).
   Features use only snapshot data: sustained-growth log slopes (last 7 /
   all 14 / last 3 nonzero days, shrunk when few nonzero days), early-vs-
   late acceleration, level of the median
   last-3 nonzero days and of the last day versus the daily visits still
   needed to reach 100,000, favorites rate, average session length, log
   age, spike ratio, last-day change, and week context (platform drift
   and the median growth slope of established games).
   Games older than 59 days never broke out in practice, so they are
   excluded outright.
2. List length 0-10 is chosen by Monte-Carlo: breakout sets are sampled
   from the fitted probabilities (fixed seed, deterministic) and the
   length with the highest expected nDCG-style score wins. A quiet week
   therefore gets a short list; a week whose established games are
   shrinking (median slope below -0.015) gets an empty list, because in
   practice every such week had no breakout at all; a week with a rising
   platform never gets an empty list.

Standard library only, deterministic, ~0.1 s per snapshot.
"""

import json
import math
import os
import random
import sys

# Fitted weights (logistic regression, features standardised with MU/SD).
MU = [0.01101, 0.007997, 0.004382, 0.004489, -2.740787, -2.728921,
      -3.079897, 13.892085, 2.56857, 0.556432, 0.163111, 0.200026,
      -0.000869]
SD = [0.078173, 0.09139, 0.120245, 0.142267, 1.244582, 1.262519,
      0.595623, 7.806507, 1.039654, 0.639661, 0.668771, 0.165426,
      0.019003]
W = [1.405506, 0.449641, -0.313612, -0.573337, 0.792494, 0.817058,
     0.730055, 0.224756, 0.481117, -0.94558, 0.613893, -0.157293,
     1.053165]
B = -5.529278

MAX_AGE_DAYS = 59          # no practice breakout was older than this
NONE_WEEK_MED_SLOPE = -0.015  # below this, practice weeks had no breakout
RISE_DRIFT = 0.02          # a rising platform never gets an empty list
MC_SAMPLES = 2000
MC_SEED = 12345
RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]


def log_slope(days):
    """Log-linear slope of daily visits over the nonzero days.

    Returns (slope, n_nonzero); a slope from only a few nonzero days is
    a launch ramp, not sustained growth, so callers shrink it.
    """
    pts = [(i, math.log(v)) for i, v in enumerate(days) if v > 0]
    n = len(pts)
    if n < 2:
        return 0.0, n
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0, n
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den, n


def shrink(slope, n):
    return slope * n / (n + 3.0)


def week_context(games):
    """Platform drift and the median growth slope of established games.

    drift is log(last-half total / first-half total) of daily visits
    across all games; med_est is the median log slope of games with
    25,000+ visits. Both shift every game's odds up or down.
    """
    first = last = 0
    est = []
    for g in games:
        d = g["daily_visits"]
        h = len(d) // 2
        first += sum(d[:h])
        last += sum(d[h:])
        if g["visits"] >= 25000:
            s, n = log_slope(d)
            if n >= 5:
                est.append(s)
    drift = math.log((last + 1.0) / (first + 1.0))
    est.sort()
    med = est[len(est) // 2] if est else 0.0
    return drift, med


def features(g, drift, med_est):
    d = g["daily_visits"]
    visits = g["visits"]
    daily_need = max(100000 - visits, 1) / 30.0
    nz = [v for v in d if v > 0]
    s14, n14 = log_slope(d)
    s7, n7 = log_slope(d[-7:])
    s3, n3 = log_slope(d[-3:])
    s_first, _ = log_slope(d[:7])
    s_last, _ = log_slope(d[7:])
    tail = nz[-3:]
    med3 = sorted(tail)[len(tail) // 2] if tail else 0
    med_all = sorted(nz)[len(nz) // 2] if nz else 0
    mx = max(d) if d else 0
    last = d[-1] if d else 0
    prev = d[-2] if len(d) >= 2 else 0
    fav = g["favorites"] / max(visits, 1)
    return [
        shrink(s14, n14),
        shrink(s7, n7),
        shrink(s3, n3),
        s_last - s_first,
        math.log((med3 + 1.0) / daily_need),
        math.log((last + 1.0) / daily_need),
        math.log(fav + 0.001),
        g["avg_session_min"],
        math.log(max(g["days_since_release"], 1)),
        math.log(mx / med_all) if med_all else 0.0,
        max(min((last - prev) / (prev + 1.0), 3.0), -2.0),
        drift,
        med_est,
    ]


def breakout_prob(feat):
    z = B
    for w, x, mu, sd in zip(W, feat, MU, SD):
        z += w * (x - mu) / sd
    z = max(min(z, 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-z))


def expected_scores(probs):
    """Expected nDCG-style score of each list length 0..10.

    Breakout sets are Monte-Carlo sampled from the probabilities
    (fixed seed, so two runs write identical bytes).
    """
    rng = random.Random(MC_SEED)
    exp = [0.0] * 11
    for _ in range(MC_SAMPLES):
        hit = [i for i, p in enumerate(probs) if rng.random() < p]
        t = min(len(hit), 10)
        hit_set = set(hit)
        for length in range(11):
            den = sum(RANK_W[:max(length, t)])
            if den == 0:
                exp[length] += 1.0 if not hit_set else 0.0
                continue
            num = sum(RANK_W[i] for i in range(length) if i in hit_set)
            exp[length] += num / den
    return [e / MC_SAMPLES for e in exp]


def choose_length(probs, drift, med_est):
    """Best list length; empty list for a week with no breakout signal."""
    if med_est < NONE_WEEK_MED_SLOPE:
        return 0
    exp = expected_scores(probs)
    best = max(range(11), key=lambda L: (exp[L], -L))
    if best == 0 and drift > RISE_DRIFT:
        best = max(range(1, 11), key=lambda L: (exp[L], -L))
    return best


def rank(snapshot):
    games = snapshot["games"]
    drift, med_est = week_context(games)
    cand = [g for g in games
            if g["visits"] < 25000 and g["days_since_release"] <= MAX_AGE_DAYS]
    if not cand:
        return []
    probs = [breakout_prob(features(g, drift, med_est)) for g in cand]
    order = sorted(range(len(cand)), key=lambda i: -probs[i])
    length = choose_length([probs[i] for i in order], drift, med_est)
    return [cand[i]["id"] for i in order[:length]]


def main():
    # The grader mounts the case input and output directories and names
    # them in the environment (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR):
    # on the process driver those are host directories, in a container
    # they are /input and /output themselves.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(sys.argv) > 1:
        in_path = sys.argv[1]
    else:
        ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        in_path = os.path.join(in_dir, ins[0])
    case_id = os.path.splitext(os.path.basename(in_path))[0]
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank(snapshot)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + ".out"), "w",
              encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()

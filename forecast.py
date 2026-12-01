"""
StatterGram projections (NBA).

For a player's next game, the projected average for each stat is

    form  x  opponent defense  x  home/away  x  history vs that opponent

- Form: this season's games, weighted toward recent ones, blended with last
  season's average (worth `kprior` games) so early-season numbers are steadier.
- Opponent defense: how much that team allows compared with what the same
  players usually produce, shrunk toward "average" when it has played few games.
- Home/away: the league-wide home and away effect for that stat.
- History vs opponent: past games against that team (this season and the
  cached past seasons), each compared with that season's average, shrunk
  toward "no effect" because there are few of them.

Chances of reaching each mark come from a negative binomial distribution with
that average and the player's own game-to-game spread.

All the dials live in PARAMS. `python update_site.py --tune` searches for the
best values on this season's real games (each projected only from earlier
games) and saves them to forecast_params.json, which the nightly update uses.
"""

import json
import math
from collections import defaultdict
from pathlib import Path

# game record: [MM-DD, opp, H/A, min, pts, ast, reb, blk, stl, 3pm]
BASE = {"pts": 4, "ast": 5, "reb": 6, "blk": 7, "stl": 8, "tpm": 9}
DERIVED = {"pr": ("pts", "reb"), "pa": ("pts", "ast"), "pra": ("pts", "reb", "ast")}
STATS = list(BASE) + list(DERIVED)
MARKS = {"pts": [10, 15, 20, 25, 30, 35, 40, 45, 50], "ast": [2, 4, 6, 8, 10, 12],
         "reb": [2, 4, 6, 8, 10, 12], "blk": [1, 2, 3, 4, 5, 6], "stl": [1, 2, 3, 4, 5, 6],
         "tpm": [1, 2, 3, 4, 5, 6], "pr": [15, 20, 25, 30, 35, 40, 45, 50],
         "pa": [15, 20, 25, 30, 35, 40, 45, 50], "pra": [20, 25, 30, 35, 40, 45, 50, 55, 60]}

INF = 1e9
PARAMS = {
    "hl": 8,          # half-life in games for recent form (0 = every game counts the same)
    "kprior": 0,      # last season's average counts as this many games
    "kopp": 8,        # team games before the opponent factor counts half (INF = off)
    "kh2h": 10,       # past games vs the opponent before history counts half (INF = off)
    "wloc": 1,        # 1 = use home/away effect, 0 = ignore it
    "uncert": 2.0,    # extra spread for uncertainty in the average itself
    "dmul": 1.0,      # scales the game-to-game spread
    "kdisp": 10,      # games before a player's own spread counts half
}
MIN_GAMES = 5         # games this season before a player gets a projection
PARAMS_FILE = Path(__file__).resolve().parent / "forecast_params.json"


def load_params() -> dict:
    p = dict(PARAMS)
    try:
        p.update({k: v for k, v in json.loads(PARAMS_FILE.read_text(encoding="utf-8")).items() if k in PARAMS})
    except (OSError, ValueError):
        pass
    return p


def val(g, s):
    if s in BASE:
        return g[BASE[s]]
    return sum(g[BASE[c]] for c in DERIVED[s])


def dkey(md):
    """Sortable key for MM-DD inside a season that runs Oct to Jun."""
    m, d = int(md[:2]), int(md[3:5])
    return (m + (12 if m < 8 else 0)) * 100 + d


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def nb_pmf_upto(mu, var, kmax):
    """pmf[0..kmax-1] of a count with this mean and variance (Poisson if var <= mean)."""
    out = []
    if mu <= 0:
        return [1.0] + [0.0] * max(0, kmax - 1)
    if var <= mu * 1.0001:
        p = math.exp(-mu)
        for x in range(kmax):
            if x:
                p *= mu / x
            out.append(p)
    else:
        r = mu * mu / (var - mu)
        q = r / (r + mu)
        p = q ** r
        for x in range(kmax):
            if x:
                p *= (x - 1 + r) / x * (1 - q)
            out.append(p)
    return out


def nb_tails(mu, var, ks):
    """P(X >= k) for each k."""
    pmf = nb_pmf_upto(mu, var, max(ks) if ks else 0)
    cdf, c = [0.0], 0.0
    for p in pmf:
        c += p
        cdf.append(c)
    return [1.0 if k <= 0 else max(0.0, min(1.0, 1 - cdf[k])) for k in ks]


def nb_tail(mu, var, k):
    return nb_tails(mu, var, [k])[0]


# ---------- league context (opponent defense, home/away, typical spread) ----------

class Context:
    def __init__(self, players, cutoff=None):
        self.opp = {s: {} for s in STATS}     # team -> (ratio allowed, team games)
        self.loc = {s: {"H": 1.0, "A": 1.0} for s in STATS}
        self.disp = {}
        sums = {s: defaultdict(lambda: [0.0, 0.0]) for s in STATS}
        locs = {s: {"H": [0.0, 0.0], "A": [0.0, 0.0]} for s in STATS}
        dates = defaultdict(set)
        dsum = defaultdict(lambda: [0.0, 0])
        for games in players:
            gs = [g for g in games if cutoff is None or dkey(g[0]) < cutoff]
            if len(gs) < 3:
                continue
            for s in STATS:
                vals = [val(g, s) for g in gs]
                m = mean(vals)
                if m <= 0:
                    continue
                for g, x in zip(gs, vals):
                    t = sums[s][g[1]]
                    t[0] += x
                    t[1] += m
                    lc = locs[s][g[2]]
                    lc[0] += x
                    lc[1] += m
                if len(vals) >= 5:
                    v = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
                    dsum[s][0] += max(1.0, v / m)
                    dsum[s][1] += 1
            for g in gs:
                dates[g[1]].add(g[0])
        for s in STATS:
            for team, (x, m) in sums[s].items():
                if m > 0:
                    self.opp[s][team] = (x / m, len(dates[team]))
            for lc in ("H", "A"):
                x, m = locs[s][lc]
                if m > 0:
                    self.loc[s][lc] = x / m
            self.disp[s] = dsum[s][0] / dsum[s][1] if dsum[s][1] else 1.3


# ---------- history ----------

class History:
    """Past seasons: last season's averages and past games vs each opponent."""

    def __init__(self, history_seasons):
        self.last = defaultdict(dict)                                   # name -> stat -> avg
        self.vs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # name -> stat -> opp -> ratios
        for i, season in enumerate(history_seasons):
            for p in season.get("players", []):
                name, games = p[0], p[2]
                if len(games) < 3:
                    continue
                for s in STATS:
                    vals = [val(g, s) for g in games]
                    m = mean(vals)
                    if i == len(history_seasons) - 1 and len(games) >= 10:
                        self.last[name][s] = m
                    if m > 0:
                        for g, x in zip(games, vals):
                            self.vs[name][s][g[1]].append(min(3.0, x / m))


def cur_h2h(vals, opps, opp):
    m = mean(vals)
    if len(vals) < 3 or m <= 0:
        return []
    return [min(3.0, x / m) for x, o in zip(vals, opps) if o == opp]


def predict(vals, s, opp, loc, ctx, h2h, last_avg, P):
    """vals: this season's values for stat s before the game. Returns (mean, variance)."""
    n = len(vals)
    if P["hl"] > 0:
        w = [0.5 ** ((n - 1 - i) / P["hl"]) for i in range(n)]
    else:
        w = [1.0] * n
    sw = sum(w)
    ew = sum(a * b for a, b in zip(vals, w)) / sw
    ne = sw * sw / sum(x * x for x in w)
    kp = P["kprior"] if last_avg is not None else 0
    base = (ew * ne + kp * (last_avg or 0)) / (ne + kp)
    if base <= 0:
        return 0.0, 0.0
    f_opp = 1.0
    o = ctx.opp[s].get(opp)
    if o and P["kopp"] < INF:
        f_opp = 1 + (o[0] - 1) * o[1] / (o[1] + P["kopp"])
    f_loc = ctx.loc[s].get(loc, 1.0) if P["wloc"] else 1.0
    f_h2h = 1.0
    if h2h and P["kh2h"] < INF:
        f_h2h = 1 + (mean(h2h) - 1) * len(h2h) / (len(h2h) + P["kh2h"])
    mu = base * f_opp * f_loc * f_h2h
    m = mean(vals)
    own = (sum((x - m) ** 2 for x in vals) / (n - 1)) / m if n > 1 and m > 0 else ctx.disp[s]
    d = max(1.0, ctx.disp[s] + (max(1.0, own) - ctx.disp[s]) * n / (n + P["kdisp"]))
    d = max(1.0, 1 + (d - 1) * P["dmul"])
    return mu, mu * d * (1 + P["uncert"] / (ne + kp))


# ---------- live projections ----------

def build_projections(data, schedule, history_seasons, P=None):
    """Returns a list aligned with data['players']: [MM-DD, opp, H/A, h2h games, {stat: [mean, var]}] or None."""
    P = P or load_params()
    ctx = Context([p[2] for p in data["players"]])
    hist = History(history_seasons)
    out = []
    for name, team, games, *_ in data["players"]:
        nxt = schedule.get(team)
        if not nxt or len(games) < MIN_GAMES:
            out.append(None)
            continue
        opps = [g[1] for g in games]
        proj, n_h2h = {}, 0
        for s in STATS:
            vals = [val(g, s) for g in games]
            h2h = hist.vs[name][s][nxt[1]] + cur_h2h(vals, opps, nxt[1])
            n_h2h = max(n_h2h, len(h2h))
            mu, var = predict(vals, s, nxt[1], nxt[2], ctx, h2h, hist.last[name].get(s), P)
            proj[s] = [round(mu, 2), round(var, 2)]
        out.append([nxt[0], nxt[1], nxt[2], n_h2h, proj])
    return out


# ---------- backtest and tuning ----------

class Replay:
    """Everything about this season's games that doesn't depend on the dials, computed once."""

    def __init__(self, data, history_seasons, min_prior=8):
        players = data["players"]
        hist = History(history_seasons)
        by_date = defaultdict(list)
        for pi, p in enumerate(players):
            for gi, g in enumerate(p[2]):
                by_date[dkey(g[0])].append((pi, gi))
        self.cases = []   # (stat, prior vals, opp, loc, ctx, h2h, last avg, actual, [(mark, plain hit rate, hit)])
        for day in sorted(by_date):
            ctx = None
            for pi, gi in by_date[day]:
                name, games = players[pi][0], players[pi][2]
                prior = [g for g in games if dkey(g[0]) < day]
                if len(prior) < max(min_prior, MIN_GAMES):
                    continue
                ctx = ctx or Context([p[2] for p in players], cutoff=day)
                g = games[gi]
                opps = [h[1] for h in prior]
                for s in STATS:
                    vals = [val(h, s) for h in prior]
                    x = val(g, s)
                    m = mean(vals)
                    marks = [(k, sum(v >= k for v in vals) / len(vals), 1 if x >= k else 0)
                             for k in MARKS[s] if not (m < k * 0.3 and k > MARKS[s][1])]
                    h2h = hist.vs[name][s][g[1]] + cur_h2h(vals, opps, g[1])
                    self.cases.append((s, vals, g[1], g[2], ctx, h2h, hist.last[name].get(s), x, marks))

    def score(self, P, detail=False):
        stat_err = {s: [0.0, 0.0, 0] for s in STATS}
        brier = {s: [0.0, 0.0, 0] for s in STATS}
        calib = [[0.0, 0, 0] for _ in range(10)]
        for s, vals, opp, loc, ctx, h2h, last, x, marks in self.cases:
            mu, var = predict(vals, s, opp, loc, ctx, h2h, last, P)
            if detail:
                e = stat_err[s]
                e[0] += abs(mu - x)
                e[1] += abs(mean(vals) - x)
                e[2] += 1
            if not marks:
                continue
            tails = nb_tails(mu, var, [k for k, _, _ in marks])
            b = brier[s]
            for (k, pe, hit), pm in zip(marks, tails):
                b[0] += (pm - hit) ** 2
                b[1] += (pe - hit) ** 2
                b[2] += 1
                if detail:
                    c = calib[min(9, int(pm * 10))]
                    c[0] += pm
                    c[1] += hit
                    c[2] += 1
        tot = [sum(brier[s][i] for s in STATS) for i in range(3)]
        return {"model": tot[0] / tot[2] if tot[2] else 1.0, "hitrate": tot[1] / tot[2] if tot[2] else 1.0,
                "stat_err": stat_err, "brier": brier, "calib": calib}


def report(res, P, log=print, title="BACKTEST (each game projected using only earlier games)"):
    log(title)
    log("settings: " + ", ".join(f"{k}={'off' if v >= INF else v}" for k, v in P.items()))
    log("stat   avg error: projection vs season avg   |  mark accuracy (Brier, lower is better): projection vs hit rate")
    for s in STATS:
        e, b = res["stat_err"][s], res["brier"][s]
        if e[2] and b[2]:
            log(f"{s:5}  {e[0]/e[2]:6.2f} vs {e[1]/e[2]:6.2f}   ({e[2]} games)        |  "
                f"{b[0]/b[2]:.4f} vs {b[1]/b[2]:.4f}  ({100*(1-b[0]/b[1]):+.1f}% better)")
    log(f"ALL marks: projection {res['model']:.4f} vs hit rate {res['hitrate']:.4f} "
        f"({100*(1-res['model']/res['hitrate']):+.1f}% better)")
    log("Calibration: when the projection says X%, how often did it happen?")
    for i, (sp, h, n) in enumerate(res["calib"]):
        if n:
            log(f"  {i*10:3}-{i*10+10:3}%: said {100*sp/n:5.1f}%, happened {100*h/n:5.1f}%   ({n} marks)")


def backtest(data, history_seasons, log=print, P=None):
    P = P or load_params()
    res = Replay(data, history_seasons).score(P, detail=True)
    report(res, P, log)
    return res


GRID = {
    "hl": [4, 8, 15, 30, 0],
    "kprior": [0, 3, 6, 10, 20, 40],
    "kopp": [4, 8, 20, 50, INF],
    "kh2h": [10, 30, 100, INF],
    "wloc": [1, 0],
    "uncert": [0.0, 1.0, 2.0, 3.0, 5.0],
    "dmul": [0.6, 0.75, 0.9, 1.0, 1.15],
    "kdisp": [5, 10, 20, 40],
}


def tune(data, history_seasons, log=print, passes=2):
    """Coordinate search over GRID, best total Brier score wins. Saves forecast_params.json."""
    rp = Replay(data, history_seasons)
    log(f"TUNING on {len(rp.cases)} player-stat-games")
    start = load_params()
    best = dict(start)
    best_score = rp.score(best)["model"]
    log(f"  starting score {best_score:.5f}")
    for pas in range(passes):
        improved = False
        for k, options in GRID.items():
            for v in options:
                if v == best[k]:
                    continue
                trial = dict(best, **{k: v})
                sc = rp.score(trial)["model"]
                if sc < best_score - 1e-6:
                    best, best_score, improved = trial, sc, True
            log(f"  pass {pas + 1}: {k} -> {'off' if best[k] >= INF else best[k]}  (score {best_score:.5f})")
        if not improved:
            break
    PARAMS_FILE.write_text(json.dumps(best, indent=1), encoding="utf-8")
    log(f"Saved best settings to {PARAMS_FILE.name}")
    before = rp.score(start, detail=True)
    after = rp.score(best, detail=True)
    log(f"Before tuning: {100*(1-before['model']/before['hitrate']):+.1f}% better than the hit rate")
    report(after, best, log, title="AFTER TUNING")
    return best

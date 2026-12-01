"""
StatterGram projections (NBA and NFL).

For a player's next game, the projected average for each stat is

    form  x  opponent defense  x  home/away  x  history vs that opponent

- Form: this season's games, weighted toward recent ones, blended with last
  season's average (worth `kprior` games) so early-season numbers are steadier.
- Opponent defense: how much that team allows compared with what the same
  players usually produce, shrunk toward "average" when it has played few
  games. In the NFL this is tracked per position (vs QBs, RBs, WRs, TEs).
- Home/away: the league-wide home and away effect for that stat.
- History vs opponent: past games against that team, each compared with that
  season's average, shrunk toward "no effect" because there are few of them.

Chances of reaching each mark come from a negative binomial distribution with
that average and the player's own game-to-game spread.

Each league has its own dials. `python update_site.py --league nba --tune`
(or nfl) searches for the best values on this season's real games, each
projected only from earlier games, and saves them to forecast_params.json
(NBA) or forecast_params_nfl.json (NFL), which the nightly update uses.
"""

import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
INF = 1e9


class Spec:
    def __init__(self, key, base, derived, marks, min_games, min_prior, params, params_file, pos_groups=None):
        self.key, self.base, self.derived, self.marks = key, base, derived, marks
        self.stats = list(marks)
        self.min_games, self.min_prior = min_games, min_prior
        self.params, self.params_file = params, HERE / params_file
        self.pos_groups = pos_groups  # None: opponent defense isn't split by position


LEAGUES = {
    # NBA game record: [MM-DD, opp, H/A, min, pts, ast, reb, blk, stl, 3pm]
    "nba": Spec(
        "nba",
        base={"pts": 4, "ast": 5, "reb": 6, "blk": 7, "stl": 8, "tpm": 9},
        derived={"pr": ("pts", "reb"), "pa": ("pts", "ast"), "pra": ("pts", "reb", "ast")},
        marks={"pts": [10, 15, 20, 25, 30, 35, 40, 45, 50], "ast": [2, 4, 6, 8, 10, 12],
               "reb": [2, 4, 6, 8, 10, 12], "blk": [1, 2, 3, 4, 5, 6], "stl": [1, 2, 3, 4, 5, 6],
               "tpm": [1, 2, 3, 4, 5, 6], "pr": [15, 20, 25, 30, 35, 40, 45, 50],
               "pa": [15, 20, 25, 30, 35, 40, 45, 50], "pra": [20, 25, 30, 35, 40, 45, 50, 55, 60]},
        min_games=5, min_prior=8,
        params={"hl": 8, "kprior": 0, "kopp": 8, "kh2h": 10, "wloc": 1, "uncert": 2.0, "dmul": 1.0, "kdisp": 10},
        params_file="forecast_params.json"),
    # NFL game record: [MM-DD, opp, H/A, week, pass yds, pass td, cmp, rush yds, rush att, rec, rec yds, rush td, rec td]
    "nfl": Spec(
        "nfl",
        base={"pyd": 4, "ptd": 5, "cmp": 6, "ryd": 7, "ratt": 8, "rec": 9, "recyd": 10, "rtd": 11, "rectd": 12},
        derived={"rry": ("ryd", "recyd"), "td": ("rtd", "rectd")},
        marks={"pyd": [150, 200, 225, 250, 275, 300, 350], "ptd": [1, 2, 3, 4], "cmp": [15, 18, 20, 23, 25, 30],
               "ryd": [25, 40, 50, 60, 75, 100, 125], "ratt": [8, 10, 12, 15, 18, 20, 25],
               "rec": [2, 3, 4, 5, 6, 7, 8], "recyd": [25, 40, 50, 60, 75, 100, 125],
               "rry": [50, 70, 80, 90, 100, 125, 150], "td": [1, 2, 3]},
        min_games=3, min_prior=4,
        params={"hl": 6, "kprior": 4, "kopp": 6, "kh2h": INF, "wloc": 1, "uncert": 1.0, "dmul": 1.0, "kdisp": 6},
        params_file="forecast_params_nfl.json",
        pos_groups={"QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE"}),
}
# kept for older callers
STATS, MARKS, PARAMS, PARAMS_FILE = LEAGUES["nba"].stats, LEAGUES["nba"].marks, LEAGUES["nba"].params, LEAGUES["nba"].params_file


def load_params(lg="nba") -> dict:
    sp = LEAGUES[lg]
    p = dict(sp.params)
    try:
        p.update({k: v for k, v in json.loads(sp.params_file.read_text(encoding="utf-8")).items() if k in p})
    except (OSError, ValueError):
        pass
    return p


def make_val(sp):
    base, derived = sp.base, sp.derived

    def val(g, s):
        if s in base:
            x = g[base[s]] if base[s] < len(g) else 0
        else:
            x = sum(g[base[c]] for c in derived[s] if base[c] < len(g))
        return x if x > 0 else 0  # rushing yards can dip below zero; the model counts from 0
    return val


def dkey(md):
    """Sortable key for MM-DD inside a season that runs Aug to Jul."""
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
        if p == 0.0:  # very large mean: start from a normal approximation of the low tail
            return [0.0] * kmax if kmax < mu - 8 * math.sqrt(mu) else _normal_pmf(mu, mu, kmax)
        for x in range(kmax):
            if x:
                p *= mu / x
            out.append(p)
    else:
        r = mu * mu / (var - mu)
        q = r / (r + mu)
        lp = r * math.log(q)
        if lp < -700:
            return _normal_pmf(mu, var, kmax)
        p = math.exp(lp)
        for x in range(kmax):
            if x:
                p *= (x - 1 + r) / x * (1 - q)
            out.append(p)
    return out


def _normal_pmf(mu, var, kmax):
    sd = math.sqrt(var)
    cdf = lambda z: 0.5 * (1 + math.erf((z - mu) / (sd * math.sqrt(2))))
    return [cdf(x + 0.5) - cdf(x - 0.5) for x in range(kmax)]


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
    def __init__(self, sp, players, cutoff=None):
        """players: list of (games, position group or None)."""
        val = make_val(sp)
        self.opp = {s: {} for s in sp.stats}   # (team, group or '*') -> (ratio allowed, team games)
        self.loc = {s: {"H": 1.0, "A": 1.0} for s in sp.stats}
        self.disp = {}
        sums = {s: defaultdict(lambda: [0.0, 0.0]) for s in sp.stats}
        locs = {s: {"H": [0.0, 0.0], "A": [0.0, 0.0]} for s in sp.stats}
        dates = defaultdict(set)
        dsum = defaultdict(lambda: [0.0, 0])
        for games, grp in players:
            gs = [g for g in games if cutoff is None or dkey(g[0]) < cutoff]
            if len(gs) < 3:
                continue
            for s in sp.stats:
                vals = [val(g, s) for g in gs]
                m = mean(vals)
                if m <= 0:
                    continue
                for g, x in zip(gs, vals):
                    for key in ((g[1], "*"), (g[1], grp)) if grp else ((g[1], "*"),):
                        t = sums[s][key]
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
        for s in sp.stats:
            for key, (x, m) in sums[s].items():
                if m > 0:
                    self.opp[s][key] = (x / m, len(dates[key[0]]))
            for lc in ("H", "A"):
                x, m = locs[s][lc]
                if m > 0:
                    self.loc[s][lc] = x / m
            self.disp[s] = dsum[s][0] / dsum[s][1] if dsum[s][1] else 1.3


def group_of(sp, p):
    if not sp.pos_groups:
        return None
    return sp.pos_groups.get(p[3] if len(p) > 3 else "", None)


# ---------- history ----------

class History:
    """Past seasons: last season's averages and past games vs each opponent."""

    def __init__(self, sp, history_seasons):
        val = make_val(sp)
        self.last = defaultdict(dict)
        self.vs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        n_last = 10 if sp.key == "nba" else 4
        for i, season in enumerate(history_seasons):
            for p in season.get("players", []):
                name, games = p[0], p[2]
                if len(games) < 3:
                    continue
                for s in sp.stats:
                    vals = [val(g, s) for g in games]
                    m = mean(vals)
                    if i == len(history_seasons) - 1 and len(games) >= n_last:
                        self.last[name][s] = m
                    if m > 0:
                        for g, x in zip(games, vals):
                            self.vs[name][s][g[1]].append(min(3.0, x / m))


def cur_h2h(vals, opps, opp):
    m = mean(vals)
    if len(vals) < 3 or m <= 0:
        return []
    return [min(3.0, x / m) for x, o in zip(vals, opps) if o == opp]


def predict(vals, s, opp, loc, ctx, h2h, last_avg, P, grp=None):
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
    o = (ctx.opp[s].get((opp, grp)) if grp else None) or ctx.opp[s].get((opp, "*"))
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

def build_projections(data, schedule, history_seasons, P=None, lg="nba"):
    """schedule: team -> (MM-DD, opp, 'H'/'A'[, week]).
    Returns a list aligned with data['players']: [MM-DD, opp, H/A, h2h games, {stat: [mean, var]}(, week)] or None."""
    sp = LEAGUES[lg]
    val = make_val(sp)
    P = P or load_params(lg)
    ctx = Context(sp, [(p[2], group_of(sp, p)) for p in data["players"]])
    hist = History(sp, history_seasons)
    out = []
    for p in data["players"]:
        name, team, games = p[0], p[1], p[2]
        nxt = schedule.get(team)
        if not nxt or len(games) < sp.min_games:
            out.append(None)
            continue
        grp = group_of(sp, p)
        opps = [g[1] for g in games]
        proj, n_h2h = {}, 0
        for s in sp.stats:
            vals = [val(g, s) for g in games]
            h2h = hist.vs[name][s][nxt[1]] + cur_h2h(vals, opps, nxt[1])
            n_h2h = max(n_h2h, len(h2h))
            mu, var = predict(vals, s, nxt[1], nxt[2], ctx, h2h, hist.last[name].get(s), P, grp)
            proj[s] = [round(mu, 2), round(var, 2)]
        row = [nxt[0], nxt[1], nxt[2], n_h2h, proj]
        if len(nxt) > 3:
            row.append(nxt[3])
        out.append(row)
    return out


# ---------- backtest and tuning ----------

class Replay:
    """Everything about this season's games that doesn't depend on the dials, computed once."""

    def __init__(self, data, history_seasons, lg="nba", min_prior=None):
        sp = self.sp = LEAGUES[lg]
        val = make_val(sp)
        min_prior = min_prior or sp.min_prior
        players = data["players"]
        hist = History(sp, history_seasons)
        by_date = defaultdict(list)
        for pi, p in enumerate(players):
            for gi, g in enumerate(p[2]):
                by_date[dkey(g[0])].append((pi, gi))
        allp = [(p[2], group_of(sp, p)) for p in players]
        self.cases = []
        for day in sorted(by_date):
            ctx = None
            for pi, gi in by_date[day]:
                p = players[pi]
                name, games = p[0], p[2]
                prior = [g for g in games if dkey(g[0]) < day]
                if len(prior) < max(min_prior, sp.min_games):
                    continue
                ctx = ctx or Context(sp, allp, cutoff=day)
                g = games[gi]
                grp = group_of(sp, p)
                opps = [h[1] for h in prior]
                for s in sp.stats:
                    vals = [val(h, s) for h in prior]
                    m = mean(vals)
                    if m <= 0:
                        continue  # never records this stat (e.g. a QB's receptions): nothing to test
                    x = val(g, s)
                    mk = sp.marks[s]
                    marks = [(k, sum(v >= k for v in vals) / len(vals), 1 if x >= k else 0)
                             for k in mk if not (m < k * 0.3 and k > mk[min(1, len(mk) - 1)])]
                    h2h = hist.vs[name][s][g[1]] + cur_h2h(vals, opps, g[1])
                    self.cases.append((s, vals, g[1], g[2], ctx, h2h, hist.last[name].get(s), x, marks, grp))

    def score(self, P, detail=False):
        stats = self.sp.stats
        stat_err = {s: [0.0, 0.0, 0] for s in stats}
        brier = {s: [0.0, 0.0, 0] for s in stats}
        calib = [[0.0, 0, 0] for _ in range(10)]
        for s, vals, opp, loc, ctx, h2h, last, x, marks, grp in self.cases:
            mu, var = predict(vals, s, opp, loc, ctx, h2h, last, P, grp)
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
        tot = [sum(brier[s][i] for s in stats) for i in range(3)]
        return {"model": tot[0] / tot[2] if tot[2] else 1.0, "hitrate": tot[1] / tot[2] if tot[2] else 1.0,
                "stat_err": stat_err, "brier": brier, "calib": calib, "stats": stats}


def report(res, P, log=print, title="BACKTEST (each game projected using only earlier games)"):
    log(title)
    log("settings: " + ", ".join(f"{k}={'off' if v >= INF else v}" for k, v in P.items()))
    log("stat   avg error: projection vs season avg   |  mark accuracy (Brier, lower is better): projection vs hit rate")
    for s in res["stats"]:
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


def backtest(data, history_seasons, log=print, P=None, lg="nba"):
    P = P or load_params(lg)
    res = Replay(data, history_seasons, lg).score(P, detail=True)
    report(res, P, log, title=f"{lg.upper()} BACKTEST (each game projected using only earlier games)")
    return res


GRID = {
    "hl": [3, 4, 6, 8, 15, 30, 0],
    "kprior": [0, 2, 4, 6, 10, 20, 40],
    "kopp": [4, 8, 20, 50, INF],
    "kh2h": [10, 30, 100, INF],
    "wloc": [1, 0],
    "uncert": [0.0, 1.0, 2.0, 3.0, 5.0],
    "dmul": [0.6, 0.75, 0.9, 1.0, 1.15, 1.3],
    "kdisp": [3, 5, 10, 20, 40],
}


def tune(data, history_seasons, log=print, passes=2, lg="nba"):
    """Coordinate search over GRID, best total Brier score wins. Saves this league's params file."""
    sp = LEAGUES[lg]
    rp = Replay(data, history_seasons, lg)
    log(f"{lg.upper()} TUNING on {len(rp.cases)} player-stat-games")
    start = load_params(lg)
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
    sp.params_file.write_text(json.dumps(best, indent=1), encoding="utf-8")
    log(f"Saved best settings to {sp.params_file.name}")
    before = rp.score(start, detail=True)
    after = rp.score(best, detail=True)
    log(f"Before tuning: {100*(1-before['model']/before['hitrate']):+.1f}% better than the hit rate")
    report(after, best, log, title=f"{lg.upper()} AFTER TUNING")
    return best

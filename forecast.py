"""
StatterGram projections (NBA).

For a player's next game, the projected average for each stat is

    recent form  x  opponent defense  x  home/away  x  history vs that opponent

- Recent form: the player's season games, weighted toward the most recent
  (half-life of 8 games).
- Opponent defense: how much that team allows compared with what the same
  players usually produce, shrunk toward "average" when the team has played
  few games.
- Home/away: the league-wide home and away effect for that stat.
- History vs opponent: the player's past games against that team (this
  season and the cached past seasons), each compared with his average that
  season, and shrunk hard toward "no effect" because there are few of them.

Chances of reaching each mark come from a negative binomial distribution
with that average and the player's own game-to-game spread.

backtest() replays the season: for every game, it projects using only the
games before that date, then compares with what happened, alongside the
site's plain hit rate for the same marks.
"""

import math
from collections import defaultdict

# game record: [MM-DD, opp, H/A, min, pts, ast, reb, blk, stl, 3pm]
BASE = {"pts": 4, "ast": 5, "reb": 6, "blk": 7, "stl": 8, "tpm": 9}
DERIVED = {"pr": ("pts", "reb"), "pa": ("pts", "ast"), "pra": ("pts", "reb", "ast")}
STATS = list(BASE) + list(DERIVED)
MARKS = {"pts": [10, 15, 20, 25, 30, 35, 40, 45, 50], "ast": [2, 4, 6, 8, 10, 12],
         "reb": [2, 4, 6, 8, 10, 12], "blk": [1, 2, 3, 4, 5, 6], "stl": [1, 2, 3, 4, 5, 6],
         "tpm": [1, 2, 3, 4, 5, 6], "pr": [15, 20, 25, 30, 35, 40, 45, 50],
         "pa": [15, 20, 25, 30, 35, 40, 45, 50], "pra": [20, 25, 30, 35, 40, 45, 50, 55, 60]}

HALF_LIFE = 8      # games
K_OPP = 8          # team games before the opponent factor counts half
K_H2H = 10         # past games vs the opponent before history counts half
K_DISP = 10        # games before a player's own spread counts half
MIN_GAMES = 5      # games this season before a player gets a projection
UNCERT = 2.0       # how much the estimated average itself can be off (tuned by backtest)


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


def ew_weights(n, hl=HALF_LIFE):
    return [0.5 ** ((n - 1 - i) / hl) for i in range(n)]


def ew_mean(xs, hl=HALF_LIFE):
    w = ew_weights(len(xs), hl)
    return sum(a * b for a, b in zip(xs, w)) / sum(w)


def n_eff(n, hl=HALF_LIFE):
    w = ew_weights(n, hl)
    return sum(w) ** 2 / sum(x * x for x in w)


def nb_tail(mu, var, k):
    """P(X >= k) for a count with this mean and variance (Poisson if var <= mean)."""
    if k <= 0:
        return 1.0
    if mu <= 0:
        return 0.0
    if var <= mu * 1.0001:
        p = math.exp(-mu)
        cdf = p
        for x in range(1, k):
            p *= mu / x
            cdf += p
    else:
        r = mu * mu / (var - mu)
        q = r / (r + mu)
        p = q ** r
        cdf = p
        for x in range(1, k):
            p *= (x - 1 + r) / x * (1 - q)
            cdf += p
    return max(0.0, min(1.0, 1 - cdf))


class Context:
    """League-wide pieces built from every game before a cutoff."""

    def __init__(self, players, cutoff=None):
        # players: list of game lists (current season)
        self.opp = {s: {} for s in STATS}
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
                    n = len(dates[team])
                    self.opp[s][team] = 1 + (x / m - 1) * n / (n + K_OPP)
            for lc in ("H", "A"):
                x, m = locs[s][lc]
                if m > 0:
                    self.loc[s][lc] = x / m
            self.disp[s] = dsum[s][0] / dsum[s][1] if dsum[s][1] else 1.3


def h2h_ratios(history, cur_games, opp, s):
    """Each past game vs opp as a ratio to that season's average."""
    out = []
    for games in history + [cur_games]:
        if len(games) < 3:
            continue
        m = mean([val(g, s) for g in games])
        if m <= 0:
            continue
        for g in games:
            if g[1] == opp:
                out.append(min(3.0, val(g, s) / m))
    return out


def project(games, opp, loc, ctx, history=()):
    """games: this season's games before the target game. Returns {stat: (mean, var)} and h2h count."""
    if len(games) < MIN_GAMES:
        return None, 0
    out, n_h2h = {}, 0
    for s in STATS:
        vals = [val(g, s) for g in games]
        base = ew_mean(vals)
        if base <= 0:
            out[s] = (0.0, 0.0)
            continue
        f_opp = ctx.opp[s].get(opp, 1.0)
        f_loc = ctx.loc[s].get(loc, 1.0)
        rs = h2h_ratios(list(history), games, opp, s)
        n_h2h = max(n_h2h, len(rs))
        f_h2h = 1 + (mean(rs) - 1) * len(rs) / (len(rs) + K_H2H) if rs else 1.0
        mu = base * f_opp * f_loc * f_h2h
        m = mean(vals)
        n = len(vals)
        own = (sum((x - m) ** 2 for x in vals) / (n - 1)) / m if n > 1 and m > 0 else ctx.disp[s]
        d = max(1.0, ctx.disp[s] + (max(1.0, own) - ctx.disp[s]) * n / (n + K_DISP))
        # spread of one game, plus the uncertainty in the average itself
        out[s] = (mu, mu * d * (1 + UNCERT / n_eff(n)))
    return out, n_h2h


def history_index(history_seasons):
    """name -> list of that player's game lists, one per past season."""
    idx = defaultdict(list)
    for season in history_seasons:
        for p in season.get("players", []):
            idx[p[0]].append(p[2])
    return idx


def build_projections(data, schedule, history_seasons):
    """data: packed NBA season. schedule: team -> (MM-DD, opp, 'H'/'A') for its next game.
    Returns a list aligned with data['players']: [MM-DD, opp, H/A, h2h games, {stat: [mean, var]}] or None."""
    ctx = Context([p[2] for p in data["players"]])
    hist = history_index(history_seasons)
    out = []
    for name, team, games, *_ in data["players"]:
        nxt = schedule.get(team)
        if not nxt:
            out.append(None)
            continue
        pr, n = project(games, nxt[1], nxt[2], ctx, hist.get(name, []))
        if not pr:
            out.append(None)
            continue
        out.append([nxt[0], nxt[1], nxt[2], n, {s: [round(m, 2), round(v, 2)] for s, (m, v) in pr.items()}])
    return out


def backtest(data, history_seasons, min_prior=8, log=print):
    """Replay the season and compare projections with results and with the plain hit rate."""
    players = data["players"]
    hist = history_index(history_seasons)
    by_date = defaultdict(list)
    for pi, p in enumerate(players):
        for gi, g in enumerate(p[2]):
            by_date[dkey(g[0])].append((pi, gi))
    stat_err = {s: [0.0, 0.0, 0] for s in STATS}  # model abs err, season-avg abs err, n
    brier = {s: [0.0, 0.0, 0] for s in STATS}     # model, plain hit rate, n
    calib = [[0.0, 0, 0] for _ in range(10)]      # sum p, hits, n
    for day in sorted(by_date):
        ctx = Context([p[2] for p in players], cutoff=day)
        for pi, gi in by_date[day]:
            name, team, games = players[pi][0], players[pi][1], players[pi][2]
            prior = [g for g in games if dkey(g[0]) < day]
            if len(prior) < min_prior:
                continue
            g = games[gi]
            pr, _ = project(prior, g[1], g[2], ctx, hist.get(name, []))
            if not pr:
                continue
            for s in STATS:
                mu, var = pr[s]
                x = val(g, s)
                past = [val(h, s) for h in prior]
                e = stat_err[s]
                e[0] += abs(mu - x)
                e[1] += abs(mean(past) - x)
                e[2] += 1
                for k in MARKS[s]:
                    if mean(past) < k * 0.3 and k > MARKS[s][1]:
                        continue  # skip marks far out of reach for this player
                    pm = nb_tail(mu, var, k)
                    pe = sum(v >= k for v in past) / len(past)
                    hit = 1 if x >= k else 0
                    b = brier[s]
                    b[0] += (pm - hit) ** 2
                    b[1] += (pe - hit) ** 2
                    b[2] += 1
                    c = calib[min(9, int(pm * 10))]
                    c[0] += pm
                    c[1] += hit
                    c[2] += 1
    log("BACKTEST (each game projected using only earlier games)")
    log("stat   avg error: projection vs season avg   |  mark accuracy (Brier, lower is better): projection vs hit rate")
    tot = [0.0, 0.0, 0]
    for s in STATS:
        e, b = stat_err[s], brier[s]
        if not e[2]:
            continue
        tot[0] += b[0]
        tot[1] += b[1]
        tot[2] += b[2]
        log(f"{s:5}  {e[0]/e[2]:6.2f} vs {e[1]/e[2]:6.2f}   ({e[2]} games)        |  "
            f"{b[0]/b[2]:.4f} vs {b[1]/b[2]:.4f}  ({100*(1-b[0]/b[1]):+.1f}% better)")
    if tot[2]:
        log(f"ALL marks: projection {tot[0]/tot[2]:.4f} vs hit rate {tot[1]/tot[2]:.4f} "
            f"({100*(1-tot[0]/tot[1]):+.1f}% better)")
    log("Calibration: when the projection says X%, how often did it happen?")
    for i, (sp, h, n) in enumerate(calib):
        if n:
            log(f"  {i*10:3}-{i*10+10:3}%: said {100*sp/n:5.1f}%, happened {100*h/n:5.1f}%   ({n} marks)")
    return {"brier_model": tot[0] / tot[2] if tot[2] else None,
            "brier_hitrate": tot[1] / tot[2] if tot[2] else None,
            "calib": calib}

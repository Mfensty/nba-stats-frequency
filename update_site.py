"""
Nightly update for StatterGram (NBA + NFL).

1. Downloads every player's game log for the current NBA and NFL seasons
   from BALLDONTLIE (licensed data feed, ALL-STAR plan for each league)
2. Uploads them to Supabase's private storage (data.json = NBA, nfl.json = NFL),
   where only paying subscribers can open them
3. Uploads two tiny public teasers for the landing page
   (teaser.json = top 2 NBA scorers, nfl-teaser.json = top 2 receivers)

Needs two private files in this folder (never upload them anywhere;
.gitignore keeps them out of GitHub):
  balldontlie_key.txt        your BALLDONTLIE API key
  supabase_service_key.txt   your Supabase secret key

Run by hand:            python update_site.py
Only one league:        python update_site.py --league nfl
Build without upload:   python update_site.py --no-push   (saves the files here to look at)
Test the projections:   python update_site.py --league nba --no-push --backtest   (or --league nfl)
Tune the projections:   python update_site.py --league nfl --tune   (saves forecast_params_nfl.json; nba -> forecast_params.json)
"""

import argparse
import json
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

import forecast

SUPABASE_URL = "https://vpelzbapdrwiovkumyyd.supabase.co"
API = "https://api.balldontlie.io"
HERE = Path(__file__).resolve().parent
LOG = HERE / "update_log.txt"
PAUSE = 1.1  # seconds between calls: the ALL-STAR plan allows 60 a minute

NFL_POSITIONS = {"QB", "RB", "FB", "WR", "TE"}


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------- seasons ----------

def nba_season(today: date) -> int:
    """NBA seasons are named by the year they start (2026 = 2026-27)."""
    return today.year if today.month >= 9 else today.year - 1


def nfl_season(today: date) -> int:
    """NFL seasons start in September; January/February games belong to the year before."""
    return today.year if today.month >= 6 else today.year - 1


# ---------- BALLDONTLIE ----------

def api_key() -> str:
    f = HERE / "balldontlie_key.txt"
    if not f.exists():
        raise RuntimeError("balldontlie_key.txt is missing. Put your BALLDONTLIE API key in it.")
    return f.read_text(encoding="utf-8").strip()


SESSION = requests.Session()


def api_get(path: str, params: list, key: str) -> dict:
    for attempt in range(1, 7):
        try:
            r = SESSION.get(API + path, params=params, headers={"Authorization": key}, timeout=60)
        except requests.RequestException as e:
            log(f"  network hiccup ({e}); retrying")
            time.sleep(10 * attempt)
            continue
        if r.status_code == 401:
            raise RuntimeError("BALLDONTLIE rejected the API key (401). Check balldontlie_key.txt "
                               "and that the paid plan for this league is active.")
        if r.status_code == 403:
            raise RuntimeError(f"BALLDONTLIE says this plan can't use {path} (403). "
                               "Player game stats need the ALL-STAR plan for each league.")
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(15 * attempt)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"BALLDONTLIE kept failing on {path} after 6 tries")


def fetch_all(path: str, params: list, key: str) -> list:
    rows, cursor, pages = [], None, 0
    while True:
        p = list(params) + ([("cursor", cursor)] if cursor is not None else [])
        body = api_get(path, p, key)
        rows.extend(body.get("data") or [])
        pages += 1
        cursor = (body.get("meta") or {}).get("next_cursor")
        if not cursor:
            break
        time.sleep(PAUSE)
    log(f"  {path}: {len(rows)} rows in {pages} pages")
    return rows


# ---------- helpers ----------

def local_day(stamp) -> str:
    """Game date as YYYY-MM-DD in US time. Night games stored in UTC can fall on the next day."""
    s = str(stamp or "")
    if "T" in s and len(s) > 10:
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is not None:
                dt = dt.replace(tzinfo=None) - timedelta(hours=6)  # close enough for every US kickoff/tip time
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            pass
    return s[:10]


def n(v) -> int:
    try:
        return int(round(float(v)))
    except (TypeError, ValueError):
        return 0


def minutes(v) -> int:
    s = str(v or "").strip()
    if not s:
        return 0
    if ":" in s:
        mm, ss = (s.split(":") + ["0"])[:2]
        return int(round(n(mm) + n(ss) / 60))
    return n(s)


def pack(players: dict) -> dict:
    """players: id -> {name, team, pos, games:{game_id:(full_date, record)}}"""
    out, last = [], ""
    for p in players.values():
        games = sorted(p["games"].values(), key=lambda x: x[0])
        if not games:
            continue
        last = max(last, games[-1][0])
        row = [p["name"], p["team"], [g[1] for g in games]]
        if p.get("pos"):
            row.append(p["pos"])
        out.append(row)
    return {"through": last, "players": out}


# ---------- NBA ----------
# game record: [MM-DD, opp, H/A, min, pts, ast, reb, blk, stl, 3pm]

def build_nba(season: int, key: str) -> dict:
    teams = {t["id"]: t["abbreviation"] for t in api_get("/nba/v1/teams", [], key).get("data", [])}
    time.sleep(PAUSE)
    rows = fetch_all("/nba/v1/stats", [("seasons[]", season), ("per_page", 100)], key)
    players = {}
    for s in rows:
        g, pl, tm = s.get("game") or {}, s.get("player") or {}, s.get("team") or {}
        if g.get("postseason") or not pl.get("id"):
            continue
        mins = minutes(s.get("min"))
        if mins == 0:
            continue  # did not play
        day = local_day(g.get("date"))
        home = tm.get("id") == g.get("home_team_id")
        opp = teams.get(g.get("visitor_team_id") if home else g.get("home_team_id"), "?")
        rec = [day[5:10], opp, "H" if home else "A", mins,
               n(s.get("pts")), n(s.get("ast")), n(s.get("reb")),
               n(s.get("blk")), n(s.get("stl")), n(s.get("fg3m"))]
        p = players.setdefault(pl["id"], {"name": f'{pl.get("first_name", "")} {pl.get("last_name", "")}'.strip(),
                                          "team": "", "games": {}, "_last": ""})
        p["games"][g.get("id")] = (day, rec)
        if day >= p["_last"]:
            p["_last"], p["team"] = day, tm.get("abbreviation") or p["team"]
    return pack(players)


def _start_time(g: dict) -> str:
    """The game's start as an ISO time in UTC when the feed has one, else ''."""
    for v in (g.get("datetime"), g.get("status"), g.get("date")):
        v = str(v or "")
        if "T" in v and len(v) > 10:
            try:
                datetime.fromisoformat(v.replace("Z", "+00:00"))
                return v
            except ValueError:
                pass
    return ""


def _status_code(status: str) -> str:
    """'F' final, 'S' not started (scheduled, a start time, TBD, postponed), 'L' in progress."""
    st = status.strip().lower()
    if st.startswith("final"):
        return "F"
    if (not st or st.startswith(("sched", "tbd", "postp", "pre", "canc"))
            or ("T" in status and len(status) > 10)            # an ISO start time
            or (":" in st and ("am" in st or "pm" in st))):    # "7:30 pm et"
        return "S"
    return "L"


def season_games(lg: str, season: int, key: str) -> dict:
    """Every game this season: {"teams": {abbr: full name}, "games": [[YYYY-MM-DD, start ISO or '',
    home, away, 'F' final / 'L' live / 'S' scheduled, home score, away score, week, postseason 0/1]]}."""
    rows = fetch_all(f"/{lg}/v1/games", [("seasons[]", season), ("per_page", 100)], key)
    teams, games = {}, []
    for g in rows:
        h, v = g.get("home_team") or {}, g.get("visitor_team") or {}
        ha, va = h.get("abbreviation"), v.get("abbreviation")
        if not ha or not va:
            continue
        for t in (h, v):
            teams[t["abbreviation"]] = t.get("full_name") or t.get("name") or t["abbreviation"]
        start = _start_time(g)
        day = local_day(start or g.get("date"))
        code = _status_code(str(g.get("status") or ""))
        final = code == "F"
        games.append([day, start, ha, va, code,
                      n(g.get("home_team_score")) if final else None,
                      n(g.get("visitor_team_score")) if final else None,
                      n(g.get("week")), 1 if g.get("postseason") else 0])
    games.sort(key=lambda x: (x[0], x[1]))
    return {"teams": teams, "games": games}


def next_games(sched: dict, lg: str) -> dict:
    """team -> (MM-DD, opponent, 'H'/'A'[, week]) for each team's next regular-season game, from today on."""
    today = date.today().isoformat()
    nxt = {}
    for day, _, h, v, code, _, _, wk, post in sched.get("games", []):
        if code == "F" or post or day < today:
            continue
        extra = (wk,) if lg == "nfl" else ()
        nxt.setdefault(h, (day[5:10], v, "H") + extra)
        nxt.setdefault(v, (day[5:10], h, "A") + extra)
    return nxt


def league_history(lg: str, season: int, key: str, count: int = 2) -> list:
    """Past seasons for last-season averages and head-to-head history. Downloaded once, then kept here."""
    out = []
    for yr in range(season - count, season):
        f = HERE / f"history_{lg}_{yr}.json"
        if not f.exists():
            label = f"{yr}-{str(yr + 1)[2:]} NBA" if lg == "nba" else f"{yr} NFL"
            log(f"  one-time download of the {label} season (for projections)")
            built = build_nba(yr, key) if lg == "nba" else build_nfl(yr, key)
            f.write_text(json.dumps(built, ensure_ascii=False), encoding="utf-8")
        out.append(json.loads(f.read_text(encoding="utf-8")))
    return out


def add_projections(lg: str, data: dict, season: int, key: str, backtest: bool = False, tune: bool = False) -> None:
    if not data.get("sched"):
        raise RuntimeError("no schedule, so no next games to project")
    hist = league_history(lg, season, key)
    if tune:
        forecast.tune(data, hist, log=log, lg=lg)
    elif backtest:
        forecast.backtest(data, hist, log=log, lg=lg)
    sched = next_games(data["sched"], lg)
    data["proj"] = forecast.build_projections(data, sched, hist, lg=lg)
    log(f"{lg.upper()}: projections for {sum(1 for p in data['proj'] if p)} players' next games "
        f"({len(sched)} teams on the upcoming schedule)")


# ---------- NFL ----------
# game record: [MM-DD, opp, H/A, week, pass yds, pass td, completions,
#               rush yds, rush att, receptions, rec yds, rush td, rec td]

NFL_FIELDS = ["passing_yards", "passing_touchdowns", "passing_completions",
              "rushing_yards", "rushing_attempts", "receptions", "receiving_yards",
              "rushing_touchdowns", "receiving_touchdowns"]


def build_nfl(season: int, key: str) -> dict:
    rows = fetch_all("/nfl/v1/stats", [("seasons[]", season), ("season_types[]", 2), ("per_page", 100)], key)
    players = {}
    for s in rows:
        g, pl, tm = s.get("game") or {}, s.get("player") or {}, s.get("team") or {}
        pos = (pl.get("position_abbreviation") or "").upper()
        if g.get("postseason") or not pl.get("id") or pos not in NFL_POSITIONS:
            continue
        if all(s.get(f) is None for f in NFL_FIELDS):
            continue  # no offensive stats recorded
        day = local_day(g.get("date"))
        ht, vt = g.get("home_team") or {}, g.get("visitor_team") or {}
        home = tm.get("id") == ht.get("id")
        opp = (vt if home else ht).get("abbreviation") or "?"
        rec = [day[5:10], opp, "H" if home else "A", n(g.get("week"))] + [n(s.get(f)) for f in NFL_FIELDS]
        p = players.setdefault(pl["id"], {"name": f'{pl.get("first_name", "")} {pl.get("last_name", "")}'.strip(),
                                          "team": "", "pos": pos, "games": {}, "_last": ""})
        p["games"][g.get("id")] = (day, rec)
        if day >= p["_last"]:
            p["_last"], p["team"], p["pos"] = day, tm.get("abbreviation") or p["team"], pos
    return pack(players)


# ---------- teasers (public, landing page) ----------

def build_teaser(data: dict, col: int, marks: list, label: str, who=None, small=0.2) -> dict:
    max_gp = max((len(p[2]) for p in data["players"]), default=0)
    rows = []
    for p in data["players"]:
        name, team, games = p[0], p[1], p[2]
        if who and (len(p) < 4 or p[3] not in who):
            continue
        if len(games) < small * max_gp:
            continue  # skip small samples
        vals = [g[col] for g in games]
        rows.append({"name": name, "team": team, "gp": len(vals),
                     "avg": round(sum(vals) / len(vals), 1),
                     "hits": [sum(v >= m for v in vals) for m in marks]})
    rows.sort(key=lambda r: -r["avg"])
    return {"through": data["through"], "label": label, "marks": marks,
            "total": len(data["players"]), "players": rows[:2]}


LEAGUES = {
    "nba": {"season": nba_season, "build": build_nba, "file": "data.json", "teaser_file": "teaser.json",
            "teaser": lambda d: build_teaser(d, 4, [20, 25, 30, 35, 40], "Points")},
    "nfl": {"season": nfl_season, "build": build_nfl, "file": "nfl.json", "teaser_file": "nfl-teaser.json",
            "teaser": lambda d: build_teaser(d, 10, [50, 75, 100, 125, 150], "Receiving Yards",
                                             who={"WR", "TE", "RB", "FB"}, small=0.5)},
}


# ---------- Supabase ----------

def upload(bucket: str, name: str, payload: dict) -> None:
    key_file = HERE / "supabase_service_key.txt"
    if not key_file.exists():
        raise RuntimeError("supabase_service_key.txt is missing, so the data could not be uploaded")
    key = key_file.read_text(encoding="utf-8").strip()
    r = requests.post(
        f"{SUPABASE_URL}/storage/v1/object/{bucket}/{name}",
        data=json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
        headers={**({"apikey": key} if key.startswith("sb_") else {"Authorization": f"Bearer {key}", "apikey": key}),
                 "Content-Type": "application/json", "x-upsert": "true",
                 "Cache-Control": "no-cache"},
        timeout=60,
    )
    if r.status_code >= 300:
        raise RuntimeError(f"Supabase upload of {name} failed ({r.status_code}): {r.text[:200]}")


def run_league(lg: str, key: str, push: bool, season=None, backtest: bool = False, tune: bool = False) -> None:
    cfg = LEAGUES[lg]
    season = season or cfg["season"](date.today())
    log(f"{lg.upper()} {season}: downloading from BALLDONTLIE")
    data = cfg["build"](season, key)
    data["season"] = season
    data["updated"] = datetime.now().astimezone().isoformat(timespec="minutes")
    if not data["players"]:
        log(f"{lg.upper()}: no games yet this season; kept the last uploaded file.")
        return
    try:
        data["sched"] = season_games(lg, season, key)
        log(f"{lg.upper()}: schedule has {len(data['sched']['games'])} games")
    except Exception as e:  # the schedule is extra: never block the nightly update
        log(f"{lg.upper()}: schedule skipped ({e})")
    try:
        add_projections(lg, data, season, key, backtest, tune)
    except Exception as e:  # projections are extra: never block the nightly update
        log(f"{lg.upper()}: projections skipped ({e})")
    teaser = cfg["teaser"](data)
    teaser["updated"] = data["updated"]
    log(f"{lg.upper()}: {len(data['players'])} players, games through {data['through']}")
    if push:
        upload("data", cfg["file"], data)
        upload("teaser", cfg["teaser_file"], teaser)
        log(f"{lg.upper()}: uploaded {cfg['file']} (subscribers only) and {cfg['teaser_file']} (landing page).")
    else:
        (HERE / cfg["file"]).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        (HERE / cfg["teaser_file"]).write_text(json.dumps(teaser, ensure_ascii=False), encoding="utf-8")
        log(f"{lg.upper()}: saved {cfg['file']} and {cfg['teaser_file']} here (not uploaded).")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", choices=["nba", "nfl", "both"], default="nba")  # NFL is off; use --league both to bring it back
    ap.add_argument("--season", type=int, help="override the season year (e.g. 2026)")
    ap.add_argument("--no-push", action="store_true", help="build and save here, don't upload")
    ap.add_argument("--backtest", action="store_true", help="also test the projections against this season's games")
    ap.add_argument("--tune", action="store_true", help="find the best projection settings (forecast_params.json for NBA, forecast_params_nfl.json for NFL)")
    a = ap.parse_args()

    failed = False
    try:
        key = api_key()
    except Exception as e:
        log(f"FAILED: {e}")
        sys.exit(1)
    for lg in (["nba", "nfl"] if a.league == "both" else [a.league]):
        try:
            run_league(lg, key, not a.no_push, a.season, a.backtest, a.tune)
        except Exception as e:  # one league failing shouldn't stop the other
            log(f"{lg.upper()} FAILED: {e}")
            failed = True
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

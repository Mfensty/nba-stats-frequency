"""
Nightly update for NBA Statistics Frequency.

1. Downloads every NBA player's game log for the season (nba_api)
2. Uploads it (data.json) to Supabase's private storage,
   where only paying subscribers can open it
3. Uploads a tiny public teaser (teaser.json): the top 2 scorers'
   points rows, shown on the landing page

Needs your Supabase secret key in a file called supabase_service_key.txt
in this folder (never upload that file anywhere; .gitignore keeps it out of GitHub).

Run by hand:      python update_site.py
Test without NBA: python update_site.py --csv nba_game_logs_2026-27.csv --no-push
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

SEASON = "2026-27"  # change each October
SUPABASE_URL = "https://vpelzbapdrwiovkumyyd.supabase.co"
HERE = Path(__file__).resolve().parent
LOG = HERE / "update_log.txt"


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def download(season: str) -> pd.DataFrame:
    from nba_api.stats.endpoints import leaguegamelog

    for attempt in range(1, 4):
        try:
            df = leaguegamelog.LeagueGameLog(
                season=season,
                season_type_all_star="Regular Season",
                player_or_team_abbreviation="P",
                timeout=60,
            ).get_data_frames()[0]
            df = df.rename(columns={"FG3M": "TPM"})
            df["HOME_AWAY"] = df["MATCHUP"].str.contains("vs.", regex=False).map({True: "H", False: "A"})
            df["OPPONENT"] = df["MATCHUP"].str.split().str[-1]
            return df
        except Exception as e:  # the NBA site times out now and then
            log(f"Download attempt {attempt} failed: {e}")
            time.sleep(10 * attempt)
    raise RuntimeError("Could not reach stats.nba.com after 3 tries")


def build(df: pd.DataFrame) -> dict:
    df = df.copy()
    for c in ["MIN", "PTS", "AST", "REB", "BLK", "STL", "TPM"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).round().astype(int)
    df = df.sort_values(["PLAYER_ID", "GAME_DATE"])
    players = []
    for _, g in df.groupby("PLAYER_ID", sort=False):
        games = [
            [str(r.GAME_DATE)[5:10], r.OPPONENT, r.HOME_AWAY, r.MIN, r.PTS, r.AST, r.REB, r.BLK, r.STL, r.TPM]
            for r in g.itertuples()
        ]
        players.append([g.PLAYER_NAME.iloc[-1], g.TEAM_ABBREVIATION.iloc[-1], games])
    return {"through": str(df.GAME_DATE.max())[:10], "players": players}


def free_version(data: dict) -> dict:
    # points only: date, opponent, home/away, minutes, points
    return {"through": data["through"],
            "players": [[n, t, [g[:5] for g in games]] for n, t, games in data["players"]]}


TEASER_MARKS = [20, 25, 30, 35, 40]


def build_teaser(data: dict) -> dict:
    max_gp = max(len(g) for _, _, g in data["players"])
    rows = []
    for name, team, games in data["players"]:
        if len(games) < 0.2 * max_gp:
            continue  # skip small samples
        pts = [g[4] for g in games]
        rows.append({"name": name, "team": team, "gp": len(pts),
                     "avg": round(sum(pts) / len(pts), 1),
                     "hits": [sum(p >= m for p in pts) for m in TEASER_MARKS]})
    rows.sort(key=lambda r: -r["avg"])
    return {"through": data["through"], "marks": TEASER_MARKS,
            "total": len(data["players"]), "players": rows[:2]}


def upload(bucket: str, name: str, payload: dict) -> None:
    key_file = HERE / "supabase_service_key.txt"
    if not key_file.exists():
        raise RuntimeError("supabase_service_key.txt is missing, so the full data could not be uploaded")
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


def push() -> None:
    def git(*args):
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True)

    if not git("status", "--porcelain", "data-free.json").stdout.strip():
        log("No new games since last update; nothing to upload.")
        return
    git("add", "data-free.json")
    git("commit", "-m", f"Data update {datetime.now():%Y-%m-%d}")
    # pick up any changes made on GitHub (e.g. the custom-domain CNAME file) before uploading
    r = git("pull", "--rebase", "--autostash")
    if r.returncode != 0:
        git("rebase", "--abort")
        raise RuntimeError("git pull failed: " + r.stderr.strip())
    r = git("push")
    if r.returncode != 0:
        raise RuntimeError("git push failed: " + r.stderr.strip())
    log("Uploaded to GitHub. The site updates within a few minutes.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="build from a saved CSV instead of downloading")
    ap.add_argument("--no-push", action="store_true", help="build only, don't upload")
    a = ap.parse_args()

    try:
        df = pd.read_csv(a.csv) if a.csv else download(SEASON)
        data = build(df)
        log(f"Built the data: {len(data['players'])} players, games through {data['through']}")
        if not a.no_push:
            upload("data", "data.json", data)
            log("Uploaded the full data to Supabase (subscribers only).")
            upload("teaser", "teaser.json", build_teaser(data))
            log("Uploaded the landing-page teaser (top 2 scorers).")
    except Exception as e:
        log(f"FAILED: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

"""
Nightly update for NBA Statistics Frequency.

1. Downloads every NBA player's game log for the season (nba_api)
2. Rebuilds data.json, the file the website reads
3. Uploads the change to GitHub, which republishes the site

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

SEASON = "2026-27"  # change each October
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


def push() -> None:
    def git(*args):
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True)

    if not git("status", "--porcelain", "data.json").stdout.strip():
        log("No new games since last update; nothing to upload.")
        return
    git("add", "data.json")
    git("commit", "-m", f"Data update {datetime.now():%Y-%m-%d}")
    r = git("push")
    if r.returncode != 0:
        raise RuntimeError("git push failed: " + r.stderr.strip())
    log("Uploaded to GitHub. The site updates within a few minutes.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="build from a saved CSV instead of downloading")
    ap.add_argument("--no-push", action="store_true", help="don't upload to GitHub")
    a = ap.parse_args()

    try:
        df = pd.read_csv(a.csv) if a.csv else download(SEASON)
        data = build(df)
        (HERE / "data.json").write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        log(f"Built data.json: {len(data['players'])} players, games through {data['through']}")
        if not a.no_push:
            push()
    except Exception as e:
        log(f"FAILED: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

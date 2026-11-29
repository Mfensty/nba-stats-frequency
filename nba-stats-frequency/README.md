# NBA Statistics Frequency

How often NBA players reach each statistical mark, with a parlay simulator.

## What's in this folder

| File | What it does |
|---|---|
| `index.html` | The website |
| `data.json` | The player game logs the website reads |
| `update_site.py` | Downloads fresh data, rebuilds `data.json`, uploads to GitHub |
| `update_site.bat` | Double-click launcher for Windows (and what Task Scheduler runs) |
| `.gitignore` | Keeps logs and CSVs out of GitHub |

## One-time setup (about 20 minutes)

### 1. Create the GitHub home for the site
1. Sign up at github.com (free).
2. Click **+** (top right) → **New repository**.
3. Name it `nba-stats-frequency`, set it to **Public**, tick **Add a README file**, click **Create repository**.

### 2. Install Git
Download Git for Windows from git-scm.com and install it with the default options.
Then in Command Prompt, tell Git who you are (use your GitHub email):
```
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

### 3. Copy the repository to your computer
```
cd %USERPROFILE%\Documents
git clone https://github.com/YOUR-USERNAME/nba-stats-frequency.git
```
This makes a folder `Documents\nba-stats-frequency`. Unzip everything from this package into it.

### 4. First upload
```
cd %USERPROFILE%\Documents\nba-stats-frequency
git add .
git commit -m "First version of the site"
git push
```
The first push opens a browser window to sign in to GitHub. After that, Windows remembers you.

### 5. Turn on the website
On GitHub, open the repository → **Settings** → **Pages**.
Under **Source** choose **Deploy from a branch**, branch **main**, folder **/ (root)**, then **Save**.
After a minute or two the site is live at:
`https://YOUR-USERNAME.github.io/nba-stats-frequency/`

### 6. Test the update
Double-click `update_site.bat`. It should end with
"Uploaded to GitHub" (or "nothing to upload" if no games were played since your last download).
Every run is recorded in `update_log.txt`.

### 7. Schedule it every night
1. Open **Task Scheduler** (search for it in the Start menu).
2. **Create Basic Task** → name it `NBA nightly update` → **Daily** → start time **4:00 AM** (after late West Coast games finish).
3. **Start a program** → **Browse** → pick `update_site.bat` in your `nba-stats-frequency` folder → Finish.
4. Right-click the new task → **Properties**:
   - **Conditions** tab: tick **Wake the computer to run this task**.
   - **Settings** tab: tick **Run task as soon as possible after a scheduled start is missed**.

The computer needs to be on or asleep (not shut down) overnight. If it was off, the update runs the next time it's on.

## Each new season
In `update_site.py`, change `SEASON = "2026-27"` to the new season (e.g. `"2027-28"`) in October.

## If something goes wrong
Open `update_log.txt` to see the last message. Common ones:
- **Could not reach stats.nba.com**: the NBA site was down or slow. It tries again the next night.
- **git push failed**: run `git push` by hand in the folder to see why (usually signing in again).

## Note on the data
Data comes from the NBA's stats website through the unofficial `nba_api` package. That's fine for a personal or free project. Before charging money or running ads, switch to a licensed data provider and check the terms.

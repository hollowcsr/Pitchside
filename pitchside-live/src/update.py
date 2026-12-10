"""Refresh the data and rebuild site/site_data.json.

    python src/update.py            # download the newest results, refit, write site/site_data.json
    python src/update.py --offline  # reuse cached files in ./data (no network), useful for testing

Steps: (1) re-download the current season's files, older seasons stay cached,
(2) write matches_clean.csv, (3) run export_site_data.py (Elo + Poisson), (4) copy the JSON into site/.
"""
import glob, os, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
WORK = os.path.join(ROOT, "work")          # cache + intermediate files, not committed
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, SRC)
os.chdir(WORK)

import soccer_baselines as sb              # noqa: E402

offline = "--offline" in sys.argv
if not offline:
    current = sb.SEASONS[-1]
    for f in glob.glob(os.path.join(sb.DATA_DIR, f"*_{current}.csv")):
        os.remove(f)                        # always refetch the running season
    df = sb.load_matches()
    df.to_csv("matches_clean.csv", index=False)
    print(f"{len(df)} matches downloaded, latest {df['date'].max().date()}")

subprocess.run([sys.executable, os.path.join(SRC, "export_site_data.py")], check=True)
shutil.copy("site_data.json", os.path.join(ROOT, "site", "site_data.json"))

if "--no-logos" not in sys.argv:        # optional: club logos from Kaggle, never fails the build
    subprocess.run([sys.executable, os.path.join(SRC, "fetch_logos.py")], check=False)
print("site/site_data.json updated")

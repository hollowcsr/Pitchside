# Pitchside

A football match predictor (home / draw / away probabilities for the top five European leagues).
A scheduled job downloads the newest results from football-data.co.uk, refits the Elo and Poisson
models, and rebuilds `site/site_data.json`. The page in `site/` reads that file.

## Option A: free public website that updates itself (GitHub Pages)
1. Create a new GitHub repository and upload everything in this folder (keep the `.github` folder).
2. Repo Settings > Pages > Build and deployment > Source: **GitHub Actions**.
3. Actions tab > "Update and deploy Pitchside" > **Run workflow**. After about 3 minutes the site is live at
   `https://<your-username>.github.io/<repo-name>/`.
4. It then refreshes every 6 hours by itself (change the `cron` line in `.github/workflows/update.yml`).

## Option B: run it on your own computer
```
pip install -r requirements.txt
python src/serve.py          # open http://localhost:8000
```
It refreshes at start and every 6 hours while it runs.

## Notes
- The first run downloads about 25 small CSV files and takes a few minutes. Later runs refetch only the current season.
- The model: 50/50 average of Elo (K=30, home edge 65) and a Dixon-Coles Poisson model, tuned on 2023-24.
- At the start of each new season, add it to `SEASONS` in `src/soccer_baselines.py`.
- If the fixtures feed is empty, the page shows results only; the log prints how many fixtures were found.

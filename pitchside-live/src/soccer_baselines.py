"""
Step 1-2 of the soccer match predictor: data loader, metrics, baselines.

Run in Colab or locally:
    pip install pandas numpy matplotlib
    python soccer_baselines.py

Downloads CSVs from football-data.co.uk (cached in ./data), builds one clean
DataFrame, and scores three baselines: always-home, league base rates, and
bookmaker probabilities with the margin removed. Outcome order everywhere is (Home, Draw, Away).
"""
import os
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- config
LEAGUES = {"E0": "Premier League", "SP1": "La Liga", "I1": "Serie A",
           "D1": "Bundesliga", "F1": "Ligue 1"}
SEASONS = ["2122", "2223", "2324", "2425", "2526", "2627"]  # 2627 = current
URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"
DATA_DIR = "data"
OUTCOMES = ["H", "D", "A"]


# ---------------------------------------------------------------- loading
def _download(season, league):
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, f"{league}_{season}.csv")
    if not os.path.exists(path):
        df = pd.read_csv(URL.format(season=season, league=league),
                         encoding="latin-1", on_bad_lines="skip")
        df.to_csv(path, index=False)
    return pd.read_csv(path)


def _coalesce_odds(df, prefixes=("B365", "Avg", "AvgC", "PS", "Max")):
    """Pick the first bookmaker that has H/D/A odds for each row."""
    out = pd.DataFrame(index=df.index, columns=["oddsH", "oddsD", "oddsA"],
                       dtype=float)
    for p in prefixes:
        cols = [f"{p}H", f"{p}D", f"{p}A"]
        if all(c in df.columns for c in cols):
            have = out["oddsH"].isna() & df[cols].notna().all(axis=1)
            out.loc[have, ["oddsH", "oddsD", "oddsA"]] = df.loc[have, cols].values
    return out


def load_matches(seasons=SEASONS, leagues=LEAGUES):
    frames = []
    for season in seasons:
        for code in leagues:
            try:
                raw = _download(season, code)
            except Exception as e:  # season file may not exist yet
                print(f"skip {code} {season}: {e}")
                continue
            raw = raw.dropna(subset=["HomeTeam", "AwayTeam", "FTR"])
            df = pd.DataFrame({
                "date": pd.to_datetime(raw["Date"], dayfirst=True,
                                       errors="coerce"),
                "league": code, "season": season,
                "home": raw["HomeTeam"].str.strip(),
                "away": raw["AwayTeam"].str.strip(),
                "hg": raw["FTHG"], "ag": raw["FTAG"], "result": raw["FTR"],
            })
            df = pd.concat([df, _coalesce_odds(raw)], axis=1)
            frames.append(df)
    all_df = pd.concat(frames, ignore_index=True).dropna(subset=["date"])
    # Everything downstream depends on chronological order.
    all_df = all_df.sort_values(["date", "league"]).reset_index(drop=True)
    # Matchday-within-season index (per league) for the accuracy-by-matchday plot.
    all_df["matchday"] = (all_df.groupby(["league", "season"])
                          .cumcount() // 10 + 1)  # ~10 matches per round
    return all_df


# ---------------------------------------------------------------- baselines
def always_home_probs(n):
    p = np.zeros((n, 3))
    p[:, 0] = 1.0
    return p


def base_rate_probs(n, y_train):
    """Predict the historical H/D/A frequencies for every match."""
    return np.tile(y_train.mean(axis=0), (n, 1))


def bookmaker_probs(df):
    """1/odds, then normalise rows to sum to 1 (removes the bookmaker margin)."""
    inv = 1.0 / df[["oddsH", "oddsD", "oddsA"]].values.astype(float)
    return inv / inv.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- metrics
def y_onehot(results):
    idx = pd.Series(results).map({"H": 0, "D": 1, "A": 2}).values
    y = np.zeros((len(idx), 3))
    y[np.arange(len(idx)), idx.astype(int)] = 1.0
    return y


def accuracy(p, y):
    return float((p.argmax(1) == y.argmax(1)).mean())


def log_loss(p, y, eps=1e-15):
    p = np.clip(p, eps, 1 - eps)
    return float(-(y * np.log(p)).sum(1).mean())


def rps(p, y):
    """Ranked Probability Score for ordered outcomes H < D < A (lower = better)."""
    cum_p = np.cumsum(p, axis=1)[:, :2]
    cum_y = np.cumsum(y, axis=1)[:, :2]
    return float(((cum_p - cum_y) ** 2).sum(1).mean() / 2)


def score(name, p, y, hard_pick=False):
    # A hard 100% pick gives infinite log loss when wrong, so report it as NaN.
    return {"model": name, "accuracy": accuracy(p, y),
            "log_loss": np.nan if hard_pick else log_loss(p, y),
            "rps": rps(p, y)}


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = load_matches()
    print(df.groupby(["league", "season"]).size().unstack())
    df.to_csv("matches_clean.csv", index=False)

    # Baselines need no training, so score them on matches that have odds.
    d = df.dropna(subset=["oddsH", "oddsD", "oddsA"]).reset_index(drop=True)
    y = y_onehot(d["result"])
    rows = [score("Always home", always_home_probs(len(d)), y, hard_pick=True),
            score("Base rates", base_rate_probs(len(d), y), y),
            score("Bookmaker", bookmaker_probs(d), y)]
    res = pd.DataFrame(rows).set_index("model")
    print("\n", res.round(4))
    res.to_csv("baseline_results.csv")

    # Quick chart for the slides: one panel per metric.
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, col in zip(axes, ["accuracy", "log_loss", "rps"]):
        res[col].plot.bar(ax=ax, color=["#9aa5b1", "#c9a227", "#1f77b4"], rot=0)
        ax.set_title(col.replace("_", " ").title())
        ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig("baselines.png", dpi=200)
    print("saved baselines.png, baseline_results.csv, matches_clean.csv")

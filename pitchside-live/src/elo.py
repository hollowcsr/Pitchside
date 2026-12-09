"""
Step 3 of the soccer match predictor: standard Elo, scored against the baselines.

Needs soccer_baselines.py and matches_clean.csv in the same folder (both come
from the baseline run). Usage in Colab:
    !python elo.py

How it works
- Elo ratings are updated match by match in date order. Each prediction uses
  ratings from BEFORE the match, so there is no leakage.
- Elo gives a rating gap, not three probabilities. An ordered-logit model turns
  the gap into P(home), P(draw), P(away): two parameters (scale, c) set how
  steeply probabilities react to the gap and how wide the draw band is.
- K and home advantage (HA) and the draw-model parameters are tuned on the
  tuning seasons only. All models are then scored on the later test seasons.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import soccer_baselines as sb

TUNE_SEASONS = ["2223", "2324"]          # 2122 is warm-up for the ratings
TEST_SEASONS = ["2425", "2526", "2627"]  # models are scored here
K_GRID = [10, 15, 20, 30, 40]
HA_GRID = [40, 65, 90]


def run_elo(df, K=20, HA=65, init=1500.0):
    """Return the pre-match rating gap (home + HA - away) for every match."""
    ratings = {}
    gap = np.empty(len(df))
    for i, (h, a, res) in enumerate(zip(df["home"], df["away"], df["result"])):
        rh, ra = ratings.get(h, init), ratings.get(a, init)
        d = rh + HA - ra
        gap[i] = d                                   # predict first ...
        expected = 1.0 / (1.0 + 10 ** (-d / 400.0))
        s = 1.0 if res == "H" else 0.5 if res == "D" else 0.0
        delta = K * (s - expected)                   # ... then update
        ratings[h] = rh + delta
        ratings[a] = ra - delta
    return gap, ratings


def probs_from_gap(gap, scale, c):
    """Ordered logit: gap -> [P(home), P(draw), P(away)]. c is the draw half-width."""
    def F(z):
        return 1.0 / (1.0 + np.exp(-z))
    x = gap / scale
    p_h, p_a = F(x - c), F(-x - c)
    p_d = np.clip(1.0 - p_h - p_a, 1e-6, None)
    p = np.column_stack([p_h, p_d, p_a])
    return p / p.sum(axis=1, keepdims=True)


def fit_draw_model(gap, y):
    """Fit (scale, c) by minimising log loss. Returns (scale, c, loss)."""
    def loss(theta):
        scale, c = np.exp(theta[0]), abs(theta[1])
        return sb.log_loss(probs_from_gap(gap, scale, c), y)
    res = minimize(loss, x0=[np.log(300.0), 0.6], method="Nelder-Mead")
    return float(np.exp(res.x[0])), float(abs(res.x[1])), float(res.fun)


def main():
    df = pd.read_csv("matches_clean.csv", parse_dates=["date"])
    df = df.dropna(subset=["oddsH", "oddsD", "oddsA"]).reset_index(drop=True)
    y_all = sb.y_onehot(df["result"])

    tune = df["season"].astype(str).isin(TUNE_SEASONS).values
    test = df["season"].astype(str).isin(TEST_SEASONS).values

    # ---- tune K, HA, scale, c on the tuning seasons only
    best = None
    for K in K_GRID:
        for HA in HA_GRID:
            gap, _ = run_elo(df, K=K, HA=HA)
            scale, c, loss = fit_draw_model(gap[tune], y_all[tune])
            print(f"K={K:>2} HA={HA:>2}  tune log loss={loss:.4f}")
            if best is None or loss < best["loss"]:
                best = dict(K=K, HA=HA, scale=scale, c=c, loss=loss, gap=gap)
    print(f"\nBest: K={best['K']}, HA={best['HA']}, scale={best['scale']:.1f}, "
          f"c={best['c']:.3f} (tune log loss {best['loss']:.4f})")

    # ---- score every model on the test seasons
    y = y_all[test]
    d_test = df[test].reset_index(drop=True)
    base_rates = y_all[~test].mean(axis=0)  # frequencies from pre-test seasons only
    p_elo = probs_from_gap(best["gap"][test], best["scale"], best["c"])
    rows = [
        sb.score("Always home", sb.always_home_probs(len(d_test)), y, hard_pick=True),
        sb.score("Base rates", np.tile(base_rates, (len(d_test), 1)), y),
        sb.score("Bookmaker", sb.bookmaker_probs(d_test), y),
        sb.score("Elo", p_elo, y),
    ]
    res = pd.DataFrame(rows).set_index("model")
    print(f"\nScored on {len(d_test)} test matches "
          f"(seasons {', '.join(TEST_SEASONS)}):\n")
    print(res.round(4))
    res.to_csv("elo_results.csv")

    # ---- save predictions for later plots (accuracy by matchday, calibration)
    out = d_test[["date", "league", "season", "matchday", "home", "away", "result"]].copy()
    out[["elo_H", "elo_D", "elo_A"]] = p_elo
    out[["book_H", "book_D", "book_A"]] = sb.bookmaker_probs(d_test)
    out.to_csv("test_predictions.csv", index=False)

    # ---- chart for the slides
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#9aa5b1", "#c9a227", "#1f77b4", "#2fbf71"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, col in zip(axes, ["accuracy", "log_loss", "rps"]):
        res[col].plot.bar(ax=ax, color=colors, rot=20)
        ax.set_title(col.replace("_", " ").title())
        ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig("elo_results.png", dpi=200)
    print("\nsaved elo_results.csv, test_predictions.csv, elo_results.png")


if __name__ == "__main__":
    main()

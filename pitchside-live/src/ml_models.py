"""
Final project, step 2: features + logistic regression + gradient boosting.

Needs soccer_baselines.py, elo.py, elo_mod.py and matches_clean.csv in the same folder.
    !python ml_models.py

Features (all computed from matches BEFORE kickoff, so no leakage):
  elo   : standard-Elo rating gap (K=30, home advantage 65), from elo.py
  form  : each team's average goals for, goals against and points over its last 5
          matches (missing slots are filled with league-typical values)
  rest  : days since each team's previous match (capped at 14)
  league: one-hot league, which gives each league its own home advantage
Bookmaker odds are NOT used as a feature; they stay a separate benchmark.

Evaluation (walk-forward by season): each test season is predicted by a model
trained only on earlier seasons (2022-23 onward; 2021-22 is the Elo warm-up).
Hyperparameters are chosen once, training on 2022-23 and validating on 2023-24.
"""
from collections import deque

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import soccer_baselines as sb
import elo as el
import elo_mod as em

K_STD, HA_STD = 30, 65
FORM_N = 5
PRIOR = {"gf": 1.35, "ga": 1.35, "pts": 1.35}   # league-typical values for missing slots
REST_CAP = 14
VALID_SEASON, VALID_TRAIN = "2324", ["2223"]
TEST_SEASONS = el.TEST_SEASONS                  # 2425, 2526, 2627

LR_GRID = [0.01, 0.1, 1.0, 10.0]
GB_GRID = [dict(max_depth=d, max_iter=n) for d in (2, 3) for n in (50, 100, 200)]


# ---------------------------------------------------------------- features
def build_features(df):
    gap, _ = el.run_elo(df, K=K_STD, HA=HA_STD)
    hist, last = {}, {}
    rows = []
    for h, a, d, hg, ag in zip(df["home"], df["away"], df["date"], df["hg"], df["ag"]):
        f = {}
        for side, t in (("h", h), ("a", a)):
            q = hist.get(t, deque(maxlen=FORM_N))
            pad = FORM_N - len(q)
            for j, key in enumerate(("gf", "ga", "pts")):
                f[f"{side}_{key}"] = (sum(x[j] for x in q) + PRIOR[key] * pad) / FORM_N
            prev = last.get(t)
            f[f"rest_{side}"] = REST_CAP if prev is None else min((d - prev).days, REST_CAP)
        rows.append(f)
        for t, gf, ga in ((h, hg, ag), (a, ag, hg)):  # update AFTER recording features
            pts = 3.0 if gf > ga else 1.0 if gf == ga else 0.0
            hist.setdefault(t, deque(maxlen=FORM_N)).append((gf, ga, pts))
            last[t] = d
    X = pd.DataFrame(rows, index=df.index)
    X.insert(0, "elo_gap", gap)
    for lg in sorted(df["league"].unique()):
        X[f"lg_{lg}"] = (df["league"] == lg).astype(float).values
    return X


GROUPS = {
    "elo": ["elo_gap"],
    "form": ["h_gf", "h_ga", "h_pts", "a_gf", "a_ga", "a_pts"],
    "rest": ["rest_h", "rest_a"],
}


def columns(X, drop=(), only=None):
    league = [c for c in X.columns if c.startswith("lg_")]
    groups = dict(GROUPS, league=league)
    keep = list(groups) if only is None else only
    cols = []
    for g in keep:
        if g not in drop:
            cols += groups[g]
    return cols


# ---------------------------------------------------------------- models
def make_lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def make_gb(max_depth, max_iter):
    return HistGradientBoostingClassifier(
        max_depth=max_depth, max_iter=max_iter, learning_rate=0.05,
        l2_regularization=1.0, min_samples_leaf=40, random_state=0)


def fit_predict(make, params, X, y_idx, train_mask, pred_mask, cols):
    m = make(**params) if isinstance(params, dict) else make(params)
    m.fit(X.loc[train_mask, cols], y_idx[train_mask])
    p = np.zeros((int(pred_mask.sum()), 3))
    p[:, m.classes_.astype(int)] = m.predict_proba(X.loc[pred_mask, cols])
    return p


def walk_forward(make, params, X, y_idx, seasons, cols):
    """Predict each test season from a model trained on all earlier seasons (2223+)."""
    out = np.zeros((len(X), 3))
    for s in TEST_SEASONS:
        train = seasons.isin(el.TUNE_SEASONS + [t for t in TEST_SEASONS if t < s]).values
        pred = (seasons == s).values
        out[pred] = fit_predict(make, params, X, y_idx, train, pred, cols)
    return out


def tune(make, grid, X, y_idx, seasons, cols):
    train = seasons.isin(VALID_TRAIN).values
    val = (seasons == VALID_SEASON).values
    yv = np.eye(3)[y_idx[val]]
    best = None
    for params in grid:
        p = fit_predict(make, params, X, y_idx, train, val, cols)
        loss = sb.log_loss(p, yv)
        print(f"  {params}  validation log loss={loss:.4f}")
        if best is None or loss < best[0]:
            best = (loss, params)
    return best[1]


# ---------------------------------------------------------------- helpers
def per_match_loss(p, y):
    return -np.log(np.clip((p * y).sum(axis=1), 1e-15, 1.0))


def boot_gain(loss_a, loss_b, n=2000, seed=0):
    """Mean of (loss_a - loss_b) with a 95% bootstrap CI; > 0 means model B is better."""
    d = loss_a - loss_b
    rng = np.random.default_rng(seed)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    lo, hi = np.percentile(m, [2.5, 97.5])
    verdict = "B better" if lo > 0 else "A better" if hi < 0 else "no clear difference"
    return d.mean(), lo, hi, verdict


def main():
    df = pd.read_csv("matches_clean.csv", parse_dates=["date"])
    df["season"] = df["season"].astype(str)
    df = df.dropna(subset=["oddsH", "oddsD", "oddsA"])
    df = df.sort_values(["date", "league"]).reset_index(drop=True)
    df["matchday"] = em.add_matchday(df)
    seasons = df["season"]
    y_idx = df["result"].map({"H": 0, "D": 1, "A": 2}).values.astype(int)
    y_all = np.eye(3)[y_idx]
    test = seasons.isin(TEST_SEASONS).values
    tune_mask = seasons.isin(el.TUNE_SEASONS).values

    X = build_features(df)
    print("Feature columns:", list(X.columns))
    all_cols = columns(X)

    # ---- tune hyperparameters on 2023-24 (train 2022-23)
    print("\nTuning logistic regression (C):")
    best_C = tune(make_lr, LR_GRID, X, y_idx, seasons, all_cols)
    print("\nTuning gradient boosting:")
    best_gb = tune(make_gb, GB_GRID, X, y_idx, seasons, all_cols)
    print(f"\nChosen: logistic regression C={best_C}, gradient boosting {best_gb}")

    # ---- walk-forward predictions on the test seasons
    p_lr = walk_forward(make_lr, best_C, X, y_idx, seasons, all_cols)
    p_gb = walk_forward(make_gb, best_gb, X, y_idx, seasons, all_cols)

    # ---- Elo (standard), same recipe as elo.py
    gap = X["elo_gap"].values
    s_std, c_std, _ = el.fit_draw_model(gap[tune_mask], y_all[tune_mask])
    p_elo = el.probs_from_gap(gap, s_std, c_std)

    t = df[test].reset_index(drop=True)
    y = y_all[test]
    base_rates = y_all[~test].mean(axis=0)
    P = {
        "Base rates": np.tile(base_rates, (len(t), 1)),
        "Bookmaker": sb.bookmaker_probs(t),
        "Elo": p_elo[test],
        "Logistic regression": p_lr[test],
        "Gradient boosting": p_gb[test],
    }
    res = pd.DataFrame([sb.score(n, p, y) for n, p in P.items()]).set_index("model")
    print(f"\nScored on {len(t)} test matches (seasons {', '.join(TEST_SEASONS)}):\n")
    print(res.round(4))
    res.to_csv("ml_results.csv")

    # ---- are the differences real? (paired bootstrap on per-match log loss)
    ll = {n: per_match_loss(p, y) for n, p in P.items()}
    print("\nPaired bootstrap on log loss (positive = second model better):")
    for a, b in [("Elo", "Logistic regression"), ("Elo", "Gradient boosting"),
                 ("Logistic regression", "Gradient boosting"),
                 ("Logistic regression", "Bookmaker"), ("Gradient boosting", "Bookmaker")]:
        m, lo, hi, v = boot_gain(ll[a], ll[b])
        print(f"  {a} -> {b}: {m:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  {v}")

    # ---- feature ablation (drop one group at a time) for both ML models
    print("\nFeature ablation, log loss on test (lower is better):")
    abl = []
    variants = [("all features", dict()), ("without elo", dict(drop=("elo",))),
                ("without form", dict(drop=("form",))),
                ("without rest", dict(drop=("rest",))),
                ("without league", dict(drop=("league",))),
                ("elo only", dict(only=["elo"]))]
    for name, kw in variants:
        cols = columns(X, **kw)
        row = {"features": name}
        for label, make, params in (("Logistic regression", make_lr, best_C),
                                    ("Gradient boosting", make_gb, best_gb)):
            p = walk_forward(make, params, X, y_idx, seasons, cols)[test]
            row[label] = sb.log_loss(p, y)
        abl.append(row)
    abl = pd.DataFrame(abl)
    print(abl.round(4).to_string(index=False))
    abl.to_csv("ml_ablation.csv", index=False)

    # ---- accuracy / log loss by matchday group
    bins = em.BIN_EDGES
    t["bin"] = pd.cut(t["matchday"], bins=bins, right=False,
                      labels=[f"{a}-{b - 1}" for a, b in zip(bins[:-1], bins[1:])])
    rows = []
    for b, idx in t.groupby("bin", observed=True).groups.items():
        ii = np.array(list(idx))
        row = {"matchdays": b, "matches": len(ii)}
        for n in ("Bookmaker", "Elo", "Logistic regression", "Gradient boosting"):
            row[f"{n} acc"] = sb.accuracy(P[n][ii], y[ii])
            row[f"{n} logloss"] = ll[n][ii].mean()
        rows.append(row)
    by = pd.DataFrame(rows)
    by.to_csv("ml_by_matchday.csv", index=False)
    print("\nBy matchday (log loss):")
    print(by[["matchdays", "matches"] + [c for c in by.columns if c.endswith("logloss")]]
          .round(3).to_string(index=False))

    # ---- save predictions
    out = t[["date", "league", "season", "matchday", "home", "away", "result"]].copy()
    for n, tag in (("Elo", "elo"), ("Logistic regression", "lr"), ("Gradient boosting", "gb"),
                   ("Bookmaker", "book")):
        out[[f"{tag}_H", f"{tag}_D", f"{tag}_A"]] = P[n]
    out.to_csv("ml_test_predictions.csv", index=False)

    # ---- charts
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"Base rates": "#c9a227", "Bookmaker": "#1f77b4", "Elo": "#2fbf71",
              "Logistic regression": "#8e6bd8", "Gradient boosting": "#e0603a"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col in zip(axes, ["accuracy", "log_loss", "rps"]):
        res[col].plot.bar(ax=ax, color=[colors[m] for m in res.index], rot=25)
        ax.set_title(col.replace("_", " ").title()); ax.set_xlabel("")
        if col != "accuracy":
            ax.set_ylim(res[col].min() * 0.9, res[col].max() * 1.03)
    fig.tight_layout(); fig.savefig("ml_results.png", dpi=200)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    edges = np.linspace(0, 1, 11)
    for n in ("Elo", "Logistic regression", "Gradient boosting", "Bookmaker"):
        pp, yy = P[n].ravel(), y.ravel()
        which = np.digitize(pp, edges[1:-1])
        xs, ys = [], []
        for b in range(10):
            sel = which == b
            if sel.sum() >= 30:
                xs.append(pp[sel].mean()); ys.append(yy[sel].mean())
        ax.plot(xs, ys, marker="o", label=n, color=colors[n])
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration (all three outcomes pooled)"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("ml_calibration.png", dpi=200)
    print("\nsaved ml_results.csv, ml_ablation.csv, ml_by_matchday.csv, "
          "ml_test_predictions.csv, ml_results.png, ml_calibration.png")


if __name__ == "__main__":
    main()

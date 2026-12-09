"""
Final project, step 1: modified Elo vs standard Elo, by matchday.

Needs soccer_baselines.py, elo.py and matches_clean.csv in the same folder.
    !python elo_mod.py

Modification (from the proposal), two extra parameters on top of standard Elo:
  1. Season-start shrinkage: at the first match of each league-season, every
     team's rating moves toward that league's mean:  r = mean + lam * (r - mean)
     (lam = 1 means no shrinkage).
  2. Adaptive K: K_eff = K * (1 + boost * exp(-(matchday - 1) / tau)), so ratings
     move faster in the first matchdays and settle back to K later
     (boost = 0 means a constant K).
lam, boost and tau are tuned on the tuning seasons only (log loss). K and home
advantage stay at the values tuned for standard Elo. With lam=1 and boost=0 this
reproduces standard Elo exactly (checked below).
"""
import numpy as np
import pandas as pd

import soccer_baselines as sb
import elo as el

K_STD, HA_STD = 30, 65          # best standard-Elo settings from elo.py
LAMBDA_GRID = [1.0, 0.85, 0.7, 0.5]
BOOST_GRID = [0.0, 0.5, 1.0, 2.0]
TAU_GRID = [3, 6, 10]
BIN_EDGES = [1, 6, 11, 16, 21, 26, 31, 39]   # matchday bins: 1-5, 6-10, ...


def add_matchday(df):
    """Matchday = games already played by the busier of the two teams this season, + 1."""
    played, md = {}, np.empty(len(df), dtype=int)
    for i, (lg, s, h, a) in enumerate(zip(df["league"], df["season"], df["home"], df["away"])):
        ph, pa = played.get((lg, s, h), 0), played.get((lg, s, a), 0)
        md[i] = max(ph, pa) + 1
        played[(lg, s, h)], played[(lg, s, a)] = ph + 1, pa + 1
    return md


def run_elo_mod(df, md, K=30, HA=65, lam=1.0, boost=0.0, tau=6.0, init=1500.0):
    """Pre-match rating gaps from Elo with shrinkage (lam) and adaptive K (boost, tau)."""
    season_teams = {k: set(g["home"]) | set(g["away"])
                    for k, g in df.groupby(["league", "season"])}
    ratings, seen = {}, set()
    gap = np.empty(len(df))
    for i, (lg, s, h, a, res) in enumerate(
            zip(df["league"], df["season"], df["home"], df["away"], df["result"])):
        key = (lg, s)
        if key not in seen:                              # first match of a league-season
            seen.add(key)
            teams = season_teams[key]
            for t in teams:
                ratings.setdefault(t, init)
            if lam < 1.0:
                mean = np.mean([ratings[t] for t in teams])
                for t in teams:
                    ratings[t] = mean + lam * (ratings[t] - mean)
        rh, ra = ratings[h], ratings[a]
        d = rh + HA - ra
        gap[i] = d                                       # predict first ...
        expected = 1.0 / (1.0 + 10 ** (-d / 400.0))
        score = 1.0 if res == "H" else 0.5 if res == "D" else 0.0
        k_eff = K * (1.0 + boost * np.exp(-(md[i] - 1) / tau))
        delta = k_eff * (score - expected)               # ... then update
        ratings[h], ratings[a] = rh + delta, ra - delta
    return gap


def per_match_loss(p, y):
    return -np.log(np.clip((p * y).sum(axis=1), 1e-15, 1.0))


def main():
    df = pd.read_csv("matches_clean.csv", parse_dates=["date"])
    df["season"] = df["season"].astype(str)
    df = df.dropna(subset=["oddsH", "oddsD", "oddsA"])
    df = df.sort_values(["date", "league"]).reset_index(drop=True)
    df["matchday"] = add_matchday(df)
    md = df["matchday"].values
    y_all = sb.y_onehot(df["result"])
    tune = df["season"].isin(el.TUNE_SEASONS).values
    test = df["season"].isin(el.TEST_SEASONS).values

    # sanity check: lam=1, boost=0 must equal standard Elo from elo.py
    g_std = run_elo_mod(df, md, K_STD, HA_STD, 1.0, 0.0)
    g_ref, _ = el.run_elo(df, K=K_STD, HA=HA_STD)
    assert np.allclose(g_std, g_ref), "modified Elo does not reduce to standard Elo"
    s_std, c_std, _ = el.fit_draw_model(g_std[tune], y_all[tune])
    p_std = el.probs_from_gap(g_std, s_std, c_std)

    # tune lam, boost, tau on the tuning seasons only
    best = None
    for lam in LAMBDA_GRID:
        for boost in BOOST_GRID:
            for tau in (TAU_GRID if boost > 0 else [6]):
                g = run_elo_mod(df, md, K_STD, HA_STD, lam, boost, tau)
                s, c, loss = el.fit_draw_model(g[tune], y_all[tune])
                print(f"lam={lam:<4} boost={boost:<3} tau={tau:<2}  tune log loss={loss:.4f}")
                if best is None or loss < best["loss"]:
                    best = dict(lam=lam, boost=boost, tau=tau, loss=loss, s=s, c=c, gap=g)
    std_tune = sb.log_loss(p_std[tune], y_all[tune])
    print(f"\nStandard Elo tune log loss: {std_tune:.4f}")
    print(f"Best modified: lam={best['lam']}, boost={best['boost']}, tau={best['tau']} "
          f"(tune log loss {best['loss']:.4f})")
    p_mod = el.probs_from_gap(best["gap"], best["s"], best["c"])

    # ---- overall scores on the test seasons
    t = df[test].reset_index(drop=True)
    y = y_all[test]
    P = {"Elo (standard)": p_std[test], "Elo (modified)": p_mod[test],
         "Bookmaker": sb.bookmaker_probs(t)}
    res = pd.DataFrame([sb.score(n, p, y) for n, p in P.items()]).set_index("model")
    print(f"\nScored on {len(t)} test matches:\n")
    print(res.round(4))
    res.to_csv("elo_mod_results.csv")

    # ---- paired bootstrap on per-match log loss (is the difference real?)
    ll = {n: per_match_loss(p, y) for n, p in P.items()}
    diff = ll["Elo (standard)"] - ll["Elo (modified)"]     # > 0 means modified is better
    early = t["matchday"].values <= 10
    rng = np.random.default_rng(0)

    def boot(d):
        m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

    for label, d in [("all test matches", diff), ("matchdays 1-10", diff[early])]:
        mean, lo, hi = boot(d)
        verdict = "modified better" if lo > 0 else "standard better" if hi < 0 else "no clear difference"
        print(f"Log loss gain of modified over standard, {label}: "
              f"{mean:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  -> {verdict}")

    # ---- accuracy and log loss by matchday bin
    t["bin"] = pd.cut(t["matchday"], bins=BIN_EDGES, right=False,
                      labels=[f"{a}-{b-1}" for a, b in zip(BIN_EDGES[:-1], BIN_EDGES[1:])])
    rows = []
    for b, idx in t.groupby("bin", observed=True).groups.items():
        ii = np.array(list(idx))
        row = {"matchdays": b, "matches": len(ii)}
        for n, p in P.items():
            row[f"{n} acc"] = sb.accuracy(p[ii], y[ii])
            row[f"{n} logloss"] = ll[n][ii].mean()
        rows.append(row)
    by = pd.DataFrame(rows)
    print("\nBy matchday:\n")
    print(by.round(3).to_string(index=False))
    by.to_csv("by_matchday.csv", index=False)

    # ---- plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"Elo (standard)": "#2fbf71", "Elo (modified)": "#8e6bd8", "Bookmaker": "#1f77b4"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, kind, title in [(axes[0], "acc", "Accuracy by matchday"),
                            (axes[1], "logloss", "Log loss by matchday (lower is better)")]:
        for n in P:
            ax.plot(by["matchdays"], by[f"{n} {kind}"], marker="o", label=n, color=colors[n])
        ax.set_title(title); ax.set_xlabel("Matchday"); ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig("elo_by_matchday.png", dpi=200)
    print("\nsaved elo_mod_results.csv, by_matchday.csv, elo_by_matchday.png")


if __name__ == "__main__":
    main()

"""
Final project, step 3: Poisson goal model (Dixon-Coles style).

Needs soccer_baselines.py, elo.py, elo_mod.py and matches_clean.csv in the same folder.
    !python poisson_model.py

Model: home goals ~ Poisson(exp(mu_L + ha_L + attack_home - defence_away)),
       away goals ~ Poisson(exp(mu_L + attack_away - defence_home)),
with a league-specific base rate (mu_L) and home advantage (ha_L). Each team has an
attack and a defence strength, fitted by maximum likelihood with
  * exponential time decay: a match half_life days old counts half as much
  * a ridge penalty pulling strengths toward 0 (the league-average team), which is
    also how brand-new teams (promoted clubs) are rated: as average
  * an optional Dixon-Coles correction (rho) for low-scoring results, which fixes the
    way independent Poisson goals under-predict draws.
The scoreline probabilities are summed into P(home), P(draw), P(away).

Walk-forward: every 28 days the model is refitted on ALL matches played before that
block and predicts the block (no future information). half_life, ridge and rho are
chosen on the 2023-24 season only, then everything is scored on the test seasons.
Unlike the ML models, Poisson uses 2021-22 for training too (it needs no warm-up).
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

import soccer_baselines as sb
import elo as el
import elo_mod as em

BLOCK_DAYS = 28
HALF_LIVES = [180, 365, 730]
RIDGES = [1.0, 4.0]
RHOS = [0.0, -0.05, -0.10, -0.15]
VALID_SEASON = "2324"
TEST_SEASONS = el.TEST_SEASONS
MAX_GOALS = 10
K_STD, HA_STD = 30, 65


# ---------------------------------------------------------------- the model
class Data:
    """Integer-coded arrays for the whole dataset."""

    def __init__(self, df):
        teams = sorted(set(df["home"]) | set(df["away"]))
        leagues = sorted(df["league"].unique())
        self.teams, self.leagues = teams, leagues
        tix = {t: i for i, t in enumerate(teams)}
        lix = {l: i for i, l in enumerate(leagues)}
        self.hi = df["home"].map(tix).values
        self.ai = df["away"].map(tix).values
        self.lg = df["league"].map(lix).values
        self.hg = df["hg"].values.astype(float)
        self.ag = df["ag"].values.astype(float)
        self.day = ((df["date"] - df["date"].min()).dt.days).values
        self.T, self.L = len(teams), len(leagues)


def unpack(x, d):
    T, L = d.T, d.L
    return x[:T], x[T:2 * T], x[2 * T:2 * T + L], x[2 * T + L:]


def fit(d, train_idx, ref_day, half_life, ridge, x0=None):
    """Weighted, ridge-penalised Poisson maximum likelihood on matches before ref_day."""
    i = train_idx
    hi, ai, lg, hg, ag = d.hi[i], d.ai[i], d.lg[i], d.hg[i], d.ag[i]
    w = 0.5 ** ((ref_day - d.day[i]) / half_life)
    T, L = d.T, d.L

    def fun(x):
        att, de, mu, ha = unpack(x, d)
        eh = mu[lg] + ha[lg] + att[hi] - de[ai]
        ea = mu[lg] + att[ai] - de[hi]
        lh, la = np.exp(eh), np.exp(ea)
        f = -np.sum(w * (hg * eh - lh + ag * ea - la))
        f += 0.5 * ridge * (np.sum(att ** 2) + np.sum(de ** 2))
        rh, ra = w * (hg - lh), w * (ag - la)
        g_att = np.bincount(hi, rh, T) + np.bincount(ai, ra, T)
        g_de = -np.bincount(ai, rh, T) - np.bincount(hi, ra, T)
        g_mu = np.bincount(lg, rh + ra, L)
        g_ha = np.bincount(lg, rh, L)
        grad = -np.concatenate([g_att, g_de, g_mu, g_ha])
        grad[:T] += ridge * unpack(x, d)[0]
        grad[T:2 * T] += ridge * unpack(x, d)[1]
        return f, grad

    if x0 is None:
        x0 = np.zeros(2 * T + 2 * L)
        x0[2 * T:2 * T + L] = np.log(1.3)
    res = minimize(fun, x0, jac=True, method="L-BFGS-B", options={"maxiter": 300})
    return res.x


def expected_goals(x, d, idx):
    att, de, mu, ha = unpack(x, d)
    lg, hi, ai = d.lg[idx], d.hi[idx], d.ai[idx]
    return (np.exp(mu[lg] + ha[lg] + att[hi] - de[ai]),
            np.exp(mu[lg] + att[ai] - de[hi]))


def outcome_probs(lh, la, rho=0.0, G=MAX_GOALS):
    """Sum a (Dixon-Coles corrected) scoreline grid into P(home), P(draw), P(away)."""
    k = np.arange(G + 1)
    lgf = gammaln(k + 1)[None, :]
    ph = np.exp(k[None, :] * np.log(lh[:, None]) - lh[:, None] - lgf)
    pa = np.exp(k[None, :] * np.log(la[:, None]) - la[:, None] - lgf)
    M = ph[:, :, None] * pa[:, None, :]
    if rho != 0.0:
        M[:, 0, 0] *= 1 - lh * la * rho
        M[:, 0, 1] *= 1 + lh * rho
        M[:, 1, 0] *= 1 + la * rho
        M[:, 1, 1] *= 1 - rho
    M /= M.sum(axis=(1, 2), keepdims=True)
    home = k[:, None] > k[None, :]
    draw = k[:, None] == k[None, :]
    return np.column_stack([(M * home).sum((1, 2)), (M * draw).sum((1, 2)),
                            (M * ~(home | draw)).sum((1, 2))])


def walk_forward_lambdas(d, target_idx, half_life, ridge):
    """Expected goals for target matches, refitting every BLOCK_DAYS on earlier matches."""
    target_idx = np.asarray(target_idx)
    days = d.day[target_idx]
    start = days.min()
    block = (days - start) // BLOCK_DAYS
    lh, la = np.zeros(len(target_idx)), np.zeros(len(target_idx))
    x = None
    for b in np.unique(block):
        sel = np.where(block == b)[0]
        ref = days[sel].min()
        train = np.where(d.day < ref)[0]
        x = fit(d, train, ref, half_life, ridge, x0=x)
        lh[sel], la[sel] = expected_goals(x, d, target_idx[sel])
    return lh, la


# ---------------------------------------------------------------- helpers
def per_match_loss(p, y):
    return -np.log(np.clip((p * y).sum(axis=1), 1e-15, 1.0))


def boot_gain(loss_a, loss_b, n=2000, seed=0):
    dd = loss_a - loss_b
    rng = np.random.default_rng(seed)
    m = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(n)]
    lo, hi = np.percentile(m, [2.5, 97.5])
    verdict = "B better" if lo > 0 else "A better" if hi < 0 else "no clear difference"
    return dd.mean(), lo, hi, verdict


def main():
    df = pd.read_csv("matches_clean.csv", parse_dates=["date"])
    df["season"] = df["season"].astype(str)
    df = df.dropna(subset=["oddsH", "oddsD", "oddsA"])
    df = df.sort_values(["date", "league"]).reset_index(drop=True)
    df["matchday"] = em.add_matchday(df)
    d = Data(df)
    y_idx = df["result"].map({"H": 0, "D": 1, "A": 2}).values.astype(int)
    y_all = np.eye(3)[y_idx]
    seasons = df["season"]
    test_idx = np.where(seasons.isin(TEST_SEASONS).values)[0]
    val_idx = np.where((seasons == VALID_SEASON).values)[0]

    # ---- tune half_life, ridge (and rho) on 2023-24, using walk-forward fits
    print("Tuning on 2023-24 (walk-forward, refit every 28 days):")
    best = None
    for hl in HALF_LIVES:
        for ridge in RIDGES:
            lh, la = walk_forward_lambdas(d, val_idx, hl, ridge)
            for rho in RHOS:
                loss = sb.log_loss(outcome_probs(lh, la, rho), y_all[val_idx])
                if best is None or loss < best["loss"]:
                    best = dict(hl=hl, ridge=ridge, rho=rho, loss=loss)
            r0 = sb.log_loss(outcome_probs(lh, la, 0.0), y_all[val_idx])
            rb = min(sb.log_loss(outcome_probs(lh, la, r), y_all[val_idx]) for r in RHOS)
            print(f"  half_life={hl:<4} ridge={ridge:<4}  log loss rho=0: {r0:.4f}   best rho: {rb:.4f}")
    print(f"\nChosen: half_life={best['hl']} days, ridge={best['ridge']}, rho={best['rho']} "
          f"(validation log loss {best['loss']:.4f})")

    # ---- test predictions
    lh, la = walk_forward_lambdas(d, test_idx, best["hl"], best["ridge"])
    p_pois = outcome_probs(lh, la, best["rho"])
    p_pois_indep = outcome_probs(lh, la, 0.0)

    # ---- Elo and bookmaker, same recipe as elo.py / ml_models.py
    gap, _ = el.run_elo(df, K=K_STD, HA=HA_STD)
    tune_mask = seasons.isin(el.TUNE_SEASONS).values
    s_std, c_std, _ = el.fit_draw_model(gap[tune_mask], y_all[tune_mask])
    p_elo = el.probs_from_gap(gap, s_std, c_std)[test_idx]
    t = df.loc[test_idx].reset_index(drop=True)
    y = y_all[test_idx]
    P = {
        "Bookmaker": sb.bookmaker_probs(t),
        "Elo": p_elo,
        "Poisson (independent)": p_pois_indep,
        "Poisson (Dixon-Coles)": p_pois,
        "Poisson + Elo average": 0.5 * p_pois + 0.5 * p_elo,
    }
    res = pd.DataFrame([sb.score(n, p, y) for n, p in P.items()]).set_index("model")
    print(f"\nScored on {len(t)} test matches (seasons {', '.join(TEST_SEASONS)}):\n")
    print(res.round(4))
    res.to_csv("poisson_results.csv")

    ll = {n: per_match_loss(p, y) for n, p in P.items()}
    print("\nPaired bootstrap on log loss (positive = second model better):")
    for a, b in [("Elo", "Poisson (Dixon-Coles)"), ("Poisson (independent)", "Poisson (Dixon-Coles)"),
                 ("Elo", "Poisson + Elo average"), ("Poisson (Dixon-Coles)", "Bookmaker"),
                 ("Poisson + Elo average", "Bookmaker")]:
        m, lo, hi, v = boot_gain(ll[a], ll[b])
        print(f"  {a} -> {b}: {m:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  {v}")

    # ---- sanity checks on the goal model itself
    print(f"\nMean goals, test matches: actual home {d.hg[test_idx].mean():.3f} / away "
          f"{d.ag[test_idx].mean():.3f}; predicted home {lh.mean():.3f} / away {la.mean():.3f}")
    print(f"Draw rate: actual {y[:, 1].mean():.3f}; independent Poisson predicts "
          f"{p_pois_indep[:, 1].mean():.3f}; Dixon-Coles predicts {p_pois[:, 1].mean():.3f}")

    # ---- by matchday
    bins = em.BIN_EDGES
    t["bin"] = pd.cut(t["matchday"], bins=bins, right=False,
                      labels=[f"{a}-{b - 1}" for a, b in zip(bins[:-1], bins[1:])])
    rows = []
    for b, idx in t.groupby("bin", observed=True).groups.items():
        ii = np.array(list(idx))
        row = {"matchdays": b, "matches": len(ii)}
        for n in ("Bookmaker", "Elo", "Poisson (Dixon-Coles)"):
            row[f"{n} logloss"] = ll[n][ii].mean()
        rows.append(row)
    by = pd.DataFrame(rows)
    by.to_csv("poisson_by_matchday.csv", index=False)
    print("\nLog loss by matchday:")
    print(by.round(3).to_string(index=False))

    # ---- team strengths from a final fit on all data (for the slides)
    last_day = d.day.max() + 1
    x = fit(d, np.arange(len(df)), last_day, best["hl"], best["ridge"])
    att, de, mu, ha = unpack(x, d)
    league_of = {}
    for lg, h, a in zip(df["league"], df["home"], df["away"]):
        league_of[h] = lg
        league_of[a] = lg
    current = set(df.loc[seasons == seasons.max(), "home"]) | set(df.loc[seasons == seasons.max(), "away"])
    ts = pd.DataFrame({"team": d.teams, "league": [league_of[t] for t in d.teams],
                       "attack": att, "defence": de})
    ts["overall"] = ts["attack"] + ts["defence"]
    ts = ts[ts["team"].isin(current)].sort_values("overall", ascending=False)
    ts.to_csv("poisson_team_strengths.csv", index=False)
    print("\nStrongest teams this season (attack + defence; higher is better):")
    print(ts.head(8).round(2).to_string(index=False))
    print("\nWeakest:")
    print(ts.tail(5).round(2).to_string(index=False))
    print("\nHome advantage by league (extra log goals):",
          {l: round(float(v), 3) for l, v in zip(d.leagues, ha)})

    # ---- save predictions and chart
    out = t[["date", "league", "season", "matchday", "home", "away", "result"]].copy()
    out["xg_home"], out["xg_away"] = lh, la
    out[["pois_H", "pois_D", "pois_A"]] = p_pois
    out[["elo_H", "elo_D", "elo_A"]] = P["Elo"]
    out[["book_H", "book_D", "book_A"]] = P["Bookmaker"]
    out.to_csv("poisson_test_predictions.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#1f77b4", "#2fbf71", "#e0a030", "#e0603a", "#8e6bd8"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col in zip(axes, ["accuracy", "log_loss", "rps"]):
        res[col].plot.bar(ax=ax, color=colors, rot=25)
        ax.set_title(col.replace("_", " ").title()); ax.set_xlabel("")
        if col != "accuracy":
            ax.set_ylim(res[col].min() * 0.97, res[col].max() * 1.01)
    fig.tight_layout(); fig.savefig("poisson_results.png", dpi=200)
    print("\nsaved poisson_results.csv, poisson_by_matchday.csv, poisson_team_strengths.csv, "
          "poisson_test_predictions.csv, poisson_results.png")


if __name__ == "__main__":
    main()

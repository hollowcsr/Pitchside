"""
Final project: build site_data.json, the data behind the predictions website.

Needs soccer_baselines.py, elo.py, elo_mod.py, poisson_model.py and matches_clean.csv in
the same folder (the same files as the earlier steps).
    !python export_site_data.py
or, to read fixtures from a local file instead of football-data.co.uk:
    !python export_site_data.py --fixtures my_fixtures.csv

The site shows one model, "Elo + Poisson average": the 50/50 average of the standard Elo
model and the Poisson goal model (the best of our models), next to the bookmaker
("market") probabilities. Everything is pre-match and out-of-sample:
  * recent results use Elo gaps from before each match and Poisson expected goals from
    walk-forward refits (matches before each 28-day block only)
  * upcoming fixtures use the current Elo ratings and a Poisson model fitted on all
    matches played so far
Output: site_data.json (fixtures, recent results, league tables, team ratings, and the
model scorecard).
"""
import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.special import gammaln

import soccer_baselines as sb
import elo as el
import elo_mod as em
import poisson_model as pm

FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
LEAGUE_NAMES = {"E0": ("Premier League", "England"), "SP1": ("La Liga", "Spain"),
                "I1": ("Serie A", "Italy"), "D1": ("Bundesliga", "Germany"),
                "F1": ("Ligue 1", "France")}
RECENT_DAYS = 21          # results shown on the site
K_GD = 20               # K for goal-difference Elo (each update is scaled by 1+ln(1+|GD|))
FIXTURE_DAYS = 10         # how far ahead fixtures are shown
FORM_N = 5
SITE_TZ = "America/Chicago"   # kick-off times are shown in Houston time


def local_dt(day, hhmm):
    """football-data.co.uk times are UK time; return (date, time) in Houston time."""
    from zoneinfo import ZoneInfo
    d = pd.Timestamp(day).strftime("%Y-%m-%d")
    if hhmm is None or (isinstance(hhmm, float) and np.isnan(hhmm)) or not str(hhmm).strip() or str(hhmm) == "nan":
        return d, None
    try:
        t = datetime.strptime(f"{d} {str(hhmm).strip()[:5]}", "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo("Europe/London"))
        t = t.astimezone(ZoneInfo(SITE_TZ))
        return t.strftime("%Y-%m-%d"), t.strftime("%H:%M")
    except Exception:
        return d, str(hhmm)


def r4(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


def probs_list(p):
    return [r4(v) for v in p]


# ---------------------------------------------------------------- Poisson helpers
def scoreline_top(lh, la, rho, k=5, G=pm.MAX_GOALS):
    g = np.arange(G + 1)
    ph = np.exp(g * np.log(lh) - lh - gammaln(g + 1))
    pa = np.exp(g * np.log(la) - la - gammaln(g + 1))
    M = np.outer(ph, pa)
    if rho != 0.0:
        M[0, 0] *= 1 - lh * la * rho
        M[0, 1] *= 1 + lh * rho
        M[1, 0] *= 1 + la * rho
        M[1, 1] *= 1 - rho
    M /= M.sum()
    top = np.argsort(M.ravel())[::-1][:k]
    return [[f"{i // (G + 1)}-{i % (G + 1)}", r4(M.ravel()[i])] for i in top]


def tune_poisson(d, seasons, y_all):
    val_idx = np.where((seasons == pm.VALID_SEASON).values)[0]
    best = None
    print("Tuning the Poisson model on 2023-24 ...")
    for hl in pm.HALF_LIVES:
        for ridge in pm.RIDGES:
            lh, la = pm.walk_forward_lambdas(d, val_idx, hl, ridge)
            for rho in pm.RHOS:
                loss = sb.log_loss(pm.outcome_probs(lh, la, rho), y_all[val_idx])
                if best is None or loss < best["loss"]:
                    best = dict(hl=hl, ridge=ridge, rho=rho, loss=loss)
    print(f"  chosen: half_life={best['hl']}, ridge={best['ridge']}, rho={best['rho']}")
    return best


# ---------------------------------------------------------------- team histories
def build_histories(df):
    hist = {}
    h2h = {}
    for dt, h, a, hg, ag in zip(df["date"], df["home"], df["away"], df["hg"], df["ag"]):
        d = dt.strftime("%Y-%m-%d")
        hg, ag = int(hg), int(ag)
        hist.setdefault(h, []).append(dict(r="W" if hg > ag else "D" if hg == ag else "L",
                                           opp=a, h=True, gf=hg, ga=ag, date=d))
        hist.setdefault(a, []).append(dict(r="W" if ag > hg else "D" if hg == ag else "L",
                                           opp=h, h=False, gf=ag, ga=hg, date=d))
        h2h.setdefault(frozenset((h, a)), []).append(dict(date=d, home=h, away=a, hg=hg, ag=ag))
    return hist, h2h


def standings(df, season):
    s = df[df["season"] == season]
    tab = {}
    for lg, h, a, hg, ag in zip(s["league"], s["home"], s["away"], s["hg"], s["ag"]):
        for t, gf, ga in ((h, hg, ag), (a, ag, hg)):
            e = tab.setdefault((lg, t), dict(p=0, w=0, d=0, l=0, gf=0, ga=0, pts=0))
            e["p"] += 1
            e["gf"] += int(gf)
            e["ga"] += int(ga)
            if gf > ga:
                e["w"] += 1; e["pts"] += 3
            elif gf == ga:
                e["d"] += 1; e["pts"] += 1
            else:
                e["l"] += 1
    return tab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", default=FIXTURES_URL)
    args = ap.parse_args()

    df = pd.read_csv("matches_clean.csv", parse_dates=["date"])
    df["season"] = df["season"].astype(str)
    df = df.dropna(subset=["oddsH", "oddsD", "oddsA"])
    df = df.sort_values(["date", "league"]).reset_index(drop=True)
    df["matchday"] = em.add_matchday(df)
    n = len(df)
    seasons = df["season"]
    y_idx = df["result"].map({"H": 0, "D": 1, "A": 2}).values.astype(int)
    y_all = np.eye(3)[y_idx]
    as_of = df["date"].max()
    current_season = seasons.iloc[-1]
    print(f"{n} matches, latest {as_of.date()}, current season {current_season}")

    # ---- Elo: pre-match gaps, probabilities, and the current ratings
    gap, ratings = el.run_elo(df, K=pm.K_STD, HA=pm.HA_STD)   # standard Elo (goal-difference version tested, no clear gain)
    tune_mask = seasons.isin(el.TUNE_SEASONS).values
    s_std, c_std, _ = el.fit_draw_model(gap[tune_mask], y_all[tune_mask])
    p_elo = el.probs_from_gap(gap, s_std, c_std)

    # ---- Poisson: tune, then walk-forward expected goals for 2022-23 onward
    d = pm.Data(df)
    best = tune_poisson(d, seasons, y_all)
    use = np.where((seasons != "2122").values)[0]
    print("Walk-forward Poisson expected goals (this takes a minute or two) ...")
    lh_u, la_u = pm.walk_forward_lambdas(d, use, best["hl"], best["ridge"])
    lh_all, la_all = np.full(n, np.nan), np.full(n, np.nan)
    lh_all[use], la_all[use] = lh_u, la_u
    p_pois = np.full((n, 3), np.nan)
    p_pois[use] = pm.outcome_probs(lh_u, la_u, best["rho"])
    p_model = 0.5 * p_pois + 0.5 * p_elo               # "Elo + Poisson average"
    p_market = sb.bookmaker_probs(df)

    # ---- final Poisson fit on everything, for upcoming fixtures and team ratings
    last_day = d.day.max() + 1
    xfit = pm.fit(d, np.arange(n), last_day, best["hl"], best["ridge"])
    att, de, mu, ha = pm.unpack(xfit, d)
    tix = {t: i for i, t in enumerate(d.teams)}
    lix = {l: i for i, l in enumerate(d.leagues)}

    def team_rates(team, league):
        i = tix.get(team)
        a_, d_ = (att[i], de[i]) if i is not None else (0.0, 0.0)
        m_ = mu[lix[league]]
        return float(np.exp(m_ + a_)), float(np.exp(m_ - d_))   # goals for / against vs average

    # ---- scorecard on the test seasons
    test = seasons.isin(el.TEST_SEASONS).values
    y = y_all[test]
    P = {"Bookmaker (market)": p_market[test], "Elo + Poisson average": p_model[test],
         "Poisson": p_pois[test], "Elo": p_elo[test]}
    try:                                    # logistic regression + gradient boosting (ml_models.py)
        import ml_models as ml
        print("Tuning logistic regression and gradient boosting ...")
        Xf = ml.build_features(df)
        cols_ml = ml.columns(Xf)
        best_C = ml.tune(ml.make_lr, ml.LR_GRID, Xf, y_idx, seasons, cols_ml)
        best_gb = ml.tune(ml.make_gb, ml.GB_GRID, Xf, y_idx, seasons, cols_ml)
        print(f"  chosen: logistic regression C={best_C}, gradient boosting {best_gb}")
        P["Logistic regression"] = ml.walk_forward(ml.make_lr, best_C, Xf, y_idx, seasons, cols_ml)[test]
        P["Gradient boosting"] = ml.walk_forward(ml.make_gb, best_gb, Xf, y_idx, seasons, cols_ml)[test]
    except Exception:
        import traceback; traceback.print_exc()
        print("Logistic regression / gradient boosting skipped; the scorecard shows the other models.")
    P["Base rates"] = np.tile(y_all[~test].mean(axis=0), (int(test.sum()), 1))
    rows = []
    for name, p in P.items():
        s = sb.score(name, p, y)
        rows.append(dict(name=name, accuracy=r4(s["accuracy"]), logLoss=r4(s["log_loss"]),
                         rps=r4(s["rps"])))
    ll = {k: pm.per_match_loss(v, y) for k, v in P.items()}
    gm, glo, ghi, _ = pm.boot_gain(ll["Elo + Poisson average"], ll["Bookmaker (market)"])
    edges = np.linspace(0, 1, 11)

    def calib(p):
        pp, yy = p.ravel(), y.ravel()
        which = np.digitize(pp, edges[1:-1])
        out = []
        for b in range(10):
            sel = which == b
            if sel.sum() >= 30:
                out.append([r4(pp[sel].mean()), r4(yy[sel].mean()), int(sel.sum())])
        return out

    models = dict(rows=rows, n=int(test.sum()), seasons=list(el.TEST_SEASONS),
                  gapVsMarket=dict(mean=r4(gm), lo=r4(glo), hi=r4(ghi)),  # model log loss minus market; positive = model worse
                  calibration=dict(model=calib(P["Elo + Poisson average"]),
                                   market=calib(P["Bookmaker (market)"])))

    # ---- histories, tables
    hist, h2h = build_histories(df)
    tab = standings(df, current_season)

    # ---- recent results with pre-match predictions
    recent_mask = (df["date"] >= as_of - pd.Timedelta(days=RECENT_DAYS)).values & ~np.isnan(lh_all)
    results = []
    for i in np.where(recent_mask)[0]:
        row = df.iloc[i]
        results.append(dict(
            date=row["date"].strftime("%Y-%m-%d"), league=row["league"], home=row["home"],
            away=row["away"], hg=int(row["hg"]), ag=int(row["ag"]), md=int(row["matchday"]),
            model=probs_list(p_model[i]), market=probs_list(p_market[i]),
            xg=[r4(lh_all[i]), r4(la_all[i])]))
    hit = lambda key: float(np.mean([np.argmax(x[key]) == (0 if x["hg"] > x["ag"] else 1 if x["hg"] == x["ag"] else 2)
                                     for x in results])) if results else None
    models["recentHit"] = dict(days=RECENT_DAYS, n=len(results), model=r4(hit("model")),
                               market=r4(hit("market")))

    # ---- upcoming fixtures
    fixtures = []
    try:
        try:
            fx = pd.read_csv(args.fixtures, encoding="latin-1", on_bad_lines="skip")
        except Exception as e:
            print(f"Could not read {args.fixtures} ({e}); trying the backup schedule only")
            fx = pd.DataFrame(columns=["Div", "Date", "Time", "HomeTeam", "AwayTeam", "B365H", "B365D", "B365A"])
        print(f"Fixtures file: {len(fx)} rows")
        fx.columns = [str(c).replace("\ufeff", "").replace("ï»¿", "").strip() for c in fx.columns]
        if "Div" not in fx.columns:
            alt = [c for c in fx.columns if c.lower() in ("div", "league", "division", "comp")]
            if alt:
                fx = fx.rename(columns={alt[0]: "Div"})
        print("  fixture columns:", list(fx.columns)[:10])
        fx = fx[fx["Div"].isin(LEAGUE_NAMES)].dropna(subset=["HomeTeam", "AwayTeam"]).copy()
        # Backup schedule (no odds) for matches football-data.co.uk has not listed yet
        try:
            import fixtures_fallback as ffb
            today0 = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize().to_pydatetime()
            extra, provisional = ffb.load_best(today0, FIXTURE_DAYS, list(tix))
            if len(extra):
                have = {(str(h).strip(), str(a).strip()) for h, a in zip(fx["HomeTeam"], fx["AwayTeam"])}
                extra = extra[[(h, a) not in have for h, a in zip(extra["HomeTeam"], extra["AwayTeam"])]]
                print(f"  backup schedule adds {len(extra)} matches without bookmaker odds")
                extra["provisional"] = provisional
                fx = pd.concat([fx, extra], ignore_index=True)
        except Exception as e:
            print(f"  backup schedule unavailable ({e})")
        fx["date"] = pd.to_datetime(fx["Date"], dayfirst=True, errors="coerce")
        fx = fx.dropna(subset=["date"])
        print(f"  {len(fx)} fixtures in the top-5 leagues with a valid date; latest result is {as_of.date()}")
        if len(fx)==0: print("  WARNING: fixtures.csv has no top-5 rows. Columns:", list(pd.read_csv(args.fixtures, encoding="latin-1", on_bad_lines="skip", nrows=1).columns)[:12])
        today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
        fx = fx[fx["date"] >= max(today - pd.Timedelta(days=0), as_of - pd.Timedelta(days=1))]   # drop matches already played
        print(f"  {len(fx)} of those are today or later")
        if len(fx):
            fx = fx[fx["date"] <= fx["date"].min() + pd.Timedelta(days=FIXTURE_DAYS)]
        fx = fx.sort_values(["date", "Time" if "Time" in fx.columns else "Div"]).reset_index(drop=True)
        odds = sb._coalesce_odds(fx)
        fx[["oddsH", "oddsD", "oddsA"]] = odds.values
        for _, f in fx.iterrows():
            lg, h, a = f["Div"], str(f["HomeTeam"]).strip(), str(f["AwayTeam"]).strip()
            if lg not in lix:
                print(f"  skipping {h} v {a}: no training data for league {lg}")
                continue
            for t in (h, a):
                if t not in tix:
                    print(f"  note: {t} is not in the training data; rated as an average team")
            lf_h, la_h = team_rates(h, lg)
            lam_h = float(np.exp(mu[lix[lg]] + ha[lix[lg]] + (att[tix[h]] if h in tix else 0.0)
                                 - (de[tix[a]] if a in tix else 0.0)))
            lam_a = float(np.exp(mu[lix[lg]] + (att[tix[a]] if a in tix else 0.0)
                                 - (de[tix[h]] if h in tix else 0.0)))
            eh, ea = ratings.get(h, 1500.0), ratings.get(a, 1500.0)
            pe = el.probs_from_gap(np.array([eh + pm.HA_STD - ea]), s_std, c_std)[0]
            pp = pm.outcome_probs(np.array([lam_h]), np.array([lam_a]), best["rho"])[0]
            pmod = 0.5 * pe + 0.5 * pp
            market = None
            if not np.isnan(f["oddsH"]):
                market = probs_list(sb.bookmaker_probs(pd.DataFrame(
                    [dict(oddsH=f["oddsH"], oddsD=f["oddsD"], oddsA=f["oddsA"])]))[0])
            pair = frozenset((h, a))
            fixtures.append(dict(
                date=local_dt(f["date"], f.get("Time"))[0],
                time=local_dt(f["date"], f.get("Time"))[1],
                league=lg, home=h, away=a, model=probs_list(pmod), market=market,
                provisional=bool(f.get("provisional") is True),
                odds=([round(float(f['oddsH']),2), round(float(f['oddsD']),2), round(float(f['oddsA']),2)] if market else None),
                xg=[r4(lam_h), r4(lam_a)], scores=scoreline_top(lam_h, lam_a, best["rho"]),
                elo=[int(round(eh)), int(round(ea))],
                homeForm=hist.get(h, [])[-FORM_N:], awayForm=hist.get(a, [])[-FORM_N:],
                h2h=h2h.get(pair, [])[-5:][::-1]))
    except Exception as e:                                   # fixtures are optional
        import traceback; traceback.print_exc()
        print(f"Could not load fixtures ({e}); the site will show results only.")

    # ---- tables and team ratings
    tables, teams = {}, {}
    for lg in LEAGUE_NAMES:
        rows_lg = [(t, e) for (l, t), e in tab.items() if l == lg]
        rows_lg.sort(key=lambda te: (-te[1]["pts"], -(te[1]["gf"] - te[1]["ga"]), -te[1]["gf"]))
        tables[lg] = [dict(rank=i + 1, team=t, gd=e["gf"] - e["ga"], form=hist[t][-FORM_N:], **e)
                      for i, (t, e) in enumerate(rows_lg)]
        order = sorted([t for t, _ in rows_lg], key=lambda t: -ratings.get(t, 1500.0))
        for k, t in enumerate(order):
            xgf, xga = team_rates(t, lg)
            teams[t] = dict(league=lg, elo=int(round(ratings.get(t, 1500.0))), eloRank=k + 1,
                            xgf=r4(xgf), xga=r4(xga), form=hist[t][-FORM_N:],
                            recent=hist[t][-8:][::-1])

    data = dict(
        meta=dict(asOf=as_of.strftime("%Y-%m-%d"), generated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                  matches=n, season=current_season, recentDays=RECENT_DAYS,
                  poisson=dict(halfLifeDays=best["hl"], ridge=best["ridge"], rho=best["rho"]),
                  elo=dict(K=pm.K_STD, homeAdvantage=pm.HA_STD), fixturesTimezone="America/Chicago"),
        leagues=[dict(code=c, name=v[0], country=v[1]) for c, v in LEAGUE_NAMES.items()
                 if c in set(df["league"])],
        fixtures=fixtures, results=results, tables=tables, teams=teams, models=models)
    with open("site_data.json", "w") as fh:
        json.dump(data, fh, separators=(",", ":"))
    print(f"\nWrote site_data.json: {len(fixtures)} upcoming fixtures, {len(results)} recent results, "
          f"{len(teams)} teams.")
    print("Model scorecard (test seasons):")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()

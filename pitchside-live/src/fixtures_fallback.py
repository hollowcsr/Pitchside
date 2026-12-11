"""Backup source for upcoming fixtures: openfootball's season schedule (no odds).

Used when football-data.co.uk's fixtures.csv has no (or few) top-5 matches. Matches from
football-data.co.uk keep their bookmaker odds; these extra ones show the model only.
"""
import difflib, json, os, urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from fetch_logos import ALIASES, norm          # reuse the short-name -> full-name table

BASE = "https://raw.githubusercontent.com/openfootball/football.json/master/{season}/{code}.json"
FILES = {"E0": "en.1", "SP1": "es.1", "D1": "de.1", "I1": "it.1", "F1": "fr.1"}
EXTRA = {  # openfootball spelling -> football-data.co.uk name
    "ACF Fiorentina": "Fiorentina", "Bologna FC 1909": "Bologna", "ES Troyes AC": "Troyes",
    "FC Internazionale Milano": "Inter", "Parma Calcio 1913": "Parma", "RCD Espanyol de Barcelona": "Espanol",
    "Racing Club de Lens": "Lens", "Rayo Vallecano de Madrid": "Vallecano", "Real Betis Balompié": "Betis",
    "Stade Rennais FC 1901": "Rennes",
}
API_CODES = {"E0": "PL", "SP1": "PD", "D1": "BL1", "I1": "SA", "F1": "FL1"}   # football-data.org competitions
UK_OFFSET = {"E0": 0, "SP1": 1, "D1": 1, "I1": 1, "F1": 1}      # hours ahead of UK time


def season_label(today):
    y = today.year if today.month >= 7 else today.year - 1
    return f"{y}-{str(y + 1)[2:]}"


def resolver(known):
    """Map an openfootball club name to the football-data.co.uk short name used in the model."""
    idx = {norm(k): k for k in known}
    for k, vs in ALIASES.items():
        if k in known:
            for v in vs:
                idx.setdefault(norm(v), k)
    def f(name):
        if EXTRA.get(name) in known:
            return EXTRA[name]
        n = norm(name)
        if n in idx:
            return idx[n]
        hit = difflib.get_close_matches(n, list(idx), n=1, cutoff=0.86)
        return idx[hit[0]] if hit else None
    return f


def load(today, days, known_teams, season=None):
    """DataFrame with Div, Date (dd/mm/YYYY), Time (UK), HomeTeam, AwayTeam for matches today..today+days."""
    season = season or season_label(today)
    res, rows, unmatched = resolver(set(known_teams)), [], set()
    lo, hi = today, today + timedelta(days=days)
    for div, code in FILES.items():
        try:
            with urllib.request.urlopen(BASE.format(season=season, code=code), timeout=30) as r:
                data = json.load(r)
        except Exception as e:
            print(f"  fallback: could not read {code} ({e})")
            continue
        for m in data.get("matches", []):
            try:
                d = datetime.strptime(m["date"], "%Y-%m-%d")
            except Exception:
                continue
            if not (lo <= d <= hi):
                continue
            t = m.get("time")
            if t:
                dt = datetime.strptime(f"{m['date']} {t}", "%Y-%m-%d %H:%M") - timedelta(hours=UK_OFFSET[div])
            else:
                dt = d
            names = []
            for key in ("team1", "team2"):
                raw = m[key]
                short = res(raw)
                if short is None:
                    unmatched.add(raw)
                    short = raw
                names.append(short)
            rows.append(dict(Div=div, Date=dt.strftime("%d/%m/%Y"), Time=dt.strftime("%H:%M") if t else None,
                             HomeTeam=names[0], AwayTeam=names[1]))
    if unmatched:
        print("  fallback: names not matched to the training data (rated as average teams):", sorted(unmatched))
    return pd.DataFrame(rows)


def load_api(today, days, known_teams, key):
    """Live, accurate fixtures from football-data.org (free key). Returns a DataFrame like load()."""
    res, rows, unmatched = resolver(set(known_teams)), [], set()
    uk = ZoneInfo("Europe/London")
    d0, d1 = today.strftime("%Y-%m-%d"), (today + timedelta(days=days)).strftime("%Y-%m-%d")
    for div, code in API_CODES.items():
        url = f"https://api.football-data.org/v4/competitions/{code}/matches?dateFrom={d0}&dateTo={d1}"
        try:
            req = urllib.request.Request(url, headers={"X-Auth-Token": key})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.load(r)
        except Exception as e:
            print(f"  api: could not read {code} ({e})")
            continue
        for m in data.get("matches", []):
            if m.get("status") in ("FINISHED", "CANCELLED", "AWARDED"):
                continue
            try:
                dt = datetime.fromisoformat(m["utcDate"].replace("Z", "+00:00")).astimezone(uk)
            except Exception:
                continue
            names = []
            for side in ("homeTeam", "awayTeam"):
                t = m.get(side) or {}
                raw = t.get("name") or t.get("shortName") or ""
                short = res(raw) or (res(t.get("shortName") or "") if t.get("shortName") else None)
                if short is None:
                    unmatched.add(raw)
                    short = raw
                names.append(short)
            rows.append(dict(Div=div, Date=dt.strftime("%d/%m/%Y"), Time=dt.strftime("%H:%M"),
                             HomeTeam=names[0], AwayTeam=names[1]))
    if unmatched:
        print("  api: names not matched to the training data (rated as average teams):", sorted(unmatched))
    return pd.DataFrame(rows)


def load_best(today, days, known_teams):
    """(DataFrame, provisional). Uses the football-data.org API when FOOTBALL_DATA_API_KEY is set."""
    key = os.environ.get("FOOTBALL_DATA_API_KEY", "").strip()
    if key:
        df = load_api(today, days, known_teams, key)
        if len(df):
            print(f"  fixtures: {len(df)} matches from the football-data.org API")
            return df, False
        print("  fixtures: the API returned nothing; using the season schedule instead")
    else:
        print("  fixtures: no FOOTBALL_DATA_API_KEY set; using the season schedule (dates may be out of date)")
    return load(today, days, known_teams), True

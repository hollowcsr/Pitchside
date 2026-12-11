"""Download the club-logo dataset from Kaggle and match the images to our team names.

    python src/fetch_logos.py              # downloads with kagglehub
    python src/fetch_logos.py --dir PATH   # use an already-downloaded folder (testing)

Put any badge you saved yourself in extra_logos/ (file name = team name, e.g. "Man City.png"); those win over Kaggle.
Writes site/logos/<team>.<ext> and site/logos.json ({team name: file}). Never fails the build:
teams without a match keep their drawn shield badge, and the unmatched names are printed so
an alias can be added to ALIASES below.
"""
import argparse, difflib, json, os, re, shutil, sys, unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = os.path.join(ROOT, "site")
DATASET = "alexteboul/top-5-football-leagues-club-logos"
EXT = {".png", ".jpg", ".jpeg", ".webp", ".svg"}
NOISE = {"fc", "cf", "afc", "sc", "ac", "as", "ss", "ssc", "us", "ud", "ca", "rc", "ogc", "sv", "tsg", "vfb", "fsv", "bc",
         "cfc", "osc", "sco", "estac", "aj", "calcio", "club", "de", "futbol", "logo", "badge", "crest", "1", "05", "04",
         "1907", "1899", "1846", "the", "football", "sad"}

# football-data.co.uk short name -> fuller names the logo files may use
ALIASES = {
    "Man United": ["manchester united"], "Man City": ["manchester city"], "Nott'm Forest": ["nottingham forest"],
    "Newcastle": ["newcastle united"], "Tottenham": ["tottenham hotspur", "spurs"], "Brighton": ["brighton hove albion"],
    "Leeds": ["leeds united"], "Hull": ["hull city"], "Ipswich": ["ipswich town"], "Coventry": ["coventry city"],
    "Bournemouth": ["afc bournemouth"], "Wolves": ["wolverhampton wanderers"], "West Ham": ["west ham united"],
    "Ath Bilbao": ["athletic club", "athletic bilbao"], "Ath Madrid": ["atletico madrid", "atletico de madrid"],
    "Betis": ["real betis"], "Celta": ["celta vigo", "celta de vigo"], "Sociedad": ["real sociedad"],
    "Vallecano": ["rayo vallecano"], "Espanol": ["espanyol", "rcd espanyol"], "Alaves": ["deportivo alaves"],
    "La Coruna": ["deportivo la coruna", "deportivo de la coruna"], "Santander": ["racing santander", "racing de santander"],
    "Malaga": ["malaga cf"], "Milan": ["ac milan"], "Inter": ["inter milan", "internazionale", "fc internazionale"],
    "Roma": ["as roma"], "Paris SG": ["paris saint germain", "psg"], "Marseille": ["olympique marseille", "olympique de marseille"],
    "Lyon": ["olympique lyonnais", "olympique lyon"], "Lille": ["lille osc"], "Monaco": ["as monaco"],
    "Nice": ["ogc nice"], "Rennes": ["stade rennais"], "Brest": ["stade brestois"], "Strasbourg": ["rc strasbourg alsace"],
    "Ein Frankfurt": ["eintracht frankfurt"], "FC Koln": ["koln", "1 fc koln", "cologne"], "M'gladbach": ["borussia monchengladbach", "monchengladbach", "gladbach"],
    "Dortmund": ["borussia dortmund"], "Leverkusen": ["bayer leverkusen", "bayer 04 leverkusen"], "Bayern Munich": ["bayern munchen", "bayern munich", "fc bayern"],
    "Mainz": ["mainz 05", "fsv mainz 05"], "Werder Bremen": ["werder bremen", "sv werder bremen"], "Stuttgart": ["vfb stuttgart"],
    "Union Berlin": ["1 fc union berlin", "union berlin"], "Hamburg": ["hamburger sv"], "RB Leipzig": ["rasenballsport leipzig", "rb leipzig"],
    "Schalke 04": ["schalke", "fc schalke 04"], "Hoffenheim": ["tsg 1899 hoffenheim", "tsg hoffenheim"], "Freiburg": ["sc freiburg"],
    "Elversberg": ["sv 07 elversberg", "sv elversberg"], "Paderborn": ["sc paderborn 07", "paderborn 07"],
    "Paris FC": ["paris fc"], "Le Havre": ["le havre ac"], "Le Mans": ["le mans fc"], "Troyes": ["estac troyes"],
}


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s.replace("'", ""))
    return " ".join(w for w in s.split() if w not in NOISE)


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()).strip("-")


def collect(path):
    files = {}
    for dp, _, fns in os.walk(path):
        for fn in fns:
            stem, ext = os.path.splitext(fn)
            if ext.lower() in EXT:
                files.setdefault(norm(stem), os.path.join(dp, fn))
    return files


def exact(team, files):
    """Exact name or alias match only (returns the file key and path)."""
    for c in [norm(team)] + [norm(a) for a in ALIASES.get(team, [])]:
        if c in files:
            return c, files[c]
    return None, None


def loose(team, files, claimed=()):
    """Whole-word containment, then close spelling. Never takes a file another team matched exactly."""
    cands = [norm(team)] + [norm(a) for a in ALIASES.get(team, [])]
    keys = [k for k in files if k not in claimed]
    for c in cands:
        for k in keys:
            if c and (f" {c} " in f" {k} " or f" {k} " in f" {c} ") and min(len(c), len(k)) >= 4:
                return files[k]
    best = max(((difflib.SequenceMatcher(None, c, k).ratio(), k) for c in cands for k in keys), default=(0, None))
    return files[best[1]] if best[0] >= 0.86 else None


def match(team, files, claimed=()):
    k, path = exact(team, files)
    return path or loose(team, files, claimed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir")
    args = ap.parse_args()
    path = args.dir
    if not path:
        import kagglehub
        path = kagglehub.dataset_download(DATASET)
    print("Logo dataset at", path)
    files = collect(path)
    print(len(files), "logo images found")
    extra_dir = os.path.join(ROOT, "extra_logos")      # your own files, used first
    extra = collect(extra_dir) if os.path.isdir(extra_dir) else {}
    if extra:
        print(len(extra), "images in extra_logos/")
    with open(os.path.join(SITE, "site_data.json"), encoding="utf-8") as fh:
        teams = sorted(json.load(fh)["teams"])
    out_dir = os.path.join(SITE, "logos")
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir)
    mapping, missing = {}, []
    claimed = set()                    # files that some team matched by exact name; loose matches can't reuse them
    for t in teams:
        for pool in (extra, files):
            k, _ = exact(t, pool) if pool else (None, None)
            if k:
                claimed.add(k)
    for t in teams:
        src = (match(t, extra, claimed) if extra else None) or match(t, files, claimed)
        if not src:
            missing.append(t)
            continue
        ext = os.path.splitext(src)[1].lower()
        dst = f"{slug(t)}{ext}"
        shutil.copy(src, os.path.join(out_dir, dst))
        mapping[t] = f"logos/{dst}"
    with open(os.path.join(SITE, "logos.json"), "w", encoding="utf-8") as fh:
        json.dump(mapping, fh, ensure_ascii=False, separators=(",", ":"))
    print(f"matched {len(mapping)}/{len(teams)} teams")
    if missing:
        print("No logo found for:", ", ".join(missing))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:                     # logos are optional
        print(f"Logo step skipped: {e}")
        sys.exit(0)

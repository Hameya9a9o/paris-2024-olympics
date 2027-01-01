"""Load and clean the Kaggle "Paris 2024 Olympic Summer Games" CSV files."""
import ast
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import geo

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("OLYMPICS_DATA_DIR", ROOT / "data"))
KAGGLE_ID = "piterfm/paris-2024-olympic-summer-games"
FILES = ["athletes", "medals", "medallists", "events", "schedules", "venues"]
MEDALS = ["Gold", "Silver", "Bronze"]
GAMES_START = pd.Timestamp("2024-07-26")


@dataclass
class Olympics:
    athletes: pd.DataFrame    # one row per athlete
    entries: pd.DataFrame     # one row per athlete x discipline
    medals: pd.DataFrame      # one row per medal awarded (a team medal counts once)
    medallists: pd.DataFrame  # one row per athlete x medal
    events: pd.DataFrame
    schedules: pd.DataFrame
    venues: pd.DataFrame


def parse_list(value):
    """"['Judo', 'Wrestling']" -> ["Judo", "Wrestling"]; tolerant of plain text and blanks."""
    if isinstance(value, list):
        return value
    if value is None or pd.isna(value) or not str(value).strip():
        return []
    try:
        out = ast.literal_eval(str(value))
        return [str(x).strip() for x in out] if isinstance(out, (list, tuple, set)) else [str(out)]
    except (ValueError, SyntaxError):
        return [x.strip(" '\"[]") for x in str(value).split(",") if x.strip(" '\"[]")]


def _read(folder, name):
    hits = sorted(Path(folder).rglob(f"{name}.csv"))
    if not hits:
        raise FileNotFoundError(
            f"{name}.csv not found in {folder}. Run `python download_data.py`, or download "
            f"https://www.kaggle.com/datasets/{KAGGLE_ID} and unzip it into that folder.")
    return pd.read_csv(hits[0], low_memory=False)


def _need(df, name, cols):
    missing = [c for c in cols if c not in df]
    if missing:
        raise ValueError(f"{name}.csv is missing expected columns {missing}; it has {list(df.columns)}")


def _code(s):
    """Athlete ids can be read as int, float or text depending on blanks."""
    return s.astype("string").str.replace(r"\.0$", "", regex=True)


def _medal(s):
    return s.astype(str).str.extract(r"(Gold|Silver|Bronze)", expand=False)


def load(folder=None):
    folder = Path(folder or DATA_DIR)
    raw = {n: _read(folder, n) for n in FILES}

    a = raw["athletes"]
    _need(a, "athletes", ["code", "name", "gender", "country_code", "disciplines", "birth_date"])
    a["code"] = _code(a["code"])
    a = a.drop_duplicates("code").copy()
    a["country"] = a["country"].fillna(a["country_code"]) if "country" in a else a["country_code"]
    a["birth_date"] = pd.to_datetime(a["birth_date"], errors="coerce")
    a["age"] = ((GAMES_START - a["birth_date"]).dt.days / 365.25).round(1)
    for c, low in (("height", 100), ("weight", 25)):  # the source writes 0 for "unknown"
        v = pd.to_numeric(a[c], errors="coerce") if c in a else pd.Series(float("nan"), a.index)
        a[c] = v.where(v >= low)
    a["disciplines"] = a["disciplines"].map(parse_list)
    a["events"] = a["events"].map(parse_list) if "events" in a else [[] for _ in range(len(a))]
    a["continent"] = a["country_code"].map(geo.continent)

    m = raw["medals"]
    _need(m, "medals", ["medal_type", "country_code", "discipline", "event"])
    m["medal"] = _medal(m["medal_type"])
    m = m.dropna(subset=["medal"]).copy()
    names = a.drop_duplicates("country_code").set_index("country_code")["country"]
    m["country"] = m["country_code"].map(names).fillna(m.get("country", m["country_code"]))
    m["continent"] = m["country_code"].map(geo.continent)
    m["iso3"] = m["country_code"].map(geo.iso3)

    w = raw["medallists"]
    id_col = "code_athlete" if "code_athlete" in w else "code"
    _need(w, "medallists", ["medal_type", "discipline", id_col])
    w["code"], w["medal"] = _code(w[id_col]), _medal(w["medal_type"])
    w = w.dropna(subset=["medal"]).copy()

    a["medals_won"] = a["code"].map(w.groupby("code").size()).fillna(0).astype(int)
    e = a.explode("disciplines").rename(columns={"disciplines": "discipline"}).dropna(subset=["discipline"])
    won = set(zip(w["code"], w["discipline"]))
    e["medallist"] = [int(k in won) for k in zip(e["code"], e["discipline"])]

    s = raw["schedules"]
    _need(s, "schedules", ["start_date", "end_date", "discipline", "event", "venue"])
    # Keep the printed Paris wall-clock time: drop the UTC offset instead of converting it.
    for c in ("start_date", "end_date"):
        s[c] = pd.to_datetime(s[c].astype(str).str.replace(r"(Z|[+-]\d\d:?\d\d)$", "", regex=True), errors="coerce")
    s = s.dropna(subset=["start_date", "end_date"]).copy()
    if "status" in s:
        s = s[s["status"] != "CANCELLED"].copy()
    s["day"] = s["start_date"].dt.normalize()
    flag = s["event_medal"] if "event_medal" in s else 0
    s["is_medal"] = pd.to_numeric(flag, errors="coerce").fillna(0).gt(0) if "event_medal" in s else False

    v = raw["venues"]
    _need(v, "venues", ["venue", "sports"])
    v["sports"] = v["sports"].map(parse_list)
    xy = v["venue"].map(geo.venue_coords)
    v["lat"], v["lon"] = pd.to_numeric(xy.str[0]), pd.to_numeric(xy.str[1])
    # "La Concorde 1" or "Roland-Garros Stadium" in the schedule -> the matching name in venues.csv
    names = {geo.venue_coords(n): n for n in v["venue"]}
    names.pop((None, None), None)
    s["venue"] = [names.get(geo.venue_coords(n), n) for n in s["venue"]]

    return Olympics(a.reset_index(drop=True), e.reset_index(drop=True), m.reset_index(drop=True),
                    w.reset_index(drop=True), raw["events"], s.reset_index(drop=True), v)


def apply_filters(d, countries=None, sports=None, medals=None):
    """Global filters. Empty country/sport means "all".

    When only some medal types are ticked, the athletes are narrowed to winners of those medals.
    Schedules carry no country, so a country (or medal) filter keeps the disciplines
    in which the remaining athletes competed.
    """
    medals = MEDALS if medals is None else medals
    partial = set(medals) != set(MEDALS)
    m, w, e, s = d.medals, d.medallists, d.entries, d.schedules
    m, w = m[m.medal.isin(medals)], w[w.medal.isin(medals)]
    if countries:
        m, e = m[m.country_code.isin(countries)], e[e.country_code.isin(countries)]
    if sports:
        m, w, e, s = (x[x.discipline.isin(sports)] for x in (m, w, e, s))
    if partial:
        keys = set(zip(w.code, w.discipline))
        e = e[[k in keys for k in zip(e.code, e.discipline)]]
    if countries or partial:
        s = s[s.discipline.isin(e.discipline.unique())]
    a = d.athletes[d.athletes.code.isin(e.code.unique())]
    w = w[w.code.isin(a.code)]
    v = d.venues[d.venues.venue.isin(s.venue.unique())] if (countries or sports or partial) else d.venues
    return Olympics(a, e, m, w, d.events, s, v)

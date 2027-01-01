"""SYNTHETIC data with the Kaggle schema, for tests only. It is not Olympic data."""
import numpy as np
import pandas as pd


def write(folder, n=1500, seed=0):
    rng = np.random.default_rng(seed)
    nocs = {"FRA": "France", "USA": "United States", "CHN": "China", "KEN": "Kenya", "BRA": "Brazil",
            "AUS": "Australia", "AIN": "AIN", "JPN": "Japan", "GER": "Germany", "ALG": "Algeria", "ITA": "Italy"}
    sports = ["Judo", "Swimming", "Athletics", "Handball", "Fencing", "Surfing", "Sailing"]
    cc = rng.choice(list(nocs), n, p=[.15, .2, .15, .05, .08, .1, .02, .1, .08, .03, .04])
    dis = rng.choice(sports, n)
    a = pd.DataFrame({
        "code": 1500000 + np.arange(n), "name": [f"TEST Athlete{i}" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], n), "function": "Athlete", "country_code": cc,
        "country": [nocs[c] for c in cc], "height": rng.choice([0, 170, 180, 192], n), "weight": 0.0,
        "disciplines": [f"['{x}']" for x in dis], "events": [f"[\"Men's {x}\", 'Mixed {x}']" for x in dis],
        "birth_date": pd.to_datetime("1985-01-01") + pd.to_timedelta(rng.integers(0, 8000, n), "D"),
        "birth_place": "Testville", "coach": "<b>Coach</b>", "occupation": "Student"})
    a["birth_date"] = a["birth_date"].dt.strftime("%Y-%m-%d")
    win = rng.random(n) < np.where(np.isin(cc, ["USA", "CHN"]), .3, .08)
    w = a[win].copy()
    w["medal_type"] = rng.choice(["Gold Medal", "Silver Medal", "Bronze Medal"], len(w))
    w["discipline"], w["event"] = dis[win], "Event"
    w["code_athlete"] = w["code"].astype(float)
    m = w[["medal_type", "name", "gender", "discipline", "event", "country_code", "country"]]
    venues = {"Judo": "Champ-de-Mars Arena", "Swimming": "Paris La Défense Arena", "Athletics": "Stade de France",
              "Handball": "Pierre Mauroy Stadium", "Fencing": "Grand Palais", "Surfing": "Teahupo'o, Tahiti",
              "Sailing": "Marseille Marina"}
    s = []
    for i in range(300):
        x = sports[i % 7]
        t = pd.Timestamp("2024-07-27 09:00") + pd.Timedelta(days=i % 15, hours=int(rng.integers(0, 10)))
        s.append([t.strftime("%Y-%m-%dT%H:%M:%S+02:00"), (t + pd.Timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S+02:00"),
                  x, f"{x} final", int(i % 4 == 0), "Final", venues[x]])
    out = {"athletes": a, "medallists": w.drop(columns=["code", "disciplines", "events"]), "medals": m,
           "events": pd.DataFrame({"event": [f"Men's {x}" for x in sports], "sport": sports}),
           "schedules": pd.DataFrame(s, columns=["start_date", "end_date", "discipline", "event", "event_medal",
                                                 "phase", "venue"]),
           "venues": pd.DataFrame({"venue": list(venues.values()), "sports": [f"['{k}']" for k in venues],
                                   "date_start": "2024-07-27T09:00:00", "date_end": "2024-08-10T18:00:00"})}
    folder.mkdir(parents=True, exist_ok=True)
    for k, v in out.items():
        v.to_csv(folder / f"{k}.csv", index=False)

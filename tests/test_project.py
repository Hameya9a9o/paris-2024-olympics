"""Run with `python -m pytest`. Uses synthetic data, never the real files."""
import numpy as np
import pandas as pd
import pytest

from olympics import charts, geo, tracking
from olympics.data import apply_filters, load, parse_list
from olympics.model import FEATURES, MedalModel, Predictor, base_frame, context, groups_of
from tests.fixture import write


@pytest.fixture(scope="session")
def d(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    write(folder, 800)
    return load(folder)


def test_parse_list():
    assert parse_list("['Judo', \"Men's Team\"]") == ["Judo", "Men's Team"]
    assert parse_list(float("nan")) == [] and parse_list("Judo, Golf") == ["Judo", "Golf"]


def test_load_cleans(d):
    assert d.athletes.height.min() >= 100 and d.athletes.weight.isna().all()
    assert d.entries.medallist.sum() == len(d.medallists) == len(d.medals)  # ids match despite float codes
    assert d.schedules.start_date.iloc[0].hour >= 9  # Paris time kept
    assert d.venues.lat.notna().all()


def test_filters(d):
    f = apply_filters(d, ["FRA"], ["Judo"], ["Gold"])
    assert set(f.medals.country_code) <= {"FRA"} and set(f.medals.medal) <= {"Gold"}
    assert set(f.athletes.code) == set(f.medallists.code)
    assert set(f.schedules.discipline) <= {"Judo"}
    assert len(apply_filters(d).athletes) == len(d.athletes)
    assert apply_filters(d, medals=[]).medals.empty


@pytest.mark.parametrize("args", [(None, None, None), (["FRA"], ["Judo"], ["Gold"]), (None, None, []), (["AIN"], None, None)])
def test_every_chart_renders(d, args):
    f = apply_filters(d, *args)
    t = charts.medal_table(f.medals)
    figs = [charts.donut(f.medals), charts.medal_bars(t, "x"), charts.medal_bars(t, "x", False), charts.choropleth(f.medals),
            charts.hierarchy(f.medals), charts.continents(f.medals), charts.ages(f.entries), charts.ages(f.entries, "Box"),
            charts.genders(f.entries), charts.gantt(f.schedules), charts.gantt(f.schedules, "2024-07-28"),
            charts.venue_map(f.venues, f.schedules)]
    assert all(x.to_json() for x in figs) and "kpi" in charts.kpis(f)
    for fig in figs:
        dark = charts.themed(fig, True)
        assert dark.layout.paper_bgcolor == charts.DARK["#ffffff"] and len(dark.data) == len(fig.data)


def test_profile_escapes_html(d):
    x = load_evil = d.athletes.copy()
    x.loc[0, "name"] = "<script>alert(1)</script>Eve"
    d2 = type(d)(load_evil, *[getattr(d, k) for k in ("entries", "medals", "medallists", "events", "schedules", "venues")])
    assert "<script" not in charts.profile(d2, x.code[0])


def test_model_has_no_leak_and_explains(d):
    e = d.entries.reset_index(drop=True)
    ctx, y, g = context(e), e.medallist.to_numpy(), groups_of(e)
    X = base_frame(e, ctx)
    # Labels shuffled: an honest pipeline must fall to chance on held-out groups.
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    y0 = np.random.default_rng(1).permutation(y)
    oof = np.zeros(len(y0))
    for tr, te in GroupKFold(5).split(X, y0, g):
        oof[te] = MedalModel("hist_gb", {"max_iter": 50}).fit(X.iloc[tr], y0[tr], g[tr]).proba(X.iloc[te])
    assert 0.38 < roc_auc_score(y0, oof) < 0.62

    models = [MedalModel("hist_gb", {"max_iter": 50}).fit(X, y, g)]
    p = Predictor(models, ctx, X.head(100), oof, {})
    row = p.row("USA", "Judo", "Female", 25, None, 1)
    prob, low, high = p.predict(row)
    assert 0 <= low <= prob <= high <= 1
    why = p.explain(row, permutations=300)
    gap = prob - models[0].proba(X.head(100)).mean()
    assert set(why) == set(FEATURES) and abs(sum(why.values()) - gap) < 0.05


def test_monitor_survives_wandb_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "start", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
    m = tracking.InferenceMonitor(np.linspace(0, .5, 100), tmp_path / "log.csv", "v")
    for i in range(20):
        m.prediction({"age": 20}, 0.45, 5.0)
    m.feedback(1, True)
    assert m.drift() > 0.25 and "down" in m.error
    assert len(pd.read_csv(tmp_path / "log.csv")) == 21


def test_geo():
    assert geo.iso3("GER") == "DEU" and geo.continent("AIN") == geo.NEUTRAL
    assert geo.venue_coords("Château de Versailles")[0] == pytest.approx(48.814)

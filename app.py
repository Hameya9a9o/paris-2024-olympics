"""Paris 2024 Olympics: analytics dashboard + medal predictor (Gradio)."""
import os
import time

import gradio as gr
import joblib
import pandas as pd

from download_data import download
from olympics import charts, tracking
from olympics.data import DATA_DIR, FILES, MEDALS, ROOT, apply_filters, load
from olympics.model import LABELS

# The dataset is not committed: a fresh clone or Space downloads it on first start.
if not all(any(DATA_DIR.rglob(f"{f}.csv")) for f in FILES):
    download()
D = load()
MODEL = joblib.load(ROOT / "artifacts" / "model.joblib")
META = MODEL.meta
MONITOR = tracking.InferenceMonitor(MODEL.reference, ROOT / "logs" / "inference.csv", META["version"])

NOCS = sorted({(f"{c} ({k})", k) for k, c in zip(D.athletes.country_code, D.athletes.country)})
SPORTS = sorted(set(D.entries.discipline) | set(D.medals.discipline))
MODEL_SPORTS = sorted(MODEL.ctx["field"])
DAYS = ["All days"] + [f"{x:%Y-%m-%d}" for x in sorted(D.schedules.day.unique())]

CSS = """
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:12px}
.kpi{background:#fff;border:1px solid #e7e7e7;border-radius:10px;padding:14px 16px}
.kpi span{display:block;color:#666;font-size:13px}.kpi strong{font-size:30px;color:#191919;font-weight:650}
.card{display:flex;gap:24px;flex-wrap:wrap;background:#fff;border:1px solid #e7e7e7;border-radius:10px;padding:20px;color:#191919}
.card>div:last-child{flex:1;min-width:260px}.card h3{margin:0 0 10px;font-size:22px;color:#191919}
.face{width:120px;height:120px;border-radius:50%;object-fit:cover;background:#cce3fd;color:#0e3d7e;display:flex;
align-items:center;justify-content:center;font-size:40px;font-weight:650;flex:none}
.card dl{display:grid;grid-template-columns:110px 1fr;gap:5px 12px;margin:0}.card dt{color:#666}.card dd{margin:0}
.card ul{list-style:none;padding:0;margin:14px 0 0}.card li i{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:8px}
.result strong{font-size:44px;line-height:1.1;color:#191919}.result p{margin:6px 0;color:#444}
"""
FORCE_LIGHT = "() => { document.body.classList.remove('dark'); }"


def athlete_choices(a):
    return [(f"{n} ({c})", k) for n, c, k in sorted(zip(a.name, a.country_code, a.code))]


def refresh(countries, sports, medals, compare, athlete, age_kind, day, area):
    d = apply_filters(D, countries, sports, medals)
    table = charts.medal_table(d.medals)
    versus = charts.medal_table(apply_filters(D, compare, sports, medals).medals) if compare else table
    choices = athlete_choices(d.athletes)
    codes = set(d.athletes.code)
    if athlete not in codes:  # default to the most decorated athlete in the selection
        athlete = d.athletes.sort_values("medals_won", ascending=False).code.iloc[0] if codes else None
    return (charts.kpis(d), charts.donut(d.medals), charts.medal_bars(table.head(10), "Top 10 medal standings"), table,
            charts.choropleth(d.medals), charts.hierarchy(d.medals), charts.continents(d.medals),
            charts.medal_bars(versus.head(10 if compare or countries else 5), "Country comparison", False),
            gr.update(choices=choices, value=athlete), charts.profile(D, athlete),
            charts.ages(d.entries, age_kind), charts.genders(d.entries),
            charts.gantt(d.schedules, day), charts.venue_map(d.venues, d.schedules, area),
            charts.venue_table(d.venues, d.schedules))


def monitor_view():
    shift = MONITOR.drift()
    votes = sum(MONITOR.votes.values())
    if shift is None:
        drift = f"needs {MONITOR.MIN_PSI} predictions"
    else:
        drift = f"{shift:.2f} ({'stable' if shift < .1 else 'moderate shift' if shift < .25 else 'strong shift'})"
    lat = [r["latency_ms"] for r in MONITOR.rows]
    text = (f"**Predictions:** {MONITOR.count} · **Median latency:** {pd.Series(lat).median():.0f} ms · " if lat
            else "**Predictions:** 0 · ")
    text += (f"**Helpful votes:** {MONITOR.votes['up']}/{votes} · **Drift (PSI):** {drift} · "
             f"**W&B mode:** {tracking.mode()}")
    url = getattr(MONITOR.run, "url", None)
    if url:
        text += f" · [Open the W&B run]({url})"
    if MONITOR.error:
        text += f"\n\n⚠️ W&B logging failed: {MONITOR.error}"
    a, b = charts.monitoring(MONITOR)
    return text, a, b, pd.DataFrame(MONITOR.rows).head(20)


def predict(country, sport, gender, age, height, n_events):
    if not country or not sport:
        raise gr.Error("Choose a country and a sport.")
    if age is None or not 10 <= age <= 75:
        raise gr.Error("Enter an age between 10 and 75.")
    if height and not 120 <= height <= 230:
        raise gr.Error("Enter a height between 120 and 230 cm, or 0 if unknown.")
    t0 = time.perf_counter()
    X = MODEL.row(country, sport, gender, age, height, n_events)
    p, low, high = MODEL.predict(X)
    why = MODEL.explain(X)
    ms = (time.perf_counter() - t0) * 1000
    pid = MONITOR.prediction({"country": country, "sport": sport, "gender": gender, "age": age,
                              "height": height or None, "n_events": n_events}, p, ms)
    ratio = p / META["medal_rate"]
    spread = high - low
    sure = "High" if spread < .05 else "Medium" if spread < .15 else "Low"
    note = ("" if (country, sport) in MODEL.ctx["team_in_discipline"]
            else "<p>This country entered nobody in this sport in Paris, so this is a hypothetical case.</p>")
    out = (f"<div class='card result'><div><p>Estimated chance of winning a medal</p><strong>{p:.0%}</strong>"
           f"<p>{ratio:.1f} times the average athlete ({META['medal_rate']:.0%})</p>"
           f"<p><b>Confidence: {sure}.</b> The {len(MODEL.models)} models of the ensemble answer between {low:.0%} and {high:.0%}.</p>{note}</div></div>")
    return (out, charts.contributions(why, LABELS), pid, gr.update(interactive=True), gr.update(interactive=True), "",
            *monitor_view())


def vote(pid, helpful):
    if pid:
        MONITOR.feedback(pid, helpful)
    return (gr.update(interactive=False), gr.update(interactive=False), "Thank you, your feedback is logged.",
            *monitor_view())


def model_card():
    t = META["test"]
    return (f"**Model:** `{META['model']}`, version {META['version']}, {META['train_rows']:,} training rows, "
            f"{META['test_rows']:,} test rows from country-sport squads never seen in training.\n\n"
            f"| Test metric | Value | How to read it |\n|---|---|---|\n"
            f"| ROC AUC | {t['roc_auc']:.3f} | 0.5 is chance, 1 is perfect |\n"
            f"| PR AUC | {t['pr_auc']:.3f} | chance level is the medal rate, {META['medal_rate']:.3f} |\n"
            f"| Log-loss | {t['log_loss']:.3f} | {META['test_log_loss_no_model']:.3f} without a model; lower is better |\n"
            f"| Precision in the top 10% | {META['top_decile_precision']:.0%} | share of real medallists among the highest scores |\n\n"
            "**Limits:** the model learns from one edition of the Games, and a country's medal record comes from those same "
            "Games. It describes what went with success in Paris; it is not a forecast for another edition.")


with gr.Blocks(title="Paris 2024 Olympics") as demo:
    gr.Markdown("# Paris 2024 Olympics\nExplore the Games, then estimate an athlete's chance of a medal.")
    with gr.Row():
        f_country = gr.Dropdown(NOCS, multiselect=True, label="Country (NOC)", info="Empty means all", scale=3)
        f_sport = gr.Dropdown(SPORTS, multiselect=True, label="Sport", info="Empty means all", scale=3)
        f_medal = gr.CheckboxGroup(MEDALS, value=MEDALS, label="Medal type",
                                   info="Fewer than three: only winners of those medals", scale=2)
        reset = gr.Button("Reset filters", scale=1)

    with gr.Tab("Overview"):
        o_kpi = gr.HTML()
        with gr.Row():
            o_donut, o_top = gr.Plot(show_label=False, scale=2), gr.Plot(show_label=False, scale=3)
        with gr.Accordion("Full medal table", open=False):
            o_table = gr.Dataframe(interactive=False, show_label=False)
    with gr.Tab("World and continents"):
        g_map = gr.Plot(show_label=False)
        g_tree = gr.Plot(show_label=False)
        f_compare = gr.Dropdown(NOCS, multiselect=True, max_choices=10, label="Countries to compare",
                                info="Empty: the filtered countries, or the top 5")
        with gr.Row():
            g_comp, g_cont = gr.Plot(show_label=False), gr.Plot(show_label=False)
    with gr.Tab("Athletes"):
        f_athlete = gr.Dropdown([], label="Find an athlete", info="Type a name", filterable=True)
        a_card = gr.HTML()
        f_age = gr.Radio(["Violin", "Box"], value="Violin", label="Age chart")
        a_age = gr.Plot(show_label=False)
        a_gender = gr.Plot(show_label=False)
    with gr.Tab("Schedule and venues"):
        f_day = gr.Dropdown(DAYS, value="All days", label="Day")
        s_gantt = gr.Plot(show_label=False)
        f_area = gr.Radio(["Paris region", "France", "World (with Tahiti)"], value="Paris region", label="Map area")
        s_map = gr.Plot(show_label=False)
        with gr.Accordion("Venue list", open=False):
            s_table = gr.Dataframe(interactive=False, show_label=False)
    with gr.Tab("Medal predictor (AI)"):
        gr.Markdown("Describe an athlete. The filters above do not affect this tab.")
        with gr.Row():
            with gr.Column(scale=2):
                p_country = gr.Dropdown(NOCS, value="FRA" if "FRA" in dict(map(reversed, NOCS)) else NOCS[0][1], label="Country")
                p_sport = gr.Dropdown(MODEL_SPORTS, value="Judo" if "Judo" in MODEL_SPORTS else MODEL_SPORTS[0], label="Sport")
                p_gender = gr.Radio(["Female", "Male"], value="Female", label="Gender")
                p_age = gr.Slider(12, 65, value=26, step=1, label="Age")
                p_height = gr.Number(value=0, label="Height in cm (0 if unknown)")
                p_events = gr.Slider(1, 8, value=1, step=1, label="Number of events entered")
                p_go = gr.Button("Estimate the chance of a medal", variant="primary")
            with gr.Column(scale=3):
                p_out = gr.HTML("<div class='card'>The estimate will appear here.</div>")
                p_why = gr.Plot(show_label=False)
                with gr.Row():
                    up = gr.Button("👍 Helpful", interactive=False)
                    down = gr.Button("👎 Not helpful", interactive=False)
                p_thanks = gr.Markdown()
        pid = gr.State()
        with gr.Accordion("About the model", open=False):
            gr.Markdown(model_card())
            with gr.Row():
                gr.Plot(charts.calibration(META), show_label=False)
                gr.Plot(charts.importance(META, LABELS), show_label=False)
    with gr.Tab("Monitoring"):
        m_text = gr.Markdown()
        with gr.Row():
            m_dist, m_lat = gr.Plot(show_label=False), gr.Plot(show_label=False)
        m_rows = gr.Dataframe(interactive=False, label="Latest predictions")

    filters = [f_country, f_sport, f_medal, f_compare, f_athlete, f_age, f_day, f_area]
    views = [o_kpi, o_donut, o_top, o_table, g_map, g_tree, g_cont, g_comp, f_athlete, a_card, a_age, a_gender, s_gantt, s_map, s_table]
    monitor = [m_text, m_dist, m_lat, m_rows]
    demo.load(refresh, filters, views).then(monitor_view, None, monitor)
    gr.on([f_country.change, f_sport.change, f_medal.change], refresh, filters, views, trigger_mode="always_last")
    reset.click(lambda: ([], [], MEDALS, []), None, [f_country, f_sport, f_medal, f_compare])
    f_athlete.input(lambda c: charts.profile(D, c), f_athlete, a_card)

    @gr.on([f_compare.change], inputs=[f_country, f_sport, f_medal, f_compare], outputs=g_comp)
    def _compare(countries, sports, medals, compare):
        # Compared countries are looked up even when the country filter excludes them.
        t = charts.medal_table(apply_filters(D, compare or countries, sports, medals).medals)
        return charts.medal_bars(t.head(10 if compare or countries else 5), "Country comparison", False)

    f_age.change(lambda c, s, m, k: charts.ages(apply_filters(D, c, s, m).entries, k), [f_country, f_sport, f_medal, f_age], a_age)
    f_day.change(lambda c, s, m, k: charts.gantt(apply_filters(D, c, s, m).schedules, k), [f_country, f_sport, f_medal, f_day], s_gantt)

    @gr.on([f_area.change], inputs=[f_country, f_sport, f_medal, f_area], outputs=s_map)
    def _area(countries, sports, medals, area):
        d = apply_filters(D, countries, sports, medals)
        return charts.venue_map(d.venues, d.schedules, area)

    after = [up, down, p_thanks, *monitor]
    p_go.click(predict, [p_country, p_sport, p_gender, p_age, p_height, p_events], [p_out, p_why, pid, up, down, p_thanks, *monitor])
    up.click(lambda i: vote(i, True), pid, after)
    down.click(lambda i: vote(i, False), pid, after)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="blue", font=["system-ui", "sans-serif"]), css=CSS, js=FORCE_LIGHT,
                share=os.environ.get("GRADIO_SHARE") == "1")

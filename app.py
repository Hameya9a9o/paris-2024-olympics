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
:root{--c-surface:#fff;--c-ink:#191919;--c-muted:#5f5a6b;--c-line:#ddd3f0;--c-accent:#7b3fe4;--c-soft:#f1eafd;--c-ctl:#a98be6}
.dark{--c-surface:#1a1526;--c-ink:#f1edf8;--c-muted:#b9aecd;--c-line:#3d3352;--c-accent:#a47af5;--c-soft:#2c2143;--c-ctl:#7c62b5}
.gradio-container,.gradio-container>main{max-width:none!important;width:100%!important}
.gradio-container>main{padding:20px clamp(12px,2.5vw,48px)!important}
#title h1{font-size:34px;font-weight:750;margin:0}
#title::after{content:"";display:block;height:5px;border-radius:3px;margin-top:10px;background:linear-gradient(90deg,#1e9bd7,#7b3fe4,#f0509c)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:12px}
.kpi{background:var(--c-surface);border:1px solid var(--c-line);border-radius:10px;padding:14px 16px}
.kpi span{display:block;color:var(--c-muted);font-size:13px}.kpi strong{font-size:30px;color:var(--c-ink);font-weight:650}
.card{display:flex;gap:24px;flex-wrap:wrap;background:var(--c-surface);border:1px solid var(--c-line);border-radius:10px;padding:20px;color:var(--c-ink)}
.card>div:last-child{flex:1;min-width:260px}.card h3{margin:0 0 10px;font-size:22px;color:var(--c-ink)}
.face{width:120px;height:120px;border-radius:50%;object-fit:cover;background:var(--c-soft);color:var(--c-accent);display:flex;
align-items:center;justify-content:center;font-size:40px;font-weight:650;flex:none}
.card dl{display:grid;grid-template-columns:110px 1fr;gap:5px 12px;margin:0}.card dt{color:var(--c-muted)}.card dd{margin:0}
.card ul{list-style:none;padding:0;margin:14px 0 0}.card li i{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:8px}
.card p,.card dd,.card li,.card strong,.card b{color:var(--c-ink)}
.result strong{font-size:44px;line-height:1.1}.result p{margin:6px 0}

/* Everything that can be clicked or typed in: a clear outline, a hover state and a focus ring. */
.ctl .wrap-inner,.ctl input[type=number],.ctl input[type=text]{cursor:pointer}
.ctl .wrap:has(.wrap-inner),.ctl input[type=number]{border:2px solid var(--c-ctl)!important;border-radius:8px;background:var(--c-surface)}
.ctl .wrap:has(.wrap-inner):hover,.ctl input[type=number]:hover{border-color:var(--c-accent)!important;background:var(--c-soft)}
.ctl .wrap:has(.wrap-inner):focus-within,.ctl input[type=number]:focus{box-shadow:0 0 0 3px color-mix(in srgb,var(--c-accent) 35%,transparent)}
.ctl label:has(>input[type=radio]),.ctl label:has(>input[type=checkbox]){border:2px solid var(--c-ctl);cursor:pointer}
.ctl label:has(>input[type=radio]):hover,.ctl label:has(>input[type=checkbox]):hover{border-color:var(--c-accent)}
.ctl label:has(>input[type=radio]),.ctl label:has(>input[type=checkbox]){border-radius:8px}
.ctl input[type=radio],.ctl input[type=checkbox]{border:2px solid var(--c-ctl)!important;cursor:pointer}
#dark{flex:0 0 170px!important;min-width:170px}
#dark label{padding:9px 14px;background:var(--c-surface);font-weight:600}
.ctl input[type=range]{cursor:grab}
/* Tabs: one bar with a marker that slides under the active tab (--x and --w are set in STARTUP). It scrolls on a phone. */
.tab-wrapper{height:auto!important;padding:0!important}
.tab-container[role=tablist]{position:relative;display:flex;width:100%;height:auto!important;gap:4px;padding:5px;overflow-x:auto!important;scrollbar-width:none;
border:2px solid var(--c-ctl);border-radius:14px;background:var(--c-soft)}
.tab-container::after,button[role=tab]::after{display:none!important}
.tab-container[role=tablist]::before{content:"";position:absolute;top:5px;bottom:5px;left:0;width:var(--w,0);transform:translateX(var(--x,0));
border-radius:10px;background:#7b3fe4;box-shadow:0 2px 8px rgb(123 63 228/.4);transition:transform .3s cubic-bezier(.4,0,.2,1),width .3s cubic-bezier(.4,0,.2,1)}
button[role=tab]{position:relative;flex:1 0 auto;justify-content:center;text-align:center;height:auto!important;margin:0!important;padding:10px 18px!important;border:0!important;border-radius:10px!important;
background:transparent!important;color:var(--c-ink)!important;font-size:16px!important;font-weight:600!important;transition:color .2s}
button[role=tab]:not([aria-selected=true]):hover{background:color-mix(in srgb,var(--c-accent) 18%,transparent)!important}
button[role=tab][aria-selected=true]{color:#fff!important}
/* Gradio measures this hidden copy to move tabs into a "..." menu. At zero width every tab stays in the bar. */
.tab-container.visually-hidden button{width:0!important;min-width:0!important;padding:0!important;margin:0!important;font-size:0!important;border:0!important}
@media(prefers-reduced-motion:reduce){.tab-container[role=tablist]::before{transition:none}}
.act{border:2px solid var(--c-accent)!important;font-weight:650!important;transition:transform .12s,box-shadow .12s}
.act:not(:disabled):hover{transform:translateY(-1px);box-shadow:0 4px 14px color-mix(in srgb,var(--c-accent) 40%,transparent)}
.act:disabled{opacity:.45;border-style:dashed!important}
button:focus-visible{outline:3px solid #f0509c!important;outline-offset:2px}
.fold>button{border:2px solid var(--c-ctl);border-radius:8px;padding:10px 14px;font-weight:650}
.fold>button:hover{border-color:var(--c-accent);background:var(--c-soft)}
.plot{border:1px solid var(--c-line)!important;border-radius:10px;transition:border-color .15s}
.plot:hover{border-color:var(--c-accent)!important}
.plot,.plot .js-plotly-plot,.plot .plot-container{min-width:0!important;max-width:100%}
@media(max-width:900px){.row:has(>.plot){flex-direction:column}.row>.plot{width:100%!important}}
@media(max-width:640px){#title{min-width:100%!important}#title h1{font-size:26px}.kpis{grid-template-columns:repeat(2,1fr)}.kpi strong{font-size:24px}
button[role=tab]{font-size:15px!important;padding:9px 14px!important}.card{padding:14px}.card dl{grid-template-columns:90px 1fr}}
"""
KEY = "olympics-dark"
STARTUP = """() => {
  document.body.classList.toggle('dark', localStorage.getItem('KEY') === '1');
  const attach = () => {
    const bar = document.querySelector('.tab-container[role=tablist]');
    if (!bar) return setTimeout(attach, 50);
    const move = () => {
      const tab = bar.querySelector('[aria-selected=true]');
      if (!tab) return;
      bar.style.setProperty('--x', tab.offsetLeft + 'px');
      bar.style.setProperty('--w', tab.offsetWidth + 'px');
      bar.scrollTo({left: tab.offsetLeft - (bar.clientWidth - tab.offsetWidth) / 2, behavior: 'smooth'});
    };
    new MutationObserver(move).observe(bar, {subtree: true, childList: true, attributeFilter: ['aria-selected']});
    new ResizeObserver(move).observe(bar);
    document.fonts.ready.then(move);
    move();
  };
  attach();
}""".replace("KEY", KEY)
# The saved choice replaces the checkbox value (last input) on page load.
SAVED = f"(...a) => {{ a[a.length - 1] = localStorage.getItem('{KEY}') === '1'; return a; }}"
TOGGLE = f"(...a) => {{ const d = a[a.length - 1]; localStorage.setItem('{KEY}', d ? '1' : '0'); document.body.classList.toggle('dark', d); return a; }}"
# A chart redrawn while its tab was hidden has the wrong width: ask Plotly to measure again.
RESIZE = "() => { [60, 400].forEach(t => setTimeout(() => window.dispatchEvent(new Event('resize')), t)); }"
T = charts.themed


def athlete_choices(a):
    return [(f"{n} ({c})", k) for n, c, k in sorted(zip(a.name, a.country_code, a.code))]


def refresh(countries, sports, medals, compare, athlete, age_kind, day, area, dark):
    d = apply_filters(D, countries, sports, medals)
    table = charts.medal_table(d.medals)
    versus = charts.medal_table(apply_filters(D, compare, sports, medals).medals) if compare else table
    choices = athlete_choices(d.athletes)
    codes = set(d.athletes.code)
    if athlete not in codes:  # default to the most decorated athlete in the selection
        athlete = d.athletes.sort_values("medals_won", ascending=False).code.iloc[0] if codes else None
    return (charts.kpis(d), T(charts.donut(d.medals), dark),
            T(charts.medal_bars(table.head(10), "Top 10 medal standings"), dark), table,
            T(charts.choropleth(d.medals), dark), T(charts.hierarchy(d.medals), dark), T(charts.continents(d.medals), dark),
            T(charts.medal_bars(versus.head(10 if compare or countries else 5), "Country comparison", False), dark),
            gr.update(choices=choices, value=athlete), charts.profile(D, athlete),
            T(charts.ages(d.entries, age_kind), dark), T(charts.genders(d.entries), dark),
            T(charts.gantt(d.schedules, day), dark), T(charts.venue_map(d.venues, d.schedules, area), dark),
            charts.venue_table(d.venues, d.schedules))


def monitor_view(dark=False):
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
    return text, T(a, dark), T(b, dark), pd.DataFrame(MONITOR.rows).head(20)


def model_view(why, dark):
    """The charts of the predictor tab; `why` is the last explanation, if any."""
    last = charts.contributions(why, LABELS) if why else charts.empty("Why this prediction?", "Run an estimate first", 380)
    return T(last, dark), T(charts.calibration(META), dark), T(charts.importance(META, LABELS), dark)


def predict(country, sport, gender, age, height, n_events, dark):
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
    return (out, T(charts.contributions(why, LABELS), dark), why, pid, gr.update(interactive=True), gr.update(interactive=True), "",
            *monitor_view(dark))


def vote(pid, helpful, dark):
    if pid:
        MONITOR.feedback(pid, helpful)
    return (gr.update(interactive=False), gr.update(interactive=False), "Thank you, your feedback is logged.",
            *monitor_view(dark))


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


with gr.Blocks(title="Paris 2024 Olympics", fill_width=True) as demo:
    with gr.Row(equal_height=True):
        gr.Markdown("# Paris 2024 Olympics\nExplore the Games, then estimate an athlete's chance of a medal.", elem_id="title")
        f_dark = gr.Checkbox(False, label="Dark mode", elem_id="dark", elem_classes="ctl", container=False, scale=0, min_width=170)
    with gr.Row():
        f_country = gr.Dropdown(NOCS, multiselect=True, label="Country (NOC)", info="Empty means all", scale=3, elem_classes="ctl")
        f_sport = gr.Dropdown(SPORTS, multiselect=True, label="Sport", info="Empty means all", scale=3, elem_classes="ctl")
        f_medal = gr.CheckboxGroup(MEDALS, value=MEDALS, label="Medal type",
                                   info="Fewer than three: only winners of those medals", scale=2, elem_classes="ctl")
        reset = gr.Button("Reset filters", scale=1, elem_classes="act")

    with gr.Tab("Overview") as tab1:
        o_kpi = gr.HTML()
        with gr.Row():
            o_donut, o_top = gr.Plot(show_label=False, elem_classes="plot", scale=2), gr.Plot(show_label=False, elem_classes="plot", scale=3)
        with gr.Accordion("Full medal table", open=False, elem_classes="fold"):
            o_table = gr.Dataframe(interactive=False, show_label=False)
    with gr.Tab("World and continents") as tab2:
        g_map = gr.Plot(show_label=False, elem_classes="plot")
        g_tree = gr.Plot(show_label=False, elem_classes="plot")
        f_compare = gr.Dropdown(NOCS, multiselect=True, max_choices=10, label="Countries to compare",
                                info="Empty: the filtered countries, or the top 5", elem_classes="ctl")
        with gr.Row():
            g_comp, g_cont = gr.Plot(show_label=False, elem_classes="plot"), gr.Plot(show_label=False, elem_classes="plot")
    with gr.Tab("Athletes") as tab3:
        f_athlete = gr.Dropdown([], label="Find an athlete", info="Type a name", filterable=True, elem_classes="ctl")
        a_card = gr.HTML()
        f_age = gr.Radio(["Violin", "Box"], value="Violin", label="Age chart", elem_classes="ctl")
        a_age = gr.Plot(show_label=False, elem_classes="plot")
        a_gender = gr.Plot(show_label=False, elem_classes="plot")
    with gr.Tab("Schedule and venues") as tab4:
        f_day = gr.Dropdown(DAYS, value="All days", label="Day", elem_classes="ctl")
        s_gantt = gr.Plot(show_label=False, elem_classes="plot")
        f_area = gr.Radio(["Paris region", "France", "World (with Tahiti)"], value="Paris region", label="Map area", elem_classes="ctl")
        s_map = gr.Plot(show_label=False, elem_classes="plot")
        with gr.Accordion("Venue list", open=False, elem_classes="fold"):
            s_table = gr.Dataframe(interactive=False, show_label=False)
    with gr.Tab("Medal predictor (AI)") as tab5:
        gr.Markdown("Describe an athlete. The filters above do not affect this tab.")
        with gr.Row():
            with gr.Column(scale=2):
                p_country = gr.Dropdown(NOCS, value="FRA" if "FRA" in dict(map(reversed, NOCS)) else NOCS[0][1], label="Country", elem_classes="ctl")
                p_sport = gr.Dropdown(MODEL_SPORTS, value="Judo" if "Judo" in MODEL_SPORTS else MODEL_SPORTS[0], label="Sport", elem_classes="ctl")
                p_gender = gr.Radio(["Female", "Male"], value="Female", label="Gender", elem_classes="ctl")
                p_age = gr.Slider(12, 65, value=26, step=1, label="Age", elem_classes="ctl")
                p_height = gr.Number(value=0, label="Height in cm (0 if unknown)", elem_classes="ctl")
                p_events = gr.Slider(1, 8, value=1, step=1, label="Number of events entered", elem_classes="ctl")
                p_go = gr.Button("Estimate the chance of a medal", variant="primary", elem_classes="act")
            with gr.Column(scale=3):
                p_out = gr.HTML("<div class='card'>The estimate will appear here.</div>")
                p_why = gr.Plot(show_label=False, elem_classes="plot")
                with gr.Row():
                    up = gr.Button("👍 Helpful", interactive=False, elem_classes="act")
                    down = gr.Button("👎 Not helpful", interactive=False, elem_classes="act")
                p_thanks = gr.Markdown()
        pid, last_why = gr.State(), gr.State()
        with gr.Accordion("About the model", open=False, elem_classes="fold"):
            gr.Markdown(model_card())
            with gr.Row():
                p_cal = gr.Plot(show_label=False, elem_classes="plot")
                p_imp = gr.Plot(show_label=False, elem_classes="plot")
    with gr.Tab("Monitoring") as tab6:
        m_text = gr.Markdown()
        with gr.Row():
            m_dist, m_lat = gr.Plot(show_label=False, elem_classes="plot"), gr.Plot(show_label=False, elem_classes="plot")
        m_rows = gr.Dataframe(interactive=False, label="Latest predictions")

    filters = [f_country, f_sport, f_medal, f_compare, f_athlete, f_age, f_day, f_area, f_dark]
    views = [o_kpi, o_donut, o_top, o_table, g_map, g_tree, g_cont, g_comp, f_athlete, a_card, a_age, a_gender, s_gantt, s_map, s_table]
    monitor = [m_text, m_dist, m_lat, m_rows]
    model_plots = [p_why, p_cal, p_imp]
    demo.load(refresh, filters, views, js=SAVED)
    demo.load(model_view, [last_why, f_dark], model_plots, js=SAVED)
    demo.load(monitor_view, f_dark, monitor, js=SAVED)
    demo.load(None, None, f_dark, js=f"() => localStorage.getItem('{KEY}') === '1'")
    # .input fires on a click only, so restoring the saved choice does not redraw everything twice.
    f_dark.input(refresh, filters, views, js=TOGGLE)
    f_dark.input(model_view, [last_why, f_dark], model_plots)
    f_dark.input(monitor_view, f_dark, monitor)
    gr.on([f_country.change, f_sport.change, f_medal.change], refresh, filters, views, trigger_mode="always_last")
    reset.click(lambda: ([], [], MEDALS, []), None, [f_country, f_sport, f_medal, f_compare])
    f_athlete.input(lambda c: charts.profile(D, c), f_athlete, a_card)
    scope = [f_country, f_sport, f_medal]

    @gr.on([f_compare.change], inputs=[*scope, f_compare, f_dark], outputs=g_comp)
    def _compare(countries, sports, medals, compare, dark):
        # Compared countries are looked up even when the country filter excludes them.
        t = charts.medal_table(apply_filters(D, compare or countries, sports, medals).medals)
        return T(charts.medal_bars(t.head(10 if compare or countries else 5), "Country comparison", False), dark)

    f_age.change(lambda c, s, m, k, n: T(charts.ages(apply_filters(D, c, s, m).entries, k), n), [*scope, f_age, f_dark], a_age)
    f_day.change(lambda c, s, m, k, n: T(charts.gantt(apply_filters(D, c, s, m).schedules, k), n), [*scope, f_day, f_dark], s_gantt)

    @gr.on([f_area.change], inputs=[*scope, f_area, f_dark], outputs=s_map)
    def _area(countries, sports, medals, area, dark):
        d = apply_filters(D, countries, sports, medals)
        return T(charts.venue_map(d.venues, d.schedules, area), dark)

    for t in (tab1, tab2, tab3, tab4, tab5, tab6):
        t.select(None, None, None, js=RESIZE)

    after = [up, down, p_thanks, *monitor]
    p_go.click(predict, [p_country, p_sport, p_gender, p_age, p_height, p_events, f_dark],
               [p_out, p_why, last_why, pid, up, down, p_thanks, *monitor])
    up.click(lambda i, n: vote(i, True, n), [pid, f_dark], after)
    down.click(lambda i, n: vote(i, False, n), [pid, f_dark], after)

PURPLE = gr.themes.Color("#f6f1fe", "#ebe0fd", "#d7c3fa", "#bb9bf5", "#9b6cf0", "#7b3fe4", "#6a32cc", "#5727a8", "#3f1a85", "#2c1260", "#1c0b40")
THEME = gr.themes.Soft(primary_hue=PURPLE, secondary_hue=PURPLE, neutral_hue="zinc", font=["system-ui", "sans-serif"]).set(
    body_background_fill_dark="#110d1b", background_fill_primary_dark="#1a1526", background_fill_secondary_dark="#161122",
    block_background_fill_dark="#1a1526", border_color_primary_dark="#3d3352", input_background_fill_dark="#1a1526",
    block_info_text_color="#5f5a6b", block_info_text_color_dark="#b9aecd",
    button_secondary_background_fill_dark="#2c2143", button_secondary_background_fill_hover_dark="#3d2f5e",
    checkbox_label_background_fill_dark="#1a1526", checkbox_label_background_fill_hover_dark="#2c2143",
    button_primary_background_fill="#7b3fe4", button_primary_background_fill_hover="#6a32cc",
    button_primary_background_fill_dark="#7b3fe4", button_primary_background_fill_hover_dark="#8d57ea",
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff")

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, js=STARTUP, share=os.environ.get("GRADIO_SHARE") == "1")

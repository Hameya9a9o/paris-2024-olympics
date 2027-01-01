"""Plotly figures and HTML blocks. Every function takes already filtered data."""
import html
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

from .data import MEDALS

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
# Purple, pink and blue inspired by the GTA VI cover (approximated by eye: no official codes exist).
PURPLE, PINK, BLUE, RED, SOFT = "#7b3fe4", "#f0509c", "#1e9bd7", "#ec4647", "#b79cf2"
# Medal colours keep their real-world meaning; the three are checked as distinguishable
# for colour-blind readers and always come with a legend or a label.
MEDAL_COLORS = {"Gold": "#D4A017", "Silver": "#7D8CA3", "Bronze": "#9C4A1A"}
GENDER_COLORS = {"Female": PINK, "Male": BLUE}
SCALE = ["#e9defc", "#c3a5f6", "#9b6cf0", "#6a32cc", "#3f1a85"]
# Figures are built with the light colours; dark mode swaps each one for its dark counterpart.
# Medal, pink and blue hues work on both backgrounds and stay the same.
DARK = {"#ffffff": "#1a1526", "#fff": "#1a1526", INK: "#f1edf8", MUTED: "#b9aecd", GRID: "#352d47", "#c2c2c2": "#756a8f",
        "#f0f0f0": "#2c2440", PURPLE: "#9b6cf0", RED: "#eb6263", SOFT: "#8a63e0", "carto-positron": "carto-darkmatter",
        **dict(zip(SCALE, ["#3a2466", "#5b35a3", "#7f50dc", "#a985f3", "#d9c8fb"]))}


def themed(fig, dark=False):
    """Return the figure in the requested mode."""
    if not dark:
        return fig
    text = re.sub(r'"(#[0-9a-fA-F]{3,6}|carto-positron)"', lambda m: f'"{DARK.get(m[1], m[1])}"', fig.to_json())
    return pio.from_json(text)


def style(fig, title, height=420, legend=True):
    # The title starts at the left edge of the chart and its part in brackets goes on a second line, so it fits a phone.
    title, _, note = title.partition(" (")
    note = note.rstrip(")")
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=INK), x=0, xref="container", y=1, yanchor="top", pad=dict(l=12, t=14),
                   subtitle=dict(text=note[:1].upper() + note[1:], font=dict(size=12, color=MUTED))),
        font=dict(family='system-ui, "Segoe UI", sans-serif', color=MUTED, size=12),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", height=height, showlegend=legend,
        margin=dict(l=10, r=20, t=(75 if legend else 50) + (18 if note else 0), b=10),
        legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, title_text="", traceorder="normal"),
        hoverlabel=dict(bgcolor="#ffffff", font_color=INK), barcornerradius=4)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def empty(title, text="No data for these filters", height=420):
    fig = go.Figure()
    fig.add_annotation(text=text, showarrow=False, font=dict(size=14, color=MUTED), x=0.5, y=0.5,
                       xref="paper", yref="paper")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style(fig, title, height, False)


def medal_table(medals):
    """Standings ordered the Olympic way: gold, then silver, then bronze."""
    if medals.empty:
        return pd.DataFrame(columns=["Rank", "Country", "NOC", *MEDALS, "Total"])
    t = pd.crosstab([medals.country, medals.country_code], medals.medal).reindex(columns=MEDALS, fill_value=0)
    t["Total"] = t.sum(axis=1)
    t = t.sort_values([*MEDALS, "Total"], ascending=False).reset_index()
    t.insert(0, "Rank", range(1, len(t) + 1))
    return t.rename(columns={"country": "Country", "country_code": "NOC"}).rename_axis(columns=None)


def kpis(d):
    countries = set(d.athletes.country_code) | set(d.medals.country_code)
    sports = set(d.entries.discipline) | set(d.medals.discipline)
    items = [("Athletes", len(d.athletes)), ("Countries", len(countries)), ("Sports (disciplines)", len(sports)),
             ("Medals", len(d.medals)),
             ("Medal events", len(d.medals[["discipline", "event"]].drop_duplicates()))]
    return "<div class='kpis'>" + "".join(
        f"<div class='kpi'><span>{k}</span><strong>{v:,}</strong></div>" for k, v in items) + "</div>"


def donut(medals):
    title = "Medals by type"
    if medals.empty:
        return empty(title)
    c = medals.medal.value_counts().reindex(MEDALS).dropna()
    fig = go.Figure(go.Pie(labels=c.index, values=c.values, hole=0.62, sort=False, direction="clockwise",
                           marker=dict(colors=[MEDAL_COLORS[x] for x in c.index], line=dict(color="#fff", width=2)),
                           texttemplate="%{label}<br>%{value:,}", textposition="outside",
                           hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>"))
    fig.add_annotation(text=f"<b>{int(c.sum()):,}</b><br>medals", showarrow=False, font=dict(size=18, color=INK))
    return style(fig, title, legend=False).update_layout(margin=dict(l=40, r=40, t=70, b=40))


def medal_bars(table, title, horizontal=True):
    """Stacked when horizontal (standings), grouped when vertical (comparison)."""
    if table.empty:
        return empty(title)
    fig = go.Figure()
    for medal in MEDALS:
        if not table[medal].sum():
            continue
        x, y = (table[medal], table.Country) if horizontal else (table.Country, table[medal])
        fig.add_bar(x=x, y=y, name=medal, orientation="h" if horizontal else "v",
                    marker=dict(color=MEDAL_COLORS[medal], line=dict(color="#fff", width=1)),
                    text=table[medal] if not horizontal else None, textposition="outside",
                    hovertemplate=("%{y}" if horizontal else "%{x}") + f"<br>{medal}: %{{{'x' if horizontal else 'y'}}}<extra></extra>")
    style(fig, title).update_layout(barmode="stack" if horizontal else "group")
    if horizontal:
        fig.update_yaxes(autorange="reversed", showgrid=False)
        for _, r in table.iterrows():
            fig.add_annotation(x=r.Total, y=r.Country, text=str(r.Total), showarrow=False, xanchor="left", xshift=5,
                               font=dict(color=INK))
    else:
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(range=[0, float(table[MEDALS].to_numpy().max()) * 1.12 or 1])
    return fig


def choropleth(medals):
    title = "Medals by country"
    m = medals.dropna(subset=["iso3"])
    if m.empty:
        return empty(title, height=480)
    t = m.pivot_table(index=["iso3", "country"], columns="medal", aggfunc="size", fill_value=0)
    t = t.reindex(columns=MEDALS, fill_value=0).reset_index()
    t["Total"] = t[MEDALS].sum(axis=1)
    fig = px.choropleth(t, locations="iso3", color="Total", hover_name="country", color_continuous_scale=SCALE,
                        hover_data={"iso3": False, "Total": True, **{k: True for k in MEDALS}})
    fig.update_geos(projection_type="natural earth", showframe=False, showcoastlines=False, showland=True,
                    landcolor="#f0f0f0", showcountries=True, countrycolor="#ffffff", bgcolor="#ffffff",
                    showlakes=False, lataxis_range=[-58, 85])
    fig.update_traces(marker_line_color="#ffffff", marker_line_width=0.5)
    return style(fig, title, 480, False).update_layout(coloraxis_colorbar=dict(title=dict(text="Medals", side="top"), orientation="h", thickness=10, len=0.6, y=0, yanchor="top"))


def hierarchy(medals):
    title = "Continent, country, sport, medal (click to zoom)"
    if medals.empty:
        return empty(title, height=560)
    t = medals.groupby(["continent", "country", "discipline", "medal"]).size().reset_index(name="Medals")
    fig = px.treemap(t, path=[px.Constant("World"), "continent", "country", "discipline", "medal"], values="Medals",
                     color="Medals", color_continuous_scale=SCALE, maxdepth=3)
    # Colour by the size of each box, not by the average px computes.
    fig.data[0].marker.colors = [0 if i == "World" else v for i, v in zip(fig.data[0].ids, fig.data[0].values)]
    fig.update_traces(hovertemplate="<b>%{label}</b><br>%{value} medals<extra></extra>",
                      texttemplate="%{label}<br>%{value}", marker=dict(line=dict(color="#ffffff", width=2)))
    top = float(medals.groupby("country").size().max())
    # Label colour follows the box: light text on the strongest purple, dark text elsewhere (swapped in dark mode).
    fig.update_traces(textfont=dict(size=13, color=["#ffffff" if i != "World" and v > 0.6 * top else INK
                                                    for i, v in zip(fig.data[0].ids, fig.data[0].values)]))
    return style(fig, title, 560, False).update_layout(coloraxis=dict(showscale=False, cmin=0, cmax=top))


def continents(medals):
    title = "Medals by continent"
    if medals.empty:
        return empty(title)
    t = pd.crosstab(medals.continent, medals.medal).reindex(columns=MEDALS, fill_value=0)
    t["Total"] = t.sum(axis=1)
    return medal_bars(t.sort_values("Total", ascending=False).rename_axis("Country").reset_index(), title, False)


def ages(athletes_by_sport, kind="Violin"):
    title = "Athlete ages by sport (12 largest sports in the selection)"
    e = athletes_by_sport.dropna(subset=["age"])
    if e.empty:
        return empty(title, height=480)
    top = e.discipline.value_counts().index[:12]
    e = e[e.discipline.isin(top)]
    fn = px.violin if kind == "Violin" else px.box
    extra = {"box": True} if kind == "Violin" else {}
    fig = fn(e, x="discipline", y="age", color="gender", color_discrete_map=GENDER_COLORS, points=False,
             category_orders={"discipline": list(top), "gender": ["Female", "Male"]}, **extra)
    if kind == "Violin":
        fig.update_traces(scalemode="width", spanmode="hard").update_layout(violingap=0.1, violingroupgap=0.05)
    fig.update_xaxes(title="", showgrid=False)
    fig.update_yaxes(title="Age at the opening ceremony")
    return style(fig, title, 480)


def genders(entries):
    title = "Women and men by sport"
    if entries.empty:
        return empty(title, height=480)
    t = pd.crosstab(entries.discipline, entries.gender)
    t = t.loc[t.sum(axis=1).sort_values(ascending=False).index[:25]]
    share = t.div(t.sum(axis=1), axis=0)
    fig = go.Figure()
    for g in [c for c in ("Female", "Male") if c in t]:
        fig.add_bar(y=t.index, x=share[g], name=g, orientation="h", customdata=t[g],
                    marker=dict(color=GENDER_COLORS[g], line=dict(color="#fff", width=2)),
                    hovertemplate=f"%{{y}}<br>{g}: %{{customdata}} athletes (%{{x:.0%}})<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return style(fig, title, max(300, 120 + 24 * len(t)))


def _text(v):
    if isinstance(v, list):
        v = ", ".join(v)
    if v is None or pd.isna(v) or not str(v).strip():
        return "Not provided"
    plain = pd.Series([str(v)]).str.replace(r"<[^>]+>", " ", regex=True).str.replace(r"\s+", " ", regex=True)[0]
    return html.escape(html.unescape(plain).strip())


def profile(d, code):
    hit = d.athletes[d.athletes.code == code] if code else d.athletes.iloc[:0]
    if hit.empty:
        return "<div class='card'>Choose an athlete to see the profile.</div>"
    a = hit.iloc[0]
    url = next((str(a[c]) for c in ("image_url", "photo_url", "image") if c in a and str(a[c]).startswith("https://")), None)
    initials = "".join(w[0] for w in str(a["name"]).split()[:2]).upper()
    face = (f"<img class='face' src='{html.escape(url, quote=True)}' alt='Photo of {_text(a['name'])}'>" if url
            else f"<div class='face' role='img' aria-label='No photo available'>{html.escape(initials)}</div>")
    w = d.medallists[d.medallists.code == code]
    won = "".join(f"<li><i style='background:{MEDAL_COLORS[r.medal]}'></i>{r.medal}: {_text(r.discipline)}, {_text(r.get('event'))}</li>"
                  for _, r in w.iterrows()) or "<li>No medal in Paris</li>"
    num = lambda v, unit: f"{v:.0f} {unit}" if pd.notna(v) else "Not provided"
    facts = [("Country", f"{_text(a.country)} ({_text(a.country_code)})"), ("Gender", _text(a.gender)),
             ("Age", num(a.age, "years")), ("Height", num(a.height, "cm")), ("Weight", num(a.weight, "kg")),
             ("Discipline", _text(a.disciplines)), ("Events", _text(a.events)), ("Coach", _text(a.get("coach"))),
             ("Born in", _text(a.get("birth_place"))), ("Occupation", _text(a.get("occupation")))]
    return (f"<div class='card'>{face}<div><h3>{_text(a['name'])}</h3><dl>"
            + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in facts) + f"</dl><ul>{won}</ul></div></div>")


def gantt(s, day="All days"):
    if day != "All days":
        s = s[s.day == pd.Timestamp(day)]
    title = "Competition days by sport" if day == "All days" else f"Sessions on {pd.Timestamp(day):%d %B} (Paris time)"
    if s.empty:
        return empty(title)
    if day == "All days":
        t = s.groupby(["discipline", "day"]).agg(Sessions=("event", "size"), is_medal=("is_medal", "any"),
                                                 Venue=("venue", lambda v: ", ".join(sorted(set(v.astype(str)))[:3]))).reset_index()
        t["start"], t["end"] = t.day, t.day + pd.Timedelta(days=1)
        hover = {"Sessions": True, "Venue": True}
    else:
        t = s.rename(columns={"start_date": "start", "end_date": "end", "venue": "Venue", "event": "Event"})
        t = t.assign(end=t["end"].where(t["end"] > t["start"], t["start"] + pd.Timedelta(minutes=15)))
        hover = {"Event": True, "Venue": True}
    t["Type"] = t.is_medal.map({True: "Medal event", False: "Preliminary rounds"})
    order = t.groupby("discipline").start.min().sort_values().index
    fig = px.timeline(t, x_start="start", x_end="end", y="discipline", color="Type",
                      color_discrete_map={"Medal event": "#D4A017", "Preliminary rounds": SOFT},
                      category_orders={"discipline": list(order), "Type": ["Medal event", "Preliminary rounds"]},
                      hover_data={**hover, "Type": True, "discipline": False})
    fig.update_traces(marker_line=dict(color="#ffffff", width=1))
    fig.update_yaxes(title="", showgrid=False)
    fig.update_xaxes(title="", tickformat="%d %b" if day == "All days" else "%H:%M")
    return style(fig, title, max(300, 130 + 20 * len(order)))


def venue_map(venues, schedules, area="Paris region"):
    title = "Competition venues (size: number of sessions)"
    v = venues.dropna(subset=["lat"]).copy()
    if v.empty:
        return empty(title, height=560)
    n = schedules.groupby("venue").size()
    v["Sessions"] = v.venue.map(n).fillna(0).astype(int)
    v["Sports"] = v.sports.map(", ".join)
    view = {"Paris region": (48.875, 2.32, 9.6), "France": (46.6, 2.6, 4.6), "World (with Tahiti)": (20, -60, 1)}[area]
    fig = px.scatter_map(v, lat="lat", lon="lon", size=v.Sessions.clip(lower=3), size_max=26, hover_name="venue",
                         hover_data={"Sports": True, "Sessions": True, "lat": False, "lon": False},
                         color_discrete_sequence=[PURPLE], center=dict(lat=view[0], lon=view[1]), zoom=view[2],
                         map_style="carto-positron")
    return style(fig, title, 560, False)


def venue_table(venues, schedules):
    n = schedules.groupby("venue").size()
    return pd.DataFrame({"Venue": venues.venue, "Sports": venues.sports.map(", ".join),
                         "Sessions": venues.venue.map(n).fillna(0).astype(int)}).sort_values("Sessions", ascending=False)


def contributions(values, labels):
    s = pd.Series(values).sort_values(key=abs, ascending=False).head(8)[::-1] * 100
    fig = go.Figure(go.Bar(x=s, y=[labels[k] for k in s.index], orientation="h",
                           marker_color=[PURPLE if v >= 0 else RED for v in s],
                           text=[f"{v:+.1f}" for v in s], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:+.1f} points<extra></extra>"))
    fig.update_xaxes(title="Effect on the probability, in points (right: raises it, left: lowers it)",
                     zeroline=True, zerolinecolor="#c2c2c2")
    fig.update_yaxes(showgrid=False)
    m = max(1.0, float(s.abs().max())) * 1.3
    fig.update_xaxes(range=[-m, m])
    return style(fig, "Why this prediction?", 380, False)


def calibration(meta):
    c = meta["calibration"]
    top = max(c["predicted"] + c["observed"]) * 1.1
    fig = go.Figure()
    fig.add_scatter(x=[0, top], y=[0, top], mode="lines", line=dict(color="#c2c2c2", width=1), name="Perfect", hoverinfo="skip")
    fig.add_scatter(x=c["predicted"], y=c["observed"], mode="lines+markers", name="Model", line=dict(color=PURPLE, width=2),
                    marker=dict(size=9), hovertemplate="Predicted %{x:.0%}, observed %{y:.0%}<extra></extra>")
    fig.update_xaxes(title="Predicted probability", tickformat=".0%")
    fig.update_yaxes(title="Observed medal rate", tickformat=".0%")
    return style(fig, "Are the probabilities reliable? (test set)", 360)


def importance(meta, labels):
    s = pd.Series(meta["importance"]).sort_values()
    fig = go.Figure(go.Bar(x=s, y=[labels[k] for k in s.index], orientation="h", marker_color=PURPLE,
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_xaxes(title="Loss of ROC AUC when the variable is shuffled")
    fig.update_yaxes(showgrid=False)
    return style(fig, "What the model relies on overall", 360, False)


def monitoring(mon):
    rows = pd.DataFrame(mon.rows)
    if rows.empty:
        return empty("Live predictions", "No prediction yet", 300), empty("Latency", "No prediction yet", 300)
    a = go.Figure()
    bins = dict(start=0, end=1, size=0.05)
    a.add_histogram(x=mon.reference, histnorm="probability", xbins=bins, name="Test set", marker_color="#c2c2c2")
    a.add_histogram(x=rows.probability, histnorm="probability", xbins=bins, name="Live", marker_color=PURPLE)
    a.update_xaxes(title="Predicted probability", tickformat=".0%")
    a.update_yaxes(tickformat=".0%")
    b = go.Figure(go.Scatter(x=rows["#"], y=rows.latency_ms, mode="lines+markers", line=dict(color=PURPLE, width=2)))
    b.update_xaxes(title="Prediction number")
    b.update_yaxes(title="ms", rangemode="tozero")
    return style(a, "Live predictions compared with the test set", 320), style(b, "Latency", 320, False)

"""LANL multi-source anomaly detection: demo application.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app import data as D  # noqa: E402

BLUE, GRAY = "#257de0", "#a8a8a8"
RED = "#ec4647"          # red is reserved for known red-team activity
MAIN_METHOD = "multi_source"
METHOD_HELP = {"multi_source": "our model", "causal_rarity": "baseline: how rarely the connection was seen before",
               "train_rarity": "baseline: rarity in the training period", "novelty": "baseline: never seen before",
               "src_fanout": "baseline: many new destinations", "random": "random scores"}

st.set_page_config(page_title="LANL anomaly detection", layout="wide")

edges_of = st.cache_resource(D.period_edges, max_entries=1, show_spinner="Loading the connections of this period...")
names_of = st.cache_resource(D.computer_names)


@st.cache_resource(max_entries=2, show_spinner="Loading scores...")
def scores_of(method: str, period: str) -> np.ndarray:
    return D.period_scores(method, period, len(edges_of(period)["hour"]))


def connection_table(df: pl.DataFrame) -> None:
    st.dataframe(df, hide_index=True, width="stretch", column_config={
        "rank": "Rank", "day": "Day", "hour": st.column_config.NumberColumn("Hour", help="Hours since the start of the data"),
        "source": "Source", "destination": "Destination", "score": st.column_config.NumberColumn("Anomaly score", format="%.3f"),
        "known_redteam": st.column_config.CheckboxColumn("Known red team", help="Evaluation label, never seen by the model"),
        "n_events": "Logins", "n_fail": "Failed logins",
        "edge_prior_hours": st.column_config.NumberColumn("Earlier hours seen", help="Earlier hours with this same connection")})


def bar_chart(df: pl.DataFrame, metric: str, title: str, highlight: str, baseline: float | None = None, names: bool = True) -> alt.Chart:
    """One bar per row of `df` (columns: name, metric) in the given order; dashed line = best baseline."""
    top = max([*df[metric].to_list(), baseline or 0]) * 1.4
    base = alt.Chart(df.select("name", metric)).encode(
        y=alt.Y("name:N", sort=df["name"].to_list(), title=None, axis=alt.Axis(labelOverlap=False, labelLimit=220, labels=names)),
        x=alt.X(f"{metric}:Q", title=title, axis=alt.Axis(tickCount=4), scale=alt.Scale(domain=[0, top])),
        tooltip=[alt.Tooltip("name", title="method"), alt.Tooltip(metric, format=".2~e")])
    color = alt.condition(alt.datum.name == highlight, alt.value(BLUE), alt.value(GRAY))
    chart = base.mark_bar(cornerRadiusEnd=4, height=16).encode(color=color)
    if baseline is not None:
        chart += alt.Chart(pl.DataFrame({"x": [baseline]})).mark_rule(strokeDash=[4, 3], color="#888888").encode(
            x="x:Q", tooltip=alt.value(f"best baseline: {baseline:.2g}"))
    text = alt.Text(metric, format=".2~g" if metric == "val_link_ap" else ".2~e")
    chart += base.mark_text(align="right").encode(x=alt.value("width"), text=text)      # one column, clear of the dashed line
    return chart.properties(height=60 + 28 * df.height)


def named(table: pl.DataFrame, names: dict[str, str]) -> pl.DataFrame:
    return table.filter(pl.col("method").is_in(list(names))).with_columns(
        pl.col("method").replace_strict(names, default=None).alias("name"))


def no_results() -> None:
    st.info("No comparison yet. Run `python src/eval/evaluate.py`, then `python src/eval/compare.py` "
            "(add `--variant excl_C17693` for the second view).")


def results_tab() -> None:
    variant = st.radio("Events", ["all", "excl_C17693"], horizontal=True, key="variant",
                       format_func={"all": "All", "excl_C17693": "Without source C17693 (about 94% of red-team events)"}.get)
    table = named(D.results_table(variant), {MAIN_METHOD: "Our model", **D.BASELINES})
    if table.is_empty():
        no_results()
        return
    rows = {r["method"]: r for r in table.iter_rows(named=True)}
    if MAIN_METHOD not in rows:
        st.warning("The multi-source model has not been evaluated yet: only the baselines are shown.")
    else:
        for period, card in zip(("T1", "T2"), st.columns(2)):
            ours = rows[MAIN_METHOD][f"{period} pr_auc"]
            best = max((r for m, r in rows.items() if m != MAIN_METHOD), key=lambda r: r[f"{period} pr_auc"])
            ratio = ours / best[f"{period} pr_auc"]
            card.metric(f"Our model on {period} (PR-AUC)", f"{ours:.2g}",
                        help="Area under the precision-recall curve, the main metric")
            card.markdown(f"**{'Above' if ratio > 1 else 'Below'} the best baseline**: {ratio:.0%} of "
                          f"{best['name']} ({best[f'{period} pr_auc']:.2g})")
    for period, column in zip(("T1", "T2"), st.columns(2)):
        metric = f"{period} pr_auc"
        column.markdown(f"**{D.PERIODS[f'test_{period}']}**")
        column.altair_chart(bar_chart(table.sort(metric, descending=True), metric, "PR-AUC (higher is better)", "Our model"), width="stretch")
    st.dataframe(table.select("name", *[c for c in table.columns if c.startswith(("T1 ", "T2 ")) and " x " not in c]),
                 hide_index=True, width="stretch", column_config={"name": "Method", **{
                     c: c.replace("pr_auc", "PR-AUC").replace("roc_auc", "ROC-AUC").replace("precision@", "precision, top ")
                     .replace("recall@B200", "recall at 200 alerts/day") for c in table.columns if c.startswith(("T1 ", "T2 "))}})
    st.caption("PR-AUC is the main metric. Red-team edges are extremely rare (about 4 in 100,000 edge-hours in T1), so "
               "even good detectors have small values. An unlabeled connection is not proven benign, so precision is a lower bound.")


def experiments_tab() -> None:
    table = D.results_table("all")
    runs = pl.DataFrame() if table.is_empty() or "val_link_ap" not in table.columns else named(table, D.RUNS)
    st.markdown("Each run changes one thing about the full model and trains for the same three epochs. "
                "The dashed line is the best baseline.")
    if runs.is_empty():
        no_results()
    else:
        order = {m: i for i, m in enumerate(D.RUNS)}
        runs = runs.sort(pl.col("method").replace_strict(order))
        best = {p: table.filter(pl.col("method").is_in(list(D.BASELINES)))[f"{p} pr_auc"].max() for p in ("T1", "T2")}
        charts = (("val_link_ap", "Training task: validation AP", None), ("T1 pr_auc", "T1 PR-AUC", best["T1"]),
                  ("T2 pr_auc", "T2 PR-AUC", best["T2"]))
        for column, (metric, title, line) in zip(st.columns([1.35, 1, 1]), charts):
            column.altair_chart(bar_chart(runs, metric, title, D.RUNS["full_short"], line, names=metric == "val_link_ap"), width="stretch")
        missing = [name for m, name in D.RUNS.items() if m not in runs["method"].to_list()]
        if missing:
            st.info("No results yet for: " + ", ".join(missing) + ".")
        st.caption("The training task is predicting which connections exist. It selects the model, because red-team labels may not. "
                   "A better score there does not guarantee better attack detection. One random seed per run. "
                   "Pair history was added after the first test results were known, so its gain needs confirming on new data.")
    history = D.training_history()
    if not history.is_empty():
        st.subheader("Training of the full model")
        h = history.filter(pl.col("run") == MAIN_METHOD)
        left, right = st.columns(2)
        x = alt.X("epoch:O", title="Epoch", axis=alt.Axis(labelAngle=0))
        left.altair_chart(alt.Chart(h.unpivot(["train_loss", "val_loss"], index="epoch", variable_name="part", value_name="loss").with_columns(
            pl.col("part").replace({"train_loss": "training", "val_loss": "validation"}))).mark_line(point=True).encode(
                x=x, y=alt.Y("loss:Q", title="Loss", scale=alt.Scale(zero=False)),
                color=alt.Color("part:N", title=None, scale=alt.Scale(domain=["training", "validation"], range=[GRAY, BLUE])),
                tooltip=["epoch", "part", alt.Tooltip("loss", format=".4f")]).properties(height=260), width="stretch")
        right.altair_chart(alt.Chart(h).mark_line(point=True, color=BLUE).encode(
            x=x, y=alt.Y("val_ap:Q", title="Validation AP (training task)", scale=alt.Scale(zero=False)),
            tooltip=["epoch", alt.Tooltip("val_ap", format=".4f")]).properties(height=260), width="stretch")


def missed_tab() -> None:
    table = D.failure_table()
    if table.is_empty():
        st.info("No failure analysis yet. Run `python src/eval/failure_analysis.py`.")
        return
    period = st.radio("Test period", list(D.PERIODS), horizontal=True, format_func=D.PERIODS.get, key="missed_period")
    names = {MAIN_METHOD: "Our model", **D.BASELINES}
    table = table.filter(pl.col("part") == period).with_columns(pl.col("method").replace(names).alias("name"))
    overall = table.filter(pl.col("question") == "all")
    for card, r in zip(st.columns(overall.height), overall.iter_rows(named=True)):
        card.metric(f"{r['name']}: attack connections caught", f"{r['redteam_detected']:.0f} of {r['redteam']}")
        card.caption(f"{r['alerts_per_day']:,.0f} alerts per day. The threshold was set for 200 per day on validation.")
    st.subheader("Which attack connections are caught?")
    for question, title in (("pair history", "By how often the two computers had connected before"),
                            ("24 h context", "By whether both computers were active in the previous 24 hours"),
                            ("source", "By source computer")):
        part = table.filter(pl.col("question") == question)
        st.markdown(f"**{title}**")
        st.dataframe(part.select("group", "name", "redteam", "redteam_detected", "alerts_per_day", "alerts_per_day_to_reach_half")
                     .sort("group", "name", maintain_order=True), hide_index=True, width="stretch", column_config={
            "group": "Group", "name": "Method", "redteam": "Attack connections",
            "redteam_detected": st.column_config.NumberColumn("Caught", format="%.0f"),
            "alerts_per_day": st.column_config.NumberColumn("Alerts per day", format="%.0f"),
            "alerts_per_day_to_reach_half": st.column_config.NumberColumn(
                "Alerts per day to catch half", format="%.0f", help="Lower is better: daily alerts needed before half of the attacks are caught")})


def alerts_tab(method: str, period: str) -> None:
    edges, scores = edges_of(period), scores_of(method, period)
    thresholds = D.thresholds(method)
    left, right = st.columns(2)
    budget = left.select_slider("Alert budget (alerts per day, calibrated on validation)", sorted(thresholds), value=200)
    k = right.slider("Connections to list", 10, 500, 50, step=10)
    hourly = D.hourly_summary(edges, scores, thresholds[budget])
    alerts, red, found = hourly["alerts"].sum(), int(hourly["redteam_edges"].sum()), hourly["redteam_detected"].sum()
    cards = st.columns(4)
    cards[0].metric("Connections scored", f"{len(scores):,}")
    cards[1].metric("Actual alerts per day", f"{alerts / (hourly.height / 24):,.0f}",
                    help="Can exceed the budget when the period differs from validation or when many scores are tied")
    cards[2].metric("Known red-team connections", red)
    cards[3].metric("Of those, detected", f"{found:.0f} ({found / red:.0%})" if red else "0")

    x = alt.X("hour:Q", title="Hour since the start of the data", scale=alt.Scale(zero=False, nice=False))
    tip = ["hour", alt.Tooltip("alerts", format=",.0f"), alt.Tooltip("redteam_edges", title="red-team connections"),
           alt.Tooltip("redteam_detected", title="detected", format=".0f")]
    base = alt.Chart(hourly)
    st.altair_chart(base.mark_line(color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(size=60, opacity=0)).encode(
        x=x, y=alt.Y("alerts:Q", title="Alerts"), tooltip=tip).properties(title="Alerts per hour", height=240), width="stretch")
    st.altair_chart(base.mark_bar(color=RED, size=5).encode(x=x, y=alt.Y("redteam_edges:Q", title="Connections"), tooltip=tip)
                    .properties(title="Known red-team connections per hour", height=220), width="stretch")

    st.subheader("Most suspicious connections")
    top = D.top_connections(edges, scores, names_of(), k)
    connection_table(top)
    if top.height and int((scores == top["score"][-1]).sum()) > 1:
        st.caption("Several connections share the last score shown, so this method cannot tell which of them belongs in the list.")
    st.download_button("Download this list (CSV)", top.write_csv(), f"{method}_{period}_top{k}.csv", "text/csv")


def computer_tab(method: str, period: str) -> None:
    edges, scores, names = edges_of(period), scores_of(method, period), names_of()
    red_sources = np.unique(edges["src"][edges["redteam"]])
    default = names[red_sources[0]] if len(red_sources) else names[edges["src"][0]]
    name = st.text_input("Computer", default, help="For example C17693, the main red-team source").strip().upper()
    ids = np.flatnonzero(names == name)
    if not len(ids):
        st.error(f"No computer is named {name}.")
        return
    mask = (edges["src"] == ids[0]) | (edges["dst"] == ids[0])
    if not mask.any():
        st.info(f"{name} has no connection in this period.")
        return
    hourly = (pl.DataFrame({"hour": edges["hour"][mask], "score": scores[mask], "red": edges["redteam"][mask]})
              .group_by("hour").agg(pl.col("score").max(), pl.len().alias("connections"), pl.col("red").any()).sort("hour"))
    hourly = hourly.with_columns(pl.when("red").then(pl.lit("known red team")).otherwise(pl.lit("no label")).alias("activity"))
    st.altair_chart(alt.Chart(hourly).mark_point(filled=True, size=70, opacity=1).encode(
        x=alt.X("hour:Q", title="Hour since the start of the data", scale=alt.Scale(zero=False)),
        y=alt.Y("score:Q", title="Highest score in the hour", scale=alt.Scale(zero=False)),
        color=alt.Color("activity:N", title=None, scale=alt.Scale(domain=["no label", "known red team"], range=[BLUE, RED])),
        shape=alt.Shape("activity:N", title=None, scale=alt.Scale(domain=["no label", "known red team"], range=["circle", "diamond"])),
        tooltip=["hour", alt.Tooltip("score", format=".3f"), "connections", "activity"]).properties(
            title=f"{name}: most anomalous connection per hour", height=280), width="stretch")
    st.subheader(f"Most suspicious connections of {name}")
    connection_table(D.top_connections(edges, scores, names, 50, mask))


st.title("Multi-source anomaly detection")
st.caption("Suspicious login connections between computers in the LANL network (Kent, 2015). The model learns which connections "
           "normally occur from 24 hours of login, process, network-flow and DNS activity; unexpected ones score high.")

methods = D.scored_methods()
tabs = st.tabs(["Results", "Experiments", "Missed attacks", "Suspicious connections", "Explore a computer"])
if methods:
    with st.sidebar:
        method = st.selectbox("Method", methods, index=methods.index(MAIN_METHOD if MAIN_METHOD in methods else "causal_rarity"
                                                                     if "causal_rarity" in methods else methods[0]))
        st.caption(METHOD_HELP.get(method) or f"experiment: {D.RUNS.get(method, method)}")
        period = st.selectbox("Period", list(D.PERIODS), format_func=D.PERIODS.get)
        st.caption("Used by the tabs *Suspicious connections* and *Explore a computer*.")
for tab, render in zip(tabs[:3], (results_tab, experiments_tab, missed_tab)):
    with tab:
        render()
for tab, render in ((tabs[3], alerts_tab), (tabs[4], computer_tab)):
    with tab:
        if methods:
            render(method, period)
        else:
            st.info("This view needs the prepared data in `data/` and score files. See the README, section "
                    "\"Train, score and evaluate the model\".")

"""
Chart builders.

* Plotly figures (interactive) for the Streamlit dashboard.
* Matplotlib / Seaborn figures (static PNG) for the notebook and the
  `outputs/charts` folder.

All charts share one dark theme and one colour mapping: a segment keeps the
same colour on every page. The segment palette was checked with a colour-vision
deficiency (CVD) validator for adjacent-pair separation on the dark surface.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import seaborn as sns
from matplotlib.figure import Figure
from plotly.subplots import make_subplots

from src.segmentation import SEGMENT_ORDER

# --------------------------------------------------------------------------- #
# Design tokens
# --------------------------------------------------------------------------- #
SURFACE = "#111a2e"
BACKGROUND = "#0b1020"
GRID = "#1e2a44"
AXIS = "#2a3858"
TEXT = "#e6eaf2"
TEXT_MUTED = "#8a94a8"
ACCENT = "#5b8cff"
ACCENT_2 = "#9887ef"
FONT = "Inter, Segoe UI, system-ui, -apple-system, sans-serif"

# Validated (dark surface, adjacent pairs) categorical order for segments.
SEGMENT_COLORS = {
    "Champions": "#9887ef",
    "Loyal Customers": "#0aac23",
    "Potential Loyalists": "#e24d8b",
    "New Customers": "#d28e05",
    "Needs Attention": "#00a888",
    "At-Risk Customers": "#e76624",
    "Hibernating Customers": "#338ced",
}
# Generic categorical order (reference palette, dark steps) for clusters etc.
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
SEQUENTIAL = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]


def _mix(hex_color: str, target: str, amount: float) -> str:
    """Blend a hex colour towards `target` ('#ffffff' or '#000000') by `amount` (0-1)."""
    c = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)
    t = np.array([int(target[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)
    r = np.round(c + (t - c) * amount).astype(int)
    return "#" + "".join(f"{v:02x}" for v in r)


def segment_color_map(segment_names: list[str]) -> dict[str, str]:
    """
    Colour for every segment name. Qualified duplicates such as
    'Loyal Customers (Lower Value)' share the base hue in a lighter/darker step.
    """
    colors: dict[str, str] = {}
    by_base: dict[str, list[str]] = {}
    for name in segment_names:
        by_base.setdefault(name.split(" (")[0], []).append(name)
    for base, names in by_base.items():
        base_color = SEGMENT_COLORS.get(base, ACCENT)
        names = sorted(names, key=_qualifier_rank)
        steps = np.linspace(0, 0.45, len(names)) if len(names) > 1 else [0.0]
        for name, step in zip(names, steps):
            colors[name] = _mix(base_color, "#ffffff", step) if step else base_color
    return colors


def _qualifier_rank(name: str) -> int:
    order = ["Higher Value", "Mid Value", "Lower Value"]
    for i, q in enumerate(order):
        if q in name:
            return i
    if "Tier " in name:
        return int(name.split("Tier ")[1].rstrip(")"))
    return 0


def ordered_segments(names) -> list[str]:
    """Sort segment names in business order (Champions first)."""
    rank = {n: i for i, n in enumerate(SEGMENT_ORDER)}
    return sorted(set(names), key=lambda n: (rank.get(n.split(" (")[0], 99), _qualifier_rank(n)))


# --------------------------------------------------------------------------- #
# Plotly theme
# --------------------------------------------------------------------------- #
pio.templates["rfm_dark"] = go.layout.Template(
    layout=go.Layout(
        font=dict(family=FONT, color=TEXT, size=13),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=SERIES,
        title=dict(font=dict(size=15, color=TEXT), x=0, xanchor="left", pad=dict(l=4),
                   yref="container", y=0.98, yanchor="top"),
        xaxis=dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, tickfont=dict(color=TEXT_MUTED),
                   automargin=True,
                   title=dict(font=dict(color=TEXT_MUTED))),
        yaxis=dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, tickfont=dict(color=TEXT_MUTED),
                   automargin=True,
                   title=dict(font=dict(color=TEXT_MUTED))),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT), orientation="h",
                    yanchor="bottom", y=1.02, xanchor="right", x=1, title=dict(text="")),
        hoverlabel=dict(bgcolor="#1a2540", bordercolor=AXIS, font=dict(color=TEXT, family=FONT)),
        margin=dict(l=10, r=10, t=50, b=10),
        bargap=0.25,
    )
)
TEMPLATE = "rfm_dark"


def _finish(fig: go.Figure, title: str | None = None, height: int = 380) -> go.Figure:
    fig.update_layout(template=TEMPLATE, height=height, legend_title_text="")
    if title:
        fig.update_layout(title=title)
        # Leave room for the legend row between the title and the plot area.
        has_legend = len(fig.data) > 1 and fig.layout.showlegend is not False
        if has_legend:
            fig.update_layout(margin=dict(t=84), height=height + 34)
    return fig


def _label_headroom(fig: go.Figure, max_value: float, factor: float = 1.28) -> go.Figure:
    """Extend the value axis of a horizontal bar chart so outside labels are not clipped."""
    if max_value and max_value > 0:
        fig.update_xaxes(range=[0, max_value * factor])
    return fig


def _bar_style(fig: go.Figure) -> go.Figure:
    fig.update_traces(marker_line_color=SURFACE, marker_line_width=2, selector=dict(type="bar"))
    return fig


# --------------------------------------------------------------------------- #
# EDA charts
# --------------------------------------------------------------------------- #
def line_over_time(df: pd.DataFrame, x: str, y: str, title: str, y_title: str,
                   money: bool = False, color: str = ACCENT) -> go.Figure:
    hover = "%{x|%b %Y}<br>" + y_title + ": " + ("£%{y:,.0f}" if money else "%{y:,}") + "<extra></extra>"
    fig = go.Figure(go.Scatter(
        x=df[x], y=df[y], mode="lines+markers", line=dict(color=color, width=2),
        marker=dict(size=8, color=color, line=dict(color=SURFACE, width=2)),
        fill="tozeroy", fillcolor=_rgba(color, 0.12), hovertemplate=hover, name=y_title,
    ))
    fig.update_yaxes(title=y_title, tickprefix="£" if money else "", rangemode="tozero")
    fig.update_xaxes(title=None, dtick="M1", tickformat="%b\n%Y")
    fig.update_layout(hovermode="x unified", showlegend=False)
    return _finish(fig, title)


def horizontal_bar(df: pd.DataFrame, x: str, y: str, title: str, x_title: str,
                   money: bool = False, color: str = ACCENT, height: int = 400,
                   hover_cols: list[str] | None = None) -> go.Figure:
    data = df.sort_values(x)
    fig = px.bar(data, x=x, y=y, orientation="h", hover_data=hover_cols)
    fig.update_traces(
        marker_color=color,
        texttemplate="£%{x:,.0f}" if money else "%{x:,}",
        textposition="outside", textfont=dict(color=TEXT_MUTED, size=11), cliponaxis=False,
    )
    fig.update_xaxes(title=x_title, tickprefix="£" if money else "")
    fig.update_yaxes(title=None)
    _label_headroom(fig, float(data[x].max()))
    return _bar_style(_finish(fig, title, height))


def histogram(series: pd.Series, title: str, x_title: str, log_y: bool = False,
              nbins: int = 60, color: str = ACCENT, clip_quantile: float | None = None) -> go.Figure:
    data = series.dropna()
    note = ""
    if clip_quantile is not None:
        lo, hi = data.quantile(1 - clip_quantile), data.quantile(clip_quantile)
        data = data[(data >= lo) & (data <= hi)]
        note = f" (central {clip_quantile * 100 - (100 - clip_quantile * 100):.0f}% of values)"
    fig = go.Figure(go.Histogram(x=data, nbinsx=nbins, marker_color=color,
                                 marker_line=dict(color=SURFACE, width=1),
                                 hovertemplate=x_title + ": %{x}<br>Count: %{y:,}<extra></extra>"))
    fig.update_xaxes(title=x_title + note)
    fig.update_yaxes(title="Count (log scale)" if log_y else "Count", type="log" if log_y else "linear")
    fig.update_layout(bargap=0.04)
    return _finish(fig, title)


def _rgba(hex_color: str, alpha: float) -> str:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


# --------------------------------------------------------------------------- #
# RFM charts
# --------------------------------------------------------------------------- #
def rfm_distributions(rfm: pd.DataFrame, log_scale: bool = False) -> go.Figure:
    """Three side-by-side histograms of Recency, Frequency and Monetary."""
    titles = ["Recency (days)", "Frequency (orders)", "Monetary (£)"]
    fig = make_subplots(rows=1, cols=3, subplot_titles=[
        t + (" · log1p" if log_scale else "") for t in titles])
    colors = [SERIES[0], SERIES[2], SERIES[6]]
    for i, (col, color) in enumerate(zip(["Recency", "Frequency", "Monetary"], colors), start=1):
        values = np.log1p(rfm[col]) if log_scale else rfm[col]
        fig.add_trace(go.Histogram(x=values, nbinsx=50, marker_color=color, name=col,
                                   marker_line=dict(color=SURFACE, width=1),
                                   hovertemplate=f"{col}: %{{x}}<br>Customers: %{{y:,}}<extra></extra>"),
                      row=1, col=i)
    fig.update_layout(showlegend=False, bargap=0.04)
    fig.update_yaxes(title_text="Customers", row=1, col=1)
    for ann in fig.layout.annotations:
        ann.font = dict(color=TEXT, size=13)
    return _finish(fig, None, 340)


def score_distribution(scored: pd.DataFrame) -> go.Figure:
    """Number of customers at each R, F and M score (1-5)."""
    rows = []
    for col, label in [("R_Score", "Recency score"), ("F_Score", "Frequency score"),
                       ("M_Score", "Monetary score")]:
        counts = scored[col].value_counts().reindex(range(1, 6), fill_value=0)
        rows += [{"Score": s, "Customers": c, "Metric": label} for s, c in counts.items()]
    data = pd.DataFrame(rows)
    fig = px.bar(data, x="Score", y="Customers", color="Metric", barmode="group",
                 color_discrete_sequence=[SERIES[0], SERIES[2], SERIES[6]])
    fig.update_xaxes(dtick=1, title="Score (1 = worst, 5 = best)")
    return _bar_style(_finish(fig, "Customers per score", 360))


def rf_heatmap(scored: pd.DataFrame, value: str = "Monetary") -> go.Figure:
    """Average `value` for every Recency score x Frequency score combination."""
    pivot = scored.pivot_table(index="F_Score", columns="R_Score", values=value, aggfunc="mean")
    counts = scored.pivot_table(index="F_Score", columns="R_Score", values=value, aggfunc="size")
    pivot = pivot.reindex(index=range(5, 0, -1), columns=range(1, 6))
    counts = counts.reindex(index=range(5, 0, -1), columns=range(1, 6)).fillna(0)
    fig = go.Figure(go.Heatmap(
        z=pivot.values, x=[f"R{c}" for c in pivot.columns], y=[f"F{i}" for i in pivot.index],
        customdata=counts.values, colorscale=[[i / 6, c] for i, c in enumerate(SEQUENTIAL)],
        hovertemplate="%{x} · %{y}<br>Avg " + value + ": £%{z:,.0f}<br>Customers: %{customdata:,}<extra></extra>",
        colorbar=dict(title=dict(text=f"Avg {value}", font=dict(color=TEXT_MUTED)),
                      tickfont=dict(color=TEXT_MUTED), tickprefix="£"),
        xgap=2, ygap=2,
    ))
    fig.update_xaxes(title="Recency score (5 = most recent)", showgrid=False)
    fig.update_yaxes(title="Frequency score (5 = most frequent)", showgrid=False)
    return _finish(fig, f"Average {value.lower()} by Recency × Frequency score", 400)


def rfm_scatter(df: pd.DataFrame, x: str, y: str, color: str, log_axes: bool = True,
                color_map: dict | None = None, title: str | None = None) -> go.Figure:
    hover = {c: True for c in ["Recency", "Frequency", "Monetary"] if c in df.columns}
    data = df.reset_index()
    fig = px.scatter(
        data, x=x, y=y, color=color, hover_name="CustomerID", hover_data=hover,
        color_discrete_map=color_map, log_x=log_axes and x != "Recency", log_y=log_axes,
        category_orders={color: ordered_segments(data[color])} if color_map else None,
        opacity=0.75,
    )
    fig.update_traces(marker=dict(size=7, line=dict(color=SURFACE, width=0.5)))
    # Log axes: label only powers of ten to avoid cluttered minor tick labels.
    fig.update_xaxes(dtick=1) if fig.layout.xaxis.type == "log" else None
    fig.update_yaxes(dtick=1) if fig.layout.yaxis.type == "log" else None
    return _finish(fig, title, 440)


# --------------------------------------------------------------------------- #
# Model evaluation charts
# --------------------------------------------------------------------------- #
def elbow_chart(metrics: pd.DataFrame, elbow_k: int, selected_k: int) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=metrics["k"], y=metrics["inertia"], mode="lines+markers",
        line=dict(color=ACCENT, width=2), marker=dict(size=9, color=ACCENT, line=dict(color=SURFACE, width=2)),
        hovertemplate="k = %{x}<br>Inertia: %{y:,.0f}<extra></extra>", name="Inertia",
    ))
    _mark_k(fig, metrics, "inertia", elbow_k, "Elbow", ACCENT_2)
    if selected_k != elbow_k and selected_k in metrics["k"].values:
        _mark_k(fig, metrics, "inertia", selected_k, "Selected", "#d28e05")
    fig.update_xaxes(title="Number of clusters (k)", dtick=1)
    fig.update_yaxes(title="Inertia (within-cluster SSE)")
    fig.update_layout(showlegend=False)
    return _finish(fig, "Elbow method")


def _mark_k(fig, metrics, col, k, label, color):
    row = metrics.loc[metrics["k"] == k]
    if row.empty:
        return
    fig.add_trace(go.Scatter(
        x=[k], y=[row[col].iloc[0]], mode="markers+text", text=[f"{label} k={k}"],
        textposition="top right", textfont=dict(color=TEXT, size=12),
        marker=dict(size=16, color="rgba(0,0,0,0)", line=dict(color=color, width=3)),
        hoverinfo="skip", showlegend=False,
    ))


def silhouette_chart(metrics: pd.DataFrame, selected_k: int) -> go.Figure:
    best_k = int(metrics.loc[metrics["silhouette"].idxmax(), "k"])
    colors = [ACCENT_2 if k == selected_k else ACCENT for k in metrics["k"]]
    fig = go.Figure(go.Bar(
        x=metrics["k"], y=metrics["silhouette"], marker_color=colors,
        text=[f"{v:.3f}" for v in metrics["silhouette"]], textposition="outside",
        textfont=dict(color=TEXT_MUTED, size=11), cliponaxis=False,
        hovertemplate="k = %{x}<br>Silhouette: %{y:.3f}<extra></extra>",
    ))
    fig.update_xaxes(title="Number of clusters (k)", dtick=1)
    fig.update_yaxes(title="Mean silhouette (higher = better)", rangemode="tozero")
    fig.add_annotation(x=best_k, y=metrics["silhouette"].max(), text="highest", yshift=28,
                       showarrow=False, font=dict(color=TEXT_MUTED, size=11))
    return _bar_style(_finish(fig, "Silhouette score by k (selected k highlighted)"))


def secondary_metrics_chart(metrics: pd.DataFrame, selected_k: int) -> go.Figure:
    """Davies-Bouldin and Calinski-Harabasz as small multiples (never a dual axis)."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=(
        "Davies–Bouldin (lower = better)", "Calinski–Harabasz (higher = better)"))
    for i, (col, color) in enumerate([("davies_bouldin", SERIES[2]), ("calinski_harabasz", SERIES[6])], 1):
        sizes = [14 if k == selected_k else 8 for k in metrics["k"]]
        fig.add_trace(go.Scatter(
            x=metrics["k"], y=metrics[col], mode="lines+markers", line=dict(color=color, width=2),
            marker=dict(size=sizes, color=color, line=dict(color=SURFACE, width=2)),
            hovertemplate="k = %{x}<br>%{y:,.3f}<extra></extra>", showlegend=False), row=1, col=i)
        fig.update_xaxes(title_text="k", dtick=1, row=1, col=i)
    for ann in fig.layout.annotations:
        ann.font = dict(color=TEXT, size=13)
    return _finish(fig, None, 340)


def cluster_size_chart(summary: pd.DataFrame, color_map: dict) -> go.Figure:
    data = summary.sort_values("Customers")
    fig = go.Figure(go.Bar(
        x=data["Customers"], y=data["Segment"], orientation="h",
        marker_color=[color_map[s] for s in data["Segment"]],
        text=[f"{c:,} ({p:.1f}%)" for c, p in zip(data["Customers"], data["CustomerShare"])],
        textposition="outside", textfont=dict(color=TEXT_MUTED, size=11), cliponaxis=False,
        customdata=data["Cluster"],
        hovertemplate="%{y}<br>Cluster %{customdata}<br>Customers: %{x:,}<extra></extra>",
    ))
    fig.update_xaxes(title="Customers")
    fig.update_yaxes(title=None)
    _label_headroom(fig, float(data["Customers"].max()), 1.35)
    return _bar_style(_finish(fig, "Customers per segment", 60 + 46 * len(data)))


def pca_scatter(coords: np.ndarray, explained: np.ndarray, segmented: pd.DataFrame,
                color_map: dict, centroids_2d: np.ndarray | None = None,
                centroid_names: list[str] | None = None) -> go.Figure:
    data = segmented.reset_index()[["CustomerID", "Segment", "Recency", "Frequency", "Monetary"]].copy()
    data["PC1"], data["PC2"] = coords[:, 0], coords[:, 1]
    fig = px.scatter(
        data, x="PC1", y="PC2", color="Segment", color_discrete_map=color_map,
        category_orders={"Segment": ordered_segments(data["Segment"])},
        hover_name="CustomerID",
        hover_data={"PC1": False, "PC2": False, "Recency": True, "Frequency": True, "Monetary": ":,.2f"},
        opacity=0.7,
    )
    fig.update_traces(marker=dict(size=7, line=dict(color=SURFACE, width=0.5)))
    if centroids_2d is not None:
        fig.add_trace(go.Scatter(
            x=centroids_2d[:, 0], y=centroids_2d[:, 1], mode="markers+text",
            text=centroid_names, textposition="top center", textfont=dict(color=TEXT, size=12),
            marker=dict(symbol="x", size=14, color=TEXT, line=dict(width=2, color=BACKGROUND)),
            name="Centroids", hoverinfo="skip",
        ))
    fig.update_xaxes(title=f"PC1 ({explained[0]:.1%} of variance)")
    fig.update_yaxes(title=f"PC2 ({explained[1]:.1%} of variance)" if len(explained) > 1 else "PC2")
    return _finish(fig, "Customer clusters projected to 2-D with PCA", 520)


def scatter_3d(segmented: pd.DataFrame, color_map: dict) -> go.Figure:
    data = segmented.reset_index()
    fig = px.scatter_3d(
        data, x="Recency", y="Frequency", z="Monetary", color="Segment",
        color_discrete_map=color_map, log_y=True, log_z=True, hover_name="CustomerID",
        category_orders={"Segment": ordered_segments(data["Segment"])}, opacity=0.7,
    )
    fig.update_traces(marker=dict(size=3))
    axis = dict(backgroundcolor=SURFACE, gridcolor=GRID, color=TEXT_MUTED)
    fig.update_layout(scene=dict(xaxis=axis, yaxis=axis, zaxis=axis))
    return _finish(fig, "Clusters in the original RFM space (log axes for F and M)", 560)


def profile_heatmap(summary: pd.DataFrame) -> go.Figure:
    """Segment medians, coloured by how good each value is relative to other segments."""
    cols = ["MedianRecency", "MedianFrequency", "MedianMonetary"]
    data = summary.set_index("Segment")[cols]
    # Colour = rank-normalised "goodness" (recency reversed); text = real values.
    good = data.copy()
    good["MedianRecency"] = -good["MedianRecency"]
    norm = (good - good.min()) / (good.max() - good.min()).replace(0, 1)
    text = [[f"{r:.0f} days", f"{f:.0f} orders", f"£{m:,.0f}"] for r, f, m in data.values]
    fig = go.Figure(go.Heatmap(
        z=norm.values, x=["Recency (median)", "Frequency (median)", "Monetary (median)"],
        y=data.index, text=text, texttemplate="%{text}", textfont=dict(color=TEXT, size=12),
        colorscale=[[0, "#16213a"], [1, "#4b6fd6"]], showscale=False, xgap=3, ygap=3,
        hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="top", showgrid=False)
    return _finish(fig, None, 80 + 48 * len(data))


def profile_bars(summary: pd.DataFrame, color_map: dict) -> go.Figure:
    """Small multiples: average Recency / Frequency / Monetary per segment."""
    fig = make_subplots(rows=1, cols=3, subplot_titles=(
        "Avg recency (days, lower = better)", "Avg frequency (orders)", "Avg monetary (£)"),
        horizontal_spacing=0.08)
    order = summary["Segment"].tolist()[::-1]
    data = summary.set_index("Segment").loc[order]
    for i, col in enumerate(["AvgRecency", "AvgFrequency", "AvgMonetary"], 1):
        fig.add_trace(go.Bar(
            x=data[col], y=data.index, orientation="h",
            marker_color=[color_map[s] for s in data.index],
            hovertemplate="%{y}<br>%{x:,.1f}<extra></extra>", showlegend=False), row=1, col=i)
        if i > 1:
            fig.update_yaxes(showticklabels=False, row=1, col=i)
    for ann in fig.layout.annotations:
        ann.font = dict(color=TEXT, size=12)
    return _bar_style(_finish(fig, None, 90 + 44 * len(data)))


def silhouette_by_cluster(sample_sil: np.ndarray, segmented: pd.DataFrame, color_map: dict) -> go.Figure:
    data = pd.DataFrame({"Segment": segmented["Segment"].values, "Silhouette": sample_sil})
    fig = px.box(data, x="Silhouette", y="Segment", color="Segment", color_discrete_map=color_map,
                 category_orders={"Segment": ordered_segments(data["Segment"])}, points=False)
    fig.add_vline(x=0, line=dict(color=TEXT_MUTED, dash="dot"))
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title=None)
    fig.update_xaxes(title="Per-customer silhouette (below 0 = closer to another cluster)")
    return _finish(fig, "Silhouette distribution per segment", 90 + 46 * data["Segment"].nunique())


# --------------------------------------------------------------------------- #
# Segment / business charts
# --------------------------------------------------------------------------- #
def share_comparison(summary: pd.DataFrame) -> go.Figure:
    """Customer share vs revenue share per segment (same % axis, grouped bars)."""
    data = summary.melt(id_vars="Segment", value_vars=["CustomerShare", "RevenueShare"],
                        var_name="Measure", value_name="Percent")
    data["Measure"] = data["Measure"].map({"CustomerShare": "% of customers",
                                           "RevenueShare": "% of revenue"})
    fig = px.bar(data, x="Segment", y="Percent", color="Measure", barmode="group",
                 color_discrete_sequence=[SERIES[0], SERIES[6]],
                 category_orders={"Segment": summary["Segment"].tolist()})
    fig.update_traces(texttemplate="%{y:.1f}%", textposition="outside",
                      textfont=dict(color=TEXT_MUTED, size=11), cliponaxis=False,
                      hovertemplate="%{x}<br>%{y:.1f}%<extra></extra>")
    fig.update_yaxes(title="Percent", ticksuffix="%")
    fig.update_xaxes(title=None)
    return _bar_style(_finish(fig, "Share of customers vs share of revenue", 420))


def segment_donut(summary: pd.DataFrame, value: str, color_map: dict, title: str) -> go.Figure:
    fig = go.Figure(go.Pie(
        labels=summary["Segment"], values=summary[value], hole=0.62, sort=False,
        marker=dict(colors=[color_map[s] for s in summary["Segment"]], line=dict(color=SURFACE, width=2)),
        textinfo="percent", textfont=dict(color=TEXT),
        hovertemplate="%{label}<br>%{value:,.0f} (%{percent})<extra></extra>",
    ))
    fig.update_layout(legend=dict(orientation="v", x=1.02, y=0.5, yanchor="middle"))
    return _finish(fig, title, 360)


def revenue_by_segment_bar(summary: pd.DataFrame, color_map: dict) -> go.Figure:
    data = summary.sort_values("Revenue")
    fig = go.Figure(go.Bar(
        x=data["Revenue"], y=data["Segment"], orientation="h",
        marker_color=[color_map[s] for s in data["Segment"]],
        text=[f"£{v:,.0f} ({p:.1f}%)" for v, p in zip(data["Revenue"], data["RevenueShare"])],
        textposition="outside", textfont=dict(color=TEXT_MUTED, size=11), cliponaxis=False,
        hovertemplate="%{y}<br>Revenue: £%{x:,.0f}<extra></extra>",
    ))
    fig.update_xaxes(title="Revenue (£)", tickprefix="£")
    fig.update_yaxes(title=None)
    _label_headroom(fig, float(data["Revenue"].max()), 1.55)
    return _bar_style(_finish(fig, "Revenue contribution by segment", 60 + 46 * len(data)))


def customer_radar(customer: pd.Series, scored: pd.DataFrame) -> go.Figure:
    """Compare one customer's percentile position with the median customer."""
    cats = ["Recency (recent)", "Frequency", "Monetary"]
    pct = [
        1 - (scored["Recency"] < customer["Recency"]).mean(),
        (scored["Frequency"] < customer["Frequency"]).mean(),
        (scored["Monetary"] < customer["Monetary"]).mean(),
    ]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=[0.5, 0.5, 0.5, 0.5], theta=cats + cats[:1], name="Median customer",
                                  line=dict(color=TEXT_MUTED, dash="dot")))
    fig.add_trace(go.Scatterpolar(r=pct + pct[:1], theta=cats + cats[:1], name="This customer",
                                  fill="toself", line=dict(color=ACCENT_2, width=2),
                                  fillcolor=_rgba(ACCENT_2, 0.25)))
    fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                                 radialaxis=dict(range=[0, 1], tickvals=[0.25, 0.5, 0.75, 1],
                                                 showticklabels=False, gridcolor=GRID),
                                 angularaxis=dict(gridcolor=GRID, tickfont=dict(color=TEXT))))
    return _finish(fig, "Percentile position vs all customers (rings = 25/50/75/100%)", 360)


# --------------------------------------------------------------------------- #
# Static (Matplotlib / Seaborn) charts for the notebook and outputs/charts
# --------------------------------------------------------------------------- #
def set_static_style() -> None:
    """Consistent Seaborn style for static figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150, "axes.titleweight": "bold"})


def static_segment_palette(segment_names) -> dict:
    return segment_color_map(list(segment_names))


def save_static_charts(clean: pd.DataFrame, segmented: pd.DataFrame, metrics: pd.DataFrame,
                       summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    """
    Render the key charts as PNG files and return their paths.

    Uses matplotlib's object-oriented `Figure` API (no pyplot state, no GUI
    backend), which is safe inside the Streamlit server on every platform.
    """
    from src.eda import monthly_trend

    set_static_style()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    palette = static_segment_palette(segmented["Segment"].unique())

    def new(figsize, ncols=1):
        fig = Figure(figsize=figsize)
        axes = fig.subplots(1, ncols)
        return fig, axes

    def save(fig, name):
        path = out_dir / name
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight", dpi=150)
        paths.append(path)

    trend = monthly_trend(clean)
    fig, ax = new((10, 4))
    ax.plot(trend["Month"], trend["Revenue"], marker="o", color=SERIES[0])
    ax.set(title="Monthly revenue (cleaned data)", xlabel="Month", ylabel="Revenue (£)")
    save(fig, "01_monthly_revenue.png")

    fig, axes = new((14, 4), 3)
    for ax, col, color in zip(axes, ["Recency", "Frequency", "Monetary"],
                              [SERIES[0], SERIES[2], SERIES[6]]):
        sns.histplot(np.log1p(segmented[col]), bins=40, ax=ax, color=color)
        ax.set(title=f"log1p({col})", xlabel=f"log(1 + {col})")
    save(fig, "02_rfm_log_distributions.png")

    fig, axes = new((12, 4), 2)
    axes[0].plot(metrics["k"], metrics["inertia"], marker="o", color=SERIES[0])
    axes[0].set(title="Elbow method", xlabel="k", ylabel="Inertia")
    axes[1].bar(metrics["k"], metrics["silhouette"], color=SERIES[6])
    axes[1].set(title="Silhouette score", xlabel="k", ylabel="Mean silhouette")
    save(fig, "03_k_selection.png")

    fig, ax = new((10, 4.5))
    order = summary["Segment"].tolist()
    sns.barplot(data=summary, y="Segment", x="Customers", order=order, hue="Segment",
                palette=palette, legend=False, ax=ax)
    ax.set(title="Customers per segment", xlabel="Customers", ylabel="")
    save(fig, "04_segment_sizes.png")

    fig, ax = new((10, 4.5))
    sns.barplot(data=summary, y="Segment", x="RevenueShare", order=order, hue="Segment",
                palette=palette, legend=False, ax=ax)
    ax.set(title="Revenue share by segment (%)", xlabel="% of revenue", ylabel="")
    save(fig, "05_segment_revenue_share.png")

    fig, ax = new((8, 6))
    sns.scatterplot(data=segmented, x="Recency", y="Monetary", hue="Segment", hue_order=order,
                    palette=palette, s=14, alpha=0.7, linewidth=0, ax=ax)
    ax.set_yscale("log")
    ax.set(title="Recency vs Monetary by segment", xlabel="Recency (days)", ylabel="Monetary (£, log)")
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "06_recency_vs_monetary.png")
    return paths

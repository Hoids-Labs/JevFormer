from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal
from xml.etree import ElementTree as ET

# Type aliases — make signatures self-documenting
type LegendPosition = Literal["top-right", "top-left", "top-outside"]
type TextAnchor = Literal["start", "middle", "end"]
type RGB = str  # e.g. "#3498db"

type SeriesSpec = tuple[str, Sequence[float], Sequence[str] | str]
type LegendEntry = tuple[RGB, str]
type AttrValue = str | int | float


# ===========================================
# Config
# ===========================================


@dataclass
class ChartConfig:
    width: int = 600
    height: int = 400
    margin: int = 60

    title: str = "Chart"
    x_label: str = ""
    y_label: str = ""

    background: RGB = "white"
    axis_color: RGB = "#333"
    grid_color: RGB = "#e8e8e8"
    grid_dash: str = "4,4"
    text_color: RGB = "#333"
    title_color: RGB = "#222"
    axis_stroke_width: float = 1.0
    mark_stroke_width: float = 2.0
    font_family: str = "sans-serif"
    tick_font_size: int = 11
    label_font_size: int = 13
    title_font_size: int = 16
    legend_font_size: int = 12

    y_padding: float = 0.1
    y_ticks: int = 6
    max_x_ticks: int = 10
    legend_gap: int = 18
    legend_swatch: int = 20
    legend_pad: int = 8

    # Extra: radius of marker circles for singleton series
    marker_radius: float = 3.0
    marker_labels: bool = False
    marker_label_fmt: str = "({x:g}, {y:g})"
    marker_label_size: int = 9
    marker_label_color: RGB = "#555"
    marker_label_dx: float = 0.0  # horizontal offset
    marker_label_dy: float = -8.0  # vertical offset (above marker)
    marker_label_rotation: int = 0  # 0=horizontal, -90=vertical
    marker_label_every: int = 1  # label every N-th point
    marker_label_stagger: float = 0.0  # per-series vertical stagger

    n_points: int = 0


# ===========================================
# Low-level helpers
# ===========================================


def attrs(**kw: AttrValue) -> dict[str, str]:
    return {k.replace("_", "-"): str(v) for k, v in kw.items()}


def _sub(parent: ET.Element, tag: str, **kw: AttrValue) -> ET.Element:
    return ET.SubElement(parent, tag, attrs(**kw))


def _text(
    parent: ET.Element,
    x: float,
    y: float,
    content: Any,
    *,
    anchor: TextAnchor = "middle",
    size: int = 11,
    color: RGB = "#333",
    family: str = "sans-serif",
    weight: str | None = None,
    transform: str | None = None,
) -> ET.Element:
    kw: dict[str, AttrValue] = {
        "x": x,
        "y": y,
        "text_anchor": anchor,
        "font_size": size,
        "font_family": family,
        "fill": color,
    }
    if weight:
        kw["font_weight"] = weight
    if transform:
        kw["transform"] = transform
    el = _sub(parent, "text", **kw)
    el.text = str(content)
    return el


# ===========================================
# Scale
# ===========================================


class Scale:
    """Maps data coordinates → SVG pixel coordinates.

    Two x-modes:
      - interval (line charts): n points → n-1 intervals.
      - band     (bar charts):  n bands, each with one center point.

    For line charts with n == 1, the lone point is centred horizontally.
    """

    def __init__(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        y_min: float,
        y_max: float,
        n: int,
        *,
        band_mode: bool = False,
    ) -> None:
        self.x0: float = x0
        self.y0: float = y0
        self.x1: float = x1
        self.y1: float = y1
        self.y_min: float = y_min
        self.y_range: float = (y_max - y_min) or 1.0
        self.band_mode: bool = band_mode
        self.intervals: int = n if band_mode else max(n - 1, 1)
        self.n: int = n

    def x(self, i: float) -> float:
        # Line graphs: single-point series is centred.
        if not self.band_mode and self.n == 1:
            return (self.x0 + self.x1) / 2
        return self.x0 + i * (self.x1 - self.x0) / self.intervals

    def x_band(self, i: int) -> float:
        return self.x0 + (i + 0.5) * self.band_width()

    def band_width(self) -> float:
        if self.intervals <= 0:
            return 0.0
        return (self.x1 - self.x0) / self.intervals

    def y(self, v: float) -> float:
        return self.y1 - (v - self.y_min) / self.y_range * (self.y1 - self.y0)

    def tick_y_values(self, count: int) -> list[float]:
        if count <= 1:
            return [self.y_min]
        return [self.y_min + i * self.y_range / (count - 1) for i in range(count)]


def _tick_positions(n: int, step: int) -> list[int]:
    if n <= 1:
        return [0]
    step = max(step, 1)
    pos = list(range(0, n, step))
    if pos[-1] != n - 1:
        pos.append(n - 1)
    return pos


# ===========================================
# Shared drawing blocks
# ===========================================


def _add_background(svg: ET.Element, cfg: ChartConfig) -> None:
    _sub(svg, "rect", width=cfg.width, height=cfg.height, fill=cfg.background)


def _add_grid(svg: ET.Element, scale: Scale, cfg: ChartConfig) -> None:
    for v in scale.tick_y_values(cfg.y_ticks):
        y = scale.y(v)
        _sub(
            svg,
            "line",
            x1=scale.x0,
            y1=y,
            x2=scale.x1,
            y2=y,
            stroke=cfg.grid_color,
            stroke_dasharray=cfg.grid_dash,
            stroke_width=cfg.axis_stroke_width,
        )


def _add_axes(svg: ET.Element, scale: Scale, cfg: ChartConfig) -> None:
    _sub(
        svg,
        "line",
        x1=scale.x0,
        y1=scale.y0,
        x2=scale.x0,
        y2=scale.y1,
        stroke=cfg.axis_color,
        stroke_width=cfg.axis_stroke_width,
    )
    _sub(
        svg,
        "line",
        x1=scale.x0,
        y1=scale.y1,
        x2=scale.x1,
        y2=scale.y1,
        stroke=cfg.axis_color,
        stroke_width=cfg.axis_stroke_width,
    )


def _add_y_ticks(
    svg: ET.Element,
    scale: Scale,
    cfg: ChartConfig,
    fmt: str = "{:.2f}",
) -> None:
    for v in scale.tick_y_values(cfg.y_ticks):
        y = scale.y(v)
        _sub(
            svg,
            "line",
            x1=scale.x0 - 4,
            y1=y,
            x2=scale.x0,
            y2=y,
            stroke=cfg.axis_color,
            stroke_width=cfg.axis_stroke_width,
        )
        _text(
            svg,
            scale.x0 - 8,
            y + 4,
            fmt.format(v),
            anchor="end",
            size=cfg.tick_font_size,
            color=cfg.text_color,
            family=cfg.font_family,
        )


def _add_x_ticks(
    svg: ET.Element,
    scale: Scale,
    cfg: ChartConfig,
    labels: Sequence[str] | None = None,
) -> None:
    """
    labels provided → band mode (ticks at band centers).
    labels None     → interval mode (ticks at point positions).
    """
    step = max(cfg.n_points // cfg.max_x_ticks, 1)
    for i in _tick_positions(cfg.n_points, step):
        if labels is not None:
            x = scale.x_band(i)
            anchor: TextAnchor = "middle"
            content: str = labels[i]
        else:
            x = scale.x(i)
            if i == 0:
                anchor = "start"
            elif i == cfg.n_points - 1:
                anchor = "end"
            else:
                anchor = "middle"
            content = str(i)

        _sub(
            svg,
            "line",
            x1=x,
            y1=scale.y1,
            x2=x,
            y2=scale.y1 + 4,
            stroke=cfg.axis_color,
            stroke_width=cfg.axis_stroke_width,
        )
        _text(
            svg,
            x,
            scale.y1 + 18,
            content,
            anchor=anchor,
            size=cfg.tick_font_size,
            color=cfg.text_color,
            family=cfg.font_family,
        )


def _add_axis_labels(svg: ET.Element, scale: Scale, cfg: ChartConfig) -> None:
    if cfg.x_label:
        _text(
            svg,
            (scale.x0 + scale.x1) / 2,
            cfg.height - 12,
            cfg.x_label,
            anchor="middle",
            size=cfg.label_font_size,
            color=cfg.text_color,
            family=cfg.font_family,
        )
    if cfg.y_label:
        y_mid = (scale.y0 + scale.y1) / 2
        _text(
            svg,
            18,
            y_mid,
            cfg.y_label,
            anchor="middle",
            size=cfg.label_font_size,
            color=cfg.text_color,
            family=cfg.font_family,
            transform=f"rotate(-90, 18, {y_mid})",
        )


def _add_title(svg: ET.Element, cfg: ChartConfig) -> None:
    _text(
        svg,
        cfg.width / 2,
        26,
        cfg.title,
        anchor="middle",
        size=cfg.title_font_size,
        color=cfg.title_color,
        family=cfg.font_family,
        weight="bold",
    )


def _add_legend(
    svg: ET.Element,
    scale: Scale,
    cfg: ChartConfig,
    entries: Sequence[LegendEntry],
    position: LegendPosition = "top-right",
) -> None:
    if not entries:
        return
    longest = max(len(label) for _, label in entries)
    box_w = cfg.legend_pad * 2 + cfg.legend_swatch + 6 + longest * 7
    row_h = cfg.legend_gap
    box_h = cfg.legend_pad * 2 + row_h * len(entries)

    if position == "top-left":
        box_x, box_y = scale.x0 + 8, scale.y0 + 6
    elif position == "top-outside":
        box_x, box_y = cfg.width - cfg.margin - box_w, 36
    else:
        box_x, box_y = scale.x1 - box_w - 4, scale.y0 + 6

    _sub(
        svg,
        "rect",
        x=box_x,
        y=box_y,
        width=box_w,
        height=box_h,
        fill=cfg.background,
        stroke="#ddd",
        stroke_width=1,
        rx=3,
    )
    for row, (color, label) in enumerate(entries):
        ly = box_y + cfg.legend_pad + row * row_h + row_h / 2
        _sub(
            svg,
            "line",
            x1=box_x + cfg.legend_pad,
            y1=ly,
            x2=box_x + cfg.legend_pad + cfg.legend_swatch,
            y2=ly,
            stroke=color,
            stroke_width=cfg.mark_stroke_width,
        )
        _text(
            svg,
            box_x + cfg.legend_pad + cfg.legend_swatch + 6,
            ly + 4,
            label,
            anchor="start",
            size=cfg.legend_font_size,
            color=cfg.text_color,
            family=cfg.font_family,
        )


# ===========================================
# Plumbing
# ===========================================


def _build_scale(
    cfg: ChartConfig,
    all_vals: Sequence[float],
    *,
    y_min_override: float | None = None,
    y_max_override: float | None = None,
    band_mode: bool = False,
) -> Scale:
    """
    Build a Scale.

    In ``band_mode`` (bar charts) the y-axis is **anchored at 0** and padding
    is applied only to the top, so bars always sit on the x-axis. Without this,
    symmetric padding pushes y_min below 0 and the axis line floats above the
    bars.
    """
    v_min = y_min_override if y_min_override is not None else min(all_vals)
    v_max = y_max_override if y_max_override is not None else max(all_vals)
    span = (v_max - v_min) or 1.0
    pad = span * cfg.y_padding

    if band_mode:
        y_min = 0.0
        y_max = v_max + pad
    else:
        y_min, y_max = v_min - pad, v_max + pad

    x0, y0 = cfg.margin, cfg.margin
    x1, y1 = cfg.width - cfg.margin, cfg.height - cfg.margin
    return Scale(x0, y0, x1, y1, y_min, y_max, cfg.n_points, band_mode=band_mode)


def _new_svg(cfg: ChartConfig) -> ET.Element:
    return ET.Element(
        "svg",
        attrs(
            width=cfg.width,
            height=cfg.height,
            xmlns="http://www.w3.org/2000/svg",
            viewBox=f"0 0 {cfg.width} {cfg.height}",
        ),
    )


def _write_svg(svg: ET.Element, filename: str) -> str:
    ET.indent(svg)
    ET.ElementTree(svg).write(filename, encoding="unicode", xml_declaration=True)
    # print(f"Saved → {filename}")
    return filename


def _overrides(obj: Any, **overrides: Any) -> None:
    for k, v in overrides.items():
        setattr(obj, k, v)


# ===========================================
# Line graph
# ===========================================


def linegraph(
    x: Sequence[float] | None = None,
    series: Sequence[SeriesSpec] = (),
    filename: str = "chart.svg",
    config: ChartConfig | None = None,
    legend_position: LegendPosition = "top-right",
    show_markers: bool = False,
    marker_labels: bool | None = None,
    marker_label_fmt: str | None = None,
    marker_label_every: int | None = None,
    marker_label_rotation: int | None = None,
    **overrides: Any,
) -> str:
    """
    Multi-series line graph.

    Parameters
    ----------
    x
        Optional x-tick *labels*. If given, length must equal the series length.
        Positions on the plot are always index-based; this only relabels the
        x-axis. For true data-driven x, slice your series beforehand.
    series
        ``[(label, y_values, color), ...]``.
    show_markers
        If True, draw a small circle at every data point (useful for short
        series). Singleton series always get a marker so they're visible.
    """
    cfg = config or ChartConfig()
    _overrides(cfg, **overrides)

    lengths = {len(ys) for _, ys, _ in series}
    if len(lengths) != 1:
        raise ValueError(f"All series must have the same length, got {lengths}")
    n = lengths.pop()
    if n == 0:
        raise ValueError("Empty series")
    cfg.n_points = n
    if x is not None and len(x) != n:
        raise ValueError(f"x has {len(x)} labels but series has {n} points")

    x_vals = list(x) if x is not None else [float(i) for i in range(n)]
    show_labels = cfg.marker_labels if marker_labels is None else marker_labels
    fmt = marker_label_fmt or cfg.marker_label_fmt
    every = marker_label_every or cfg.marker_label_every
    rot = (
        marker_label_rotation
        if marker_label_rotation is not None
        else cfg.marker_label_rotation
    )

    all_vals = [v for _, ys, _ in series for v in ys]
    scale = _build_scale(cfg, all_vals, band_mode=False)

    svg = _new_svg(cfg)
    _add_background(svg, cfg)
    _add_grid(svg, scale, cfg)
    _add_axes(svg, scale, cfg)

    right_edge = scale.x1
    edge_margin = 40  # px inside the right edge where labels flip

    for s_idx, (_label, ys, color) in enumerate(series):
        if n > 1:
            pts = " ".join(f"{scale.x(i)},{scale.y(v)}" for i, v in enumerate(ys))
            _sub(
                svg,
                "polyline",
                points=pts,
                fill="none",
                stroke=color,
                stroke_width=cfg.mark_stroke_width,
            )

        stagger = s_idx * cfg.marker_label_stagger
        for i, v in enumerate(ys):
            cx, cy = scale.x(i), scale.y(v)
            if show_markers or n == 1:
                _sub(
                    svg,
                    "circle",
                    cx=cx,
                    cy=cy,
                    r=cfg.marker_radius,
                    fill=color,
                    stroke="none",
                )

            if not show_labels:
                continue
            if i % every != 0 and i != n - 1:
                continue

            # Flip anchor near right edge so text stays inside the plot.
            near_right = cx > right_edge - edge_margin
            anchor: TextAnchor = "end" if near_right else "middle"
            # When flipped, shift the label left instead of right
            dx = cfg.marker_label_dx + (-8 if near_right else 0)
            dy = cfg.marker_label_dy + stagger

            text = fmt.format(x=x_vals[i], y=v)
            transform = None
            if rot != 0:
                # Rotate around the label anchor point
                transform = f"rotate({rot} {cx + dx} {cy + dy})"

            _text(
                svg,
                cx + dx,
                cy + dy,
                text,
                anchor=anchor,
                size=cfg.marker_label_size,
                color=cfg.marker_label_color,
                family=cfg.font_family,
                transform=transform,
            )

    labels = (
        [str(int(v)) if float(v).is_integer() else str(v) for v in x_vals]
        if x is not None
        else None
    )
    _add_y_ticks(svg, scale, cfg)
    _add_x_ticks(svg, scale, cfg, labels=labels)
    _add_axis_labels(svg, scale, cfg)
    _add_title(svg, cfg)
    _add_legend(
        svg, scale, cfg, [(c, l) for l, _, c in series], position=legend_position
    )

    return _write_svg(svg, filename)


# ===========================================
# Bar chart
# ===========================================


def barchart(
    labels: Sequence[str],
    values: Sequence[float],
    colors: Sequence[RGB] | RGB = "#3498db",
    filename: str = "bar.svg",
    config: ChartConfig | None = None,
    bar_width: float = 0.7,
    show_values: bool = True,
    value_fmt: str = "{:.0f}",
    legend_position: LegendPosition = "top-right",
    **overrides: Any,
) -> str:
    cfg = config or ChartConfig()
    _overrides(cfg, **overrides)
    n = len(values)
    cfg.n_points = n

    colors_seq: Sequence[RGB] = [colors] * n if isinstance(colors, str) else colors

    v_min = min(0.0, min(values))
    v_max = max(0.0, max(values))
    scale = _build_scale(
        cfg,
        values,
        y_min_override=v_min,
        y_max_override=v_max,
        band_mode=True,
    )

    svg = _new_svg(cfg)
    _add_background(svg, cfg)
    _add_grid(svg, scale, cfg)
    _add_axes(svg, scale, cfg)

    half = scale.band_width() * bar_width / 2
    zero_y = scale.y(0.0)

    for i, v in enumerate(values):
        cx = scale.x_band(i)
        top = scale.y(v)
        y = min(top, zero_y)
        h = abs(zero_y - top) or 0.5
        _sub(
            svg,
            "rect",
            x=cx - half,
            y=y,
            width=half * 2,
            height=h,
            fill=colors_seq[i],
            stroke="none",
        )
        if show_values:
            label_y = top - 6 if v >= 0 else top + 14
            _text(
                svg,
                cx,
                label_y,
                value_fmt.format(v),
                anchor="middle",
                size=cfg.tick_font_size,
                color=cfg.text_color,
                family=cfg.font_family,
            )

    _add_y_ticks(svg, scale, cfg)
    _add_x_ticks(svg, scale, cfg, labels=[str(l) for l in labels])
    _add_axis_labels(svg, scale, cfg)
    _add_title(svg, cfg)

    return _write_svg(svg, filename)


# ===========================================
# Stacked bar chart
# ===========================================


def stackedbarchart(
    labels: Sequence[str],
    series: Sequence[SeriesSpec],
    filename: str = "stacked_bar.svg",
    config: ChartConfig | None = None,
    bar_width: float = 0.7,
    show_totals: bool = False,
    total_fmt: str = "{:.1f}",
    legend_position: LegendPosition = "top-outside",
    **overrides: Any,
) -> str:
    cfg = config or ChartConfig()
    _overrides(cfg, **overrides)
    n = len(labels)
    cfg.n_points = n

    totals = [sum(s[1][i] for s in series) for i in range(n)]
    scale = _build_scale(
        cfg,
        totals + [0.0],
        y_min_override=min(0.0, min(totals)),
        y_max_override=max(0.0, max(totals)),
        band_mode=True,
    )

    svg = _new_svg(cfg)
    _add_background(svg, cfg)
    _add_grid(svg, scale, cfg)
    _add_axes(svg, scale, cfg)

    half = scale.band_width() * bar_width / 2
    baseline: list[float] = [0.0] * n

    for _label, values, color in series:
        for i, v in enumerate(values):
            bottom_val = baseline[i]
            top_val = bottom_val + v
            y_top = scale.y(top_val)
            y_bottom = scale.y(bottom_val)
            x = scale.x_band(i) - half
            h = abs(y_bottom - y_top)
            _sub(
                svg,
                "rect",
                x=x,
                y=min(y_top, y_bottom),
                width=half * 2,
                height=h,
                fill=color,
                stroke="white",
                stroke_width=0.5,
            )
            baseline[i] = top_val

    if show_totals:
        for i, t in enumerate(baseline):
            _text(
                svg,
                scale.x_band(i),
                scale.y(t) - 6,
                total_fmt.format(t),
                anchor="middle",
                size=cfg.tick_font_size,
                color=cfg.text_color,
                family=cfg.font_family,
                weight="bold",
            )

    _add_y_ticks(svg, scale, cfg)
    _add_x_ticks(svg, scale, cfg, labels=[str(l) for l in labels])
    _add_axis_labels(svg, scale, cfg)
    _add_title(svg, cfg)
    _add_legend(
        svg, scale, cfg, [(c, l) for l, _, c in series], position=legend_position
    )

    return _write_svg(svg, filename)


# ===========================================
# Demo
# ===========================================


if __name__ == "__main__":
    linegraph(
        series=[
            ("train", [2.5 * 0.9**i for i in range(50)], "#e74c3c"),
            ("val", [2.3 * 0.92**i for i in range(50)], "#3498db"),
        ],
        filename="loss.svg",
        title="Training Loss",
        x_label="Epoch",
        y_label="Loss",
        show_markers=True,
        marker_labels=True,
        marker_label_every=3,
        marker_label_rotation=-90,  # vertical
        marker_label_dx=0.0,
        marker_label_dy=-8.0,
    )

    # barchart(
    #     labels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
    #     values=[12, 19, 8, 15, 22, 10, 5],
    #     colors="#2ecc71",
    #     filename="bar.svg",
    #     title="Daily Sales",
    #     x_label="Day",
    #     y_label="Units",
    #     show_values=True,
    #     value_fmt="{:.0f}",
    # )

    # stackedbarchart(
    #     labels=["Q1", "Q2", "Q3", "Q4"],
    #     series=[
    #         ("Product A", [30, 40, 35, 50], "#3498db"),
    #         ("Product B", [20, 25, 30, 20], "#e67e22"),
    #         ("Product C", [10, 15, 20, 25], "#9b59b6"),
    #     ],
    #     filename="stacked.svg",
    #     title="Quarterly Revenue by Product",
    #     x_label="Quarter",
    #     y_label="Revenue ($k)",
    #     show_totals=True,
    #     legend_position="top-outside",
    # )

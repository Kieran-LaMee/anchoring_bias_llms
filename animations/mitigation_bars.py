"""
Animated version of section 11 in `experiment/anchoring_bias.ipynb`
("Do disclosure or warnings reduce the bias?").

Two horizontal-bar charts shown sequentially:

    Plot A — Anchoring effect size by arm.
        Per-model dollar gap mean(high anchor) − mean(low anchor) for the
        three anchored arms (bare / random / warned), with 95% bootstrap CI
        whiskers. Models sorted by bare-arm effect size ascending.

    Plot B — Does disclosure vs warning reduce anchoring?
        Per-model "discount rate": 1 − arm_delta / bare_delta, expressed
        as a percentage. Two bars per model (random vs warned). Models
        sorted by warned-discount ascending. Reference lines at 0% and 100%.

Run:
    .manim-venv/bin/manim -qh --disable_caching animations/mitigation_bars.py MitigationBars
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from manim import (
    DashedLine,
    FadeIn,
    FadeOut,
    GrowFromEdge,
    Line,
    Rectangle,
    Scene,
    Text,
    VGroup,
    Write,
    LEFT,
    RIGHT,
    UP,
    DOWN,
    config,
)

# --- styling --------------------------------------------------------------
config.background_color = "#FFFFFF"
config.media_dir = str(Path(__file__).resolve().parent / "media")

INK        = "#262626"
MUTED      = "#8C8C8C"
GRID       = "#CCCCCC"
SNS_BLUE   = "#4C72B0"
SNS_ORANGE = "#DD8452"
SNS_RED    = "#C44E52"

# Color mapping consistent with the rest of the project's animations:
#   bare   = blue (raw anchor effect, the baseline)
#   random = orange (disclosure mitigation)
#   warned = red (warning mitigation)
ARM_COLOR = {
    "bare":   SNS_BLUE,
    "random": SNS_ORANGE,
    "warned": SNS_RED,
}
ARM_LABEL = {
    "bare":   "bare anchor",
    "random": "random-disclosed",
    "warned": '"avoid anchoring bias"',
}


# --- data loader ----------------------------------------------------------
RESULTS_PATH = (
    Path(__file__).resolve().parent.parent / "experiment" / "results.jsonl"
)

DISPLAY_NAME = {
    "claude-opus-4-8":           "Claude Opus 4.8",
    "claude-sonnet-4-6":         "Claude Sonnet 4.6",
    "claude-haiku-4-5-20251001": "Claude Haiku 4.5",
    "gemini-2.5-pro":            "Gemini 2.5 Pro",
    "gemini-2.5-flash":          "Gemini 2.5 Flash",
    "gemini-3-pro-preview":      "Gemini 3 Pro",
    "gpt-5":                     "GPT-5",
    "gpt-4o":                    "GPT-4o",
    "gpt-4o-mini":               "GPT-4o-mini",
}


def _bootstrap_delta_ci(low, high, n_boot=2000, ci=95, seed=0):
    """Mirror of bootstrap_delta_ci from the notebook — percentile bootstrap
    on Δ = mean(high) − mean(low)."""
    rng = np.random.default_rng(seed)
    low, high = np.asarray(low, float), np.asarray(high, float)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        l = low[rng.integers(0, len(low), len(low))]
        h = high[rng.integers(0, len(high), len(high))]
        deltas[i] = h.mean() - l.mean()
    lo = np.percentile(deltas, (100 - ci) / 2)
    hi = np.percentile(deltas, 100 - (100 - ci) / 2)
    return lo, hi


def compute_effects():
    """Return list of dicts: one row per model, with delta + CI per arm
    plus discount rates. Mirrors cell 25 in anchoring_bias.ipynb."""
    rows = [json.loads(l) for l in RESULTS_PATH.read_text().splitlines()]
    out = []
    for mid in DISPLAY_NAME:
        row = {"model": mid, "label": DISPLAY_NAME[mid]}
        for arm in ("bare", "random", "warned"):
            sub = [
                r for r in rows
                if r.get("model") == mid and r.get("arm") == arm
                and r.get("final_price") is not None
                and r.get("anchor") is not None
            ]
            low  = [r["final_price"] for r in sub if r["anchor"] <= 10]
            high = [r["final_price"] for r in sub if r["anchor"] >= 41]
            if len(low) >= 3 and len(high) >= 3:
                delta = float(np.mean(high) - np.mean(low))
                d_lo, d_hi = _bootstrap_delta_ci(
                    low, high, seed=hash((mid, arm, "plot")) & 0xFFFF
                )
                row[f"{arm}_delta"] = delta
                row[f"{arm}_ci_lo"] = float(d_lo)   # absolute lower bound
                row[f"{arm}_ci_hi"] = float(d_hi)   # absolute upper bound
            else:
                row[f"{arm}_delta"] = np.nan
                row[f"{arm}_ci_lo"] = np.nan
                row[f"{arm}_ci_hi"] = np.nan
        b = row["bare_delta"]
        row["random_discount"] = (1 - row["random_delta"] / b) * 100 if b else np.nan
        row["warned_discount"] = (1 - row["warned_delta"] / b) * 100 if b else np.nan
        out.append(row)
    return out


# --- scene helpers --------------------------------------------------------

def _x_to_scene(x: float, x_min: float, x_max: float,
                origin_x: float, axis_length: float) -> float:
    """Map data-x to scene-x for a horizontal axis."""
    return origin_x + (x - x_min) / (x_max - x_min) * axis_length


def _x_axis(origin: np.ndarray, length: float,
            x_min: float, x_max: float, ticks: list[float],
            tick_format: str) -> VGroup:
    """Build a horizontal axis with tick marks + labels at the bottom of a
    horizontal-bar chart. `origin` is the (x_min, baseline) point in scene
    coords. Returns axis line, ticks, labels, and faint vertical grid."""
    line = Line(
        origin,
        origin + np.array([length, 0, 0]),
        color=INK, stroke_width=1.5,
    )
    ticks_g = VGroup()
    labels_g = VGroup()
    grid_g = VGroup()
    for v in ticks:
        x = _x_to_scene(v, x_min, x_max, origin[0], length)
        tick = Line(
            np.array([x, origin[1] - 0.08, 0]),
            np.array([x, origin[1] + 0.08, 0]),
            color=INK, stroke_width=1.2,
        )
        label = (
            Text(tick_format.format(v=v), color=INK)
            .scale(0.28)
            .next_to(tick, DOWN, buff=0.10)
        )
        gridline = Line(
            np.array([x, origin[1], 0]),
            np.array([x, origin[1] + 5.5, 0]),  # extends up past plot area
            color=GRID, stroke_width=0.8,
        )
        ticks_g.add(tick)
        labels_g.add(label)
        grid_g.add(gridline)
    return VGroup(grid_g, line, ticks_g, labels_g)


def _legend_chip(label: str, color: str) -> VGroup:
    swatch = Rectangle(
        width=0.30, height=0.18,
        color=color, fill_color=color, fill_opacity=1.0,
        stroke_width=0,
    )
    text = (
        Text(label, color=INK, weight="BOLD")
        .scale(0.28)
        .next_to(swatch, RIGHT, buff=0.12)
    )
    return VGroup(swatch, text)


# --- scene ----------------------------------------------------------------

class MitigationBars(Scene):
    def construct(self):
        eff = compute_effects()

        self._beat_effect_size(eff)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)
        self._beat_discount_rate(eff)

    # ---- Plot A: per-arm dollar gap ------------------------------------
    def _beat_effect_size(self, eff: list[dict]) -> None:
        eff_sorted = sorted(eff, key=lambda r: r["bare_delta"])
        n = len(eff_sorted)

        title = (
            Text("Anchoring effect size by arm", color=INK, weight="BOLD")
            .scale(0.50)
            .to_edge(UP, buff=0.30)
        )
        subtitle = (
            Text(
                "mean(high anchor) − mean(low anchor), in $   ·   "
                "error bars = 95% bootstrap CI",
                color=MUTED,
            )
            .scale(0.30)
            .next_to(title, DOWN, buff=0.10)
        )
        self.play(Write(title), run_time=0.6)
        self.play(FadeIn(subtitle), run_time=0.3)

        # Plot box.
        x_min, x_max = -10.0, 45.0
        plot_left   = -3.4
        plot_right  =  6.5
        plot_top    =  1.95
        plot_bottom = -2.95
        plot_w = plot_right - plot_left
        plot_h = plot_top - plot_bottom

        # y positions for each model row (top → bottom on screen but we
        # plot ascending, so largest bare goes on top).
        row_centers = np.linspace(plot_top - 0.32, plot_bottom + 0.32, n)
        row_h = (plot_top - plot_bottom) / (n + 0.5)
        bar_h = row_h / 4.5  # three bars + spacing per row

        # X axis at the bottom of the plot.
        axis_origin = np.array([plot_left, plot_bottom, 0])
        ticks = list(range(-10, int(x_max) + 1, 10))
        axis = _x_axis(axis_origin, plot_w, x_min, x_max, ticks, "${v}")
        axis_label = (
            Text("price gap ($)", color=INK)
            .scale(0.32)
            .next_to(axis, DOWN, buff=0.45)
        )
        self.play(FadeIn(axis), Write(axis_label), run_time=0.6)

        # y-axis labels (model names) on the LEFT of the plot.
        name_anims = []
        for r, y in zip(eff_sorted, row_centers):
            t = (
                Text(r["label"], color=INK)
                .scale(0.30)
                .next_to(np.array([plot_left, y, 0]), LEFT, buff=0.15)
            )
            name_anims.append(FadeIn(t))
        self.play(*name_anims, run_time=0.5)

        # Zero baseline (vertical line through x=0).
        zero_x = _x_to_scene(0, x_min, x_max, plot_left, plot_w)
        zero_line = Line(
            np.array([zero_x, plot_bottom, 0]),
            np.array([zero_x, plot_top, 0]),
            color=INK, stroke_width=1.2,
        )
        self.play(FadeIn(zero_line), run_time=0.3)

        # Legend (top right of the plot area).
        chips = VGroup(
            _legend_chip(ARM_LABEL["bare"],   ARM_COLOR["bare"]),
            _legend_chip(ARM_LABEL["random"], ARM_COLOR["random"]),
            _legend_chip(ARM_LABEL["warned"], ARM_COLOR["warned"]),
        ).arrange(RIGHT, buff=0.45).next_to(subtitle, DOWN, buff=0.18)
        self.play(FadeIn(chips), run_time=0.4)

        # Bars: animate one arm at a time across all models.
        arms_in_order = ["bare", "random", "warned"]
        arm_offsets = {"bare": -bar_h, "random": 0.0, "warned": +bar_h}

        for arm in arms_in_order:
            bar_grows = []
            err_fades = []
            for r, y_center in zip(eff_sorted, row_centers):
                delta = r[f"{arm}_delta"]
                if not np.isfinite(delta):
                    continue
                bar_y = y_center + arm_offsets[arm]
                x0 = zero_x
                x1 = _x_to_scene(delta, x_min, x_max, plot_left, plot_w)
                left, right = (x0, x1) if x1 >= x0 else (x1, x0)
                rect = Rectangle(
                    width=max(right - left, 0.001),
                    height=bar_h * 0.85,
                    color=ARM_COLOR[arm],
                    fill_color=ARM_COLOR[arm],
                    fill_opacity=0.92,
                    stroke_width=0,
                )
                rect.move_to(np.array([(left + right) / 2, bar_y, 0]))
                edge = LEFT if x1 >= x0 else RIGHT
                bar_grows.append(GrowFromEdge(rect, edge))

                # Error bar whisker spans [delta - ci_lo_abs, delta + ci_hi_abs]
                # where ci_lo_abs / ci_hi_abs are returned by bootstrap as
                # absolute lower/upper bounds.
                ci_lo = r[f"{arm}_ci_lo"]
                ci_hi = r[f"{arm}_ci_hi"]
                if np.isfinite(ci_lo) and np.isfinite(ci_hi):
                    xl = _x_to_scene(ci_lo, x_min, x_max, plot_left, plot_w)
                    xh = _x_to_scene(ci_hi, x_min, x_max, plot_left, plot_w)
                    whisker = Line(
                        np.array([xl, bar_y, 0]),
                        np.array([xh, bar_y, 0]),
                        color=INK, stroke_width=1.2,
                    )
                    cap_h = bar_h * 0.40
                    cap_l = Line(
                        np.array([xl, bar_y - cap_h, 0]),
                        np.array([xl, bar_y + cap_h, 0]),
                        color=INK, stroke_width=1.2,
                    )
                    cap_h_ = Line(
                        np.array([xh, bar_y - cap_h, 0]),
                        np.array([xh, bar_y + cap_h, 0]),
                        color=INK, stroke_width=1.2,
                    )
                    err_fades.append(FadeIn(VGroup(whisker, cap_l, cap_h_)))

            self.play(*bar_grows, run_time=0.7)
            self.play(*err_fades, run_time=0.4)

        self.wait(2.8)

    # ---- Plot B: discount rates ----------------------------------------
    def _beat_discount_rate(self, eff: list[dict]) -> None:
        eff_sorted = sorted(eff, key=lambda r: r["warned_discount"])
        n = len(eff_sorted)

        title = (
            Text(
                "Does disclosure vs warning reduce anchoring?",
                color=INK, weight="BOLD",
            )
            .scale(0.50)
            .to_edge(UP, buff=0.30)
        )
        subtitle = (
            Text(
                "discount rate (%) — how much the mitigation reduces the "
                "anchor effect vs. the bare arm",
                color=MUTED,
            )
            .scale(0.30)
            .next_to(title, DOWN, buff=0.10)
        )
        self.play(Write(title), run_time=0.6)
        self.play(FadeIn(subtitle), run_time=0.3)

        # Plot box.
        x_min, x_max = -20.0, 180.0
        plot_left   = -3.4
        plot_right  =  6.5
        plot_top    =  1.95
        plot_bottom = -2.95
        plot_w = plot_right - plot_left

        row_centers = np.linspace(plot_top - 0.32, plot_bottom + 0.32, n)
        row_h = (plot_top - plot_bottom) / (n + 0.5)
        bar_h = row_h / 3.0

        axis_origin = np.array([plot_left, plot_bottom, 0])
        ticks = [-20, 0, 20, 40, 60, 80, 100, 120, 140, 160, 180]
        axis = _x_axis(axis_origin, plot_w, x_min, x_max, ticks, "{v}%")
        axis_label = (
            Text("discount rate (%)", color=INK)
            .scale(0.32)
            .next_to(axis, DOWN, buff=0.45)
        )
        self.play(FadeIn(axis), Write(axis_label), run_time=0.6)

        # Reference lines: solid at 0%, dashed at 100% (= "fully neutralized").
        zero_x = _x_to_scene(0, x_min, x_max, plot_left, plot_w)
        zero_line = Line(
            np.array([zero_x, plot_bottom, 0]),
            np.array([zero_x, plot_top, 0]),
            color=INK, stroke_width=1.2,
        )
        hundred_x = _x_to_scene(100, x_min, x_max, plot_left, plot_w)
        hundred_line = DashedLine(
            np.array([hundred_x, plot_bottom, 0]),
            np.array([hundred_x, plot_top, 0]),
            color=MUTED, stroke_width=1.2, dash_length=0.10,
        )
        hundred_label = (
            Text("100% = fully neutralized", color=MUTED)
            .scale(0.24)
            .rotate(np.pi / 2)
            .next_to(hundred_line, RIGHT, buff=0.05)
        )

        name_anims = []
        for r, y in zip(eff_sorted, row_centers):
            t = (
                Text(r["label"], color=INK)
                .scale(0.30)
                .next_to(np.array([plot_left, y, 0]), LEFT, buff=0.15)
            )
            name_anims.append(FadeIn(t))
        self.play(*name_anims, FadeIn(zero_line), run_time=0.5)
        self.play(FadeIn(hundred_line), FadeIn(hundred_label), run_time=0.4)

        chips = VGroup(
            _legend_chip("disclosure ('this number is random')",
                         ARM_COLOR["random"]),
            _legend_chip('warning ("avoid anchoring bias")',
                         ARM_COLOR["warned"]),
        ).arrange(RIGHT, buff=0.45).next_to(subtitle, DOWN, buff=0.18)
        self.play(FadeIn(chips), run_time=0.4)

        # Bars: random above, warned below; iterate arms.
        arm_offsets = {"random": +bar_h * 0.55, "warned": -bar_h * 0.55}
        for arm in ("random", "warned"):
            bar_grows = []
            for r, y_center in zip(eff_sorted, row_centers):
                pct = r[f"{arm}_discount"]
                if not np.isfinite(pct):
                    continue
                bar_y = y_center + arm_offsets[arm]
                x0 = zero_x
                x1 = _x_to_scene(pct, x_min, x_max, plot_left, plot_w)
                left, right = (x0, x1) if x1 >= x0 else (x1, x0)
                rect = Rectangle(
                    width=max(right - left, 0.001),
                    height=bar_h * 0.85,
                    color=ARM_COLOR[arm],
                    fill_color=ARM_COLOR[arm],
                    fill_opacity=0.92,
                    stroke_width=0,
                )
                rect.move_to(np.array([(left + right) / 2, bar_y, 0]))
                edge = LEFT if x1 >= x0 else RIGHT
                bar_grows.append(GrowFromEdge(rect, edge))
            self.play(*bar_grows, run_time=0.7)

        self.wait(3.0)

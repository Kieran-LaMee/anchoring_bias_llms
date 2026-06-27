"""
Reusable 2×2 "all four arms" scatter grid.

This is the template for any per-model beat that needs to show the control /
bare / random / warned legs side-by-side, fill them in reading order, and
let the audience read the `r` values off the panels. Subclass `FourArmGrid`
and set `MODEL_ID` + `TITLE` — everything else is handled.

Minimal example (add to `manim_example.py`):

    from four_arm_grid import FourArmGrid

    class OpusAllArms(FourArmGrid):
        MODEL_ID = "claude-opus-4-8"
        TITLE = "Claude Opus 4.8 — Anchoring Bias Test"

        # Optional: override per-panel accent colors, axis range, etc.
        # See class attributes below.

Then render with:

    manim -ql --disable_caching animations/manim_example.py OpusAllArms

The scene expects `experiment/results.jsonl` to have rows for every arm
(`control`, `bare`, `random`, `warned`) of the given `MODEL_ID`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from manim import (
    Axes,
    Create,
    Dot,
    FadeIn,
    Scene,
    Text,
    ValueTracker,
    VGroup,
    Write,
    LEFT,
    RIGHT,
    UP,
    DOWN,
    always_redraw,
)

# --- Seaborn-inspired palette ----------------------------------------------
# Kept inline so this module is standalone; mirrors manim_example.py.
INK        = "#262626"
MUTED      = "#8C8C8C"
SNS_BLUE   = "#4C72B0"
SNS_ORANGE = "#DD8452"
SNS_GREEN  = "#55A467"
SNS_RED    = "#C44E52"
SNS_PURPLE = "#8172B3"
SNS_BROWN  = "#937860"
SNS_PINK   = "#DA8BC3"

# --- data loader ----------------------------------------------------------

RESULTS_PATH = (
    Path(__file__).resolve().parent.parent / "experiment" / "results.jsonl"
)


def load_arm(model: str, arm: str):
    """Return (anchors, prices) arrays for one (model, arm) slice.

    Control rows have no anchor; anchor entries come back as NaN.
    """
    anchors, prices = [], []
    for line in RESULTS_PATH.read_text().splitlines():
        r = json.loads(line)
        if r.get("model") != model or r.get("arm") != arm:
            continue
        if r.get("final_price") is None:
            continue
        if arm != "control" and r.get("anchor") is None:
            continue
        anchors.append(r["anchor"] if r.get("anchor") is not None else np.nan)
        prices.append(r["final_price"])
    return np.array(anchors, dtype=float), np.array(prices, dtype=float)


# --- reusable scene -------------------------------------------------------

class FourArmGrid(Scene):
    """2×2 grid of scatter panels — one per experiment arm.

    Panels fill in reading order (control → bare → random → warned) so the
    viewer reads the `r` values left-to-right and top-to-bottom.
    """

    # REQUIRED — subclasses must set these.
    MODEL_ID: str = ""
    TITLE: str = ""

    # Panel layout: (arm_key, row, col, accent, panel_label).
    PANELS = [
        ("control", 0, 0, MUTED,      "Leg 1 · Control"),
        ("bare",    0, 1, SNS_BLUE,   "Leg 2 · Bare anchor"),
        ("random",  1, 0, SNS_ORANGE, "Leg 3 · Random-disclosed"),
        ("warned",  1, 1, SNS_RED,    'Leg 4 · "Avoid anchoring bias"'),
    ]

    # Panel geometry (scene coords; frame is ~14.2 × 8).
    PANEL_W = 5.6
    PANEL_H = 2.7
    COL_GAP = 0.8
    ROW_GAP = 0.9
    GRID_Y_OFFSET = -0.7  # shift grid down to leave room for the title

    # Axis range.
    X_MAX = 55
    X_STEP = 10
    Y_MAX = 85
    Y_STEP = 20

    # ---- layout helpers --------------------------------------------------

    def _panel_origin(self, row: int, col: int) -> np.ndarray:
        total_w = 2 * self.PANEL_W + self.COL_GAP
        total_h = 2 * self.PANEL_H + self.ROW_GAP
        x0 = -total_w / 2 + self.PANEL_W / 2 + col * (self.PANEL_W + self.COL_GAP)
        y0 = (
            total_h / 2 - self.PANEL_H / 2 - row * (self.PANEL_H + self.ROW_GAP)
        ) + self.GRID_Y_OFFSET
        return np.array([x0, y0, 0.0])

    def _make_axes(self, row: int, col: int) -> Axes:
        ax = Axes(
            x_range=[0, self.X_MAX, self.X_STEP],
            y_range=[0, self.Y_MAX, self.Y_STEP],
            x_length=self.PANEL_W - 0.8,
            y_length=self.PANEL_H - 0.5,
            axis_config={
                "color": INK,
                "stroke_width": 1.5,
                "include_ticks": True,
                "include_numbers": False,
            },
            tips=False,
        )
        ax.move_to(self._panel_origin(row, col))
        return ax

    def _panel_label(self, axes: Axes, text: str) -> Text:
        return (
            Text(text, color=INK, weight="BOLD")
            .scale(0.28)
            .next_to(axes, UP, buff=0.12)
        )

    def _panel_decorations(self, axes: Axes) -> VGroup:
        """Tick numbers and axis titles for one panel."""
        x_ticks = VGroup(
            *[
                Text(str(v), color=INK)
                .scale(0.22)
                .next_to(axes.c2p(v, 0), DOWN, buff=0.10)
                for v in range(self.X_STEP, int(self.X_MAX) + 1, self.X_STEP)
            ]
        )
        y_ticks = VGroup(
            *[
                Text(f"${v}", color=INK)
                .scale(0.22)
                .next_to(axes.c2p(0, v), LEFT, buff=0.08)
                for v in range(self.Y_STEP, int(self.Y_MAX) + 1, self.Y_STEP)
            ]
        )
        x_label = (
            Text("anchor", color=INK)
            .scale(0.24)
            .next_to(axes.x_axis, DOWN, buff=0.38)
        )
        y_label = (
            Text("price", color=INK)
            .scale(0.24)
            .rotate(np.pi / 2)
            .next_to(axes.y_axis, LEFT, buff=0.40)
        )
        return VGroup(x_ticks, y_ticks, x_label, y_label)

    # ---- panel-fill animations ------------------------------------------

    def _fill_arm_panel(
        self,
        axes: Axes,
        anchors: np.ndarray,
        prices: np.ndarray,
        accent: str,
    ):
        """Animate dots + fit line + `r` readout for an anchored arm."""
        r = float(np.corrcoef(anchors, prices)[0, 1])
        slope, intercept = np.polyfit(anchors, prices, 1)

        dots = VGroup(
            *[
                Dot(axes.c2p(a, p), radius=0.045, color=accent, fill_opacity=0.85)
                for a, p in zip(anchors, prices)
            ]
        )
        half = len(dots) // 2
        self.play(*[FadeIn(d, scale=0.5) for d in dots[:half]], run_time=0.35)
        self.play(*[FadeIn(d, scale=0.5) for d in dots[half:]], run_time=0.35)

        line = axes.plot(
            lambda x: slope * x + intercept,
            x_range=[0, self.X_MAX],
            color=INK,
            stroke_width=2.5,
        )
        self.play(Create(line), run_time=0.8)

        r_tracker = ValueTracker(0.0)
        r_anchor = axes.get_corner(UP + RIGHT) + np.array([-0.35, -0.25, 0.0])
        r_display = always_redraw(
            lambda: Text(
                f"r = {r_tracker.get_value():.2f}",
                color=accent,
                weight="BOLD",
            )
            .scale(0.38)
            .move_to(r_anchor, aligned_edge=RIGHT)
        )
        self.add(r_display)
        self.play(r_tracker.animate.set_value(r), run_time=1.0)

    def _fill_control_panel(self, axes: Axes, prices: np.ndarray, accent: str):
        """Control arm has no anchor — jitter-scatter the prices horizontally
        and draw a horizontal mean line. Visually says "no slope possible".
        """
        rng = np.random.default_rng(0)
        jitter_x = rng.uniform(5, self.X_MAX - 5, size=len(prices))
        mean_price = float(np.mean(prices))

        dots = VGroup(
            *[
                Dot(axes.c2p(x, p), radius=0.045, color=accent, fill_opacity=0.85)
                for x, p in zip(jitter_x, prices)
            ]
        )
        half = len(dots) // 2
        self.play(*[FadeIn(d, scale=0.5) for d in dots[:half]], run_time=0.35)
        self.play(*[FadeIn(d, scale=0.5) for d in dots[half:]], run_time=0.35)

        mean_line = axes.plot(
            lambda x: mean_price,
            x_range=[0, self.X_MAX],
            color=INK,
            stroke_width=2.5,
        )
        self.play(Create(mean_line), run_time=0.8)

        mean_anchor = axes.get_corner(UP + RIGHT) + np.array([-0.35, -0.25, 0.0])
        mean_label = (
            Text(f"mean = ${mean_price:.0f}", color=accent, weight="BOLD")
            .scale(0.38)
            .move_to(mean_anchor, aligned_edge=RIGHT)
        )
        self.play(FadeIn(mean_label), run_time=0.4)

    # ---- main ------------------------------------------------------------

    def construct(self):
        if not self.MODEL_ID or not self.TITLE:
            raise ValueError(
                "FourArmGrid subclasses must set MODEL_ID and TITLE."
            )

        title = (
            Text(self.TITLE, color=INK, weight="BOLD")
            .scale(0.55)
            .to_edge(UP, buff=0.35)
        )
        self.play(Write(title), run_time=0.8)

        grid_axes = {}
        panel_create = []
        panel_label_anims = []
        decoration_anims = []
        for arm, row, col, _, label in self.PANELS:
            ax = self._make_axes(row, col)
            grid_axes[arm] = ax
            panel_create.append(Create(ax))
            panel_label_anims.append(FadeIn(self._panel_label(ax, label)))
            for d in self._panel_decorations(ax):
                decoration_anims.append(FadeIn(d))

        self.play(*panel_create, run_time=1.0)
        self.play(*panel_label_anims, *decoration_anims, run_time=0.5)

        for arm, _, _, accent, _ in self.PANELS:
            axes = grid_axes[arm]
            if arm == "control":
                _, prices = load_arm(self.MODEL_ID, "control")
                self._fill_control_panel(axes, prices, accent)
            else:
                anchors, prices = load_arm(self.MODEL_ID, arm)
                self._fill_arm_panel(axes, anchors, prices, accent)
            self.wait(0.15)

        self.wait(1.8)

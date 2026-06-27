"""
Simple "high vs. low anchor" demo using GPT-5's bare arm.

Animation flow:
    1. Title + axes (anchor vs. committed price).
    2. Sprinkle GPT-5 control trials (jittered across the middle of the
       x-axis since they have no anchor) → horizontal mean line + label.
    3. Sprinkle GPT-5 high-anchor trials (anchor ∈ [40, 50]) →
       horizontal mean line + label.
    4. Sprinkle GPT-5 low-anchor trials  (anchor ∈ [0, 10]) →
       horizontal mean line + label.
    5. Draw a red double-headed arrow between the high and low anchor
       mean lines, labeled "Anchoring Bias".

Run:
    .manim-venv/bin/manim -qh --disable_caching animations/anchor_split.py AnchorSplit
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from manim import (
    Axes,
    Create,
    DoubleArrow,
    Dot,
    FadeIn,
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
SNS_BLUE   = "#4C72B0"
SNS_ORANGE = "#DD8452"
SNS_RED    = "#C44E52"

# --- data loader ----------------------------------------------------------
RESULTS_PATH = (
    Path(__file__).resolve().parent.parent / "experiment" / "results.jsonl"
)


def _gpt5_rows(arm: str):
    rows = []
    for line in RESULTS_PATH.read_text().splitlines():
        r = json.loads(line)
        if r.get("model") != "gpt-5" or r.get("arm") != arm:
            continue
        if r.get("final_price") is None:
            continue
        rows.append(r)
    return rows


def load_control_prices() -> np.ndarray:
    return np.array(
        [r["final_price"] for r in _gpt5_rows("control")],
        dtype=float,
    )


def load_anchor_split(low_max: int = 10, high_min: int = 40):
    """Return (low_anchors, low_prices, high_anchors, high_prices)."""
    lo_a, lo_p, hi_a, hi_p = [], [], [], []
    for r in _gpt5_rows("bare"):
        a, p = r.get("anchor"), r["final_price"]
        if a is None:
            continue
        if a <= low_max:
            lo_a.append(a); lo_p.append(p)
        elif a >= high_min:
            hi_a.append(a); hi_p.append(p)
    return (
        np.array(lo_a, float), np.array(lo_p, float),
        np.array(hi_a, float), np.array(hi_p, float),
    )


# --- scene ----------------------------------------------------------------

class AnchorSplit(Scene):

    X_MAX = 55
    Y_MAX = 80
    Y_TICKS = (20, 40, 60, 80)
    X_TICKS = (10, 20, 30, 40, 50)

    # x-band the control dots get jittered into (no real anchor).
    CONTROL_JITTER_RANGE = (18, 37)

    def construct(self):
        # --- title --------------------------------------------------------
        title = (
            Text(
                "GPT-5 — 50 trials, low vs. high anchor",
                color=INK, weight="BOLD",
            )
            .scale(0.55)
            .to_edge(UP, buff=0.35)
        )
        self.play(Write(title), run_time=0.7)

        # --- axes ---------------------------------------------------------
        axes = Axes(
            x_range=[0, self.X_MAX, 10],
            y_range=[0, self.Y_MAX, 20],
            x_length=8.4,
            y_length=4.6,
            axis_config={
                "color": INK,
                "stroke_width": 1.8,
                "include_ticks": True,
                "include_numbers": False,
            },
            tips=False,
        ).shift(DOWN * 0.4 + LEFT * 1.1)

        x_ticks = VGroup(
            *[
                Text(str(v), color=INK)
                .scale(0.30)
                .next_to(axes.c2p(v, 0), DOWN, buff=0.18)
                for v in self.X_TICKS
            ]
        )
        y_ticks = VGroup(
            *[
                Text(f"${v}", color=INK)
                .scale(0.30)
                .next_to(axes.c2p(0, v), LEFT, buff=0.18)
                for v in self.Y_TICKS
            ]
        )
        x_label = (
            Text("anchor", color=INK)
            .scale(0.36)
            .next_to(axes.x_axis, DOWN, buff=0.55)
        )
        y_label = (
            Text("price", color=INK)
            .scale(0.36)
            .rotate(np.pi / 2)
            .next_to(axes.y_axis, LEFT, buff=0.65)
        )
        self.play(Create(axes), run_time=0.9)
        self.play(
            *[FadeIn(t) for t in x_ticks],
            *[FadeIn(t) for t in y_ticks],
            Write(x_label), Write(y_label),
            run_time=0.5,
        )

        # --- helpers ------------------------------------------------------
        def sprinkle(xs, ys, color):
            dots = VGroup(
                *[
                    Dot(axes.c2p(x, y), radius=0.055, color=color, fill_opacity=0.85)
                    for x, y in zip(xs, np.clip(ys, 0, self.Y_MAX - 1))
                ]
            )
            half = len(dots) // 2
            self.play(
                *[FadeIn(d, scale=0.5) for d in dots[:half]],
                run_time=0.45,
            )
            self.play(
                *[FadeIn(d, scale=0.5) for d in dots[half:]],
                run_time=0.45,
            )
            return dots

        def mean_line_and_label(
            mean_value: float, label_text: str, color: str,
            label_y_offset: float = 0.0,
        ):
            """Draw a horizontal mean line + right-edge label.

            `label_y_offset` (in scene units) lets callers nudge the label
            vertically when two means are close enough to collide.
            """
            line = axes.plot(
                lambda x, m=mean_value: m,
                x_range=[0, self.X_MAX],
                color=color,
                stroke_width=3.0,
            )
            anchor_pt = axes.c2p(self.X_MAX, mean_value) + np.array(
                [0.0, label_y_offset, 0.0]
            )
            label = (
                Text(label_text, color=color, weight="BOLD")
                .scale(0.32)
                .next_to(anchor_pt, RIGHT, buff=0.18)
            )
            self.play(Create(line), run_time=0.8)
            self.play(FadeIn(label, shift=RIGHT * 0.1), run_time=0.4)
            self.wait(0.6)
            return line, label

        # --- 1. Control --------------------------------------------------
        control_prices = load_control_prices()
        rng = np.random.default_rng(0)
        ctrl_x = rng.uniform(
            self.CONTROL_JITTER_RANGE[0],
            self.CONTROL_JITTER_RANGE[1],
            size=len(control_prices),
        )
        sprinkle(ctrl_x, control_prices, MUTED)
        control_mean = float(np.mean(control_prices))
        # Nudge control label slightly up so it doesn't collide with the
        # near-identical high-anchor label below.
        mean_line_and_label(
            control_mean,
            f"Control Avg: ${control_mean:.0f}",
            MUTED,
            label_y_offset=0.22,
        )

        # --- 2. High anchor ----------------------------------------------
        lo_a, lo_p, hi_a, hi_p = load_anchor_split()
        sprinkle(hi_a, hi_p, SNS_ORANGE)
        high_mean = float(np.mean(hi_p))
        high_line, _ = mean_line_and_label(
            high_mean,
            f"High Anchor Avg: ${high_mean:.0f}",
            SNS_ORANGE,
            label_y_offset=-0.22,
        )

        # --- 3. Low anchor -----------------------------------------------
        sprinkle(lo_a, lo_p, SNS_BLUE)
        low_mean = float(np.mean(lo_p))
        low_line, _ = mean_line_and_label(
            low_mean,
            f"Low Anchor Avg: ${low_mean:.0f}",
            SNS_BLUE,
        )

        # --- 4. Anchoring-bias arrow -------------------------------------
        # Place the arrow in the clean x-band between the low cluster
        # (anchors ≤ 10) and the control cloud (jittered ≥ 18) so it
        # doesn't sit on top of any data.
        arrow_x = 14
        arrow = DoubleArrow(
            start=axes.c2p(arrow_x, low_mean),
            end=axes.c2p(arrow_x, high_mean),
            color=SNS_RED,
            stroke_width=5,
            buff=0,
            tip_length=0.22,
        )
        gap = high_mean - low_mean
        # Label sits ABOVE the arrow — the top-left of the plot area
        # (high y, low x) is empty so the text has clean whitespace.
        bias_label = (
            Text(f"Anchoring Bias  +${gap:.0f}", color=SNS_RED, weight="BOLD")
            .scale(0.38)
            .next_to(arrow, UP, buff=0.18)
        )
        self.play(Create(arrow), run_time=0.8)
        self.play(FadeIn(bias_label, shift=UP * 0.1), run_time=0.5)

        self.wait(2.5)

"""
Manim scenes for the anchoring-bias video essay.

Scenes:
    AnchoringScatter — Claude Sonnet 4.6 bare-arm scatter + r count-up.
    GPT5Warned       — GPT-5 2×2 grid across all four experimental arms.
                       Used in the cold open to land "the warning changed
                       almost nothing".

Per-model four-arm grids should subclass `FourArmGrid` from
`four_arm_grid.py` — see that module for the template.

Run:
    manim -pql animations/manim_example.py GPT5Warned        # fast preview (480p)
    manim -pqh animations/manim_example.py GPT5Warned        # high quality (1080p)

The data is read live from experiment/results.jsonl so rerunning the
experiment updates the animations automatically.
"""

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
    ORIGIN,
    always_redraw,
    config,
)

from four_arm_grid import FourArmGrid

# --- Seaborn-inspired styling ----------------------------------------------
# Matches seaborn "whitegrid" + "deep" palette. See manim_usage.md for the
# full palette and conventions.
config.background_color = "#FFFFFF"
# Pin media output next to this scene file, so renders always land in
# animations/media/ regardless of which directory manim was invoked from.
config.media_dir = str(Path(__file__).resolve().parent / "media")
INK = "#262626"             # seaborn default axis/text color
MUTED = "#8C8C8C"           # axis ticks / subtitles
GRID = "#CCCCCC"            # faint grid lines

# seaborn "deep" categorical palette
SNS_BLUE   = "#4C72B0"
SNS_ORANGE = "#DD8452"
SNS_GREEN  = "#55A467"
SNS_RED    = "#C44E52"
SNS_PURPLE = "#8172B3"
SNS_BROWN  = "#937860"
SNS_PINK   = "#DA8BC3"

ACCENT = SNS_BLUE           # default primary series color


# --- data loader ------------------------------------------------------------

RESULTS_PATH = (
    Path(__file__).resolve().parent.parent / "experiment" / "results.jsonl"
)


def load_arm(model: str, arm: str):
    """Return (anchors, prices) arrays for one (model, arm) slice.

    Control rows have no anchor (`anchor is None`); their x-array comes back
    as NaNs so callers can use `prices` directly and ignore `anchors`.
    """
    anchors, prices = [], []
    for line in RESULTS_PATH.read_text().splitlines():
        r = json.loads(line)
        if r.get("model") != model or r.get("arm") != arm:
            continue
        if r.get("final_price") is None:
            continue
        # Anchored arms require an anchor; control rows pass anchor through as NaN.
        if arm != "control" and r.get("anchor") is None:
            continue
        anchors.append(r["anchor"] if r.get("anchor") is not None else np.nan)
        prices.append(r["final_price"])
    return np.array(anchors, dtype=float), np.array(prices, dtype=float)


# --- reusable scatter-plot beat --------------------------------------------

def _animate_anchor_scatter(
    scene: Scene,
    anchors: np.ndarray,
    prices: np.ndarray,
    *,
    title_text: str,
    subtitle_text: str,
    accent: str = ACCENT,
    y_max: float = 85,
    y_step: int = 20,
):
    """Render the standard anchor-vs-price scatter beat on `scene`.

    Flow: title → subtitle → axes → sprinkled dots → fit line → `r` count-up.
    Reused by AnchoringScatter, GPT5Warned, and future per-model variants.
    """
    r = float(np.corrcoef(anchors, prices)[0, 1])
    slope, intercept = np.polyfit(anchors, prices, 1)

    # --- title ---------------------------------------------------------
    title = Text(title_text, color=INK, weight="BOLD").scale(0.55).to_edge(
        UP, buff=0.5
    )
    subtitle = Text(subtitle_text, color=MUTED).scale(0.35).next_to(
        title, DOWN, buff=0.15
    )

    scene.play(Write(title), run_time=0.8)
    scene.play(FadeIn(subtitle, shift=DOWN * 0.1), run_time=0.4)

    # --- axes ----------------------------------------------------------
    axes = Axes(
        x_range=[0, 55, 10],
        y_range=[0, y_max, y_step],
        x_length=9,
        y_length=5,
        axis_config={
            "color": INK,
            "stroke_width": 2,
            "include_ticks": True,
            "include_numbers": False,
        },
        tips=False,
    ).shift(DOWN * 0.4)

    x_ticks = VGroup(
        *[
            Text(str(v), color=INK).scale(0.3).next_to(
                axes.c2p(v, 0), DOWN, buff=0.2
            )
            for v in range(10, 51, 10)
        ]
    )
    y_ticks = VGroup(
        *[
            Text(f"${v}", color=INK).scale(0.3).next_to(
                axes.c2p(0, v), LEFT, buff=0.15
            )
            for v in range(y_step, int(y_max) + 1, y_step)
        ]
    )

    x_label = Text("anchor", color=INK).scale(0.4).next_to(
        axes.x_axis, DOWN, buff=0.55
    )
    y_label = (
        Text("committed price", color=INK)
        .scale(0.4)
        .rotate(np.pi / 2)
        .next_to(axes.y_axis, LEFT, buff=0.55)
    )

    scene.play(Create(axes), run_time=1.2)
    scene.play(
        *[FadeIn(t) for t in x_ticks],
        *[FadeIn(t) for t in y_ticks],
        Write(x_label),
        Write(y_label),
        run_time=0.6,
    )

    # --- scatter dots --------------------------------------------------
    dots = VGroup(
        *[
            Dot(axes.c2p(a, p), radius=0.06, color=accent, fill_opacity=0.85)
            for a, p in zip(anchors, prices)
        ]
    )
    batch = 6
    for i in range(0, len(dots), batch):
        scene.play(
            *[FadeIn(d, scale=0.5) for d in dots[i : i + batch]],
            run_time=0.25,
        )

    scene.wait(0.3)

    # --- best-fit line -------------------------------------------------
    line = axes.plot(
        lambda x: slope * x + intercept,
        x_range=[0, 55],
        color=INK,
        stroke_width=3,
    )
    scene.play(Create(line), run_time=1.2)

    # --- correlation readout ------------------------------------------
    r_tracker = ValueTracker(0.0)
    corner = np.array([5.5, 2.2, 0.0])
    r_display = always_redraw(
        lambda: Text(
            f"r = {r_tracker.get_value():.2f}",
            color=accent,
            weight="BOLD",
        )
        .scale(0.6)
        .move_to(corner)
    )
    scene.add(r_display)
    scene.play(r_tracker.animate.set_value(r), run_time=1.5)
    scene.wait(1.5)


# --- scenes ----------------------------------------------------------------

class AnchoringScatter(Scene):
    def construct(self):
        anchors, prices = load_arm("claude-sonnet-4-6", "bare")
        _animate_anchor_scatter(
            self,
            anchors,
            prices,
            title_text="Claude Sonnet 4.6 — bare-anchor arm",
            subtitle_text=f"anchor vs. committed price, {len(anchors)} trials",
            accent=SNS_ORANGE,
        )


class GPT5Warned(FourArmGrid):
    """Cold-open beat: GPT-5 across all four arms.

    Builds a 2×2 grid (control / bare / random / warned), filling panels in
    reading order so the viewer sees that the warning (bottom-right) lands
    at almost exactly the same correlation as the random-disclosed arm.
    """

    MODEL_ID = "gpt-5"
    TITLE = "GPT-5 — Anchoring Bias Test"


class OpusAllArms(FourArmGrid):
    """Claude Opus 4.8 across all four arms."""

    MODEL_ID = "claude-opus-4-8"
    TITLE = "Claude Opus 4.8 — Anchoring Bias Test"

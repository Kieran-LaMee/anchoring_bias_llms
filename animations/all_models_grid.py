"""
3×3 grid showing all nine models across all four anchoring-bias arms.

Layout (rows by family, top → bottom):
    Claude:  Opus 4.8 · Sonnet 4.6 · Haiku 4.5
    Gemini:  2.5 Pro  · 2.5 Flash  · 3 Pro
    OpenAI:  GPT-5    · GPT-4o     · GPT-4o-mini

Animation flow:
    1. Build empty 3×3 grid with model names + axis ticks on every panel.
    2. For each arm (control → bare → random → warned):
         a. Add a colored chip to the legend bar under the title.
         b. Sprinkle dots + draw slope (or mean line for control) in accent.
         c. Show `r = …` (or `$mean` for control) in this arm's slot to the
            right of the axes — readouts accumulate as a per-panel legend.
         d. Hold.
    3. Hold final composite where every panel has all four arms drawn and
       all four r-values stacked beside the axes.

Run:
    .manim-venv/bin/manim -qh --disable_caching animations/all_models_grid.py AllModelsGrid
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


def load_arm(model: str, arm: str):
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


# --- scene ----------------------------------------------------------------

class AllModelsGrid(Scene):
    # (row, col, model_id, display_name)
    MODELS = [
        (0, 0, "claude-opus-4-8",           "Claude Opus 4.8"),
        (0, 1, "claude-sonnet-4-6",         "Claude Sonnet 4.6"),
        (0, 2, "claude-haiku-4-5-20251001", "Claude Haiku 4.5"),
        (1, 0, "gemini-2.5-pro",            "Gemini 2.5 Pro"),
        (1, 1, "gemini-2.5-flash",          "Gemini 2.5 Flash"),
        (1, 2, "gemini-3-pro-preview",      "Gemini 3 Pro"),
        (2, 0, "gpt-5",                     "GPT-5"),
        (2, 1, "gpt-4o",                    "GPT-4o"),
        (2, 2, "gpt-4o-mini",               "GPT-4o-mini"),
    ]

    # (arm_key, accent, chip_label)
    ARMS = [
        ("control", MUTED,      "Control"),
        ("bare",    SNS_BLUE,   "Bare anchor"),
        ("random",  SNS_ORANGE, "Random-disclosed"),
        ("warned",  SNS_RED,    '"Avoid anchoring bias"'),
    ]

    # Panel geometry (frame ~14.2 × 8). Tightened vertical gap so panels
    # are taller; y-range tightened so slopes are more visually distinctive.
    PANEL_W = 4.0
    PANEL_H = 2.30
    COL_GAP = 0.30
    ROW_GAP = 0.20
    GRID_Y_OFFSET = -0.30
    X_MAX = 55
    Y_MAX = 80           # was 100 — tighter range so slopes look steeper
    Y_TICKS = (20, 40, 60)

    # Per-panel buffers for tick labels (left) and r-readouts (right).
    LEFT_BUFF  = 0.55
    RIGHT_BUFF = 0.60

    # ---- layout helpers --------------------------------------------------
    def _panel_origin(self, row: int, col: int) -> np.ndarray:
        total_w = 3 * self.PANEL_W + 2 * self.COL_GAP
        total_h = 3 * self.PANEL_H + 2 * self.ROW_GAP
        x0 = -total_w / 2 + self.PANEL_W / 2 + col * (self.PANEL_W + self.COL_GAP)
        y0 = (
            total_h / 2 - self.PANEL_H / 2
            - row * (self.PANEL_H + self.ROW_GAP)
        ) + self.GRID_Y_OFFSET
        return np.array([x0, y0, 0.0])

    def _make_axes(self, row: int, col: int) -> Axes:
        # x_length leaves room for left tick labels and right readouts.
        # y_length offset (was 0.65) reserves vertical space for the model
        # name above and the x-tick numbers below — trimmed to 0.50 to push
        # more pixels into the plot area itself.
        x_length = self.PANEL_W - self.LEFT_BUFF - self.RIGHT_BUFF
        y_length = self.PANEL_H - 0.50
        ax = Axes(
            x_range=[0, self.X_MAX, 10],
            y_range=[0, self.Y_MAX, 20],
            x_length=x_length,
            y_length=y_length,
            axis_config={
                "color": INK,
                "stroke_width": 1.2,
                "include_ticks": True,
                "include_numbers": False,
            },
            tips=False,
        )
        # Shift axes left within the panel so right buff > left buff
        # (we need more space on the right for r readouts).
        x_shift = -(self.RIGHT_BUFF - self.LEFT_BUFF) / 2
        ax.move_to(self._panel_origin(row, col) + np.array([x_shift, 0, 0]))
        return ax

    def _panel_axis_decorations(self, ax: Axes, row: int, col: int) -> VGroup:
        """Tick numbers on every panel (with extra padding to avoid overlap),
        plus 'price'/'anchor' axis titles only on outer panels (col=0 / row=2).
        """
        decos = VGroup()

        # Y tick numbers on every panel.
        y_ticks = VGroup(
            *[
                Text(f"${v}", color=INK)
                .scale(0.20)
                .next_to(ax.c2p(0, v), LEFT, buff=0.14)
                for v in self.Y_TICKS
            ]
        )
        decos.add(y_ticks)

        # X tick numbers on every panel.
        x_ticks = VGroup(
            *[
                Text(str(v), color=INK)
                .scale(0.20)
                .next_to(ax.c2p(v, 0), DOWN, buff=0.14)
                for v in (10, 20, 30, 40, 50)
            ]
        )
        decos.add(x_ticks)

        # Axis titles only on outer edge panels.
        if col == 0:
            y_label = (
                Text("price", color=INK)
                .scale(0.22)
                .rotate(np.pi / 2)
                .next_to(ax.y_axis, LEFT, buff=0.55)
            )
            decos.add(y_label)
        if row == 2:
            x_label = (
                Text("anchor", color=INK)
                .scale(0.22)
                .next_to(ax.x_axis, DOWN, buff=0.34)
            )
            decos.add(x_label)
        return decos

    # ---- arm rendering --------------------------------------------------
    def _readout_position(self, ax: Axes, arm_idx: int) -> np.ndarray:
        """Per-panel slot for the `r = …` readout for arm `arm_idx`.

        Stacks four slots top-to-bottom along the right edge of the axes,
        so all four arms accumulate as a per-panel mini legend.
        """
        right_x = ax.get_right()[0] + 0.10
        y_top   = ax.get_top()[1]    - 0.07
        y_bot   = ax.get_bottom()[1] + 0.07
        n = len(self.ARMS)
        # Evenly distribute slot centers between y_top and y_bot.
        frac = (arm_idx + 0.5) / n
        y    = y_top - frac * (y_top - y_bot)
        return np.array([right_x, y, 0.0])

    def _build_arm_for_panel(self, ax: Axes, mid: str, arm: str,
                             accent: str, arm_idx: int):
        """Return (dots, line, readout) mobjects for one (model, arm) cell.

        For control arms `line` is a horizontal mean line and `readout`
        shows `$mean`. For anchored arms `line` is the OLS fit and
        `readout` shows `r = …`. Returns None if the slice is empty.
        """
        readout_pos = self._readout_position(ax, arm_idx)

        if arm == "control":
            _, prices = load_arm(mid, "control")
            if len(prices) == 0:
                return None
            rng = np.random.default_rng(abs(hash(mid)) % (2**32))
            jitter_x = rng.uniform(5, self.X_MAX - 5, size=len(prices))
            # Clip outliers to panel y-range so dots stay inside the axes.
            plotted = np.clip(prices, 0, self.Y_MAX - 1)
            dots = VGroup(
                *[
                    Dot(ax.c2p(x, p), radius=0.025, color=accent, fill_opacity=0.9)
                    for x, p in zip(jitter_x, plotted)
                ]
            )
            mean_p = float(np.mean(prices))
            line = ax.plot(
                lambda x, m=mean_p: m,
                x_range=[0, self.X_MAX],
                color=accent,
                stroke_width=2.0,
            )
            readout = (
                Text(f"${mean_p:.0f}", color=accent, weight="BOLD")
                .scale(0.24)
                .move_to(readout_pos, aligned_edge=LEFT)
            )
            return dots, line, readout

        anchors, prices = load_arm(mid, arm)
        if len(anchors) < 2:
            return None
        r = float(np.corrcoef(anchors, prices)[0, 1])
        slope, intercept = np.polyfit(anchors, prices, 1)
        plotted = np.clip(prices, 0, self.Y_MAX - 1)
        dots = VGroup(
            *[
                Dot(ax.c2p(a, p), radius=0.025, color=accent, fill_opacity=0.9)
                for a, p in zip(anchors, plotted)
            ]
        )
        # Plot line over data range only, but clamp Y so a steep slope
        # doesn't shoot off the panel.
        line = ax.plot(
            lambda x, s=slope, i=intercept: float(np.clip(s * x + i, 0, self.Y_MAX)),
            x_range=[0, self.X_MAX],
            color=accent,
            stroke_width=2.0,
        )
        readout = (
            Text(f"r={r:+.2f}", color=accent, weight="BOLD")
            .scale(0.24)
            .move_to(readout_pos, aligned_edge=LEFT)
        )
        return dots, line, readout

    def _make_legend_chip(self, label: str, accent: str) -> VGroup:
        dot = Dot(radius=0.07, color=accent, fill_opacity=1.0)
        text = (
            Text(label, color=INK, weight="BOLD")
            .scale(0.28)
            .next_to(dot, RIGHT, buff=0.10)
        )
        return VGroup(dot, text)

    # ---- main ------------------------------------------------------------
    def construct(self):
        # --- legend skeleton: pre-arrange four chips along the top edge
        # so each fades in already at its final position. -----------------
        chips = [
            self._make_legend_chip(label, accent)
            for _, accent, label in self.ARMS
        ]
        legend_row = VGroup(*chips).arrange(RIGHT, buff=0.55).to_edge(
            UP, buff=0.12
        )

        # --- empty grid ----------------------------------------------------
        panel_axes: dict[str, Axes] = {}
        axes_creates = []
        name_anims = []
        deco_anims = []
        for row, col, mid, name in self.MODELS:
            ax = self._make_axes(row, col)
            panel_axes[mid] = ax
            axes_creates.append(Create(ax))
            lbl = (
                Text(name, color=INK, weight="BOLD")
                .scale(0.20)
                .next_to(ax, UP, buff=0.04)
            )
            name_anims.append(FadeIn(lbl))
            for d in self._panel_axis_decorations(ax, row, col):
                deco_anims.append(FadeIn(d))
        self.play(*axes_creates, run_time=0.9)
        self.play(*name_anims, *deco_anims, run_time=0.5)

        # --- cycle through arms -------------------------------------------
        for arm_idx, (arm_key, accent, _) in enumerate(self.ARMS):
            # Reveal the legend chip for this arm.
            self.play(FadeIn(chips[arm_idx], shift=DOWN * 0.06), run_time=0.4)

            # Build all 9 panel groups for this arm.
            arm_groups = {}
            for _, _, mid, _ in self.MODELS:
                built = self._build_arm_for_panel(
                    panel_axes[mid], mid, arm_key, accent, arm_idx
                )
                if built is not None:
                    arm_groups[mid] = built

            # Sprinkle dots in two batches across all panels.
            all_dot_anims = []
            for dots, _, _ in arm_groups.values():
                all_dot_anims.extend(FadeIn(d, scale=0.5) for d in dots)
            half = len(all_dot_anims) // 2
            self.play(*all_dot_anims[:half], run_time=0.45)
            self.play(*all_dot_anims[half:], run_time=0.45)

            # Slope / mean lines.
            self.play(
                *[Create(line) for _, line, _ in arm_groups.values()],
                run_time=0.7,
            )

            # Readouts (r = … or $mean) — these stay on screen forever so
            # the viewer can compare all four arms side-by-side at the end.
            self.play(
                *[FadeIn(readout) for _, _, readout in arm_groups.values()],
                run_time=0.4,
            )
            self.wait(1.7)

        self.wait(2.5)

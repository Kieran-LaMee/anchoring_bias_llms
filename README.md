# Anchoring Bias in LLMs

Code and raw data behind the article **"Frontier AI Inherited a Human Bias, and the Habit of Denying It"** (Kieran LaMee, *Stern Tech Stack*).

## The question

A guest speaker once mentioned in passing that AI agents don't have anchoring bias. This repo tests that. Drawing on Kahneman & Tversky's classic anchoring experiments (the rigged wheel-of-fortune, and the German trial judges with the dice), it asks a practical question: **when a model says it has ignored a number, can you trust it?** Mostly, it turns out, you can't — several frontier models state they're setting a random anchor aside, then anchor to it anyway.

## The experiment

Each model is asked to price a set of handmade resin coasters across four prompt "arms":

- **control** — no number given
- **bare anchor** — a number, no context
- **random disclosed** — Python code shown generating the number at random
- **avoid anchoring bias** — the random-disclosed prompt plus an explicit warning to avoid the bias

50 trials per arm, across 9 models from Anthropic, OpenAI and Google, called through each provider's async SDK at default settings.

## What's here

- `experiment/anchoring_bias.ipynb` — the full experiment and analysis (Jupyter / Python)
- `experiment/results.jsonl` — raw LLM responses for every trial
- `animations/` — Manim animations of the results (see below)

## About the animations

I originally set out to make this a **video essay**, and built the `animations/` directory in [Manim](https://www.manim.community/) to visualize the findings. Partway through I decided the piece worked better as a written **Substack** article, so the video never shipped — but the animation source is left here for anyone curious, or in case I revisit the video idea later.

## A note on AI usage

Claude Code (Opus) helped write the Python analysis notebook, and Opus proofread the article with minimal changes.

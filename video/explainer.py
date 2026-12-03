"""The Day 1 explainer video, rendered with Manim Community from the voice manifest.

Audio first: build/audio/manifest.json (from tts.py) gives each line's start and duration,
and every animation below is timed to fit inside its line, so picture and voice cannot drift.
Charts are the real result figures or are drawn from results/*.csv; nothing is generated art.

Render (video_tools env):
  manim -qh --fps 30 video/explainer.py Explainer      # 1080p
  python video/assemble.py                             # + voice track -> build/explainer.mp4
"""
import json
from pathlib import Path

from manim import (DOWN, UP, Create, FadeIn, FadeOut, ImageMobject, Rectangle, Scene, Text, config)

HERE = Path(__file__).parent
RESULTS = HERE.parent / "results"
MAN = json.loads((HERE / "build" / "audio" / "manifest.json").read_text())

BG, INK, INK2 = "#fdf6ec", "#2b2b2b", "#6b6b6b"
FONT = "Liberation Sans"
config.background_color = BG

# scene -> what fills the stage (above the caption band)
STILLS = {"routes": "nyc_routes.png", "hero": "nyc_hero.png", "rider": "nyc_rider.png",
          "rivals": "scaling_accuracy.png"}
CARDS = {"crate": "A crate labelled TabPFN-4", "question": "Which rows should you put in the context?",
         "tickets": "Route-balanced sampling (toy example)", "airport": "Airport trips: 30k vs all 424k",
         "outro": "github.com/tmacleod/tabpfn_advent_day1"}
CAPTION_Y = -3.25
STAGE_W, STAGE_H = 13.0, 5.6


def caption(ln: dict) -> Text:
    who = {"juniper": "Juniper", "cabby": "Cabby", "santa": "Santa"}[ln["who"]]
    t = Text(f"{who}: {ln['text']}", font=FONT, color=INK, font_size=26, line_spacing=0.8)
    if t.width > 13.2:  # wrap long lines onto two rows
        words = t.text.split(" ")
        cut = len(words) // 2
        t = Text(" ".join(words[:cut]) + "\n" + " ".join(words[cut:]), font=FONT, color=INK,
                 font_size=26, line_spacing=0.8)
    return t.move_to([0, CAPTION_Y, 0])


def stage(scene_name: str):
    if scene_name in STILLS:
        im = ImageMobject(str(RESULTS / STILLS[scene_name]))
        im.scale(min(STAGE_W / im.width, STAGE_H / im.height))
        return im.move_to([0, 0.55, 0])
    return Text(CARDS[scene_name], font=FONT, color=INK, font_size=48).move_to([0, 0.55, 0])


class Explainer(Scene):
    def construct(self):
        band = Rectangle(width=14.2, height=1.35, fill_color="#ffffff", fill_opacity=0.9,
                         stroke_width=0).move_to([0, CAPTION_Y, 0])
        self.add(band)
        cur_stage, cur_cap, cur_scene = None, None, None
        for ln in MAN:
            budget = ln["duration"]
            anims = []
            if ln["scene"] != cur_scene:
                new = stage(ln["scene"])
                anims += [FadeIn(new)] + ([FadeOut(cur_stage)] if cur_stage is not None else [])
                cur_stage, cur_scene = new, ln["scene"]
            cap = caption(ln)
            anims += [FadeIn(cap)] + ([FadeOut(cur_cap)] if cur_cap is not None else [])
            self.play(*anims, run_time=0.3)
            self.wait(budget - 0.3)
            cur_cap = cap
        self.play(FadeOut(cur_cap), run_time=0.3)
        self.wait(0.7)

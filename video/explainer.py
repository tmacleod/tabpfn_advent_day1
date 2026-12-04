"""The Day 1 explainer video, rendered with Manim Community from the voice manifest.

Audio first: build/audio/manifest.json (tts.py) gives each line's duration, and every line's
animations fit inside it, so picture and voice cannot drift. Charts are the real result
figures in results/; every other number on screen comes from build/numbers.json
(screen_numbers.py). The cast (Juniper the elf, Cabby the taxi, Santa) is plain vector art.

Render (video_tools env):
  manim -qh --fps 30 --media_dir video/media video/explainer.py Explainer
  python video/assemble.py
"""
import json
import re
from pathlib import Path

import manimpango
import numpy as np
from manim import (BOLD, DOWN, LEFT, ORIGIN, PI, RIGHT, UP, WHITE, Arc, Circle, Dot, Ellipse, FadeIn, FadeOut, GrowFromCenter, Group, ImageMobject, Mobject,
                   Indicate, LaggedStart, Line, Polygon, Rectangle, RoundedRectangle, Scene, Square, Text,
                   ValueTracker, VGroup, Wiggle, always_redraw, config, there_and_back)

HERE = Path(__file__).parent
RESULTS = HERE.parent / "results"
MAN = json.loads((HERE / "build" / "audio" / "manifest.json").read_text())
NUM = json.loads((HERE / "build" / "numbers.json").read_text())
FONT_FILE = Path.home() / "projects" / "tabpfn_advent" / "video_tools" / "fonts" / "Fredoka.ttf"
manimpango.register_font(str(FONT_FILE))
FONT = "Fredoka"

BG, INK, INK2 = "#fdf6ec", "#2b2b2b", "#6b6b6b"
SKIN, GREEN, RED, YEL, BLUE, ORANGE = "#f6d2b8", "#2e9e5b", "#d64545", "#f7c531", "#257de0", "#f47230"
config.background_color = BG
CAP_Y, CAP_TOP = -3.37, -2.72  # caption band centre and top edge
PANEL_X = (0.180, 0.512, 0.844)  # scaling_accuracy.png: centres of its 3 panels' x-axis labels, as width fractions
TAIL_S = 3.5  # credits card after the last line (assemble.py pads the voice to match)


def txt(s, size=30, color=INK, bold=False, **kw):
    return Text(s, font=FONT, font_size=size, color=color, weight=BOLD if bold else "NORMAL", **kw)


def fill(m, color, stroke=INK, sw=3, opacity=1.0):
    return m.set_fill(color, opacity=opacity).set_stroke(stroke, width=sw)


# ----------------------------------------------------------------------------- the cast
def eye(r=0.075):
    e = Dot(radius=r, color=INK)
    return VGroup(e, Dot(radius=r * 0.35, color=WHITE).move_to(e.get_center() + [r * 0.35, r * 0.35, 0]))


def juniper(head_only=False):
    face = fill(Circle(0.55), SKIN)
    ear = fill(Polygon([-0.5, 0.12, 0], [-0.98, 0.38, 0], [-0.52, -0.16, 0]), SKIN)
    ears = VGroup(ear, ear.copy().flip(UP, about_point=ORIGIN))
    hat = fill(Polygon([-0.62, 0.28, 0], [0.62, 0.28, 0], [0.4, 1.0, 0], [0.95, 1.38, 0], [0.05, 1.05, 0]), GREEN)
    brim = fill(RoundedRectangle(corner_radius=0.1, width=1.38, height=0.25), RED).move_to([0, 0.3, 0])
    pom = fill(Circle(0.13), WHITE).move_to([0.95, 1.38, 0])
    eyes = VGroup(eye().move_to([-0.2, 0.0, 0]), eye().move_to([0.2, 0.0, 0]))
    cheeks = VGroup(*[Circle(0.09).set_fill("#f29a9a", 0.75).set_stroke(width=0).move_to([x, -0.17, 0])
                      for x in (-0.34, 0.34)])
    mouth = Arc(radius=0.16, start_angle=-PI + 0.55, angle=PI - 1.1, arc_center=[0, -0.1, 0]).set_stroke(INK, 4)
    parts = [ears, face, hat, brim, pom, eyes, cheeks, mouth]
    if not head_only:
        body = fill(Polygon([-0.42, -0.5, 0], [0.42, -0.5, 0], [0.64, -1.5, 0], [-0.64, -1.5, 0]), GREEN)
        belt = fill(Rectangle(width=1.14, height=0.15), INK, sw=0).move_to([0, -1.05, 0])
        buckle = Square(0.17).set_stroke(YEL, 3).move_to([0, -1.05, 0])
        parts = [ears, body, belt, buckle] + parts[1:]
    g = VGroup(*parts)
    g.eyes = eyes
    return g


def cabby():
    cabin = fill(RoundedRectangle(corner_radius=0.28, width=1.5, height=0.82), YEL).move_to([0, 0.62, 0])
    shield = fill(RoundedRectangle(corner_radius=0.15, width=1.2, height=0.5), "#d9eef9").move_to([0, 0.65, 0])
    whites = VGroup(*[fill(Ellipse(width=0.3, height=0.36), WHITE, sw=2).move_to([x, 0.65, 0]) for x in (-0.24, 0.24)])
    pupils = VGroup(*[eye(0.07).move_to([x + 0.03, 0.62, 0]) for x in (-0.24, 0.24)])
    sign = fill(RoundedRectangle(corner_radius=0.06, width=0.72, height=0.25), WHITE).move_to([0, 1.15, 0])
    label = txt("TAXI", 15, bold=True).move_to(sign)
    body = fill(RoundedRectangle(corner_radius=0.32, width=2.6, height=0.95), YEL)
    checks = VGroup(*[Square(0.13).set_fill(INK if (i + j) % 2 else WHITE, 1).set_stroke(width=0)
                      .move_to([-1.04 + 0.13 * i, 0.26 - 0.13 * j, 0]) for i in range(17) for j in range(2)])
    lights = VGroup(*[fill(Circle(0.12), "#fff4c2", sw=2).move_to([x, -0.12, 0]) for x in (-1.05, 1.05)])
    smile = Arc(radius=0.22, start_angle=-PI + 0.6, angle=PI - 1.2, arc_center=[0, -0.1, 0]).set_stroke(INK, 5)
    wheels = VGroup(*[VGroup(fill(Circle(0.3), INK), fill(Circle(0.12), "#bbbbbb", sw=0)).move_to([x, -0.5, 0])
                      for x in (-0.8, 0.8)])
    g = VGroup(cabin, shield, whites, pupils, sign, label, body, checks, lights, smile, wheels)
    g.eyes = pupils
    return g


def santa_head():
    face = fill(Circle(0.5), SKIN)
    beard = fill(Ellipse(width=1.05, height=0.75), WHITE).move_to([0, -0.35, 0])
    hat = fill(Polygon([-0.55, 0.3, 0], [0.55, 0.3, 0], [0.75, 1.15, 0]), RED)
    brim = fill(RoundedRectangle(corner_radius=0.12, width=1.25, height=0.26), WHITE).move_to([0, 0.32, 0])
    pom = fill(Circle(0.13), WHITE).move_to([0.75, 1.15, 0])
    eyes = VGroup(eye().move_to([-0.18, 0.05, 0]), eye().move_to([0.18, 0.05, 0]))
    nose = fill(Circle(0.09), "#e88", sw=2).move_to([0, -0.08, 0])
    g = VGroup(face, beard, hat, brim, pom, eyes, nose)
    g.eyes = eyes
    return g


def santa_hat():
    return VGroup(fill(Polygon([-0.42, 0, 0], [0.42, 0, 0], [0.6, 0.62, 0]), RED),
                  fill(RoundedRectangle(corner_radius=0.09, width=0.98, height=0.2), WHITE),
                  fill(Circle(0.1), WHITE).move_to([0.6, 0.62, 0]))


class Blink:
    """Updater: every ~3.3 s the eyes squash shut for a few frames. Heights are set absolutely
    (not relative to the last frame), because fade animations reset the eyes behind its back."""

    def __init__(self, period=3.3, phase=0.0):
        self.t, self.period, self.h = phase, period, None

    def __call__(self, eyes, dt):
        if self.h is None:
            self.h = [e.height for e in eyes]
        self.t += dt
        k = 0.12 if (self.t % self.period) < 0.12 else 1.0
        for e, h in zip(eyes, self.h):
            if abs(e.height - h * k) > 1e-3:
                e.stretch_to_fit_height(h * k)


class Bob:
    """Updater: the speaker's avatar bobs while talking."""

    def __init__(self):
        self.t, self.off = 0.0, 0.0

    def __call__(self, m, dt):
        self.t += dt
        new = 0.07 * abs(np.sin(self.t * 7.5))
        m.shift(UP * (new - self.off))
        self.off = new

    def undo(self, m):
        m.shift(DOWN * self.off)
        self.off = 0.0


# ----------------------------------------------------------------------------- props
def crate():
    box = fill(Square(2.3), "#c8925a", stroke="#7a4b22", sw=5)
    planks = VGroup(*[Line([-1.15, y, 0], [1.15, y, 0]).set_stroke("#7a4b22", 3) for y in (-0.38, 0.38)])
    brace = Line([-1.15, -1.15, 0], [1.15, 1.15, 0]).set_stroke("#a36f3d", 9)
    plate = fill(RoundedRectangle(corner_radius=0.12, width=2.0, height=0.62), "#f3e2c7", stroke="#7a4b22")
    label = txt("TabPFN-4", 40, "#5a3a1a", bold=True)
    label.scale_to_fit_width(plate.width - 0.3).move_to(plate)
    return VGroup(box, brace, planks, plate, label)


def sticker(lines, color="#ffe066", w=2.4, h=1.0, size=26, angle=0.14):
    card = fill(RoundedRectangle(corner_radius=0.15, width=w, height=h), color)
    return VGroup(card, txt(lines, size, bold=True, line_spacing=0.9).move_to(card)).rotate(angle)


def badge(s, color, size=28, pad=0.35):
    t = txt(s, size, WHITE, bold=True)
    box = fill(RoundedRectangle(corner_radius=0.18, width=t.width + 2 * pad, height=t.height + 0.4), color, sw=0)
    return VGroup(box, t.move_to(box))


def chart(name, max_w=13.4, max_h=4.6, y=1.25):
    im = ImageMobject(str(RESULTS / name))
    im.scale(min(max_w / im.width, max_h / im.height))
    frame = fill(RoundedRectangle(corner_radius=0.2, width=im.width + 0.3, height=im.height + 0.3), WHITE, sw=2,
                 stroke="#e6dccb")
    return Group(frame, im).move_to([0, y, 0])


def wrap(s, size, max_w):
    out, cur = [], ""
    for w in s.split(" "):
        test = (cur + " " + w).strip()
        if txt(test, size).width > max_w and cur:
            out.append(cur)
            cur = w
        else:
            cur = test
    return out + [cur]


# ----------------------------------------------------------------------------- the video
class Explainer(Scene):
    def construct(self):
        self.band = fill(RoundedRectangle(corner_radius=0.25, width=13.9, height=1.22), WHITE, stroke="#e6dccb",
                         sw=2).move_to([0, CAP_Y, 0])
        self.avatars = {"juniper": juniper(head_only=True).scale(0.5),
                        "cabby": cabby().scale(0.36),
                        "santa": santa_head().scale(0.5)}
        for a in self.avatars.values():
            a.move_to([-6.15, CAP_Y - 0.02, 0])
            a.eyes.add_updater(Blink(phase=np.random.default_rng(len(a)).random()))
        self.add(self.band)
        self.cap, self.speaker, self.bob, self.ticker = None, None, None, None
        self.stage = Group()  # everything on screen above the band, cleared at scene changes
        self.jun = juniper().scale(0.95).move_to([-4.6, -0.75, 0])
        self.cab = cabby().scale(0.95).move_to([4.5, -1.55, 0])
        self.jun.eyes.add_updater(Blink(3.1, 0.4))
        self.cab.eyes.add_updater(Blink(3.6, 1.7))

        by_scene: dict[str, list] = {}
        for ln in MAN:
            by_scene.setdefault(ln["scene"], []).append(ln)
        for name, lines in by_scene.items():
            getattr(self, f"scene_{name}")(lines)
        self.credits()

    # --- helpers -----------------------------------------------------------------------
    def caption(self, ln):
        """Subtitle pages of at most two rows; long lines are split at sentence ends and each page
        is shown for a share of the line's audio proportional to its length."""
        size, max_w = 29, 11.3
        sents = []
        for snt in re.split(r"(?<=[.!?])\s+", ln["text"]):  # sentence ends, not decimal points
            fits = len(wrap(snt, size, max_w)) <= 2
            sents += [snt] if fits else re.split(r"(?<=[,:;])\s+", snt)  # long sentence: clause ends
        pages, cur = [], ""
        for snt in (x.strip() for x in sents if x.strip()):
            test = (cur + " " + snt).strip()
            if cur and len(wrap(test, size, max_w)) > 2:
                pages.append(cur)
                cur = snt
            else:
                cur = test
        pages.append(cur)
        mobs = []
        for pg in pages:
            rows = wrap(pg, size, max_w)
            sz = size if len(rows) <= 2 else 24
            t = txt("\n".join(wrap(pg, sz, max_w)), sz, line_spacing=0.85)
            mobs.append(t.move_to([-5.3 + t.width / 2, CAP_Y, 0]))
        cap = VGroup(*mobs)
        lens = np.array([len(pg) for pg in pages], float)
        cap.bounds = np.cumsum(lens / lens.sum()) * ln["duration"]
        return cap

    def line(self, ln, *steps):
        """Play one voice line: caption + avatar swap, then each (animations, seconds) step, then hold."""
        cap = self.caption(ln)
        swap = [FadeIn(cap[0], shift=UP * 0.1)]
        if self.cap is not None:
            if self.ticker is not None:
                self.remove(self.ticker)
                self.ticker = None
            swap.append(FadeOut(self.cap))
        if len(cap) > 1:  # later pages wait invisible; an updater flips pages on the audio clock
            clock = {"t": 0.0}

            def flip(_, dt, clock=clock, cap=cap):
                clock["t"] += dt
                k = min(int(np.searchsorted(cap.bounds, clock["t"], side="right")), len(cap) - 1)
                if k > 0:
                    for j, pg in enumerate(cap):
                        pg.set_opacity(1.0 if j == k else 0.0)
            self.ticker = Mobject().add_updater(flip)  # never animated, so its clock runs every frame
            # The ticker goes in BEFORE the hidden pages: Manim redraws only the mobjects from the first
            # updating one onwards and freezes everything earlier into a cached background, so a page
            # added ahead of the ticker would stay frozen at opacity 0 (the blank caption at 1:18).
            self.add(self.ticker)
            for pg in cap[1:]:
                pg.set_opacity(0)
            self.add(*cap[1:])
        av = self.avatars[ln["who"]]
        changed = self.speaker != ln["who"]
        if changed:
            if self.speaker is not None:
                old = self.avatars[self.speaker]
                old.remove_updater(self.bob)
                self.bob.undo(old)
                swap.append(FadeOut(old))
            swap.append(FadeIn(av))
            self.speaker = ln["who"]
        self.play(*swap, run_time=0.3)  # quick caption/avatar swap, then the line's own animations
        used = 0.3
        if changed:  # the new speaker's avatar bobs while it talks
            self.bob = Bob()
            av.add_updater(self.bob)
        for anims, t in steps:
            anims = anims() if callable(anims) else anims  # lazy steps see earlier steps' results
            self.play(*anims, run_time=t)
            used += t
        assert used <= ln["duration"] + 0.05, f"line {ln['i']} animations overrun its audio by {used - ln['duration']:.2f}s"
        rest = ln["start"] + ln["duration"] - self.renderer.time  # absolute clock: frame rounding cannot pile up
        if rest > 0.02:
            self.wait(rest)
        self.cap = cap

    def clear_stage(self):
        out = [FadeOut(m) for m in self.stage]
        self.stage = Group()
        return out

    def put(self, *ms):
        for m in ms:
            self.stage.add(m)
        return ms

    def hop(self, m):
        return m.animate(rate_func=there_and_back).shift(UP * 0.25)

    # --- scenes ------------------------------------------------------------------------
    def scene_crate(self, L):
        box = crate().move_to([0, -0.3, 0])
        self.put(self.jun, box)
        self.line(L[0], ([FadeIn(self.jun, shift=RIGHT * 0.4), GrowFromCenter(box)], 1.0), ([Wiggle(box)], 1.0))
        cab_start = self.cab.copy().move_to([8.5, -1.55, 0])
        rng = np.random.default_rng(1)
        pts = rng.normal(size=(420, 2)) * [0.95, 0.42] + [4.5, 1.4]
        dots = VGroup(*[Dot([x, y, 0], radius=0.035, color=YEL).set_stroke(INK, 0.6) for x, y in pts])
        tag = txt(f"{NUM['pool_trips']:,} trips", 28, bold=True).move_to([4.5, 2.6, 0])
        self.add(cab_start)
        self.line(L[1], ([cab_start.animate.move_to(self.cab.get_center())], 1.1),
                  ([LaggedStart(*[FadeIn(d, scale=0.3) for d in dots], lag_ratio=0.004), FadeIn(tag)], 1.4))
        self.remove(cab_start)
        self.add(self.cab)
        self.put(self.cab, dots, tag)
        stick = sticker("room for\n1.1M rows", w=2.0, h=0.95, size=24).move_to([0.85, 0.95, 0])
        self.put(stick)
        self.line(L[2], ([GrowFromCenter(stick)], 0.6), ([Indicate(stick, color="#ffd23f", scale_factor=1.15)], 0.8))
        board = fill(RoundedRectangle(corner_radius=0.12, width=1.9, height=2.3), "#a36f3d", stroke="#5a3a1a")
        paper = fill(Rectangle(width=1.55, height=1.85), WHITE, sw=2).move_to(board).shift(DOWN * 0.08)
        title = txt("GUEST LIST", 22, bold=True).move_to(paper.get_top() + DOWN * 0.25)
        rows = VGroup(*[Line([-0.55, 0, 0], [0.55, 0, 0]).set_stroke(INK2, 3).move_to(paper.get_top() + DOWN * (0.6 + 0.3 * i))
                        for i in range(4)])
        clip = VGroup(board, paper, title, rows).move_to([-1.7, 2.35, 0]).rotate(-0.08).scale(0.85)
        self.put(clip)
        self.line(L[3], ([FadeIn(clip, shift=DOWN * 0.4), self.cab.eyes.animate.shift(LEFT * 0.06)], 0.7),
                  ([self.hop(self.cab)], 0.6))

    def scene_question(self, L):
        title = txt("Which rows get in?", 64, bold=True).move_to([0, 2.75, 0])
        sub = txt("Day 1 · Track 3: get the most out of it", 30, INK2).next_to(title, DOWN, buff=0.35)
        job = txt("NYC taxi trip time, predicted when you book", 30, INK2).next_to(sub, DOWN, buff=0.2)
        out = [FadeOut(m) for m in self.stage if m not in (self.jun, self.cab)]
        self.stage = Group(self.jun, self.cab)
        self.put(title, sub, job)
        self.line(L[0], (out + [FadeIn(title, shift=DOWN * 0.3)], 0.8), ([FadeIn(sub), FadeIn(job)], 0.8))

    def scene_routes(self, L):
        fig = chart("nyc_routes.png", max_h=4.7, y=1.3)
        self.line(L[0], (self.clear_stage() + [FadeIn(fig)], 0.9))
        self.put(fig)
        b1 = badge("rare routes: about −17%", BLUE).move_to([-2.9, -2.05, 0])
        b2 = badge("busiest routes: about −1%", INK2).move_to([2.9, -2.05, 0])
        self.put(b1, b2)
        self.line(L[1], ([GrowFromCenter(b1)], 0.6), ([GrowFromCenter(b2)], 0.6))
        t1 = sticker("Midtown → Midtown:\nalways in", "#d6f5e3", w=3.6, h=0.95, size=22, angle=0.06).move_to([-3.6, -0.3, 0])
        t2 = sticker("Staten Island:\nnever", "#ffd9d9", w=2.6, h=0.95, size=22, angle=-0.06).move_to([3.4, -0.3, 0])
        self.put(t1, t2)
        self.line(L[2], ([FadeIn(t1, shift=UP * 0.2)], 0.6), ([FadeIn(t2, shift=UP * 0.2)], 0.6))

    def scene_tickets(self, L):
        toy = txt("toy example", 26, INK2).move_to([-5.6, 3.6, 0])
        busy = VGroup(*[Dot(radius=0.07, color=YEL).set_stroke(INK, 1) for _ in range(100)]).arrange_in_grid(10, 10, buff=0.09)
        quiet = VGroup(*[Dot(radius=0.07, color=YEL).set_stroke(INK, 1) for _ in range(4)]).arrange(RIGHT, buff=0.09)
        busy.move_to([-3.6, 0.6, 0])
        quiet.move_to([2.4, 0.6, 0])
        lb = txt("busy route: 100 trips", 28).next_to(busy, UP, buff=0.3)
        lq = txt("quiet route: 4 trips", 28).move_to([2.4, lb.get_y(), 0])

        def tickets(n, x):
            return VGroup(*[fill(RoundedRectangle(corner_radius=0.05, width=0.42, height=0.24), RED, sw=2)
                            for _ in range(n)]).arrange(RIGHT, buff=0.08).move_to([x, -1.3, 0])
        tb, tq = tickets(10, -3.6), tickets(2, 2.4)
        lt = txt("10 tickets", 26, RED, bold=True).next_to(tb, DOWN, buff=0.2)
        lqt = txt("2 tickets", 26, RED, bold=True).next_to(tq, DOWN, buff=0.2)
        prev = self.clear_stage()
        self.put(toy, busy, quiet, lb, lq, tb, tq, lt, lqt)
        self.line(L[0], (prev + [FadeIn(toy), FadeIn(busy), FadeIn(quiet), FadeIn(lb), FadeIn(lq)], 1.0),
                  ([LaggedStart(*[GrowFromCenter(t) for t in tb], lag_ratio=0.15), FadeIn(lt)], 1.6),
                  ([LaggedStart(*[GrowFromCenter(t) for t in tq], lag_ratio=0.3), FadeIn(lqt)], 0.9))
        rule = badge("tickets grow with the square root of the trips", GREEN, size=26).move_to([0, 2.95, 0])
        self.put(rule)
        self.line(L[1], ([GrowFromCenter(rule)], 0.6))

    def scene_hero(self, L):
        fig = chart("nyc_hero.png", max_h=4.3, y=1.45)
        prev = [FadeOut(m) for m in self.stage]
        self.stage = Group(fig)
        self.line(L[0], (prev + [FadeIn(fig)], 1.0))
        meter = fill(RoundedRectangle(corner_radius=0.2, width=4.6, height=1.15), "#333333", sw=0).move_to([0, -1.95, 0])
        mlabel = txt("CREDITS", 20, "#bbbbbb", bold=True).move_to(meter.get_left() + RIGHT * 0.75)
        credits = ValueTracker(NUM["credits_1100k"])  # Text counter: DecimalNumber would need LaTeX
        centre = meter.get_center() + RIGHT * 0.55
        num = always_redraw(lambda: txt(f"{int(round(credits.get_value())):,}", 52, "#7CFC9A", bold=True).move_to(centre))
        tag = txt("1.1M random  →  300k route-balanced", 24, INK2).next_to(meter, UP, buff=0.15)
        self.put(meter, mlabel, num, tag)
        self.line(L[1], ([FadeIn(meter), FadeIn(mlabel), FadeIn(num), FadeIn(tag)], 0.6),
                  ([credits.animate.set_value(NUM["credits_300k"])], 2.4))
        ninth = badge("1/9 of the credits", GREEN, size=30).next_to(meter, RIGHT, buff=0.3)
        self.put(ninth)
        self.line(L[2], ([GrowFromCenter(ninth), Wiggle(meter)], 0.8))

    def scene_rider(self, L):
        fig = chart("nyc_rider.png", max_h=3.9, y=1.75)
        prev = [FadeOut(m) for m in self.stage]
        self.stage = Group(fig)
        before = round(100 * NUM["rider_gt10_random_1100k"])
        after = round(100 * NUM["rider_gt10_balanced_300k"])
        cells = VGroup(*[fill(RoundedRectangle(corner_radius=0.04, width=0.3, height=0.22), RED if i < before else "#e9e2d6",
                              sw=0) for i in range(100)]).arrange_in_grid(4, 25, buff=0.07).move_to([0, -1.55, 0])
        lab = txt(f"100 rare-route rides: {before} ETAs off by more than 10 min", 24, INK2).next_to(cells, UP, buff=0.15)
        self.put(cells, lab)
        self.line(L[0], (prev + [FadeIn(fig)], 0.9), ([FadeIn(cells), FadeIn(lab)], 0.7))
        lab2 = txt(f"route-balanced: {after}", 24, GREEN, bold=True).move_to(lab)
        flip = [cells[i].animate.set_fill(GREEN) for i in range(after, before)]
        self.line(L[1], (flip + [FadeOut(lab), FadeIn(lab2)], 1.2))
        self.stage.add(lab2)

    def scene_airport(self, L):
        prev = [FadeOut(m) for m in self.stage]
        self.stage = Group()
        title = txt("April airport pickups (JFK, LaGuardia)", 34, bold=True).move_to([0, 3.2, 0])
        full, small = NUM["credits_air_full"], NUM["credits_air_30k"]
        scale = 8.0 / full
        y1, y2 = 1.9, 0.35

        def bar(y, n, color, name, minutes):
            name_t = txt(name, 26).move_to([-4.9, y, 0])
            b = fill(Rectangle(width=max(0.05, n * scale), height=0.6), color, sw=0)
            b.move_to([-3.6 + b.width / 2, y, 0])
            val = txt(f"{n:,} credits  ·  {minutes:.2f} min mean error", 24, INK2)
            val.move_to([-3.6 + val.width / 2, y - 0.55, 0])
            return name_t, b, val
        n1, b1, v1 = bar(y1, small, GREEN, "30k trips", NUM["air_min"]["April_30000"])
        n2, b2, v2 = bar(y2, full, ORANGE, "all 424k", NUM["air_min"]["April_424174"])
        for b in (b1, b2):
            b.save_state()
            b.stretch(0.01, 0, about_edge=LEFT)
        self.put(title, n1, b1, v1, n2, b2, v2)
        self.line(L[0], (prev + [FadeIn(title)], 0.8), ([FadeIn(n1, shift=RIGHT * 0.3), FadeIn(n2, shift=RIGHT * 0.3)], 0.6))
        self.line(L[1], ([b1.animate.restore(), b2.animate.restore()], 1.6),
                  ([FadeIn(v1), FadeIn(v2)], 0.6))
        jam = VGroup(*[cabby().scale(0.28) for _ in range(6)]).arrange(RIGHT, buff=0.05).move_to([1.5, -1.6, 0])
        jam_start = jam.copy().shift(RIGHT * 9)
        self.add(jam_start)
        self.line(L[2], ([jam_start.animate.move_to(jam.get_center())], 1.2), ([Wiggle(jam_start, scale_value=1.05)], 0.8))
        self.put(jam_start)

    def scene_rivals(self, L):
        fig = chart("scaling_accuracy.png", max_h=4.3, y=1.5)
        prev = [FadeOut(m) for m in self.stage]
        self.stage = Group(fig)
        self.line(L[0], (prev + [FadeIn(fig)], 1.0))
        # each verdict sits under its own panel of the figure: HIGGS (left), NYC taxi (middle), Numerai (right);
        b1 = badge("taxis: TabPFN-4 wins", GREEN, 22)
        b2 = badge("stocks: tie", INK2, 22)
        b3 = badge("physics: CatBoost wins*", RED, 22)
        for b, fx in ((b3, PANEL_X[0]), (b1, PANEL_X[1]), (b2, PANEL_X[2])):
            b.move_to([fig[1].get_left()[0] + fx * fig[1].width, -1.55, 0])  # fig[1] = the image, fig[0] its frame
        row = VGroup(b1, b2, b3)
        note = txt("*with all 10.5M rows; at equal rows TabPFN-4 is far ahead", 22, INK2).next_to(row, DOWN, buff=0.12)
        self.put(row, note)
        self.line(L[1], ([GrowFromCenter(b1)], 0.5), ([GrowFromCenter(b2)], 0.5), ([GrowFromCenter(b3), FadeIn(note)], 0.6))
        self.line(L[2], ([Wiggle(b3)], 0.8))
        nxt = badge("next: a 10M-row context", BLUE, 30).move_to([0, -1.55, 0])
        self.put(nxt)
        self.line(L[3], ([FadeOut(row), FadeOut(note), GrowFromCenter(nxt)], 0.8))

    def scene_outro(self, L):
        prev = [FadeOut(m) for m in self.stage]
        self.stage = Group()
        title = txt("What did the extra rows buy?", 44, bold=True).move_to([0, 2.9, 0])
        pts = VGroup(txt("long tail: a little", 32), txt("no tail: nothing", 32),
                     txt("picking the right rows beat adding more", 32, GREEN, bold=True)).arrange(DOWN, buff=0.3)
        pts.move_to([0, 1.2, 0])
        repo = txt("github.com/tmacleod/tabpfn_advent_day1", 26, BLUE).move_to([0, -0.35, 0])
        jun = self.jun.copy().scale(0.85).move_to([-4.9, -1.05, 0])
        cab = self.cab.copy().scale(0.85).move_to([4.8, -1.75, 0])
        self.put(title, pts, repo, jun, cab)
        self.line(L[0], (prev + [FadeIn(title), FadeIn(jun, shift=RIGHT), FadeIn(cab, shift=LEFT)], 1.0),
                  ([LaggedStart(*[FadeIn(p, shift=UP * 0.2) for p in pts], lag_ratio=0.5)], 2.4),
                  ([FadeIn(repo)], 0.6))
        hat = santa_hat().scale(0.62)
        hat.move_to(cab[4].get_top() + UP * 3.5)
        perch = cab[4].get_top() + UP * (hat.height / 2 - 0.08)  # brim rests on the TAXI sign
        self.line(L[1], ([hat.animate.move_to(perch)], 0.8),
                  (lambda: [self.hop(VGroup(cab, hat)), self.hop(jun)], 0.7))
        self.put(hat)

    def credits(self):
        out = [FadeOut(m) for m in self.stage] + [FadeOut(self.cap), FadeOut(self.avatars[self.speaker]), FadeOut(self.band)]
        card = VGroup(txt("Made with", 30, INK2),
                      txt("TabPFN-4 · Manim Community · Kokoro-82M voices (Apache-2.0)", 30),
                      txt("Fredoka font (OFL) · ffmpeg · Claude Code", 30),
                      txt("Every chart is a real result from the repo.", 26, INK2)).arrange(DOWN, buff=0.3)
        self.play(*out, FadeIn(card), run_time=0.8)
        self.wait(MAN[-1]["start"] + MAN[-1]["duration"] + TAIL_S - self.renderer.time)

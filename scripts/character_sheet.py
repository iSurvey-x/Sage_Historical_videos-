"""Bone & Pip Studio - locked SVG vector character + animated scene renderer.

Everything on screen is authored as vector geometry and rasterised with
CairoSVG, then composited with Pillow. No generated still-image slideshow is
involved anywhere in the pipeline: characters are *rigs* (a fixed set of
anchors, joints and proportions) that receive per-frame pose parameters.

Public API
----------
    background(scene_key)             -> PIL.Image  (static stage, cached)
    render_frame(shot, t, p)          -> PIL.Image  (full 1080x1920 frame)
    render_frame_to_file(...)         -> str
    SHOTS / parse_action(action)      -> pose flags

Coordinate contract
-------------------
Every rig is authored in *local* space with the origin at the character's
feet on the floor baseline and negative Y going up. ``place()`` maps a rig onto
the stage, so a rig can be re-used at any size or position without redrawing.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import cairosvg
from PIL import Image, ImageChops

W, H = 1080, 1920
FLOOR_Y = 1520            # dashed floor baseline
PAD = 48                  # overscan so camera shake never reveals an edge

# --------------------------------------------------------------------------- #
# Palette (locked)
# --------------------------------------------------------------------------- #
BG_DEEP = "#0A0B0E"
BG_MID = "#12161D"
INK = "#05060A"
WHITE = "#F8FAFC"
PALE_TOP = "#F1F5F9"
PALE_BOT = "#CBD5E1"
AMBER = "#FACC15"
AMBER_DEEP = "#B45309"
CRIMSON = "#DC2626"
CRIMSON_DARK = "#7F1D1D"
CRIMSON_STROKE = "#5B1414"
HORSE_BODY = "#0F141D"
HORSE_RIM = "#7C8BA3"
HOOF = "#F1F5F9"
GAS = "#84CC16"
TITLE_GOLD = "#F5C542"
CAPTION_YELLOW = "#FFD60A"
DANGER_RED = "#FF3B30"
STEEL = "#CBD5E1"
WOOD = "#8B5A2B"

SERIF = "Georgia, 'Liberation Serif', 'DejaVu Serif', serif"
SANS = "Nunito, 'Liberation Sans', 'DejaVu Sans', sans-serif"

# --------------------------------------------------------------------------- #
# SVG primitives
# --------------------------------------------------------------------------- #
def _n(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".") or "0"


def _p(d: str, fill: str = "none", stroke: str | None = None, sw: float = 0,
       op: float | None = None, cap: str = "round", join: str = "round",
       extra: str = "") -> str:
    parts = [f'd="{d}"', f'fill="{fill}"']
    if stroke:
        parts += [f'stroke="{stroke}"', f'stroke-width="{_n(sw)}"',
                  f'stroke-linecap="{cap}"', f'stroke-linejoin="{join}"']
    if op is not None:
        parts.append(f'opacity="{op:.3f}"')
    if extra:
        parts.append(extra)
    return f'<path {" ".join(parts)}/>'


def _r(x: float, y: float, w: float, h: float, rx: float = 0, fill: str = WHITE,
       stroke: str | None = None, sw: float = 0, op: float | None = None,
       extra: str = "") -> str:
    parts = [f'x="{_n(x)}"', f'y="{_n(y)}"', f'width="{_n(w)}"', f'height="{_n(h)}"',
             f'rx="{_n(rx)}"', f'fill="{fill}"']
    if stroke:
        parts += [f'stroke="{stroke}"', f'stroke-width="{_n(sw)}"']
    if op is not None:
        parts.append(f'opacity="{op:.3f}"')
    if extra:
        parts.append(extra)
    return f'<rect {" ".join(parts)}/>'


def _c(cx: float, cy: float, r: float, fill: str = WHITE, stroke: str | None = None,
       sw: float = 0, op: float | None = None, extra: str = "") -> str:
    parts = [f'cx="{_n(cx)}"', f'cy="{_n(cy)}"', f'r="{_n(r)}"', f'fill="{fill}"']
    if stroke:
        parts += [f'stroke="{stroke}"', f'stroke-width="{_n(sw)}"']
    if op is not None:
        parts.append(f'opacity="{op:.3f}"')
    if extra:
        parts.append(extra)
    return f'<circle {" ".join(parts)}/>'


def _e(cx: float, cy: float, rx: float, ry: float, fill: str = WHITE,
       stroke: str | None = None, sw: float = 0, op: float | None = None,
       rot: float = 0, extra: str = "") -> str:
    tr = f' transform="rotate({_n(rot)} {_n(cx)} {_n(cy)})"' if rot else ""
    parts = [f'cx="{_n(cx)}"', f'cy="{_n(cy)}"', f'rx="{_n(rx)}"', f'ry="{_n(ry)}"',
             f'fill="{fill}"']
    if stroke:
        parts += [f'stroke="{stroke}"', f'stroke-width="{_n(sw)}"']
    if op is not None:
        parts.append(f'opacity="{op:.3f}"')
    if extra:
        parts.append(extra)
    return f'<ellipse {" ".join(parts)}{tr}/>'


def _t(x: float, y: float, text: str, size: float, fill: str = WHITE,
       family: str = SANS, weight: str = "700", anchor: str = "middle",
       stroke: str | None = None, sw: float = 0, ls: float = 0,
       op: float | None = None, extra: str = "") -> str:
    esc = (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    parts = [f'x="{_n(x)}"', f'y="{_n(y)}"', f'font-family="{family}"',
             f'font-size="{_n(size)}"', f'font-weight="{weight}"',
             f'text-anchor="{anchor}"', f'fill="{fill}"']
    if stroke:
        parts += [f'stroke="{stroke}"', f'stroke-width="{_n(sw)}"',
                  'stroke-linejoin="round"', 'paint-order="stroke fill"']
    if ls:
        parts.append(f'letter-spacing="{_n(ls)}"')
    if op is not None:
        parts.append(f'opacity="{op:.3f}"')
    if extra:
        parts.append(extra)
    return f'<text {" ".join(parts)}>{esc}</text>'


def place(svg: str, x: float, y: float, scale: float = 1.0, rot: float = 0.0,
          op: float | None = None) -> str:
    tr = f'translate({_n(x)} {_n(y)})'
    if rot:
        tr += f' rotate({_n(rot)})'
    if scale != 1.0:
        tr += f' scale({_n(scale)})'
    o = f' opacity="{op:.3f}"' if op is not None else ""
    return f'<g transform="{tr}"{o}>{svg}</g>'


def _rng(*seed) -> float:
    """Deterministic pseudo-random in [0,1) from any hashable seed tuple."""
    h = hashlib.sha256("|".join(str(s) for s in seed).encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def _wave(t: float, speed: float, phase: float = 0.0) -> float:
    return math.sin((t * speed + phase) * 2.0 * math.pi)


def _ease_out(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 1.0 - (1.0 - x) ** 3


def _ease_in_out(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


# --------------------------------------------------------------------------- #
# Shared <defs>
# --------------------------------------------------------------------------- #
def _defs() -> str:
    return f"""<defs>
  <linearGradient id="williamBody" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="{PALE_TOP}"/>
    <stop offset="55%" stop-color="#DCE3EC"/>
    <stop offset="100%" stop-color="{PALE_BOT}"/>
  </linearGradient>
  <linearGradient id="robeGrad" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#E8322A"/>
    <stop offset="42%" stop-color="{CRIMSON}"/>
    <stop offset="100%" stop-color="{CRIMSON_DARK}"/>
  </linearGradient>
  <linearGradient id="goldGrad" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#FDE68A"/>
    <stop offset="45%" stop-color="{AMBER}"/>
    <stop offset="100%" stop-color="{AMBER_DEEP}"/>
  </linearGradient>
  <linearGradient id="stoneGrad" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#7A8290"/>
    <stop offset="45%" stop-color="#565E6B"/>
    <stop offset="100%" stop-color="#343A45"/>
  </linearGradient>
  <linearGradient id="lidGrad" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#9AA3B2"/>
    <stop offset="100%" stop-color="#5C6472"/>
  </linearGradient>
  <linearGradient id="steelGrad" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#EEF2F7"/>
    <stop offset="100%" stop-color="#94A3B8"/>
  </linearGradient>
  <radialGradient id="gasGrad" cx="50%" cy="50%" r="50%">
    <stop offset="0%" stop-color="{GAS}" stop-opacity="0.95"/>
    <stop offset="55%" stop-color="{GAS}" stop-opacity="0.42"/>
    <stop offset="100%" stop-color="{GAS}" stop-opacity="0"/>
  </radialGradient>
  <radialGradient id="emberGrad" cx="50%" cy="50%" r="50%">
    <stop offset="0%" stop-color="#FDE68A" stop-opacity="1"/>
    <stop offset="60%" stop-color="#F97316" stop-opacity="0.75"/>
    <stop offset="100%" stop-color="#F97316" stop-opacity="0"/>
  </radialGradient>
  <linearGradient id="flameOuter" x1="0" y1="1" x2="0" y2="0">
    <stop offset="0%" stop-color="#B91C1C"/>
    <stop offset="55%" stop-color="#F97316"/>
    <stop offset="100%" stop-color="#FBBF24"/>
  </linearGradient>
  <linearGradient id="spine" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#FFFFFF"/>
    <stop offset="100%" stop-color="#C7D0DC"/>
  </linearGradient>
  <filter id="glow" x="-75%" y="-75%" width="250%" height="250%">
    <feGaussianBlur stdDeviation="19" result="b"/>
    <feMerge>
      <feMergeNode in="b"/><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/>
    </feMerge>
  </filter>
  <filter id="glowTight" x="-60%" y="-60%" width="220%" height="220%">
    <feGaussianBlur stdDeviation="8" result="b"/>
    <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
  </filter>
  <filter id="blurSoft" x="-50%" y="-50%" width="200%" height="200%">
    <feGaussianBlur stdDeviation="13"/>
  </filter>
  <filter id="blurHaze" x="-60%" y="-60%" width="220%" height="220%">
    <feGaussianBlur stdDeviation="34"/>
  </filter>
  <filter id="blurTiny" x="-40%" y="-40%" width="180%" height="180%">
    <feGaussianBlur stdDeviation="4"/>
  </filter>
</defs>"""


# --------------------------------------------------------------------------- #
# BONE - narrator skeleton (white ribcage, amber eyes, black top hat, gold band)
# --------------------------------------------------------------------------- #
def rig_bone(t: float, mood: str = "neutral", pose: str = "idle",
             walk: float = 0.0, sit: bool = False) -> str:
    """Local origin = feet centre. Height ~560 (hat crown at y=-566)."""
    g = []
    breathe = _wave(t, 0.34)
    bob = breathe * 4.0

    # ---------------- legs ----------------
    legs = []
    if sit:
        legs.append(_r(-96, -150, 118, 26, rx=13, fill=WHITE))
        legs.append(_r(-14, -150, 118, 26, rx=13, fill=WHITE))
        legs.append(_e(-112, -128, 16, 26, fill=WHITE))
        legs.append(_e(-30, -128, 16, 26, fill=WHITE))
    else:
        for i, sx in enumerate((-30.0, 30.0)):
            swing = math.sin(t * 6.0 + i * math.pi) * walk
            legs.append(f'<g transform="translate({_n(sx)} 0) rotate({_n(swing * 16)})">')
            legs.append(_r(-13, -172, 26, 168, rx=13, fill=WHITE))
            legs.append(_e(12, -9, 32, 13, fill=WHITE))
            legs.append(_c(0, -86, 13, fill=WHITE))   # knee knob
            legs.append(_c(0, -172, 15, fill=WHITE))  # hip knob
            legs.append('</g>')
    g.append(f'<g transform="translate(0 {_n(bob * 0.35)})">{"".join(legs)}</g>')

    # ---------------- spine + ribs + pelvis ----------------
    core = []
    core.append(_p("M-62 -198 Q0 -178 62 -198 L58 -154 Q0 -136 -58 -154 Z", fill=WHITE))
    core.append(_c(-40, -170, 13, fill=WHITE))
    core.append(_c(40, -170, 13, fill=WHITE))
    for i in range(6):
        y = -206 - i * 25
        core.append(_r(-15, y - 15, 30, 17, rx=8, fill=WHITE))

    rib_d = []
    for i in range(4):
        y = -338 + i * 30
        w = (78, 80, 70, 56)[i]
        rib_d.append(f"M-9 {y} Q-{w} {y - 10} -{w} {y + 22} Q-{w - 8} {y + 44} -11 {y + 34}")
        rib_d.append(f"M9 {y} Q{w} {y - 10} {w} {y + 22} Q{w - 8} {y + 44} 11 {y + 34}")
    core.append(_p(" ".join(rib_d), stroke=WHITE, sw=12))
    core.append(_p("M-88 -356 Q0 -330 88 -356", stroke=WHITE, sw=14))
    core.append(_r(-17, -372, 34, 42, rx=12, fill=WHITE))  # neck
    g.append(f'<g transform="translate(0 {_n(bob)})">{"".join(core)}</g>')

    # ---------------- arms ----------------
    def arm(side: float, ang: float, elbow: float) -> str:
        s = [f'<g transform="translate({_n(88 * side)} -352) rotate({_n(ang)})">']
        s.append(_r(-11, 0, 22, 98, rx=11, fill=WHITE))
        s.append(_c(0, 98, 12, fill=WHITE))
        s.append(f'<g transform="translate(0 98) rotate({_n(elbow)})">')
        s.append(_r(-10, 0, 20, 92, rx=10, fill=WHITE))
        s.append(_c(0, 92, 11, fill=WHITE))
        for f in (-16, 0, 16):
            s.append(_r(f - 6, 92, 12, 34, rx=6, fill=WHITE))
        s.append('</g></g>')
        return "".join(s)

    if pose == "cackle":
        wob = _wave(t, 2.4) * 9
        left = arm(-1, -128 + wob, -46)
        right = arm(1, 124 - wob, 46)
    elif pose == "present":
        left = arm(-1, 168, -34)
        right = arm(1, 34 + _wave(t, 0.8) * 6, -62)
    elif pose == "lean":
        left = arm(-1, 22, -30)
        right = arm(1, 156, 34)
    elif pose == "sit":
        left = arm(-1, 16, -24)
        right = arm(1, -16, 24)
    elif pose == "narrow":
        left = arm(-1, 8, -14)
        right = arm(1, -8, 14)
    elif pose == "point":
        left = arm(-1, 24, -18)
        right = arm(1, 96 + _wave(t, 1.6) * 8, -18)
    else:  # idle talk
        talk = _wave(t, 0.62) * 10
        left = arm(-1, 14 + talk * 0.5, -26)
        right = arm(1, -18 - talk, 34 + talk)

    g.append(f'<g transform="translate(0 {_n(bob)})">{left}{right}</g>')

    # ---------------- skull + hat ----------------
    head = []
    tilt = {"cackle": -7.0, "lean": 6.0, "narrow": 3.0, "sit": -3.0}.get(pose, 0.0)
    tilt += _wave(t, 0.42) * 2.4
    head.append(f'<g transform="rotate({_n(tilt)} 0 -320)">')
    # hat (behind skull top)
    head.append(_e(0, -486, 96, 17, fill="#0B0E14"))
    head.append(_p("M-64 -556 L64 -556 L60 -486 L-60 -486 Z", fill="#0B0E14"))
    head.append(_r(-62, -512, 124, 19, rx=3, fill="url(#goldGrad)"))
    head.append(_p("M-64 -556 Q0 -566 64 -556", stroke="#2A3140", sw=4))
    head.append(_r(-32, -556, 64, 10, rx=4, fill="#111620"))
    # skull
    head.append(_c(0, -420, 66, fill=WHITE))
    head.append(_p("M-42 -392 Q-46 -330 -18 -318 Q0 -312 18 -318 Q46 -330 42 -392 Z", fill=WHITE))
    # eye sockets
    eye_ry = {"narrow": 12.0, "cackle": 17.0}.get(mood if mood in ("narrow", "cackle") else pose, 20.0)
    shift = 7.0 if pose == "narrow" else 0.0
    for sx in (-27, 27):
        head.append(_e(sx, -430, 19, eye_ry, fill="#080B12"))
        head.append(_e(sx + shift, -430, 9.5, max(6.0, eye_ry - 8), fill=AMBER,
                       extra='filter="url(#glowTight)"'))
        head.append(_c(sx + shift - 3, -434, 2.6, fill="#FFF7CC"))
    head.append(_p("M0 -404 L-8 -386 L8 -386 Z", fill="#080B12"))  # nasal cavity
    if pose == "cackle":
        jaw = _e(0, -344, 19, 23, fill="#080B12")
        tooth = _r(-14, -362, 28, 8, rx=3, fill=WHITE)
        head.append(jaw + tooth)
    elif pose == "lean":
        head.append(_p("M-20 -346 Q0 -330 20 -346", stroke="#080B12", sw=8))
    else:
        head.append(_r(-16, -350, 32, 9, rx=4, fill="#080B12"))
    head.append('</g>')
    g.append(f'<g transform="translate(0 {_n(bob * 1.1)})">{"".join(head)}</g>')
    return "".join(g)


# --------------------------------------------------------------------------- #
# PIP - gravedigger (white capsule, dark belt, cap, shovel)
# --------------------------------------------------------------------------- #
def rig_pip(t: float, mood: str = "neutral", pose: str = "idle",
            sweat: bool = False, gulp: float = 0.0) -> str:
    """Local origin = feet centre. Height ~440."""
    g = []
    bob = _wave(t, 0.5) * 5.0
    breath = 1.0 + _wave(t, 0.46) * 0.012

    # legs
    for i, sx in enumerate((-40.0, 40.0)):
        lean = math.sin(t * 5.0 + i * math.pi) * (2.0 if pose == "strain" else 0.0)
        g.append(f'<g transform="translate({_n(sx)} 0) rotate({_n(lean)})">')
        g.append(_r(-18, -152, 36, 146, rx=18, fill=WHITE))
        g.append(_e(8, -8, 30, 12, fill=WHITE))
        g.append('</g>')

    # torso capsule
    body = []
    body.append(f'<g transform="translate(0 {_n(bob)}) scale(1 {_n(breath)}) translate(0 {_n(-bob)})">')
    body.append(_r(-82, -302, 164, 178, rx=56, fill=WHITE))
    body.append(_r(-84, -226, 168, 34, rx=6, fill="#0B0E14"))
    body.append(_r(-30, -222, 26, 26, rx=6, fill=AMBER))  # belt buckle
    body.append('</g>')

    # head + cap
    head = []
    tilt = {"panic": -5.0, "starstruck": -4.0, "strain": -8.0, "gulp": 4.0}.get(pose, 0.0)
    tilt += _wave(t, 0.6) * 2.0
    head.append(f'<g transform="translate(0 {_n(bob)} ) rotate({_n(tilt)} 0 -300)">')
    head.append(_c(0, -374, 62, fill=WHITE))
    # gravedigger cap
    head.append(_p("M-76 -400 Q-70 -462 0 -464 Q70 -462 76 -400 Q34 -420 -30 -412 Z",
                   fill="#1B2430", stroke="#3E4C5E", sw=5))
    head.append(_p("M-92 -402 Q-46 -432 78 -402 Q30 -388 -34 -392 Z",
                   fill="#121A24", stroke="#3E4C5E", sw=5))
    head.append(_p("M-70 -406 Q-40 -428 60 -404", stroke="#4C5D73", sw=4))

    if pose == "starstruck" or mood == "starstruck":
        for sx in (-26, 26):
            head.append(_star(sx, -382, 20, 9, AMBER, rot=8 * sx / 26))
        head.append(_e(0, -334, 24, 24, fill="#080B12"))
    elif pose == "panic" or mood == "panic":
        for sx in (-26, 26):
            head.append(_e(sx, -384, 21, 26, fill="#080B12"))
            head.append(_c(sx + (5 if sx > 0 else -5), -392, 4.5, fill="#E2E8F0"))
            head.append(_p(f"M{_n(sx - 26)} -420 Q{_n(sx)} -436 {_n(sx + 26)} -424",
                           stroke="#080B12", sw=7))
        head.append(_e(0, -330, 22 + 3 * _wave(t, 2.2), 27, fill="#080B12"))
    elif pose == "gulp":
        for sx in (-26, 26):
            head.append(_e(sx, -384, 15, 19, fill="#080B12"))
        head.append(_c(0, -334, 13 + 6 * gulp, fill="#080B12"))
        head.append(_p("M-22 -418 Q0 -430 22 -418", stroke="#080B12", sw=6))
    elif pose == "measuring":
        for sx in (-26, 26):
            head.append(_e(sx, -384, 15, 20, fill="#080B12"))
            head.append(_c(sx + 6, -380, 5, fill="#E2E8F0"))
        head.append(_r(-16, -334, 32, 11, rx=5, fill="#080B12"))
    else:
        for sx in (-26, 26):
            head.append(_e(sx, -384, 15, 21, fill="#080B12"))
            head.append(_c(sx - 5, -390, 4.0, fill="#E2E8F0"))
        head.append(_p("M-20 -336 Q0 -322 20 -336", stroke="#080B12", sw=8))
    head.append('</g>')
    g.append("".join(body) + "".join(head))

    # arms (+ shovel)
    def arm(side: float, ang: float, elbow: float, hold: bool = False) -> str:
        s = [f'<g transform="translate({_n(76 * side)} -286) rotate({_n(ang)})">']
        s.append(_r(-19, 0, 38, 96, rx=19, fill=WHITE))
        s.append(f'<g transform="translate(0 96) rotate({_n(elbow)})">')
        s.append(_r(-17, 0, 34, 88, rx=17, fill=WHITE))
        if hold:
            s.append(rig_shovel(18, 0.0))
        s.append('</g></g>')
        return "".join(s)

    if pose == "strain":
        jig = _wave(t, 3.1) * 5
        g.append(arm(-1, 104 + jig, -66, hold=True))
        g.append(arm(1, -104 - jig, 66))
    elif pose == "clasped":
        g.append(arm(-1, 26, -74))
        g.append(arm(1, -26, 74))
    elif pose == "flee":
        g.append(arm(-1, 152, -34))
        g.append(arm(1, -150, 34))
    elif pose == "measuring":
        g.append(arm(-1, 78 + _wave(t, 1.1) * 6, -52))
        g.append(arm(1, -16, 20, hold=True))
    else:
        g.append(arm(-1, 16 + _wave(t, 0.7) * 6, -22))
        g.append(arm(1, -14 - _wave(t, 0.7) * 6, 24, hold=True))

    # sweat drops
    if sweat:
        for i in range(3):
            ph = (t * 1.9 + i * 0.42) % 1.0
            dx = (-58, 62, 40)[i] + _wave(t, 1.0, i * 0.3) * 6
            dy = -430 + ph * 120
            g.append(_p(f"M{_n(dx)} {_n(dy)} q-9 14 0 20 q9 -6 0 -20 Z",
                        fill="#7DD3FC", op=0.9 * (1.0 - ph * 0.7)))
    return "".join(g)


def rig_shovel(angle: float = 0.0, offset: float = 0.0) -> str:
    """Iron-and-wood shovel, origin at the grip, blade pointing down."""
    s = [f'<g transform="translate(0 {_n(offset)}) rotate({_n(angle)})">']
    s.append(_r(-8, -34, 16, 176, rx=8, fill=WOOD))
    s.append(_r(-8, -34, 16, 44, rx=8, fill="#6B4423"))
    s.append(_p("M-9 128 L9 128 L11 152 L-11 152 Z", fill="#6B7280"))
    s.append(_p("M-46 148 Q-50 232 0 246 Q50 232 46 148 Q20 138 0 138 Q-20 138 -46 148 Z",
                fill="url(#steelGrad)", stroke="#64748B", sw=6))
    s.append(_p("M-30 168 Q-26 214 0 224", stroke="#FFFFFF", sw=5, op=0.55))
    s.append('</g>')
    return "".join(s)


def _star(cx: float, cy: float, outer: float, inner: float, fill: str,
          rot: float = 0.0, op: float | None = None) -> str:
    pts = []
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5 + math.radians(rot)
        r = outer if i % 2 == 0 else inner
        pts.append(f"{_n(cx + math.cos(ang) * r)},{_n(cy + math.sin(ang) * r)}")
    o = f' opacity="{op:.3f}"' if op is not None else ""
    return f'<polygon points="{" ".join(pts)}" fill="{fill}"{o}/>'


# --------------------------------------------------------------------------- #
# KING WILLIAM - pale shaded body, crimson royal robe, gold sealer clasp,
# 5-point medieval crown with ruby + pearl accents
# --------------------------------------------------------------------------- #
def rig_william(t: float, mood: str = "regal", crown_dy: float = 0.0,
                crown_rot: float = 0.0, shock: float = 0.0, lean: float = 0.0,
                dead: float = 0.0, glow: bool = True) -> str:
    """Local origin = feet centre. Height ~590 with crown."""
    g = []
    bob = _wave(t, 0.31) * 4.0

    # ---------------- legs ----------------
    g.append(_r(-72, -178, 56, 178, rx=26, fill="url(#williamBody)"))
    g.append(_r(16, -178, 56, 178, rx=26, fill="url(#williamBody)"))
    g.append(_e(-44, -10, 40, 16, fill=PALE_BOT))
    g.append(_e(44, -10, 40, 16, fill=PALE_BOT))

    torso = []
    # torso silhouette
    torso.append(_p("M-98 -150 Q-108 -268 -78 -306 Q-34 -336 0 -336 Q34 -336 78 -306 "
                    "Q108 -268 98 -150 Z", fill="url(#williamBody)"))
    # arms
    arm_sway = _wave(t, 0.44) * 3.0
    torso.append(f'<g transform="translate(-118 -300) rotate({_n(10 + arm_sway)})">'
                 + _r(-23, 0, 46, 196, rx=23, fill="url(#williamBody)") + '</g>')
    torso.append(f'<g transform="translate(118 -300) rotate({_n(-10 - arm_sway)})">'
                 + _r(-23, 0, 46, 196, rx=23, fill="url(#williamBody)") + '</g>')

    # ---------------- crimson royal robe ----------------
    torso.append(_p("M-124 -138 Q-136 -262 -92 -308 Q-44 -344 0 -344 Q44 -344 92 -308 "
                    "Q136 -262 124 -138 Q66 -112 0 -112 Q-66 -112 -124 -138 Z",
                    fill="url(#robeGrad)", stroke=CRIMSON_STROKE, sw=5))
    # robe centre split + folds
    torso.append(_p("M0 -252 L0 -116", stroke="#6E1414", sw=6, op=0.85))
    torso.append(_p("M-62 -292 Q-74 -210 -66 -128", stroke="#B91C1C", sw=6, op=0.6))
    torso.append(_p("M62 -292 Q74 -210 66 -128", stroke="#B91C1C", sw=6, op=0.6))
    # gold hem + collar trim
    torso.append(_p("M-122 -140 Q0 -114 122 -140", stroke="url(#goldGrad)", sw=8))
    torso.append(_p("M-30 -338 Q0 -320 30 -338", stroke="url(#goldGrad)", sw=7))
    # V opening showing the pale body
    torso.append(_p("M0 -300 L-44 -322 L0 -230 L44 -322 Z", fill="url(#williamBody)"))

    # ---------------- ornate sealer clasp at the throat ----------------
    clasp = []
    clasp.append(_c(0, -322, 30, fill="url(#goldGrad)", stroke=AMBER_DEEP, sw=4))
    clasp.append(_c(0, -322, 21, fill=AMBER_DEEP))
    clasp.append(_c(0, -322, 21, fill="none", stroke=AMBER, sw=4))
    for i in range(8):
        a = i * math.pi / 4
        clasp.append(_c(math.cos(a) * 25.5, -322 + math.sin(a) * 25.5, 3.6, fill="#FDE68A"))
    clasp.append(_c(0, -322, 10, fill=CRIMSON))
    clasp.append(_c(-3, -325, 3.4, fill="#FCA5A5", op=0.9))
    torso.append("".join(clasp))

    # ---------------- head + face ----------------
    head = []
    head_tilt = -2.0 * lean + _wave(t, 0.37) * 1.6 + 10.0 * dead
    head.append(f'<g transform="rotate({_n(head_tilt)} 0 -330)">')
    head.append(_c(0, -424, 66, fill="url(#williamBody)"))
    # crown (animated separately for the slam)
    crown = []
    crown.append(_p("M-80 -520 L-80 -572 L-46 -544 L-30 -620 L-11 -566 L0 -640 "
                    "L11 -566 L30 -620 L46 -544 L80 -572 L80 -520 Z", fill="url(#goldGrad)"))
    crown.append(_p("M-80 -520 L-80 -572 L-46 -544 L-30 -620 L-11 -566 L0 -640 L11 -566 "
                    "L30 -620 L46 -544 L80 -572 L80 -520 Z", stroke=AMBER_DEEP, sw=5))
    crown.append(_r(-84, -524, 168, 34, rx=8, fill="url(#goldGrad)", stroke=AMBER_DEEP, sw=4))
    for i, px in enumerate((-64, -32, 0, 32, 64)):
        crown.append(_c(px, -507, 6.4, fill="#FFFBEB" if i % 2 else "#FDE68A"))
    # ruby accents on the peaks
    for px, py in ((-30, -604), (0, -624), (30, -604), (-76, -558), (76, -558)):
        crown.append(_c(px, py, 7.2, fill=CRIMSON))
        crown.append(_c(px - 2, py - 2, 2.6, fill="#FCA5A5", op=0.9))
    head.append(f'<g transform="translate(0 {_n(crown_dy)}) rotate({_n(crown_rot)} 0 -520)">'
                + "".join(crown) + '</g>')

    # brows: regal/angry by default, shocked raises them
    brow_y = -462 - 16 * shock
    if shock > 0.4:
        head.append(_p(f"M-42 {_n(brow_y)} Q-26 {_n(brow_y - 12)} -10 {_n(brow_y)}",
                       stroke="#0B0E14", sw=8))
        head.append(_p(f"M42 {_n(brow_y)} Q26 {_n(brow_y - 12)} 10 {_n(brow_y)}",
                       stroke="#0B0E14", sw=8))
    else:
        head.append(_p("M-44 -452 L-10 -440", stroke="#0B0E14", sw=10))
        head.append(_p("M44 -452 L10 -440", stroke="#0B0E14", sw=10))
    # eyes
    eye_ry = 20 - 6 * shock
    for sx in (-26, 26):
        head.append(_e(sx, -428, 15, eye_ry, fill="#0B0E14"))
        if dead < 0.5:
            head.append(_p(f"M{_n(sx - 10)} -428 q10 -8 20 0", stroke="#0B0E14", sw=7))
    # nose + mouth
    head.append(_p("M0 -420 L-7 -400 L7 -400 Z", fill="#B6C0CD", op=0.85))
    if shock > 0.4:
        head.append(_e(0, -372, 22, 26 + 6 * shock, fill="#0B0E14"))
        head.append(_r(-13, -392, 26, 8, rx=3, fill=PALE_TOP))
    elif dead > 0.5:
        head.append(_r(-18, -376, 36, 9, rx=4, fill="#0B0E14"))
    else:
        head.append(_p("M-26 -378 Q0 -362 26 -378", stroke="#0B0E14", sw=9))
        head.append(_p("M-18 -374 L18 -374", stroke="#0B0E14", sw=6, op=0.35))
    head.append('</g>')

    g.append(f'<g transform="translate(0 {_n(bob)})">{"".join(torso)}{"".join(head)}</g>')
    return "".join(g)


# --------------------------------------------------------------------------- #
# THE WARHORSE - obsidian rearing silhouette, charcoal rim light, white almond
# eye, pale hooves, red caparison + bridle, gold buckles, high-pommel war saddle
# --------------------------------------------------------------------------- #
def rig_horse(t: float, rear: float = 1.0, dust: bool = False) -> str:
    """Obsidian rearing warhorse, facing right. Origin = hind hooves on ground.

    Bounding box is roughly x -380..500, y 0..-750 (muzzle up-right), so the
    whole animal fits inside a 900x760 box at scale 1.
    """
    g = []
    body = HORSE_BODY
    rim = HORSE_RIM
    mane_sway = _wave(t, 1.15) * 7.0
    tail_sway = _wave(t, 0.85) * 12.0
    bob = _wave(t, 0.57) * 5.0

    g.append(f'<g transform="translate(0 {_n(bob * 0.4)})">')

    # ---------------- tail (flowing plume) ----------------
    g.append(_p(f"M-238 -398 Q{_n(-330 - tail_sway)} -448 {_n(-372 - tail_sway)} -344 "
                f"Q{_n(-404 - tail_sway)} -258 {_n(-326 - tail_sway * 0.5)} -196 "
                f"Q{_n(-364 - tail_sway * 0.5)} -268 {_n(-316 - tail_sway * 0.35)} -334 "
                f"Q-286 -392 -238 -398 Z", fill=body, stroke=rim, sw=6))
    g.append(_p(f"M-250 -388 Q{_n(-312 - tail_sway)} -420 {_n(-348 - tail_sway)} -330",
                stroke=rim, sw=4, op=0.8))

    # ---------------- hind legs (planted, bearing the rear) ----------------
    # far hind leg
    g.append(_p("M-132 -322 Q-158 -232 -140 -140 L-102 -140 Q-114 -232 -94 -322 Z",
                fill=body, stroke=rim, sw=6))
    g.append(_p("M-140 -152 L-102 -152 L-112 -16 L-148 -16 Z", fill=body, stroke=rim, sw=6))
    g.append(_r(-152, -20, 46, 21, rx=7, fill=HOOF))
    # near hind leg
    g.append(_p("M-252 -334 Q-274 -240 -256 -150 L-216 -150 Q-226 -242 -206 -334 Z",
                fill=body, stroke=rim, sw=6))
    g.append(_p("M-256 -162 L-216 -162 L-226 -16 L-262 -16 Z", fill=body, stroke=rim, sw=6))
    g.append(_r(-266, -20, 46, 21, rx=7, fill=HOOF))
    # hocks
    g.append(_c(-240, -156, 20, fill=body, stroke=rim, sw=6))
    g.append(_c(-126, -148, 18, fill=body, stroke=rim, sw=6))

    # ---------------- barrel / rump / chest ----------------
    g.append(_p("M-266 -332 Q-292 -424 -188 -470 Q-56 -514 80 -486 Q170 -468 190 -398 "
                "Q200 -326 142 -284 Q40 -232 -104 -244 Q-212 -254 -266 -332 Z",
                fill=body, stroke=rim, sw=6))

    # ---------------- neck (tapered band, not a blob) ----------------
    g.append(_p("M30 -486 Q150 -566 244 -672 L306 -640 Q214 -548 158 -382 Q110 -420 30 -486 Z",
                fill=body, stroke=rim, sw=6))

    # ---------------- head + muzzle ----------------
    g.append(_p("M238 -678 Q298 -720 366 -704 Q412 -692 426 -656 Q450 -640 446 -608 "
                "Q440 -582 408 -580 Q370 -578 342 -602 Q298 -638 238 -678 Z",
                fill=body, stroke=rim, sw=6))
    # ear
    g.append(_p("M288 -706 Q296 -754 324 -724 Q328 -706 312 -690 Z",
                fill=body, stroke=rim, sw=6))
    # forelock
    g.append(_p(f"M300 -700 Q330 -716 360 -702 Q330 -694 306 -684 Z",
                fill=body, stroke=rim, sw=3))
    # nostril + mouth
    g.append(_c(428, -604, 7.0, fill="#0A0E15"))
    g.append(_p("M414 -584 Q440 -590 448 -604", stroke=rim, sw=3, op=0.65))

    # ---------------- arched mane along the crest ----------------
    mane = []
    for i in range(5):
        u = i / 4.0
        bx = 44 + u * 190
        by = -498 - u * 168
        tipx = bx - 54 + mane_sway * (0.5 + 0.5 * u)
        tipy = by - 46
        mane.append(f"M{_n(bx)} {_n(by)} Q{_n(tipx)} {_n(tipy - 12)} {_n(tipx)} {_n(tipy + 26)} "
                    f"Q{_n(bx - 24)} {_n(by - 14)} {_n(bx + 20)} {_n(by - 6)} Z")
    g.append(_p(" ".join(mane), fill=body, stroke=rim, sw=6))

    # ---------------- raised forelegs ----------------
    # far foreleg
    g.append(_p("M126 -372 Q202 -400 256 -386 L260 -350 Q204 -360 146 -334 Z",
                fill=body, stroke=rim, sw=6))
    g.append(_p("M250 -360 L288 -354 L276 -252 L244 -256 Z", fill=body, stroke=rim, sw=6))
    g.append(_r(236, -258, 42, 20, rx=7, fill=HOOF))
    # near foreleg
    g.append(_p("M118 -424 Q198 -456 264 -440 L270 -400 Q206 -412 136 -380 Z",
                fill=body, stroke=rim, sw=6))
    g.append(_p("M256 -412 L296 -406 L284 -296 L250 -300 Z", fill=body, stroke=rim, sw=6))
    g.append(_r(242, -302, 42, 20, rx=7, fill=HOOF))
    # knees
    g.append(_c(266, -396, 19, fill=body, stroke=rim, sw=6))
    g.append(_c(260, -346, 18, fill=body, stroke=rim, sw=6))

    # ---------------- animal eye: white almond + dark pupil ----------------
    g.append(_e(392, -648, 17, 11, fill="#FFFFFF", rot=-18))
    g.append(_c(394, -648, 6.2, fill="#05070B"))
    g.append(_c(396.5, -650.5, 2.2, fill="#FFFFFF"))
    g.append(_p("M372 -668 Q392 -682 412 -668", stroke=body, sw=6))

    # ---------------- tack ----------------
    # red caparison draped over the barrel, scalloped hem
    g.append(_p("M-236 -392 Q-206 -486 -46 -506 Q78 -518 146 -462 Q164 -384 132 -300 "
                "Q128 -326 98 -328 Q98 -298 64 -300 Q64 -330 30 -332 Q30 -302 -6 -306 "
                "Q-6 -336 -42 -336 Q-42 -306 -78 -312 Q-78 -342 -112 -340 Q-122 -368 -152 -366 "
                "Q-206 -376 -236 -392 Z",
                fill="url(#robeGrad)", stroke=CRIMSON_STROKE, sw=5))
    g.append(_p("M-218 -394 Q-40 -452 140 -420", stroke="url(#goldGrad)", sw=7, op=0.95))
    # girth strap around the barrel
    g.append(_p("M-42 -500 Q-24 -360 -46 -250", stroke=CRIMSON, sw=20))
    g.append(_p("M-42 -500 Q-24 -360 -46 -250", stroke="url(#goldGrad)", sw=4, op=0.9))
    g.append(_r(-60, -400, 34, 26, rx=6, fill="url(#goldGrad)", stroke=AMBER_DEEP, sw=3))
    # high-pommel medieval war saddle
    g.append(_p("M-104 -492 Q-64 -544 -12 -520 Q26 -500 24 -462 Q-2 -488 -42 -490 "
                "Q-82 -490 -104 -492 Z", fill="#111827", stroke=AMBER_DEEP, sw=5))
    g.append(_p("M-98 -500 Q-62 -546 -14 -522", stroke="url(#goldGrad)", sw=7))
    g.append(_p("M-140 -486 Q-72 -516 16 -500 Q-6 -474 -96 -470 Z",
                fill=CRIMSON, stroke=CRIMSON_STROKE, sw=3))
    # breastplate strap across the chest
    g.append(_p("M96 -470 Q156 -414 156 -330", stroke=CRIMSON, sw=18))
    g.append(_p("M96 -470 Q156 -414 156 -330", stroke="url(#goldGrad)", sw=4, op=0.85))
    g.append(_r(136, -420, 28, 24, rx=5, fill="url(#goldGrad)", stroke=AMBER_DEEP, sw=3))
    # bridle: noseband + cheek strap + gold bosses
    g.append(_p("M404 -678 Q438 -662 448 -628", stroke=CRIMSON, sw=14))
    g.append(_p("M318 -664 Q380 -650 430 -636", stroke=CRIMSON, sw=14))
    g.append(_c(430, -636, 12, fill="url(#goldGrad)", stroke=AMBER_DEEP, sw=3))
    g.append(_c(392, -652, 9, fill="url(#goldGrad)", stroke=AMBER_DEEP, sw=3))
    # rein trailing back to the rider
    g.append(_p("M424 -644 Q300 -704 150 -630 Q96 -592 60 -540",
                stroke=CRIMSON_DARK, sw=6, op=0.9))

    # ---------------- dust under the hooves ----------------
    if dust:
        for i in range(3):
            ph = (t * 1.4 + i * 0.33) % 1.0
            g.append(_c(-206 + i * 70 + ph * 34, -14 - ph * 52, 26 + ph * 44,
                        fill="#94A3B8", op=0.15 * (1 - ph)))

    g.append('</g>')
    return "".join(g)


# --------------------------------------------------------------------------- #
# Props
# --------------------------------------------------------------------------- #
def rig_coffin(t: float, strain: float = 0.0, crack: float = 0.0, gas: float = 0.0,
               width: float = 640.0) -> str:
    """Stone sarcophagus. Local origin = bottom centre, resting on the floor."""
    h = 210.0
    w = width
    g = []
    jig = _wave(t, 5.5) * 3.0 * strain
    g.append(f'<g transform="translate({_n(jig)} 0) rotate({_n(_wave(t, 4.2) * 1.4 * strain)})">')
    # body
    g.append(_r(-w / 2, -h + 20, w, h - 20, rx=10, fill="url(#stoneGrad)",
                stroke="#252A33", sw=6))
    # carved panel lines
    g.append(_r(-w / 2 + 26, -h + 44, w - 52, 74, rx=6, fill="#48505C", op=0.55))
    g.append(_p(f"M{-w / 2 + 40} -150 H{w / 2 - 40}", stroke="#2B313B", sw=5, op=0.8))
    g.append(_p(f"M{-w / 2 + 70} -124 H{w / 2 - 90}", stroke="#2B313B", sw=5, op=0.7))
    # lid
    g.append(_r(-w / 2 - 22, -h - 26, w + 44, 52, rx=14, fill="url(#lidGrad)",
                stroke="#2B313B", sw=6))
    g.append(_p(f"M{-w / 2 - 8} -166 H{w / 2 + 8}", stroke="#C3CBD6", sw=4, op=0.4))
    # strain cracks
    if crack > 0.01:
        for i, (cx, seed) in enumerate(((-w * 0.3, 1), (0, 2), (w * 0.28, 3))):
            seg = 5
            d = [f"M{_n(cx)} {_n(-h + 10)}"]
            for k in range(seg):
                yy = -h + 10 + k * 38
                xx = cx + (_rng("crk", i, k, seed) - 0.5) * 60
                d.append(f"L{_n(xx)} {_n(yy + 38)}")
            g.append(_p(" ".join(d), stroke="#12161D", sw=7,
                        op=min(1.0, crack * 1.6)))
    g.append('</g>')

    # green gas escaping from the lid seam
    if gas > 0.01:
        for i in range(7):
            ph = (t * 0.85 + i * 0.26) % 1.0
            gx = -w / 2 + 80 + i * (w - 160) / 6.0 + _wave(t, 0.8, i * 0.2) * 26
            gy = -h - 20 - ph * 300
            gr = 60 + ph * 150 * (0.6 + 0.4 * _rng("gas", i))
            g.append(_c(gx, gy, gr, fill="url(#gasGrad)", op=min(1.0, gas * (1 - ph * 0.85)) * 0.85))
        g.append(_e(0, -h - 6, w * 0.52, 46, fill=GAS,
                    op=min(0.55, gas * 0.55), extra='filter="url(#blurSoft)"'))
    return "".join(g)


def rig_flame(x: float, y: float, scale: float, t: float, seed: float = 0.0,
              op: float = 1.0) -> str:
    """Flickering layered flame + rising embers anchored at (x, y)."""
    s = [f'<g transform="translate({_n(x)} {_n(y)}) scale({_n(scale)})" opacity="{op:.3f}">']
    sway = _wave(t, 1.6, seed) * 12
    sway2 = _wave(t, 2.3, seed + 0.4) * 16
    h = 150 + _wave(t, 2.0, seed + 0.7) * 16
    s.append(_p(f"M0 0 Q-58 -26 {_n(-26 + sway)} {_n(-h * 0.62)} Q{_n(-16 + sway2)} {_n(-h * 0.9)} "
                f"0 {_n(-h)} Q{_n(18 + sway2)} {_n(-h * 0.86)} {_n(28 + sway)} {_n(-h * 0.58)} "
                f"Q58 -26 0 0 Z", fill="url(#flameOuter)"))
    s.append(_p(f"M0 -4 Q-34 -24 {_n(-14 + sway * 0.6)} {_n(-h * 0.42)} Q0 {_n(-h * 0.62)} "
                f"{_n(16 + sway * 0.6)} {_n(-h * 0.4)} Q34 -24 0 -4 Z", fill="#FBBF24"))
    s.append(_p(f"M0 -8 Q-16 -22 {_n(-6 + sway * 0.3)} {_n(-h * 0.24)} Q0 {_n(-h * 0.36)} "
                f"{_n(8 + sway * 0.3)} {_n(-h * 0.22)} Q16 -22 0 -8 Z", fill="#FEF3C7"))
    # embers
    for i in range(4):
        ph = (t * 1.1 + i * 0.27 + seed) % 1.0
        ex = _wave(t, 0.9, i * 0.31 + seed) * 34
        ey = -h * 0.5 - ph * 200
        s.append(_c(ex, ey, 4.5 * (1 - ph) + 1.5, fill="#FDBA74",
                    op=0.85 * (1 - ph)))
    s.append('</g>')
    return "".join(s)


def rig_candle(t: float, snuff: float = 0.0) -> str:
    """Candle on a holder; ``snuff`` 0->1 puts the flame out and trails smoke."""
    g = []
    g.append(_r(-9, -112, 18, 112, rx=6, fill="#E7E5E4"))
    g.append(_r(-9, -112, 6, 112, rx=3, fill="#FFFFFF", op=0.55))
    g.append(_p("M-42 -14 Q0 6 42 -14 L30 -30 L-30 -30 Z", fill="url(#goldGrad)"))
    g.append(_e(0, -6, 46, 12, fill=AMBER_DEEP))
    g.append(_p("M0 -112 L0 -122", stroke="#3F3F46", sw=4))
    flame = 1.0 - snuff
    if flame > 0.04:
        g.append(rig_flame(0, -118, 0.34 * flame, t, seed=3.1))
    else:
        # smoke wisp
        for i in range(3):
            ph = ((t * 0.8) + i * 0.3) % 1.0
            g.append(_p(f"M{_n(_wave(t, 1.1, i) * 16)} {_n(-132 - ph * 150)} "
                        f"q{_n(_wave(t, 1.4, i + 2) * 22)} -36 0 -64",
                        stroke="#94A3B8", sw=5, op=0.45 * (1 - ph)))
    return "".join(g)


def rig_coins(t: float, p: float, cx: float, cy: float) -> str:
    """Cash payout: coins arcing up from a hand and settling."""
    g = []
    for i in range(11):
        ang = -math.pi / 2 + (_rng("coin", i) - 0.5) * 2.1
        reach = 120 + _rng("coinr", i) * 190
        ph = _ease_out(min(1.0, p * 1.25))
        x = cx + math.cos(ang) * reach * ph
        y = cy + math.sin(ang) * reach * ph + 150 * ph * ph
        r = 13 + _rng("coinsz", i) * 6
        spin = 1.0 - abs(math.sin((t * 2.6 + i) % 1.0)) * 0.75
        g.append(_e(x, y, r * spin, r, fill="url(#goldGrad)", stroke=AMBER_DEEP, sw=3,
                    rot=(t * 190 + i * 40) % 360))
        g.append(_e(x, y, r * spin * 0.45, r * 0.5, fill="#FDE68A", op=0.75))
    return "".join(g)


def rig_servant(x: float, y: float, scale: float, t: float, carry: str = "chair",
                phase: float = 0.0) -> str:
    """Looting servant silhouette running with furniture."""
    g = [f'<g transform="translate({_n(x)} {_n(y)}) scale({_n(scale)})">']
    run = _wave(t, 2.2, phase)
    g.append(_r(-46, -236, 92, 176, rx=44, fill="#94A3B8"))
    g.append(_c(0, -288, 46, fill="#94A3B8"))
    # legs
    for i, sx in enumerate((-24.0, 24.0)):
        sw = run * 26 * (1 if i == 0 else -1)
        g.append(f'<g transform="translate({_n(sx)} -64) rotate({_n(sw)})">'
                 + _r(-15, 0, 30, 74, rx=15, fill="#94A3B8") + '</g>')
    # arms up carrying
    g.append(_r(-72 + run * 6, -260, 34, 96, rx=17, fill="#94A3B8"))
    g.append(_r(38 - run * 6, -268, 34, 100, rx=17, fill="#94A3B8"))
    if carry == "chair":
        g.append(_r(-84, -330, 168, 30, rx=8, fill="#7C8798"))
        g.append(_r(-84, -420, 30, 96, rx=8, fill="#7C8798"))
        for lx in (-72, 54):
            g.append(_r(lx, -306, 18, 52, rx=6, fill="#7C8798"))
    else:  # chest / cloth bundle
        g.append(_r(-80, -350, 160, 84, rx=10, fill="#7C8798"))
        g.append(_p("M-80 -320 H80", stroke="#5B6675", sw=8))
        g.append(_r(-16, -336, 32, 30, rx=5, fill="url(#goldGrad)"))
    g.append('</g>')
    return "".join(g)


def rig_angry_man(x: float, y: float, scale: float, t: float) -> str:
    """Landowner screaming 'that's MY land' with an accusing arm."""
    g = [f'<g transform="translate({_n(x)} {_n(y)}) scale({_n(scale)})">']
    shake = _wave(t, 4.5) * 6
    g.append(_r(-52, -250, 104, 200, rx=48, fill="#8D97A8"))
    g.append(_c(0, -310, 52, fill="#8D97A8"))
    g.append(f'<g transform="translate(52 -250) rotate({_n(-66 + shake)})">'
             + _r(-16, 0, 32, 128, rx=16, fill="#8D97A8")
             + _c(0, 128, 20, fill="#8D97A8") + '</g>')
    g.append(_r(-104, -240, 34, 104, rx=17, fill="#8D97A8"))
    g.append(_e(0, -298, 20, 24, fill="#0B0E14"))       # shouting mouth
    g.append(_p("M-24 -336 L-6 -322", stroke="#0B0E14", sw=9))
    g.append(_p("M24 -336 L6 -322", stroke="#0B0E14", sw=9))
    for i in range(2):
        ph = (t * 1.6 + i * 0.5) % 1.0
        g.append(_p(f"M{_n(120 + ph * 52)} {_n(-420 - ph * 40)} q16 -14 0 -30",
                    stroke="#E2E8F0", sw=5, op=0.7 * (1 - ph)))
    g.append('</g>')
    return "".join(g)


# --------------------------------------------------------------------------- #
# Scene dressing (baked into the static stage)
# --------------------------------------------------------------------------- #
SCENE_BADGE = {
    "crypt": "ENGLAND \u00b7 1087",
    "throne room": "ENGLAND \u00b7 1066",
    "burning town": "FRANCE \u00b7 1087",
    "dark chamber": "ROUEN \u00b7 1087",
    "funeral street": "ROUEN \u00b7 1087",
}


def _pill(cx: float, cy: float, text: str, fill: str = AMBER,
          color: str = "#0B0E14", size: float = 34.0) -> str:
    w = 26 + len(text) * size * 0.62
    out = [_r(cx - w / 2, cy - size * 0.92, w, size * 1.84, rx=size * 0.92, fill=fill)]
    out.append(_t(cx, cy + size * 0.34, text, size, color, SANS, "800"))
    return "".join(out)


DOT_PHASES = 16
DOT_RATE = 1.25          # radians/second of twinkle
_DOT_CACHE: list[Image.Image] = []


def _dots_layer(t: float) -> str:
    """Animated dot-matrix 'starfield' in the @cryothum style (vector source)."""
    out = []
    for row in range(26):
        for col in range(15):
            x = 54 + col * 70.0
            y = 96 + row * 70.0
            ph = x * 0.0131 + y * 0.0207
            op = 0.045 + 0.115 * max(0.0, math.sin(ph + t * 1.25)) ** 2
            r = 2.2 + 0.9 * max(0.0, math.sin(ph * 1.7 + t * 0.7))
            out.append(f'<circle cx="{_n(x)}" cy="{_n(y)}" r="{_n(r)}" '
                       f'fill="#9EC5FF" opacity="{op:.3f}"/>')
    return "".join(out)


def _dots_images() -> list[Image.Image]:
    """Pre-rasterised twinkle phases (composited per frame, keeps 24fps cheap)."""
    if not _DOT_CACHE:
        import io
        for k in range(DOT_PHASES):
            tph = (2 * math.pi / DOT_RATE) * (k / DOT_PHASES)
            svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
                   f'viewBox="0 0 {W} {H}">{_dots_layer(tph)}</svg>')
            png = cairosvg.svg2png(bytestring=svg.encode("utf-8"),
                                   output_width=W, output_height=H)
            _DOT_CACHE.append(Image.open(io.BytesIO(png)).convert("RGBA"))
    return _DOT_CACHE


def _dots_image(t: float) -> Image.Image:
    layers = _dots_images()
    k = int((t % (2 * math.pi / DOT_RATE)) / (2 * math.pi / DOT_RATE) * DOT_PHASES)
    return layers[k % DOT_PHASES]


def _stage(scene: str) -> str:
    """Static stage furniture drawn behind the cast (coordinates in 1080x1920)."""
    s = []
    key = (scene or "crypt").strip().lower()

    if key == "crypt":
        # stone arch + two pillars + hanging cobwebs
        s.append(_p("M60 1520 L60 560 Q540 300 1020 560 L1020 1520 Z",
                    fill="#0E1218", stroke="#20262F", sw=8))
        s.append(_p("M150 1520 L150 620 Q540 400 930 620 L930 1520", stroke="#1A2028", sw=10))
        for px in (90, 950):
            s.append(_r(px, 600, 40, 920, fill="#151A21", stroke="#242B35", sw=3))
        for i in range(4):
            yy = 700 + i * 200
            s.append(_p(f"M84 {yy} H136", stroke="#252C36", sw=8, op=0.8))
            s.append(_p(f"M944 {yy} H996", stroke="#252C36", sw=8, op=0.8))
        # cobweb
        s.append(_p("M150 640 Q250 700 300 640 M150 740 Q270 780 330 700 "
                    "M150 640 Q200 760 150 860", stroke="#2A323D", sw=3, op=0.55))
        s.append(_p("M930 640 Q830 700 780 640", stroke="#2A323D", sw=3, op=0.4))
    elif key == "throne room":
        # stone dais, hanging banners, throne back
        s.append(_r(0, 1300, 1080, 230, fill="#10141A"))
        s.append(_r(150, 1180, 780, 130, rx=8, fill="#161B23", stroke="#242B35", sw=4))
        s.append(_p("M360 1180 V520 Q540 360 720 520 V1180 Z", fill="#1A2029",
                    stroke="url(#goldGrad)", sw=10))
        s.append(_p("M410 1130 V560 Q540 430 670 560 V1130 Z", fill="#141A22"))
        for bx in (120, 830):
            s.append(_p(f"M{bx} 300 h130 v520 l-65 70 l-65 -70 Z",
                        fill=CRIMSON_DARK, stroke="#5B1414", sw=5, op=0.9))
            s.append(_c(bx + 65, 520, 34, fill="url(#goldGrad)", op=0.9))
            s.append(_p(f"M{bx} 300 h130", stroke="url(#goldGrad)", sw=10))
        for i in range(3):
            yy = 380 + i * 150
            s.append(_p(f"M200 {yy} v90 M880 {yy} v90", stroke="#242B35", sw=14, op=0.9))
    elif key == "burning town":
        # timbered houses silhouettes with lit windows
        for i, (hx, hw, hh) in enumerate(((60, 250, 520), (350, 300, 640), (700, 280, 470))):
            s.append(_r(hx, 1520 - hh, hw, hh, rx=6, fill="#12161D",
                        stroke="#1E242E", sw=5))
            s.append(_p(f"M{hx - 26} {1520 - hh} L{hx + hw / 2} {1520 - hh - 130} "
                        f"L{hx + hw + 26} {1520 - hh} Z", fill="#171C24",
                        stroke="#1E242E", sw=5))
            for wy in range(3):
                for wx in range(2):
                    s.append(_r(hx + 40 + wx * (hw / 2 - 20), 1520 - hh + 70 + wy * 130,
                                hw * 0.26, 70, rx=6,
                                fill="#F97316" if (i + wy + wx) % 2 else "#1E242E",
                                op=0.75 if (i + wy + wx) % 2 else 1))
    elif key == "dark chamber":
        # arched window with cold moonlight, stone floor band
        s.append(_p("M400 300 Q540 140 680 300 V760 Q540 690 400 760 Z",
                    fill="#0F1319", stroke="#242B35", sw=9))
        s.append(_p("M540 220 V740 M430 420 H650", stroke="#242B35", sw=8))
        s.append(_p("M400 760 L120 1520 H960 L680 760 Z", fill="#8EA3C0", op=0.045))
        s.append(_r(0, 1400, 1080, 130, fill="#0D1117", op=0.75))
        s.append(_p("M120 900 h120 M840 900 h120", stroke="#242B35", sw=6, op=0.5))
    elif key == "funeral street":
        # town houses + bier risers, warm firelight wash
        s.append(_r(0, 1180, 1080, 350, fill="#11151B"))
        for hx, hw, hh in ((40, 230, 420), (300, 260, 520), (600, 240, 400), (860, 230, 470)):
            s.append(_r(hx, 1520 - hh, hw, hh, rx=5, fill="#141922", stroke="#1F2530", sw=5))
            s.append(_p(f"M{hx - 22} {1520 - hh} L{hx + hw / 2} {1520 - hh - 110} "
                        f"L{hx + hw + 22} {1520 - hh} Z", fill="#181E27", stroke="#1F2530", sw=5))
        s.append(_r(360, 1120, 360, 40, rx=6, fill="#1B222C", stroke="#2A323D", sw=4))
    else:
        s.append(_p("M60 1520 L60 600 Q540 340 1020 600 L1020 1520 Z",
                    fill="#0E1218", stroke="#20262F", sw=8))
    return "".join(s)


#: Static stage cache: scene key -> PIL.Image (RGB, overscanned by PAD).
_STAGE_CACHE: dict[str, Image.Image] = {}

#: Optional dark grain texture (see scripts/cf_images.py). Purely additive.
TEXTURE: Image.Image | None = None
TEXTURE_STRENGTH = 0.34


def set_texture(path) -> bool:
    """Blend an optional grain texture over every baked stage."""
    global TEXTURE
    if not path:
        TEXTURE = None
        return False
    texture = Image.open(path).convert("RGB")
    TEXTURE = texture.resize((W + 2 * PAD, H + 2 * PAD))
    _STAGE_CACHE.clear()
    return True


def _stage_svg(scene: str) -> str:
    key = (scene or "crypt").strip().lower()
    sw, sh = W + 2 * PAD, H + 2 * PAD
    parts = [
        f'<rect width="{sw}" height="{sh}" fill="{BG_DEEP}"/>',
        # deep radial wash
        f'<ellipse cx="{sw / 2}" cy="{sh * 0.40:.0f}" rx="{sw * 0.78:.0f}" '
        f'ry="{sh * 0.46:.0f}" fill="url(#radialWash)"/>',
        # overhead spotlight cone (blurred)
        f'<g filter="url(#coneBlur)"><polygon points="{sw / 2 - 190:.0f},-160 '
        f'{sw / 2 + 190:.0f},-160 {sw * 0.90:.0f},{FLOOR_Y + PAD + 40} '
        f'{sw * 0.10:.0f},{FLOOR_Y + PAD + 40}" fill="url(#coneGrad)"/></g>',
        f'<g transform="translate({PAD} {PAD})">{_stage(key)}</g>',
        # floor slab + dashed baseline
        f'<g transform="translate({PAD} {PAD})">'
        f'<rect x="0" y="{FLOOR_Y}" width="{W}" height="{H - FLOOR_Y}" fill="url(#floorGrad)"/>'
        f'<path d="M-20 {FLOOR_Y} H{W + 20}" stroke="#3A4453" stroke-width="4" '
        f'stroke-dasharray="18 14" stroke-linecap="round"/></g>',
        # vignette
        f'<rect width="{sw}" height="{sh}" fill="url(#vignette)"/>',
        _pill(PAD + W / 2, PAD + 196, SCENE_BADGE.get(key, "ENGLAND \u00b7 1087")),
    ]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{sw}" height="{sh}" '
            f'viewBox="0 0 {sw} {sh}">{_stage_defs()}{"".join(parts)}</svg>')


def _stage_defs() -> str:
    sw, sh = W + 2 * PAD, H + 2 * PAD
    return f"""<defs>
  <radialGradient id="radialWash" cx="50%" cy="50%" r="50%">
    <stop offset="0%" stop-color="#1B2028"/>
    <stop offset="55%" stop-color="#111419"/>
    <stop offset="100%" stop-color="#06070A" stop-opacity="0"/>
  </radialGradient>
  <linearGradient id="coneGrad" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.17"/>
    <stop offset="55%" stop-color="#FFFFFF" stop-opacity="0.05"/>
    <stop offset="100%" stop-color="#FFFFFF" stop-opacity="0"/>
  </linearGradient>
  <linearGradient id="floorGrad" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#0B0E14"/>
    <stop offset="100%" stop-color="#050608"/>
  </linearGradient>
  <radialGradient id="vignette" cx="50%" cy="45%" r="72%">
    <stop offset="55%" stop-color="#000000" stop-opacity="0"/>
    <stop offset="100%" stop-color="#000000" stop-opacity="0.72"/>
  </radialGradient>
  <filter id="coneBlur" x="-30%" y="-30%" width="160%" height="160%">
    <feGaussianBlur stdDeviation="52"/>
  </filter>
</defs>"""


def background(scene: str) -> Image.Image:
    """Rasterise (and cache) the static stage for ``scene``."""
    key = (scene or "crypt").strip().lower()
    img = _STAGE_CACHE.get(key)
    if img is None:
        png = cairosvg.svg2png(bytestring=_stage_svg(key).encode("utf-8"))
        import io
        img = Image.open(io.BytesIO(png)).convert("RGB")
        if TEXTURE is not None:
            screened = ImageChops.screen(img, TEXTURE)
            img = Image.blend(img, screened, TEXTURE_STRENGTH)
        _STAGE_CACHE[key] = img
    return img


# --------------------------------------------------------------------------- #
# Shot model
# --------------------------------------------------------------------------- #
ACTION_FLAGS = {
    "shake": ("shake cam", "thud loop"),
    "sweat": ("sweat drops",),
    "lean": ("leans into frame", "leans forward", "side-eye", "leans"),
    "title": ("title",),
    "crown_slam": ("crown slams",),
    "stars": ("stars in eyes",),
    "leap": ("horse leaps", "horse"),
    "snuff": ("candle snuffs",),
    "clasped": ("hands clasped",),
    "cackle": ("cackles",),
    "looting": ("looting",),
    "flames": ("flames", "fire"),
    "coins": ("coins", "cash"),
    "measuring": ("measuring",),
    "gulp": ("gulp",),
    "narrow": ("eyes narrow",),
    "burst": ("green puff",),
    "flee": ("flee",),
    "sit": ("sits on coffin", "sits"),
    "curse": ("curse",),
}


def parse_action(action: str) -> set[str]:
    """Turn a script action tag into pose flags."""
    low = (action or "").lower()
    flags = {name for name, needles in ACTION_FLAGS.items()
             if any(n in low for n in needles)}
    if "burnt" in low or "torching" in low:
        flags.add("flames")
    return flags


def parse_subject(subject: str) -> str:
    low = (subject or "").lower()
    for key in ("coffin", "william", "servants", "angry man", "bone", "pip",
                "gravedigger"):
        if key in low:
            return key
    return "bone"


#: Per-shot stage layout. The runner builds shots; this dict lets the renderer
#: keep blocking consistent across episodes.
def render_frame(shot: dict, t: float, p: float) -> Image.Image:
    """Render one 1080x1920 frame.

    ``t``  absolute seconds since the start of the finished Short.
    ``p``  progress through the current shot, 0.0 -> 1.0.
    """
    import io

    scene = shot.get("scene", "crypt")
    subject = parse_subject(shot.get("subject", "bone"))
    flags = set(shot.get("flags") or parse_action(shot.get("action", "")))
    dur = max(0.25, float(shot.get("dur", 2.0)))
    tl = p * dur  # local time inside the shot

    # ---------------- camera shake ----------------
    shake = 0.0
    if "shake" in flags:
        amp = 9.0 * max(0.0, 1.0 - p * 0.65)
        dx = _wave(t, 7.3, 0.11) * amp
        dy = _wave(t, 5.9, 0.37) * amp * 0.7
    elif "burst" in flags:
        amp = 13.0 * max(0.0, 1.0 - p)
        dx = _wave(t, 9.1, 0.2) * amp
        dy = _wave(t, 7.7, 0.6) * amp * 0.8
    else:
        dx = _wave(t, 0.13) * 2.0
        dy = _wave(t, 0.11, 0.4) * 2.0

    fg: list[str] = []

    # ---------------- scene-wide VFX ----------------
    burning_scene = (scene or "").lower() in ("burning town", "funeral street")
    if "flames" in flags or burning_scene:
        n_flames = 6 if "flames" in flags else 4
        for i in range(n_flames):
            fx = 90 + i * (900 / max(1, n_flames - 1)) + _wave(t, 0.7, i * 0.31) * 14
            fh = 0.85 + 0.35 * _rng("fl", i)
            fg.append(rig_flame(fx, FLOOR_Y - 8, 1.25 * fh, t, seed=i * 1.7,
                                op=0.95))
        fg.append(_e(W / 2, FLOOR_Y - 60, W * 0.62, 300, fill="#F97316", op=0.13,
                     extra='filter="url(#blurHaze)"'))
        # warm wash over the whole stage so the town reads as alight
        fg.append(_e(W / 2, 900, 620, 760, fill="#F97316", op=0.06,
                     extra='filter="url(#blurHaze)"'))

    # ---------------- cast blocking ----------------
    cast: list[str] = []

    def put(rig: str, x: float, y: float, scale: float = 1.0, rot: float = 0.0,
            glow: bool = True) -> str:
        inner = f'<g filter="url(#glow)">{rig}</g>' if glow else rig
        return place(inner, x, y, scale, rot)

    if subject in ("coffin", "gravedigger"):
        # stone coffin centre stage, two gravediggers straining over it
        crack = max(0.0, min(1.0, (p - 0.35) * 2.4)) if ("burst" in flags or "strain" in flags) else 0.0
        gas = max(0.0, min(1.0, (p - 0.22) * 2.0)) if "burst" in flags else 0.0
        strain = 1.0 if ("shake" in flags or "burst" in flags) else 0.0
        cast.append(place(rig_coffin(t, strain=strain, crack=crack, gas=gas),
                          540, FLOOR_Y, 1.06))
        flee = _ease_in_out((p - 0.18) / 0.6) if "flee" in flags else 0.0
        for i, (px, sgn) in enumerate(((250, -1), (830, 1))):
            rig = rig_pip(t, mood="panic", pose="strain" if flee == 0 else "flee",
                          sweat=("sweat" in flags))
            cast.append(put(rig, px + sgn * flee * 360, FLOOR_Y,
                            1.28, rot=sgn * flee * 16))
        if "burst" in flags and p > 0.2:
            cast.append(place(rig_coffin(t, strain=0.0, crack=1.0, gas=gas),
                              540, FLOOR_Y, 1.0))

    elif subject == "william":
        crown_dy = 0.0
        crown_rot = 0.0
        if "crown_slam" in flags:
            settle = min(1.0, p / 0.30)
            e = _ease_out(settle)
            crown_dy = -520 * (1 - e)
            crown_rot = (1 - e) * -22
            if settle >= 1.0:
                bounce = math.exp(-(tl - 0.30) * 9.0) * math.sin((tl - 0.30) * 26.0)
                crown_dy += bounce * 26.0
        shock = 0.0
        if "leap" in flags:
            shock = max(0.0, min(1.0, p * 1.6))
        dead = 1.0 if "snuff" in flags and p > 0.45 else 0.0
        wy = FLOOR_Y
        if "leap" in flags:
            wy = FLOOR_Y + 26 * abs(_wave(t, 1.35))
        cast.append(put(rig_william(t, crown_dy=crown_dy, crown_rot=crown_rot,
                                    shock=shock, lean=1.0 if "lean" in flags else 0.0,
                                    dead=dead), 540, wy, 1.4))

    elif subject == "servants":
        for i in range(3):
            phase = (p * 1.35 + i * 0.34) % 1.0
            sx = -140 + phase * (W + 280)
            cast.append(place(rig_servant(sx, FLOOR_Y, 0.95 + 0.05 * (i % 2), t,
                                          carry="chair" if i % 2 else "chest",
                                          phase=i * 1.3),
                              0, 0, 1.0))
        cast.append(put(rig_william(t, shock=1.0, dead=0.3), 540, FLOOR_Y + 96, 1.05))

    elif subject == "angry man":
        cast.append(place(rig_angry_man(300, FLOOR_Y, 1.6, t), 0, 0, 1.0))
        cast.append(put(rig_william(t, crown_dy=0, dead=0.2), 812, FLOOR_Y - 130, 1.0))
        if "coins" in flags:
            cast.append(rig_coins(t, p, 420, FLOOR_Y - 300))

    else:  # bone / pip dialogue shots
        if "sit" in flags:
            cast.append(place(rig_coffin(t, strain=0.0, crack=0.0, gas=0.0),
                              540, FLOOR_Y, 1.06))
            cast.append(put(rig_bone(t, pose="sit", sit=True), 540,
                            FLOOR_Y - 208, 1.16))
        else:
            lean = _ease_out(min(1.0, p * 3.0)) if "lean" in flags else 0.0
            bx = 300 - lean * 70
            if subject == "bone":
                pose = "cackle" if "cackle" in flags else (
                    "lean" if "lean" in flags else (
                        "narrow" if "narrow" in flags else "idle"))
                cast.append(put(rig_bone(t, pose=pose), bx, FLOOR_Y, 1.34,
                                rot=-lean * 5))
                if "lean" in flags or scene in ("crypt",):
                    cast.append(put(rig_pip(t, pose="idle"), 862, FLOOR_Y, 1.12))
            else:
                pose = "measuring" if "measuring" in flags else (
                    "gulp" if "gulp" in flags else (
                        "starstruck" if "stars" in flags else "idle"))
                cast.append(put(rig_pip(t, pose=pose, mood="panic" if "shake" in flags else
                                        ("starstruck" if "stars" in flags else "neutral"),
                                        sweat=("sweat" in flags),
                                        gulp=_ease_out(min(1.0, p * 2.0)) if "gulp" in flags else 0.0),
                                672, FLOOR_Y, 1.38))
                cast.append(put(rig_bone(t, pose="idle"), 236, FLOOR_Y, 1.2))

    # ---------------- the warhorse (over the burning town) ----------------
    if "leap" in flags:
        rear = 0.55 + 0.45 * _ease_in_out(min(1.0, p * 1.5))
        hx, hy = 600, FLOOR_Y - 4
        horse_rot = -14.0 * rear
        # warm fire backlight so the obsidian silhouette always reads
        cast.append(_e(hx + 30, hy - 340, 470, 430, fill="#F97316", op=0.20,
                       extra='filter="url(#blurHaze)"'))
        cast.append(place(f'<g filter="url(#glow)">{rig_horse(t, rear=rear, dust=True)}</g>',
                          hx, hy, 1.02, rot=horse_rot))
        # rider sits ON the high-pommel saddle: hips at the saddle, legs astride
        seat_x = hx - 66
        seat_y = hy - 408
        cast.append(put(rig_william(t, shock=max(0.0, min(1.0, p * 1.8)),
                                    lean=1.0),
                        seat_x, seat_y, 0.62, rot=horse_rot * 0.7))

    # ---------------- deathbed candle ----------------
    if "snuff" in flags:
        cast.append(place(rig_candle(t, snuff=_ease_in_out(min(1.0, p * 1.25))),
                          870, FLOOR_Y - 150, 1.35))

    fg.append("".join(cast))

    # ---------------- floating gold serif title ----------------
    if "title" in flags:
        ty = 470 + _wave(t, 0.5) * 10
        op = min(1.0, p * 4.0) * min(1.0, (1.0 - p) * 6.0 + 0.2)
        fg.append(f'<g opacity="{op:.3f}">')
        fg.append(f'<g filter="url(#blurSoft)">{_t(W / 2, ty, "WILLIAM", 132, TITLE_GOLD, SERIF, "700", ls=14)}</g>')
        fg.append(_t(W / 2, ty, "WILLIAM", 132, TITLE_GOLD, SERIF, "700", ls=14,
                     stroke="#7A5A12", sw=3))
        fg.append(_t(W / 2, ty + 74, "THE KING WHO BURST", 40, "#E8D9A8", SERIF, "700", ls=8))
        fg.append('</g>')

    # ---------------- dust motes / atmosphere ----------------
    for i in range(9):
        ph = (t * 0.11 + _rng("mote", i)) % 1.0
        mx = 80 + _rng("mx", i) * 920 + _wave(t, 0.21, i * 0.2) * 40
        my = 260 + ph * 1300
        fg.append(_c(mx, my, 2.6, fill="#CBD5E1", op=0.18 * (1 - abs(ph - 0.5) * 1.6)))

    fg_svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
              f'viewBox="0 0 {W} {H}">{_defs()}'
              f'<g transform="translate({_n(dx)} {_n(dy)})">{"".join(fg)}</g></svg>')

    overlay_png = cairosvg.svg2png(bytestring=fg_svg.encode("utf-8"),
                                  output_width=W, output_height=H)
    overlay = Image.open(io.BytesIO(overlay_png)).convert("RGBA")

    bg = background(scene)
    ox = int(round(PAD + dx))
    oy = int(round(PAD + dy))
    base = bg.crop((ox, oy, ox + W, oy + H)).convert("RGBA")
    base.alpha_composite(_dots_image(t))
    base.alpha_composite(overlay)
    return base.convert("RGB")


def render_frame_to_file(shot: dict, t: float, p: float, path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    render_frame(shot, t, p).save(path)
    return str(path)


# --------------------------------------------------------------------------- #
# QA helper - render a contact sheet so designs can be eyeballed quickly
# --------------------------------------------------------------------------- #
def _qa(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    shots = [
        dict(scene="crypt", subject="two gravediggers over a stone coffin",
             action="shake cam + sweat drops", dur=3.0),
        dict(scene="crypt", subject="bone", action="leans into frame", dur=3.0),
        dict(scene="crypt", subject="bone",
             action="floating gold serif title: WILLIAM", dur=3.0),
        dict(scene="throne room", subject="william", action="crown slams down", dur=3.0),
        dict(scene="throne room", subject="pip", action="stars in eyes", dur=3.0),
        dict(scene="throne room", subject="bone", action="side-eye", dur=3.0),
        dict(scene="burning town", subject="william", action="horse leaps", dur=3.0),
        dict(scene="dark chamber", subject="william", action="candle snuffs out", dur=3.0),
        dict(scene="dark chamber", subject="pip", action="hands clasped", dur=3.0),
        dict(scene="dark chamber", subject="bone", action="cackles", dur=3.0),
        dict(scene="dark chamber", subject="servants", action="looting", dur=3.0),
        dict(scene="funeral street", subject="angry man", action="flames, coins", dur=3.0),
        dict(scene="crypt", subject="bone", action="leans forward", dur=3.0),
        dict(scene="crypt", subject="pip", action="measuring", dur=3.0),
        dict(scene="crypt", subject="pip", action="gulp", dur=3.0),
        dict(scene="crypt", subject="bone", action="eyes narrow", dur=3.0),
        dict(scene="crypt", subject="coffin", action="green puff, gravediggers flee", dur=3.0),
        dict(scene="crypt", subject="bone", action="sits on coffin", dur=3.0),
        dict(scene="crypt", subject="bone", action="coffin thud loop to line 1", dur=3.0),
    ]
    for i, shot in enumerate(shots, 1):
        for j, p in enumerate((0.15, 0.72)):
            render_frame_to_file(shot, 1.0 + i * 2.0 + p, p,
                                 outdir / f"shot{i:02d}_p{int(p * 100):02d}.png")
        print(f"shot {i:02d}  {shot['scene']:14s} {shot['subject'][:26]:26s} "
              f"{shot['action'][:44]}")
    print(f"QA frames -> {outdir}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Bone & Pip vector renderer QA")
    ap.add_argument("--qa", nargs="?", const="dist/qa", help="render a QA contact sheet")
    args = ap.parse_args()
    if args.qa:
        _qa(Path(args.qa))
    else:
        ap.print_help()

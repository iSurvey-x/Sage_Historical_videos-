"""Vector character and scene renderer for Bone & Pip Studio."""
from pathlib import Path
import math
import cairosvg

W, H = 1080, 1920

def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def character(name, x, y, scale=1.0, mood="neutral", variant="default"):
    if name == "pip":
        body = '<ellipse cx="0" cy="70" rx="100" ry="125" fill="#e8d9b6" stroke="#33251f" stroke-width="13"/><circle cx="0" cy="-65" r="105" fill="#f0dfbd" stroke="#33251f" stroke-width="13"/><ellipse cx="-38" cy="-82" rx="24" ry="34" fill="#fff"/><ellipse cx="40" cy="-82" rx="24" ry="34" fill="#fff"/><circle cx="-34" cy="-78" r="12" fill="#241c19"/><circle cx="44" cy="-78" r="12" fill="#241c19"/><path d="M-30 -20 Q0 12 35 -20" fill="none" stroke="#33251f" stroke-width="12" stroke-linecap="round"/>'
    elif name == "william":
        body = '<path d="M-105 170 L-95 -20 Q0 -105 95 -20 L105 170Z" fill="#35435a" stroke="#171a20" stroke-width="14"/><circle cy="-95" r="100" fill="#d8a47b" stroke="#241c19" stroke-width="14"/><path d="M-90 -155 Q0 -230 90 -155 L110 -100 L-110 -100Z" fill="#b68a32" stroke="#382817" stroke-width="15"/><path d="M-55 -70 L-15 -70 M20 -70 L60 -70" stroke="#211b18" stroke-width="12"/><path d="M-25 -15 Q0 5 28 -15" stroke="#44251c" stroke-width="10" fill="none"/>'
    else:
        body = '<path d="M-95 165 L-85 -10 Q-70 -95 0 -95 Q70 -95 85 -10 L95 165Z" fill="#24272b" stroke="#090b0e" stroke-width="14"/><circle cy="-110" r="115" fill="#24272b" stroke="#090b0e" stroke-width="14"/><path d="M-80 -190 L-135 -275 L-40 -220 M45 -220 L135 -280 L85 -175" fill="#24272b" stroke="#090b0e" stroke-width="13"/><ellipse cx="-42" cy="-115" rx="25" ry="32" fill="#e7b84b"/><ellipse cx="42" cy="-115" rx="25" ry="32" fill="#e7b84b"/><circle cx="-38" cy="-112" r="10" fill="#171717"/><circle cx="46" cy="-112" r="10" fill="#171717"/><path d="M-18 -60 L20 -60 L0 -30Z" fill="#111"/>'
    if mood in ("panic", "shock"):
        body += '<path d="M-35 5 Q0 55 35 5" fill="none" stroke="#241c19" stroke-width="13"/>'
    return f'<g transform="translate({x} {y}) scale({scale})">{body}</g>'

def render_frame(scene, t, output_path, variant="default"):
    bg = {"crypt":"#29252a", "throne room":"#4b2e25", "burning town":"#6c3023", "dark chamber":"#211f25", "funeral street":"#51332b"}.get(scene, "#29252a")
    elements = [f'<rect width="{W}" height="{H}" fill="{bg}"/>',
                '<path d="M0 1450 Q270 1320 540 1450 T1080 1430 V1920 H0Z" fill="#17171a"/>',
                '<circle cx="850" cy="250" r="170" fill="#d5a44c" opacity=".12"/>']
    if scene == "throne room":
        elements += ['<path d="M330 1150 V520 Q540 320 750 520 V1150Z" fill="#8d642e" stroke="#d9b66c" stroke-width="22"/>']
    if scene == "burning town":
        for i in range(7):
            xx = 100 + i*145
            elements.append(f'<path d="M{xx} 1350 l-55 -210 50 55 35 -150 30 180 45 -60 -35 185Z" fill="#e56a2e" opacity=".85"/>')
    if scene == "crypt":
        elements.append('<rect x="150" y="1380" width="780" height="220" rx="28" fill="#77716b" stroke="#171717" stroke-width="22"/>')
    if scene == "funeral street":
        elements.append('<path d="M0 1260 H1080" stroke="#d5b98a" stroke-width="20"/>')
    if "william" in scene or scene in ("throne room", "burning town", "dark chamber"):
        elements.append(character("william", 550, 1050, 1.5))
    if scene in ("crypt", "dark chamber"):
        elements.append(character("bone", 250, 1120, 1.1, "shock" if t%2 else "neutral"))
        elements.append(character("pip", 820, 1130, .85, "panic"))
    elif scene == "throne room":
        elements.append(character("pip", 250, 1150, .85))
    else:
        elements.append(character("bone", 250, 1120, 1.0))
    if variant in ("charon", "fenrir"):
        elements.append(f'<text x="540" y="280" text-anchor="middle" fill="#e5c47a" font-size="64">{esc(variant.upper())} VARIANT</text>')
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">{"".join(elements)}</svg>'
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cairosvg.svg2png(bytestring=svg.encode(), write_to=str(output_path), output_width=W, output_height=H)
    return str(output_path)

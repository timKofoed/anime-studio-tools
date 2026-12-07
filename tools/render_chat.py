#!/usr/bin/env python3
"""Render a tall chat-screen image (messenger style) from a JSON spec.

Everything is drawn at --ss x supersampling and downscaled with LANCZOS; emoji glyphs
and images are resized in premultiplied alpha (PIL 'RGBa') so no dark fringes appear
around bubbles or emoji tiles. Writes the PNG plus a layout JSON (item y positions,
reaction positions) that composite_screen.py uses for scroll targets and overlays.

Spec example:
{"width": 360, "screen_height": 760, "bg": [236,238,242], "top": 40, "bottom_pad": 760,
 "items": [
   {"image": "sad_cat.jpg", "side": "L", "width": 312, "gap_after": 325},
   {"image": "this_is_fine.jpg", "side": "L", "width": 312,
    "reactions": [{"emoji": "😂", "corner": "tr"}, {"emoji": "😂", "corner": "tl"}], "render_reactions": false},
   {"emoji": "😭", "side": "L"}, {"emoji": "👻", "side": "R"},
   {"typing": true, "side": "L"}, {"spacer": 100}]}
Sides alternate automatically when "side" is omitted. Colours: L = white bubble, R = blue.
Reactions with render_reactions=false are exported as sprites + positions only, so they
can be timed in composite_screen.py.

Example: render_chat.py spec.json -o chat_tall.png
"""
import argparse, json, os, sys
from PIL import Image, ImageDraw, ImageFont
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("spec"); ap.add_argument("-o", "--out", required=True)
ap.add_argument("--layout", help="layout JSON path (default <out>.layout.json)")
ap.add_argument("--font", default="/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf")
ap.add_argument("--ss", type=int, default=4, help="supersampling factor")
a = ap.parse_args(); S = json.load(open(a.spec)); base = os.path.dirname(os.path.abspath(a.spec))
W = S.get("width", 360); SS = a.ss; BG = tuple(S.get("bg", [236, 238, 242]))
EF = ImageFont.truetype(a.font, 109)
COL = {"L": tuple(S.get("left_color", [255, 255, 255])), "R": tuple(S.get("right_color", [64, 140, 255]))}
def emoji(ch, s):
    im = Image.new("RGBA", (160, 160), (0, 0, 0, 0)); ImageDraw.Draw(im).text((10, 10), ch, font=EF, embedded_color=True)
    return im.crop(im.getbbox()).convert("RGBa").resize((s, s), Image.LANCZOS).convert("RGBA")
def rounded(img, w, radius):
    h = round(img.height * w / img.width); im = img.convert("RGBa").resize((w, h), Image.LANCZOS).convert("RGBA")
    m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=255)
    im.putalpha(m); return im
def reaction_sprite(ch, d=52):
    r = Image.new("RGBA", (d * SS, d * SS), (0, 0, 0, 0)); ImageDraw.Draw(r).ellipse([0, 0, d * SS - 1, d * SS - 1], fill=(255, 255, 255, 255))
    r.alpha_composite(emoji(ch, int(d * SS * 0.77)), (int(d * SS * 0.115),) * 2)
    return r.convert("RGBa").resize((d, d), Image.LANCZOS).convert("RGBA")
# layout pass (1x units)
y = S.get("top", 40); side = "L"; lay = []
for it in S["items"]:
    if "spacer" in it: y += it["spacer"]; continue
    sd = it.get("side", side); side = "R" if sd == "L" else "L"
    if "emoji" in it: w, h = it.get("bubble", [150, 120])
    elif "image" in it:
        im = Image.open(os.path.join(base, it["image"])); w = it.get("width", 312); h = round(im.height * w / im.width)
    elif it.get("typing"): w, h = 96, 52
    x = 24 if sd == "L" else W - 24 - w
    lay.append(dict(it, side=sd, x=x, y=y, w=w, h=h)); y += h + it.get("gap_after", S.get("gap", 20))
H = y + S.get("bottom_pad", S.get("screen_height", 760))
big = Image.new("RGBA", (W * SS, H * SS), BG + (255,)); d = ImageDraw.Draw(big); sprites = []
for L in lay:
    x, y, w, h = (v * SS for v in (L["x"], L["y"], L["w"], L["h"]))
    if "emoji" in L:
        d.rounded_rectangle([x, y, x + w - 1, y + h - 1], radius=34 * SS, fill=COL[L["side"]] + (255,))
        es = int(min(w, h) * 0.75 / SS) * SS; big.alpha_composite(emoji(L["emoji"], es), (x + (w - es) // 2, y + (h - es) // 2))
    elif "image" in L:
        big.alpha_composite(rounded(Image.open(os.path.join(base, L["image"])), w, L.get("radius", 26) * SS), (x, y))
    elif L.get("typing"):
        d.rounded_rectangle([x, y, x + w - 1, y + h - 1], radius=26 * SS, fill=(214, 217, 224, 255))
        for k in range(3): cx = x + (22 + k * 24) * SS; d.ellipse([cx - 7 * SS, y + 19 * SS, cx + 7 * SS, y + 33 * SS], fill=(140, 140, 148, 255))
    for k, r in enumerate(L.get("reactions", [])):
        c = r.get("corner", "tr"); rx = L["x"] + (L["w"] - 34 if "r" in c else -14) if c != "bm" else L["x"] + L["w"] // 2 - 26
        ry = L["y"] - 20 if c.startswith("t") else L["y"] + L["h"] - 30
        if "dx" in r: rx += r["dx"]
        spr = reaction_sprite(r.get("emoji", "😂"))
        if L.get("render_reactions", True): big.alpha_composite(spr.resize((52 * SS, 52 * SS), Image.LANCZOS), (rx * SS, ry * SS))
        p = os.path.splitext(a.out)[0] + f"_react_{len(sprites)}.png"; spr.save(p)
        sprites.append(dict(sprite=p, x=rx, y=ry, item=lay.index(L), index=k))
out = big.convert("RGB").resize((W, H), Image.LANCZOS); out.save(a.out)
lp = a.layout or os.path.splitext(a.out)[0] + ".layout.json"
json.dump(dict(width=W, height=H, items=[{k: v for k, v in L.items() if k != "reactions"} for L in lay], reactions=sprites), open(lp, "w"), indent=1, ensure_ascii=False)
print(f"{a.out}: {W}x{H}, {len(lay)} items, {len(sprites)} reaction sprites; layout -> {lp}")

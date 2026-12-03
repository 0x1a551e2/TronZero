"""render_charts.py — High-DPI dark comparison charts including TronZero (AVX-512).

Produces:
  1. chart1_cost_lines_ms.png  (2160 x 960) — Cost / Code Lines / Avg ms vs Total Score
  2. chart2_2010_story.png     (2160 x 1140) — 2010 Google AI Challenge Comparison + TronZero

Example:
  python src/render_charts.py --avatars_dir /path/to/meow-ai-arena/tron/renderer/assets/avatars --out_dir charts
"""
import argparse
import math
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_BOLD_CANDIDATES = [
    os.path.join(os.environ.get("WINDIR", ""), "Fonts", "msyhbd.ttc"),
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]
FONT_REG_CANDIDATES = [
    os.path.join(os.environ.get("WINDIR", ""), "Fonts", "msyh.ttc"),
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]

_font_bold_path = None
_font_reg_path = None
_fcache = {}


def init_fonts(custom_bold=None, custom_reg=None):
    global _font_bold_path, _font_reg_path
    if custom_bold and os.path.isfile(custom_bold):
        _font_bold_path = custom_bold
    else:
        for p in FONT_BOLD_CANDIDATES:
            if p and os.path.isfile(p):
                _font_bold_path = p
                break
    if custom_reg and os.path.isfile(custom_reg):
        _font_reg_path = custom_reg
    else:
        for p in FONT_REG_CANDIDATES:
            if p and os.path.isfile(p):
                _font_reg_path = p
                break
    if not _font_bold_path:
        _font_bold_path = _font_reg_path
    if not _font_reg_path:
        _font_reg_path = _font_bold_path
    if not _font_bold_path:
        raise FileNotFoundError("No CJK font found. Pass --font_bold / --font_reg.")


def fnt(size, bold=True):
    key = (size, bold)
    if key not in _fcache:
        _fcache[key] = ImageFont.truetype(_font_bold_path if bold else _font_reg_path, size)
    return _fcache[key]


PALETTE = {
    "Astra":        (100, 205, 130),
    "DeepSeek":     (70, 140, 255),
    "Mistral":      (255, 115, 0),
    "LongCat":      (255, 205, 0),
    "Doubao":       (250, 120, 150),
    "Step":         (0, 210, 210),
    "Pangu":        (225, 30, 45),
    "Hunyuan":      (215, 70, 215),
    "Qwen27B":      (135, 115, 250),
    "Mercury":      (0, 235, 60),
    "Wenxin":       (150, 220, 50),
    "Dots":         (245, 245, 245),
    "TronZero":     (0, 238, 255),
    "TronZeroPure": (125, 210, 255),
}

AVATAR_FILE = {
    "Astra": "Astra.png", "DeepSeek": "DeepSeek.png", "Mistral": "Mistral.png",
    "LongCat": "龙猫.png", "Doubao": "豆包.png", "Step": "阶跃.png",
    "Pangu": "盘古.png", "Hunyuan": "混元.png", "Qwen27B": "千问.png",
    "Mercury": "Mercury.png", "Wenxin": "文心.png", "Dots": "dots.png",
}

DISPLAY_NAME = {
    "Astra": "Astra", "DeepSeek": "DeepSeek", "Mistral": "Mistral",
    "LongCat": "龙猫", "Doubao": "豆包", "Step": "阶跃",
    "Pangu": "盘古", "Hunyuan": "混元", "Qwen27B": "千问 27B",
    "Mercury": "Mercury", "Wenxin": "文心", "Dots": "dots",
    "TronZero": "TronZero (AVX-512)",
    "TronZeroPure": "TronZero (纯网络)",
}


def make_tronzero_badge(px: int, pure: bool = False) -> Image.Image:
    S = px * 4
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse([0, 0, S - 1, S - 1], fill=(10, 22, 38, 255))
    ring_col = (120, 210, 255, 255) if pure else (0, 238, 255, 255)
    accent = (180, 235, 255, 255) if pure else (255, 215, 90, 255)
    cx, cy = S / 2, S / 2
    r_in = S * 0.34
    pts = [(cx + r_in * math.cos(a), cy + r_in * math.sin(a)) for a in [i * math.pi / 3 - math.pi / 6 for i in range(6)]]
    for i in range(6):
        d.line([pts[i], pts[(i + 1) % 6]], fill=(ring_col[0], ring_col[1], ring_col[2], 95), width=max(2, S // 42))
        d.line([pts[i], (cx, cy)], fill=(ring_col[0], ring_col[1], ring_col[2], 55), width=max(2, S // 56))
    for px0, py0 in pts:
        nr = S * 0.042
        d.ellipse([px0 - nr, py0 - nr, px0 + nr, py0 + nr], fill=ring_col)
    txt = "NN" if pure else "TZ"
    d.text((cx, cy - S * 0.02), txt, font=fnt(int(S * 0.40), bold=True), fill=accent, anchor="mm")
    return im.resize((px, px), Image.LANCZOS)


def make_fallback_badge(key: str, px: int) -> Image.Image:
    S = px * 4
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    col = PALETTE[key]
    bg = tuple(int(c * 0.5 + b * 0.5) for c, b in zip(col, (18, 24, 38))) + (255,)
    d.ellipse([0, 0, S - 1, S - 1], fill=bg)
    ch = DISPLAY_NAME[key][0].upper()
    d.text((S / 2, S / 2), ch, font=fnt(int(S * 0.45), bold=True), fill=(255, 255, 255, 255), anchor="mm")
    return im.resize((px, px), Image.LANCZOS)


def make_avatar_circle(key: str, radius: int, avatar_dir: Path | None, dashed: bool = False, glow: bool = False) -> Image.Image:
    pad = int(radius * 0.7) if glow else int(radius * 0.28)
    size = (radius + pad) * 2
    cx = cy = radius + pad
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    col = PALETTE[key]

    if glow:
        g_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        gd = ImageDraw.Draw(g_layer)
        r_g = radius + max(4, radius // 4)
        gd.ellipse([cx - r_g, cy - r_g, cx + r_g, cy + r_g], fill=(col[0], col[1], col[2], 125))
        g_layer = g_layer.filter(ImageFilter.GaussianBlur(radius=max(4, radius // 3)))
        canvas = Image.alpha_composite(canvas, g_layer)

    inner_d = int((radius - max(3, radius * 0.14)) * 2)
    if key in ("TronZero", "TronZeroPure"):
        portrait = make_tronzero_badge(inner_d, pure=(key == "TronZeroPure"))
    elif avatar_dir and key in AVATAR_FILE and (avatar_dir / AVATAR_FILE[key]).is_file():
        src = Image.open(avatar_dir / AVATAR_FILE[key]).convert("RGBA").resize((inner_d, inner_d), Image.LANCZOS)
        mask = Image.new("L", (inner_d * 4, inner_d * 4), 0)
        ImageDraw.Draw(mask).ellipse([0, 0, inner_d * 4 - 1, inner_d * 4 - 1], fill=255)
        mask = mask.resize((inner_d, inner_d), Image.LANCZOS)
        bg_c = Image.new("RGBA", (inner_d, inner_d), (20, 26, 40, 255))
        bg_c.paste(src, (0, 0), src)
        bg_c.putalpha(mask)
        portrait = bg_c
    else:
        portrait = make_fallback_badge(key, inner_d)

    canvas.alpha_composite(portrait, (cx - inner_d // 2, cy - inner_d // 2))

    ring_s = size * 4
    ring_im = Image.new("RGBA", (ring_s, ring_s), (0, 0, 0, 0))
    rd = ImageDraw.Draw(ring_im)
    rcx = rcy = cx * 4
    rr = radius * 4
    rw = max(10, int(radius * 0.17 * 4))
    if not dashed:
        rd.ellipse([rcx - rr, rcy - rr, rcx + rr, rcy + rr], outline=(*col, 255), width=rw)
    else:
        for i in range(12):
            a0 = i * 30
            rd.arc([rcx - rr, rcy - rr, rcx + rr, rcy + rr], start=a0, end=a0 + 18, fill=(*col, 245), width=rw)
    ring_im = ring_im.resize((size, size), Image.LANCZOS)
    canvas = Image.alpha_composite(canvas, ring_im)
    return canvas


def draw_text_outline(draw: ImageDraw.ImageDraw, pos, text, font, fill, outline=(10, 14, 24, 220), anchor="lm", stroke=3):
    draw.text(pos, text, font=font, fill=fill, anchor=anchor, stroke_width=stroke, stroke_fill=outline)


def paste_centered(base: Image.Image, patch: Image.Image, cx: float, cy: float):
    base.alpha_composite(patch, (int(round(cx - patch.width / 2)), int(round(cy - patch.height / 2))))


def render_chart1(avatar_dir: Path | None, out_dir: Path):
    W, H = 2160, 960
    img = Image.new("RGBA", (W, H), (14, 18, 29, 255))
    d = ImageDraw.Draw(img)

    for y in range(H):
        t = y / H
        d.line([(0, y), (W, y)], fill=(int(14 + 4 * t), int(18 + 5 * t), int(29 + 7 * t), 255))

    DATA = {
        "TronZero":     dict(score=458.8, usd=7.21,  lines=1700, ms=24.55),
        "Astra":        dict(score=313.0, usd=13.0,  lines=253,  ms=17.2),
        "TronZeroPure": dict(score=167.5, usd=7.21,  lines=1050, ms=0.033),
        "DeepSeek":     dict(score=128.0, usd=0.144, lines=514,  ms=24.5),
        "Mistral":      dict(score=120.0, usd=1.54,  lines=431,  ms=19.9),
        "LongCat":      dict(score=13.0,  usd=0.23,  lines=276,  ms=16.1),
        "Doubao":       dict(score=0.0,   usd=1.39,  lines=776,  ms=11.0),
        "Step":         dict(score=-9.0,  usd=2.54,  lines=565,  ms=11.1),
        "Pangu":        dict(score=-193.0,usd=0.76,  lines=218,  ms=0.1),
        "Hunyuan":      dict(score=-221.0,usd=0.54,  lines=504,  ms=24.4),
        "Qwen27B":      dict(score=-265.0,usd=1.51,  lines=746,  ms=10.3),
        "Mercury":      dict(score=-276.0,usd=0.17,  lines=371,  ms=9.6),
        "Wenxin":       dict(score=-276.0,usd=0.74,  lines=131,  ms=0.1),
        "Dots":         dict(score=-408.0,usd=None,  lines=116,  ms=0.2),
    }

    margin_x, gap_x, top_y, bot_y = 28, 24, 26, H - 56
    card_w = (W - 2 * margin_x - 2 * gap_x) // 3
    card_h = bot_y - top_y
    y_min, y_max = -475.0, 520.0
    y_ticks = [-400, -200, 0, 200, 400]

    panels = [
        dict(
            title="花了多少钱", xlabel="美元（对数轴）", field="usd", log=True,
            xmin=0.075, xmax=32.0, xticks=[(0.1, "$0.1"), (1.0, "$1"), (10.0, "$10")], ylabel=True,
            label_offsets={
                "TronZero": (-34, -8, "rm"), "TronZeroPure": (-32, -6, "rm"), "Astra": (-32, 0, "rm"),
                "DeepSeek": (32, -8, "lm"), "Mistral": (32, -4, "lm"), "LongCat": (32, 0, "lm"),
                "Doubao": (-28, 22, "rm"), "Step": (30, 0, "lm"), "Pangu": (30, -8, "lm"),
                "Hunyuan": (-30, -10, "rm"), "Qwen27B": (30, 6, "lm"), "Wenxin": (-28, 12, "rm"),
                "Mercury": (0, 34, "mt"),
            },
        ),
        dict(
            title="写了多少行", xlabel="代码行数（TronZero 计 C++ 逻辑行，另嵌 57K 权重）", field="lines", log=False,
            xmin=0.0, xmax=1880.0, xticks=[(0, "0"), (400, "400"), (800, "800"), (1200, "1200"), (1600, "1600")], ylabel=False,
            label_offsets={
                "TronZero": (-34, 0, "rm"), "TronZeroPure": (32, 0, "lm"), "Astra": (32, 0, "lm"),
                "DeepSeek": (30, -14, "lm"), "Mistral": (-30, 4, "rm"), "LongCat": (30, 0, "lm"),
                "Doubao": (30, 0, "lm"), "Step": (0, 32, "mt"), "Pangu": (0, -32, "mb"),
                "Hunyuan": (30, -8, "lm"), "Qwen27B": (30, 4, "lm"), "Mercury": (0, 34, "mt"),
                "Wenxin": (0, 34, "mt"), "Dots": (30, 0, "lm"),
            },
        ),
        dict(
            title="每一步算多少毫秒", xlabel="每步平均毫秒（对数轴）", field="ms", log=True,
            xmin=0.018, xmax=65.0, xticks=[(0.03, "0.03"), (0.1, "0.1"), (1.0, "1"), (10.0, "10")], ylabel=False,
            label_offsets={
                "TronZero": (-34, 0, "rm"), "TronZeroPure": (32, 0, "lm"), "Astra": (-32, 0, "rm"),
                "DeepSeek": (0, -34, "mb"), "Mistral": (-34, -8, "rm"), "LongCat": (28, 12, "lm"),
                "Doubao": (-30, 8, "rm"), "Step": (28, 22, "lm"), "Pangu": (30, -4, "lm"),
                "Hunyuan": (-28, -14, "rm"), "Qwen27B": (-32, -8, "rm"), "Mercury": (0, 34, "mt"),
                "Wenxin": (30, 4, "lm"), "Dots": (30, 0, "lm"),
            },
        ),
    ]

    draw_order = ["Dots", "Wenxin", "Mercury", "Qwen27B", "Hunyuan", "Pangu",
                  "Step", "Doubao", "LongCat", "Mistral", "DeepSeek", "Astra",
                  "TronZeroPure", "TronZero"]

    for idx, p in enumerate(panels):
        cx0 = margin_x + idx * (card_w + gap_x)
        cy0, cx1, cy1 = top_y, cx0 + card_w, top_y + card_h
        d.rounded_rectangle([cx0, cy0, cx1, cy1], radius=18, fill=(21, 27, 42, 245), outline=(48, 58, 84, 255), width=2)
        d.text((cx0 + 34, cy0 + 26), p["title"], font=fnt(34, bold=True), fill=(238, 242, 250, 255))

        px0, px1 = cx0 + (110 if p["ylabel"] else 86), cx1 - 38
        py0, py1 = cy0 + 92, cy1 - 86

        def map_x(val):
            if p["log"]:
                t = (math.log10(val) - math.log10(p["xmin"])) / (math.log10(p["xmax"]) - math.log10(p["xmin"]))
            else:
                t = (val - p["xmin"]) / (p["xmax"] - p["xmin"])
            return px0 + t * (px1 - px0)

        def map_y(score):
            return py1 - (score - y_min) / (y_max - y_min) * (py1 - py0)

        for yt in y_ticks:
            yy = map_y(yt)
            d.line([(px0, yy), (px1, yy)], fill=(52, 64, 92, 255) if yt == 0 else (34, 42, 62, 255), width=2 if yt == 0 else 1)
            d.text((px0 - 14, yy), str(yt), font=fnt(20, bold=False), fill=(138, 150, 175, 255), anchor="rm")

        for xv, xl in p["xticks"]:
            xx = map_x(xv)
            d.line([(xx, py0), (xx, py1)], fill=(34, 42, 62, 255), width=1)
            d.text((xx, py1 + 14), xl, font=fnt(20, bold=False), fill=(138, 150, 175, 255), anchor="mt")

        y_sp = map_y(324.0)
        for sx in range(int(px0), int(px1), 16):
            d.line([(sx, y_sp), (min(sx + 8, int(px1)), y_sp)], fill=(176, 142, 104, 130), width=2)
        if idx == 0:
            d.text((px0 + 8, y_sp - 8), "强档陪练线 +324", font=fnt(17, bold=False), fill=(196, 164, 124, 210), anchor="lb")

        d.line([(px0, py0), (px0, py1)], fill=(86, 100, 130, 255), width=2)
        d.line([(px0, py1), (px1, py1)], fill=(86, 100, 130, 255), width=2)
        d.text(((px0 + px1) / 2, cy1 - 24), p["xlabel"], font=fnt(20 if idx != 1 else 18, bold=False), fill=(165, 176, 198, 255), anchor="mm")
        if p["ylabel"]:
            d.text((cx0 + 30, (py0 + py1) / 2 - 14), "总", font=fnt(24, bold=False), fill=(165, 176, 198, 255), anchor="mm")
            d.text((cx0 + 30, (py0 + py1) / 2 + 16), "分", font=fnt(24, bold=False), fill=(165, 176, 198, 255), anchor="mm")

        coords = {}
        for k in draw_order:
            val = DATA[k][p["field"]]
            if val is None:
                continue
            xx, yy = map_x(val), map_y(DATA[k]["score"])
            if idx == 2 and k == "Doubao": xx -= 6; yy += 2
            elif idx == 2 and k == "Step": xx += 7; yy += 4
            elif idx == 2 and k == "Mistral": xx += 4; yy += 4
            elif idx == 2 and k == "DeepSeek": xx -= 4; yy -= 4
            coords[k] = (xx, yy)
            is_tz, is_tzp = (k == "TronZero"), (k == "TronZeroPure")
            rad = 26 if is_tz else (23 if is_tzp else 22)
            paste_centered(img, make_avatar_circle(k, rad, avatar_dir, dashed=is_tzp, glow=(is_tz or is_tzp)), xx, yy)

        for k in draw_order:
            if k not in coords:
                continue
            xx, yy = coords[k]
            dx, dy, anch = p["label_offsets"][k]
            is_tz, is_tzp = (k == "TronZero"), (k == "TronZeroPure")
            if is_tz:
                lbl = "TronZero (+459)" if idx == 0 else ("TronZero (1700行)" if idx == 1 else "TronZero (24.6ms)")
                tcol, tf = (120, 248, 255, 255), fnt(23, bold=True)
            elif is_tzp:
                lbl = "TronZero 纯网络 (+168)" if idx == 0 else ("纯网络 (1050行)" if idx == 1 else "纯网络 (0.03ms)")
                tcol, tf = (160, 220, 255, 255), fnt(19, bold=True)
            else:
                lbl, tcol, tf = DISPLAY_NAME[k], (232, 238, 248, 255), fnt(21, bold=True)
            draw_text_outline(d, (xx + dx, yy + dy), lbl, tf, tcol, anchor=anch, stroke=4)

        if idx == 0:
            xx, yy = coords["TronZero"]
            draw_text_outline(d, (xx - 34, yy + 18), "$7.21", fnt(18, bold=False), (145, 215, 232, 240), anchor="rm", stroke=3)

    d.text((W / 2, H - 26),
           "数据口径：12 位 AI 选手采用官方强对手榜终场成绩（豆包 = 0）；TronZero 采用 AVX-512 版 328 局 --full 正式评测（+458.8，成本 $7.21，单步均耗 24.6ms）；纯网络版 0-ply 82 局（+167.5，0.033ms）",
           font=fnt(18, bold=False), fill=(135, 148, 172, 255), anchor="mm")

    out1 = out_dir / "chart1_cost_lines_ms.png"
    img.convert("RGB").save(out1, quality=96)
    print(f"Saved {out1} ({W}x{H})")


def render_chart2(avatar_dir: Path | None, out_dir: Path):
    W, H = 2160, 1140
    img = Image.new("RGBA", (W, H), (14, 18, 29, 255))
    d = ImageDraw.Draw(img)

    for y in range(H):
        t = y / H
        d.line([(0, y), (W, y)], fill=(int(13 + 4 * t), int(17 + 5 * t), int(28 + 6 * t), 255))

    d.rounded_rectangle([28, 18, 260, 62], radius=22, fill=(28, 30, 38, 240), outline=(218, 174, 82, 255), width=2)
    d.text((144, 40), "2010 年的故事", font=fnt(24, bold=True), fill=(242, 202, 108, 255), anchor="mm")
    d.text((284, 40), "含 TronZero (AVX-512) 1v1 实测插值对照", font=fnt(22, bold=False), fill=(120, 232, 250, 230), anchor="lm")

    card_top, card_bot = 78, H - 62
    left_box = (28, card_top, 756, card_bot)
    mid_box  = (784, card_top, 1512, card_bot)
    r_x0, r_x1 = 1544, W - 28
    ruler_y0, ruler_y1 = card_top + 126, card_bot - 36
    ORIG_MIN, ORIG_MAX = 56.0, 452.0

    def map_oy(oy):
        return ruler_y0 + (oy - ORIG_MIN) / (ORIG_MAX - ORIG_MIN) * (ruler_y1 - ruler_y0)

    # Left panel
    lx0, ly0, lx1, ly1 = left_box
    d.rounded_rectangle(left_box, radius=20, fill=(21, 27, 42, 245), outline=(50, 62, 90, 255), width=2)
    d.text((lx0 + 32, ly0 + 24), "按这一期的规则", font=fnt(34, bold=True), fill=(240, 244, 252, 255))
    d.text((lx0 + 32, ly0 + 70), "抢格按回合轮流优先", font=fnt(21, bold=False), fill=(138, 150, 175, 255))
    rx_L = lx0 + 322

    gb_L0, gb_L1 = map_oy(135.0), map_oy(174.0)
    band_im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(band_im).rectangle([lx0 + 14, gb_L0, lx1 - 14, gb_L1], fill=(165, 126, 48, 62))
    img = Image.alpha_composite(img, band_im)
    d = ImageDraw.Draw(img)
    d.text((lx1 - 28, gb_L1 + 14), "当年前 5 名", font=fnt(20, bold=True), fill=(215, 178, 92, 235), anchor="rm")
    d.line([(rx_L, ruler_y0 - 22), (rx_L, ruler_y1 + 12)], fill=(125, 138, 166, 255), width=3)

    left_humans = [
        ("第 1 名 a1k0n", 149.5, True), ("第 5 名 Janzert", 165.0, True), ("第 21 名 henrikno", 181.0, False),
        ("第 7 名 ebrahim", 197.0, False), ("第 41 名 Maxime81", 219.5, False), ("第 80 名 dhartmei", 248.0, False),
        ("第 153 名 zacharyp", 322.5, False), ("第 146 名 stungeye", 340.5, False), ("第 507 名 matburt", 396.5, False),
        ("第 196 名 ExperimentGarden", 420.5, False), ("第 488 名 jamiely", 441.5, False),
    ]
    for name, oy, is_top5 in left_humans:
        yy = map_oy(oy)
        d.line([(rx_L - 12, yy), (rx_L, yy)], fill=(155, 166, 190, 255), width=2)
        d.text((rx_L - 20, yy), name, font=fnt(20, bold=is_top5), fill=(232, 202, 132, 255) if is_top5 else (188, 198, 218, 255), anchor="rm")

    left_ais = [
        ("TronZero", 69.5, 54, 0, "TronZero"), ("Astra", 139.0, 50, -4, "Astra"), ("DeepSeek", 150.0, 96, 0, None),
        ("Mistral", 162.0, 50, 3, None), ("LongCat", 184.5, 50, 0, None), ("Step", 251.0, 50, -4, None),
        ("Doubao", 259.5, 96, 4, None), ("Pangu", 306.0, 50, 0, None), ("Qwen27B", 331.5, 50, 0, None),
        ("Wenxin", 336.0, 96, 2, None), ("Hunyuan", 343.5, 142, 6, None), ("Dots", 373.0, 50, 0, None),
    ]
    for key, oy, cdx, cdy, lbl in left_ais:
        yy, cx, cy = map_oy(oy), rx_L + cdx, map_oy(oy) + cdy
        is_tz = (key == "TronZero")
        d.line([(rx_L, yy), (cx - 22, cy)], fill=(0, 238, 255, 220) if is_tz else (115, 128, 155, 190), width=3 if is_tz else 2)
        paste_centered(img, make_avatar_circle(key, 26 if is_tz else 21, avatar_dir, dashed=is_tz, glow=is_tz), cx, cy)
        if lbl == "TronZero":
            draw_text_outline(d, (cx + 36, cy - 11), "TronZero（最前·插值）", fnt(23, bold=True), (110, 248, 255, 255), anchor="lm")
            draw_text_outline(d, (cx + 36, cy + 16), "1v1 +683（较 Astra +265）", fnt(17, bold=False), (175, 228, 240, 240), anchor="lm")
        elif lbl == "Astra":
            draw_text_outline(d, (cx + 30, cy - 10), "Astra（原最前）", fnt(19, bold=True), (150, 230, 175, 255), anchor="lm")

    my_L, mx_L = map_oy(339.0), rx_L + 196
    d.line([(rx_L + 164, my_L + 4), (mx_L - 22, my_L + 4)], fill=(0, 220, 80, 130), width=2)
    paste_centered(img, make_avatar_circle("Mercury", 20, avatar_dir, dashed=True, glow=False), mx_L, my_L + 4)
    draw_text_outline(d, (mx_L + 28, my_L - 14), "Mercury（估算）", fnt(17, bold=True), (80, 235, 110, 255), anchor="lm")
    draw_text_outline(d, (mx_L + 28, my_L + 8),  "约第 150 名一档", fnt(15, bold=False), (95, 210, 120, 230), anchor="lm")
    draw_text_outline(d, (mx_L + 28, my_L + 27), "或更低", fnt(15, bold=False), (95, 210, 120, 230), anchor="lm")

    # Middle panel
    mx0, my0, mx1, my1 = mid_box
    d.rounded_rectangle(mid_box, radius=20, fill=(21, 27, 42, 245), outline=(50, 62, 90, 255), width=2)
    d.text((mx0 + 32, my0 + 24), "按当年的判法重算", font=fnt(34, bold=True), fill=(240, 244, 252, 255))
    d.text((mx0 + 32, my0 + 70), "抢格算平局", font=fnt(21, bold=False), fill=(138, 150, 175, 255))
    rx_M = mx0 + 318

    gb_M0, gb_M1 = map_oy(122.0), map_oy(156.0)
    band_im2 = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(band_im2).rectangle([mx0 + 14, gb_M0, mx1 - 14, gb_M1], fill=(165, 126, 48, 62))
    img = Image.alpha_composite(img, band_im2)
    d = ImageDraw.Draw(img)
    d.text((mx1 - 28, gb_M1 + 14), "当年前 5 名", font=fnt(20, bold=True), fill=(215, 178, 92, 235), anchor="rm")
    d.line([(rx_M, ruler_y0 - 22), (rx_M, ruler_y1 + 12)], fill=(125, 138, 166, 255), width=3)

    mid_humans = [
        ("第 1 名 a1k0n", 132.5, True), ("第 11 名 grogers", 180.5, False), ("第 7 名 ebrahim", 193.0, False),
        ("第 41 名 Maxime81", 217.0, False), ("第 153 名 zacharyp", 282.5, False), ("第 146 名 stungeye", 325.5, False),
        ("第 507 名 matburt", 378.0, False), ("第 196 名 ExperimentGarden", 409.0, False), ("第 488 名 jamiely", 439.5, False),
    ]
    for name, oy, is_top5 in mid_humans:
        yy = map_oy(oy)
        d.line([(rx_M - 12, yy), (rx_M, yy)], fill=(155, 166, 190, 255), width=2)
        d.text((rx_M - 20, yy), name, font=fnt(20, bold=is_top5), fill=(232, 202, 132, 255) if is_top5 else (188, 198, 218, 255), anchor="rm")

    tz_m_hi, tz_m_lo = map_oy(127.5), map_oy(147.4)
    d.line([(rx_M + 10, tz_m_hi), (rx_M + 10, tz_m_lo)], fill=(0, 238, 255, 220), width=5)
    d.line([(rx_M + 4, tz_m_hi), (rx_M + 16, tz_m_hi)], fill=(0, 238, 255, 220), width=3)
    d.line([(rx_M + 4, tz_m_lo), (rx_M + 16, tz_m_lo)], fill=(0, 238, 255, 220), width=3)

    mid_ais = [
        ("TronZero", 136.0, 56, 0, "TronZero"), ("Astra", 185.0, 50, 0, "Astra"), ("DeepSeek", 218.0, 50, 0, None),
        ("Mistral", 232.0, 50, 4, None), ("LongCat", 241.0, 96, 6, None), ("Step", 275.0, 50, 0, None),
        ("Doubao", 299.5, 50, 0, None), ("Pangu", 314.0, 96, -2, None), ("Qwen27B", 320.0, 50, 4, None),
        ("Wenxin", 326.0, 142, 6, None), ("Hunyuan", 362.5, 50, 0, None), ("Dots", 381.0, 96, 0, None),
    ]
    for key, oy, cdx, cdy, lbl in mid_ais:
        yy, cx, cy = map_oy(oy), rx_M + cdx, map_oy(oy) + cdy
        is_tz = (key == "TronZero")
        d.line([(rx_M, yy), (cx - 22, cy)], fill=(0, 238, 255, 220) if is_tz else (115, 128, 155, 190), width=3 if is_tz else 2)
        paste_centered(img, make_avatar_circle(key, 26 if is_tz else 21, avatar_dir, dashed=is_tz, glow=is_tz), cx, cy)
        if lbl == "TronZero":
            draw_text_outline(d, (cx + 34, cy - 11), "TronZero（第 1 名一档）", fnt(21, bold=True), (110, 248, 255, 255), anchor="lm")
            draw_text_outline(d, (cx + 34, cy + 16), "重算较 Astra +170~+260", fnt(16, bold=False), (175, 228, 240, 240), anchor="lm")
        elif lbl == "Astra":
            draw_text_outline(d, (cx + 30, cy), "Astra（原最前）", fnt(19, bold=True), (150, 230, 175, 255), anchor="lm")

    my_M, mx_M = map_oy(327.0), rx_M + 196
    d.line([(rx_M + 164, my_M + 6), (mx_M - 22, my_M + 6)], fill=(0, 220, 80, 130), width=2)
    paste_centered(img, make_avatar_circle("Mercury", 20, avatar_dir, dashed=True, glow=False), mx_M, my_M + 6)
    draw_text_outline(d, (mx_M + 28, my_M - 14), "Mercury（估算）", fnt(17, bold=True), (80, 235, 110, 255), anchor="lm")
    draw_text_outline(d, (mx_M + 28, my_M + 8),  "约第 150 名一档", fnt(15, bold=False), (95, 210, 120, 230), anchor="lm")
    draw_text_outline(d, (mx_M + 28, my_M + 27), "或更低", fnt(15, bold=False), (95, 210, 120, 230), anchor="lm")

    # Right cards
    c1_y0, c1_y1 = card_top + 48, card_top + 425
    d.rounded_rectangle([r_x0, c1_y0, r_x1, c1_y1], radius=20, fill=(28, 30, 38, 235), outline=(92, 84, 68, 255), width=2)
    d.text((r_x0 + 30, c1_y0 + 32), "当年冠军 a1k0n 输掉的局", font=fnt(29, bold=True), fill=(242, 206, 120, 255))
    d.text((r_x0 + 30, c1_y0 + 74), "（按这一期规则打）", font=fnt(20, bold=False), fill=(155, 158, 170, 255))

    bx0, bx1, by0, by1 = r_x0 + 30, r_x1 - 30, c1_y0 + 132, c1_y0 + 216
    bw = bx1 - bx0
    split_x = bx0 + int(bw * (62 / 71))
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=8, fill=(195, 178, 152, 255))
    d.rounded_rectangle([bx0, by0, split_x, by1], radius=8, fill=(238, 92, 82, 255))
    d.rectangle([split_x - 8, by0, split_x, by1], fill=(238, 92, 82, 255))
    d.text((bx0 + 20, (by0 + by1) / 2), "抢格 62", font=fnt(28, bold=True), fill=(255, 255, 255, 255), anchor="lm")
    d.text((bx1 - 8, (by0 + by1) / 2), "共 71", font=fnt(19, bold=True), fill=(30, 28, 25, 255), anchor="rm")
    d.text((r_x0 + 30, c1_y0 + 252), "当年没有“轮流抢格”这条规则：", font=fnt(22, bold=True), fill=(230, 234, 244, 255))
    d.text((r_x0 + 30, c1_y0 + 292), "两车冲进同一格算平局", font=fnt(22, bold=False), fill=(195, 202, 218, 255))

    c2_y0, c2_y1 = c1_y1 + 28, c1_y1 + 408
    d.rounded_rectangle([r_x0, c2_y0, r_x1, c2_y1], radius=20, fill=(18, 30, 46, 240), outline=(45, 165, 195, 255), width=2)
    d.text((r_x0 + 30, c2_y0 + 30), "TronZero 赢下的 1v1 局", font=fnt(28, bold=True), fill=(110, 245, 255, 255))
    d.text((r_x0 + 30, c2_y0 + 70), "（AVX-512，对全部 13 位对手 156 局实测）", font=fnt(19, bold=False), fill=(145, 180, 200, 255))

    by2_0, by2_1 = c2_y0 + 124, c2_y0 + 206
    split_x2 = bx0 + int(bw * (141 / 152))
    d.rounded_rectangle([bx0, by2_0, bx1, by2_1], radius=8, fill=(238, 108, 92, 255))
    d.rounded_rectangle([bx0, by2_0, split_x2, by2_1], radius=8, fill=(32, 185, 215, 255))
    d.rectangle([split_x2 - 8, by2_0, split_x2, by2_1], fill=(32, 185, 215, 255))
    d.text((bx0 + 20, (by2_0 + by2_1) / 2), "纯地盘/围杀 141（92.8%）", font=fnt(24, bold=True), fill=(10, 20, 32, 255), anchor="lm")
    d.text((bx1 - 12, by2_1 + 22), "抢格 11 / 共 152 胜", font=fnt(18, bold=False), fill=(238, 140, 128, 255), anchor="rm")
    d.text((r_x0 + 30, c2_y0 + 258), "对 Astra / 强档陪练均 12-0 全胜且 0 次靠抢格", font=fnt(20, bold=True), fill=(228, 238, 248, 255))
    d.text((r_x0 + 30, c2_y0 + 296), "即使按当年“抢格算平局”重算，实力依然稳居第一梯队", font=fnt(19, bold=False), fill=(170, 210, 228, 255))

    py_pill = c2_y1 + 52
    d.rounded_rectangle([r_x0 + 10, py_pill, r_x1 - 10, py_pill + 68], radius=34, fill=(246, 206, 98, 255))
    d.text(((r_x0 + r_x1) / 2, py_pill + 34), "真实水平：在两者之间（TronZero 两口径均居顶尖）", font=fnt(22, bold=True), fill=(24, 22, 18, 255), anchor="mm")

    d.text((W / 2, H - 28),
           "对照实验自己的尺（greedy = 0），老程序拿到的时间少约 20 倍；Mercury 未实打按终场插值；TronZero 无 2010 年原程序源码，按 328 局 1v1（+683）与 156 局“抢格算平局”实测（较 Astra +170~+260）插值定位",
           font=fnt(17, bold=False), fill=(138, 148, 170, 255), anchor="mm")

    out2 = out_dir / "chart2_2010_story.png"
    img.convert("RGB").save(out2, quality=96)
    print(f"Saved {out2} ({W}x{H})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--avatars_dir", default="", help="Optional path to meow-ai-arena/tron/renderer/assets/avatars")
    ap.add_argument("--out_dir", default="charts", help="Output directory for PNG charts")
    ap.add_argument("--font_bold", default=None)
    ap.add_argument("--font_reg", default=None)
    args = ap.parse_args()

    init_fonts(args.font_bold, args.font_reg)
    avatar_dir = Path(args.avatars_dir) if args.avatars_dir else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    render_chart1(avatar_dir, out_dir)
    render_chart2(avatar_dir, out_dir)


if __name__ == "__main__":
    main()

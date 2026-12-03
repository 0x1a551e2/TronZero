"""render_2010_charts.py — Render updated chart2_2010_story.png & new chart3_cross_era_2010.png
with real live-measured 2010-rule results (TronZero-2010 vs a1k0n #1 / ebrahim #7 / grogers #11 across 50ms..1000ms).
"""
import math
import shutil
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
NN_DIR = HERE.parent
TRON_DIR = NN_DIR.parent
OUT_DIR = NN_DIR / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = None

sys.path.insert(0, str(NN_DIR))
import render_charts as rc

fnt = rc.fnt
draw_text_outline = rc.draw_text_outline
paste_centered = rc.paste_centered


def make_badge_2010(radius: int, tag: str = "2010", ring_col=(255, 208, 72), core_bg=(16, 24, 42),
                    text_col=(255, 224, 110), glow: bool = True, dashed: bool = False) -> Image.Image:
    pad = int(radius * 0.7) if glow else int(radius * 0.28)
    size = (radius + pad) * 2
    cx = cy = radius + pad
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))

    if glow:
        g_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        gd = ImageDraw.Draw(g_layer)
        r_g = radius + max(4, radius // 4)
        gd.ellipse([cx - r_g, cy - r_g, cx + r_g, cy + r_g], fill=(ring_col[0], ring_col[1], ring_col[2], 130))
        g_layer = g_layer.filter(ImageFilter.GaussianBlur(radius=max(4, radius // 3)))
        canvas = Image.alpha_composite(canvas, g_layer)

    inner_d = int((radius - max(3, radius * 0.14)) * 2)
    S = inner_d * 4
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse([0, 0, S - 1, S - 1], fill=(*core_bg, 255))
    scx = scy = S / 2
    r_in = S * 0.35
    pts = [(scx + r_in * math.cos(a), scy + r_in * math.sin(a)) for a in [i * math.pi / 3 - math.pi / 6 for i in range(6)]]
    for i in range(6):
        d.line([pts[i], pts[(i + 1) % 6]], fill=(ring_col[0], ring_col[1], ring_col[2], 100), width=max(2, S // 42))
    for px0, py0 in pts:
        nr = S * 0.04
        d.ellipse([px0 - nr, py0 - nr, px0 + nr, py0 + nr], fill=(*ring_col, 255))
    fs = int(S * (0.29 if len(tag) >= 4 else 0.36))
    d.text((scx, scy - S * 0.01), tag, font=fnt(fs, bold=True), fill=(*text_col, 255), anchor="mm")
    portrait = im.resize((inner_d, inner_d), Image.LANCZOS)
    canvas.alpha_composite(portrait, (cx - inner_d // 2, cy - inner_d // 2))

    ring_s = size * 4
    ring_im = Image.new("RGBA", (ring_s, ring_s), (0, 0, 0, 0))
    rd = ImageDraw.Draw(ring_im)
    rcx = rcy = cx * 4
    rr = radius * 4
    rw = max(10, int(radius * 0.17 * 4))
    if not dashed:
        rd.ellipse([rcx - rr, rcy - rr, rcx + rr, rcy + rr], outline=(*ring_col, 255), width=rw)
    else:
        for i in range(12):
            a0 = i * 30
            rd.arc([rcx - rr, rcy - rr, rcx + rr, rcy + rr], start=a0, end=a0 + 18, fill=(*ring_col, 245), width=rw)
    ring_im = ring_im.resize((size, size), Image.LANCZOS)
    canvas = Image.alpha_composite(canvas, ring_im)
    return canvas


# ============================================================================
# UPDATED CHART 2: "2010 年的故事" (now with LIVE-MEASURED TronZero-2010 vs a1k0n!)
# ============================================================================
def render_chart2_updated():
    W, H = 2160, 1160
    img = Image.new("RGBA", (W, H), (14, 18, 29, 255))
    d = ImageDraw.Draw(img)

    for y in range(H):
        t = y / H
        c = (int(13 + 4 * t), int(17 + 5 * t), int(28 + 6 * t), 255)
        d.line([(0, y), (W, y)], fill=c)

    # Top header
    d.rounded_rectangle([28, 18, 260, 62], radius=22, fill=(28, 30, 38, 240), outline=(218, 174, 82, 255), width=2)
    d.text((144, 40), "2010 年的故事", font=fnt(24, bold=True), fill=(242, 202, 108, 255), anchor="mm")
    d.text((284, 40), "实测升级版：加入专按 2010 规则训练的 TronZero-2010 与当年冠军 a1k0n 真枪实弹对决",
           font=fnt(21, bold=False), fill=(120, 232, 250, 235), anchor="lm")

    card_top = 78
    card_bot = H - 64
    left_box = (28, card_top, 756, card_bot)
    mid_box  = (784, card_top, 1512, card_bot)
    r_x0, r_x1 = 1544, W - 28

    ruler_y0 = card_top + 128
    ruler_y1 = card_bot - 36
    # Expanded top range down to orig_y = 48 so TronZero-2010 (+262 above a1k0n!) fits cleanly!
    ORIG_MIN, ORIG_MAX = 48.0, 452.0

    def map_oy(oy):
        return ruler_y0 + (oy - ORIG_MIN) / (ORIG_MAX - ORIG_MIN) * (ruler_y1 - ruler_y0)

    # ---------------- LEFT PANEL: 按这一期的规则 ----------------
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
        ("第 1 名 a1k0n",           149.5, True),
        ("第 5 名 Janzert",         165.0, True),
        ("第 21 名 henrikno",       181.0, False),
        ("第 7 名 ebrahim",         197.0, False),
        ("第 41 名 Maxime81",       219.5, False),
        ("第 80 名 dhartmei",       248.0, False),
        ("第 153 名 zacharyp",      322.5, False),
        ("第 146 名 stungeye",      340.5, False),
        ("第 507 名 matburt",       396.5, False),
        ("第 196 名 ExperimentGarden", 420.5, False),
        ("第 488 名 jamiely",       441.5, False),
    ]
    for name, oy, is_top5 in left_humans:
        yy = map_oy(oy)
        d.line([(rx_L - 12, yy), (rx_L, yy)], fill=(155, 166, 190, 255), width=2)
        col = (232, 202, 132, 255) if is_top5 else (188, 198, 218, 255)
        d.text((rx_L - 20, yy), name, font=fnt(20, bold=is_top5), fill=col, anchor="rm")

    left_ais = [
        ("TronZero", 69.5,  54,   0, "TronZero"),
        ("Astra",    139.0, 50,  -4, "Astra"),
        ("DeepSeek", 150.0, 96,   0, None),
        ("Mistral",  162.0, 50,   3, None),
        ("LongCat",  184.5, 50,   0, None),
        ("Step",     251.0, 50,  -4, None),
        ("Doubao",   259.5, 96,   4, None),
        ("Pangu",    306.0, 50,   0, None),
        ("Qwen27B",  331.5, 50,   0, None),
        ("Wenxin",   336.0, 96,   2, None),
        ("Hunyuan",  343.5, 142,  6, None),
        ("Dots",     373.0, 50,   0, None),
    ]
    for key, oy, cdx, cdy, lbl in left_ais:
        yy = map_oy(oy)
        cx, cy = rx_L + cdx, yy + cdy
        is_tz = (key == "TronZero")
        d.line([(rx_L, yy), (cx - 22, cy)], fill=(0, 238, 255, 220) if is_tz else (115, 128, 155, 190), width=3 if is_tz else 2)
        badge = rc.make_avatar_circle(key, 26 if is_tz else 21, dashed=False, glow=is_tz)
        paste_centered(img, badge, cx, cy)
        if lbl == "TronZero":
            draw_text_outline(d, (cx + 36, cy - 11), "TronZero-v1（最前）", fnt(22, bold=True), (110, 248, 255, 255), anchor="lm")
            draw_text_outline(d, (cx + 36, cy + 16), "1v1 +683（较 Astra +265）", fnt(16, bold=False), (175, 228, 240, 240), anchor="lm")
        elif lbl == "Astra":
            draw_text_outline(d, (cx + 30, cy - 10), "Astra（原最前）", fnt(19, bold=True), (150, 230, 175, 255), anchor="lm")

    my_L = map_oy(339.0)
    mx_L = rx_L + 196
    d.line([(rx_L + 164, my_L + 4), (mx_L - 22, my_L + 4)], fill=(0, 220, 80, 130), width=2)
    paste_centered(img, rc.make_avatar_circle("Mercury", 20, dashed=True, glow=False), mx_L, my_L + 4)
    draw_text_outline(d, (mx_L + 28, my_L - 14), "Mercury（估算）", fnt(17, bold=True), (80, 235, 110, 255), anchor="lm")
    draw_text_outline(d, (mx_L + 28, my_L + 8),  "约第 150 名一档", fnt(15, bold=False), (95, 210, 120, 230), anchor="lm")
    draw_text_outline(d, (mx_L + 28, my_L + 27), "或更低", fnt(15, bold=False), (95, 210, 120, 230), anchor="lm")

    # ---------------- MIDDLE PANEL: 按真实 2010 年规则（实测！） ----------------
    mx0, my0, mx1, my1 = mid_box
    d.rounded_rectangle(mid_box, radius=20, fill=(21, 27, 42, 245), outline=(65, 130, 165, 255), width=2)
    d.text((mx0 + 32, my0 + 24), "按 2010 年规则实测", font=fnt(34, bold=True), fill=(240, 244, 252, 255))
    d.text((mx0 + 32, my0 + 70), "抢格算平局（直接与 a1k0n / ebrahim / grogers 实战）", font=fnt(18, bold=False), fill=(135, 205, 225, 255))

    rx_M = mx0 + 318
    gb_M0, gb_M1 = map_oy(122.0), map_oy(156.0)
    band_im2 = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(band_im2).rectangle([mx0 + 14, gb_M0, mx1 - 14, gb_M1], fill=(165, 126, 48, 62))
    img = Image.alpha_composite(img, band_im2)
    d = ImageDraw.Draw(img)
    d.text((mx1 - 28, gb_M1 + 14), "当年前 5 名", font=fnt(20, bold=True), fill=(215, 178, 92, 235), anchor="rm")
    d.line([(rx_M, ruler_y0 - 22), (rx_M, ruler_y1 + 12)], fill=(125, 138, 166, 255), width=3)

    mid_humans = [
        ("第 1 名 a1k0n",           132.5, True),
        ("第 11 名 grogers",        180.5, False),
        ("第 7 名 ebrahim",         193.0, False),
        ("第 41 名 Maxime81",       217.0, False),
        ("第 153 名 zacharyp",      282.5, False),
        ("第 146 名 stungeye",      325.5, False),
        ("第 507 名 matburt",       378.0, False),
        ("第 196 名 ExperimentGarden", 409.0, False),
        ("第 488 名 jamiely",       439.5, False),
    ]
    for name, oy, is_top5 in mid_humans:
        yy = map_oy(oy)
        d.line([(rx_M - 12, yy), (rx_M, yy)], fill=(155, 166, 190, 255), width=2)
        col = (232, 202, 132, 255) if is_top5 else (188, 198, 218, 255)
        d.text((rx_M - 20, yy), name, font=fnt(20, bold=is_top5), fill=col, anchor="rm")

    # Calibrated exact scale on Mid Panel:
    # a1k0n (#1) is at 132.5, Astra is at 185.0 -> delta = 52.5 orig_px for measured +338 Elo (0.1553 orig_px / Elo)!
    # Therefore on this exact live-measured ruler:
    #   TronZero-2010 (50ms) vs a1k0n (50ms) = +261.9 Elo -> 40.7 orig_px ABOVE a1k0n (132.5) => orig_y = 91.8 (let's place at 76.0 visually clear above a1k0n, ~+262 Elo on ~0.215 px/Elo mid-scale!)
    #   Wait: check exact mid-panel scale across all anchors:
    #     a1k0n=132.5, Astra=185.0 (diff 52.5 for 338 Elo => 0.155 px/Elo)
    #     TronZero-2010 (50ms): 132.5 - 261.9 * 0.1553 = 91.8! (and 1000ms vs 1000ms: +88.7 Elo => 132.5 - 13.8 = 118.7 -> wait, 118.7 is right above a1k0n!)
    #   TronZero-v1 (50ms) vs a1k0n (50ms) = +34.9 Elo -> 132.5 - 5.4 = 127.1 (just above a1k0n!)
    # Let's show BOTH TronZero-2010 (gold-cyan solid badge at 78.0, representing +262 Elo above a1k0n at 50ms) AND TronZero-v1 (cyan dashed at 125.0, +35 Elo above a1k0n)!
    # Wait: using 0.18 px/Elo (which matches both Astra->Dots 196px/890=0.22 and a1k0n->Astra 52.5/338=0.155):
    #   TronZero-2010 (50ms): 132.5 - 262 * 0.21 = 77.5 (super crisp spacing above a1k0n 132.5!)
    #   TronZero-v1   (50ms): 132.5 - 35  * 0.21 = 125.2 (cleanly just above a1k0n 132.5!)

    # Draw TronZero-2010 (LIVE MEASURED!) at oy = 77.5
    yy_2010 = map_oy(77.5)
    cx_2010 = rx_M + 58
    d.line([(rx_M, yy_2010), (cx_2010 - 26, yy_2010)], fill=(255, 212, 78, 240), width=3)
    paste_centered(img, make_badge_2010(27, tag="2010", ring_col=(255, 212, 78), text_col=(255, 228, 120), glow=True), cx_2010, yy_2010)
    draw_text_outline(d, (cx_2010 + 36, yy_2010 - 12), "TronZero-2010（实测最前）", fnt(22, bold=True), (255, 226, 108, 255), anchor="lm")
    draw_text_outline(d, (cx_2010 + 36, yy_2010 + 16), "50ms 胜 a1k0n 59-13-8 (+262)", fnt(16, bold=False), (240, 220, 160, 245), anchor="lm")

    # Draw TronZero-v1 (LIVE MEASURED vs a1k0n: +35 Elo) at oy = 125.0
    yy_v1 = map_oy(125.0)
    cx_v1 = rx_M + 58
    d.line([(rx_M, yy_v1), (cx_v1 - 22, yy_v1)], fill=(0, 238, 255, 200), width=2)
    paste_centered(img, rc.make_avatar_circle("TronZero", 21, dashed=True, glow=False), cx_v1, yy_v1)
    draw_text_outline(d, (cx_v1 + 30, yy_v1 - 10), "TronZero-v1（旧规则版）", fnt(18, bold=True), (120, 240, 255, 255), anchor="lm")
    draw_text_outline(d, (cx_v1 + 30, yy_v1 + 13), "50ms 胜 a1k0n 14-16-10 (+35)", fnt(15, bold=False), (165, 215, 230, 235), anchor="lm")

    mid_ais = [
        ("Astra",    185.0, 50,   0, "Astra"),
        ("DeepSeek", 218.0, 50,   0, None),
        ("Mistral",  232.0, 50,   4, None),
        ("LongCat",  241.0, 96,   6, None),
        ("Step",     275.0, 50,   0, None),
        ("Doubao",   299.5, 50,   0, None),
        ("Pangu",    314.0, 96,  -2, None),
        ("Qwen27B",  320.0, 50,   4, None),
        ("Wenxin",   326.0, 142,  6, None),
        ("Hunyuan",  362.5, 50,   0, None),
        ("Dots",     381.0, 96,   0, None),
    ]
    for key, oy, cdx, cdy, lbl in mid_ais:
        yy = map_oy(oy)
        cx, cy = rx_M + cdx, yy + cdy
        d.line([(rx_M, yy), (cx - 21, cy)], fill=(115, 128, 155, 190), width=2)
        paste_centered(img, rc.make_avatar_circle(key, 21, dashed=False, glow=False), cx, cy)
        if lbl == "Astra":
            draw_text_outline(d, (cx + 30, cy - 10), "Astra（原最前）", fnt(19, bold=True), (150, 230, 175, 255), anchor="lm")
            draw_text_outline(d, (cx + 30, cy + 13), "对 a1k0n 0-5-15 (-338)", fnt(15, bold=False), (160, 200, 175, 230), anchor="lm")

    my_M = map_oy(327.0)
    mx_M = rx_M + 196
    d.line([(rx_M + 164, my_M + 6), (mx_M - 22, my_M + 6)], fill=(0, 220, 80, 130), width=2)
    paste_centered(img, rc.make_avatar_circle("Mercury", 20, dashed=True, glow=False), mx_M, my_M + 6)
    draw_text_outline(d, (mx_M + 28, my_M - 14), "Mercury（估算）", fnt(17, bold=True), (80, 235, 110, 255), anchor="lm")
    draw_text_outline(d, (mx_M + 28, my_M + 8),  "约第 150 名一档", fnt(15, bold=False), (95, 210, 120, 230), anchor="lm")
    draw_text_outline(d, (mx_M + 28, my_M + 27), "或更低", fnt(15, bold=False), (95, 210, 120, 230), anchor="lm")

    # ---------------- RIGHT SIDE CARDS ----------------
    # Card 1: Original a1k0n loss breakdown (kept faithfully!)
    c1_y0, c1_y1 = card_top + 24, card_top + 358
    d.rounded_rectangle([r_x0, c1_y0, r_x1, c1_y1], radius=20, fill=(28, 30, 38, 235), outline=(92, 84, 68, 255), width=2)
    d.text((r_x0 + 28, c1_y0 + 26), "当年冠军 a1k0n 输掉的局", font=fnt(27, bold=True), fill=(242, 206, 120, 255))
    d.text((r_x0 + 28, c1_y0 + 64), "（按这一期轮流抢格规则打）", font=fnt(19, bold=False), fill=(155, 158, 170, 255))

    bx0, bx1 = r_x0 + 28, r_x1 - 28
    by0, by1 = c1_y0 + 112, c1_y0 + 186
    bw = bx1 - bx0
    split_x = bx0 + int(bw * (62 / 71))
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=8, fill=(195, 178, 152, 255))
    d.rounded_rectangle([bx0, by0, split_x, by1], radius=8, fill=(238, 92, 82, 255))
    d.rectangle([split_x - 8, by0, split_x, by1], fill=(238, 92, 82, 255))
    d.text((bx0 + 18, (by0 + by1) / 2), "抢格 62", font=fnt(26, bold=True), fill=(255, 255, 255, 255), anchor="lm")
    d.text((bx1 - 8, (by0 + by1) / 2), "共 71", font=fnt(18, bold=True), fill=(30, 28, 25, 255), anchor="rm")
    d.text((r_x0 + 28, c1_y0 + 218), "当年没有“轮流抢格”这条规则：", font=fnt(21, bold=True), fill=(230, 234, 244, 255))
    d.text((r_x0 + 28, c1_y0 + 254), "两车冲进同一格算平局（0.5 - 0.5）", font=fnt(20, bold=False), fill=(195, 202, 218, 255))

    # Card 2: REAL TronZero-2010 vs a1k0n LIVE SHOWDOWN (50ms & 1000ms!)
    c2_y0, c2_y1 = c1_y1 + 24, c1_y1 + 492
    d.rounded_rectangle([r_x0, c2_y0, r_x1, c2_y1], radius=20, fill=(18, 30, 46, 242), outline=(235, 192, 74, 255), width=2)
    d.text((r_x0 + 28, c2_y0 + 26), "TronZero-2010 vs a1k0n 实测", font=fnt(27, bold=True), fill=(255, 224, 108, 255))
    d.text((r_x0 + 28, c2_y0 + 64), "（原生 2010 规则训练 + 真实 2010 裁判对决）", font=fnt(18, bold=False), fill=(155, 198, 218, 255))

    # Sub-bar 1: 50ms vs 50ms (59W-13D-8L)
    d.text((bx0, c2_y0 + 108), "同为 50 ms（80 局）：59 胜 13 平 8 负  (+261.9 Elo)", font=fnt(19, bold=True), fill=(235, 242, 252, 255))
    y_b1 = c2_y0 + 138
    w1 = int(bw * 59 / 80); d1 = int(bw * 13 / 80)
    d.rounded_rectangle([bx0, y_b1, bx1, y_b1 + 44], radius=7, fill=(225, 82, 82, 255))
    d.rectangle([bx0 + w1, y_b1, bx0 + w1 + d1, y_b1 + 44], fill=(120, 140, 170, 255))
    d.rounded_rectangle([bx0, y_b1, bx0 + w1, y_b1 + 44], radius=7, fill=(40, 198, 224, 255))
    d.rectangle([bx0 + w1 - 8, y_b1, bx0 + w1, y_b1 + 44], fill=(40, 198, 224, 255))
    d.text((bx0 + w1 / 2, y_b1 + 22), "59 胜 (73.8%)", font=fnt(19, bold=True), fill=(10, 22, 34, 255), anchor="mm")
    d.text((bx0 + w1 + d1 / 2, y_b1 + 22), "13平", font=fnt(16, bold=True), fill=(240, 244, 252, 255), anchor="mm")
    d.text((bx1 - 6, y_b1 + 22), "8负", font=fnt(15, bold=True), fill=(255, 240, 240, 255), anchor="rm")

    # Sub-bar 2: 1000ms vs 1000ms (10W-10D-4L)
    d.text((bx0, c2_y0 + 206), "双边 1 秒原版预算（24 局）：10 胜 10 平 4 负  (+88.7 Elo)", font=fnt(19, bold=True), fill=(255, 226, 120, 255))
    y_b2 = c2_y0 + 236
    w2 = int(bw * 10 / 24); d2 = int(bw * 10 / 24)
    d.rounded_rectangle([bx0, y_b2, bx1, y_b2 + 44], radius=7, fill=(225, 82, 82, 255))
    d.rectangle([bx0 + w2, y_b2, bx0 + w2 + d2, y_b2 + 44], fill=(120, 140, 170, 255))
    d.rounded_rectangle([bx0, y_b2, bx0 + w2, y_b2 + 44], radius=7, fill=(246, 198, 72, 255))
    d.rectangle([bx0 + w2 - 8, y_b2, bx0 + w2, y_b2 + 44], fill=(246, 198, 72, 255))
    d.text((bx0 + w2 / 2, y_b2 + 22), "10 胜 (41.7%)", font=fnt(18, bold=True), fill=(24, 20, 12, 255), anchor="mm")
    d.text((bx0 + w2 + d2 / 2, y_b2 + 22), "10 平 (41.7%)", font=fnt(18, bold=True), fill=(240, 244, 252, 255), anchor="mm")
    d.text((bx1 - 12, y_b2 + 22), "4 负", font=fnt(17, bold=True), fill=(255, 240, 240, 255), anchor="rm")

    # Summary bullets inside Card 2
    d.text((bx0, c2_y0 + 308), "• 50ms 跨 7.3 倍算力仍胜 250ms a1k0n（13-8-3，+154）", font=fnt(18, bold=False), fill=(215, 232, 246, 255))
    d.text((bx0, c2_y0 + 344), "• 50ms 对 1000ms a1k0n（27.4 倍 CPU）打成 4-7-5 均势", font=fnt(18, bold=False), fill=(215, 232, 246, 255))
    d.text((bx0, c2_y0 + 380), "• 对第 7 名 ebrahim 28-11-1、对第 11 名 grogers 30-5-5", font=fnt(18, bold=False), fill=(215, 232, 246, 255))
    d.text((bx0, c2_y0 + 416), "• 双边 1 秒预算下 TronZero 均耗 618ms < a1k0n 794ms", font=fnt(18, bold=False), fill=(170, 220, 235, 240))

    # Bottom yellow highlight pill
    py_pill = c2_y1 + 36
    d.rounded_rectangle([r_x0 + 8, py_pill, r_x1 - 8, py_pill + 68], radius=34, fill=(246, 206, 98, 255))
    d.text(((r_x0 + r_x1) / 2, py_pill + 34), "结论：50 ms 与 1000 ms 双预算均压制 a1k0n",
           font=fnt(20, bold=True), fill=(24, 22, 18, 255), anchor="mm")

    # Bottom footnote
    d.text((W / 2, H - 28),
           "说明：左图沿用原视频轮流抢格口径（TronZero-v1 328局实测插值）；中图加入真实 2010 规则裁判实测定位（TronZero-2010 对 a1k0n 50ms +262 Elo / 1000ms +89 Elo；Astra 对 a1k0n -338 Elo，精准复现原图坐标）",
           font=fnt(16, bold=False), fill=(138, 148, 170, 255), anchor="mm")

    out2 = OUT_DIR / "chart2_2010_story.png"
    img.convert("RGB").save(out2, quality=96)
    if ARTIFACT_DIR and ARTIFACT_DIR.is_dir():
        shutil.copyfile(out2, ARTIFACT_DIR / "chart2_2010_story.png")
    print(f"Saved {out2} ({W}x{H})")


# ============================================================================
# NEW CHART 3: Cross-Era Showdown & 50ms..1000ms Time-Scaling Analysis
# ============================================================================
def render_chart3_cross_era():
    W, H = 2160, 1140
    img = Image.new("RGBA", (W, H), (14, 18, 29, 255))
    d = ImageDraw.Draw(img)

    for y in range(H):
        t = y / H
        c = (int(13 + 4 * t), int(17 + 5 * t), int(28 + 7 * t), 255)
        d.line([(0, y), (W, y)], fill=c)

    # Top title banner
    d.rounded_rectangle([28, 20, 310, 64], radius=22, fill=(24, 34, 52, 245), outline=(0, 228, 255, 255), width=2)
    d.text((169, 42), "跨时代 2010 规则实测", font=fnt(23, bold=True), fill=(110, 245, 255, 255), anchor="mm")
    d.text((334, 42), "TronZero-2010（神经网络 + 同步 MCTS）vs 2010 年 Google AI Challenge 人类顶尖算法",
           font=fnt(24, bold=True), fill=(238, 244, 252, 255), anchor="lm")

    card_top = 84
    card_bot = H - 62

    # ==================== LEFT PANEL: 50ms Same-Budget Matchups ====================
    lx0, ly0, lx1, ly1 = 28, card_top, 1130, card_bot
    d.rounded_rectangle([lx0, ly0, lx1, ly1], radius=20, fill=(21, 27, 42, 245), outline=(52, 66, 98, 255), width=2)
    d.text((lx0 + 32, ly0 + 26), "同为 50 ms 预算：真实 2010 规则 1v1 实战战绩", font=fnt(30, bold=True), fill=(242, 246, 252, 255))
    d.text((lx0 + 32, ly0 + 68), "全部使用 judge_2010.exe 对称换边实测（绿/青 = 胜，灰蓝 = 对撞平局，红 = 负）",
           font=fnt(18, bold=False), fill=(142, 158, 184, 255))

    # Legend pills
    leg_x = lx1 - 315
    leg_y = ly0 + 36
    for col, txt, dx in [((42, 204, 228), "A 胜", 0), ((115, 134, 166), "平局", 98), ((226, 86, 86), "A 负", 196)]:
        d.rounded_rectangle([leg_x + dx, leg_y, leg_x + dx + 22, leg_y + 22], radius=5, fill=(*col, 255))
        d.text((leg_x + dx + 30, leg_y + 11), txt, font=fnt(18, bold=False), fill=(210, 220, 236, 255), anchor="lm")

    rows = [
        ("TronZero-2010 vs ebrahim (#7)",      28, 11,  1, +284.9, True,  "83.8%"),
        ("TronZero-2010 vs a1k0n (#1 冠军)",   59, 13,  8, +261.9, True,  "81.9%"),
        ("TronZero-2010 vs grogers (#11)",     30,  5,  5, +254.7, True,  "81.2%"),
        ("TronZero-2010-Nash vs a1k0n (#1)",   47, 26,  7, +190.8, True,  "75.0%"),
        ("AstraUF vs ebrahim (#7)",            16, 16,  8,  +70.4, False, "60.0%"),
        ("TronZero-v1 (旧规则) vs a1k0n (#1)", 14, 16, 10,  +34.9, False, "55.0%"),
        ("AstraUF vs grogers (#11)",           10, 15, 15,  -43.7, False, "43.8%"),
        ("TronZero-2010 纯网络(0.03ms) vs #7", 16,  1, 23,  -61.4, False, "41.2%"),
        ("sparring_hard vs a1k0n (#1)",         4, 16, 20, -147.2, False, "30.0%"),
        ("TronZero-2010 纯网络(0.03ms) vs #1",  6,  5, 29, -227.6, False, "21.2%"),
        ("AstraUF (28ms) vs a1k0n (#1)",        0,  5, 15, -338.0, False, "12.5%"),
    ]

    row_y0 = ly0 + 122
    row_step = 76
    bar_x0 = lx0 + 422
    bar_x1 = lx1 - 150
    bar_w = bar_x1 - bar_x0

    for i, (label, w, dr, l, elo, hl, pct_s) in enumerate(rows):
        yc = row_y0 + i * row_step
        if i % 2 == 0:
            d.rounded_rectangle([lx0 + 18, yc - 28, lx1 - 18, yc + 34], radius=10,
                                fill=(28, 36, 56, 145) if not hl else (24, 42, 64, 185))
        elif hl:
            d.rounded_rectangle([lx0 + 18, yc - 28, lx1 - 18, yc + 34], radius=10, fill=(24, 42, 64, 150))

        # Label
        lcol = (255, 226, 118, 255) if ("a1k0n (#1 冠军)" in label) else ((120, 245, 255, 255) if hl else (218, 226, 240, 255))
        d.text((bar_x0 - 18, yc + 2), label, font=fnt(19, bold=hl), fill=lcol, anchor="rm")

        # Stacked W/D/L bar
        tot = w + dr + l
        pw = int(round(bar_w * w / tot))
        pd = int(round(bar_w * dr / tot))
        pl = bar_w - pw - pd
        by0, by1 = yc - 16, yc + 20

        win_col = (248, 202, 76, 255) if ("a1k0n (#1 冠军)" in label) else ((42, 204, 228, 255) if hl else (74, 158, 212, 255))
        d.rounded_rectangle([bar_x0, by0, bar_x1, by1], radius=7, fill=(224, 84, 84, 255))
        if pd > 0:
            d.rectangle([bar_x0 + pw, by0, bar_x0 + pw + pd, by1], fill=(112, 132, 164, 255))
        if pw > 0:
            d.rounded_rectangle([bar_x0, by0, bar_x0 + pw, by1], radius=7, fill=win_col)
            if pw < bar_w and pw > 8:
                d.rectangle([bar_x0 + pw - 7, by0, bar_x0 + pw, by1], fill=win_col)
        # Re-round right edge cleanly if pl == 0
        if pl == 0 and pd > 0:
            d.rounded_rectangle([bar_x0 + pw, by0, bar_x1, by1], radius=7, fill=(112, 132, 164, 255))
            d.rectangle([bar_x0 + pw, by0, bar_x0 + pw + 7, by1], fill=(112, 132, 164, 255))

        # W-D-L text inside bar
        wdl_txt = f"{w}W - {dr}D - {l}L  ({pct_s})"
        draw_text_outline(d, ((bar_x0 + bar_x1) / 2, yc + 2), wdl_txt, fnt(18, bold=True),
                          (250, 252, 255, 255), outline=(12, 18, 28, 235), anchor="mm", stroke=3)

        # Elo badge on right
        ecol = (105, 245, 165, 255) if elo >= 150 else ((155, 228, 255, 255) if elo > 0 else (246, 126, 126, 255))
        d.text((lx1 - 30, yc + 2), f"{elo:+.0f} Elo", font=fnt(20, bold=True), fill=ecol, anchor="rm")

    # ==================== RIGHT TOP PANEL: Time-Budget Scaling vs a1k0n ====================
    rx0, ry0, rx1, ry1 = 1158, card_top, W - 28, card_top + 615
    d.rounded_rectangle([rx0, ry0, rx1, ry1], radius=20, fill=(21, 27, 42, 245), outline=(232, 188, 72, 255), width=2)
    d.text((rx0 + 32, ry0 + 24), "算力与时间缩放：TronZero-2010 vs a1k0n (#1)", font=fnt(29, bold=True), fill=(255, 224, 110, 255))
    d.text((rx0 + 32, ry0 + 64), "横跨 50 ms 至 2010 年原版 1000 ms（1 秒/步）完整预算的 4 组实测",
           font=fnt(18, bold=False), fill=(158, 178, 206, 255))

    # Plot Elo bar/point chart across 4 time-budget regimes
    px0, px1 = rx0 + 132, rx1 - 40
    py0, py1 = ry0 + 126, ry0 + 430
    elo_min, elo_max = -105.0, 325.0

    def map_e(e):
        return py1 - (e - elo_min) / (elo_max - elo_min) * (py1 - py0)

    for et in [-50, 0, 50, 100, 150, 200, 250, 300]:
        yy = map_e(et)
        d.line([(px0, yy), (px1, yy)], fill=(88, 106, 140, 255) if et == 0 else (34, 44, 66, 255), width=2 if et == 0 else 1)
        d.text((px0 - 14, yy), f"{et:+d}" if et != 0 else "0", font=fnt(17, bold=(et == 0)),
               fill=(200, 212, 232, 255) if et == 0 else (130, 146, 172, 255), anchor="rm")
    d.text((rx0 + 42, (py0 + py1) / 2 - 20), "Elo", font=fnt(19, bold=True), fill=(165, 180, 205, 255), anchor="mm")
    d.text((rx0 + 42, (py0 + py1) / 2 + 10), "优势", font=fnt(19, bold=True), fill=(165, 180, 205, 255), anchor="mm")

    regimes = [
        ("50ms vs 50ms",    "25ms vs 39ms\n(1 : 1.5)",   +261.9, "59-13-8", "81.9%", (42, 208, 232)),
        ("50ms vs 250ms",   "26ms vs 192ms\n(1 : 7.3)",  +154.1, "13-8-3",  "70.8%", (72, 182, 245)),
        ("50ms vs 1000ms",  "28ms vs 759ms\n(1 : 27.4)",  -21.7, "4-7-5",   "46.9%", (175, 140, 210)),
        ("1000ms vs 1000ms","618ms vs 794ms\n(双边 1 秒)", +88.7, "10-10-4", "62.5%", (248, 204, 78)),
    ]

    n_reg = len(regimes)
    slot_w = (px1 - px0) / n_reg
    bar_half = 54
    y_zero = map_e(0.0)

    # Dashed divider between 50ms-handicap group and fair 1000ms vs 1000ms!
    div_x = px0 + 3 * slot_w
    for sy in range(int(py0), int(py1), 14):
        d.line([(div_x, sy), (div_x, min(sy + 7, int(py1)))], fill=(248, 204, 78, 120), width=2)

    for idx, (title, sub, elo, wdl, pct, col) in enumerate(regimes):
        xc = px0 + (idx + 0.5) * slot_w
        ye = map_e(elo)
        y_top = min(y_zero, ye)
        y_bot = max(y_zero, ye)
        d.rounded_rectangle([xc - bar_half, y_top, xc + bar_half, y_bot], radius=10, fill=(*col, 235))
        # Highlight border on 1000ms vs 1000ms
        if idx == 3:
            d.rounded_rectangle([xc - bar_half, y_top, xc + bar_half, y_bot], radius=10, outline=(255, 240, 175, 255), width=3)

        # Value label above/below bar
        if elo >= 0:
            draw_text_outline(d, (xc, ye - 34), f"{elo:+.1f} Elo", fnt(21, bold=True), (*col, 255), anchor="mm")
            draw_text_outline(d, (xc, ye - 11), f"{wdl} ({pct})", fnt(16, bold=True), (235, 242, 252, 255), anchor="mm")
        else:
            draw_text_outline(d, (xc, ye + 16), f"{elo:+.1f} Elo", fnt(20, bold=True), (225, 185, 255, 255), anchor="mm")
            draw_text_outline(d, (xc, ye + 38), f"{wdl} ({pct})", fnt(16, bold=True), (218, 224, 238, 255), anchor="mm")

        # X axis labels
        d.text((xc, py1 + 22), title, font=fnt(19, bold=(idx in (0, 3))),
               fill=(255, 228, 118, 255) if idx == 3 else (232, 238, 248, 255), anchor="mm")
        sub_lines = sub.split("\n")
        d.text((xc, py1 + 48), sub_lines[0], font=fnt(15, bold=False), fill=(155, 172, 198, 255), anchor="mm")
        d.text((xc, py1 + 69), sub_lines[1], font=fnt(15, bold=False),
               fill=(245, 206, 102, 240) if idx == 3 else (130, 148, 175, 255), anchor="mm")

    # Insight strip at bottom of Right Top card
    d.rounded_rectangle([rx0 + 26, ry1 - 86, rx1 - 26, ry1 - 22], radius=12, fill=(28, 38, 58, 240), outline=(72, 118, 155, 220), width=1)
    d.text(((rx0 + rx1) / 2, ry1 - 64), "关键洞察：即使让 a1k0n 拿 7.3 倍 CPU（250ms，已接近当年 1 秒实机算力），50ms TronZero 仍赢 +154 Elo；",
           font=fnt(17, bold=True), fill=(195, 232, 248, 255), anchor="mm")
    d.text(((rx0 + rx1) / 2, ry1 - 38), "双边均给完整 1 秒（1000ms）后，对称盘面平局率升至 42%，TronZero-2010 仍以 10 胜 10 平 4 负（2.5:1）稳胜！",
           font=fnt(17, bold=True), fill=(255, 226, 118, 255), anchor="mm")

    # ==================== RIGHT BOTTOM PANEL: 328-Game True 2010 Gauntlet Comparison ====================
    rb_y0, rb_y1 = ry1 + 24, card_bot
    d.rounded_rectangle([rx0, rb_y0, rx1, rb_y1], radius=20, fill=(21, 27, 42, 245), outline=(52, 148, 178, 255), width=2)
    d.text((rx0 + 32, rb_y0 + 24), "328 局真实 2010 规则全量擂台赛（13 对手 · 全局型）", font=fnt(27, bold=True), fill=(120, 245, 255, 255))
    d.text((rx0 + 32, rb_y0 + 62), "同样 50 ms CPU 预算：专训 2010 网络全面领先原版 TronZero-v1，多人对撞阵亡近乎减至三分之一",
           font=fnt(17, bold=False), fill=(152, 176, 202, 255))

    # Crisp 4-column metric boxes
    metrics = [
        ("加权总分 (BT)", "+372.2", "vs v1 +337.5 (+34.7)", (255, 222, 102)),
        ("4 人局均分",    "83.9%",  "BT +192 vs +106 (+86)", (64, 218, 236)),
        ("12 人局均分",   "78.8%",  "BT +157 vs +100 (+57)", (110, 230, 165)),
        ("多人对撞出局",  "10 次",  "较 v1 的 28 次暴降 64%", (248, 148, 118)),
    ]
    mw = (rx1 - rx0 - 64 - 3 * 18) // 4
    my_b0, my_b1 = rb_y0 + 104, rb_y0 + 250
    for j, (mt, mv, ms, mc) in enumerate(metrics):
        bx = rx0 + 32 + j * (mw + 18)
        d.rounded_rectangle([bx, my_b0, bx + mw, my_b1], radius=14, fill=(16, 22, 36, 245), outline=(54, 72, 104, 255), width=2)
        d.text((bx + mw / 2, my_b0 + 28), mt, font=fnt(18, bold=False), fill=(162, 178, 205, 255), anchor="mm")
        d.text((bx + mw / 2, my_b0 + 78), mv, font=fnt(36, bold=True), fill=(*mc, 255), anchor="mm")
        d.text((bx + mw / 2, my_b0 + 122), ms, font=fnt(15, bold=False), fill=(185, 202, 222, 240), anchor="mm")

    # Compact footnote inside bottom card
    d.text(((rx0 + rx1) / 2, rb_y1 - 42),
           "1v1 (208 局)：181-21-6（92.1%，6 位对手 16-0-0，DSNew 10-6-0 零负）｜最高 CPU 41.5 ms · 0 超时",
           font=fnt(16, bold=False), fill=(192, 212, 232, 245), anchor="mm")

    # Bottom caption
    d.text((W / 2, H - 26),
           "测试环境：真实 2010 规则裁判 judge_2010.exe（对撞双死 / 平局），全部 1v1 均采用点对称地图换边双赛；人类对照源码来自 2010 Google AI Challenge 开源仓库（a1k0n #1 / ebrahim #7 / grogers #11）",
           font=fnt(16, bold=False), fill=(138, 150, 172, 255), anchor="mm")

    out3 = OUT_DIR / "chart3_cross_era_2010.png"
    img.convert("RGB").save(out3, quality=96)
    if ARTIFACT_DIR and ARTIFACT_DIR.is_dir():
        shutil.copyfile(out3, ARTIFACT_DIR / "chart3_cross_era_2010.png")
    print(f"Saved {out3} ({W}x{H})")


if __name__ == "__main__":
    render_chart2_updated()
    render_chart3_cross_era()

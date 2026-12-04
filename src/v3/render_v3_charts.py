"""render_v3_charts.py — Render high-DPI dark infographic for TronZero-v3.1 (+530.7 Elo).

Produces:
  chart4_v3_evolution.png (2240 x 1220)

Usage:
  python src/v3/render_v3_charts.py --out_dir charts
"""
import argparse
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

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

_fb, _fr, _fc = None, None, {}


def init_fonts():
    global _fb, _fr
    for p in FONT_BOLD_CANDIDATES:
        if p and os.path.isfile(p):
            _fb = p
            break
    for p in FONT_REG_CANDIDATES:
        if p and os.path.isfile(p):
            _fr = p
            break
    _fb = _fb or _fr
    _fr = _fr or _fb
    if not _fb:
        raise FileNotFoundError("No CJK font found.")


def fnt(sz: int, bold: bool = True):
    k = (sz, bold)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(_fb if bold else _fr, sz)
    return _fc[k]


def rrect(draw, box, r, fill, outline=None, width=1):
    draw.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def dashed_vline(draw, x, y0, y1, color, dash=8, gap=6, width=2):
    y = y0
    while y < y1:
        draw.line([(x, y), (x, min(y + dash, y1))], fill=color, width=width)
        y += dash + gap


def pill_color(w, d, l):
    tot = max(1, w + d + l)
    sc = (w + 0.5 * d) / tot
    if l == 0 and d == 0:
        return (12, 92, 112), (0, 238, 255), (220, 255, 255)   # Perfect sweep
    if l == 0:
        return (18, 86, 72), (56, 235, 165), (225, 255, 240)   # Undefeated
    if sc >= 0.85:
        return (24, 68, 92), (80, 190, 240), (215, 240, 255)
    if sc >= 0.65:
        return (30, 56, 78), (95, 155, 205), (205, 225, 245)
    if sc >= 0.50:
        return (66, 56, 30), (220, 180, 75), (255, 238, 185)
    return (82, 34, 42), (235, 105, 120), (255, 210, 215)


def render_v3_chart(out_path: Path):
    W, H = 2240, 1220
    BG = (11, 16, 27)
    CARD = (17, 24, 39)
    CARD_BORDER = (40, 55, 82)
    CYAN = (0, 238, 255)
    GOLD = (255, 208, 70)
    GREEN = (62, 224, 152)
    BLUE = (92, 165, 255)
    PURPLE = (178, 132, 255)
    MUTED = (148, 166, 194)
    WHITE = (242, 247, 255)

    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # Subtle top glow strip
    for i in range(6):
        c = (0, max(0, 110 - i * 18), max(0, 140 - i * 22))
        d.line([(0, i), (W, i)], fill=c)

    # ---- HEADER ----
    d.text((44, 24), "TronZero-v3.1 极限冲榜全纪录：官方 328 局 +530.7 Elo", font=fnt(38, True), fill=WHITE)
    d.text((44, 74), "严格官方 CPU 预算（首回合 2000 ms / 每回合 50 ms，--full --require-cpu）· 57K 参数单文件 C++ · 全程 0 超时 / 0 崩溃", font=fnt(19, False), fill=MUTED)

    # Top-right highlight KPI badges
    kpis = [
        ("加权总分", "+530.7", "较 v1 +71.9 | 较 Astra +217.6", CYAN),
        ("1v1 战绩", "205-3-0", "+787.5 Elo · 99.28% 零败绩", GOLD),
        ("3~4 人局", "+344.9", "267-1-20 · 92.88% 历史新高", GREEN),
        ("对 Hydrogen", "24-0-0", "正式 CPU 预算 100% 完封", PURPLE),
    ]
    bx = 1230
    for title, val, sub, col in kpis:
        rrect(d, [bx, 22, bx + 234, 108], 12, (20, 30, 48), outline=(col[0] // 2, col[1] // 2, col[2] // 2), width=2)
        d.text((bx + 14, 30), title, font=fnt(15, False), fill=MUTED)
        d.text((bx + 14, 50), val, font=fnt(27, True), fill=col)
        d.text((bx + 14, 84), sub, font=fnt(12, False), fill=(185, 200, 222))
        bx += 246

    # =========================================================================
    # LEFT PANEL: Elo Ladder + Per-Mode Bars + Theoretical Ceilings
    # =========================================================================
    lx0, ly0, lx1, ly1 = 40, 126, 1170, 1176
    rrect(d, [lx0, ly0, lx1, ly1], 16, CARD, outline=CARD_BORDER, width=2)
    d.text((lx0 + 24, ly0 + 18), "一、演进阶梯与分模式实力对比（官方 328 局 --full 参照尺）", font=fnt(24, True), fill=WHITE)
    d.text((lx0 + 24, ly0 + 50), "横轴为 Bradley-Terry Elo（豆包 = 0，差 400 分 ≈ 10:1）；虚线为 challenge.py 虚拟平局正则下的 100% 全胜数学硬上限", font=fnt(14, False), fill=MUTED)

    # Legend
    leg_items = [
        ("加权总分 (50/30/20)", CYAN),
        ("1v1 (50%)", GOLD),
        ("3~4 人局 (30%)", GREEN),
        ("12 人局 (20%)", PURPLE),
    ]
    lgx = lx0 + 24
    lgy = ly0 + 82
    for label, col in leg_items:
        rrect(d, [lgx, lgy + 3, lgx + 18, lgy + 17], 4, col)
        d.text((lgx + 25, lgy), label, font=fnt(15, True), fill=(215, 228, 245))
        lgx += 205 if "加权" in label else 160

    models = [
        ("TronZero Pure (0-ply 裸网)", 167.5, 233.8,  90.6, 117.0, False, "0.03 ms/步 · 无搜索"),
        ("GPT-6 AstraUF (官方 #1)",    313.1, 416.8, 240.3, 162.4, False, "终场原冠军"),
        ("sparring_hard (强档陪练线)",  324.4, 467.7, 212.1, 134.6, False, "官方强档参考线"),
        ("Gemini 4 Hydrogen (1h #1)",  333.3, 455.3, 271.2, 121.3, False, "1h 赛制单模型 #1"),
        ("TronZero-v1 Portable (标量)",407.4, 615.8, 261.5, 105.3, False, "无 AVX-512 · +0"),
        ("TronZero-v1 AVX-512 (rl_v2)",458.8, 683.2, 301.7, 133.4, False, "AVX-512 FMA · +51.4"),
        ("TronZero-v3 (rl_v3/iter13)", 499.3, 743.9, 298.4, 188.9, False, "孤立求解+4×4反制"),
        ("TronZero-v3 (swa_top4)",     507.2, 775.8, 264.4, 200.2, False, "12人峰值 +200.2"),
        ("TronZero-v3.1 (swa_9_14)",   530.7, 787.5, 344.9, 167.4, True,  "全模式割图 · 1v1 0负"),
    ]

    plot_x0 = lx0 + 278
    plot_x1 = lx1 - 78
    max_elo = 860.0

    def ex(val):
        return int(plot_x0 + max(0.0, val) / max_elo * (plot_x1 - plot_x0))

    grid_y0 = ly0 + 122
    grid_y1 = ly1 - 42

    # Grid lines
    for tick in [0, 200, 400, 600, 800]:
        gx = ex(tick)
        d.line([(gx, grid_y0), (gx, grid_y1)], fill=(30, 42, 64), width=1)
        d.text((gx, grid_y1 + 8), f"+{tick}" if tick > 0 else "0", font=fnt(14, False), fill=MUTED, anchor="ma")

    # Theoretical 100%-sweep ceiling lines
    x_ceil_tot = ex(723.5)
    x_ceil_1v1 = ex(827.1)
    dashed_vline(d, x_ceil_tot, grid_y0, grid_y1, (0, 165, 185), dash=7, gap=6, width=2)
    dashed_vline(d, x_ceil_1v1, grid_y0, grid_y1, (220, 175, 50), dash=7, gap=6, width=2)
    d.text((x_ceil_tot - 6, grid_y0 - 2), "总分全胜上限 +723.5", font=fnt(12, True), fill=(0, 210, 230), anchor="rd")
    d.text((lx1 - 24, grid_y0 - 20), "1v1 全胜上限 +827.1", font=fnt(12, True), fill=(245, 200, 75), anchor="rd")

    row_h = (grid_y1 - grid_y0 - 10) / len(models)
    for idx, (name, tot, e1, e4, e12, is_champ, note) in enumerate(models):
        ry = int(grid_y0 + 8 + idx * row_h)
        if is_champ:
            rrect(d, [lx0 + 14, ry - 6, lx1 - 14, int(ry + row_h - 6)], 10, (14, 42, 62), outline=(0, 200, 225), width=2)
        elif idx % 2 == 1:
            rrect(d, [lx0 + 14, ry - 4, lx1 - 14, int(ry + row_h - 8)], 8, (21, 30, 48))

        # Left label
        name_col = CYAN if is_champ else (WHITE if "TronZero" in name else (200, 214, 234))
        d.text((lx0 + 24, ry + 12), name, font=fnt(16 if is_champ else 15, True), fill=name_col)
        d.text((lx0 + 24, ry + 36), note, font=fnt(12, False), fill=(155, 215, 230) if is_champ else MUTED)

        # 4 stacked slim horizontal bars per row
        by = ry + 6
        bars = [
            (tot, CYAN if is_champ else (38, 185, 215), 18, True),
            (e1,  GOLD if is_champ else (218, 174, 58), 12, False),
            (e4,  GREEN if is_champ else (52, 182, 128), 12, False),
            (e12, PURPLE if is_champ else (142, 108, 214), 12, False),
        ]
        for val, col, bh, main_bar in bars:
            x_end = ex(val)
            rrect(d, [plot_x0, by, max(plot_x0 + 6, x_end), by + bh], 4, col)
            txt = f"+{val:.1f}"
            d.text((x_end + 8, by + bh // 2), txt, font=fnt(14 if main_bar else 12, main_bar), fill=col if main_bar else (210, 224, 240), anchor="lm")
            by += bh + 5

    # =========================================================================
    # TOP-RIGHT PANEL: TronZero-v3.1 Official 328-Game Per-Opponent Matrix
    # =========================================================================
    rx0, ry0, rx1, ry1 = 1196, 126, 2200, 742
    rrect(d, [rx0, ry0, rx1, ry1], 16, CARD, outline=CARD_BORDER, width=2)
    d.text((rx0 + 24, ry0 + 18), "二、TronZero-v3.1 (swa_9_14) 官方 328 局逐对手战绩矩阵", font=fnt(23, True), fill=WHITE)
    d.text((rx0 + 24, ry0 + 49), "1v1 全部 13 名对手零负（11 位 16-0-0 横扫）· 4 人局 92.88% · 12 人局 79.73% · 峰值 CPU 45.0 ms", font=fnt(14, False), fill=MUTED)

    opponents = [
        ("sparring_hard", "+324", (15, 1, 0), (13, 1, 6), (11, 0, 7)),
        ("AstraUF",       "+313", (14, 2, 0), (12, 0, 3), (10, 0, 11)),
        ("DSNew",         "+128", (16, 0, 0), (15, 0, 4), (16, 0, 4)),
        ("Mistral",       "+120", (16, 0, 0), (21, 0, 2), (16, 0, 5)),
        ("LongCat",       "+13",  (16, 0, 0), (16, 0, 1), (17, 1, 3)),
        ("Doubao",        "+0",   (16, 0, 0), (16, 0, 0), (12, 0, 9)),
        ("Step",          "-9",   (16, 0, 0), (27, 0, 2), (23, 0, 1)),
        ("Pangu",         "-193", (16, 0, 0), (21, 0, 1), (20, 0, 1)),
        ("Hunyuan",       "-221", (16, 0, 0), (29, 0, 0), (15, 0, 6)),
        ("Qwen27B",       "-265", (16, 0, 0), (30, 0, 0), (19, 0, 1)),
        ("Mercury",       "-276", (16, 0, 0), (23, 0, 0), (14, 0, 4)),
        ("Wenxin",        "-276", (16, 0, 0), (25, 0, 0), (15, 0, 1)),
        ("Dots",          "-408", (16, 0, 0), (19, 0, 1), (22, 0, 0)),
    ]

    # Column headers
    hy = ry0 + 82
    cols_x = [rx0 + 26, rx0 + 210, rx0 + 345, rx0 + 575, rx0 + 805]
    headers = ["对手", "官方分", "1v1 (208 局)", "4 人局 (96 局)", "12 人局 (24 局)"]
    for cx, htxt in zip(cols_x, headers):
        d.text((cx, hy), htxt, font=fnt(14, True), fill=MUTED)
    d.line([(rx0 + 22, hy + 24), (rx1 - 22, hy + 24)], fill=(42, 56, 82), width=1)

    mrow_h = 37
    my = hy + 30
    for idx, (opp, ref_s, r1, r4, r12) in enumerate(opponents):
        if idx % 2 == 1:
            d.rectangle([rx0 + 20, my - 2, rx1 - 20, my + mrow_h - 4], fill=(21, 30, 48))
        oc = GOLD if opp in ("sparring_hard", "AstraUF") else WHITE
        d.text((cols_x[0], my + 7), opp, font=fnt(15, True), fill=oc)
        d.text((cols_x[1], my + 8), ref_s, font=fnt(14, False), fill=MUTED)
        for ci, (w, dr, l) in enumerate([r1, r4, r12]):
            px = cols_x[ci + 2] - 12
            bg_c, bd_c, tx_c = pill_color(w, dr, l)
            rrect(d, [px, my + 2, px + 186, my + mrow_h - 6], 7, bg_c, outline=bd_c, width=1)
            tot = w + dr + l
            pct = (w + 0.5 * dr) / tot * 100.0
            d.text((px + 12, my + 7), f"{w}-{dr}-{l}", font=fnt(14, True), fill=tx_c)
            d.text((px + 174, my + 8), f"{pct:5.1f}%", font=fnt(13, False), fill=tx_c, anchor="ra")
        my += mrow_h

    # =========================================================================
    # BOTTOM-RIGHT PANEL: Formal H2H & Upgrade Waterfall Attribution
    # =========================================================================
    bx0, by0, bx1, by1 = 1196, 764, 2200, 1176
    rrect(d, [bx0, by0, bx1, by1], 16, CARD, outline=CARD_BORDER, width=2)
    d.text((bx0 + 24, by0 + 18), "三、正式 CPU 预算直面对抗与升级归因拆解", font=fnt(23, True), fill=WHITE)

    # 4 H2H cards (2x2 grid)
    h2h_cards = [
        ("v3.1 vs Gemini 4 Hydrogen (+333.3)", "24 胜 0 平 0 负", "1v1 正式 50ms · 100.0% 完封", PURPLE),
        ("v3.1 vs TronZero-v1 (+458.8)", "25 胜 2 平 13 负", "1v1 +107.5 Elo · 12p 0.541 vs 0.459", CYAN),
        ("v3 (iter13) vs TronZero-v1 (+458.8)", "26 胜 4 平 10 负", "1v1 +147.2 Elo · 70.0% 净胜", GOLD),
        ("v3.1 vs 三强同桌 [Astra+DSNew+Hard]", "86.11% 均分", "24 局 4 人压测 17 次第 1（此前 75.7%）", GREEN),
    ]
    cw, ch = 468, 92
    for i, (t, big, sub, col) in enumerate(h2h_cards):
        cx = bx0 + 24 + (i % 2) * (cw + 20)
        cy = by0 + 62 + (i // 2) * (ch + 14)
        rrect(d, [cx, cy, cx + cw, cy + ch], 10, (22, 33, 52), outline=(col[0] // 2, col[1] // 2, col[2] // 2), width=2)
        d.text((cx + 16, cy + 10), t, font=fnt(14, True), fill=(215, 228, 246))
        d.text((cx + 16, cy + 34), big, font=fnt(24, True), fill=col)
        d.text((cx + 16, cy + 68), sub, font=fnt(13, False), fill=MUTED)

    # Upgrade Attribution Waterfall Strip at bottom
    wy0 = by0 + 284
    d.text((bx0 + 24, wy0), "从 v1 标量到 v3.1 终极版：+123.3 Elo 净增益来源拆解", font=fnt(16, True), fill=WHITE)
    stages = [
        ("v1 标量基线", "+407.4", "基础 57K + SM-MCTS", (70, 125, 195), 0.30),
        ("+51.4 AVX-512", "+458.8", "3~4× 推理加速", (50, 175, 210), 0.22),
        ("+48.4 v3 引擎+RL", "+507.2", "孤立求解 + 4×4反制 + 12p强化", (0, 210, 195), 0.27),
        ("+23.5 v3.1 融合", "+530.7", "全模式割图 + swa_9_14", (245, 196, 55), 0.21),
    ]
    wx = bx0 + 24
    total_w = bx1 - bx0 - 48 - 3 * 12
    for name, score, desc, col, frac in stages:
        sw = int(total_w * frac)
        rrect(d, [wx, wy0 + 30, wx + sw, wy0 + 108], 10, (col[0] // 5 + 12, col[1] // 5 + 16, col[2] // 5 + 24), outline=col, width=2)
        d.text((wx + 12, wy0 + 38), name, font=fnt(14, True), fill=col)
        d.text((wx + 12, wy0 + 60), score, font=fnt(20, True), fill=WHITE)
        d.text((wx + 12, wy0 + 86), desc, font=fnt(12, False), fill=(190, 206, 226))
        wx += sw + 12

    # Footer
    d.text((44, H - 30), "TronZero Project · github.com/0x1a551e2/TronZero · All official benchmarks verified via challenge.py --full --require-cpu (328 games, 0 timeouts)", font=fnt(13, False), fill=(108, 126, 154))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, optimize=True)
    print(f"Saved {out_path} ({W}x{H}, {out_path.stat().st_size/1024:.1f} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="charts")
    args = ap.parse_args()
    init_fonts()
    render_v3_chart(Path(args.out_dir) / "chart4_v3_evolution.png")


if __name__ == "__main__":
    main()

"""render_gpu_charts.py — Render high-DPI dark Elo & Scaling infographics for TronZero-GPU (TronNet-XL, 2.35M params).

Produces:
  1. chart5_gpu_scaling_elo.png   (2240 x 1240) — Model Scaling (57K -> 2.35M), 12p +271.4 Breakthrough & Fair 1-GPU H2H
  2. chart6_full_elo_roadmap.png  (2240 x 1160) — Complete TronZero Family 3-Mode Elo Roadmap (1v1 / 3-4p / 12p)

Usage:
  python src/gpu/render_gpu_charts.py --out_dir charts
"""
import argparse
import json
import math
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


def dashed_vline(draw, x, y0, y1, color, dash=7, gap=5, width=2):
    y = y0
    while y < y1:
        draw.line([(x, y), (x, min(y + dash, y1))], fill=color, width=width)
        y += dash + gap


def dashed_hline(draw, x0, x1, y, color, dash=7, gap=5, width=2):
    x = x0
    while x < x1:
        draw.line([(x, y), (min(x + dash, x1), y)], fill=color, width=width)
        x += dash + gap


# Palette
BG = (11, 16, 27)
CARD = (17, 24, 39)
BORDER = (40, 56, 84)
CYAN = (0, 238, 255)
GOLD = (255, 208, 70)
GREEN = (62, 224, 152)
BLUE = (92, 165, 255)
PURPLE = (186, 134, 255)
MAGENTA = (255, 96, 180)
ORANGE = (255, 148, 66)
MUTED = (148, 166, 194)
WHITE = (242, 247, 255)


def render_chart5(out_path: Path):
    """chart5_gpu_scaling_elo.png: 4-panel GPU scaling, 0-ply jump, 12p +271.4 breakthrough & 1-GPU H2H."""
    W, H = 2240, 1240
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # Top accent bar
    for i in range(6):
        d.line([(0, i), (W, i)], fill=(max(0, 130 - i * 20), max(0, 50 - i * 8), max(0, 180 - i * 26)))

    # Header
    d.text((44, 24), "TronZero-GPU（TronNet-XL · 235 万参数）规模缩放与 Elo 突破", font=fnt(32, True), fill=WHITE)
    d.text((44, 68), "41.1× 参数扩容 + 21×21×22 全盘双尺度宏视野 · RTX 5080 BF16 CUDA-Graph · 严格 ≤ 44.5 ms 端到端墙钟（0 超时）", font=fnt(17, False), fill=MUTED)

    # Top-right KPI badges
    kpis = [
        ("12 人局新纪录", "+271.4", "232-0-32 (87.9%) · 超 v3.1 +104", PURPLE),
        ("单卡 vs v3.1 4人", "0.7083", "1 GPU vs 3×v3.1 · 14/24 夺冠!", GREEN),
        ("单卡 vs v3.1 1v1", "+88.7", "24胜-2平-14负 (62.5%) · 0超时", CYAN),
        ("0-ply 纯裸网", "+289.8", "1v1 +510.4 · 零搜索横扫 Astra", GOLD),
    ]
    bx = 1236
    for t, v, sub, col in kpis:
        rrect(d, [bx, 20, bx + 232, 106], 12, (20, 30, 48), outline=(col[0] // 2, col[1] // 2, col[2] // 2), width=2)
        d.text((bx + 14, 28), t, font=fnt(14, False), fill=MUTED)
        d.text((bx + 14, 48), v, font=fnt(27, True), fill=col)
        d.text((bx + 14, 82), sub, font=fnt(12, False), fill=(188, 204, 224))
        bx += 244

    # =========================================================================
    # PANEL 1 (Top-Left): Total Elo Leaderboard (incl. 4-way shared vs 1-GPU H2H)
    # =========================================================================
    p1 = (40, 124, 1140, 684)
    rrect(d, p1, 16, CARD, outline=BORDER, width=2)
    d.text((p1[0] + 24, p1[1] + 18), "一、总分天梯：从 0-ply 裸网、CPU 极限到 RTX 5080 大模型", font=fnt(22, True), fill=WHITE)
    d.text((p1[0] + 24, p1[1] + 48), "蓝色为官方 328/82 局实测；顶部紫粉条为单卡无争抢正式 50 ms H2H 实测锚定实力（相对 v3.1 加权 +109.5 Elo）", font=fnt(13, False), fill=MUTED)

    rows = [
        ("TronZero-v1 Pure (57K · 0-ply)",     167.5, (90, 140, 190),  "无搜索 0.03 ms"),
        ("TronZero-GPU Pure (2.35M · 0-ply)",  289.8, GOLD,            "无搜索 · 较 v1 +122.3"),
        ("GPT-6 AstraUF (官方 #1)",             313.1, (82, 175, 118),  "终场原冠军"),
        ("sparring_hard (强档陪练线)",          324.4, (130, 160, 195), "强档参考线"),
        ("Gemini 4 Hydrogen (1h 赛制 #1)",      333.3, (118, 155, 240), "1h 单模型 #1"),
        ("TronZero-v1 Portable (57K 标量)",     407.4, (62, 160, 215),  "标量 CPU"),
        ("TronZero-v1 AVX-512 (57K)",           458.8, (35, 190, 220),  "AVX-512 FMA"),
        ("TronZero-v3 swa_top4 (57K)",          507.2, (0, 212, 200),   "12p +200.2"),
        ("TronZero-GPU (2.35M · 4路共享单卡)",  517.1, PURPLE,          "328局实测 · 12p +271.4!"),
        ("TronZero-v3.1 swa_9_14 (57K 极限)",   530.7, CYAN,            "328局实测 · 1v1 205-3-0"),
        ("TronZero-GPU (2.35M · 单卡无争抢*)",  640.2, MAGENTA,         "vs v3.1 H2H 加权 +109.5"),
    ]
    x_bar0 = p1[0] + 302
    x_bar1 = p1[2] - 88
    max_e = 750.0
    bx_map = lambda v: int(x_bar0 + max(0.0, v) / max_e * (x_bar1 - x_bar0))

    gy0, gy1 = p1[1] + 82, p1[3] - 42
    for tk in [0, 200, 400, 600]:
        gx = bx_map(tk)
        d.line([(gx, gy0), (gx, gy1)], fill=(30, 42, 64), width=1)
        d.text((gx, gy1 + 8), f"+{tk}" if tk > 0 else "0", font=fnt(13, False), fill=MUTED, anchor="ma")
    x_ceil = bx_map(723.5)
    dashed_vline(d, x_ceil, gy0, gy1, (0, 175, 195), width=2)
    d.text((x_ceil - 4, gy0 - 2), "328局100%全胜上限 +723.5", font=fnt(12, True), fill=(0, 215, 235), anchor="rd")

    rh = (gy1 - gy0 - 6) / len(rows)
    for i, (name, val, col, tag) in enumerate(rows):
        ry = int(gy0 + 4 + i * rh)
        is_gpu = ("GPU" in name)
        if name.endswith("*)"):
            rrect(d, [p1[0] + 14, ry - 2, p1[2] - 14, int(ry + rh - 4)], 8, (46, 20, 46), outline=MAGENTA, width=2)
        elif "4路共享" in name:
            rrect(d, [p1[0] + 14, ry - 2, p1[2] - 14, int(ry + rh - 4)], 8, (30, 24, 52), outline=(140, 100, 215), width=1)
        d.text((p1[0] + 22, ry + int(rh * 0.44)), name, font=fnt(14, is_gpu or "v3.1" in name), fill=WHITE if is_gpu or "v3.1" in name else (195, 210, 232), anchor="lm")
        xe = bx_map(val)
        bar_y0, bar_y1 = ry + 6, int(ry + rh - 10)
        rrect(d, [x_bar0, bar_y0, xe, bar_y1], 5, col)
        if name.endswith("*)"):
            for hx in range(x_bar0 + 12, xe - 8, 18):
                d.line([(hx, bar_y1), (hx + 8, bar_y0)], fill=(208, 56, 138), width=2)
        d.text((xe + 8, (bar_y0 + bar_y1) // 2), f"+{val:.1f}", font=fnt(14, True), fill=col, anchor="lm")
        d.text((x_bar0 - 10, (bar_y0 + bar_y1) // 2), "", font=fnt(11, False), fill=MUTED)
        # Put short tag inside or right of score if room
        if val >= 280 and not name.endswith("*)"):
            d.text((xe - 8, (bar_y0 + bar_y1) // 2), tag, font=fnt(11, True), fill=(12, 20, 32), anchor="rm")
        elif name.endswith("*)"):
            d.text((xe - 10, (bar_y0 + bar_y1) // 2), tag, font=fnt(12, True), fill=(255, 240, 250), anchor="rm")

    # =========================================================================
    # PANEL 2 (Top-Right): 0-ply Pure Network Scaling (57K -> 2.35M, ZERO Search!)
    # =========================================================================
    p2 = (1164, 124, 2200, 684)
    rrect(d, p2, 16, CARD, outline=BORDER, width=2)
    d.text((p2[0] + 24, p2[1] + 18), "二、纯模型规模效应：0-ply 裸网络（完全不搜索）性能跃迁", font=fnt(22, True), fill=WHITE)
    d.text((p2[0] + 24, p2[1] + 48), "单次前向推理直接落子：参数从 57K (13×13) 扩至 235 万 (21×21×22 全盘双尺度)，1v1 暴涨 +276.6 Elo！", font=fnt(13, False), fill=MUTED)

    # Grouped vertical bar comparison
    metrics = [
        ("1v1 实力 (Elo)",     233.8, 510.4, "+276.6", GOLD),
        ("3~4 人局 (Elo)",      90.6, 103.6, "+13.0",  GREEN),
        ("加权总分 (Elo)",     167.5, 289.8, "+122.3", CYAN),
        ("对 v3.1 裸网 Elo差",   0.0, 236.3, "+236.3", PURPLE),
    ]
    cx0, cy0, cx1, cy1 = p2[0] + 64, p2[1] + 106, p2[2] - 36, p2[1] + 382
    max_y = 560.0
    ymap = lambda v: int(cy1 - max(0.0, v) / max_y * (cy1 - cy0))

    for tk in [0, 100, 200, 300, 400, 500]:
        gy = ymap(tk)
        d.line([(cx0, gy), (cx1, gy)], fill=(30, 42, 64), width=1)
        d.text((cx0 - 10, gy), f"+{tk}" if tk > 0 else "0", font=fnt(13, False), fill=MUTED, anchor="rm")
    # AstraUF 1v1 reference line (+416.8)
    y_astra = ymap(416.8)
    dashed_hline(d, cx0, cx1, y_astra, (90, 195, 130), width=2)
    d.text((cx1 - 4, y_astra - 6), "AstraUF 官方 1v1 水平 (+416.8)", font=fnt(12, True), fill=(110, 220, 150), anchor="rd")

    # Legend for panel 2
    rrect(d, [p2[0] + 64, p2[1] + 76, p2[0] + 82, p2[1] + 90], 3, (78, 118, 168))
    d.text((p2[0] + 88, p2[1] + 74), "TronZero-v1 Pure (57K · 13×13)", font=fnt(13, True), fill=(180, 205, 232))
    rrect(d, [p2[0] + 340, p2[1] + 76, p2[0] + 358, p2[1] + 90], 3, GOLD)
    d.text((p2[0] + 364, p2[1] + 74), "TronZero-GPU Pure (2.35M · 21×21×22 全盘)", font=fnt(13, True), fill=GOLD)

    gw = (cx1 - cx0) / len(metrics)
    for i, (lbl, v_old, v_new, delta, col) in enumerate(metrics):
        gcx = int(cx0 + (i + 0.5) * gw)
        bw = 54
        # Old bar
        if v_old > 0:
            y0 = ymap(v_old)
            rrect(d, [gcx - bw - 8, y0, gcx - 8, cy1], 6, (68, 108, 158))
            d.text((gcx - bw // 2 - 8, y0 - 8), f"+{v_old:.1f}", font=fnt(13, True), fill=(175, 200, 230), anchor="md")
        else:
            d.text((gcx - bw // 2 - 8, cy1 - 12), "基准 0", font=fnt(12, False), fill=MUTED, anchor="md")
        # New bar
        y1 = ymap(v_new)
        rrect(d, [gcx + 8, y1, gcx + bw + 8, cy1], 6, col)
        d.text((gcx + bw // 2 + 8, y1 - 8), f"+{v_new:.1f}", font=fnt(14, True), fill=col, anchor="md")
        # Delta pill
        rrect(d, [gcx - 42, cy1 + 10, gcx + 42, cy1 + 34], 8, (col[0] // 5 + 12, col[1] // 5 + 14, col[2] // 5 + 20), outline=col, width=1)
        d.text((gcx, cy1 + 22), delta, font=fnt(12, True), fill=col, anchor="mm")
        d.text((gcx, cy1 + 48), lbl, font=fnt(14, True), fill=WHITE, anchor="ma")

    # Zero-search 1v1 highlight callout strip
    sy0 = p2[3] - 96
    rrect(d, [p2[0] + 24, sy0, p2[2] - 24, p2[3] - 20], 12, (24, 34, 54), outline=(210, 170, 60), width=1)
    d.text((p2[0] + 42, sy0 + 12), "0-ply 纯裸网 1v1 实测战绩（52 局：50 胜 0 平 2 负，96.2% 胜率，完全零搜索！）", font=fnt(15, True), fill=GOLD)
    d.text((p2[0] + 42, sy0 + 40), "4-0-0 零封 AstraUF (+313) · 4-0-0 零封 sparring_hard (+324) · 4-0-0 零封 DSNew · 4-0-0 零封 Mistral · 仅负于 Doubao/Hunyuan 各 1 局", font=fnt(13, False), fill=(215, 228, 246))

    # =========================================================================
    # PANEL 3 (Bottom-Left): 12p +271.4 All-Time Record & Per-Opponent Bars
    # =========================================================================
    p3 = (40, 706, 1140, 1192)
    rrect(d, p3, 16, CARD, outline=BORDER, width=2)
    d.text((p3[0] + 24, p3[1] + 18), "三、12 人混战历史级突破：+271.4 Elo（232 胜 0 平 32 负，87.88%）", font=fnt(22, True), fill=WHITE)
    d.text((p3[0] + 24, p3[1] + 48), "全盘 43×43 宏观视野彻底攻克 41×41 大图视野盲区：较 v3.1 (+167.4) 暴涨 +104.0 Elo，较 AstraUF (+162.4) 领先 +109.0 Elo", font=fnt(13, False), fill=MUTED)

    # Left sub-area: 12p milestone progression bars
    m12 = [
        ("Hydrogen",  121.3, (110, 145, 220)),
        ("v1 AVX512", 133.4, (65, 165, 210)),
        ("Hard",      134.6, (125, 155, 185)),
        ("AstraUF",   162.4, (85, 185, 125)),
        ("v3.1",      167.4, CYAN),
        ("v3 swa",    200.2, (0, 210, 185)),
        ("GPU (4路)", 271.4, PURPLE),
    ]
    mx0, my0, mx1, my1 = p3[0] + 28, p3[1] + 88, p3[0] + 430, p3[3] - 28
    rrect(d, [mx0, my0, mx1, my1], 10, (21, 30, 48), outline=(42, 58, 86), width=1)
    d.text((mx0 + 14, my0 + 10), "12 人局官方 328 局 Elo 跃迁", font=fnt(15, True), fill=WHITE)
    bx0_12, bx1_12 = mx0 + 98, mx1 - 66
    row12_h = (my1 - my0 - 44) / len(m12)
    for idx, (nm, val, col) in enumerate(m12):
        ry = int(my0 + 38 + idx * row12_h)
        d.text((mx0 + 14, ry + int(row12_h * 0.45)), nm, font=fnt(13, "GPU" in nm), fill=WHITE if "GPU" in nm else (200, 214, 232), anchor="lm")
        xe = int(bx0_12 + val / 300.0 * (bx1_12 - bx0_12))
        rrect(d, [bx0_12, ry + 5, xe, int(ry + row12_h - 9)], 5, col)
        d.text((xe + 6, ry + int(row12_h * 0.45)), f"+{val:.1f}", font=fnt(13, True), fill=col, anchor="lm")

    # Right sub-area: TronZero-GPU 12p 13-opponent W-L pills (2 columns)
    opp12 = [
        ("Dots",          22, 0), ("Pangu",         21, 0),
        ("Mistral",       20, 1), ("LongCat",       20, 1),
        ("Hunyuan",       20, 1), ("Qwen27B",       19, 1),
        ("Mercury",       17, 1), ("Wenxin",        15, 1),
        ("DSNew",         18, 2), ("Doubao",        17, 4),
        ("Step",          19, 5), ("sparring_hard", 12, 6),
        ("AstraUF",       12, 9),
    ]
    ox0, oy0, ox1, oy1 = p3[0] + 450, p3[1] + 88, p3[2] - 24, p3[3] - 28
    rrect(d, [ox0, oy0, ox1, oy1], 10, (21, 30, 48), outline=(42, 58, 86), width=1)
    d.text((ox0 + 16, oy0 + 10), "TronZero-GPU 12 人局逐对手战绩（24 局，232-0-32）", font=fnt(15, True), fill=WHITE)
    col_w = (ox1 - ox0 - 36) // 2
    for i, (nm, w, l) in enumerate(opp12):
        ci = i // 7
        ri = i % 7
        px = ox0 + 14 + ci * (col_w + 10)
        py = oy0 + 40 + ri * 46
        pct = w / (w + l) * 100.0
        col = CYAN if l == 0 else (PURPLE if pct >= 85 else (GREEN if pct >= 70 else GOLD))
        rrect(d, [px, py, px + col_w - 4, py + 38], 7, (26, 38, 60), outline=(col[0] // 2, col[1] // 2, col[2] // 2), width=1)
        # Background fill bar proportional to winrate
        fill_w = int((col_w - 8) * pct / 100.0)
        rrect(d, [px + 2, py + 2, px + 2 + fill_w, py + 36], 6, (col[0] // 6 + 14, col[1] // 6 + 18, col[2] // 6 + 26))
        d.text((px + 10, py + 19), nm, font=fnt(13, True), fill=WHITE, anchor="lm")
        d.text((px + col_w - 14, py + 19), f"{w}-0-{l} ({pct:4.0f}%)", font=fnt(13, True), fill=col, anchor="rm")

    # =========================================================================
    # PANEL 4 (Bottom-Right): Fair 1-GPU H2H vs v3.1 + 8-Iter RL Training Curve
    # =========================================================================
    p4 = (1164, 706, 2200, 1192)
    rrect(d, p4, 16, CARD, outline=BORDER, width=2)
    d.text((p4[0] + 24, p4[1] + 18), "四、单卡无争抢正式 H2H vs v3.1 (+530.7) 与 8 轮 GPU RL 轨迹", font=fnt(22, True), fill=WHITE)
    d.text((p4[0] + 24, p4[1] + 48), "左：1 台 GPU 独占 RTX 5080 (≤44.5 ms 墙钟) 对阵 v3.1 (50 ms CPU)；右：同模拟量各模式训练胜率曲线", font=fnt(13, False), fill=MUTED)

    # Left cards: 3 mode formal H2H vs v3.1
    hcards = [
        ("1v1 正式直面 (40 局)", "24 胜 2 平 14 负", "胜率 62.5% · +88.7 Elo", CYAN),
        ("4 人局 (1 GPU vs 3×v3.1)", "均分 0.7083", "14/24 夺冠 (58.3%) · ≈ +154 Elo", GREEN),
        ("12 人局 (1 GPU vs 11×v3.1)", "均分 0.6326", "基准 0.500 · ≈ +94 Elo", PURPLE),
    ]
    hc_x0 = p4[0] + 24
    for idx, (t, big, sub, col) in enumerate(hcards):
        cy = p4[1] + 86 + idx * 126
        rrect(d, [hc_x0, cy, hc_x0 + 356, cy + 112], 11, (22, 33, 52), outline=(col[0] // 2, col[1] // 2, col[2] // 2), width=2)
        d.text((hc_x0 + 16, cy + 12), t, font=fnt(14, True), fill=(212, 226, 245))
        d.text((hc_x0 + 16, cy + 38), big, font=fnt(25, True), fill=col)
        d.text((hc_x0 + 16, cy + 78), sub, font=fnt(13, False), fill=MUTED)

    # Right chart: 8-iter RL + SWA equal-sims score vs TronZero-v3.1
    gx0, gy0, gx1, gy1 = p4[0] + 422, p4[1] + 108, p4[2] - 28, p4[3] - 58
    rrect(d, [gx0 - 26, gy0 - 24, gx1 + 10, gy1 + 42], 10, (21, 30, 48), outline=(42, 58, 86), width=1)
    # Historical data from train_gpu.py rl_gpu_history + swa_top4
    iters_lbl = ["D0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "SWA"]
    s_pure = [0.742, 0.796, 0.725, 0.700, 0.771, 0.729, 0.733, 0.775, 0.788, 0.729]
    s_4p   = [0.630, 0.528, 0.574, 0.560, 0.549, 0.593, 0.593, 0.616, 0.549, 0.627]
    s_12p  = [0.522, 0.584, 0.591, 0.570, 0.594, 0.575, 0.567, 0.589, 0.579, 0.564]
    s_2p   = [0.583, 0.583, 0.483, 0.483, 0.550, 0.375, 0.425, 0.492, 0.508, 0.567]

    ymin, ymax = 0.35, 0.85
    px_map = lambda i: int(gx0 + 14 + i / (len(iters_lbl) - 1) * (gx1 - gx0 - 28))
    py_map = lambda v: int(gy1 - (v - ymin) / (ymax - ymin) * (gy1 - gy0))

    for tk in [0.40, 0.50, 0.60, 0.70, 0.80]:
        yy = py_map(tk)
        if abs(tk - 0.50) < 1e-6:
            dashed_hline(d, gx0, gx1, yy, (180, 195, 220), width=2)
        else:
            d.line([(gx0, yy), (gx1, yy)], fill=(34, 46, 70), width=1)
        d.text((gx0 - 6, yy), f"{int(tk*100)}%", font=fnt(11, False), fill=WHITE if abs(tk - 0.50) < 1e-6 else MUTED, anchor="rm")
    d.text((gx1 - 6, py_map(0.50) + 6), "v3.1 (+530.7) 均势线 50%", font=fnt(11, True), fill=(195, 210, 232), anchor="ra")

    for i, lb in enumerate(iters_lbl):
        d.text((px_map(i), gy1 + 10), lb, font=fnt(12, lb == "SWA"), fill=GOLD if lb == "SWA" else MUTED, anchor="ma")

    for series, col, nm in [
        (s_pure, GOLD,   "0-ply 裸网"),
        (s_4p,   GREEN,  "4人 MCTS"),
        (s_12p,  PURPLE, "12人 MCTS"),
        (s_2p,   CYAN,   "1v1 MCTS"),
    ]:
        pts = [(px_map(i), py_map(v)) for i, v in enumerate(series)]
        d.line(pts, fill=col, width=3)
        for j, (x, y) in enumerate(pts):
            r = 6 if j == len(pts) - 1 else 4
            d.ellipse([x - r, y - r, x + r, y + r], fill=col, outline=BG, width=1)

    # Compact legend at top of RL subplot
    lgx = gx0
    for nm, col in [("0-ply裸网", GOLD), ("4人MCTS", GREEN), ("12人MCTS", PURPLE), ("1v1 MCTS", CYAN)]:
        rrect(d, [lgx, gy0 - 18, lgx + 14, gy0 - 8], 3, col)
        d.text((lgx + 19, gy0 - 20), nm, font=fnt(12, True), fill=col)
        lgx += 126

    # Footer
    d.text((44, H - 28), "TronZero Project · github.com/0x1a551e2/TronZero · *单卡无争抢折算基于公平 workers=1 正式 50 ms 对阵 v3.1 (+530.7) 的全模式实测胜率换算", font=fnt(13, False), fill=(108, 126, 154))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, optimize=True)
    print(f"Saved {out_path} ({W}x{H}, {out_path.stat().st_size/1024:.1f} KB)")


def render_chart6(out_path: Path):
    """chart6_full_elo_roadmap.png: 3-column mode-by-mode Elo roadmap (1v1 / 3-4p / 12p) across all bots."""
    W, H = 2240, 1160
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    for i in range(6):
        d.line([(0, i), (W, i)], fill=(0, max(0, 120 - i * 20), max(0, 155 - i * 24)))

    d.text((44, 24), "TronZero 全家族分模式 Elo 实力全景图（1v1 / 3～4 人 / 12 人）", font=fnt(36, True), fill=WHITE)
    d.text((44, 72), "同一把官方终场强对手榜刻度（豆包 = 0，强 10 倍 = +400），直观呈现各代升级在三种局型中的收益分布与理论上限", font=fnt(18, False), fill=MUTED)

    panels = [
        ("1v1 单挑模式（权重 50%）", 827.1, 900.0, GOLD, [
            ("Doubao (基准)",            0.0,   (110, 125, 150), ""),
            ("TronZero-v1 Pure (57K)",  233.8,  (90, 140, 190),  "0-ply"),
            ("DeepSeek V4.1 (DSNew)",   277.0,  (80, 130, 225),  ""),
            ("Mistral Large 4",         383.3,  (230, 125, 50),  ""),
            ("GPT-6 AstraUF (官方#1)",  416.8,  (85, 185, 125),  ""),
            ("Gemini 4 Hydrogen",       455.3,  (118, 155, 240), "1h #1"),
            ("sparring_hard (陪练线)",  467.7,  (135, 165, 195), ""),
            ("TronZero-GPU Pure (2.35M)",510.4, GOLD,            "0-ply 50-0-2!"),
            ("TronZero-v1 Portable",    615.8,  (60, 165, 215),  ""),
            ("TronZero-v1 AVX-512",     683.2,  (35, 195, 220),  ""),
            ("TronZero-GPU (4路共享)",  734.2,  PURPLE,          "203-2-3"),
            ("TronZero-v3 swa_top4",    775.8,  (0, 212, 195),   "205-2-1"),
            ("TronZero-v3.1 swa_9_14",  787.5,  CYAN,            "205-3-0 零负!"),
            ("TronZero-GPU (单卡锚定*)",876.2,  MAGENTA,         "vs v3.1 +88.7"),
        ]),
        ("3～4 人混战模式（权重 30%）", 621.1, 640.0, GREEN, [
            ("Doubao (基准)",            0.0,   (110, 125, 150), ""),
            ("DeepSeek V4.1 (DSNew)",    9.0,   (80, 130, 225),  ""),
            ("TronZero-v1 Pure (57K)",  90.6,   (90, 140, 190),  "0-ply"),
            ("TronZero-GPU Pure (2.35M)",103.6, GOLD,            "0-ply"),
            ("sparring_hard (陪练线)",  212.1,  (135, 165, 195), ""),
            ("GPT-6 AstraUF (官方#1)",  240.3,  (85, 185, 125),  ""),
            ("TronZero-v1 Portable",    261.5,  (60, 165, 215),  ""),
            ("TronZero-v3 swa_top4",    264.4,  (0, 212, 195),   ""),
            ("Gemini 4 Hydrogen",       271.2,  (118, 155, 240), "1h #1"),
            ("TronZero-v3 iter_013",    298.4,  (25, 205, 205),  ""),
            ("TronZero-v1 AVX-512",     301.7,  (35, 195, 220),  ""),
            ("TronZero-GPU (4路共享)",  318.8,  PURPLE,          "91.7%"),
            ("TronZero-v3.1 swa_9_14",  344.9,  CYAN,            "328局新高 92.9%"),
            ("TronZero-GPU (单卡锚定*)",499.0,  MAGENTA,         "1v3 0.7083 (+154)"),
        ]),
        ("12 人大逃杀模式（权重 20%）", 617.9, 640.0, PURPLE, [
            ("Doubao (基准)",            0.0,   (110, 125, 150), ""),
            ("TronZero-GPU Pure (2.35M)",17.3,  GOLD,            "0-ply"),
            ("TronZero-v1 Portable",    105.3,  (60, 165, 215),  ""),
            ("TronZero-v1 Pure (57K)",  117.0,  (90, 140, 190),  "0-ply"),
            ("Gemini 4 Hydrogen",       121.3,  (118, 155, 240), "1h #1"),
            ("TronZero-v1 AVX-512",     133.4,  (35, 195, 220),  ""),
            ("sparring_hard (陪练线)",  134.6,  (135, 165, 195), ""),
            ("GPT-6 AstraUF (官方#1)",  162.4,  (85, 185, 125),  ""),
            ("TronZero-v3.1 swa_9_14",  167.4,  CYAN,            "79.7%"),
            ("TronZero-v3 iter_013",    188.9,  (25, 205, 205),  "81.6%"),
            ("TronZero-v3 swa_top4",    200.2,  (0, 212, 195),   "CPU 峰值"),
            ("TronZero-GPU (4路共享)",  271.4,  PURPLE,          "328局新高 87.9%!"),
            ("TronZero-GPU (单卡锚定*)",261.8,  MAGENTA,         "1v11 vs v3.1 0.633"),
        ]),
    ]

    pw = (W - 80 - 40) // 3
    for ci, (title, ceil_val, max_x, accent, items) in enumerate(panels):
        x0 = 40 + ci * (pw + 20)
        y0 = 124
        x1 = x0 + pw
        y1 = H - 56
        rrect(d, [x0, y0, x1, y1], 16, CARD, outline=BORDER, width=2)
        d.text((x0 + 22, y0 + 18), title, font=fnt(23, True), fill=accent)
        d.text((x0 + 22, y0 + 50), f"challenge.py 100% 全胜数学硬上限：+{ceil_val:.1f}", font=fnt(13, False), fill=MUTED)

        bx0 = x0 + 226
        bx1 = x1 - 74
        gy0 = y0 + 92
        gy1 = y1 - 44
        xmap = lambda v: int(bx0 + max(0.0, min(v, max_x)) / max_x * (bx1 - bx0))

        step_t = 200 if max_x >= 800 else 150
        for tk in range(0, int(max_x), step_t):
            gx = xmap(tk)
            d.line([(gx, gy0), (gx, gy1)], fill=(30, 42, 64), width=1)
            d.text((gx, gy1 + 8), f"+{tk}" if tk > 0 else "0", font=fnt(12, False), fill=MUTED, anchor="ma")

        xc = xmap(ceil_val)
        dashed_vline(d, xc, gy0, gy1, accent, width=2)
        d.text((xc - 4, gy0 - 4), f"全胜上限 +{ceil_val:.1f}", font=fnt(11, True), fill=accent, anchor="rd")

        rh = (gy1 - gy0 - 8) / len(items)
        for ri, (nm, val, col, note) in enumerate(items):
            ry = int(gy0 + 4 + ri * rh)
            is_hi = ("GPU" in nm or "v3.1" in nm)
            if "单卡" in nm:
                rrect(d, [x0 + 12, ry - 2, x1 - 12, int(ry + rh - 4)], 7, (44, 20, 46), outline=MAGENTA, width=1)
            elif "4路共享" in nm or "v3.1" in nm:
                rrect(d, [x0 + 12, ry - 2, x1 - 12, int(ry + rh - 4)], 7, (22, 34, 56))
            d.text((x0 + 18, ry + int(rh * 0.45)), nm, font=fnt(13, is_hi), fill=WHITE if is_hi else (196, 210, 232), anchor="lm")
            xe = xmap(val)
            b0, b1 = ry + 9, int(ry + rh - 11)
            rrect(d, [bx0, b0, max(bx0 + 4, xe), b1], 5, col)
            if "单卡" in nm:
                for hx in range(bx0 + 10, xe - 6, 16):
                    d.line([(hx, b1), (hx + 7, b0)], fill=(208, 56, 138), width=2)
            d.text((xe + 6, (b0 + b1) // 2), f"+{val:.1f}" if val > 0 else "0", font=fnt(13, True), fill=col, anchor="lm")
            if note and (xe - bx0) > 105:
                tc = (255, 240, 250) if "单卡" in nm else (12, 20, 32)
                d.text((xe - 7, (b0 + b1) // 2), note, font=fnt(11, True), fill=tc, anchor="rm")

    d.text((44, H - 30), "TronZero Project · github.com/0x1a551e2/TronZero · *单卡锚定值 = TronZero-v3.1 实测值 + workers=1 无争抢 50 ms 正式直面胜率换算 Elo 差（12p 328局实测已达 +271.4）", font=fnt(13, False), fill=(108, 126, 154))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, optimize=True)
    print(f"Saved {out_path} ({W}x{H}, {out_path.stat().st_size/1024:.1f} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="charts")
    args = ap.parse_args()
    init_fonts()
    od = Path(args.out_dir)
    render_chart5(od / "chart5_gpu_scaling_elo.png")
    render_chart6(od / "chart6_full_elo_roadmap.png")


if __name__ == "__main__":
    main()

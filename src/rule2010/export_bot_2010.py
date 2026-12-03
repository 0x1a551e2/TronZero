"""export_bot_2010.py — Export a 2010-rule TronNet (.pt) into a standalone single-file bot_2010.cpp!

Uses nn_engine_2010.hpp (AVX-512 FMA + symmetric 2010 Voronoi + step_2010 head-on=draw SM-MCTS + subtree reuse).
Still compiles cleanly against standard tron.hpp and stdlib only!
"""
import argparse
import sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import model


def build_bot_2010(pt_path: Path, out_cpp: Path, mode: str = "mcts", max_sims: int = 2400,
                   stop_margin_ms: float = 9.0, c_puct: float = 1.35, fpu_red: float = 0.12,
                   draw_val_2p: float = 0.40):
    engine_src = (HERE / "nn_engine_2010.hpp").read_text(encoding="utf-8")
    engine_lines = [l for l in engine_src.splitlines()
                    if l.strip() != "#pragma once" and l.strip() != '#include "tron.hpp"']
    engine_body = "\n".join(engine_lines)

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    net = model.TronNet()
    net.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    net.eval()

    b85 = model.export_weights_b85_fp16(net)
    b85_literal = "\n".join(f'    "{b85[i:i+120]}"' for i in range(0, len(b85), 120))
    use_mcts = (mode == "mcts" and max_sims > 0)

    bot_src = f'''// Auto-generated standalone TronZero-2010 Neural Network Bot ({mode}, max_sims={max_sims})
// Trained specifically for the 2010 Google AI Challenge rule (head-on collision = both die / draw).
// Only depends on tron.hpp and C++20 standard library.
#include "tron.hpp"

{engine_body}

namespace {{

static const char WEIGHTS_B85[] =
{b85_literal};

static tronn::TronWeights g_weights;
static bool g_ready = false;
static tronn::SMMCTS g_mcts(16384);
static tronn::FeatScratch g_fsc;
static tronn::NetScratch g_nsc;

static void ensure_init() {{
    if (!g_ready) {{
        g_weights.load_b85_fp16(WEIGHTS_B85, sizeof(WEIGHTS_B85) - 1);
        g_mcts.c_puct = {c_puct:.4f}f;
        g_mcts.fpu_red = {fpu_red:.4f}f;
        g_mcts.draw_val_2p = {draw_val_2p:.4f}f;
        g_ready = true;
    }}
}}

}} // namespace

int decide(const tron::State& s) {{
    ensure_init();
    int legs[4], nl = 0;
    for (int d = 0; d < 4; ++d)
        if (tron::can_move(s, s.me, d)) legs[nl++] = d;
    if (nl == 0) return s.last_dir[s.me];
    if (nl == 1) return legs[0];

    {"const int sim_cap = (s.turn == 0) ? " + str(min(max_sims * 2, 4000)) + " : " + str(max_sims) + ";" if use_mcts else ""}
    {"const double margin = (s.turn == 0) ? 100.0 : " + f"{stop_margin_ms:.1f}" + ";" if use_mcts else ""}
    {"auto sr = g_mcts.search(s, s.me, g_weights, sim_cap, margin, false, nullptr, true); return sr.best_dir;" if use_mcts else """tronn::Features feat;
    tronn::EvalOut ev;
    g_fsc.extract(s, s.me, feat);
    tronn::forward(g_weights, feat, g_nsc, ev);
    int best_d = legs[0];
    float best_p = -1.0f;
    for (int i = 0; i < nl; ++i) {
        int d = legs[i];
        if (ev.policy[d] > best_p) { best_p = ev.policy[d]; best_d = d; }
    }
    return best_d;"""}
}}
'''
    out_cpp.parent.mkdir(parents=True, exist_ok=True)
    out_cpp.write_text(bot_src, encoding="utf-8")
    print(f"Exported {out_cpp} ({out_cpp.stat().st_size / 1024:.1f} KB, b85={len(b85):,} chars)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pt")
    ap.add_argument("out")
    ap.add_argument("--mode", choices=("pure", "mcts"), default="mcts")
    ap.add_argument("--max_sims", type=int, default=2400)
    ap.add_argument("--stop_margin_ms", type=float, default=9.0)
    ap.add_argument("--draw_val_2p", type=float, default=0.40)
    args = ap.parse_args()
    build_bot_2010(Path(args.pt), Path(args.out), args.mode, args.max_sims, args.stop_margin_ms,
                   draw_val_2p=args.draw_val_2p)


if __name__ == "__main__":
    main()

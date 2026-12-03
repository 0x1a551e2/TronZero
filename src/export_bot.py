"""export_bot.py — Export a trained TronNet (.pt) into a standalone single-file C++ bot.cpp!

Embeds:
  - Compact base85-encoded FP16 weights (~142 KB)
  - Complete nn_engine.hpp (inlined into bot.cpp so it ONLY depends on tron.hpp + stdlib!)
  - decide(const tron::State& s) with either Pure NN (sims=0) or SM-MCTS within official 50 CPU ms budget.
"""
import argparse
from pathlib import Path
import torch
import model


def build_bot_cpp(pt_path: Path, out_cpp: Path, mode: str = "mcts", max_sims: int = 320,
                  stop_margin_ms: float = 10.0, c_puct: float = 1.35, fpu_red: float = 0.12):
    here = Path(__file__).resolve().parent
    engine_src = (here / "nn_engine.hpp").read_text(encoding="utf-8")
    # Strip #pragma once and #include "tron.hpp" so we place them cleanly at top
    engine_lines = []
    for line in engine_src.splitlines():
        if line.strip() == "#pragma once" or line.strip() == '#include "tron.hpp"':
            continue
        engine_lines.append(line)
    engine_body = "\n".join(engine_lines)

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    net = model.TronNet()
    net.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    net.eval()

    b85 = model.export_weights_b85_fp16(net)
    # Chunk into 120-char C string literal lines
    chunks = [f'    "{b85[i:i+120]}"' for i in range(0, len(b85), 120)]
    b85_literal = "\n".join(chunks)

    use_mcts = (mode == "mcts" and max_sims > 0)

    bot_src = f'''// Auto-generated standalone TronNet Neural Network Bot ({mode}, max_sims={max_sims})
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
        g_ready = true;
    }}
}}

}} // namespace

int decide(const tron::State& s) {{
    ensure_init();
    // Quick forced-move check
    int legs[4], nl = 0;
    for (int d = 0; d < 4; ++d)
        if (tron::can_move(s, s.me, d)) legs[nl++] = d;
    if (nl == 0) return s.last_dir[s.me];
    if (nl == 1) return legs[0];

    {"// Neural-Guided Simultaneous-Move MCTS within official CPU budget" if use_mcts else "// Pure Neural Network Policy (0-ply, < 0.1 ms/turn)"}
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
    ap.add_argument("pt", help="Path to PyTorch .pt checkpoint")
    ap.add_argument("out", help="Output standalone .cpp path")
    ap.add_argument("--mode", choices=("pure", "mcts"), default="mcts")
    ap.add_argument("--max_sims", type=int, default=320)
    ap.add_argument("--stop_margin_ms", type=float, default=10.0)
    ap.add_argument("--c_puct", type=float, default=1.35)
    ap.add_argument("--fpu_red", type=float, default=0.12)
    args = ap.parse_args()
    build_bot_cpp(Path(args.pt), Path(args.out), args.mode, args.max_sims,
                  args.stop_margin_ms, args.c_puct, args.fpu_red)


if __name__ == "__main__":
    main()

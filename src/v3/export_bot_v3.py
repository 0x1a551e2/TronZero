"""export_bot_v3.py — Export TronZero-v3 standalone single-file bot.cpp (AVX-512 + IsolatedSolver + securePartition + 4x4 Root Safety)."""
import argparse
import sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import model


def build_bot_v3(pt_path: Path, out_cpp: Path, mode: str = "mcts", max_sims: int = 6000,
                 stop_margin_ms: float = 5.5, c_puct: float = 1.35, fpu_red: float = 0.12):
    engine_src = (HERE / "nn_engine_v3.hpp").read_text(encoding="utf-8")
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

    bot_src = f'''// Auto-generated standalone TronZero-v3 Neural Network Bot ({mode}, max_sims={max_sims}, margin={stop_margin_ms}ms)
// Includes: AVX-512 TronNet + Persistent Isolated Longest-Path Solver + 1v1 Certified Partition Prover +
//           1v1 Root 4x4 Matrix Minimax Safety + 4p/12p Unmodeled Priority-Headon Shield + Subtree Reuse.
// Only depends on tron.hpp and C++20 standard library.
#include "tron.hpp"

{engine_body}

namespace {{

static const char WEIGHTS_B85[] =
{b85_literal};

static tronn::TronWeights g_weights;
static bool g_ready = false;
static tronn::SMMCTS g_mcts(32768);
static tronn::IsolatedSolver g_iso;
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
    int legs[4], nl = 0;
    for (int d = 0; d < 4; ++d)
        if (tron::can_move(s, s.me, d)) legs[nl++] = d;
    if (nl == 0) return s.last_dir[s.me];
    if (nl == 1) {{
        // Advance saved isolated path cursor cleanly if forced single move
        if (g_iso.saved_me == s.me && g_iso.saved_turn == s.turn - 1 && g_iso.saved_path.size() > 1) {{
            const int root = (s.y[s.me] + 1) * tronn::IsolatedSolver::STR + (s.x[s.me] + 1);
            if (g_iso.saved_path[1] == root) {{
                g_iso.saved_path.erase(g_iso.saved_path.begin());
                g_iso.saved_turn = s.turn;
            }}
        }}
        return legs[0];
    }}

    if (s.turn == 0) {{
        g_iso.reset_memory();
        g_iso.rng ^= uint64_t((s.y[s.me] + 1) * 43 + s.x[s.me] + 1) * 1234567ULL + uint64_t(s.N) * 37ULL;
    }}

    const double margin = (s.turn == 0) ? 250.0 : {stop_margin_ms:.1f};

    // 1. Completely isolated from all alive enemies -> dedicated exact / Posa-rotation longest-path solver!
    if (g_iso.is_isolated(s, s.me)) {{
        return g_iso.solve_isolated(s, s.me, margin, 220000);
    }}

    // 2. Certified winning partition check for ALL N (concrete survival path > max alive enemy Block-Cut bound!)
    {{
        int sec = g_iso.check_secure_partition(s, s.me, margin);
        if (sec >= 0) return sec;
    }}

    g_iso.reset_memory();
    {"const int sim_cap = (s.turn == 0) ? " + str(min(max_sims + 2000, 8000)) + " : " + str(max_sims) + ";" if use_mcts else ""}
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
    ap.add_argument("--max_sims", type=int, default=6000)
    ap.add_argument("--stop_margin_ms", type=float, default=5.5)
    args = ap.parse_args()
    build_bot_v3(Path(args.pt), Path(args.out), args.mode, args.max_sims, args.stop_margin_ms)


if __name__ == "__main__":
    main()

"""export_bot_gpu.py — Generate standalone TronZero-GPU C++ bot (uses RTX 5080 BF16 Shared-Memory Server).

Strictly enforces BOTH:
  - True end-to-end WALL-CLOCK budget (default 43.0 ms per turn, 1750 ms first turn) covering CPU + IPC + GPU!
  - Official judge CPU budget (tron::budget_left() > 5.5 ms)
"""
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build_bot_gpu(out_cpp: Path, mode: str = "mcts", max_sims: int = 8000, batch_leaves: int = 16,
                  wall_limit_ms: float = 43.0, cpu_margin_ms: float = 5.5,
                  c_puct: float = 1.40, fpu_red: float = 0.12,
                  shm_name: str = r"Local\\TronZeroGPU_v1"):
    engine_src = (HERE / "nn_engine_gpu.hpp").read_text(encoding="utf-8")
    engine_lines = [l for l in engine_src.splitlines()
                    if l.strip() != "#pragma once" and l.strip() != '#include "tron.hpp"']
    engine_body = "\n".join(engine_lines)
    use_mcts = (mode == "mcts" and max_sims > 0)

    bot_src = f'''// Auto-generated TronZero-GPU Bot ({mode}, max_sims={max_sims}, batch_leaves={batch_leaves}, wall_limit={wall_limit_ms}ms)
// Connects to local RTX 5080 BF16 CUDA-Graph Shared-Memory Server ({shm_name}) running TronNet-XL (2.35M params, 41x v3.1).
// Strictly enforces BOTH true end-to-end wall-clock budget ({wall_limit_ms}ms/turn) AND official judge CPU budget!
#include "tron.hpp"

{engine_body}

namespace {{

static tronn_gpu::GpuClient g_gpu;
static bool g_ready = false;
static tronn_gpu::BatchedSMMCTS g_mcts(32768);
static tronn_gpu::IsolatedSolver g_iso;
static tronn_gpu::FeatScratch g_fsc;

static void ensure_init() {{
    if (!g_ready) {{
        g_gpu.connect("{shm_name}");
        g_mcts.c_puct = {c_puct:.4f}f;
        g_mcts.fpu_red = {fpu_red:.4f}f;
        g_ready = true;
    }}
}}

}} // namespace

int decide(const tron::State& s) {{
    const auto t_start = std::chrono::steady_clock::now();
    ensure_init();

    int legs[4], nl = 0;
    for (int d = 0; d < 4; ++d)
        if (tron::can_move(s, s.me, d)) legs[nl++] = d;
    if (nl == 0) return s.last_dir[s.me];
    if (nl == 1) {{
        if (g_iso.saved_me == s.me && g_iso.saved_turn == s.turn - 1 && g_iso.saved_path.size() > 1) {{
            const int root = (s.y[s.me] + 1) * tronn_gpu::IsolatedSolver::STR + (s.x[s.me] + 1);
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

    const double cpu_margin = (s.turn == 0) ? 250.0 : {cpu_margin_ms:.1f};
    const double wall_limit = (s.turn == 0) ? 1750.0 : {wall_limit_ms:.1f};

    // 1. Isolated longest-path solver (Exact DFS <= 24 + Persistent Posa rotations)
    if (g_iso.is_isolated(s, s.me)) {{
        return g_iso.solve_isolated(s, s.me, cpu_margin, 200000);
    }}

    // 2. Universal certified winning partition check (ALL N: 1v1, 4p, 12p!)
    {{
        int sec = g_iso.check_secure_partition(s, s.me, cpu_margin);
        if (sec >= 0) return sec;
    }}

    g_iso.reset_memory();
    {"const int sim_cap = (s.turn == 0) ? " + str(min(max_sims + 2000, 12000)) + " : " + str(max_sims) + ";" if use_mcts else ""}
    {"auto sr = g_mcts.search(s, s.me, g_gpu, sim_cap, " + str(batch_leaves) + ", wall_limit, cpu_margin, t_start, false, nullptr, true); return sr.best_dir;" if use_mcts else """tronn_gpu::FeaturesXL feat;
    tronn_gpu::EvalOut ev;
    g_fsc.extract(s, s.me, feat);
    if (!g_gpu.infer_batch(&feat, &ev, 1)) return legs[0];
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
    print(f"Exported {out_cpp} ({out_cpp.stat().st_size / 1024:.1f} KB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--mode", choices=("pure", "mcts"), default="mcts")
    ap.add_argument("--max_sims", type=int, default=8000)
    ap.add_argument("--batch_leaves", type=int, default=16)
    ap.add_argument("--wall_limit_ms", type=float, default=43.0)
    ap.add_argument("--cpu_margin_ms", type=float, default=5.5)
    args = ap.parse_args()
    build_bot_gpu(Path(args.out), args.mode, args.max_sims, args.batch_leaves, args.wall_limit_ms, args.cpu_margin_ms)


if __name__ == "__main__":
    main()

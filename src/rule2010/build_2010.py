"""build_2010.py — Generate exact 2010-rule (head-on = both die / draw) engine, judge, and selfplay sources."""
import argparse
from pathlib import Path

ap = argparse.ArgumentParser(description="Generate exact 2010-rule C++ sources from meow-ai-arena/tron/workspace and src/nn_engine.hpp.")
ap.add_argument("--workspace", required=True, help="Path to meow-ai-arena/tron/workspace")
ap.add_argument("--src_dir", default=str(Path(__file__).resolve().parent.parent), help="Path to TronZero/src")
ap.add_argument("--out_dir", default=str(Path(__file__).resolve().parent), help="Output directory")
_args = ap.parse_args()
WS = Path(_args.workspace)
NN = Path(_args.src_dir)
R2010 = Path(_args.out_dir)
R2010.mkdir(parents=True, exist_ok=True)

# 1. tron.hpp (2010 head-on = both die) + judge.cpp copy
src = (WS / "tron.hpp").read_text(encoding="utf-8")
old_headon = """    for (int k = 0; k < s.N; ++k) {
        if (!s.alive[k] || why[k] != ALIVE) continue;
        int best = k, rivals = 1;
        for (int j = 0; j < s.N; ++j) {
            if (j == k || !s.alive[j] || tx[j] != tx[k] || ty[j] != ty[k]) continue;
            ++rivals;
            if (priority(s, j) < priority(s, best)) best = j;
        }
        if (rivals >= 2 && best != k) why[k] = HEAD_ON;
    }"""
new_headon = """    bool headon[MAXN]{};
    for (int k = 0; k < s.N; ++k) {
        if (!s.alive[k] || why[k] != ALIVE) continue;
        for (int j = 0; j < s.N; ++j) {
            if (j == k || !s.alive[j] || why[j] != ALIVE) continue;
            if (tx[j] == tx[k] && ty[j] == ty[k]) {
                headon[k] = true;
                break;
            }
        }
    }
    for (int k = 0; k < s.N; ++k) if (headon[k]) why[k] = HEAD_ON;"""
assert old_headon in src, "head-on block not found in tron.hpp"
(R2010 / "tron.hpp").write_text(src.replace(old_headon, new_headon), encoding="utf-8")
(R2010 / "judge").mkdir(exist_ok=True)
(R2010 / "judge" / "judge.cpp").write_text((WS / "judge" / "judge.cpp").read_text(encoding="utf-8"), encoding="utf-8")

# 2. nn_engine_2010.hpp (AVX-512 + 2010 symmetric Voronoi + step_2010 + 2010 SM-MCTS)
eng = (NN / "nn_engine.hpp").read_text(encoding="utf-8")

step2010_fn = """namespace tronn {

// Exact 2010 Google AI Challenge Tron step: any 2+ players entering the same empty cell ALL die (HEAD_ON).
inline void step_2010(tron::State& s, const int moves[]) {
    if (s.over) return;
    int tx[tron::MAXN], ty[tron::MAXN], why[tron::MAXN];
    for (int k = 0; k < s.N; ++k) {
        why[k] = tron::ALIVE;
        if (!s.alive[k]) continue;
        int d = moves[k];
        if (d < 0 || d > 3) d = s.last_dir[k];
        s.last_dir[k] = d;
        tx[k] = s.x[k] + tron::DX[d];
        ty[k] = s.y[k] + tron::DY[d];
        if (!tron::inside(s, tx[k], ty[k])) why[k] = tron::OUT_OF_BOARD;
        else if (s.cell[ty[k]][tx[k]] == tron::WALL) why[k] = tron::HIT_OBSTACLE;
        else if (s.cell[ty[k]][tx[k]] == k) why[k] = tron::HIT_SELF;
        else if (s.cell[ty[k]][tx[k]] >= 0) why[k] = tron::HIT_TRAIL;
    }
    bool headon[tron::MAXN]{};
    for (int k = 0; k < s.N; ++k) {
        if (!s.alive[k] || why[k] != tron::ALIVE) continue;
        for (int j = 0; j < s.N; ++j) {
            if (j == k || !s.alive[j] || why[j] != tron::ALIVE) continue;
            if (tx[j] == tx[k] && ty[j] == ty[k]) {
                headon[k] = true;
                break;
            }
        }
    }
    for (int k = 0; k < s.N; ++k) if (headon[k]) why[k] = tron::HEAD_ON;
    for (int k = 0; k < s.N; ++k) {
        if (!s.alive[k]) continue;
        if (why[k] != tron::ALIVE) {
            s.alive[k] = false;
            s.death_turn[k] = s.turn;
            s.cause[k] = why[k];
        } else {
            s.x[k] = tx[k];
            s.y[k] = ty[k];
            s.cell[ty[k]][tx[k]] = int8_t(k);
        }
    }
    ++s.turn;
    if (tron::alive_count(s) <= 1 || s.turn >= s.max_turns) s.over = true;
}
"""
assert "namespace tronn {" in eng
eng = eng.replace("namespace tronn {", step2010_fn, 1)

old_vor = """                int kbest = -1;
                if ((m & (m - 1)) == 0) {
                    kbest = std::countr_zero(m);
                } else {
                    int phase = turn + vdist[p] - 1;
                    int bestp = N + 1;
                    while (m) {
                        int k = std::countr_zero(m);
                        m &= uint16_t(m - 1);
                        int pr = prio(k, phase, N);
                        if (pr < bestp) {
                            bestp = pr;
                            kbest = k;
                        }
                    }
                }
                owner[p] = int8_t(kbest);"""
new_vor = """                if ((m & (m - 1)) != 0) continue; // 2010 rule: tied Voronoi cells belong to nobody!
                int kbest = std::countr_zero(m);
                owner[p] = int8_t(kbest);"""
assert old_vor in eng
eng = eng.replace(old_vor, new_vor, 1)

old_hp = """        int8_t head_prio_grid[SZ];
        std::memset(head_prio_grid, 0, size_t(maxp));
        int my_prio = prio(player, turn, N);
        for (int k = 0; k < N; ++k) {
            if (k == player || !s.alive[k]) continue;
            head_prio_grid[sh_head[k]] = (prio(k, turn, N) < my_prio) ? 1 : -1;
        }"""
new_hp = """        int8_t head_prio_grid[SZ];
        std::memset(head_prio_grid, 0, size_t(maxp));
        for (int k = 0; k < N; ++k) {
            if (k == player || !s.alive[k]) continue;
            head_prio_grid[sh_head[k]] = 1; // 2010 rule: every enemy head causes mutual death on head-on
        }"""
assert old_hp in eng
eng = eng.replace(old_hp, new_hp, 1)

old_g5 = "        g[5] = float(my_prio) / float(std::max(1, N - 1));"
assert old_g5 in eng
eng = eng.replace(old_g5, "        g[5] = 0.5f; // 2010 rule: symmetric (no turn priority)", 1)

old_g9 = "        g[9] = (comp_rival >= 0 && my_prio < prio(comp_rival, turn, N)) ? 1.0f : 0.0f;"
assert old_g9 in eng
eng = eng.replace(old_g9, "        g[9] = 0.0f; // 2010 rule: no priority advantage", 1)

old_urg = "                int urg = (md <= 2 && FeatScratch::prio(k, s.turn, s.N) < my_prio) ? 1 : 0;"
assert old_urg in eng
eng = eng.replace(old_urg, "                int urg = (md <= 2) ? 1 : 0; (void)my_prio;", 1)

old_nr = "if (bestd + 1 < nearest_dist || (bestd + 1 == nearest_dist && prio(k, turn, N) < prio(nearest_rival, turn, N)))"
assert old_nr in eng
eng = eng.replace(old_nr, "if (bestd + 1 < nearest_dist || (bestd + 1 == nearest_dist && sh_ch_cap[k] > sh_ch_cap[nearest_rival]))", 1)

old_term = "float sc = terminal_rank_score(s, act_ids[i]);"
assert old_term in eng
eng = eng.replace(old_term, "float sc = terminal_rank_score(s, act_ids[i]);\n                if (s.N == 2 && i == 0 && std::fabs(sc - 0.5f) < 1e-3f) sc = draw_val_2p;", 1)

old_hp_mcts = "    float fpu_red = 0.12f;"
assert old_hp_mcts in eng
eng = eng.replace(old_hp_mcts, "    float fpu_red = 0.12f;\n    float draw_val_2p = 0.50f; // 0.50 = pure Nash; 0.40 = mild contempt (avoids lazy draws when equal)", 1)

assert "tron::step(s, moves);" in eng
eng = eng.replace("tron::step(s, moves);", "tronn::step_2010(s, moves);")

(R2010 / "nn_engine_2010.hpp").write_text(eng, encoding="utf-8")

# 3. selfplay_2010.cpp
sp = (NN / "selfplay.cpp").read_text(encoding="utf-8")
sp = sp.replace('#include "nn_engine.hpp"', '#include "nn_engine_2010.hpp"')
sp = sp.replace("tron::step(s, moves);", "tronn::step_2010(s, moves);")
(R2010 / "selfplay_2010.cpp").write_text(sp, encoding="utf-8")

print("Generated all 2010-rule C++ sources successfully!")

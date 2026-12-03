// Auto-generated standalone TronZero-2010 Neural Network Bot (mcts, max_sims=40000, budget=950ms (2010 1-sec rule))
// Trained specifically for the 2010 Google AI Challenge rule (head-on collision = both die / draw).
// Only depends on tron.hpp and C++20 standard library.
#include "tron.hpp"

// nn_engine.hpp — Shared Feature Extractor, TronNet Inference, and Simultaneous-Move MCTS
// Used identically in:
//   1. collect_data.cpp (sparring_hard supervised dataset generation)
//   2. selfplay.cpp     (16-thread AlphaZero self-play & evaluation)
//   3. bot.cpp          (standalone single-file tournament submission)


#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define TRONN_USE_AVX512 1
#endif

namespace tronn {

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


// ============================================================================
// Network Hyperparameters (Fixed across C++ and PyTorch)
// ============================================================================
inline constexpr int PATCH = 13;
inline constexpr int HALF = PATCH / 2;          // 6
inline constexpr int HW1 = PATCH * PATCH;       // 169
inline constexpr int PATCH2 = (PATCH + 1) / 2;  // 7
inline constexpr int HW2 = PATCH2 * PATCH2;     // 49

inline constexpr int C_IN = 14;
inline constexpr int C1 = 32;
inline constexpr int C2 = 48;
inline constexpr int G_DIM = 32;
inline constexpr int M_DIM = 10;

inline constexpr int G_HID = 64;
inline constexpr int FUSE_IN = C2 * 3 + C1 + G_HID;  // 144 + 32 + 64 = 240
inline constexpr int T_HID1 = 128;
inline constexpr int T_HID2 = 64;
inline constexpr int POL_IN = T_HID2 + C1 + C2 + M_DIM; // 64 + 32 + 48 + 10 = 154
inline constexpr int POL_HID = 32;

inline constexpr int TOTAL_SPATIAL = HW1 * C_IN; // 2366
inline constexpr int TOTAL_MOVE = 4 * M_DIM;     // 40

// ============================================================================
// Feature Struct (Exact binary layout for dataset & inference)
// ============================================================================
struct Features {
    float spatial[HW1 * C_IN]; // [y][x][c] (NHWC)
    float global[G_DIM];
    float move[4 * M_DIM];     // [d][m]
    uint8_t legal_mask;        // bit d = can_move(s, player, d)
    uint8_t connected_cnt;     // number of alive enemies reachable from player
    int8_t nearest_rival;      // nearest connected enemy id, or -1
    int8_t reserved;
};

// ============================================================================
// Fast Thread-Local Scratchpad for Feature Extraction (BFS + Voronoi + Tarjan)
// ============================================================================
struct FeatScratch {
    static constexpr int STR = 43;
    static constexpr int SZ = STR * STR;
    static constexpr int16_t INF16 = 30000;

    uint8_t wall[SZ];
    int16_t d_me[SZ];
    int16_t d_en[SZ];
    int16_t vdist[SZ];
    uint16_t vmask[SZ];
    int8_t owner[SZ];
    uint8_t is_art[SZ];
    int16_t q[SZ];

    // Tarjan articulation & parity-aware chamber DFS
    int16_t tin[SZ], low[SZ];
    int timer;
    int cur_who;
    bool mark_art;

    struct ChRes {
        int c0, c1, exit_cap;
    };

    ChRes chamber_dfs(int p, int par) {
        tin[p] = low[p] = ++timer;
        int col = ((p % STR) + (p / STR)) & 1;
        ChRes out{col == 0 ? 1 : 0, col == 1 ? 1 : 0, 0};
        static constexpr int DEL[4] = {-STR, 1, STR, -1};
        int children = 0;
        for (int d = 0; d < 4; ++d) {
            int np = p + DEL[d];
            if (owner[np] != cur_who || np == par) continue;
            if (tin[np]) {
                if (tin[np] < low[p]) low[p] = tin[np];
            } else {
                ++children;
                ChRes ch = chamber_dfs(np, p);
                if (ch.c0 + ch.c1 > 0 && low[np] < low[p]) low[p] = low[np];
                if (low[np] >= tin[p]) {
                    if (mark_art && par != -1) is_art[p] = 1;
                    int cap = std::min(ch.c0 + ch.c1, 2 * std::min(ch.c0, ch.c1) + 1) + ch.exit_cap;
                    if (cap > out.exit_cap) out.exit_cap = cap;
                } else {
                    out.c0 += ch.c0;
                    out.c1 += ch.c1;
                    if (ch.exit_cap > out.exit_cap) out.exit_cap = ch.exit_cap;
                }
            }
        }
        if (mark_art && par == -1 && children > 1) is_art[p] = 1;
        return out;
    }

    static inline int prio(int k, int turn, int N) {
        return ((k - turn) % N + N) % N;
    }

    // Shared board-level precomputation (wall, multi-source Voronoi, parity-aware chamber caps for ALL alive players)
    int sh_W = 0, sh_H = 0, sh_N = 0, sh_turn = 0, sh_maxp = 0;
    int sh_total_empty = 0, sh_alive_cnt = 0, sh_total_vor = 0, sh_total_ch = 0;
    int sh_head[tron::MAXN];
    int sh_vor_cnt[tron::MAXN];
    int sh_vor_edges[tron::MAXN];
    int sh_vor_par[tron::MAXN][2];
    int sh_ch_cap[tron::MAXN];
    uint8_t is_art_all[SZ]; // articulation point in owner[p]'s Voronoi component (since components are disjoint!)

    void prepare_board(const tron::State& s) {
        const int W = s.W, H = s.H, N = s.N, turn = s.turn;
        static constexpr int DEL[4] = {-STR, 1, STR, -1};
        sh_W = W; sh_H = H; sh_N = N; sh_turn = turn;
        sh_maxp = (H + 2) * STR;

        std::memset(wall, 1, size_t(sh_maxp));
        sh_total_empty = 0;
        for (int y = 0; y < H; ++y) {
            int row = (y + 1) * STR + 1;
            for (int x = 0; x < W; ++x) {
                bool emp = (s.cell[y][x] == tron::EMPTY);
                wall[row + x] = emp ? 0 : 1;
                sh_total_empty += emp;
            }
        }

        sh_alive_cnt = 0;
        for (int k = 0; k < N; ++k) {
            sh_head[k] = (s.y[k] + 1) * STR + (s.x[k] + 1);
            if (s.alive[k]) ++sh_alive_cnt;
        }

        // Multi-source Geodesic Voronoi for ALL alive players
        std::fill(vdist, vdist + sh_maxp, INF16);
        std::memset(vmask, 0, size_t(sh_maxp) * sizeof(uint16_t));
        int qb = 0, qe = 0;
        for (int k = 0; k < N; ++k) {
            if (s.alive[k]) {
                vdist[sh_head[k]] = 0;
                vmask[sh_head[k]] = uint16_t(1u << k);
                q[qe++] = int16_t(sh_head[k]);
            }
        }
        while (qb < qe) {
            int p = q[qb++];
            int16_t nd = vdist[p] + 1;
            uint16_t pm = vmask[p];
            for (int d = 0; d < 4; ++d) {
                int np = p + DEL[d];
                if (wall[np]) continue;
                if (vdist[np] == INF16) {
                    vdist[np] = nd;
                    vmask[np] = pm;
                    q[qe++] = int16_t(np);
                } else if (vdist[np] == nd) {
                    vmask[np] |= pm;
                }
            }
        }

        std::memset(owner, -1, size_t(sh_maxp));
        std::memset(sh_vor_cnt, 0, sizeof sh_vor_cnt);
        std::memset(sh_vor_edges, 0, sizeof sh_vor_edges);
        std::memset(sh_vor_par, 0, sizeof sh_vor_par);
        sh_total_vor = 0;
        for (int y = 0; y < H; ++y) {
            int row = (y + 1) * STR + 1;
            for (int x = 0; x < W; ++x) {
                int p = row + x;
                if (wall[p] || vmask[p] == 0) continue;
                uint16_t m = vmask[p];
                if ((m & (m - 1)) != 0) continue; // 2010 rule: tied Voronoi cells belong to nobody!
                int kbest = std::countr_zero(m);
                owner[p] = int8_t(kbest);
                ++sh_vor_cnt[kbest];
                ++sh_total_vor;
                ++sh_vor_par[kbest][(x + y) & 1];
                int deg = (!wall[p - STR]) + (!wall[p + 1]) + (!wall[p + STR]) + (!wall[p - 1]);
                sh_vor_edges[kbest] += deg;
            }
        }

        // Tarjan articulation points & parity-aware chamber capacity for ALL alive players ONCE
        // Note: Voronoi components of different players are strictly disjoint, so marking is_art
        // for all players simultaneously is exact (each cell belongs to at most 1 owner[p])!
        std::memset(is_art, 0, size_t(sh_maxp));
        std::memset(sh_ch_cap, 0, sizeof sh_ch_cap);
        sh_total_ch = 0;
        for (int k = 0; k < N; ++k) {
            if (s.alive[k]) owner[sh_head[k]] = int8_t(k);
        }
        std::memset(tin, 0, size_t(sh_maxp) * sizeof(int16_t));
        mark_art = true;
        for (int k = 0; k < N; ++k) {
            if (!s.alive[k]) continue;
            timer = 0;
            cur_who = k;
            ChRes r = chamber_dfs(sh_head[k], -1);
            int usable = std::min(r.c0 + r.c1, 2 * std::min(r.c0, r.c1) + 1) + r.exit_cap - 1;
            if (usable < 0) usable = 0;
            int hcol = (s.x[k] + s.y[k]) & 1;
            int first = sh_vor_par[k][hcol ^ 1], second = sh_vor_par[k][hcol];
            int pb = first > second ? 2 * second + 1 : 2 * first;
            if (usable > pb) usable = pb;
            sh_ch_cap[k] = usable;
            sh_total_ch += usable;
        }
        for (int k = 0; k < N; ++k) {
            if (s.alive[k]) owner[sh_head[k]] = -1;
        }
    }

    void extract_from_prepared(const tron::State& s, int player, Features& out, bool reuse_2p_swap = false) {
        const int W = sh_W, H = sh_H, N = sh_N, turn = sh_turn, maxp = sh_maxp;
        static constexpr int DEL[4] = {-STR, 1, STR, -1};
        const int my_head = sh_head[player];

        if (reuse_2p_swap && N == 2) {
            // In 2-player mode, d_me and d_en are exact swaps of the other player!
            for (int p = 0; p < maxp; ++p) std::swap(d_me[p], d_en[p]);
        } else {
            // 1. BFS from player (d_me)
            std::fill(d_me, d_me + maxp, INF16);
            int qb = 0, qe = 0;
            d_me[my_head] = 0;
            q[qe++] = int16_t(my_head);
            while (qb < qe) {
                int p = q[qb++];
                int16_t nd = d_me[p] + 1;
                for (int d = 0; d < 4; ++d) {
                    int np = p + DEL[d];
                    if (!wall[np] && d_me[np] == INF16) {
                        d_me[np] = nd;
                        q[qe++] = int16_t(np);
                    }
                }
            }
            // 2. Multi-source BFS from all alive enemies (d_en)
            std::fill(d_en, d_en + maxp, INF16);
            qb = qe = 0;
            for (int k = 0; k < N; ++k) {
                if (k != player && s.alive[k]) {
                    d_en[sh_head[k]] = 0;
                    q[qe++] = int16_t(sh_head[k]);
                }
            }
            while (qb < qe) {
                int p = q[qb++];
                int16_t nd = d_en[p] + 1;
                for (int d = 0; d < 4; ++d) {
                    int np = p + DEL[d];
                    if (!wall[np] && d_en[np] == INF16) {
                        d_en[np] = nd;
                        q[qe++] = int16_t(np);
                    }
                }
            }
        }

        // Connected enemies & nearest rival
        int nearest_rival = -1, nearest_dist = INF16;
        int conn_cnt = 0;
        for (int k = 0; k < N; ++k) {
            if (k == player || !s.alive[k]) continue;
            int bestd = INF16;
            for (int d = 0; d < 4; ++d) {
                int np = sh_head[k] + DEL[d];
                if (d_me[np] < bestd) bestd = d_me[np];
            }
            if (bestd < INF16) {
                ++conn_cnt;
                if (bestd + 1 < nearest_dist || (bestd + 1 == nearest_dist && sh_ch_cap[k] > sh_ch_cap[nearest_rival])) {
                    nearest_dist = bestd + 1;
                    nearest_rival = k;
                }
            }
        }

        int comp_rival = nearest_rival;
        if (comp_rival < 0) {
            int bestc = -1;
            for (int k = 0; k < N; ++k) {
                if (k != player && s.alive[k] && sh_ch_cap[k] > bestc) {
                    bestc = sh_ch_cap[k];
                    comp_rival = k;
                }
            }
        }

        int8_t head_prio_grid[SZ];
        std::memset(head_prio_grid, 0, size_t(maxp));
        for (int k = 0; k < N; ++k) {
            if (k == player || !s.alive[k]) continue;
            head_prio_grid[sh_head[k]] = 1; // 2010 rule: every enemy head causes mutual death on head-on
        }

        const int hx = s.x[player], hy = s.y[player];
        const int hpar = (hx + hy) & 1;
        const int prev_x = (turn > 0) ? (hx - tron::DX[s.last_dir[player]]) : -99;
        const int prev_y = (turn > 0) ? (hy - tron::DY[s.last_dir[player]]) : -99;

        float* sp = out.spatial;
        for (int py = 0; py < PATCH; ++py) {
            int by = hy + py - HALF;
            for (int px = 0; px < PATCH; ++px) {
                int bx = hx + px - HALF;
                float* ch = sp + (py * PATCH + px) * C_IN;
                if (bx < 0 || bx >= W || by < 0 || by >= H) {
                    ch[0] = 1.0f;
                    ch[1] = 1.0f;
                    for (int c = 2; c < C_IN; ++c) ch[c] = 0.0f;
                    continue;
                }
                int p = (by + 1) * STR + (bx + 1);
                int8_t cv = s.cell[by][bx];
                bool emp = (cv == tron::EMPTY);
                ch[0] = emp ? 0.0f : 1.0f;
                ch[1] = (cv == tron::WALL) ? 1.0f : 0.0f;
                ch[2] = (cv == player) ? 1.0f : 0.0f;
                ch[3] = (head_prio_grid[p] == 1) ? 1.0f : 0.0f;
                ch[4] = (head_prio_grid[p] == -1) ? 1.0f : 0.0f;
                if (emp) {
                    ch[5] = (((bx + by) & 1) != hpar) ? 1.0f : 0.0f;
                    int deg = (!wall[p - STR]) + (!wall[p + 1]) + (!wall[p + STR]) + (!wall[p - 1]);
                    ch[6] = deg * 0.25f;
                    ch[7] = (d_me[p] < INF16) ? (1.0f / (1.0f + 0.2f * d_me[p])) : 0.0f;
                    ch[8] = (d_en[p] < INF16) ? (1.0f / (1.0f + 0.2f * d_en[p])) : 0.0f;
                    ch[9] = (owner[p] == player) ? 1.0f : 0.0f;
                    ch[10] = (owner[p] >= 0 && owner[p] != player) ? 1.0f : 0.0f;
                    ch[11] = (d_me[p] < INF16 && d_en[p] < INF16 && std::abs(int(d_me[p]) - int(d_en[p])) <= 1) ? 1.0f : 0.0f;
                    ch[12] = (owner[p] == player && is_art[p]) ? 1.0f : 0.0f;
                } else {
                    for (int c = 5; c <= 12; ++c) ch[c] = 0.0f;
                }
                ch[13] = (bx == prev_x && by == prev_y) ? 1.0f : 0.0f;
            }
        }

        const float inv_area = 1.0f / float(W * H);
        const int my_vor = sh_vor_cnt[player];
        const int my_ch = sh_ch_cap[player];
        const int my_ed = sh_vor_edges[player];
        const int my_first = sh_vor_par[player][hpar ^ 1], my_second = sh_vor_par[player][hpar];
        const int my_pb = my_first > my_second ? 2 * my_second + 1 : 2 * my_first;

        const int riv_vor = (comp_rival >= 0) ? sh_vor_cnt[comp_rival] : 0;
        const int riv_ch = (comp_rival >= 0) ? sh_ch_cap[comp_rival] : 0;
        const int riv_ed = (comp_rival >= 0) ? sh_vor_edges[comp_rival] : 0;

        int max_en_ch = 0;
        float rank_vor = 0.0f, rank_ch = 0.0f;
        int en_alive = std::max(1, sh_alive_cnt - 1);
        for (int k = 0; k < N; ++k) {
            if (k == player || !s.alive[k]) continue;
            if (sh_ch_cap[k] > max_en_ch) max_en_ch = sh_ch_cap[k];
            if (sh_vor_cnt[k] < my_vor) rank_vor += 1.0f;
            else if (sh_vor_cnt[k] == my_vor) rank_vor += 0.5f;
            if (sh_ch_cap[k] < my_ch) rank_ch += 1.0f;
            else if (sh_ch_cap[k] == my_ch) rank_ch += 0.5f;
        }
        rank_vor /= float(en_alive);
        rank_ch /= float(en_alive);

        int my_leg = 0, riv_leg = 0;
        for (int d = 0; d < 4; ++d) {
            my_leg += !wall[my_head + DEL[d]];
            if (comp_rival >= 0) riv_leg += !wall[sh_head[comp_rival] + DEL[d]];
        }

        float* g = out.global;
        g[0] = (N == 2) ? 1.0f : 0.0f;
        g[1] = (N == 3 || N == 4) ? 1.0f : 0.0f;
        g[2] = (N == 12) ? 1.0f : 0.0f;
        g[3] = float(sh_alive_cnt) / float(N);
        g[4] = std::min(1.0f, float(turn) / float(W * H * 0.5f));
        g[5] = 0.5f; // 2010 rule: symmetric (no turn priority)

        g[6] = (conn_cnt > 0) ? 1.0f : 0.0f;
        g[7] = float(conn_cnt) / float(en_alive);
        g[8] = (nearest_dist < INF16) ? (1.0f / (1.0f + 0.25f * nearest_dist)) : 0.0f;
        g[9] = 0.0f; // 2010 rule: no priority advantage
        g[10] = float(sh_total_empty) * inv_area;

        g[11] = float(my_vor) * inv_area;
        g[12] = float(my_ch) * inv_area;
        g[13] = float(my_pb) * inv_area;
        g[14] = float(my_ed) * (0.25f * inv_area);
        g[15] = float(my_vor) / float(std::max(1, sh_total_vor));
        g[16] = float(my_ch) / float(std::max(1, sh_total_ch));

        g[17] = float(riv_vor) * inv_area;
        g[18] = float(riv_ch) * inv_area;
        g[19] = float(riv_ed) * (0.25f * inv_area);
        g[20] = float(my_vor - riv_vor) / float(my_vor + riv_vor + 4);
        g[21] = float(my_ch - riv_ch) / float(my_ch + riv_ch + 4);
        g[22] = std::tanh(float(my_ch - riv_ch) / 25.0f);
        g[23] = rank_vor;
        g[24] = rank_ch;
        g[25] = std::tanh(float(my_ch - max_en_ch) / 25.0f);

        g[26] = my_leg * 0.25f;
        g[27] = riv_leg * 0.25f;
        g[28] = float(my_first - my_second) / float(std::max(1, my_vor));
        g[29] = float(my_ed) / float(std::max(1, 4 * my_vor));
        g[30] = float(riv_ed) / float(std::max(1, 4 * riv_vor));
        int bdist = std::min(std::min(hx, W - 1 - hx), std::min(hy, H - 1 - hy));
        g[31] = float(bdist) / float(std::max(1, W / 2));

        uint8_t lmask = 0;
        for (int d = 0; d < 4; ++d) {
            float* mf = out.move + d * M_DIM;
            int nx = hx + tron::DX[d], ny = hy + tron::DY[d];
            bool leg = tron::is_free(s, nx, ny);
            if (!leg) {
                for (int j = 0; j < M_DIM; ++j) mf[j] = 0.0f;
                mf[1] = (d == s.last_dir[player]) ? 1.0f : 0.0f;
                continue;
            }
            lmask |= uint8_t(1u << d);
            int np = (ny + 1) * STR + (nx + 1);
            int deg = 0, min_nb_deg = 4;
            bool danger = false, kill = false;
            for (int e = 0; e < 4; ++e) {
                int q2 = np + DEL[e];
                if (head_prio_grid[q2] == 1) danger = true;
                else if (head_prio_grid[q2] == -1) kill = true;
                if (!wall[q2]) {
                    ++deg;
                    int d2 = (!wall[q2 - STR]) + (!wall[q2 + 1]) + (!wall[q2 + STR]) + (!wall[q2 - 1]) - 1;
                    if (d2 < min_nb_deg) min_nb_deg = d2;
                }
            }
            if (deg == 0) min_nb_deg = 0;
            mf[0] = 1.0f;
            mf[1] = (d == s.last_dir[player]) ? 1.0f : 0.0f;
            mf[2] = deg * 0.25f;
            mf[3] = danger ? 1.0f : 0.0f;
            mf[4] = kill ? 1.0f : 0.0f;
            mf[5] = (owner[np] == player && is_art[np]) ? 1.0f : 0.0f;
            mf[6] = (d_me[np] < INF16 && d_en[np] < INF16 && std::abs(int(d_me[np]) - int(d_en[np])) <= 1) ? 1.0f : 0.0f;
            mf[7] = (d_en[np] < INF16) ? (1.0f / (1.0f + 0.2f * d_en[np])) : 0.0f;
            mf[8] = min_nb_deg * 0.25f;
            mf[9] = (deg <= 2) ? 1.0f : 0.0f;
        }
        out.legal_mask = lmask;
        out.connected_cnt = uint8_t(conn_cnt);
        out.nearest_rival = int8_t(nearest_rival);
        out.reserved = 0;
    }

    void extract(const tron::State& s, int player, Features& out) {
        prepare_board(s);
        extract_from_prepared(s, player, out, false);
    }
};

// ============================================================================
// TronNet Weights & Fast Portable Float32 Inference
// ============================================================================
// All linear / pointwise weights stored as [Cin][Cout] for auto-vectorization.
// All depthwise 3x3 weights stored as [9][C] (ky*3 + kx, c).
struct TronWeights {
    static constexpr uint32_t MAGIC = 0x54524E31u; // "TRN1"

    float stem_w[C_IN * C1], stem_b[C1];

    float b1_dw_w[9 * C1], b1_dw_b[C1];
    float b1_pw_w[C1 * C1], b1_pw_b[C1];

    float b2_dw_w[9 * C1], b2_dw_b[C1];
    float b2_pw_w[C1 * C1], b2_pw_b[C1];

    float dn_dw_w[9 * C1], dn_dw_b[C1];
    float dn_pw_w[C1 * C2], dn_pw_b[C2];

    float b3_dw_w[9 * C2], b3_dw_b[C2];
    float b3_pw_w[C2 * C2], b3_pw_b[C2];

    float b4_dw_w[9 * C2], b4_dw_b[C2];
    float b4_pw_w[C2 * C2], b4_pw_b[C2];

    float g_w[G_DIM * G_HID], g_b[G_HID];
    float t1_w[FUSE_IN * T_HID1], t1_b[T_HID1];
    float t2_w[T_HID1 * T_HID2], t2_b[T_HID2];

    float v_w[T_HID2], v_b[1];
    float p1_w[POL_IN * POL_HID], p1_b[POL_HID];
    float p2_w[POL_HID], p2_b[1];

    static constexpr size_t NUM_FLOATS =
        C_IN * C1 + C1 +
        2 * (9 * C1 + C1 + C1 * C1 + C1) +
        (9 * C1 + C1 + C1 * C2 + C2) +
        2 * (9 * C2 + C2 + C2 * C2 + C2) +
        (G_DIM * G_HID + G_HID) +
        (FUSE_IN * T_HID1 + T_HID1) +
        (T_HID1 * T_HID2 + T_HID2) +
        (T_HID2 + 1) +
        (POL_IN * POL_HID + POL_HID) +
        (POL_HID + 1);

    float* data() { return stem_w; }
    const float* data() const { return stem_w; }

    static inline float fp16_to_fp32(uint16_t h) {
        uint32_t s = uint32_t(h >> 15) << 31;
        uint32_t e = (h >> 10) & 0x1F;
        uint32_t m = h & 0x3FF;
        uint32_t f;
        if (e == 0) {
            if (m == 0) f = s;
            else {
                e = 127 - 14;
                while ((m & 0x400) == 0) { m <<= 1; --e; }
                m &= 0x3FF;
                f = s | (e << 23) | (m << 13);
            }
        } else if (e == 31) {
            f = s | 0x7F800000u | (m << 13);
        } else {
            f = s | ((e + (127 - 15)) << 23) | (m << 13);
        }
        float out;
        std::memcpy(&out, &f, 4);
        return out;
    }

    bool load_file(const char* path) {
        std::FILE* f = std::fopen(path, "rb");
        if (!f) return false;
        uint32_t magic = 0, nfloats = 0, dtype = 0;
        if (std::fread(&magic, 4, 1, f) != 1 || std::fread(&nfloats, 4, 1, f) != 1 ||
            std::fread(&dtype, 4, 1, f) != 1) {
            std::fclose(f);
            return false;
        }
        if (magic != MAGIC || nfloats != NUM_FLOATS) {
            std::fclose(f);
            return false;
        }
        bool ok = false;
        if (dtype == 32) {
            ok = (std::fread(data(), sizeof(float), NUM_FLOATS, f) == NUM_FLOATS);
        } else if (dtype == 16) {
            std::vector<uint16_t> tmp(NUM_FLOATS);
            if (std::fread(tmp.data(), sizeof(uint16_t), NUM_FLOATS, f) == NUM_FLOATS) {
                float* dst = data();
                for (size_t i = 0; i < NUM_FLOATS; ++i) dst[i] = fp16_to_fp32(tmp[i]);
                ok = true;
            }
        }
        std::fclose(f);
        return ok;
    }

    // Decode ASCII85 (using chars 33..117, excluding backslash/quote issues via shifted alphabet)
    // Custom safe base85 alphabet: 0-9 A-Z a-z !#$%&()*+-;<=>?@^_`{|}~ (85 chars, no " \ ')
    bool load_b85_fp16(const char* str, size_t len) {
        static constexpr char ALPH[86] =
            "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>?@^_`{|}~";
        int8_t rev[128];
        std::memset(rev, -1, sizeof rev);
        for (int i = 0; i < 85; ++i) rev[uint8_t(ALPH[i])] = int8_t(i);

        std::vector<uint8_t> bytes;
        bytes.reserve((len * 4) / 5 + 8);
        uint32_t acc = 0;
        int cnt = 0;
        for (size_t i = 0; i < len; ++i) {
            uint8_t ch = uint8_t(str[i]);
            if (ch >= 128 || rev[ch] < 0) continue;
            acc = acc * 85u + uint32_t(rev[ch]);
            if (++cnt == 5) {
                bytes.push_back(uint8_t((acc >> 24) & 0xFF));
                bytes.push_back(uint8_t((acc >> 16) & 0xFF));
                bytes.push_back(uint8_t((acc >> 8) & 0xFF));
                bytes.push_back(uint8_t(acc & 0xFF));
                acc = 0;
                cnt = 0;
            }
        }
        if (cnt > 1) {
            for (int k = cnt; k < 5; ++k) acc = acc * 85u + 84u;
            for (int k = 0; k < cnt - 1; ++k) {
                bytes.push_back(uint8_t((acc >> (24 - 8 * k)) & 0xFF));
            }
        }
        if (bytes.size() < NUM_FLOATS * 2) return false;
        float* dst = data();
        for (size_t i = 0; i < NUM_FLOATS; ++i) {
            uint16_t h = uint16_t(bytes[2 * i]) | (uint16_t(bytes[2 * i + 1]) << 8);
            dst[i] = fp16_to_fp32(h);
        }
        return true;
    }
};

struct alignas(64) NetScratch {
    alignas(64) float f1a[HW1 * C1];
    alignas(64) float f1b[HW1 * C1];
    alignas(64) float f2a[HW2 * C2];
    alignas(64) float f2b[HW2 * C2];
    alignas(64) float g_out[G_HID];
    alignas(64) float fuse[FUSE_IN];
    alignas(64) float t1[T_HID1];
    alignas(64) float t2[T_HID2];
    alignas(64) float pin[POL_IN];
    alignas(64) float ph[POL_HID];
};

struct EvalOut {
    float value;      // in [0, 1]
    float policy[4];  // softmax over legal moves (sums to 1)
    float logits[4];  // raw logits
};

namespace ops {

#if defined(TRONN_USE_AVX512)
#define TRONN_AVX512_ATTR __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))

// AVX-512 FMA 1x1 pointwise conv specialized for Cout = 32 (2 ZMM) and Cout = 48 (3 ZMM),
// with 4-pixel register blocking to hide weight load latency!
TRONN_AVX512_ATTR
static void pw1x1(const float* __restrict in, float* __restrict out,
                  const float* __restrict w, const float* __restrict b,
                  int Cin, int Cout, int HW, bool relu, bool add_res) {
    const __m512 zero = _mm512_setzero_ps();
    if (Cout == 32) {
        const __m512 b0 = _mm512_loadu_ps(b);
        const __m512 b1 = _mm512_loadu_ps(b + 16);
        int p = 0;
        for (; p + 3 < HW; p += 4) {
            const float* i0 = in + (p + 0) * Cin;
            const float* i1 = in + (p + 1) * Cin;
            const float* i2 = in + (p + 2) * Cin;
            const float* i3 = in + (p + 3) * Cin;
            float* o0 = out + (p + 0) * 32;
            float* o1 = out + (p + 1) * 32;
            float* o2 = out + (p + 2) * 32;
            float* o3 = out + (p + 3) * 32;
            __m512 a00 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o0), b0) : b0;
            __m512 a01 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o0 + 16), b1) : b1;
            __m512 a10 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o1), b0) : b0;
            __m512 a11 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o1 + 16), b1) : b1;
            __m512 a20 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o2), b0) : b0;
            __m512 a21 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o2 + 16), b1) : b1;
            __m512 a30 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o3), b0) : b0;
            __m512 a31 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o3 + 16), b1) : b1;
            for (int ci = 0; ci < Cin; ++ci) {
                const float* wc = w + ci * 32;
                const __m512 w0 = _mm512_loadu_ps(wc);
                const __m512 w1 = _mm512_loadu_ps(wc + 16);
                __m512 x0 = _mm512_set1_ps(i0[ci]);
                __m512 x1 = _mm512_set1_ps(i1[ci]);
                __m512 x2 = _mm512_set1_ps(i2[ci]);
                __m512 x3 = _mm512_set1_ps(i3[ci]);
                a00 = _mm512_fmadd_ps(x0, w0, a00); a01 = _mm512_fmadd_ps(x0, w1, a01);
                a10 = _mm512_fmadd_ps(x1, w0, a10); a11 = _mm512_fmadd_ps(x1, w1, a11);
                a20 = _mm512_fmadd_ps(x2, w0, a20); a21 = _mm512_fmadd_ps(x2, w1, a21);
                a30 = _mm512_fmadd_ps(x3, w0, a30); a31 = _mm512_fmadd_ps(x3, w1, a31);
            }
            if (relu) {
                a00 = _mm512_max_ps(a00, zero); a01 = _mm512_max_ps(a01, zero);
                a10 = _mm512_max_ps(a10, zero); a11 = _mm512_max_ps(a11, zero);
                a20 = _mm512_max_ps(a20, zero); a21 = _mm512_max_ps(a21, zero);
                a30 = _mm512_max_ps(a30, zero); a31 = _mm512_max_ps(a31, zero);
            }
            _mm512_storeu_ps(o0, a00); _mm512_storeu_ps(o0 + 16, a01);
            _mm512_storeu_ps(o1, a10); _mm512_storeu_ps(o1 + 16, a11);
            _mm512_storeu_ps(o2, a20); _mm512_storeu_ps(o2 + 16, a21);
            _mm512_storeu_ps(o3, a30); _mm512_storeu_ps(o3 + 16, a31);
        }
        for (; p < HW; ++p) {
            const float* inp = in + p * Cin;
            float* o = out + p * 32;
            __m512 a0 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o), b0) : b0;
            __m512 a1 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o + 16), b1) : b1;
            for (int ci = 0; ci < Cin; ++ci) {
                const float* wc = w + ci * 32;
                __m512 vx = _mm512_set1_ps(inp[ci]);
                a0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wc), a0);
                a1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wc + 16), a1);
            }
            if (relu) { a0 = _mm512_max_ps(a0, zero); a1 = _mm512_max_ps(a1, zero); }
            _mm512_storeu_ps(o, a0); _mm512_storeu_ps(o + 16, a1);
        }
    } else if (Cout == 48) {
        const __m512 b0 = _mm512_loadu_ps(b);
        const __m512 b1 = _mm512_loadu_ps(b + 16);
        const __m512 b2 = _mm512_loadu_ps(b + 32);
        int p = 0;
        for (; p + 3 < HW; p += 4) {
            const float* i0 = in + (p + 0) * Cin;
            const float* i1 = in + (p + 1) * Cin;
            const float* i2 = in + (p + 2) * Cin;
            const float* i3 = in + (p + 3) * Cin;
            float* o0 = out + (p + 0) * 48;
            float* o1 = out + (p + 1) * 48;
            float* o2 = out + (p + 2) * 48;
            float* o3 = out + (p + 3) * 48;
            __m512 a00 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o0), b0) : b0;
            __m512 a01 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o0 + 16), b1) : b1;
            __m512 a02 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o0 + 32), b2) : b2;
            __m512 a10 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o1), b0) : b0;
            __m512 a11 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o1 + 16), b1) : b1;
            __m512 a12 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o1 + 32), b2) : b2;
            __m512 a20 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o2), b0) : b0;
            __m512 a21 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o2 + 16), b1) : b1;
            __m512 a22 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o2 + 32), b2) : b2;
            __m512 a30 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o3), b0) : b0;
            __m512 a31 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o3 + 16), b1) : b1;
            __m512 a32 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o3 + 32), b2) : b2;
            for (int ci = 0; ci < Cin; ++ci) {
                const float* wc = w + ci * 48;
                const __m512 w0 = _mm512_loadu_ps(wc);
                const __m512 w1 = _mm512_loadu_ps(wc + 16);
                const __m512 w2 = _mm512_loadu_ps(wc + 32);
                __m512 x0 = _mm512_set1_ps(i0[ci]);
                __m512 x1 = _mm512_set1_ps(i1[ci]);
                __m512 x2 = _mm512_set1_ps(i2[ci]);
                __m512 x3 = _mm512_set1_ps(i3[ci]);
                a00 = _mm512_fmadd_ps(x0, w0, a00); a01 = _mm512_fmadd_ps(x0, w1, a01); a02 = _mm512_fmadd_ps(x0, w2, a02);
                a10 = _mm512_fmadd_ps(x1, w0, a10); a11 = _mm512_fmadd_ps(x1, w1, a11); a12 = _mm512_fmadd_ps(x1, w2, a12);
                a20 = _mm512_fmadd_ps(x2, w0, a20); a21 = _mm512_fmadd_ps(x2, w1, a21); a22 = _mm512_fmadd_ps(x2, w2, a22);
                a30 = _mm512_fmadd_ps(x3, w0, a30); a31 = _mm512_fmadd_ps(x3, w1, a31); a32 = _mm512_fmadd_ps(x3, w2, a32);
            }
            if (relu) {
                a00 = _mm512_max_ps(a00, zero); a01 = _mm512_max_ps(a01, zero); a02 = _mm512_max_ps(a02, zero);
                a10 = _mm512_max_ps(a10, zero); a11 = _mm512_max_ps(a11, zero); a12 = _mm512_max_ps(a12, zero);
                a20 = _mm512_max_ps(a20, zero); a21 = _mm512_max_ps(a21, zero); a22 = _mm512_max_ps(a22, zero);
                a30 = _mm512_max_ps(a30, zero); a31 = _mm512_max_ps(a31, zero); a32 = _mm512_max_ps(a32, zero);
            }
            _mm512_storeu_ps(o0, a00); _mm512_storeu_ps(o0 + 16, a01); _mm512_storeu_ps(o0 + 32, a02);
            _mm512_storeu_ps(o1, a10); _mm512_storeu_ps(o1 + 16, a11); _mm512_storeu_ps(o1 + 32, a12);
            _mm512_storeu_ps(o2, a20); _mm512_storeu_ps(o2 + 16, a21); _mm512_storeu_ps(o2 + 32, a22);
            _mm512_storeu_ps(o3, a30); _mm512_storeu_ps(o3 + 16, a31); _mm512_storeu_ps(o3 + 32, a32);
        }
        for (; p < HW; ++p) {
            const float* inp = in + p * Cin;
            float* o = out + p * 48;
            __m512 a0 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o), b0) : b0;
            __m512 a1 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o + 16), b1) : b1;
            __m512 a2 = add_res ? _mm512_add_ps(_mm512_loadu_ps(o + 32), b2) : b2;
            for (int ci = 0; ci < Cin; ++ci) {
                const float* wc = w + ci * 48;
                __m512 vx = _mm512_set1_ps(inp[ci]);
                a0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wc), a0);
                a1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wc + 16), a1);
                a2 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wc + 32), a2);
            }
            if (relu) { a0 = _mm512_max_ps(a0, zero); a1 = _mm512_max_ps(a1, zero); a2 = _mm512_max_ps(a2, zero); }
            _mm512_storeu_ps(o, a0); _mm512_storeu_ps(o + 16, a1); _mm512_storeu_ps(o + 32, a2);
        }
    }
}

TRONN_AVX512_ATTR
static void dw3x3(const float* __restrict in, float* __restrict out,
                  const float* __restrict w, const float* __restrict b,
                  int C, int H, int W, int stride, bool relu) {
    const int OH = (H + stride - 1) / stride;
    const int OW = (W + stride - 1) / stride;
    const __m512 zero = _mm512_setzero_ps();
    if (C == 32) {
        const __m512 b0 = _mm512_loadu_ps(b);
        const __m512 b1 = _mm512_loadu_ps(b + 16);
        __m512 kw0[9], kw1[9];
        for (int k = 0; k < 9; ++k) {
            kw0[k] = _mm512_loadu_ps(w + k * 32);
            kw1[k] = _mm512_loadu_ps(w + k * 32 + 16);
        }
        for (int oy = 0; oy < OH; ++oy) {
            const int y = oy * stride;
            for (int ox = 0; ox < OW; ++ox) {
                const int x = ox * stride;
                __m512 a0 = b0, a1 = b1;
                for (int dy = -1; dy <= 1; ++dy) {
                    const int ny = y + dy;
                    if (ny < 0 || ny >= H) continue;
                    const int row_k = (dy + 1) * 3;
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = x + dx;
                        if (nx < 0 || nx >= W) continue;
                        const float* inp = in + (ny * W + nx) * 32;
                        const int k = row_k + (dx + 1);
                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(inp), kw0[k], a0);
                        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(inp + 16), kw1[k], a1);
                    }
                }
                if (relu) { a0 = _mm512_max_ps(a0, zero); a1 = _mm512_max_ps(a1, zero); }
                float* o = out + (oy * OW + ox) * 32;
                _mm512_storeu_ps(o, a0);
                _mm512_storeu_ps(o + 16, a1);
            }
        }
    } else if (C == 48) {
        const __m512 b0 = _mm512_loadu_ps(b);
        const __m512 b1 = _mm512_loadu_ps(b + 16);
        const __m512 b2 = _mm512_loadu_ps(b + 32);
        __m512 kw0[9], kw1[9], kw2[9];
        for (int k = 0; k < 9; ++k) {
            kw0[k] = _mm512_loadu_ps(w + k * 48);
            kw1[k] = _mm512_loadu_ps(w + k * 48 + 16);
            kw2[k] = _mm512_loadu_ps(w + k * 48 + 32);
        }
        for (int oy = 0; oy < OH; ++oy) {
            const int y = oy * stride;
            for (int ox = 0; ox < OW; ++ox) {
                const int x = ox * stride;
                __m512 a0 = b0, a1 = b1, a2 = b2;
                for (int dy = -1; dy <= 1; ++dy) {
                    const int ny = y + dy;
                    if (ny < 0 || ny >= H) continue;
                    const int row_k = (dy + 1) * 3;
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = x + dx;
                        if (nx < 0 || nx >= W) continue;
                        const float* inp = in + (ny * W + nx) * 48;
                        const int k = row_k + (dx + 1);
                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(inp), kw0[k], a0);
                        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(inp + 16), kw1[k], a1);
                        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(inp + 32), kw2[k], a2);
                    }
                }
                if (relu) {
                    a0 = _mm512_max_ps(a0, zero);
                    a1 = _mm512_max_ps(a1, zero);
                    a2 = _mm512_max_ps(a2, zero);
                }
                float* o = out + (oy * OW + ox) * 48;
                _mm512_storeu_ps(o, a0);
                _mm512_storeu_ps(o + 16, a1);
                _mm512_storeu_ps(o + 32, a2);
            }
        }
    }
}

TRONN_AVX512_ATTR
static void linear(const float* __restrict in, float* __restrict out,
                   const float* __restrict w, const float* __restrict b,
                   int Cin, int Cout, bool relu) {
    const __m512 zero = _mm512_setzero_ps();
    if (Cout == 32) {
        __m512 a0 = _mm512_loadu_ps(b);
        __m512 a1 = _mm512_loadu_ps(b + 16);
        for (int ci = 0; ci < Cin; ++ci) {
            const float x = in[ci];
            if (x == 0.0f) continue;
            __m512 vx = _mm512_set1_ps(x);
            const float* wc = w + ci * 32;
            a0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wc), a0);
            a1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wc + 16), a1);
        }
        if (relu) { a0 = _mm512_max_ps(a0, zero); a1 = _mm512_max_ps(a1, zero); }
        _mm512_storeu_ps(out, a0);
        _mm512_storeu_ps(out + 16, a1);
    } else if (Cout == 64) {
        __m512 a0 = _mm512_loadu_ps(b);
        __m512 a1 = _mm512_loadu_ps(b + 16);
        __m512 a2 = _mm512_loadu_ps(b + 32);
        __m512 a3 = _mm512_loadu_ps(b + 48);
        for (int ci = 0; ci < Cin; ++ci) {
            const float x = in[ci];
            if (x == 0.0f) continue;
            __m512 vx = _mm512_set1_ps(x);
            const float* wc = w + ci * 64;
            a0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wc), a0);
            a1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wc + 16), a1);
            a2 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wc + 32), a2);
            a3 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wc + 48), a3);
        }
        if (relu) {
            a0 = _mm512_max_ps(a0, zero); a1 = _mm512_max_ps(a1, zero);
            a2 = _mm512_max_ps(a2, zero); a3 = _mm512_max_ps(a3, zero);
        }
        _mm512_storeu_ps(out, a0); _mm512_storeu_ps(out + 16, a1);
        _mm512_storeu_ps(out + 32, a2); _mm512_storeu_ps(out + 48, a3);
    } else if (Cout == 128) {
        __m512 a0 = _mm512_loadu_ps(b + 0),  a1 = _mm512_loadu_ps(b + 16);
        __m512 a2 = _mm512_loadu_ps(b + 32), a3 = _mm512_loadu_ps(b + 48);
        __m512 a4 = _mm512_loadu_ps(b + 64), a5 = _mm512_loadu_ps(b + 80);
        __m512 a6 = _mm512_loadu_ps(b + 96), a7 = _mm512_loadu_ps(b + 112);
        for (int ci = 0; ci < Cin; ++ci) {
            const float x = in[ci];
            if (x == 0.0f) continue;
            __m512 vx = _mm512_set1_ps(x);
            const float* wc = w + ci * 128;
            a0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wc + 0), a0);
            a1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wc + 16), a1);
            a2 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wc + 32), a2);
            a3 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wc + 48), a3);
            a4 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wc + 64), a4);
            a5 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wc + 80), a5);
            a6 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wc + 96), a6);
            a7 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wc + 112), a7);
        }
        if (relu) {
            a0 = _mm512_max_ps(a0, zero); a1 = _mm512_max_ps(a1, zero);
            a2 = _mm512_max_ps(a2, zero); a3 = _mm512_max_ps(a3, zero);
            a4 = _mm512_max_ps(a4, zero); a5 = _mm512_max_ps(a5, zero);
            a6 = _mm512_max_ps(a6, zero); a7 = _mm512_max_ps(a7, zero);
        }
        _mm512_storeu_ps(out + 0, a0);  _mm512_storeu_ps(out + 16, a1);
        _mm512_storeu_ps(out + 32, a2); _mm512_storeu_ps(out + 48, a3);
        _mm512_storeu_ps(out + 64, a4); _mm512_storeu_ps(out + 80, a5);
        _mm512_storeu_ps(out + 96, a6); _mm512_storeu_ps(out + 112, a7);
    }
}

TRONN_AVX512_ATTR
static float dot_avx512(const float* __restrict a, const float* __restrict b, int N) {
    __m512 acc = _mm512_setzero_ps();
    for (int i = 0; i < N; i += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    }
    return _mm512_reduce_add_ps(acc);
}

#else
static inline void pw1x1(const float* __restrict in, float* __restrict out,
                         const float* __restrict w, const float* __restrict b,
                         int Cin, int Cout, int HW, bool relu, bool add_res) {
    for (int p = 0; p < HW; ++p) {
        const float* inp = in + p * Cin;
        float* o = out + p * Cout;
        if (!add_res) {
            for (int co = 0; co < Cout; ++co) o[co] = b[co];
        } else {
            for (int co = 0; co < Cout; ++co) o[co] += b[co];
        }
        for (int ci = 0; ci < Cin; ++ci) {
            const float x = inp[ci];
            if (x == 0.0f) continue;
            const float* wc = w + ci * Cout;
            for (int co = 0; co < Cout; ++co) o[co] += x * wc[co];
        }
        if (relu) {
            for (int co = 0; co < Cout; ++co) if (o[co] < 0.0f) o[co] = 0.0f;
        }
    }
}

static inline void dw3x3(const float* __restrict in, float* __restrict out,
                         const float* __restrict w, const float* __restrict b,
                         int C, int H, int W, int stride, bool relu) {
    const int OH = (H + stride - 1) / stride;
    const int OW = (W + stride - 1) / stride;
    for (int oy = 0; oy < OH; ++oy) {
        const int y = oy * stride;
        for (int ox = 0; ox < OW; ++ox) {
            const int x = ox * stride;
            float* o = out + (oy * OW + ox) * C;
            for (int c = 0; c < C; ++c) o[c] = b[c];
            for (int dy = -1; dy <= 1; ++dy) {
                const int ny = y + dy;
                if (ny < 0 || ny >= H) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = x + dx;
                    if (nx < 0 || nx >= W) continue;
                    const float* inp = in + (ny * W + nx) * C;
                    const float* wk = w + ((dy + 1) * 3 + (dx + 1)) * C;
                    for (int c = 0; c < C; ++c) o[c] += inp[c] * wk[c];
                }
            }
            if (relu) {
                for (int c = 0; c < C; ++c) if (o[c] < 0.0f) o[c] = 0.0f;
            }
        }
    }
}

static inline void linear(const float* __restrict in, float* __restrict out,
                          const float* __restrict w, const float* __restrict b,
                          int Cin, int Cout, bool relu) {
    for (int co = 0; co < Cout; ++co) out[co] = b[co];
    for (int ci = 0; ci < Cin; ++ci) {
        const float x = in[ci];
        if (x == 0.0f) continue;
        const float* wc = w + ci * Cout;
        for (int co = 0; co < Cout; ++co) out[co] += x * wc[co];
    }
    if (relu) {
        for (int co = 0; co < Cout; ++co) if (out[co] < 0.0f) out[co] = 0.0f;
    }
}

static inline float dot_avx512(const float* __restrict a, const float* __restrict b, int N) {
    float s = 0.0f;
    for (int i = 0; i < N; ++i) s += a[i] * b[i];
    return s;
}
#endif

} // namespace ops

inline void forward(const TronWeights& w, const Features& feat, NetScratch& sc, EvalOut& out) {
    // 1. Stem: 1x1 C_IN -> C1 + ReLU
    ops::pw1x1(feat.spatial, sc.f1a, w.stem_w, w.stem_b, C_IN, C1, HW1, true, false);
    // 2. ResBlock 1 at 13x13
    ops::dw3x3(sc.f1a, sc.f1b, w.b1_dw_w, w.b1_dw_b, C1, PATCH, PATCH, 1, true);
    ops::pw1x1(sc.f1b, sc.f1a, w.b1_pw_w, w.b1_pw_b, C1, C1, HW1, true, true);
    // 3. ResBlock 2 at 13x13
    ops::dw3x3(sc.f1a, sc.f1b, w.b2_dw_w, w.b2_dw_b, C1, PATCH, PATCH, 1, true);
    ops::pw1x1(sc.f1b, sc.f1a, w.b2_pw_w, w.b2_pw_b, C1, C1, HW1, true, true);
    // sc.f1a holds the fine 13x13 features!

    // 4. Downsample stride-2: 13x13 -> 7x7, C1 -> C2
    ops::dw3x3(sc.f1a, sc.f1b, w.dn_dw_w, w.dn_dw_b, C1, PATCH, PATCH, 2, true);
    ops::pw1x1(sc.f1b, sc.f2a, w.dn_pw_w, w.dn_pw_b, C1, C2, HW2, true, false);
    // 5. ResBlock 3 at 7x7
    ops::dw3x3(sc.f2a, sc.f2b, w.b3_dw_w, w.b3_dw_b, C2, PATCH2, PATCH2, 1, true);
    ops::pw1x1(sc.f2b, sc.f2a, w.b3_pw_w, w.b3_pw_b, C2, C2, HW2, true, true);
    // 6. ResBlock 4 at 7x7
    ops::dw3x3(sc.f2a, sc.f2b, w.b4_dw_w, w.b4_dw_b, C2, PATCH2, PATCH2, 1, true);
    ops::pw1x1(sc.f2b, sc.f2a, w.b4_pw_w, w.b4_pw_b, C2, C2, HW2, true, true);
    // sc.f2a holds the coarse 7x7 features!

    // 7. Global feature branch
    ops::linear(feat.global, sc.g_out, w.g_w, w.g_b, G_DIM, G_HID, true);

    // 8. Pool coarse 7x7 (avg, max, center) + fine center + global
    float* avgp = sc.fuse;
    float* maxp = sc.fuse + C2;
    float* ctr2 = sc.fuse + C2 * 2;
    float* ctr1 = sc.fuse + C2 * 3;
    float* gout = sc.fuse + C2 * 3 + C1;

    for (int c = 0; c < C2; ++c) {
        avgp[c] = 0.0f;
        maxp[c] = -1e30f;
    }
    for (int p = 0; p < HW2; ++p) {
        const float* fp = sc.f2a + p * C2;
        for (int c = 0; c < C2; ++c) {
            avgp[c] += fp[c];
            if (fp[c] > maxp[c]) maxp[c] = fp[c];
        }
    }
    const float inv_hw2 = 1.0f / float(HW2);
    for (int c = 0; c < C2; ++c) avgp[c] *= inv_hw2;

    const int c2_idx = (PATCH2 / 2) * PATCH2 + (PATCH2 / 2); // (3, 3)
    const int c1_idx = HALF * PATCH + HALF;                  // (6, 6)
    std::memcpy(ctr2, sc.f2a + c2_idx * C2, C2 * sizeof(float));
    std::memcpy(ctr1, sc.f1a + c1_idx * C1, C1 * sizeof(float));
    std::memcpy(gout, sc.g_out, G_HID * sizeof(float));

    // 9. Fusion Trunk
    ops::linear(sc.fuse, sc.t1, w.t1_w, w.t1_b, FUSE_IN, T_HID1, true);
    ops::linear(sc.t1, sc.t2, w.t2_w, w.t2_b, T_HID1, T_HID2, true);

    // 10. Value Head
    float v_logit = w.v_b[0] + ops::dot_avx512(sc.t2, w.v_w, T_HID2);
    out.value = 1.0f / (1.0f + std::exp(-std::clamp(v_logit, -20.0f, 20.0f)));

    // 11. D4-Equivariant Policy Head (U=0, R=1, D=2, L=3)
    static constexpr int FINE_NB[4] = {
        (HALF - 1) * PATCH + HALF, // U (6, 5)
        HALF * PATCH + (HALF + 1), // R (7, 6)
        (HALF + 1) * PATCH + HALF, // D (6, 7)
        HALF * PATCH + (HALF - 1)  // L (5, 6)
    };
    static constexpr int COARSE_NB[4] = {
        (PATCH2 / 2 - 1) * PATCH2 + (PATCH2 / 2), // U (3, 2)
        (PATCH2 / 2) * PATCH2 + (PATCH2 / 2 + 1), // R (4, 3)
        (PATCH2 / 2 + 1) * PATCH2 + (PATCH2 / 2), // D (3, 4)
        (PATCH2 / 2) * PATCH2 + (PATCH2 / 2 - 1)  // L (2, 3)
    };

    float max_l = -1e30f;
    for (int d = 0; d < 4; ++d) {
        if (!(feat.legal_mask & (1u << d))) {
            out.logits[d] = -1e9f;
            continue;
        }
        std::memcpy(sc.pin, sc.t2, T_HID2 * sizeof(float));
        std::memcpy(sc.pin + T_HID2, sc.f1a + FINE_NB[d] * C1, C1 * sizeof(float));
        std::memcpy(sc.pin + T_HID2 + C1, sc.f2a + COARSE_NB[d] * C2, C2 * sizeof(float));
        std::memcpy(sc.pin + T_HID2 + C1 + C2, feat.move + d * M_DIM, M_DIM * sizeof(float));

        ops::linear(sc.pin, sc.ph, w.p1_w, w.p1_b, POL_IN, POL_HID, true);
        float lg = w.p2_b[0] + ops::dot_avx512(sc.ph, w.p2_w, POL_HID);
        out.logits[d] = lg;
        if (lg > max_l) max_l = lg;
    }

    if (feat.legal_mask == 0) {
        for (int d = 0; d < 4; ++d) out.policy[d] = 0.25f;
    } else {
        float sum = 0.0f;
        for (int d = 0; d < 4; ++d) {
            if (feat.legal_mask & (1u << d)) {
                out.policy[d] = std::exp(std::max(-30.0f, out.logits[d] - max_l));
                sum += out.policy[d];
            } else {
                out.policy[d] = 0.0f;
            }
        }
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
        for (int d = 0; d < 4; ++d) out.policy[d] *= inv;
    }
}

// ============================================================================
// Simultaneous-Move MCTS (Decoupled-PUCT) for 1v1, 3-4p, 12p, & Isolated Mode
// ============================================================================
// Models up to MAX_ACT = 3 simultaneously active players (me + up to 2 closest
// connected rivals). Non-modeled distant players advance with cheap safe steps.
struct SMMCTS {
    static constexpr int MAX_ACT = 3;
    static constexpr int MAX_CHILDREN = 64; // 4^3

    struct Node {
        int visits = 0;
        int n_act = 0;                     // 1, 2, or 3 active modeled players
        uint8_t legal[MAX_ACT] = {};       // legal move bitmask for each active player
        float prior[MAX_ACT][4] = {};      // NN policy prior for each active player
        float init_v[MAX_ACT] = {};        // initial NN value
        int N_a[MAX_ACT][4] = {};          // marginal action visit counts
        float W_a[MAX_ACT][4] = {};        // marginal action total value
        int child_idx[MAX_CHILDREN];       // flattened joint child index, -1 if unexpanded
        bool expanded = false;
        bool terminal = false;
        float term_v[MAX_ACT] = {};

        void reset() {
            visits = 0;
            n_act = 0;
            expanded = false;
            terminal = false;
            std::memset(legal, 0, sizeof legal);
            std::memset(N_a, 0, sizeof N_a);
            std::memset(W_a, 0, sizeof W_a);
            for (int i = 0; i < MAX_CHILDREN; ++i) child_idx[i] = -1;
        }
    };

    std::vector<Node> pool;
    std::vector<Node> pool_tmp;
    FeatScratch fsc;
    NetScratch nsc;
    Features feat_tmp;

    // Active player list for current search
    int act_ids[MAX_ACT];
    int n_act = 1;
    int bg_root_dir[tron::MAXN]; // root NN / safe move for background players

    // Subtree reuse state across consecutive turns (used in competition mode)
    bool has_prev = false;
    tron::State prev_root_s;
    int prev_act_ids[MAX_ACT] = {};
    int prev_n_act = 0;
    int prev_bg_dir[tron::MAXN] = {};

    // Hyperparameters
    float c_puct = 1.35f;
    float fpu_red = 0.12f;
    float draw_val_2p = 0.50f; // 0.50 = pure Nash; 0.40 = mild contempt (avoids lazy draws when equal)

    explicit SMMCTS(size_t reserve_nodes = 4096) {
        pool.reserve(reserve_nodes);
        pool_tmp.reserve(reserve_nodes);
    }

    // Compact reachable subtree rooted at child_root into pool_tmp and swap into pool
    void compact_subtree(int child_root) {
        pool_tmp.clear();
        std::vector<int> remap(pool.size(), -1);
        std::vector<int> order;
        order.reserve(256);
        remap[child_root] = 0;
        order.push_back(child_root);
        for (size_t idx = 0; idx < order.size(); ++idx) {
            int old_id = order[idx];
            const Node& src = pool[old_id];
            for (int c = 0; c < MAX_CHILDREN; ++c) {
                int ch = src.child_idx[c];
                if (ch >= 0 && remap[ch] < 0) {
                    remap[ch] = int(order.size());
                    order.push_back(ch);
                }
            }
        }
        pool_tmp.resize(order.size());
        for (size_t i = 0; i < order.size(); ++i) {
            pool_tmp[i] = pool[order[i]];
            for (int c = 0; c < MAX_CHILDREN; ++c) {
                int ch = pool_tmp[i].child_idx[c];
                pool_tmp[i].child_idx[c] = (ch >= 0) ? remap[ch] : -1;
            }
        }
        pool.swap(pool_tmp);
    }

    int alloc_node() {
        int id = int(pool.size());
        pool.emplace_back();
        pool.back().reset();
        return id;
    }

    // Fast safe move for distant unmodeled players in 4p/12p
    static inline int fast_bg_move(const tron::State& s, int k) {
        int best = s.last_dir[k], best_sc = -1;
        for (int d = 0; d < 4; ++d) {
            int nx = s.x[k] + tron::DX[d], ny = s.y[k] + tron::DY[d];
            if (!tron::is_free(s, nx, ny)) continue;
            int deg = 0;
            for (int e = 0; e < 4; ++e) deg += tron::is_free(s, nx + tron::DX[e], ny + tron::DY[e]);
            int sc = deg * 4 + (d == s.last_dir[k] ? 1 : 0);
            if (sc > best_sc) { best_sc = sc; best = d; }
        }
        return best;
    }

    // Select active players for the root search
    void select_active_players(const tron::State& s, int me) {
        act_ids[0] = me;
        n_act = 1;
        if (s.N == 2) {
            int opp = 1 - me;
            if (s.alive[opp]) {
                // Check if connected via BFS from me
                fsc.extract(s, me, feat_tmp);
                if (feat_tmp.connected_cnt > 0) {
                    act_ids[1] = opp;
                    n_act = 2;
                }
            }
            return;
        }
        // Multiplayer (3, 4, 12): rank connected enemies by urgency (headon threat, then BFS distance)
        fsc.extract(s, me, feat_tmp);
        if (feat_tmp.connected_cnt == 0) return;

        struct Cand { int id, dist, urgent; };
        Cand cands[tron::MAXN];
        int nc = 0;
        const int my_prio = FeatScratch::prio(me, s.turn, s.N);
        static constexpr int STR = FeatScratch::STR;
        static constexpr int DEL[4] = {-STR, 1, STR, -1};
        for (int k = 0; k < s.N; ++k) {
            if (k == me || !s.alive[k]) continue;
            int hk = (s.y[k] + 1) * STR + (s.x[k] + 1);
            int bestd = FeatScratch::INF16;
            for (int d = 0; d < 4; ++d) {
                int dd = fsc.d_me[hk + DEL[d]];
                if (dd < bestd) bestd = dd;
            }
            if (bestd < FeatScratch::INF16) {
                int md = std::abs(s.x[k] - s.x[me]) + std::abs(s.y[k] - s.y[me]);
                int urg = (md <= 2) ? 1 : 0; (void)my_prio;
                cands[nc++] = {k, bestd + 1, urg};
            }
        }
        std::sort(cands, cands + nc, [](const Cand& a, const Cand& b) {
            if (a.urgent != b.urgent) return a.urgent > b.urgent;
            return a.dist < b.dist;
        });
        if (nc >= 1) {
            act_ids[n_act++] = cands[0].id;
            // Include 2nd rival if close enough (within distance 10 or headon threat)
            if (nc >= 2 && (cands[1].urgent || cands[1].dist <= 10)) {
                act_ids[n_act++] = cands[1].id;
            }
        }
    }

    // Compute exact terminal score in [0, 1] for player k when game over or player dead
    static inline float terminal_rank_score(const tron::State& s, int k) {
        auto key = [&](int j) { return s.alive[j] ? 1000000 : s.death_turn[j]; };
        int myk = key(k);
        int below = 0, eq = 0;
        for (int j = 0; j < s.N; ++j) {
            if (j == k) continue;
            int kj = key(j);
            if (myk > kj) ++below;
            else if (myk == kj) ++eq;
        }
        return (float(below) + 0.5f * float(eq)) / float(std::max(1, s.N - 1));
    }

    // Evaluate and expand a node using TronNet
    void expand_node(int nid, const tron::State& s, const TronWeights& w, float out_v[MAX_ACT]) {
        Node& nd = pool[nid];
        nd.n_act = n_act;
        nd.expanded = true;

        // Terminal if game is over OR me (act_ids[0]) is dead
        if (s.over || !s.alive[act_ids[0]]) {
            nd.terminal = true;
            for (int i = 0; i < n_act; ++i) {
                float sc = terminal_rank_score(s, act_ids[i]);
                if (s.N == 2 && i == 0 && std::fabs(sc - 0.5f) < 1e-3f) sc = draw_val_2p;
                // Slight bonus for surviving longer if dead / winning faster if alive
                if (!s.alive[act_ids[i]]) sc += 1e-4f * float(s.death_turn[act_ids[i]]);
                nd.term_v[i] = out_v[i] = std::clamp(sc, 0.0f, 1.0f);
            }
            return;
        }

        // Evaluate each active alive player via TronNet (sharing board-level Voronoi + Tarjan!)
        fsc.prepare_board(s);
        EvalOut ev[MAX_ACT];
        bool first_done = false;
        for (int i = 0; i < n_act; ++i) {
            int pid = act_ids[i];
            if (!s.alive[pid]) {
                nd.legal[i] = 0;
                nd.init_v[i] = terminal_rank_score(s, pid);
                for (int d = 0; d < 4; ++d) nd.prior[i][d] = 0.0f;
                continue;
            }
            bool can_swap_2p = (s.N == 2 && first_done);
            fsc.extract_from_prepared(s, pid, feat_tmp, can_swap_2p);
            first_done = true;
            forward(w, feat_tmp, nsc, ev[i]);
            nd.legal[i] = feat_tmp.legal_mask;
            nd.init_v[i] = ev[i].value;
            for (int d = 0; d < 4; ++d) nd.prior[i][d] = ev[i].policy[d];
        }

        // In 1v1 with both active & alive, symmetrize value for zero-sum variance reduction!
        if (s.N == 2 && n_act == 2 && s.alive[act_ids[0]] && s.alive[act_ids[1]]) {
            float v0 = 0.5f * (nd.init_v[0] + (1.0f - nd.init_v[1]));
            nd.init_v[0] = v0;
            nd.init_v[1] = 1.0f - v0;
        }
        for (int i = 0; i < n_act; ++i) out_v[i] = nd.init_v[i];
    }

    int select_action(const Node& nd, int i) const {
        uint8_t lm = nd.legal[i];
        if (lm == 0) return 0; // dead or no legal move (slot 0 placeholder)
        // Fast path if only 1 legal move
        if ((lm & (lm - 1)) == 0) return std::countr_zero(lm);

        const float sqrt_n = std::sqrt(float(nd.visits + 1));
        const float fpu = std::max(0.0f, nd.init_v[i] - fpu_red);
        int best_d = -1;
        float best_sc = -1e30f;
        for (int d = 0; d < 4; ++d) {
            if (!(lm & (1u << d))) continue;
            int na = nd.N_a[i][d];
            float q = (na > 0) ? (nd.W_a[i][d] / float(na)) : fpu;
            float u = c_puct * nd.prior[i][d] * sqrt_n / float(1 + na);
            float sc = q + u;
            if (sc > best_sc) {
                best_sc = sc;
                best_d = d;
            }
        }
        return best_d;
    }

    static inline int joint_key(const int a[MAX_ACT], int na) {
        if (na == 1) return a[0];
        if (na == 2) return a[0] * 4 + a[1];
        return (a[0] * 4 + a[1]) * 4 + a[2];
    }

    struct SearchResult {
        int best_dir;
        float root_q;
        float root_policy[4]; // visit distribution for me
        int sims;
    };

    // Run SM-MCTS from root state s for player me.
    // Stops when additional simulations >= max_sims OR (stop_margin_ms > 0 && budget_left() < stop_margin_ms)
    SearchResult search(const tron::State& root_s, int me, const TronWeights& w,
                        int max_sims, double stop_margin_ms = -1.0,
                        bool add_noise = false, uint64_t* rng_state = nullptr,
                        bool reuse_tree = false, double wall_limit_ms = -1.0) {
        const auto search_t0 = std::chrono::steady_clock::now();
        select_active_players(root_s, me);

        // Precompute root safe moves for background players
        for (int k = 0; k < root_s.N; ++k) {
            bg_root_dir[k] = root_s.alive[k] ? fast_bg_move(root_s, k) : root_s.last_dir[k];
        }

        // Check if we can cleanly reuse the exact matching child subtree from previous turn!
        bool reused = false;
        if (reuse_tree && has_prev && !pool.empty() &&
            root_s.N == prev_root_s.N && root_s.turn == prev_root_s.turn + 1 &&
            n_act == prev_n_act && prev_act_ids[0] == me) {
            bool same_acts = true;
            for (int i = 0; i < n_act; ++i) {
                if (act_ids[i] != prev_act_ids[i] || !root_s.alive[act_ids[i]]) same_acts = false;
            }
            // Verify any background players (if N > 2) moved exactly as prev_bg_dir predicted
            bool bg_match = true;
            if (same_acts && root_s.N > n_act) {
                for (int k = 0; k < root_s.N; ++k) {
                    bool is_act = false;
                    for (int i = 0; i < n_act; ++i) if (act_ids[i] == k) is_act = true;
                    if (!is_act && prev_root_s.alive[k] && root_s.last_dir[k] != prev_bg_dir[k]) {
                        bg_match = false;
                        break;
                    }
                }
            }
            if (same_acts && bg_match) {
                int taken[MAX_ACT] = {};
                for (int i = 0; i < n_act; ++i) taken[i] = root_s.last_dir[act_ids[i]];
                int jk = joint_key(taken, n_act);
                int cid = pool[0].child_idx[jk];
                if (cid > 0 && cid < int(pool.size()) && pool[cid].expanded && !pool[cid].terminal) {
                    compact_subtree(cid);
                    reused = true;
                }
            }
        }

        int root = 0;
        if (!reused) {
            pool.clear();
            root = alloc_node();
            float v_buf[MAX_ACT];
            expand_node(root, root_s, w, v_buf);
        }

        // Save state for next turn's subtree reuse
        if (reuse_tree) {
            has_prev = true;
            prev_root_s = root_s;
            prev_n_act = n_act;
            for (int i = 0; i < n_act; ++i) prev_act_ids[i] = act_ids[i];
            for (int k = 0; k < root_s.N; ++k) prev_bg_dir[k] = bg_root_dir[k];
        } else {
            has_prev = false;
        }

        // Quick exit if <= 1 legal move for me
        uint8_t my_lm = pool[root].legal[0];
        if (my_lm == 0) {
            SearchResult res{root_s.last_dir[me], pool[root].init_v[0], {0, 0, 0, 0}, 0};
            res.root_policy[root_s.last_dir[me]] = 1.0f;
            return res;
        }
        if ((my_lm & (my_lm - 1)) == 0) {
            int only_d = std::countr_zero(my_lm);
            SearchResult res{only_d, pool[root].init_v[0], {0, 0, 0, 0}, 1};
            res.root_policy[only_d] = 1.0f;
            return res;
        }

        // Optional Dirichlet-like exploration noise at root (for self-play)
        if (add_noise && rng_state) {
            auto next_u = [&]() -> float {
                uint64_t z = (*rng_state += 0x9E3779B97F4A7C15ULL);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                return float((z ^ (z >> 31)) >> 40) * (1.0f / 16777216.0f);
            };
            for (int i = 0; i < n_act; ++i) {
                uint8_t lm = pool[root].legal[i];
                if (__builtin_popcount(lm) <= 1) continue;
                float g[4] = {}, gsum = 0.0f;
                for (int d = 0; d < 4; ++d) {
                    if (lm & (1u << d)) {
                        // Gamma(0.8, 1) approx via -log(u) * u^0.25
                        float u1 = std::max(1e-6f, next_u());
                        float u2 = std::max(1e-6f, next_u());
                        g[d] = -std::log(u1) * std::pow(u2, 0.25f);
                        gsum += g[d];
                    }
                }
                if (gsum > 0.0f) {
                    const float eps = 0.12f;
                    for (int d = 0; d < 4; ++d) {
                        if (lm & (1u << d)) {
                            pool[root].prior[i][d] = (1.0f - eps) * pool[root].prior[i][d] + eps * (g[d] / gsum);
                        }
                    }
                }
            }
        }

        int path_nodes[128];
        int path_acts[128][MAX_ACT];
        int sims = 0;

        for (; sims < max_sims; ++sims) {
            if (wall_limit_ms > 0.0) {
                if ((sims & 7) == 7) {
                    double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - search_t0).count();
                    if (dt >= wall_limit_ms) break;
                }
            } else if (stop_margin_ms > 0.0 && (sims & 1) == 1 && tron::budget_left() < stop_margin_ms) break;

            int cur = root;
            tron::State s = root_s;
            int plen = 0;
            float leaf_v[MAX_ACT];

            while (true) {
                Node& nd = pool[cur];
                if (nd.terminal) {
                    for (int i = 0; i < n_act; ++i) leaf_v[i] = nd.term_v[i];
                    break;
                }
                int chosen[MAX_ACT] = {};
                for (int i = 0; i < n_act; ++i) chosen[i] = select_action(nd, i);
                int jk = joint_key(chosen, n_act);

                if (plen < 127) {
                    path_nodes[plen] = cur;
                    for (int i = 0; i < n_act; ++i) path_acts[plen][i] = chosen[i];
                    ++plen;
                }

                // Advance state
                int moves[tron::MAXN];
                for (int k = 0; k < s.N; ++k) {
                    moves[k] = (plen == 1) ? bg_root_dir[k] : (s.alive[k] ? fast_bg_move(s, k) : s.last_dir[k]);
                }
                for (int i = 0; i < n_act; ++i) {
                    int pid = act_ids[i];
                    moves[pid] = (nd.legal[i] != 0) ? chosen[i] : s.last_dir[pid];
                }
                tronn::step_2010(s, moves);

                int nxt = nd.child_idx[jk];
                if (nxt < 0) {
                    nxt = alloc_node();
                    pool[cur].child_idx[jk] = nxt;
                    expand_node(nxt, s, w, leaf_v);
                    pool[nxt].visits = 1;
                    break;
                }
                cur = nxt;
            }

            // Backpropagate
            for (int p = plen - 1; p >= 0; --p) {
                Node& nd = pool[path_nodes[p]];
                nd.visits += 1;
                for (int i = 0; i < n_act; ++i) {
                    int a = path_acts[p][i];
                    nd.N_a[i][a] += 1;
                    nd.W_a[i][a] += leaf_v[i];
                }
            }
        }

        // Build result from root visits (with KataGo-style LCB move selection in competition mode)
        const Node& r = pool[root];
        SearchResult res;
        res.sims = sims;
        int total_n = 0, max_n = 0;
        float root_w = 0.0f;
        for (int d = 0; d < 4; ++d) {
            if (!(my_lm & (1u << d))) {
                res.root_policy[d] = 0.0f;
                continue;
            }
            int na = r.N_a[0][d];
            total_n += na;
            if (na > max_n) max_n = na;
            root_w += r.W_a[0][d];
        }
        int best_d = -1;
        float best_score = -1e30f;
        const bool use_lcb = (!add_noise && max_n >= 16);
        const int min_lcb_n = std::max(4, max_n / 4);
        for (int d = 0; d < 4; ++d) {
            if (!(my_lm & (1u << d))) continue;
            int na = r.N_a[0][d];
            float q = (na > 0) ? (r.W_a[0][d] / float(na)) : 0.0f;
            float sc;
            if (use_lcb) {
                sc = (na >= min_lcb_n) ? (q - 0.50f / std::sqrt(float(na))) : (-10.0f + float(na) * 1e-3f);
            } else {
                sc = float(na) + 0.01f * q;
            }
            if (sc > best_score) {
                best_score = sc;
                best_d = d;
            }
        }
        if (total_n > 0) {
            // KataGo-style Q-filtered policy target pruning: suppress forced-exploration visits on inferior moves!
            float q_best = -1.0f;
            for (int d = 0; d < 4; ++d) {
                if ((my_lm & (1u << d)) && r.N_a[0][d] >= std::max(2, max_n / 4)) {
                    float q = r.W_a[0][d] / float(r.N_a[0][d]);
                    if (q > q_best) q_best = q;
                }
            }
            if (q_best < 0.0f && best_d >= 0 && r.N_a[0][best_d] > 0) {
                q_best = r.W_a[0][best_d] / float(r.N_a[0][best_d]);
            }
            float wsum = 0.0f;
            for (int d = 0; d < 4; ++d) {
                if ((my_lm & (1u << d)) && r.N_a[0][d] > 0) {
                    float q = r.W_a[0][d] / float(r.N_a[0][d]);
                    float pen = std::exp(std::min(0.0f, (q - q_best) * 14.0f));
                    res.root_policy[d] = float(r.N_a[0][d]) * pen;
                    wsum += res.root_policy[d];
                } else {
                    res.root_policy[d] = 0.0f;
                }
            }
            if (wsum > 0.0f) {
                for (int d = 0; d < 4; ++d) res.root_policy[d] /= wsum;
            } else {
                for (int d = 0; d < 4; ++d) res.root_policy[d] = float(r.N_a[0][d]) / float(total_n);
            }
            res.root_q = (best_d >= 0 && r.N_a[0][best_d] > 0)
                         ? (r.W_a[0][best_d] / float(r.N_a[0][best_d]))
                         : (root_w / float(total_n));
        } else {
            for (int d = 0; d < 4; ++d) res.root_policy[d] = r.prior[0][d];
            res.root_q = r.init_v[0];
            // Fallback to highest prior legal move
            float bp = -1.0f;
            for (int d = 0; d < 4; ++d) {
                if ((my_lm & (1u << d)) && r.prior[0][d] > bp) { bp = r.prior[0][d]; best_d = d; }
            }
        }
        res.best_dir = (best_d >= 0) ? best_d : root_s.last_dir[me];
        return res;
    }
};

} // namespace tronn

namespace {

static const char WEIGHTS_B85[] =
    "E<J0t#;}PnI;;^m<T*#a6}Abz@-q81$+QQyiMgUURlZZMRXUG6`!v`ya<&#Zt|jO^KsA3l$u@AbIjgocbv?(Z!n@n2rnvN`ptq4EP_@UreYk18$-H8~UblcV"
    "aiz~N5Vv4AB)5&ZF|qbF<1TbPce2&J5SSe^S+55?Z?w6PAvo2t-ZTv~$v2>@*S+gF9jh%eg1qoNFSJs)kR|pvM=>)u(ziXoM>I^hguN|3ud{PJ?kue{qPYk;"
    "t}z@y-@5*>f4!V6Ww@$1JUCFZ6}cO{c)UzLK{1@R|EuIQZ@RlRtF=(MZX%Gn47h+j0<%KBF{ytuXEfJ4&oN*-SQ|UDwmCPpJh;KGW<QuZ<g>NA&Ob;%c)YW%"
    "kg;VqbVs{C0zW6e`nSfqeW$NHF{|pT7OW*T+&qmtHaIdd=D4@5l(h`FtT?m3h`ijmM>K4#+pt=&X|2sYe7SkJeZa@UU%)vnuQ&0z`Y^aXExi3anYOvS^*S87"
    "<vF>*(~>|Tw>I>*;lc|z+B7-92t8{!O2IU|BtNM=UA>Gxr97!aLBCZm$T~y0@wg~Lnn67}m$L^!^f<gMB0%H5=rts`bGurt&OW%ciNLo$syRkH1-(e1F+6Xt"
    "oIp^tjYE1r&P5Zy2eMVR*uk>AXF*#zxVS(&vAs@26+(6-`Z$cZMKvF?o<Uy7kuoX1Cq894X2b`%_Px?GrMrf><w%q>azTK<4m*u8r?5J+=fLy5thkLdSF?z;"
    "bH5)z`#Gt%@wG-MSUx^FGPeLWytAUfsXV*8LbzbG@IS>p6uLz+lDYf56*;1?Ah$X{Rynq{<g%YObvOk)=0Gi_II=sq&NwW%<2Q6XjIhnC+qa-S%s{$9S-w{>"
    "$hmjA*uG)98Nxulk2nCiX*?pkogjd*8MivS8axELN4D5A)U>E0|21E@=(ox@biaEzVx!ox$i6*1#=a#qT{wO=!M)@)Y_-Qe4zQfKGrh&VDZKhJAhz5(7pWDs"
    "4>~isgfqUiR=w^ighaYJp1&PF{j`+1xIo)L)4;R0YOT7i-aOqjA-S8ob+@cC60?E72q{aurnmq&d$h(jfHH=>7d3aNq^-|3dO;m9>%IfLP`465+&EZ2aHQ8P"
    "y0@IKdO%{YsJUCOr?#-VJs;ma?J$xu_q!`JV>V_yAHTXdVJcHM!8UKCCA(8Sb3S}MCAl^?cRj~EGd7F7^*d#}y1ggB!myb=v9z`@T08;5l)Q1b{5B@J7q-~G"
    "^E9D7ueeXaTshP+p|oDKQaa7G&b%ov@44@?b}245CM=MzoGj0*Uc8N|4ZAWl9W0f!WHRToDkv?hn!JiNd7b}0H?qD!b2I`uvo-iQu_wT`qq6k5Ul9+p`ZJ8R"
    "nz=l<W3W{><TRQyHmPqZcR4+%05y!KUO1v9o3+-Y)-;4Yv9+ARtT|3E8n$7xRXWbMmb@A+ez};l9V|k=$}M-VA0))AHoO!lt2!q#rYz^COfy8Z^f4(ie7w`L"
    "ZHQq%O0ADT>NNs7#Wc=1X{y+^mb4kVyeKxbkTfzirZgwHHn5X5P&L^!M5)`MXEOu04X$`7!8r-IJi05WyDc(5N<FT_6|^!vo4ffu6}ZW{4Ma~t#=LAW13G>_"
    "mbAOMUoJ5=VLPcfv@PI0>LXn_6R|<MR=ei3DL)vq#t%Y2g)DkNV>D|yJ~hrb9wXniceL!e5TFvYOElOtYBUVF4z@ToVKss=*)Uu$KQiF2r>+|;IW;sij=IOS"
    "uQbIy=e3T(9XXFJMzs;MzdG5re7qzufw@Jqx-1&LiKLORoF#m(HM|ZcEjt1=fgolrYcnvlax*%#pS)Z&XCn+hsVlfZrZdGj*EP{NWUFVkceCrctr2Ck6Ejt|"
    "e6@VHhql}{@-%8QFE8XUrnK9sb~H&bi#ubkf41l=)-;Vh3%L%#yg4T|HML8$Fgmri&%DSmgt-f{P%P&+x+t@;Q7>^XX1pCN0=zXd?JrTc1T(9(j4Y2Em%I$L"
    "#ku^yPdNHK-@G}#KB=j=9=t(5#5BsTt2!P%w7f_rtET!sra33HR5a(gMYz+vD7!2zr@H<*jJ*1pe>*0#@wA$<*Qz6|My_tJ$SY^FMI-ODbuMc(>#ylEm@VO~"
    "`L02!FtjSL$gyN7mN*44EvZSJkFg-KVKWXb=d6Jw53lR9Yp|X$s4t8!8?eN)tGGtG!z|#e9j)!J#j<Cq*sTSy_ONj+$e~j;{V>3*Xs@?2s4^F@UNDaxu&CxU"
    "#;Q&scrXd95i<9&K`&S<Qn0qLXEA^`P%$hqQZs#}cP<1nDKw-pLLetGa5H<bbgI>>A*N|58Y!JJVK9#_Vlvh?+^wW6HY=sLGAtUkp|{a8HmE(aPP6E&VxX0^"
    "QKfJhRxQdfL!tUHLb9l#4>TPn)U$dt$}PDylQdPVzPB72`K<IbkuReyIx@elcC=cyBrkO{HZaSq5jNbka4gWUF17cw@u+z)VJ0@Q+o_u_tF96@?W2&d{I@JK"
    "F);Hi6t)hl2(xLiM70C4^RAO7__k0s_py&QAT#qdoGrw&7ck5)$*n3cz?%*>rmEX8$tkTd_OTx^%&Dv{54VJ`S2c7g{Uj~2#V{_eSTH`T^(@9G;I-SZ7ckti"
    "kgfqR9V|($VI8F^H7uJnYOP=>;I23?$1=L3z%eVPd!~S>T%-Y$h_09|*{~L{P%`E)KsHx3d^8*({WSit6Re3XJ-TfvmMPRU5wZm<8!VVPS~JTriK30J@Gf~P"
    "tEi@{S}>NImN%fPeK85RPN<i)6dq);%rKuYpR_i$-XGGaT%~oZSh7Ve5-W7AgDf+!FEAsx(<(r$3b^Dc(lDT{V=?ioF*4GyyqG+%=rVCJyd-Wi)wJX<OE<nX"
    "4zzkK-Z!VMBQbxt*EGQ+4Kj+c->+mbGBe>bK{a|Pz%SIc1*c)O)2b^telTmbkuwu8$h8|SY%m!u{5VW7d#v{|)-XybGp+%*D=?EX_o*4Cv$QZHWwNO?o;DV!"
    "88-pAt*R}Rkf?Gq#xTV$IWdE^s;|8)HnU_i7P5}2&8`}?^{{=U5Va4jm!~Z=AGC2Y9<zTe2?fnCC@jRV!!GtOJSpX_T)2O!m94&|zc_rdOR-NVa<jd$<~0^K"
    "zpUFMQntIVDl$|kr>LH<lP@W;g)z>y;3x#JZL@zRoUq_H0jx!`7_~(#Bq=|ruQHb{h_%Wxv@v`xa54)qBQo$K-lSJ5N;I#sN-1u)STQlJ%q_1r?=`z5gE-W#"
    ">8>F&&@r$!$ElDorm%vs>nnA)QMB<f$uguhr?tc}T(66*p|R;O38`x|oi)L<va@_IS2esX%P`xrbTFH#U$UmJ)G^1hg0Pk}1}1<t3p5Zd9H^Kty)g~3f~e=L"
    "XR7j|cr3asAFFS$QMBJKmYm0|6EBpqcroWPCN2)DgEkl>ft-q~WgRu0m94I@F0n$eIi)|X6R$3~>@#qwx3Va?2Q02L1q!~ay)&IN?=Czs4>2>aJ2KRyf~;($"
    "Xf|LrkFpFrA1ezj<)U&ecrfj)+Avf$S+uG<L^Qax%%G*Q#w|Lu`>H`RDl-E#I4@c$FSVPreLGbz$FT1<&ax1#dN)Wa5U%Yp$}}`EXt1}a3$Bng+%wuWOfEUJ"
    "TdRDf@2*IxMX8^&C9W5;H6k6TeXu<?b2PXl7cB=bi8t;lU@v95y|F<xCbsRWi!uQ%)w1ij@+tPTrzznrpsyq^!YmfGx2*G@J~qoL8>pPDW+yy0X1C}p^r-W#"
    "uPDr}o-BDVM6ArK9huFiy&|z6_BF1l;3i=;bh!96gf(X}K`=Hf940%uWi@-V<Si?<hPCN22{yqbEi`&9e>DlM_B7D6J2Wt<<*+@pYpi81L9marX|o76b}t64"
    "x-dH(6tHV804y7?U9ep+RV=-<KC!ef7OX)r>$65Mu(I2;qcSwJSEULz1E=dWG`E&4hbE=3Ofhe<t*NiEbF3L9mZ0`7udVa1Te3Kr>89Er5iGK`7^D*~v#;Ty"
    "RJ2(qek}y8ue4D%gRBf4d$ANXWT-qeOPpFU7c+b=Dm7WO$+9giG%kX$qc0;c-8817PqDc*Zl)_Xi7_HBqAeJ)RIPNfk1-vvDy=`XK`@#!DzC0ESuZlR!L5#~"
    "b})jm39{I!N-QX_DWfzjV=@+=8nSvO`7s%=52iJ)oTN~cYcT$_^)YTVSSo=sF|s5sZ>%pc*`QiBI5EMbjVY`yAug?_LLn+KlOd(7O{(*)`7TTyjx{(kfiah>"
    "8#fa&KBgYIma*KhwJohR%CO_Bb+*MQ4ycy4VYS>a#jU?C{wkogWF#o6$uajaJTsXkur2hkMYVFN<0AN=d$+$YJ~UyaX1EVCOEvZ}p{{hVbgQs3sx2EYe6wyV"
    "5Gx@jH!e#f>#SxhQmmt~`!q?e#;ypg4YkfODlzUc$hBoHsV<*0bhLt|(iz&i{wX1tBQ60n6fD#=U9AkON;JbJF)m`IVW?^`b1*HYB&Z`QHm}F0cB={<*Qt^w"
    "jjBktLb0~Ef0+&_l&bW$jxv%er7-TV0W4#(2dWA!=qU8Adal^9TBJoRRkP2t!7N9mMWnzl!m&E63oUo3xG9?`k+Y$)U!3zZT(qMz<}^B}KeK(ZX`WQM_Bg1w"
    "94|sN#Vi>xD5YDY-YmB;;iuIoqBUc(?=+DzKqbkt)iG?drYM-GNhQ!O!mXDy&@KQfc%de-Z7D*vd9Z6RdoW3)XDuu*gs6%m46oLuBroVCm?R9WZ?$5nB{Kf4"
    "8@t50wYdwW%s30Y4zC<KA+|&?fH~K_Oga0#2E7|KF}N_Zxwn=!=CY4Ee!W4q61d<l<}i4+{=GoIEV>uGnzM>GeYoo|(X-02$2C2+Cpg|4iM8@LgdOIl_cn+$"
    "fUgIv)2)oPIJb))C9Eqk=(Rtx^)e%}?=`SCI4}6S@3h1<U$g!-VzBVC;<m4>ezDv={<YV+lr@Z}FrmS(WVvZKKDgAk3cdF<h$k961vm+{!!%hogsdky>9kQg"
    "^|BW?vad2H=CEtAEj9(TYqcJsSF*`C`XnbNb2o7_%_|PA1g%H6bhhy>)tqB8yR^!(Su$p=898k>o-@F^pD@)nEiU&f>$LExnYYFr+_ca=*R~?J&^6Doi>lwW"
    "LAT1fCAbDSI=#d+A($yV$u>f>IyF`+BAmQ9`mN|XA+2Drzb2r(L@;JPmbrhoE-34^vaf?U1*x{KDY~4yQ8)@SRk4vfR6KsIg1AM%4mp%I54}^ZEw?7JjW`;-"
    "7qbL6LabspHMNqrBDbEb8@2B}WUyqmay9m_@}6X~eYx_wBDknFHoZ1AMzp*;Jv9`xq&0G~%(E6bC$)Y$WHZG!@v`GBf~~o)BR0OXZne&wTeF5X%N_<ZjW<;^"
    "C9RLOpRKaCI<{snNv};Z*sxi$Niu{eaya!i;k25&B`za29xZ@26t!=-2eyVCx3$$hF0|9NqBRJxsF{MX#kRgV@wcV7n!S89GbHLehchs=8#Pa~qOlG+xiG6b"
    ">9jmH9xae6Jg^inI5y?94LO}30ks>f7a)i?pf+4IN38|6z^o>>Z??)Q0jgp&B(dzWO)`x%r8uBAKDWcWRjskP6Eu>em^#?0pf%4qu&f@us5%KO_q9f}qql!K"
    "YCMWFz&+6)hCUj-0X49^__*#o!?~@qQ@Y8wq$(*p`>4XQN|&%SFq;M}`7O7#;U$(QH=61&CaiQZNVDA}MiKq14=4k)O)#i1i6zgl(KYEa(Xi^SQ=?$Ae<=v8"
    "ODm_Z8nB8s(zg4s6gCI0Uo_;gg(+AuPc-xpbTF^4w=m;3QLv9Lk*_l^9WI!$7q`zW2C_{izMY{jL$qKtG$E6;i?L)VHMRS&D6I{ya3#DfU@Lp6NGBaItEJB@"
    "p)U$FL?sZc_#huGcCv@BWh?+MB&aDbmbBF{1v1&8`z+<O&#PXx3AQPig02y*1Sb`um@p{0iYPj;94Wgn3ogGc$Rw6A@+>qn(y|vW;xHhnF)lwb^sy``M=c^E"
    "c(6RISvKS{&oKHmyDn@t9IbFQU9<PF=^&vb<tLZ3KBT)W&?gZjh%tP%m#I^(>NHO>p|H2AFEA*uJFCmEBQLEm3nARG6gAANkg-lNYb<-2)~3rB0VvU>Y!Aqw"
    "8nRijXqmyY)|?TvGBr)90W?0b5-`FnWVYNjATpM=!ZHN0ik$~9O0~~1S2ZHB`7vs>Fs%ou)38jkwXy`W;4H+hl{CAtFRXAfcdUD_!8BqtAuok8f3dHuRJ6&k"
    "@vW>a8n=Zl=q8l1F0dOkjW8v!oUQz=BP<WBpR^yaa53^RTO1s)f3PVr)3B5+PqGp-)3Gu&XE0~66|HA6T`~WW*%9ir7_kDW{U@}sW+^r(x+m(iHYOvWt20=x"
    "889m@q%(`K@hZtN46zn86cPNXe=YkhG^F~i-WlGk1S{C2r!P^j{j7R6YqZlcDl)Ssa<%*}ORvVZqA(}7PP36P3@o=M95jHqd$H>;k2RGsNiGYta4bePPc4$U"
    "C#-?8elUxZHM*TKLoJ>rG&CnOaWGIbd#tcH!m;F|Bd;1YVV+kcO{5XEL9_|547TMpVlYiGnV%Ce#Hn8)jx?_?HMqa9Hn7C0VzM?cHW?|jxU#D*SE?tlsjJ8_"
    "S*Z=K+?jM886u&u7%3(%J1kzVswjjq>b60(541z2)wP14A2(;TFDW%KDY32|8LKxc;IFeXq_P?yC^8(S%&vi~o-PGA-7wTKOs*`k04sGeB`hg6qO*@Qlr1W<"
    "n=vpjk+)&7!>-4y9<qfmilAV!T(UGQS*XyjYN&cLIi)<UJfY4m*`&p;znn8M2Pb~5DJncLH@1tkaIy-XJ*GaV8Zc0`XSc_#-mJ2)SF(MrkgX0ZYAh76K{Prw"
    "DYS+s;hz04?lAtSC$7Y-udwDQEixN04=pIP_Am{t>9v~`U9fjCkgvS01E;MvCaedtXe<OV6RD0WW-@iJ7%&nmd?w|t8Kj7x<uSE1d$265AGCKb6|P>gKDQYz"
    "0kN1cpf43HgDtT%xio6KwJv6^k1MvGnz7|Ei!L&*!5((4Ua%XmqO|m^1}yY2IyD=v$FRmPB{V=T4Ya<eCN$77$S1$FvY*?pFQ_y&*RW$9Qn*<$&#G*;HYgr5"
    "X|QxPx-5@3Dld!!VJ(C(-mn6o^)TYKv9PN!Vl1z$4m*M@F0x!Ok2J6-7C3Jx`Ko#`ATW}%aVa=DbvK5zvo<y^mn=&+N;Qx<yfktwN-`Wi(ljZt)-+=vv878j"
    "L^hl=T`WAd%`X-l_NbLMLa2hHQMe5*J*(xlnyCRam$8I45-r~_pDGF~urLWN8m<W<D=?U{q_Ki7H!ljSi8Zx0OR(QO9XgUVv#Z0ii7z`ciYjohU9Pb;!Y~jr"
    "6t$|MCAIA@UNCShel<m{K{aGH_N6#A=`}+$J-NNKgDys|*)q?vRI>9f3$ik}ovQJ)E~uKb0U|-LFeTfpN+@@*B(jLMC$qkw3^waDJg_CI6tEdH+%U8<>8&*}"
    ")h%-@2rI)lNGUEYJgvX71hX|XG&Gy0%qz?^OfU$oFr+rHrm5F4^RfxB4<+6yJubsFEUj{-cQb^rrYoB-z%k&fJgUt!UNms0Rx~}e-7oAbtu)E7!zUj#7qq4<"
    "UNED#H?QEb^R8R2J2A4YK(YNaezKA_G&S6?0I(A^*D*D#);1nEK`Z30Bp4t!-!=F!bf6h8kR@?26)zDi!?F1|STmM2A~zZ}DJTsvi7?tSU^723U#t}}K`3^w"
    "@h+SyQ?z`p3A8V_e4rCFG%+tP#i*IG&8`MC1F;;la4+6EWi1~sKCaHHin8jZkTE>739(eNWHe7VFDAGjYB1$1sxUCQZz-H0`ZC<L{VW`@8@M*AlB@u+KD16S"
    "2_|N^Yp~fYF*8`T2(K+FRH!*9&@Uz>Q?@C%*R&z7iJ?y@L@ME_2d&2;WwAN5hq2uz4=~lPM;Mx~-><f<s4rovEFtf)peTkix-N0BcdhxDaG)YEORe=Ow;>Cu"
    "ysRdycC?qT5wznoNg^&Jk}7X6r8IaeZz}?_9H&#Sb}Uw~S+FLk(V|u?$uM;>Ts9vyVY2Hq8m+uDDYg_es;Boj@i()%ajy|IgtQm5y0Y%FW3eKxSGBaPceAuL"
    "iY-DiMI@xOR<yDoPA|17T(U?lD=_*r9<*z-)1kPuYcGbe!Ki69aHDmbbRvYeJ*?lY&oJt%h%MAKFsVGIS14_=sV@n%iYsfebFwk8)G@xSOQnV)xGR4##xNwU"
    ")H1HKXRSpvgtCk_P_^{7O0F)sI3AucRilzI-nD2U9x~r9Ew0=z@iGCm6R;B?L@(hnPA3dD+p}-4V=?-(Y`<o?8o8mpEjM<(O}kb(^0|;P2|Rf)`8hki@36oy"
    "#k+L8R;}~8WV#ouBDXrZ^1Ttk{Ix~DZ?O}+ojWu&*Rxu%J~b`1Xt5MHNUu1qn6FK?&#?@(y{|<qFg21e<1dZ0D=wF+GPd9>p(;Nsi><^a%_)kZ+A#1d#;+r<"
    "4>B^fJ2QbZcBX`^9y(Jjx33*AFtx(1X0??r>@PDh9XU_3<t`;Kk**XlCA46%61C$pATb87cp?F;w>3DlAGF{lsWgeTsIdw-Dz6~05VH5REwR|N$FH|78a28w"
    "KQPd=yDb?l)wOCYGc2pNNUQxIc_{{}Dls*;$*-}lVKUn>tuyj6Tc?kw`#C}@sjhD@r?nHWv$gIm(l0?VH8~}+MlVgPf2}+)S+l3Jd$l?;d@(Vw*CSjpZ#6o!"
    "d^p-J>9+{Dr?nF}b-f?C2en2y(zGSC5xPA!gfl)ZH8`iVwm5LBEx3mwH#iWZT(5RE5;IP*AvKb-yfx~$dNNkE5Hwvf3#(PCxjC;ZYOI<qNVQk3(Y4zyQ!w!`"
    "E;%}~o-ST6BCjGbm$cNf8@0hQqA*3StrKLlmo)>l@3VQgy)=fk(y;Y6;;$dC4Y7f?NwLGU%CD|1H#M*@?JtY8o-H@E?X@;67AyuXGpsu&5GnJX*D!c4hp*wT"
    "m@@MpJTrDPKdjfQ13D8da<3gR@wEA^xwRNC$1r3uAUT$@oG!zyp{<25{Ie^s@U(L>aWILjfFW@(#5EGN{<GVt&on2sgRw6-gs&Q~2C!JRk+BrD;jfS@K{c~5"
    "hc8;Rmo4C^Gq#~B^ehIlxvc~!+AKw^u`x+4e69$v%&YdPrM3P#ojrT8XRPNtK00MJ7DD_vT|n5p=)6p_6}v1y`n9B{x;$;W89602>^%IsIlM|balNXt*}P{w"
    "Os(*(^|6619xHk*Z7PZ_Nv+1Oe6r~+4YCEWDl;yyiL0!uK(+a>?XjV>R5$J*&#I>`$f^yryrH}z9x7}th7bfT7pZ+Kn5Ag0jU4_fs<Z(p%BT=412j*gE~>hy"
    "hB8qr7cE^dLnw%{U$VigyrecNVKNY}JSgZXf3MUk)1!-|Kp;l2C#E#7MlId57_msFi>jcrS}^r3w4gRCl&#V%2BwWEWu{Foeylq#7${<^#3p>M5Uo8gOr_&2"
    "$+yrfYA+HSOS1Z-NT`yqKd(-s%_MTMjW6J&nWeKT{v>iNdan?yr891@#Vk3n_cXFBPOY=9H?%r1E3faW#<ak)(;L^W|1ong;2hs9o-q$8ah>5UiZx%Eg)EY@"
    "O0-QaXf;cw!7>-Ng(O<H!!I2)E3M0}HLQ)Lp{r3SWFc%Yq$s?tmn34VrZmnd^(QVJimbe@b}ZYg)2`I4>#kO*_pNlIj4RNqzOh=KpC+`iQYCe)04TdHSE%l="
    ";<BbK!Y5QOwWnjVkg#pA+_4t3^fN`VYOqi(4XL~^V=dOO^|T`;m?zFH2eh9k39Dl*{w;Kvt}hd(&7^O!xuX;<^eeX_YB1n1z^*&0Mx)WI->`5jf;7D~!?SU$"
    "F|NEXY%=yLu_?$gr!*}xHm^&se<&$3-YE31mo8^5jxCZfvkFx(kf}7POtqyd@i3||Cap!Z9j_p)xw5Y^uOcTcn6LaSxvjFXqbpG`;462eB`dM6XsDmFN-deM"
    "c(=@{C@&<bD6G*jC9D{*#Vt{(kDpnZ4J>l77^*HK_bFg2Ew&ml+_e-d^QNXTWTH;5UoV}kM=1v=0I`COv#jc<QX(O=z^YIx3NT)z;4r?S-mE+(;j<mFAg>82"
    "#<fVWO)nucelQO#AFZUbt1N;pksyyTyrAnZ<gCE0ATxF@m$3J*Kd=p|sw4?2zBCl6u&mB7n6Y}X$f-T9DyImreyYl=pQj=w;;!5+v#-`I;xLA#2&IIy8Yl!H"
    "_b{C%s4x^JGqCwI-LX3}Dyb<kvoFgkVJ;IbQm|^O7oMIYDKjaNRH;)i%(Ee>2OXHOzMnZPDyI#ir>i_HTrdc;TAXU9j;&^^iXlBK9H~7f_$@9l-K{yTqcBs9"
    "WUU)0^d#ypo-v-SW3vLbCNZ`xUoh=6)Tjcm_9Eafh%*{4Z>ygx#4R^39Wv&zS+1C~0wMq~y0J$tPbbzVAgvE2hb`<UTrUTtJ*bnWG%^z<8?yc}WiO4XjVVR2"
    "L$tFn^(=m*%rp+Ia4$}+s4mqp7qGyr>n$cQcCRoi0x!I)cs0?nuP{e4ps$ON!!fm}L9=|aRy4aDT(nuQm$H1Uda86RaH{dK)TfNE&^4*CzA$yP!7Cg!b+z9p"
    "qcG$z*d?j5(Wtep@h&<odnmc7&M&~S3@^_vU9#&ivMVJi04x8ijIZ4=v$1WlNUw!4`>w*Ie=i8Fu(0|r%&^X@(kCabC@#++n5dyFDXEXFwKG()tfnwE6&K#8"
    "0JPPy!>*quHm2CL*|GB^&9tbko3)HDw5?DtO0Y^Mi#drdm9qY^QM9eF^0)3X3osZUxvz<_J}-x{?k)GPOPSfNo-jeEHnHC{?5r>&8zep|Y!`GbMj#|EkFUY4"
    "qO?XXITxBL53@}$Eh84RO&uMv`Y(X7gtRKGK(pPjZl@))o-Z7<MW(MU^E9|JfU1ER5-o1FpRw+p<)F>7DyB%WP_HGe)UJ;y)}M|rhbJ{Dv#qBmN-kHmb}1vJ"
    "=A>95D=PpkO)!)(V=7E9x~CtE)wZ0b#H<x7WhCLSPpTraFrKEX5UPhXqcvl)t~qh42`p%<t*GHFKrdUdr7iF<9w;C%G$5z5i7$34)U5ESg{nF&s;q-C-LMZP"
    "kR9!?fU&)`hAs6j)T|saKrG6wrLTxA#H`OH`Yf6<6E6EO6|)Ag?=^U^aWM)oiL}8eHYQ*&O(kWr2r0#|V6xe&a5PY|CpE(~Nv(FU6)ns#x-F|TEij5ODzX5t"
    "MK$3vB&u(&d9mBC7NO-hO0IFNk}U!(jIT7Y0y5F4kg-#;in1&+4zFaXW-|1))U}<go~$sih9t?WF(?bMji>IYD<Gt>>n(0BORk!-60k2W39T?NDJ>GP=BM+l"
    "b~Tx@V6P=Kw6NzkdA8^<@-*Wtv#o0}{;%#S$Fy3s_^$`3NvzQ<Gp}c%P%n}zS0I6_)hzWW<glHrN+TyTZ!EZ|k|}H?5-O9iWGj3%8nlTkb0fGcFd(<9nKbn("
    "6|yuh@-8<t`XB8vT(BOq@hlsyv@P>8j4}`^EHQa5>Mw0D%CILM0JXxlFtY?OU9_08!YCZImZ%@C<1IcaW1x~R&oLvd)~XUW@2Nj55~5Nucp|AZX0Jyu(6HUG"
    "+aV>RMlejK9<Y<5JTT9x^e*izps`o35iM6P1|rWb$1Ja?aW5;X{~Z=BVJ(p_!>}nPUakx-8X99MB`rrJGAQ0GiY|7jn<;)U_8t<apdU1&Ua$_S(=7=ocO~Pi"
    "geg3*wk6CmuPGWZN3ke0FEs|HJQR*DACMF&sVbB#Q8h;}F0_-SJG0X?vM{7L_cMQ@jx3|Dq?$Ff1uNVtFsfIxKBy`n$0C*>NGgk{GpgvM7^00R)U?H`GO<=F"
    "0jw-8n=J-4*{|X(EGp=-AT7eN*EI<w#x2t*`Y>#tQmh^_`mrvnHZjSyTDASPJ1<hIA}#f>xUVs*BdGYS3#{)e?5|B6wkQTE45@=E(W?+KD6-}(TrPSwY@9`<"
    "ZY`QDvz~mlv@M1(ur0kbak5x3I;SfzC@fE@EU@}3wyXyuP%alL&Zh%4;xNpw+bjc^z$`SYz%8e&LME#!GB8Fd<*s<G<gOE=TrD;uo-7Zd;Vl8NF0&M<J}`GM"
    "%&Em04k(8nrz9&bK&>7iO{pX`fG<9(j3A{jA1=Z#l`85esjUSViz~ygr71%ms;@~ZMWfs#2dn|4bfRJ{+O1nFsw?%X87ktfo+-j70W88VaV@c@nk}d?XR&jx"
    "!z~Li?jwmZ9W-mOgDZkHnlTM5_bUIWT%}N@kEUp{hp>AxGO9_gt}vvqytB0+%PlV@+o%Y$(Xia8YpD@104Q6sJE{mP|24WTWi7-Nu&h-pSub0zvN3%)ajxnl"
    "<14S7mMf>GEwH^c5j2`C8L%d^W-<b_!?nGwIx(TQS*2~Sc`q)mShOTGJhhZGs51(t12LvHCbxpH6to+!)hJ=7gRpO}sIVEYQ!gGWjj)TXVzfZ79W2eHAREZ7"
    "hO%!i>MnJ#EUca+U9&AM{IP7Tg0}Uo6R`8K_b$@3lC=P{jxu<vCNRb_nXXQ?mb2-u471WNYOd_Any&4vSuEhIHmypky{B2Qv#qML^(gbK0I*H3@-T)gRhKlh"
    "AuR!}h@alIqNPZyQ?5WWJgq=0L9a3`G95G?zNk+zGqN)z-mF0~#hPlX5V72{rzrU)N3GtfQYt_sFCg_AfGUA5<)Tq2o-i6R&@RcQ-7M6vY&1ou5v)_O@+n;_"
    "=eC%v$Et-V%dllIOD9|{LM0BfVKc|Co3G#~tDcyw?X3l{IGqWxrLZTm2C`<c$`i$)4=_cnDll}cOsR*kc&K$H8?1vYsj2rEA+PhOpevjz;IqChrY(Urg{;>s"
    "!>ybuJtoDfYpo2d3^X#dO)zb-r>w=S=`OV+|El>eu`ZOc3MlZdj;Kc|Col%3^e$JT=Bsrt_#pip9W5s*aV*%WL#98ZpDhqC9jVQ%E3QtfM5r08bg9;$fuJ)d"
    "fG=e+WH8vU>K_WQ{I@``=CntrbT)S@Q>;ZTw=PIBKPqFBeKUeG4KT<yT(ze!ma3Ab@2k5m;xd<~_pn|rV67~%VJro+=AU*gXt1s-UMwasvNS^^RIrONcrNv;"
    "^fhLy2AspRW-f-XbTeKw4yiA$^t5m?nKMNl1uoaIys4x#dKm1nKeBMEnKEK79;Y9%O0fhil&5bVf+bv?4zP?Zjx50@-L5;Jx|Odlbg1klTQA9|Dx|-jP_B6>"
    "B{&teDz_D|Ah9#M6+5uIs4+!0EG=}lf-q0H*eI$olf1&UE-~mby)oIfp)>2W9kib~m?Y&kZ#0oQ7dwG9<~GeZ&9qlG>9wS_X)RZ^>9BaN3@j0_h`h1AqcfvB"
    "iZ^X8Z@1d5!Js`jaw#=2ur)Td2)F?zkvkzrRkho-#yD#|I5-nHU%M+c#k!3+;-pZ%=r_VFr#gGR{5W^O0=n+G!?nP>c)$0stGoO(nmd#?p*KS}PCCUeq`x{j"
    "JUVJTYd5np%C-Nq2{i|{5;YRMIk`ePzd4dcZo1mJFgq@(FFxQvu(|ZEGr4Rx2`wzVA323OxUSf^q%(E7)4l||>byxfj4Q*AVmxZU(lm~?fvM{<pE_we1--sF"
    "k2f+YhquQxC7gb=W34VS2sn%;XSZ#n$UAODV70xqL^%^ZcsP$Ykh`b2BD$<NGb|at9XW0)D?7Zs!#Iq<&AHIIVYsxp?Y^cp{kqvSGCK`8%C8(ZBRViHtiSCz"
    "GCF-cl{f#hN;U$xTR46(pf^=H$+!VIH#v4ein=MfSUW4K=RNH}6uE>j;<=YM6fDfUIy!bb$*euN5Hkt6%)W`bkT<tEIWU*BPC7@w8Z&sZP8s(mqdJp1dA!It"
    "^fq0=2tWO|Su$9>lDNpPOEp}t%Bkfx8#VaB)IHO*54=dbZn?<2?mt$%0X)UKo3Kbcm_MXAp1*=buq`>Tf32uCiMY~3UP1P=Btcj_Yr7=C7dd3Fd%96EX+TQC"
    "VmhuoD>mjTMl=Jp<hGVAYc(D@jJP5>syWI<7Q2DDVmr{RBtGpx(zt9h0J@krD==QXJ~&@GL$oHi5i|R^h`+SDs<`_%2_B9&bvp{bqconlqAt0ygF4ANDZRot"
    "AvcmL<+cQ|l`Kd&(<#`x$u{jL__v-T<U3zP9kfrjUpYTLTR1B?`@7A#h`FCQ-nbvW0ys<~j5->=N;!_eQ@PH$+&M|RE5DYs61u-MTRR##zBK-|6goUD9Kd!t"
    "6gqD_Y&WSeZnk~6#IW(W>NW|v61jdj>pA{Md%IG(VLSG$+dcb0J-OpGLAgmcgS1b)I63M%jjc_%zcO>U1HT!%_B|mv9w>0L8#*<=o;01f*{yT4#yVX(ZM?rY"
    "p*K@5hPG%h_AfCw%d$GSgf<8+e7HTP%{%Ty60z;I$2fF7Bsgz3*t^LjtGazSRw(kl`#6p!Ejzotjya~l`neRkrZa214Zlz_D7%g{UOVwQBDOWTAUcLCoWD6a"
    "DYDkLb+o0gM6v6h(X|<_XS{K<?>r&3m?J~7K{+Bm3ZM}zjiTeYem(oKi8@s<^r&<{`@8M3yQvB-cDuekwLf<~P^O!<FgzoyPPc?S=e3VF^0`B=Qa3mz3_bHQ"
    "fUppx&Z>8(R3|sE$S;;8XRv&%;;up~Kq!}}9JLgw%qT&nk135ajx0Va9xy#F)hU@WUAIK7bgZZ*wyktF4k#+At|=|Et){*te=t=s1Fb711~Ce$QKa~>C>*%2"
    "hOI&|NG)(4S1T1U959`=y{%R*@+d~6#VIT-_O1mfJ+WUb!Ys(KajJE!tFefz6Qs43$0@k7rYUzZ_Z)<<g`_vCq?Jc3r7Rz;G_08_X{~G}oHBl`BdUokfwILY"
    "v8mlCQz(`&P9^y+i=ryEIIIV-i>$V+xu?Lah_BbJk*ZEJAFBDWEujvhO0i}h)U*e$NUnjUlC3c(9jM;48KnU)r7Fy+ldw&$bSssws4p}nHm&TXg|N`0_Nzy%"
    "kEeT`2&ZSIBC4sWQk=~q6|0Y|@T{yLda9uzKr33V4Hu^|AgD4ZPAk+R3NVWyiKQ+v_cPujm8FO$6RBe?k1QK7MX<#!tFyKr78a-+;;>$<#H$IbgsqgK%_x;9"
    "L#S9S7@+^GeyQcH>L|)7MxLH6ShR{BZmuM(1}?T5o~bY*Or}hnMyVsI_^?(VSuyRdMx4H;ou_go{j6TCN2+F|zo;mz9Vx*qRj%qUz$>XE60yOno~Z{W-LLc_"
    "0Ivur8myfx5v8c5-K|rk5UeCBajSqSJS5eceJCldks#(Y(WeuvW-h2G=P=YG#xAQcIyFKnAhE(I`Y9hXAuysUGO7V7g|hvr1}y#=NGjzXFRvV^@2^3Wh9`Bb"
    "AFB?bMw}3>UMMiH)E%)fmMb2tL8*`^#V9MDo-Q4tA1C>*n;k1093>>Eb0}h|@Fobd&9MEbLnwx>WT+0U$0V$zrz%{n@TO2PucyHf2BbNtXs%=|<fyf+mMYSy"
    "f~W1TY%2IBKd_*ySf3~ux~L%_B&#T-&X89q2Bk}(Y@3^#eW;nO;-|H&%q2XqM>4iBy{rSGXR8`3&m4HIge*!cA1vRkC9mKvGOR%>aVg`h+p-iT_^E@ZFd>H("
    "86<wLrm)tde=S0w5ib|B(XnzcT`=n?3bMB-p`+!l0y0`9i?T{9G^S!D;U4|7XD+-mp089Y4Y3$78K$)=c&vmktFM-*z9z$(v@Ia6o3t+zX{_fVOek!tGOMmJ"
    "TAk^rWG3<~XDLajUoX6<DlxDm{;};L5F@T9XsRYE3>^BI-6c`3$C&9UYAF{gg{FP8pePC;<0s-HEE+tlQLZf{$|^50JTSAcuPsTi5-h7MeXb@hw5dO>FCUww"
    "9WI-(9j$w*{V2vO1))o^$f(pJVl0m&0I^ae_o+RzFtK;5X{NTRCM|#}o3t@7qp-y&Pb_FDz_j7AC81|9+_Uns5-e3H5w1@z{ivg;#I5k9tSPLnVyM0_t*kB`"
    ">nqu*qOXQ5jV!h&!LC=c7b%CUQ7Sf=ldv+ZH!a_=@+p;~eX%|)1*>zQb}S396R6W87^h<<&8X9`Y%qJVcChWS|E-xN53_})XDu_dV<-zFsWa*-vZY)wpQl1A"
    "*{cwtpR22(X(?c_2dyQnjWpjSp{^+)Hm;Ga6DfYNj-$RS2DJ0CXRq+7*)R^S2(73SPbMHM>nT96JufA#>#!ZT^Q;lDyCtq2ZZ149{;~!jkrX>Eu_(PPu(2#I"
    "ezE14)i6jbzAtt%S1}+ly(4re`Y@s`pRhKr_AH{OX{eqeRjS}BSgmXuq_Kb~ldj-1T&xAH11*xK!>vcOD6PC7NhWix0x4c3H7fNm$RpOM*tF@Xd9I%^k0*t!"
    "79hy3BCc<(|E$n0`LR+k5v}4VmZ?i9BddoY94<~VM64(<Wu}s^h^!j0s<1PwJf8U{%&C|v2q{3OD5y{~@v%*^xv#yk!6W`J4=|N2>n)(7+pkBl$*KmhxslN&"
    "N-QHB*ewF3ldy^~EF?cI+OR;akTbolnXjiTL9#`uTBYGII4y^$mK~ld=rDDx05a(@(5)+}1hEb=ueDS*Q?y1j%%~PEx3vl*9I${jd9re>RIuo=Kql#eUov^E"
    "Je-)D_OCLn(JqNGrzZ0&<gBKhUnZU_D76crCaqkl&?*Ttsg}E^60LQv$*Tr63$W9w$R(B~@i3^YSuWeJktZawSFBnw<+V_%dNATA=`bNJ=P6k(1g5tyMV>1$"
    "p{!)8GqIAZF)c(b2`@%1YBC@tz9$?mk+DUwr6@0~bgy?XxUY~ci?AOo2Q$ti<t=frDyiP1|FHTg0w<<4#HEul46YBdE-EG<Brr3!NHD}Ktub~j4k<k;wWepT"
    "Q?bOM_Ad4?3@nKv{;5*49WCfBuP7g~)+!yP7PPA)^{}9}-YA{0A1cu($f;4FPq7OzpsT_evb0$wi7ZH`Qnu2r1uoh$uPM&6psZXkpQn1LIy4@YET8nMezoYZ"
    "vZ)%ddn$OXq#}bcs3Tmj?jVh@@hlUoEvU*VYOwDr0;^UbYAY@-U7aMZU@?H3YNYM6*R2t!Nu2zzNw8_MHYsScGp>Q4`?M4=U@#0UuP_;}B{jLMZYk)phcQVb"
    "(H$WrAT05u@vS+r+nE|Ad8iezVJ8Q$3bH4zY_T66cC92WERp-ErmgTNQ!Lgm?XTslyq-=ltFY=YIW&u+z&22(N3!cE$}2>#IXIEB93}&tL@-3KxTygsEv+`D"
    "?<^TCDk8>{yC%XZyDLR3ajAf=l`4&`(Wr`~)h+Zdtsrl+;iMk3kSg;etufiGrYz4ZVX*}u0<hdEVx|Ew!L8Gz@S*rEsHUDPW1Dy^<gvh}k0@TTK`fFk$gnk?"
    "*DSQK=%`&TzMvVT%&=`KLNSRWnyGFoGP1%eZ!#^VVkTm+a;My=cQ9bGYAk!AuB9$8jxepEJhDWsXRyJl3#criiY-X3s-$nK(kzlQFR8$#xiE9A)u>yo+%wuM"
    "=re_<Q83V{cbs-56DfHx8L^<NKP?I=<FaEL8ZarbhM{$zEwL3a>!WzIvoq*4;i*71j;+P8sx1$)9V^SUn4UT-F0Blx_N-?ut*GU#IItKhfUplMg|uWQ5hztG"
    "rXNL^Os7PtZ!Lu>Tdi%SKq(%ygDqI9L#sC|W2}j(y^^di1Eh?t7$?T1HLSg;Yb&=f3m|u}rzYPio~|0OC>#tgZmGi^lOL9?ST5bJDy(lIF0V5tWvn@{*{Nu#"
    ")G_WUvMHITva1EHy(ywA7%Q$UhqJV<4X6yFOf1ErrLT~+p`f0u0;gT9r6RGl2eJGqEFbNm&aWh@mag!#mb6c)c&eMN@-SsC&ZvZ{i?Z9GJ2bT=oGp7N!YnAG"
    "`l!RQ@uOTVN1_F+Or{H@h^{Iu&nrr=mbSAmEHR9-7b`+Bc(ZJ*WUYg(SE5R^BO+?9Ca@lnFtMpBr=pWEyRRm(!77KY<fuU|4Ih80;;nkBb+Cr7*03I~?xa>O"
    "y|);w51THU!m$OcZm>D1QY#jxysX`%RH#5IZLqPj{jbn0Oe-=mWUO>BQ7sR#Hmo`>i7O$WS+bF#@TPn-pDh2eZ>+ena<NV=H!2^mKd`x|cCZL0d?<+<kFKt>"
    "ZK!#qJ1e@Z%P@d0L9KPI+N9(wWVT=}%c%}4#Gv_`xu>J9E~){s=_|{xTeym`46Bndp{>dk`!m9+)*mD+fU8Qfa3s|zkukoltg;}We5!Y$j<k`hhN-i!(ja!7"
    "6EJ$Ne;&w>sjDe4A|vmzIVk|8(x-#3AF*nxm@Fr-aIAzb)u@0b&@lJ1?42zwcrX;Ba<2m^)Rh#b4mEl+0kzOBmakhc;I1RD11HC!SF8A`p)Luj<0=X%;IA1j"
    "n=!8(>akm}w5v`mhOJXGg|mt<n<4xw)-FXPPO@*OzAKHa1|w1|oUWQF&N3jer?Pgf_pEy@|EkR^voQxVN-k6@w6m_F(Xituvlb(;?W&Ndek+$KDKVv}X)eMp"
    "WGIiKmM}A}mazh^2rG=PAF_}rq9y30QYpqN9i|~Epee?t+Ngi4`Kp{Ib}S~QLm&+|>M(_?TCM>q%qOL_hA^u#yDwn0h_Bu*#4M#LR<A6g{<7mNq$OCc;IzrI"
    "A*^w%tgJz+bgv(<tS~FIWH4VcJ*^k9PAG4(;Vd{TEwW-W5DHAP53r*$Qmp?GO|Yc2Ni(LeOraUDxiPmax33zn84*CRGpSW5Z7lt+UbJqWbT9%Sg)Mg^Ww2GK"
    "7pfpKi76*E$QP2S4=Q4tekm!XOsVOxAF{TsYb>`ZeX6rBCLv5R@2dqb<t33cMlfJBnldM`L8{3rkSqo%AhN42%CO6+psdI*G%?UEtg%rkDXf01IV&PEFR*$s"
    "+XyA6tferpOfYvWvaa~4zY994Z7!lEpPj@gAFw5s#U>3b7c0OlW2$~FYo}l;uPDMOr>>?V&Y;&R4Xkhrgezqxmm!6$>Mf@+F(<dQjV#9{m@ddOcPR9zwJb|3"
    "z^LgQ!6&;Vd#Io=qbuDdptCx#8!}!a7OPY)maNYz$EJC(nFhhBjvL&vPq6W>IjzF47^`R|$RSHH@2=D!gsp_CcPmAfBr6TFJS*EV_pZ4gpSY5)NiYeo{3<-M"
    "Xs(H;nJ_^xK`mP|uC0nAUM<wA-Z4h5J+cX~6*C;6ucU&r*{fA75vkX(gflX+Uazn&N-^avw5(Pvu&?>I$*_Pee=N%{PA{deW;8gkhN$kSHmMCJxg{?#J|Yvc"
    "MW6VAGNWIx3@|A#n5!JB1s`~@PB6kF`4>Ybc(M8$DJKdjaV;Ay8KcZDG^si)SS%?nldxPa{~fI>MI?_Z^(c;{AfyYX{HSv<DJi<6^e(9=T`!L`=qe?lz%2A3"
    "?y&MK12Cqf51BA9v@Xsr6(Xv$rL3VV<E(ZqDz3^Pov0x$EUe?Ov#Z=CNvwmRe=w9RF|gPoF)uf-6|WhwLaYO@WGXF$2CU^VrK5EnY%rUsp(>N0qOUO}X)Xm4"
    "imZ;R=qh3_46~;!1Fj&kIWbVIYAf9&Ei1*N7PS5`7_nfo+%0P~VJO8gw6cS)`!M9R&oXSPh%gDVTPUS6aV`O|9IToyv#v*`?<sSibT8_t@h@K>5+k)O`=^Ym"
    "=%2l>sILX5?k<I~!>biCTr0~g<g%-;lPj#PjG{cRQzhFjz$+K8gsoS#2e(5q@ucyy=cec<o+zlNNGjj6f2y0KMlcqz`YnU86|u3b$0cPdZLg`Bv@hW*o}MSE"
    "P^%@ZS}IVjHY!aoYpruDuPpv7My7EuA+a5nt+hU=;HyF}!7iCCo-2T;a;$JI*P|mX^DNA(K`hiGE;73;k*sViwkVb^nW6o$AgS-LYb+|J5UFP>`=nZ`WE(jm"
    "=dQjcC?W_JzAUP)%Ns^6qbgA-(x^}>_pBfuuB-#5I4R&U<0(Wbe5m^<ceGHM1tmwRX{bM{J}opYC9#OGZLOfA4lyaJZ!F5KUo4@fNuedC-LH@*cBTQOdMs9|"
    "J((%1O{oE}ZYeV^`mw&IyP!n2aWEtz45o1@jj`>VW{#*J$SNK#ydW(rZm4^ioSI@F^s(Hit){-NwI&uV9Hta0MyO~g<*{9<z9r$T|0jW}Q!2_X<|quLf*lwd"
    "(;f4+0;wacO(tQQimSY#0J8}jfi9emr7>Ha`lP~>b0iBfLMRTe+pHHcE-fB0fu!m!N2f@%OsXNP>nH^%y|mw|jW2<%=BSUad#;YMTPxxxRkfKbaWh1y(;((8"
    "9whj(OtDb3UoaK2BD2G<@+(BGr?iqP2CU1lOd?pOJ+CA$B`kg|Y?*c&Q>o9a%%W)=w=h7j=b%-wGc1gphO;}c{wYzmhbe=xd$Js%fiX=hO`nx4DlSMb?XPh#"
    "Nu>^@O)U_y!K|vOMJP+K1T0Rj12OcjAuw^Sp(k-L(<_X%)GueUCa~-<Hl2m6$FxNz4l>p$XEj`_vNFvr53@fc&M$7DY%s*Jldy@b)-(qmvZ=o-i7apt;H)38"
    "d>gqe8>l6wQ=UAqWV0QxE-@?{tuehc=B#!mCnz?kP%qT6U!*rM8ZK8cGO&2BgRg%ns3tEihbi|kIj}1z0x&BrO|JMaL8z51m>uXZlp|{x?XeQ7*RjE|do745"
    "tFD7PptEu=g)FPKS}_bY={13{#<?9esy$3N+cZl!r#DTkfH-M2Q7rMZfUp*=QaK^KC$?-SsWw0?ceuN@T0K@7RVN5LMm1wARlGYTxHLwrh%-4c^SV8$q&8nL"
    "oVYzUVz`4cMz>eACAC?+8n~FQaxus)5jUK@aII3h-ZRHEb}*l`pE_r)?=@aH3o@Fw)VCYD+%`}&hd6z@l{dgNX0+irJ1>H^dNz}^n<S;Rc{HdsO+67b(y|sd"
    "gS1RK$+y-rn74E<Hnu~hVzA`6{4}k)doh?P^tpAk3^wI47dK?OhB^2&sxkgCpSt5O#J0=1gEg}$5h!3JPc_XiF1iRc;V`|lfIN>jVL5U(T`&MQk(?qk&^SFa"
    "jkwS?BDfbcS+-cR*tAr<54fGU%rYb`JvZsS(ydy$Tr?Lo<}JOnmO4+ZIyF@|#4?|^pt!WQoi=tccQ<Cb-Zy|cdbPkf@h{^tzBXO6_o6K>$TUigF+J)t;<F(&"
    "J+<CB!M8m#(Y8r3Q!d&hnz1@JSvA$V$1?JyIl6qboi!XXd^S3|O*w=#f-z$=hq`gB=B-{k_cs11HKZOa8#VGXU%EdvIVl>nMLdEvcsW$KKrsn6v!_in8#zxj"
    "H@X}&|E!%er8Ue!46T4Y&$Zz=%rnlmysBZe^Dxr1v^n~&Au!@NUNBNOr?MQq3^zBjUNeBWlq7Ah<S+lM7%U*NnKmD)7p07)RWw;UWh#lanl{p~$iPgr-#J4Y"
    ">$C_u^S3E5vbW$a$tp1@%&?Fw{4@Q!UosdW<hi)AYc-=Vt~O@6IXRXzd@(aJbh_iS5wHn6+cv(ly(;IUK{fd$SGveF-6(ObZ9K3vTsaLq>M;1V#-X(`&N-np"
    "X1J?0M!3W=q_%Uk@h?`q4Y)6{crx@X_cqSG^{XYi+cYdS(k~dbPC8GlG&K!4c{5_TGc-uK_cmrByf-nr-#1b^@Ux{jFer&K!!}W~$fOaqkTjE>EIsx#CbCpD"
    "WVJUsMYu^Yh_=fyPB@RGr?8ngdo=I56*IA|Cb~Vex;0TT1UF2&!8w04hB93;aJs0ec`%7P4K_Hi?<2J*IW+<=fVwy}@2@qfYdlgkfH^`ivoOTAKC5>!<~Wly"
    "X1KRC`nTjX?6o|!Oe$NvD7XW!Q#4;J`8I*Q+pt%<^E8$<*Dz<akUCSWsWommmNG85lQmqr^ES%63pf?J?Kea=rL_AvC8Z}c8aIuxWuU|=s5I)cNj+dRqOw>u"
    ")jZ_4Ha`BkU_Dm3CAO+Ei$2b%g}5#}6uNFc>pQkSTDrZt)wdQuPbJm38M|L3NIh{lNw;mUZL|9(E4iUOWxOc2V>~LpEV#O*QNE3{AGxluy0#y*<gW<1BE1E_"
    "cd@V*Pc$Ad5~~@pkTA2d#43HV+^evx0kB0a<Fxs#<*|;iRjjwLY@Wm}-zC4Yp{lgAE-V`~MzU%&jI=v2gRrWwI-fT$OtJZ~R<PAEcCL0U-6_MXel0VyRIyGl"
    "JghdV7qS2|0W6s?WGZU0^Qk#4Q7?kAPp^`&FD>S*7B6_AJtP^WVKCS&i=K!ueX*;y-k#Vja3UKnRI?>1TrN;Gl&+OAm#Zf$@-E7$K`l=%d$r4~2^>1Gf2`xO"
    "3aw?XShNthiZC9jy&@T^!?WnE;IV-(`KU~<fFO{u9w5Om&Z$_c?y<ow>#%jPm8&?iNi8R^XRuQ?Ri(hHb+4kTVx@O5hcdS#7qFVO>Y11|cC}frV6P&u6)_GZ"
    "VyZ+T@+6ii*d&p$V6$B#r7)AX*e%wUBPf0^+#;qe5+y^kaV#mVr=~C>fw0>y<SQSgRG=*_ois<T@g=mYG_?DfJ*?0#j<5f-DKY;vAtom*bSc9qX`&@3+OEne"
    ")-7YE^)Zwrg0ht`BBzQl1F`+AC$WnyQZPs@v8!~hin3F+NGve1*{=*Qr820tc_eZ%GqifFPOn)wS1~j%^{#KPV71a9;3qJwq_ry~N3^sl7^l!7kgSX}YM}<Q"
    "_q4sK=%1poVXvhts;*11-X<Kd3NA4*1*rzKEUDBh$g<k9Rwz}jgtHZ_ZnR*v?yXIoXs<Q4aV{4ti>jz48>^+MBB;Ex_@)0Tu&y96thK|e1~K5XU9MfNQ?kXZ"
    "kR@?1qA)=vwIB*AS0Pt3>ZnmJahv6uYbgsSKQA$^)|`bgTdO-Hl${JF8YF!!u&z}r4yQk<J+ZQ^_9)e$urkRjhm?}4i7fIm<SDf!b}$pKaUg*rohyJRk}RMn"
    "%A_E%gRzaZ?ypU(l&}V_`z&^_*R6Z7s<2QY8lupnK&;ZJ_A13BiX$?q_bZF2K&UCKL#+=TT(*ED=QahKN-A@;6|l;#nI9CNnIb*19x_n0ldR9I$S+1NG9f7}"
    "{4h+QPPQquzOd;vqAbRvEG-eVX06#Fp)SreJgm$xA16++7Boz*aIJZ%pROP=a4xhn2&n-nTr^6nffl+j9xq$6P@qPfS+z_u0W^Fx0WYkxJ+tpEIyf$@B&!;b"
    "t*x1-&ZX{<`7HA;;VuQFqbIj4q$uPrPALeg0;$9(hba{&Z70*Fkem*zo-39l?jO~!p(yySPB5UZDzREDSs<jX6r$Lu11$fiv8uYRWG#fQQII#RiLrd0+bnvm"
    "o-jU_*)Slfd#*CJ$)T4s7BLbqRH$$<BrqzqyDDR^(3B%Db}-GY8?2Ne7c{N1g0QHtfG#tt=&cARv8>`J*CNR=Vkqsf{V)uqou#=g2(vq-e6OG@%%q$hkS?E`"
    "Y^=bnAu;eVFRkDxEvoyfdLTzGfGEkR4Y1^|TeAVM*eYT%>@tj&-!IiG$Sf}?XCc@hA}qeL6tk~1=`R*B2)5;>hoJp3L$Ot~>$re8Rw!LBXtbK2SGQTLJ+;gs"
    "T`WklsI5dK|E|q0)i3+3IjUT^S1QV}P%WP>uePQxK&=P1Su~I*mo99v3N_!a)T&b{EhJE@-mS!?`mpshNURAfbfiQt7^*0%CaYdFp|6xJ)-kh?XRjft5G;@<"
    "X|jAY(W@D*yss*<d8HII3@ih)#4}~IqpV=GK`dl1|Dc?*Ewf#v)3jqT3pg<;e6BsO9j>0TUMCAJGqH6nkR&gnAQSv1(X$OTmL2w}X0wN`5U7-`^|I=!T%yk?"
    "__1X$cP%<F=B`F83oo6l1g%Y-^)Y-jcd3Fgz?<r>kh5a4WUQYoBO}-_>aTyP3#w+YLM~aa_pzTc4>b3y(WA(*BBl;7rLU_j%rpG4iZl)}Xe=JAax^k1b}%`t"
    "fvG_;g0%=OMxgL9hqU3QPBVNq5i7wlEU)si_@WmslC3ScHLCuuxU6t9r!1VXm?xAW@2p!UowOaQ?>5vR9<rUX{V_SS<FvD`POVZf-m+G#dMBAI%Q4|7|0YQd"
    "GptaxIH4W0Fek$$Y#d>kBrxBu%`mhu(xo7*YA8t~9IR$2LN5KO;~?Fqey!84ha(*@2(B+IM>1Ur{xu@4<*&i6#vwbazbnZe6SOfbP%?-#>N5c})3#$4LZP{&"
    "bg!2%n=K-!#4!7<L$WzEF|d5Bu^fyv7qWk=F|zP5=P;AAe58Xay0h6Vz_Ot*8Zv`0n5t{AMzVsh5uke~im<CGXEboEy)g-^B(O{_sj^+I_?UR9Vy!qZb*?!m"
    "39F|s3ojlpQKe}z`6(u}udfBPSgf_L)FSsTfT;{7II^OxsxAO294HAga;?T97OWOB9jFem&?tp7t}7%mBDCqX1u)bx60;N~gRulJhBXx`6D{kboHH$~w4{nH"
    "NG{y0$S|T8p0Q~%a~~Kl%riT%sw>N-2(TQj?kmGC?=jjhq%23SaxNGz4lzlw53qtR)h`e>BeXdk@-87Q<+IN><S%cS#wx?AYc%pT|E(OV_n=NL{Iv`vhOmbm"
    "8Z8Mj-nG52->A*5n=BJ8Zz%LMx~ktYvZ@5Gma#puIix?cO(pKERjHsXrm&i{m9g)(@}fq$k}Lc${V6w|nI|QvBB*mQUNQcoskT|IQ#HV`ytMAHO0_a9CNOfZ"
    "c&!a5+paMwOBs3`pe>EH${!H2gR{f2RxL{}S~5T}S)@j!4lL~zF{;+4K&}(8ldxPWJSq-1$th<so3`I4NG5l(?X80y-?Q8>#j8~)b1&DLoUFd7wKA5VOtnU-"
    "KbR*Xqc0FKaH#_{(J$w;E2V-khb*YDS}eA#qo#y2h^$qwb2P`WFtLLrN~iUz!Y6d71g#;hvMh_OR<sl?7BR)H53>cANwa#fSPY0O3$4g0b1`DA2QWsY9IVzZ"
    "u&TB!(6Ci2y(@GwNHE^6^0E7|uPkgam7n6QGPL8X<1#WWt)=59;<6pF3^98)?JSrmD=53AuqrsTKQ+EG4=?+(a-ecBVW!(G9<4JpK^#*rzAySF{HIr}(l0J8"
    "<)+)Srn8?VQ>vx4%Q2m>C?v5gpsWNV4=qTlD5@!{G%p{t*r8P}@3EV*rX<9*oUEdyS*R>A!XG0o4l|lDa~8m`m8=aa0k>8#8?mi2My`i4H?O9xi5*m?F{~mW"
    "Z5<>e`l}Qyps!r9O)wTGwJVr2dmb$+F)ZmX$)+hVP8#8^%&nFufUlXXt+LpxP9}3Mi=~Y-yOHjxj)rb0m8eEEDkillSF_HrCLS0uM>K*nF)?fx+oyc44Xgzr"
    "c`Pok9xuPIC#rBVPOXKY7c2g-MHu0$IW3VUzZ?c7b*&~d94QB_Pbm~D+@c||7O}ysS)<0V;4iAK6}0`R(Ji~IWi3^l?5A@WGcQjtK`4c^jVYF-&M||eOf5a0"
    "pCWjsF0c+QOfJ_kDl6D6SSE|J@u_Di%&7FCGb%753#Uq=D=<K;A+ZN6swb{4A+p+{si~<io-taT@Tvu=Q!Fy1!>t@E@UQC}#;P+Zd@KGj?=85gnXd|}gRx<&"
    "3N7}rPqw<S%BT%5pfZFoZLh7g_Ofmvqpnjk$1Bw?B`}>cIIGbm1Ci&oSSu8+rYsAw9WE`Y3AFz%8Y@Vov?&}h_o;g(My_+NT{Q_Tps>-fm9?iXPb=rJy|niu"
    "9<8*o*szJBk1QTA{~D{TQ6La5O)sJ_&n%XvET{V}950wMRVp|qxG5Gg&ndL9$(k1_Q>$O7Gbh?D`7RfzKP@(`D=Q7LX)Gx)127YzlB|6$=Ahj!9Vy|csx4wH"
    "W3l%uho)dGEG(a~ZY7JIx3i0_c9=pXK&-f}sj;Rk0WUAH!m4yBrnB{{-?6wP5igN0<fIn1Pq4GD9x_QMi7#BNwyuIKbhFpA4zzix-mr5h54GB~7_c}iQn08n"
    "geEbv*foS9GOnDg1R)eKYc1ur0<HeB^Qfe)G%yP=U!^6nJuuIx2$z$nJFpTkHm)_Xc`vrBD74YHL9t3Jc%VTVZ>%*i*0cmC5h;o-`YDdEl`uK8GqmNguC45>"
    "Dl?`mtE)G)lduD^T&8<6TQPgDc`bG&zbD)$D=0%V6R0R8C^S^AgRm+sb}&>a#T<>V=db!GR5%qfLo_L}$TC-~0WasS7OucB5iQuW95sM0=`5NvaxAGXQ!6~4"
    "U?_8}q$O*sJt{~r4=+eDl`aJ+*DUra$1g^#MXuc^8!@&q2`PUlF|DAcT`exF(JR_80jIdBa<X7839kklX0J6c1u6`#6*R)Fimi<pizkz>!?I;9Fe%Y5^(?6<"
    ")+%o*r7R$=_pvN2JTY0U<s^!-)-iXr^{F&5DkQ5kakIR%&N9og9kW#~UZ~P8Gp-LIO(ncD&a197g(={yYbtLrhA2j<%dulImM|MEu&5d|?Jpdx#V#?S5w5GR"
    "0<v_n>N15QPcLP$@v*im*0R2~buvsZ0<xQ`7_7)I1G7je=P|CZAGBAmH?f_w9<zR}vLehVPOnBTLNO{c%Bk5XC9|(HwW)NpeW(>D!J>U9bTRa?`Z80kPovqd"
    "2`NG_2C9Xy0;>G9K_U(w)+w7T0WF!R=qF39fhfKnq82Z#g0R_~J0?{n(xhUpORn0irKmtJ>?aH?tF$nzIHkcVi6$^2<e1j3XQH?$K`bw>*d1`IL#)**r7EQ;"
    "xUVp)XfvKI>#D*vK&L^jF{!hn46AS|ucd%2P_R=li>kV?cP^_b2rw|JRjKeRS}LR{q^YDV`=;|QT`>AClA$%JYpdO$Kc;S^#ir7%RIqlgqBG>4sW8>4doATD"
    ">n(DpRI|jhy{X+Dm#pHf3oQ|}6fP~WR4;(8MXw7r|E?J^A}WQc3AD^DCNVCsc&($i`mf0+?jW|ZUNEJ#NHejpkSG$Z7O*%m;H+1tY91go1u$2yb*_Xg$tC5j"
    "h9t2f%q=c1rx{QtZLZ@oezBo5AFjzQPpqY{JgWn+f3cLO8Yy|PIxNVfFDwkEm??drO{5+zV6iSOtsOzG6D$U^#-|OeeX+u|<Ek^R054iJGA_<3KC~R8)S_;z"
    "D=UMpOEB!E&Lt7EovXaH1+j@LakJ*J*c2)*hb$i*N+sO1Qmh4`IV}dVpRl5^l^t=cP$hw;xui0&FSOCA8!9BQvNTq(GP2#VV3j2<i>teuXs8{naj3|(6SSKr"
    "$|TsVi7(<M!YyJfXs@vzXehfP{wS9zvn1#)ex=(iSgW)!fF)fj)huWsIjt5g!7f%N{-{SRP%Y-Mow1{=CM|a(MlLq6S1>;?8Ls#yJ1u;wahWhM^D=9!aVLf-"
    "j<T{c9<j8mAuF3PzodGsUMX3zye5;jXsr{jl_?c5A+T>N0kDA~Z>(0XIkqyfavhp7$RU%l!lmG~5VX*)MJnGf7qFA3-K@eKGcyjWmLw{(VXi{6moU4mwl3eO"
    "ZXv3z=`1OzzcCRof3Ewhup^Nr2`RE6yd!lmj;kXtxT_*B0x)JQUo6Th^{nVDRW7b0udF>RXDm3dyRZ$b#w{hJ{4ENw5HOrFqa!jUST5+OjxY-|%roz=m?+#O"
    "&l(4|#jsAZ?W9ICe<(yRs<y<ncC;3<tf$$VY_<-i51^H;Go-$#A*->mxh<%osi@O0RV%lrWUyzSRkXjVPp&bkHZ#I8)hW^~?=QP6+_Z5ox|p&mHMJ0?;w@w@"
    "0;eP_RjoLx2r##`cdlfu2CaXiV6r_i0;WMLH?X-ZE2<#1->H?MJS(TLU9{n@#4w|<(X8?>gR#CYcC2HsAg`mPHZZcK11LeayRgZu-Y`$Gp0Aav|1VIhT(6y@"
    "RV#ThCMI&QL@n^K`KQyYHnQt7kSrW62QW{s)u@24+pk@!$S~lsf;1E@05AbF!YQe%A29y4qARW|jkuO9Yq5i~=cF<&zANA)d9^~YDliu%;js85yOb%b;w|{5"
    "%pY$l!?3-pttSJjU9oi@voJI)>m%JU!!kIr0<U*0Q>>GsF{EOygDvc)%BXm+<uVX9#;XURJF~#CqASp{!YyJfhaCy9L8!&Ct0ju9Y%UQobG2nK%Pz$z;wwNM"
    "IWYk;*EO0tCpY)Fgt1Atpsfcz;<N&^u`lkTR5$g!raBcp)x1<TLp-LnR<OT31}H(Kgt28aWH;QsBD_etfHqJx?6i-%N<H(fBsTxOySPlf*f?-Dbu5-QwmRmk"
    "xiniKpfbm$ez-a|O0RXYt0a4<)2#Kdk}|_EQmktzOt_#ibuk2vlq-)m&!`Zil(X$IEjA4@Iy0Cwz$@XczqKx~w5h<XAU6yvvNA2SuQMq#H^9%J_@lxyHN5RM"
    "e5}<V(zBJb!7xy+N;dc;x-iNpnld3U*(&)jSFbm+2q+-Da~TyWrZm2||D`9aS1^;Vfh|k1W1_(;OR~={g*F(jSgZN8TQxDcwXjjGMzSL^9<z8Y4lR+g8@EER"
    "qBr9r^DIHQO1Ww@2EEZOL$77Fv^4rK!nB>TS+w=MOsIb|bgK$Dx2}mZ6uGPyR;@Iz5VHuh%&yBX<gn^DC$yF{Y`IP^R5;zc6f;e&1+5RWo~q6-h$#3cz&HXh"
    "`LY)qU^Q~ML^Suf@;9CsZm8Nay0nn1OSM6|-nN@LFS6&g1G#B47PYT7#kha1d9O&ewm6?P86du-oi@_AQ!oIqE~51}ovbOkOS$+g%(TF-I5HS4|FWR8T(YAw"
    "^fK+S<~9Z{>9TS)2r>|`={2k*5-s+z@ipNvqqR1yA-tb0JTP=L%diA2g|I#@7Aqn)<}T!?M>+*G9Wa+MZnrWqmNWLOk~K@PX|J8OZX9qkNVdhJg*1G$JGcZd"
    "N~U+U0->_KW;hQqsG=CL9yCa(-ZulZ$1y%K#Wm|S|1u-Ci8S@6vL~FZ0kz1rkDh%qzo#~|Td>@*1hOSDA~grM6E}0RWiS&p9IKzNp1hke{WLqW0keKEp_#d{"
    "R5!`Fny!+y<}G(DVlSMgn5>8|sx>hdrMOBmajZ=>$u282n5z&ryR!g}M6fKgXr^AdbuxvrrKW_fu&wei{4V$sWUCmiJgq7)BCc+*STDn>SF(Pkk+0dP;wX<S"
    "FQo@7s3In<1uQTr?4<87M=h-?vL}qFMJjSB#3}MG6fj+_L@-3KAt_QakRBql_$DYK-7w}X!!U3mE1!HY0x)K(V6N95@~xgMbgT+84ym*<b}mXH_9`bSh^PlD"
    "w6*=YYq3F<OSL(;9x;6|?yh_;P^o?^FCn}!B`sDls5AYg6EC<QCAgro^{*c=NjVm?ySIk7r?kJRQ!_y=WVMJbDlj}VDz-<sth?hd@u?0okgaww^E84s$gYsM"
    "(Ilm<kSs77x-fq#%{13CGqMCWlD2#`<E@%7;jaO+y{y!^#<7nr#kZ!j3Nl?Rt1I}VJgqb=RU%R=95D?u^0bAu$1*l6P`N9%%`k7HSvak@Z?r?WgSlI@S2R{D"
    "8@eZ_ouMl;D!6^PF1stUwlb<Lq%5nj6fsCFM7IL9BQ0GqyQpEfWiK=-AT8ydl(x|`c((O0!y*i@ohlBoc{Fsc%B@?hc_|w;P%(un9J1IkDz99y#xqT>2d}&`"
    "m@@M?i?#qK&oG`Y6|k?im@O4A2{n>AF)_)idNjK=jW`rDbF;cK(m1y`OtojU_%Ld&s5B=lWwk=02C!l_2s6Yg7PQnXgE?6;3pKzhxTK=A8ZWahmNAeh$*pv@"
    "hc5doFRF;E8nJXPCnhJd-7~2vJ*MEL{;sg4E}CjD`lRe8e4qd?b1ohz)~I!%mnkPMs2!jr2%Q(H@TA)<;VtQ~S1;GAjVd8A45sH8O|XBcM=|iSJ2K5Ch$L$;"
    "H7o9^(IuIkpsdp@F{wr_D5<3}+$*pw6)1@-4619Thp`}_kf$TGNw#4%qcF%VNi#95xveEE6*3Gp_p6|@R;?~Cf+Aa~T`UbQz_QD<1T?8F-LjOfax$i*9WW#~"
    "HZK!4_bf^*CMTmWDJ&%{|0%_&EwsU{aW!VIZLj4njI*M$AE#b5EHaTWVle)xIvo=>zONmv+Oyp;Yc1fR^|X1Yh_CB2JTnlu>^C$qiY@N3*PshBPce8kEU^+S"
    "@wX|sDYy2hGPIAdb*KZO*f<@y&9ytVE4hg>zb+E5ZL|tBq$u{Sov#zN=$+~^Eiz3Z3NLmwzMSAOW3|Ayz%#%vzp?GE7rgi|<T%$cZMoGnaJ5M`0=8i@I52Lx"
    "|0;Sl_$&e~Og2F>Dk_Pwhc8_xqO8p>IIc=A12AhdZ@Wvd>bNMeJfkEm!>>TB*f6QGS1}bcHnuS|u&QIVLbg9F%$y3SQ#32ECN-HYV6l-I6f|zBdnl<is4x#O"
    "b)`NrNv0vS`7ZLRgEVU^8L}j&iL}5qW-@KC-Y%)LcrV5<HYQy(k~62MHLu0AjVX7mJ+N!2bF$E^l`Y{j3%M|~y|taL`?U2itFkh#Xfb!S5HKn&YpszeUa$)w"
    "ZnvbRI5D54O)FKaEFG{fq%l@4$2asZ;<ThNpR?7osWJUB&n?@t`M3P2fi+<y@3V+1*0V1)`7{=wEvO@~^SH?`Qo4yYa;&$k#x%7yx2ugYX(@L$2Da}n>o7tz"
    "X1T_>R=S*~(kLb{elLeACOD0|&$w2yak*Qt?xlRQoUjotz^dIeAGp-FU^EFch9-8dS1Lz0SFtfUQ?!S+3pj^0hcU`1gu5)Mk~B6rh`7=%in-)C7_2|EEVIA5"
    "oieB-I4_JYbvW2Gi?3%fg0W9HSFuktm9X8lgD;~o7C6H-KRCdo3NijLJ~f6k(6S7qf-_q)$1F)NiLVj2Te7jU7P5phLNnbpCN)o(@wAFBeLMTD^RzxR!Y^|)"
    "sxlTgS~ZU}EVk*iYNH{q4mD%6pe5@xOg7H6Z?G>lcrYa}I5CGbyf>bmQ?xZNDYZ&55V3zUxvpxl^EBF}C8|ENm^WvqC^1hoYbvxbUbsdsH!|@q-zz2}>9wV?"
    "Z@KZdSG8?4Br>5h=QE-;6tsD@OgY6Y6t=-NwIyaVR5PqHJ2y2jpRqBtk}#&JBr-g>(WxCYwl$iv1GWh@{I=sU3AUay=&xwD5ivP9`Lrsqps9B>W3el<tuz}m"
    "2&taC^SPb1*RP5)h@_Y-gf_mmK(u_Z1+<B+nzAam2excA(kzrL$tVoCGqf-@X0VyC`xsm+<esKDqbwY{OE%Rtw>4a`?zku~4>y@ODz)XZ-?+{-Y_boo^{|(@"
    "(lw+uNj0gmW+@#gttVh42`{Fz`=?*A=Px{~?Xpm(Mzek;b+<gOcrHCHk)%_vC@C>3MK<a-7%C+(cdm@I8M0|Da5Q$a+&1K~KPm_=IWn`V0<1x^wy9k+&mV=f"
    "y&yd;u(KYn0yr)+5jbBkI<WVwDl<4QfiKT9jWnID(<nx@TBpadT)4)$|2Qi%uP>yy#If`$YBf$Zk+G<@?63{I{kHlvh_vOlNw=4?`8r><%`%6zr?kv42{N6l"
    "^Q*QvCo({_05&zcoVN!sdp1xuua~H@V>ZVwTrwxTl(RatIkcZ4$+a0Zdplt<)w?A%_q22_L%9|-Avc$~m9@6G%PY<_4={(ZCN~1Obg05Qvn^Y)ey}|{g|=ul"
    "8?OO39zPN`EV>N2k}-%R)HGBoskY`hezc-ILONVDa4<8p7Ax5}z_N?74?B0V;WfWFfiwOxRuoIOd9=DZ7&88@nYKBw5w^-KCN&eWQz;QUQ7_T35jsybq^t$9"
    "&Z{=H)iS6wSt-D_l{VO*w;@lk$|Qs>7b7e=ldOd_@3erp1vXc)T)3pTwJk_CR<y`7F11#<A}lsKm#f`2Vy&bqz_&FtoH0<gtT8X6W-1l5WiQ1zwY3+uTdyas"
    "0yTKCzBKhJho}TI|Fh1qOR#*fXSQ>+o-^$+khLGUGqgN6gRVibe={ni#W&QjK`v^j|0=JtOf=*$%CE^Q8!VqQCN0RQx3o|(YO5W#yB=;aRkf2aYAP);&9Qo|"
    "q^H9z1hoUNW2|U1vpZ3*jIM~Ww5fD5qB7wqb+iexCa>%=s;KfXpRMJp5V5~3`!ln$TC^fAR5>!8=Q1j>x2l1$o316Y$}<Wr+AaH~peiyTouxP^UaPJuz9A*2"
    "9W}(UmNRG=Jvaw6zc6eqc&K)`7M<d=fjM8VkFiWDpEa#7-Z815Q?iLQGBhGGsWOc*Yc#s1w<VFX=`_f;yRz}J0IpiNbh`wsf-^%d<S%BeDkS@`->XKijWF{y"
    "lAr;!0xaM%bT?J6RIpVkjIm@dp{v<5&#Y>)D489sq_fUB8?*AO1~-i<xij)MJTjrUn=Su2$i1B`V6@&6Qah)m*|ZX|8>lleyST<NjkC+HB|7u7lP*@ceLQZd"
    "KQi#Kn=ys9f~lG<0yLX3R5idIrL-=yMJ0TzDX~$ytTISATA^wzB(%aZRy1!bCa5^EAgLm**d$vn!mQJ->9mwMZ!}b_|E7I36t3qj+%x{M%(Wvq#VrV>)G$M_"
    ">#?*o>a$HO0kMcL{5eA?wWS;-6RzyD=O%b9B(YF0A25-py)KNg!Ld)TbubVs&^QpQ(y|Q~f-b)@fGdi(KBRB3UNXTc9W)gwY%U_Ncqi(u@u+vS53pya%(2R{"
    "S*!uDjjJju!6}uT;Ure6mb3z}DlufS4Yi7_46u@}0H&uc5v_EowI;qW0;O537c%Rx(kiX8#j*J<JgmSm-6*Uq?Ip0O{VG#2Kqj=PrLelJjjdX+Gq74Jk15Wu"
    "N}#hUjWA3noUsTTkDC@arm77u8L>_<@+}FWS~cG%m#5RPxiLJUv#^pjqcXjs5wj9AZY>6=2dag!6f{#ZE-;Ru<1SP(`YnVnH>wh_+pF*{s;T@fmNa@Sx-WOG"
    "$uBoD3o5vwFR1*qS+(4<?WZ}gFsG0xaxc2Et05e*<Phn#g|hLvxFZobKe3f2#XPz(nk!c^$Sp}ISEd5IdMpSkvoOOzAF}$iUpe!;BPkIx)Ugk*#4Z6cIW056"
    "11Zw5Ik7b{q_h$=$}fvM4z{?d;~-DMK{=AIP_oc4sx(KV<2o&^#IYT?@h&$j>ZUWaX|cpGB(hqqbu4Br__aATptb}x{xFL=W3|0D>9$)oGAF7xvb8<6hBhuX"
    "Vz$FG_O^twIW*cf1T+*iAF3>*J+d7vW3d{ys<3{ty|&b{eYI#f&$q9g!Zn^UxvLwt7_hZ4;j#BPLbS*?p)*!C3OG=-^|V{Fl(d>PsW$ttT&iw2KR8*q54ae#"
    "W;mR+=Qnq_@G>K}^fkq=b}#0%z%IMBA2W0}RJ0PfI5MZU#x^N81F*@sb+wJPI5#OVEHziL&#;&{Bse24*D$Fs!ZlX3gE%)PJ+&jW;WPX*@iYjs<}yLIYBG$q"
    "#kHZd_q4Y*|F29nSvkzKrMQbWnlWRx<hX}8%r%RtQ?aY8d9N-YpD>NIG_D0NdMU6f7_wimcCv&p=cz-o&?&gLLNppCx2)MF1T&#986}c5g)1Snf+KsYJ*Rp%"
    "BCe9FPc1|={-_!?Pqa`sB(U+X$(XaUDzGJ{lB=gLA}kZ65*~h}k*tTZAfy7dxipV3sIVs?qcj1pFD*~0eJ<6oFs@WEpD-FG3b14(<u3fM6tBs!!z|UXf-%~d"
    "k}?{i6f`5RODzGWt}>des<X2-mKnLA^{z!N53C)l(=?8%4Xos=hOi1M@uo~4d8wo>(yS#iptL0;05Oj*d8+3y0I*v(60U+MS*;1NL8^1GG&b%iy07ghkT51U"
    "JfKIQ+oWWvzOGZIMkoL+L9MqimZwyyy{^Beg03&5cr2AKE~$#F87JziODadI%PI+~2_{9XSD)>)*eyRWj3lHS+@~TM&#b>G*p|eoc&Ie1Q5dZ;I}qlo46$FU"
    "1trk4mnm;4oh)@GNhhhPkD}HxCMQ@k5}leRJEbG2(ICjGxvWpDC8Q@eYpsl@QlFlvcciE!iXpA4MKK{H03NugKcar5A*y~K8J%_nU?g*?4JQ*RJSdx`*(m5H"
    "1gv<gp{$)Vz#&De95KACWS#S*WgTy&IwMo5EGW$*xu^;#LZx&mCM`ZR0I4e|sVM=hD5*st_7gWT;-%81Ss9n72`Ox_IIA?Jf~;4hwxE=)sH)(m9<3OxoSV<7"
    "N-+1Gl&PW=k)q(Ls;V=l{T)@S)u#n0O&s|#=_S-JI;nOle<$FhK&U(%HKSFcQy)LDho}@P<E&ex>8kauFR70jJ1W+x>nq=*>8q%r`Y5X^UL~9=f~#|+ovDkg"
    "qa^bj?kH6mhpZko{G6<;vZI|TB&#H&g0$SKgfU#JN+C+BL@59yX{lTxRj7)ojU>9PdL;F$Ua8%z5T$G^AsVrz8mJX5Eh-?Z#w{JHnW~zr^QjW2eyOS_S*uzm"
    "5iK^TW2%**M67wJd99%(C!+AHAf1q)t{BF!P%5;fBq;KzmaK;`yr^8ON~+v4U7onB7pP(vjI3fIk~Fld%(P;!Kds27KBRsiF|1FmDk)m6bgTWSJ0}t<yrr2d"
    "&?t<ohY*k{L?Iukzo+S^m!&bR?X2ag1}aghv^0XLJR~?X5-B<!Sg{bS(WFMHsxe6|%o!vyVkz92n>V4KhNL^JAgbOerJyCRiYSkw9jz}aY9bS%nY2@^jH>Xj"
    "(W+9Wd7y5l;wb>6j4M4MwI^LCU#x~F!zR-#vZVL3-Y5K{yr|Q){itN8<Fc=*)ul-pQIwY-y{1~J7Ab`!6EsIBKAjLD10(P<n5ko?ji}G3$D)`h3L=2CQLI>}"
    "4=RhOk*ek~!YA#i@+8Tdx~CQ%rX67@p{|uKBrp-FuPn)_;V2j=*o0~+B&1fYo~v4|K$~8vpr#rzKB_aTwWE}&7BjP`tF4G8oTxLb2C4|J;-9Z86sUtL-ZMz7"
    "{+(PbQ79j$h%H~K2AMmp_cLuTh#~;4u_VT%Ks5!X?5v%v%&0u3#jGc?^dy_7I;*Ft)1OMH8L%g%JF-=-ttRpw=OfJ`qbN=#u95wqe5jwTu9GIG3ZU^T7bAe9"
    "Ag6sGNUZ*{2rAgBcd|h#86`6)_#`GE&?phDF(^}@9X87#EGY62cra3|6_()|M5)-T!zTP8`lo2Msil;taH69n@2obmiL@80ohZ+@+$)Z;C#*{$VJHK!@2(%M"
    "s;L#UH70H;8m)aLge7~c2%+I1<E(6}$Ei3dOea1q4i;am5T=Z(JE@5zEGL<(F{wPRX{jW#XeM|jR<2a9+^lV`O(lJ)LbN=o?W7j03a=8gO|9>+h#M@Wma(X+"
    "FeYjxF)1aWr>yy{w52?)S*mBBb*kVgBD8?3h%oRd#H^&JR3gcx@~p|L)iCd*E3DF~_^I%!oFpGE2&lcZ>ZtshL#K2w1g+8wW3q&)AtA)8<E&Pw%&F6>3!WFO"
    "hcMTuK&y)<WGpnax+!!Z?k7H~+o&QXfhYQ{;Ue}Suco~zrzycHgt9EC87C7pVk922qpWW!!mR=@JvD+TYO+4BR42`>`z3p*nyieiTPyUYGOQ7rM5)HH53$oM"
    "O{x>1>?W72%Bi9vCMg@KsHm~5%BK-CIVkuj4K4T<H6{x*+^ou>QYx0I@F5K*DJkZ$=d7tJE+9y(K{FVyjI6jRjjS4{0x6&~wjs}{53cSUfhpUkur!LSTprY|"
    "u&CrHqN6n*G9^o<H?iI)=_DQ~JtrwBS}E}wpQrAz8>nWah^FkU@u{?_04Gx_v>mP*ASs`$1|XBD=Bbz=nVAMABC1lM>@c*dR4xChrG&z)FRl3{Xq?U{&8&tZ"
    "z$gJ8-=xVbXDTPG@TXdyyd_yI3#KU?`ly>MV6FSAek>O)nyMqKlBzbVxF=1ar>s4vqzzZBbg1SnKrm{R7p35;b)}Yu>n3k1d?{+Dd#OXQOD1%vPbpTcw5J=U"
    "KCDu(xhZBS+$1!r`K&*l2`C}3zN^(RE39gzx-u}Xil{d!<f~Dn9IPFzC!L8QG$Mnn>;XNh#jigqku8v=z^JsSA}T|wr>N_wwKW?jVJL&4o~q#~xT<?DJ|Tvu"
    "&LIk{9TkVH?<eS|N~GGVJ)TjaysR!Lo2QzrM5I-w1TrlrIH-HAwxHRuldN2w7^=#t_@-H`fT;VhiK<Vh8>n(7ZYox>m#*_82(0)li6oXQVVVsjv9EV4I<F2V"
    "iz*K<)~hd|-l-|3U!Y#CMXaBwd@0Q+)vPD3ajX(Dz^ovt@FvWwZ>IDp<EmS#0U>{`<fiB$?xn}4fu>=fk|aU2QK+V@MWqC-cO-Es7BDU|TquF0D5z(wW+kPj"
    "C#?~s=^ekPMy%g1>ZPEp{i{MFkDYWVm@(z3&oJ|@Z>(yl5vpFK60GqfxU5y6NUUp`cBs23Tqt=iU##4u@S$j|qp1llBpuT!uBisBw;DmE>7`(#EGQ|fTdE<R"
    "_^V2u4;#ZIO|YA(c`u$QcPZZ~IG|>&?yHtD(4-h6xhP{Ekf};9;w%59UMA?Yf2x+Q_9h3Ko2sQ6zOpSThcr?uQ7PW1jHPs{-<tv(V32~Xo2rH<dnk)BuQ6#f"
    "*QqWlxF`UnSEK_XfGC=%a43|f@hA(hPN5X6Ua4oTH>p0boUBW!1u5;Cyr`%sEj5WJ11Yw#L@1mm%a(AaAf}F`d!%!eBa!Q_IVByb46OVeS0W;)s<TR_Trr&@"
    "Zzqnb`==?UIwaz&IkYgWqO2;bv7BEC@R$Imf2*;o<f-u-(W<#Kpe8&h5wo$XH7G8rG^&cK;U0&qlB|*@%r#Ia1+7gdP^D_ElqPVjv#O(=NtimR$tVxFL978L"
    "A1UOdz^2+SPOAGR_Nky8CzS6p=qQ*dYOy4+mZ#38Ry4*cW2-E!JghGyWhZs4CLx!owIxZcDj{Jm*DTAbl&Es38mWycq9@g?*eFP>RjZh;W~i|zL?zZKQ6#FV"
    "OsR;DW~!Db=O;F+ZJscu2Q+J}<tSmYpQqlchOoh|d8iMj)T?0`ji(1E^C%6X*s2kjfT^A$RIzoPR;1go7^w}Z_7c6Ue3`Ey7q-T%UaNGhO|9jkP^ZYK{UDm2"
    "j3dFOB&I1ZovWm(S}?ULoT#F#CagxM$rwAT-mAK-oGIe0W+ob`BC3=$^rhV=TON5S$)J3#LMLjm7^%Od5F3@NA1Dv3jxz_WswcdX@gNQ_KCD3~+pSA5+p7^O"
    "X0S;wzpU}Am8-a{RV8;Pg&}6G4y*30E2$%^5-d<Lf~=q<8Yfn%QlBm)ha&^5jHTeK-lk`;*Q+2Ve=y{&J|_C8L#*qmtfQ2y1gQ8V@Ge{}B&l#Lu_&RV<SmG)"
    "K%<<j|Ez2&rX0mEEUJjCrIAOdK_y(OqAoV1jxM9Hb|ai9Tb>mu|EJrjn>L!NEvvhxD57ksXR9wLRw(SLeykl6Q6~?fo2mV)*EP$ir>GhzR+<Ex2`Htgji~3W"
    "V=71|7^5$oaH_;FFEGxi?WWeMPbJK&3@OYlHmjAUMyw;C@T>-|(Ww%g#-p_|F03Xi)S{;)0<jUPa<6M8{H>ZMtgJ4pWhm0D|D&C)Y^FFLtEi8ZEhsFnPO-Ku"
    "prjQinXRQMO{xDS0H$Ikpduiwq9`&haikTjt{V5LI-{^Dma8TZe6Cg;*sKbtNV03OS*<g#5Ui@DIIknBYn`qjbgV%pT_~tDN~pl0f~c}64Xu5oF)-MbJS?HB"
    "BCV+^WT^fmf+~k6)0y9_6DHXwwje>FW1wIzZm77iz^VtVud3gw+@`ym120sn?k3!;1EiI#Xr+E5d7qY|nzN!QY@tl8`>}X0pD^($;-u3NkRY=l#H_O~#-wp5"
    "kSLL<u&kUhf2@tE^&zV%@hF%r!mE|6bE&kY@1HQMoiURsA`=IsKc{%Bp{)F-@+l&!Z7MRW1R(shw5`x6`Xfy!UM=1xGbBr@>8rx1ZX@}mP^{rBq9cE+FtB``"
    "PpitYVx){AN~PMYogarIH7QRlm8_R0|0ujDSgd-b_@J(<k*KF4H=>{~ucR=coS5jVTqbm<gEHJBbui8%nya&`m?r-oz^ZAb$S&<E_^eVSoTyEp^&;0YB&_`-"
    "2&sdpq9_?J>nX{s6)~e88LY=Cq^dTl-l$I{z$as)0V)Zh8>@mGoh7I)8Zm65?<PL1K&$5_UZ_$mAFLsy6eP(U(5lR)r?D9#xtUZfU#c=RGN3G`hpR5ACbY07"
    "HlXUN3a3XN0Un!)v?-G&Bq<20LmND;Z6KGiE-XJS9jgi{53Z%EBdM__#;EA1?w}j13Me5h7^B=I4Jy$Z3L-VG03-{b(k`!-O{7z-YOzfxGbU}G?<(D_xiHG9"
    "9HwHYBq)Nc)T}u$#Edm0avcsLT`AlllCbEg#V@idudA^lOsxK_ZzhDG-!=H4SR6bfU#%~x2Pq#b)~3g<S0M$cKPeri_N;%a!YqC%Q>=5S0;%RGv#gP<H>F=B"
    "CM!9tM5|Vz;ic>-1+=Z9uczY}Bdz?VI;IgE#Hp?*ZW0u$U!a97J|!)x(xt#ErKKG#KCJ(!BCh7EyQSzILNPfnXsc}`1)XIb5U4`0ldO4}JE_4X5G4~T*PawF"
    "jHTfw0w<p(Jt@X25Uqry2dmSq0;=dRR;$#hz9d_%$f=pF@2di!*DCm=8Kx7dS1VaI_M0Cr8LS~GLo5}oIIK0Q<*Tx*6QngQo)oPmB&blJHYiuCVzLaWIwp~<"
    "k*u61G%ABA1t+r}YO6i03!wQZp{-Y{X&t1f?5Gzo*(Tc_5vmn26dwVr4lGQp1*>-;2^E^A`zTYV+ohtRTQWwf!>hlj$*m2iq$9N{NS84wo~TBdMJY$Fy{tbf"
    "jgcs(psbm!6SU{5XsL=TkF0AgrmUQ%;+~i!ud-Pu%&=Fck0=@_&M8(D7OID=JFIf7o2gx>@t<F?bS9lH2`E;dbu8?tNT@F${3KtV#;QiFLaS-4{+dP~S26CW"
    "d#nyHf~;Gs@GZY26DZ}Qsj7`A&M0Jvkth=+qcSk5TA4|$W2_&mgq>P4POSGNxg-Lu|ERO9)~I@=ttv619j0)pTOFz>yQwoA|1g)P6RdV0ldNj1jU~mT1*oXB"
    "ilsX$gQ!=jhbN${FdZ`@Umxiq;USbL<|TQmRH=lfSECxNKd37sup>gJt)&qq+oY(fv8qn04JrsQdaL!U?IX0Pcbq<{=rdZRHm8-b-mC_on4xMX`L6}5vab}Z"
    ";-dek>#8rSBdU-nYaw*6fhkX{VSv1x<fTZZhB4SNEUQo{2ClXxdnqg^ye5*X=&XpX60AtHP^O5iV50l1TPfx&KqVojB(BmZz$g-*3#?8pvXoG)MIh{}L#!4b"
    "N+|9n->9^w$tSa@0;we=KpBgop{a1KY^}nqmN1tfBO__7)TA?~z$Nw}gr=4qxU3ALB&{MBmaOJ0qa@_5Ypma?r>t)(nIumpzbc)ll8y(aCaGJgBB<vdFDMbC"
    "c`bV<{U{ZpBeHZKWhQ?peJIKzIVWSRyr$u(0IY+k=_O08St)EMd9{$M2B;RZU?zvITql{UsjU?&U$C(!{G`0HucOT-fU3Hf2Po^Tf2hf;o+hcG&?i%>8!*Nz"
    "MHfvf<E(M2OQ^6WjUN;uEUmz+87ZT*<|YHISuHA>C#+p0UKrt~#IYG9-KqE-NV2T29IEH64J0C^Q={mu38@$$swS?ZPN{6L*rHygiyZK&Ypf@%TqY!{p0M#O"
    "CaggoC@Slx!KtGqcP{Fu04EQsI~<cCvaClaF{)g)Vyyj`9-bvEK_&qy*{sZ{4jLn>Yb9f)-mKiLJfi(4qp&h2ajPyU39WLo#hnTyTByjSOst9<|0x=!t*I@n"
    "Ppdbr`lVX2y|2q9RjjHq7_1pE;jDD3W27rAI2|jRf}^D_Z6bxMo+*E+5t&k_jUN}OT_|v?VHtm~u`MSnvZrmUhoJKtpd<99B(0tyc&tUPi>n7MXseW{z9M8E"
    "45>yd#TTQbRV_)Zgs4O*(Vj7?YOMq^x2V%8buZtpWhhaeHLQUsI;^)aizq@UcPO5!P^EdMoSq>gRWPh2-l<lstf-DBaj99TdM%!&sH<0`TB#PCD4_?dd?dUq"
    "*do}a^`!8oz@+-48Z9EKeW|yqsH<?Q#wn$&gsexb=`5`kk0@3t&97iG$FMY?Xen2$lcyG}D<(;+5TnVQFs#KW*`*1oSFs?b>mCOwF)D+xpR8-C*|06Oiz8(r"
    "vn;K&JRk<G#H-dHK&q0i-6STgPoY<;ZzjGm_pc!`(<si2d#%MKNhxrw7aYqXKC1VwcPUt~M4*SPgQ-8RkE-pbUaG;Rd$NF~$EejPaFxNZD5;FHPA4-Z7Ofbl"
    "6s$R-BO_a^2&J8+H>edRC84*d+a7A7vanaB!km2}PAGLA&aCFF`X{HUkts{6(5oURZK?hyqpV*qoU8!0ho5{LJgf*V^^*6P?zDm;eJYtLb*w8U%_q_pj;!+@"
    "oT%F(f1;tPO));O5w8xVrlyG==%sP2_^OGmy(yC@wj`LPKCB%v3l}jXw;^S&svw^#sGfDAi>yngtS<?wJ~dRdgeX(0F|A>ud#w1c`5(8f{Hcr_q$DG)R;LrM"
    ";idH_=rC|7k*VCMi>e*0-JOZ97Ob8vXr+fIw5`Id=qMkrts`ou(xwd~6RhE@!z}Wsr5tRk?;OveMW>>zPATjtpQM75daJFit*v^j?j(yP1+3yIshv%$t}BzN"
    "Dk;_}MXR?cKPd|wm9R}I1flyJ#U!Vw45ocBJ)D>>UaKA=3@FB>HKXaQKP;0SMV_Oq8Y-@<(yZpGuPKtMKd%a`HzKSfOD-m?o2}(0ccm+;jv!m8k*EtEEvB3!"
    "O{pQR6sG8@^Di^05v_zXZ7PAV8!EY~L#zHU_%N0y!7HdQF{eo%ai<9>KqTO(=%_*)cqGZJ%d1JOT`hAiuqZ~WpeeejA*e4V<*8pOV<@Pv!6-g6F{93_D=HDJ"
    "e555YL8`&3Kqxt^-mJu?BsR*i`J%=wC9D-Gs;HhDIjFiJ-<>O_uBnJFb{TRgMjW-8qa?>6iZ3LqVX&R9jHqFpWGFeQJgYOUTDA>}@T_MjZKC3-R;#e3h^$(u"
    "609?%tEnHTF{*>9I;jOI*d)~{W~{@Xdys^y<Cq90gDu}C1g2N0IwNExv#r0VO0D0i@Tfy5uqJIBl%O-Hj;v`Ee4H6EyD{FV*Qv=W9;&RYE~pNi$E;5$1vIXt"
    "LNJOfS|h-r#w2yA#vyB@Wvb#JUaZ@uS*S&@m?&Z_>!<@FoH2eT(W=<1WUPuL;i$r`#H^?s<te79#wq@;A*_2Xb}At#{hRu%`l<e;RWE8U?y7q-=_!C9TQESd"
    "gDKXcgR91%7ba>kQ>>XM)2siewWY_ZHK{MD6)jDx+pJM20jl__Mk>LY-5^UTc%_^wh^zxA#3RBUjHDs0<0-MKAFN$1(I&jC*fP_qrzFRy3n#p*<E6NvsVOs}"
    "-z{1b2BSrqQK;TDL^Wz5ouUe?h@(!clcTmV+^kg|04Xh`Nug!6>n>caF0A0N5v={Q<SCb|>ZS3q(X^>1z^@;)0jB({pdoRq4kw$W9IUIV38V|AA1JXidM_HY"
    "POK0oO|fVw!z8^au_!VRB`L<J@2onWn4z_-F0sn4Qzw}*fgN)k52m%O{HiG)!L|G}cBVBe@}DIsEG$nXzpN}Izarn6G@<7&*(V~U`lnT)r>7jKCb_yPw6Ibp"
    "ha=!8@gT6J$*eRXOD;sCU8rRyrK0VdF|1#$6Q}~T$g3HwQUOga<gB?TVjC$Q(J2BaBq_D02qf{S|D>d>gtelm-y)c*9<c(kzO)}Fq9F1kyrXlb!mMGlV;~_Y"
    "D69u4tf&XH2CzDu>7%$VKPe<8-6>M4?63wf2(!+l->`iwilKp=&#S(twkkib>m<mm#jM?`iKn@q+$Z8O-lO87Ah3I<YN>*aK_uZMFeIL=u`CZQyrZWnlc#E|"
    "vM8gjj;o&@@h=pt6{p9m>9B<}->WXBtENRKHL`A~0<EVhDI9npohYO>J|PP!2COxuUa2dU@i0jy)vy*Vy&%9QqNh5Z?;=AebTIoRNU6rF7aI7ZC8`M|l&1+P"
    "^`_4%)h9$T&!qyTL@zBNXCyJKJQ`Q07N*`H9~ep^?Xf?tOQ+c-4z4XE&Yb6|I;$?JGpVnvHW@D}(WOAEt*9m`qpAb04K=`wd8%VF!Kx-KXsLfC%dP{nVkMR&"
    "Myrc6MXOMzRjl8t=c)Uw7Nn;n5vSQH;HeuJ(kn?O7ON4c^sp)@J}6eG3@PfWx*UM6>mZ}Dv8;KTYAwzqs~|0|eIuD9YcWnD38o4mwJd)u+n|*+9v@I2h^=O@"
    "0jx8m$*I?+xT<I|il|wo%Os|mC?}yPbEv1QqOD>Bqof_E{wKMlbF9oK_AWQ95v_}-0IMq;izlKn1FZBTF)BZ$s-(8EBq`jbF)M$phpbhkNvZNBwW*XT{jATa"
    "hcKlgqMWC!zOjcSt|bs4Cnrm*9HZDFDk{yP<)t+r7^~=|j;cQ}Y%UQcwJ2J&1*rllG#dveqpupLt|@4%{H~C&Y$cZ_@EI_sfFQD{8>%I&eWT5++^J}-<TUIn"
    "x~jgUL@1S}AFI$PS1AY}s35<r-6fE+hpB+7m#L$wXr%2YJ1QKa)UbA_7AF!Kp({eOgRCMgtd&cnL$2JcbgVilL?*bV^&A7ZOQsJd%c5+etEphDxv*R#9xc+K"
    "XRNHKxTr=Xp{CEO<t_{(#jD9B#i2B-YN>B5P8XxC4W`2=il>;Z-K)l@4lKT+SF5wBgQ#((gQhpB>Z{kFbEDp*5~)=wA*Ls+CoL?YI3<m%Bd)k1^&u&*9x8gJ"
    "MJaizkSOw~Ei_4^4Xl4G#VLX>&L+XAIj?##{jWl-DzVxv{F_#*tE*C{!76Afm8;dP1u3qqX{?7aZ>JM2A}4?;R;Mkh{ir3ZNUAd_J*SAS3$2~38m!W#sw9)G"
    "m8_(jXR3ZDydr8L3Z`i#z9fPy7^rZkSgfh3r!}UnU8{ntMx;ui*Qd8J2$#>O#;hHwDyV3t&9v#O^DFzIr>k_Vrzz;HOsp)dB{dMMohNZAK&m6EW2<+aJ|_w#"
    "9Vo)9ji!Mr#Hb;t&YA-%o~%Er4y@x9jHBu)sVRM<N-r^}vLr_+Y$1~{)3NTXa4Aoz#HGt8UaT4>b0pE6_oZa2$Ep3TYP3YBp{TYpy{SJhgRIk{{;kuq^sRdy"
    "8?#R?KAzF6mn2Z3yrKmqJSSVNI1eDK3MCe=xhknHX(<@2=&d>-hNnQJe<xlcWvINQ7bI|}=byJ7)-Q*tD5Z}v2o%2^?=NPm2qc`StFR_8#GOJk<0}8EbTD$Q"
    "`yDu~yQ>wfh^&$@!W@*QJSPn&I;>Kyysc>}S0kDzL7+0KAS$1y2`P7|@iq4-pQ~`5G_AiV6exD8xUAJB6emES$Eiy&c%;3ll&niAxS$*%Ri@3VXRGfeL#w+P"
    "BQ4Xcc_|E^2rrK<`>tlH$ta-`&7>Nw)1q7~4W!JdDyoO3Fq{yxbtTBBWhwbEe5i9MDkAcv^sX&5D6s7%Be7F6IHpafB&fWmg{YjWx)__FZmYp0>m;YIF)9r-"
    "k*iE1qOKVof+pRp1SkTf6{-2IV<?=e;--42MXFgFBqoKh%BXLsaH<Zd9<AD+YA!k{#;X>oW2BU*jGk4mIHc1heylGgjjK;JDIztf2OWE+oU1LX{4iainKK)%"
    "jgM<47NBUSimH;VCpW9B*dkA>1+4U`Q7Ry#I<4@izN~_&MImIYUMh&DfHWqo6soN!Q6^uhWh84UXsWd+awtorRH!qoDkR1*Z>Z*~MXXmMSFBU5JtUbirl`mz"
    "{3r{mlBILDurg#DBccK`<t6U0Q6l}Tb*Y4sN3;SNrLrP2$sZA_oT&n=)vI)_UaYC1)+4B_(yB`<P%)IUG_5A88L)w@yd>cy+LiRI0<BN13amLSTp!se`K%SK"
    "<EmINt*aNJJf?M~Ev8>2RkxP0$EY$i?jR^4fibM22c~?iZ>Vo3e5Exw@2F;_{ijVEQmmvD$h0e^3NqN6o2XnQcdK@+eypUSsV~#3&?jmov#Zad5(Fl+ovIYD"
    "xhZWZ>a1d}+9<`KMJ+h2$*SF}wyOCR6e&6*DWjAo%B-s-{HR%=E3!H<m9RUg9IKNeFev=1pr!h+WTX!y#VP+OyQrb9t*Q+vyC`chR40G2Q=<i_@2USM>@gr8"
    "Ffd-IEv-MOfTsbiOrZ-WGog<tcA{z}C9Tx1fTGc@HW{ravn>ay!ljCuE3G!E;i!nDaj2~_5-9|yOtJ^4#H{Tk;URUbye04{B&RbeQZNp<daSG}C#UqQo34|h"
    "S*Rkb1+4n3O(bnG`>eU5;H+>UL8kYl8ZGQ7QKrwVBPIl@LY%>@KB@a8F|nVkt)#r8kRn1Tj;I%$%Bv@)NUS-j!y-_yz$Ln;gtJkq2&+~kfT?d7hbfdO52acv"
    "=_Kf<=d5O_pCAaUVJ!72>89``fgWG1Nv2dGE3E0I{v@WUNTT?!Vkn!W#Hn#J0HnPu`mAUrW~~(`$FNl=EV4p0SSTo|ZYUnCk*VLTQ>J;U3ahj!-kBLL8ZV|X"
    "i>w5xcC${WUL(*aDyOci(5gzWZYJrgP#EkeRWKr|ub~1k%_lOdHZ2*STo|gT@2rY2rKRsMfUM&wZZjmVS0-jDl&D9gIVPqw)~E?30<3!{4Jm}Ibh2ipqA((;"
    "r7B{UGO0GIFej}f=QL)liX$(m^C!9}nyDqSO01DA;~};vEFp3yI3f9@V>Ey&M5s@!Afnu;{w2z)(5wTg>n%E{uOnY5I<1K_M6!e?#w9<hrjeSY#;nvX5Gr1x"
    "k0>K1`zSp%SuyCWQz`PSGo*U5|E0X6H>l|_l&fN?<|2%&94IL%JFEGu3agf-YoRi%TC8v>Iim)ykFyIdlBg^e3N)}Mgsh{fHLb@fsH|?R7o!=FX{$mepekRj"
    "s1YBt*(v-f7%E?^y(YONQ7d&Ul$yb?4y+fbPcTWPM40@kzanm|o2<363ag7CtF1nqe5t0a@-nfkd^1HXdMP}mRjd4|)*&dZi88mW?5m3@Y^=B>Y^w@3mMGA$"
    "#G>;gf1`yci=~;S0Vye}3ni2!rYAe9r>i(9k0v6h<uFX4W~=m^aWk;2s52U@+N5fwh^mFFOQM`1fvQuiq^toXR3x#kT`Ux>cB_}TD<tr&53Iu}7NvH!k*dEI"
    "!mt1=up<GeO{_nyr>vH*y%W_aua#mc11I3GnJ<<yFChUZY9?N!5~Y?XNv2h&L98_^$sHxMt*Ry{`mMjHsHn&)^r9##_p@XueI_8OQz<;OVX7XZhNw5J4X(zd"
    "^QW~K6sD=GVH&Enc&*;7s;n#{v#fk1*s%a6g0BfGpR5Tc+olMm$08gcJ~R-lL9F$iVIm%x(VEdMT&RAVb((>z@gI=0V<~y7>8w$z6e?dMP^PD(gBo!r8Lf+?"
    "iKWUQnyjd)IxH`+-7EpDeW3iIQ6z<(FsiXGi6`Q$uB>z$8>cg=6)o5pC8=|yo~rjOX`^qf_OClHU?_?tiZTHpUZq>DMj*8**dy<&+#}5-oT{mxs+_{Ix+yiN"
    "vmKMA7Am-`q$u62q$ud9-6-*;jhYHAO{x2#8Kmf}!>FmSJ)^3tj4Cjqnw=dZhA)D%GbE%cu&0%*n=4zc6s-g&YbiV@FCZzhNvr57mM8R}@g|uhysrqL+$rF&"
    "O(WW=^`*<IXeeK*i7~+_Whb2|c&fUrwxT(o!>pw=v?k>#^%2Lk+NcAqej}KyrmS)$K&L{Skg1g<^r;ab1TO=vK_g(SIVKS<0W6B8v#eViJ)*=Y39QMn*C|k_"
    "F(n`+5T__F5i)!zj;si?1|;(>F{1ygv#$rSAT9f;b}_Ip3ay!|%ODvgN~NN(Rjfy?^r*nB2d6%-88ap}(VzaMmNP7vyr*X=5~VGzaij2}M5e>8GODAeZLS#`"
    "xvNOAT%=5?5VLYA^dQ!#?J_mB0IWV6kSGVJjwvLt#U4ecAFXRB5vozO0IWK!QmE3R`jnrm#4uN^6E23T46D7OAsJ>UW2fn<=Or$tkR&>$c&IU^=cHLL7p!fN"
    "r>LNyaV2W8V<p5Wt1=81?x;>EIITq@iKHQ=OeqAY(l8(-JfTddi6DuNSTiA`kEOJr&Y~zBUZL$Y)Fhm$d#7(G-KmhT7qK#{^eLP$c_r|%K&qOov8sBm=r4(?"
    "izv9VrKnV<wWsPSHza(k%NTpD2dZ$GdnMO07OfW}xgo<Tv!-DjgQ^Q8VyvL7LMY#?aiAM8j+eh3aws3CFQrj4E+$wd9IPayY9}(C+OX^<?;`~*&xr>r%_Rq|"
    "DJin6CaDW3W~m@EY_0sMjwTo?s30<|`mLLtpDqBfYAPWd>7)>syd@T_wlP1S-JlLBI;FRygR0A^>Lf?Cgs3PfU!bEe+N!Clr=Ibs`Y6vI%&37JldD*(J|>eW"
    "A*YF^Ln=L~qpd?9m@HbUL?_an7bplPhZ-?1pelc)gd#N`2B`?FUno)`4<U{z{+3iMW+`H;C$5ApfwJMO%&?F$i>w(VVI>wO+a=~K{w9l*^s8hbFeW80Law1Q"
    ")2bsXeX+Qh3#yMEZ7DdZj3ufd<{p3>$E+bIlq3<RKq_&vqokOuoiJ3ag(zXHP^UR65Fs$JdMezj7pSVJOswOokS7zOpsKkt)2INK&XwA#jVO++6|XrcJunNb"
    "C#*h|P!K7rldQR@k2WeQo~!em-Jt2H$0=T`C88!N*s8Uo2Bonr<f5)5k}(k~e<nmKT_jbk1gSG8B@lHfLn`vD5h4MtpR7AFn6Ou(u&MzWwxrV{)vFpS=c!UD"
    "(J5ad5vDaQNGTX7j;QG<#;Q`BGplc#2q6+Rcr=|T-Jvh8Vyau8L#W{v(X0=tU!_v3Bdgb?S0f6ns->K<&8S`_X{`q-6)3{1v8JydG#>h_hb4He`m0x+mN3w$"
    "c_|+-njBxH2PvnVOdviQ#U?Z?d#N6yx+tow7_q;v%Bwq|Nhl?w|E$2XG^K7R5-6ss7OR3Ldn^(rC94@MMWN!RJf%aZ9IT_Mr>{S%m#Jx~L!)!6{i;eTdY~Y("
    "Q6`+AM6JKEo2phQl`8tFE2g8D*csp@e5{BiKqt#6mYg}NFDJXKW393((Jb^NY^gCHsjC#Kd#ahUQ<+Vifu{+qqbLzBUNC1Um7nFZA1IwL94Fc)rLpt2udTJD"
    "0W}dZ3MhfCx~T)HZ>VpmeJLxW5T?Sc#U^jDdNDpK)Tj`mKB3{P*`M60iX`)<Ypi~&%&StdAEsZRs<9ca5053X{-wCAhMj<_{i_VD!lD{51|w`LPn#L7QLtO5"
    ">ZU;_2&<qU?kLlx<0B5FIiba>1+6%!`?3J7w=`p{P$cyx$E+Hy$R&KLi!c<Z<0#oFb*-SQU#aRT8li(St0C&3dm&Y*lqqMe5v>%d{U|Fb%cvTp{-kFi;;Y9b"
    "v8#KiIHd&?Ij!ETsH`_2E+D}sx2yD_CzbCl8zTFuKdQZ?2%e&@2PMcP6r|~>h^c#_2`6%_tgIBWL#vsfTdDx8wx*4uMXc)}?kS_M{3?N`*Q3`b<E%rho~XyH"
    "I<57h%`TRmfDoRg`==iyO{wswq9qcqE30%V@2DD>_n>B<52>K3&#|eiJtnxSz_U{`a3*dgN2mm=S0etbgsgxjmaKQDW~^&1{2_g)daSh?GA8~ebfiP7b|sY@"
    "f~noAhn`Lyn5#V~7Bcm#)+r#Xk)bvyE-G;<Fs*g4mn0r5iX8ryjHv~w4X9A7YNnTx`KTGF=A)1)tto?|E3~qwUZ}1pGOYKiJSgm|yQOBQK%{dS)~p?wlB;f|"
    "*eNijBCJ5I1Gg2d;HzvgHmcXM$SF3g<E?%$E-I<3Q=mYu(kTcgXR5EMtffS%ydlP^cqgo#haeFyiL2$P)~e5{-Yq4n<*C0Vf2+kQ3Lf;W9jK-(M<+z8eXka*"
    "{3+_MohKBk!LM+jKoC`_Nh<NM@2TJ>3!uX$vnt=J$EfqFudECl!XIEQqNz=+pC@4`;;0cQ<E(iqL@AJ~GNfCkS{+!cEFCVUKQJ^XZLA8SvaR%_f1!jTL>mSv"
    "pCu}&uAVrlm#pq5Ubx96%%q7DucnBo*eH%7>!I~2kuw9SU#wy&HZAzGe=4%5ASQLGbgG0PZ>(*!ima)r%&8$MN~pRirL6lUPOIcFVXI*>TOC8G->?g;2(C)3"
    "?5MOPkgAHQ+^V!89w-T?h$^QiKCFT!ktB+!3$kQ0SD@7=1h7b{5F~mitQb<O?U)lIJS8ouk|12Be=<y|$dgDgJ0p&yqO6A?;U?~=H>tWXWTAhp<fz~$ET>JU"
    "I4L2lGbD8=1*x<qxSSR!K&=F=iL9%uYcr!LW+7cDp{hizG%1uOdmhCdkuQ_1s31Hd#wbUr;Gi=qlcYDW0i)L;siM24T_-B60WAfr3?BTdc&4(aCl#NhE*cW2"
    "LaX_z%B=gP4XeN?6{-UyN+ZCb2CZAI6|9;sbDL?apQ>veP^^ux^)Cjc1S0G)prq(8WG8hcpRT*BRH_6i5w8(3NUGEwO_8vaN37$lG$kgSF)3`OWhGuL$}M{>"
    "_6GSQxv%l6;iMTVmY?Puj;vj$=$^l<(I`5gx~bnH52f*^FCQ7GoG?qOB^nVZ3au_JNhvrqv#d6lNHJut(x|nmYARkOK&`4Y)0mAWDxX)WAS!;W53mWKM<L*;"
    "Zm7#7TC8RvK_(`s&MjW6SF0DJ)F`T|<0JsFq8P(5W~))B+$F8AzniWoiz)jZRG@LDM<MYlM<m@NMkL21B`zARc^TFwkfmxbc(FMnF_c-V&#kDex2(Y`J}KX;"
    "yeNn#A1W`dXSB_$DJTZBgRRT0ny6AFb*#pze6T$y6(rHGf2^w~l&71lAu4OG$Ew+#+9}nnr>ROX^QA~H%Bk-t;+g%X<td07q8WCgo+$&T^Pp+4gCzE(<*(GM"
    "7pqY$i=<qt53XFOjEW#Av#>p_RVTx-Fd)IHysr|cjHctMF02Bp%p>hGLZz&v`lEZS&8SkW7qma8i!XI5)v0u;%%~EoaVV=Lq_IP$UZ<+4Sgm)daiN&0<|uls"
    "Myxihs-rqA_bDT%_^^2<#U5}Q@Tvr=sH!a*<0v(&>Yg1YQ>BKef39pTmJq9@xS$%VO|0&!K`BnE@Fr*{Ris)e44m016fu3R%c5a2Hl5xvtso4h&$C#sn<4Ne"
    "1uqFS7#(ycSSR40KqO%fKq#}U<gB?UD4C%yfGZm`E++@8<F2Tzb0jIJI;FO(VknuWLnQsFfv0w><sG1>J}MBb?i2AOcP}idrlKSz1}yh3_@oh?z#_&e1g{^g"
    "5h=TrPpSQ^Q=}U-Hz53}DI}kzSRhR&Jt}S~Q81pc&??6zi>iU7%^Di4pDvS{o~44MyByRh=A(75d?o2D$*4Lg`k7iUtfh#lKsN>{b|t>3%b~cepQLM}H>|HA"
    "ouJpC9V$gB_^@_1d@eGov#c&8p{%~F@+qq^dLyW*<Ef^obf}-Mge)AYA1WfI)u%9}xhYsFcBvMrc(Gk3HZVXgOC49DL#kw`E33M$|EMOa949WVgsi0~`YHV{"
    "zN$wW*sYeVkgPncnJBiWx*r*@&8pL|dZmjV7$qg9kF4k_{2Xbi@2of|4kop#rL6Zd=q0DBX{X4kN+{Z_kE+b7Td4}GrKN5%#+d7<4y~Z2W~5rI5UlE-7$}OV"
    "2Pnp*&8Cg0s-$M9Rwu3}W2|Z^&Lr)qdm=5Tj;G$PK&eu!$(*jMBq(Vq_AO~6E+|JM?I`Ub!>5?3?kH}o;~4Rw7pFh1ZLe)CcP6%@1dwj5eWq*}Vjy%Z=q1dl"
    "Ng#ojwIc^2G_VFJ%A^%AuoBg+>#Wip*sTIIr!eCvC$1hZ8zW$?3MI@Zl^ZRpr>X)S`6w5xO(+U1zMVQQ&Z1|Kf34ytk|_P5)T~9IPpj0Y0iXjci6n5KIU#SW"
    "K&T5Zfu!fGcdo(^KPa{*E~Zr^&?NFIVJYRTDJB=IDyDOaWF<$ea;mX1JfMvz1f<=hL##inf-CDMUn$J3aHD&uJ*f<>YOFY`J+uI*kfg_?C9LVHZXoNg7Ogoe"
    "7pbnPtRZqOftIPH+AFWDXetjJg&eP}<)IZR$f@0^b1a$>Y^+Qu7_iPZ7cXR>=b&FCo2<$tl_X0m|0lqt4ywH<d#tb_`zLEDG$uSQ0Hv#+o2z*#53j2*@1;y9"
    "MKR3^vnT|uX(*kclP9dG9;`Vb3amRR(xOl=C8h8s`6wc&OsU@{5UdB8Qmp5wry=L9&!(g#i>!&NDW+GS0vpVue5igT&MA4P+$nx3fG>?Gz9Fct^`KTHh^(Eg"
    "Bc&v(3?bX9m!x+x$gFlHMyQ3PQKxYxt*id5WiU9USgjE${wYqZ*r_P1gRz*Ud8kIK8=(}f_N(l!W2SO0gP3Wma;h{g-6&EcSS*()cB*)(WvVYKT&f-&Hl-M<"
    "SE+5QVVpXvOR7gOh@m4Oz#kkS+p6uT&?K9!hOD=pN}>~t+^1j{;k0-rK_MF{Fsi_<OdWlsF0TZs1uRu4l(7w~0VRPZD5%<`6($R?gp$vs2_>wk;3gk0V62U+"
    "swN<%{;H#>YpK(yl&m7GMkTPLAE0xq(-}vk@+ioxKbhAas-|}*Ybc(mtE{-D<t+rG5U8w}e4@80;W81h?H|V}Bds;8kszil+p5W{jIEffApsJs=&FFLbFY%D"
    ")TI)ukE@`occ&Anzbcp^!6-VcE2~>4&51@H%c{hw*sKRESR-q+U=<!H$Fhv7GpxF*sj9&w7$R7x&mhRBIWdQ%9IVojYbsxrRj+%gZYXf8$0buJJ|uatyR1<t"
    "Ev#@RPn<-dwy{;LRVt&XmZ*-YHm6>zA*z<I9x=eB5if|S_^gtt->NLD4i&zxeJZA{sv=q>vx{Lcs;ZN%n<<2Z+b~Y3SEHOGl&DcDaUra$5GUHLj;xBD^eV5M"
    "3#e-<p{hiuzOVkMH6!k-(=dQ0Y^^7<ho;l1P&IX~->grp%&haP5S$?{2CaP^K&QJX+N8~^Gc9kRsHM@dTqlPnGpng6Pa_$vb+14qE~;3qdaTbW0I9p6ZK1%a"
    "4XiXN5Up9M6B`bw<f^19dKEP!0i`G@&nVxlaVQX~u_xpv2COisEUTn3RH&1y{Ht{)Bdm+9<EeP8ekqTbyQjMuF(~}7ZmhT?S0b0Lxu^TCbEZwCb*LM#{-yex"
    "ajQ_RlcYH)Nh2PhwWwC9rl+T?0VRJW1*%D^5-&)tWD@<SI<S$bQLHzss+RyEi>k(|uBZ^Jt|N`4yQ!e8k*rFsys2xV(yWK1SSVvC@2oSkwHzifz$vDwG_{PV"
    "0H=$lLaa=r2(6nfud3^;#Hr$`*C>Fi1th|y0j>@#4Xf5EP^50G#H!z<7A`(2U##OMQL3dT<SAz;?xkWXdnPrc#i`*WEhXEkY^ts$g{YIOE~E#kpdZnlEGA;4"
    "RkMko)gb;Pl`Mv<tE?!hBr3KkccCaJg{&wko~axtgDC5ygDLW)XffU*C9CHvY$#W$f~uz(R<6Jk=Pr`0k0{(G!zddi4y~~!9H`l?`yALPxu}Vzh$Km=Ftqlj"
    "=&KAW+_0`1Kcy#^N~z7PXry|lMkd8BSE$P#k1S`X7oA-($E-P>V=v%@l&V`PHLkU>$fTest|TL<imzF%Z6&rLh$*rtb*x}B#3d3To+1XMl&0mYA}VmC@+~K-"
    "_^fKIL>yQg)Tbe>bF`Bvqo8%IyQ-BaCmn9E#iv^?&a2C*87UyKLL(KeLo_a{tgHSY@F*@SbD$(6_b5FkT(HumTO@m@S+AckktCs`j;!6Pl&mJ7*rWQf4WP-Z"
    "pq;9qvZAIh=&h9~At#Tj$*f|lHKUmyH?ZfRL9CXj*DgY-za|{5WhU8`XRD2`&?49-7pm%~1}1(i-=&eP2dRmy-KyBATdFjoWvCUcV63sI+$3$S0wJWVeX6Uh"
    "kfv!Y7n+i#o~SIT!mOel1E=w>uc`nb(W|(sD=UqoxFz2wKCMQl#jEb0U#BgpSFWq4I;@i^aIFQZ<tPIrFdd#F9V&;aUZZcJLMsidzbTfhl&r0$mL9w<2&fhz"
    "1*C8!k|l|wz9=uITBo(BR4U=BRIF(ux}~0>lBifH=qUcI6{hK|IU{YTO(J`s>8KYbt*z0kPpPk}?Wi{-2c|`=v#g)6O{Al%&8fSu;TDT9X{el}kE;S9B(UG4"
    "J)~bOXda~<4JZh#qbhK$X((kNwWD((t*R-nFDt(*h^W@3l&B3OC#ZC*R;uZgsj4oiil>z?Y$DI49<#KgFRRM1cdGZMSFCBN2_z`3N2|Ig`>aPOfU8p^JF=>+"
    "Vj}yjhOCCH^d^rYsjYIX0H-9Tha9>kh_1>WvoFP_Dk(>-*BOVHEu+bt#jpn@<0z6CZl;2)j49C|%_*iZF(yDLimUE1d#RqQ-zPyQ<)C=1ldMrGRIC^x5GgDw"
    "(yz*x+a=5>KCKC)8Y*L?MV)0PN+k)Zt0W{bcpAy9X($va?-|f7O0EScI;=3XJSp(7CMxrz2&jxD3$i(+I54E6WUA(@gr&!+SQ1mOEGh=9QK<5#XreGK1&h!w"
    "A*_?B$}o4Lc%+N0h^bSm8>^zF9j#2GE1}&eb*=dxd8$#ZE37xHwx|WHa-qwsH7p0KO{`F{{Hw>PLZz~+v#j&1L!zuHw54OOvZhg_P9@nWXeSyd=%{?Gz9pq9"
    "Z6Z`Ajwwwgd8<$+!LaxyJs`3s!6+Z8ai+4TJso|dgQ#;DcBmjQ_MIE6X|L)PE~T-e6(#7T_Ny7K51z-S7cxC3*eIl|w<>b37a|_2C@03O!L6YlF_*x!@tq~7"
    "G9^8v=BdLo1Fg`fJFM}nB^c2znI^QITCR_<Nu{4E3^vIsu&i9HVXNh)@EHTFCnvJ2V<T-Kv8pbs!6;=YNvV=3KBOZYY^M#Z*Q}tNW+>L6g{vp6xSZmkD66)l"
    "RjHz~hNA`~h%j#{b11(iyfW#qhO6SSGb){)3b1*sAgoL$hO9`cYpEeEWvBkDF0D$c@21Kn*)Hy<#vTN&CMspB1RmlfF(zNE%(CgM1+B}h%AnDoU?qhwEFTms"
    "DIP7WK_%6vZ>+haq%Gd3K&c(3)2d0R!m8RQ86LEzmMDy;bf8_V>nyV|>@3eH&Z*k09I2+PWUAyZbtz@6h$Va}K`O2=iZI|CPbw*@L8?+TuNoJq*{{4UXfH`A"
    "qp4^yWGU<=?4Y})MXK1US*K5!^{eTq7p%UbVWyEQ>a4D)y`ImhcNJAC;G#MpGOU5E^%xYduc%e0i!ffRi>xG_7OaA!=_*{Qq#)0%uc22gMX1cAq9{e4L9!#P"
    "DXo8`BBdCuub>;L=^zZOD<z+$`68l@cQpL0wk?IM3#u}whO7y#)SSep_%W6wR3yx!-ll>nrmR9RQXnufA|dmk2q=ZLN~wY<1vZu({E;sqbgcO*XR6+)^dvr{"
    "?U}<B-XU8h6|oO8Z82!6^{6hZKBQwPe5rCT&!wBA>LX{Xn5UUBJ+AGnj}7#!<erQyR3i14a<GiBb}--^`Yf)gCaHTUX(!OC{;LhF44@3H8!6JN2Ol6Uy0Evc"
    "52{qBzbdt<#Hf#`5*ZGmh#YIJZmWo?kD&snRWZdT2PL*L-K_B>o-I2m`X?44&8|zZIIAA193)RAIge$nC@6U$svlz}NvE`=&n5(|-l|t8vLyPaPBhP`uPBA6"
    "c_CP-`W<(rNGUC+lCbis9H{@QoUPxWNg_co;H)3379v)qRU`?qjid&rFQ*i&0jvU~9GZWq9j$k)KA@E$DYFwPXDYua0x8Tgb~4(a1*r5U<((O=Ql4R<*&Spl"
    "t*Bb9Gp8~$^q?B3Od`20CL)L>HmQQE=&YTqr7QU<&oE1uSsMKxx}bQh*rX?}UaU2!YN&y$o2+24+^xheHLYbSZ7sqhFQDlhX{kpgaikKjcByNlLMF_mU>l(%"
    "2%>JL;Uk}*V<?oRnXEV^elnP$RI56$bR~nRF)vf2jH09`tfz~pgPm)zbtoyVJtX8O9h>!}k}kX=-mOEZp`{NcDUKqa=&RGLHLsZ@POO|K1RK5~yeQQoeXBpQ"
    "IGyq*>#FdnfvCWwWhmJl@f;wm+N@5V%bo<Pq$Q@Kelf_YIH`jq@177G3oVnSv#iCXz@(rjxT)hF5~!`Lo2)FN5T)ob6|V%WW~q%W#w4C61*jFMO|bB$Ik3E`"
    "s57glrl=|)-<`}UrzIb(Kdae}+a*7(x*jmGyR;&y+9`CbPOz;g0i+$M9HSf|gQdBzcbDNTGbvT2KQDT$K&-GTStR+WFEF{M)2OqkRjU*&1*s3P#i~202ciwG"
    "Tcvv^>8g{gjjTSX45@-2?5UEe>LpR2@F_W{R;9owTBdZPL8fw~i=x^j)U3=JZ>cFILMQ<#o2h~%Z=c$;ps3g<za85xD<;&bGA`_;jjH{kL?nSEqou4UQ>l-r"
    "IIU?R)ufyy&!D9*=&nMhXC_K0K^zgKTc0~Dt|!!~$Ep>jXDaY5xHB%PJgh%4@u5>GLMB%vCb0)EUnmcopD^O3E2*TTQXvej$0$s#R;i{9cc{;(N36rB{;aW|"
    "D4%YqeXbj-wy25{sVIM@uapX<nwqk#rl+2%IWKdpuqD1Q<)ziBh@0=I5Um2O!?T?&?xZWI?I>xaL#ctV6DEJGn<ap#X{RC}x2o47F(LRQ{h<pau`M*LOrTJp"
    "qACBYTp^yN3my|BY_yD}0j)<Q+^3tU7N#$wRvb?jlc_x+Sfh<9im8evr7m-*^r^(EJE;REP@%7;60LO{3Z#^*!WTxOK(TNxdnvD|!l?_a*sT_-2CeEOuAfsV"
    "(5l|3MI<O73%5|Ge;Q{lmaL5-Mk%Zqu^FYT?V?7kxvTc503359$Ru^BucW`KHYgJxOr{X3Ii*^$#jsx~zA0EKTC6Z7rmQur2qs>YDy$Kt#-3yz2N{T~Iv~lc"
    ")hK|Y{;Y(aJEb<H8lb7HOswCiiJMz6U!|9smZ{pNg{T^+BCKAk%_*}k4yi&VcCM)?z$Y0bye&tpQ=u6q8X9Y>L8|d6fFz$FH!-=U=Ba|HuPDK+6PRP6r6nw|"
    "WF{x4Nu(30x1|}X=&nYZSgJT2<|xw`G9llrNF|A?)~FY)!6e|QoGfOpf~+~D@vJtfP_6$ZJF9)DyeWIE^BQO+TdUr#$g#_*ORP{aCzf!n`KGZX(yV$cC@y!b"
    "bFssvMJYF}lAFz=93-Z&{}_Iyi=6QoLaFO1!Z5HX5+x!iyRcWJha{mS9<5!d_#w=x6075}P#Z|3PcIaw4;&0DTPY7EsVShOMkbReFfI5P^Cg!skfbdfN-j9B"
    "ca)2)1E~t4$fIyBys0Iv(WKy)<g6?wyDd2&rzqVh#;GEtAS&3b5v-o3KCSkuEFcA}=qM1XG^ui$8yAQ$F03RN!XA?*#H*mG#;k~>wy1I_BCWrt-K&MGv?#G8"
    "L#%<Uxh9^L(jfIK*sHCk=BM(kORRsWl^tTI4y?$lxhVdsp^&yB60o}-1eAxdW~aU&f~>=<)~>%K_oA>QuCax#T&M~l#HyaD<D~+seV?i%lB{*4Zz3Tm`zb-O"
    "=P3!O*06mlV5}l3WUPFuDkpQS;3EFC)*`biG%Ob;C8!QDiz#p_Vy!O|53GwHpRnk#Z6GhG^Pl9aq^>xy-6aL91gtKdqA7bSr>xVe%dDv-v8h$55+L`c=&b`N"
    "XCh{*>Z+NcajBi5Zm_4T{V05@2be&ukgH6n9H`-?TPh2n45J<><g8JsdoYG6N~}bw!>l<U4XZt>EGHuzOtdAfgsAnSd$7H%Rw=nD;VB#`P9(7>{iB_&L8$?v"
    "wkb&{TOnJeTdmnB_N6N;U?korAEdIV53iRpl`beDTBEHIi6Dog7NnM_(5F%)uPCLhnIpifVkxDqi>-mBps0?fCLk}Vx1qJ8uOJ|;6|Lc}dXr%w>>&3haF(~F"
    "BB<}Ac`1e|s;J<pP$v5#<t%U`L#u`qTBp^Z8Lr=-y{a4|=d2(j#3pMo>zgvI5v9GNE+-5q;VM@UQZ5s%lB!jhl`8t7vZ75T>a+(Ni>z9!I<2Q6^r>?npD6UK"
    "%qCN)uB%V7XsbLVZY&F+6{$+91gR*fW~@J{<)tJicB4nFrXt*vft@-tXQ<PxQ5cb|pRNEU8>n}%nI=yfwkV6O8>gT!aICDJf1rmhj4J%CJ|=~#`>)TiyPyT7"
    "PcRCs_#BI=$f+hOvMMjIU7=m8h$$khKCId?8kkL`{Hd&|C#^;)q$Mk$OQlgEE+aj#_o^?YA0X4D@v6z6W*|<k<|NlB9IF~B!>n?utuJvbsUv5yDJuOa)~_J2"
    "XQ#I%`l?YWzob>HUndN$KCX8tsU(o8=A=I*0kN^C$EDXOZ79Vj<f{Iu)Ty7I5gxxJJ*gb3My!r4q^moy91#pGIH>2TqpY7NX{>RiDy(0pQz@jVS*YNbIH}{R"
    "{wok9`JTk795NTLIj@GQouPIogsms4Tp?wzi>zBA*PUvMlOg3N(5!K)za|5#jj6vcxuI9AEwA#iPayiL5jJqFbf=!Hej_lbP#o2$X(`F6`l}PCjHp+zgRD_0"
    "vZ-*7KdBre@hBv$btq&gc&0U~G9527j;ll@ma$W=Whx!DP$>Yc`6$kkgeHZlGcn7kjU^wf?3UE2`LWNgaI3(cA}YJAmMA!+$E&ibZLGzk$tDb$5-OUg>MWY9"
    "5v`3ScqlL+Agp5^EU-1Jzn4L$NvSQT*&U=Q^Qb~B?I?jHoUC9cCMa>LcrG#|tERW6(X4%(#Hos?ajD^|gD5eq{j0O6Ixc}KeXJ|2->MO;n3~ckR;axw&8cM|"
    "p(p#RPpmSn<S((Pt*nzVcc2y}<gBKtTCWi@#V|K0%rP4(uAclAfvSwAwkrE4{3<dcTp?c_MyIZ=05SwG<E+sgStP|MZL5E(Hz$LrN1phqRT?cb_N7xDx+bNk"
    "m7HgxN2@lKn<b^Dn5<+ZOEh*cMkpXI0w`dgj4fxJN+TqxP$(B7TByM@N~Oe=xv1BhkE$V?0x(&uF{1pdeW({4B&Z*%N}XmN3AanEd8_Rs2&TxY8>pVBxv51m"
    "ud6#F-XsODGpFVxY9m6bA}MU3nX6}<&m`5Um?g}tiY$htIH?Y(Qz^hP0<El^3MQAOdal%@M=78#&m-!q1)@wDm8n}V5HMq@k|G=~K`5!KG@g^CeXE%-Z!oN*"
    "vn~`aAQ_{m?<n~w$*cpgWUJb&v8+O)#jIE@MzVOJXr-ek?W(_`izxrA60F)K5~z5mDW`oRx2ZX*U8PK+kEl5@I<2)SR41aVTdd8i(<1{hk)9MRMXEBW!!0_l"
    "=Oh%XS0!Sk7bhz;3L+9Hqpd-x5h(T~k+UHrA20^5vZu!?XsnE<H6{S9C9?e&N2n&PajI&lMk#-+1FVa!r5V$n6055+KqwBZa4~WsSEk9J*(iIgQlh7*XeS;i"
    "`z{f!ou&DxU$P1|t|!=~)+qa{5vfh2gsg9@o2ZGYza!TwK_(<B0j!Utk*U<OHK?klGOEO-Tp>uYY%|>^AF$h~{wTzw#UMhd<DDa_4=J1_H>6yl&aB=n{H;~3"
    "$)DmQFenEojjACktE@{XESRdP&!FG2Q7PCVP_Wgj&ZJBz)vK=~aIxhEeX1EGA+feKk|>C(A*{hD@G-lhZLD*s8LN_|&Z0XqdMF&7QI4;xYNscnsI#Rhbf2QC"
    "ET$zOR4A^j)vO+>K`@*o?W@|EORC%{nyS|<wWoWm;HjUh+N=Yw=ATT3Yp~xY1dRY7rYF&<!>Kf?{-YzS*r9+YOs$WsEH6|h=Bailh^#23$*h&7+aT+;IjRpR"
    "R;#V287cxXcCsy}-lmPP_@o6hNFs}+Sgma->7$mb0kKl4pQ(SSLak7xK&XVQM<@oYpsBj59;zHM^D8tj9wqA}nIsXSPph({aGxZgrzEhb&?!nJy{HHzIxx7b"
    "1S1S5hAL_&+A-RsD-9l{*smclcN==H2&gly_A&mi0ICuRH>$FzL#@FwiXlR+g{(fP87XF^ud$J;Z7Y$io|6Nm9IPLuN2nsJIW%x7xU0jg=c%@qEGYghL#)y-"
    "YbJTDNGBe!y{jc6t|Yab9jD5u38ZSMr<He=E-Ahs*02zx2p8HNeWq|RS)+y}qpY^57@2ybnx#gxX{5O+87hDpV<3j2G%fxkAF3%a_Nm4w2Pt@~wy^LZ881L6"
    "xU6NQ-6t5Pys3jL>?jYeJEOp<b*urZ8K~?m#jCs-d8ZYo45#X$mY&TZJ{aU6A*nH_d!=<O*CV8(j}8H<$tk9)eXI>C2B~nS;;dvP-XTk=qo<FYxEr9J1*na!"
    "WvuNZU93K>iX2-r=&7$Lt*Yy*H6r?_$FR4n%Ph90lpcJm`KzR)@2o+rgfpkAktols<EQ4SU8xT)b*IrQ0;ho|@T?oDQ>%g|6fys)?yM)N!mLuF!=^B;gC>zF"
    "1}a<#R;e#2xT6Iz(j|JLXe#(8A+G7F)h3KCvMA%8&m-}uE2;^p6E9t)qo^+>K$q?xRwk*XwyyE9$Eu&C(JcKc@1?b=1*bcxX(g7ZH6qL<&LZBX+bH#_T`@PX"
    "RU4YCJtHNi8L0%NE~uKK#jNYA<Ee$MxEu&3os~tdd@4Jl)~8LV-KD^+W+LXQJ*Ek<Os)Sg=c-#7Z?TfA=qc(SVxW^KW}!!@Kd2TdRjL84PbL(p?WyFc5~_nN"
    ")}bjAs-xd06qxfT`6hI!SSc2(_N+=M@vIgsIH*-H@F>8kSd_e>T^K~CBq&On%&1~1tSI*>qNcK@V<V|3&a6HtHmMJ(F|3;`>ZKN$HLd=pBp|UJ(yU}K1fYki"
    "d82o$G$X~Yc`zKU8X<x$ps8Z4JFJ?KL9PNFx2i;_`!Dz|o*r7Q@~B6s7nBUHLaN#*jwXsAX&6DUdaz=kTp_k40w4h%h^x9JJSIIQxu?OLua-2hA|W^<H>HXo"
    "(JF?qgepiSpe@QE1g&AIk}jbwrKr;^tEobw_bREcD6N1b-KEnf+pB9cFseo=BcSA{RjJt}aHlSsI-aAhP$hM%*{e1vbRa6JAu9B#B^`~W*{egV_aIX<H>~g_"
    "Wvf0LyD9c2qpUBeQn9O|RjBDDIV1k6LnLk~wyb0)4KQq-2OaRJ@-T6w`>x|C*rYlrMXZ7)L6`|LyQX|29;wHy|Eb_G{iVsNb|mg8ajYLG9~4g~6|l^+xGnvp"
    "fw2;%iL6GS7^Ms-ekXmd=%yo{!kzA{;3x*Lza?ZW44guvX)s(W1Q(Vlohhaxi6$JZd!2!%^ciNUGBCre0IOS}UMfQ-7p?}N?WHcPs;O?R7#jjDTOn5^MKV~f"
    "l^J;;!6@jfQYAep465*~0<6EQ^ru25kR~aS0jvY4|Ejd3iWq~el&s09vM@>^%cte6XP_9Jx2aStaU~zBx2f_dLL;Cn)TrC56{%;RL>#6hk0=VNBcidUyeP(@"
    "|E<8K0;ff%vo2XA%^^u6o+iSn=cM(h@uw0g*sKz)<eJSR-K+kjxGu}8KdfaheymF^You!>d#DvKR43u9HnAQvGA4Maud1@FR;mmaX{qn1Qy<YFeypG-^saq0"
    "qm~@2nyc|BA1I)!ex~*&|ExW%rKYE<%cR+xnkk1R#*Q?uLLa}PounHk@Tiz1n=N)5EF_>U!zv3XTrDrJMW_~sS}3fjMXZo8Q>@df&ZM=XpeQIFwl!`b9xl_U"
    "mmSTkF)7d}P#o&4EG_A*<*DPS&n7UeZL0w;`l(VbHYx0@$*jk*2p#z&h%lw9`=&js91+VZ4VYl2X&4%-$S$L+6(=$%J10ajlqNqRS}9s1lqK}6NU5SOAgIf#"
    "qooa|->LzzBB!DZXq%Tb5FzQXsh5+iOs}S;$u8lh2(C^sizrvA3nw+LHmAX)nW`)$VXCPluc`;KHM2u0U8%;Oq9`4zmL&$O$s0&1e<#(gYbl{IIH&+5v?bZC"
    "JD-Rpj4GR|X(FMjtf$+jQmAmIl&dB!)hT_fWw3D~5vgUR3nrr<@2n>=6{PB^qpX*u$0_isdoa~0l`3<sg(X+16Q(z<eW=$chP0}z69*iqH7LQPPO7ykD3mF&"
    "IH`0cRjDT}wj30!e=OXlk(q`k60Eq5+9yt@(W||zi>kb;B%qY6pQed2qcN(g2c_*Lx2?6CznH8q)FnM1KC3tvN2KtsE1HogccacN4X6>V;;D$Mn4`<63MhJ@"
    "NEQpG|C`z*?jeV&gC%&STBKd4E+;vyo}t(;{UnMhtR!+OU$G3SMH{iF0<BJ|^rTUcBB@m#g(|x!yrMUuUl_tJyqbR;urK!|nX3?~rY#b&ex)5LRw~@7tFEV{"
    "=B%C-Fr;pxTc-OOT_WQsf~X=QjwE-VZmTt`ZKU|HQm446u&3sqVy4)pgR~K++^hhs<s>7lW~zy@)g>dVm7sqo#3W;>a2+C`(XalU#~}(Ta;(p&ohHR1Nt79?"
    "9Tf4Z;ij`79;iF7DXB87SEB{0nIm->lcP?k60Ghh{i=kl>l-O4u_w4EIVTV<ETlKAKdd__kFSxg>?yUYDysl5N~Er;9j4QuGOEY0m#oJkDy*X*Y^-%JLaanF"
    "7_FzIsiw~*ha_j8i>CS*EUH<Y?WxhI?HX*WEhR*(te=u3q9+q6a-&fwx+x;94l7M1F(}a~+ofNrkuXoE4I~z-Qz*otWS<K&ETbAJP_CM#)1D-$tEJT@Z81!w"
    "Dy9dV#;Fn?)T>P>e6MV&(yLG?o~_a(=cOJfLZsZUvW3eg*sL`yim1M#0w2JucPRL%f2_Ema;rcoLZk?xD=femr6`G~I<KWN6{s90yrmze7AlFX9ITS4k}1(A"
    "FsUZ2Or4sjlqvL{kfXGz4JQPxv#F*g5vh<b8L;FfpdsNbT$cl=-Kk+Hz#H(W<D{k&9;i8>(IL?)4XKkQ<Df~boUF{K&nOJ0WUK%mKcKFuE30&@ktnFFK`274"
    "I;h&O38n*{)H6wxOew%9pe0%+N~{bh@Ty;_;2v$Sm#MChn5*s~e<-r0wWyh*(W^-(KBo*GB&=g8W-xvb&>a*Rs38s^I;BA<RxMU04I}NTi>L#qvLNs+i6yTt"
    "ogqT1>><W3J*q^l1umo`hM~!<r7B{nov1#oZL4r27peCqLaEax^(axKlCbltj;hBg;v@>J)*I6+`Jja<oCtBOb}7!SS1}H(!zqiff~1Bm-l3u-U#Kp)uC1;p"
    "@1kokhpaNKN~~V2)gW81_$S1s(x}-Vs-(=YgE4L{UnGhqY@JA`d8r8`aVT7@OCz<YF(@&sPaxH(nX}5Nmmi?5<0FC{F|au(L#<IMd@4+^cOQ%}B_I2&n6nS6"
    "UaVKF!YGWXl&X0t@+f{NC9ZR+0;jDbyDX=v)uZ+(sjVBMJd;HxUL^ae)h!RHX(r*UhN{q@!5PXVvZ&iLj2=R)C8i&&<{efctSwq6)SSd0f}P)<%&KjyZzwdY"
    "daSe~GAZ1wMlU3+%Br5L9;{iX9H-^0MJ3cU)+mgqE31X8P^4Kiv9T+ruPELsekr7-d?kgdPp$v0M=+%%ud1}0#;p3O1gmGNA*>3n^{Iy_T&duyGp&y=xw5UV"
    "_$6p4YcZ}AnJ0H7J{YB}+N`3kk||LqS1RqG_%9SDktwMvda4nfuBq&->8AFoB{9yhSD@mn^Qp)swK9dTu&R-)ODFuR)~cql7Ofbc&8;<{ovi&RA1&mo_Nkq!"
    "cPUz_%_w`RJ*q0C+%S!x*`?=|Iv7{0b|jA~j-manlOM#X*Q~y?g`Ops^R(cdVJgk3xgl|>iy$VP#H&@SrY>5nz@wm@(k_ZHe=z>3_Z);A0;|rbi6Bg&W}qRe"
    "QzcrbGAiyc%`PpXpR5e9AD~n;jI6LIimJc1X|NosVl=)blP4V})2byYQ>vz}Qm6SH_9)3EF0FvDc`7|I)FJe$a4=D-=odQ}4<rJpt*m>lg{)e(UL69gzpgE;"
    "Mv|Mb3MwKfU!u__Sgcv6&8kJLQK2X_k1AiR@3i!$-z3$jX{^w!(4JtZ(kR`i*(8uB3Z=d#Q!cP6&97vu6(xeKuB^T%ji_TIo-dKBMymX*D=BU%(k0<AX(B?K"
    "siotn!>rP$nyI&-MKGHm{3=o*Q>xvZn5kQ=+Nen=lQ2Xb$0uJSVXW+^HyqfiEGC~N<*kw>rln>qwXAn1XR6_+VXH1Hv@lnt#3<1<@T_mHvLqv|0kE;E;x6{8"
    "P&U{u>8#PDc_|_&kgLL~D4c~Tl_(FZ<DsD`(W_siz@~Go=PQq^|0YSSim93*L9IfopQu?eVW>~1#weYpULlz>!mK(aMy-yhrL6F%5imoXSR!$x;tMIK9WLIi"
    "L#scmt0ROVTPZIo-l;quNv>NaFD2Wop)pb_M5I5g{HwVj*&m*yiK=cXlC<zBxFLR{fFyb;Bb3t`CMTw|hoR4`$E(IHm?Pq>Nhc5>DW_$qk0~RW^r`G95Uiu1"
    "G%&v-?IzW!fT@o&fiRn>o2%8V3#xCSXDR9|4<tM&FD5x8fT@l#t1Aj4C84)3kta_Y5h`e`R<5`%87VoeBQDS@YN!Gtj-;R-g{+XJSg4{X#3bUWz8XZSge9vp"
    "RVSINOC<6r60Ml3At4MXG$qZa)u}@<rkGW%t}fWD6en=9+^k8b)+Jyc6{%;dBrj~F(IXMERIHz@HY^gbCat8UZ=rP}S}8#$KB~g1<ezq_aj2fFa4}+@^e_II"
    "FR7I((yI8SY^ejMG_7VR-6eah3M8#28>C$*0Ic07g(&x>1*)qs0H{c+2^@naSF3?3IUtlOET{P;yCWc~Y9_j>YN<0LGo(Q>H7pk?ohgo&<E*w6YN*dH0jwk_"
    "TcVt*8=LShg`vYBS*3lh`K+8RU92ghdacZ^=PiG#Mkfv>ZL91j`l_R>UZ~x!E{%Pn`>3TEFQp(cE~bT_{jAv{1F?&&ES#?;H6C!OK&`&5ODmqLudC9l%qT-4"
    "g`p`h6(wVvcCHU7)+Gh3OfUv6hN_aSmZJk5lQa0PZYM=5-Jz<d)Tbh|r>&M9rmPSsvZC4<1F?RpB`*`7xT`ZLT_*IYNhv?6KC-qLFs)%3<*O>KWUPI$Q<`S2"
    "=&Z`9`>4mS>nY5pRjaNhttlR;NGC@ow<HxL^sCt^n=Ak*SE%W%ps74Ge=VM?LYp_HAFe;FshktCYM1`3S)&mt3MUq+?<iQQ<EkMh6(QFyhpS8?Cb817ATZ`7"
    ">oM{%3#~?-(xrAJt{@z+I;<C~>Z%i{x~Q6@N2npL&ZiZrjhLLOkENKX1ge;+oh6X0c&kdRiY7uILa>!3U8q*F#i66A6f6Uu_pGL-*r=qhz94b1psG?S>#d5f"
    "MXU`ZTBeq&x1|*^o~-{Nza#gl7N9gJeyB02%Q4ceZ>!6yE~hcA1SsJtzpQT|`KRX|xF<uc(j|bTLn&@7`X>^ikfE?8e5Y|8JTgb9N1y7TDI^(?)~xTW@u-ND"
    "da!1!5vEBgM5+cYn=Z2`(uqW=n5X0<)v5h4t)%=Z2%cZ5fF9y16SU^3`>HOnMW&Fixt0U1e6KvSX(<mQaIAl-@~K27GNq-Zh9Wqp4I%oeBB<mh2PUs6hp_>&"
    "OsVFqQ!*?hoTMSEmZ!U{JtgC;OCcpIbE{?{2p-+4kScPh+!<q=za2!RRw<z(DzkPlDy@ntPa{yNpRVGmr>lFO`>VXD_NT<ITozj?Bdil7gsgU~4jbRBzq7#}"
    "0i-Xi{3&y(WvLD&N-(di{j9j7W~`U1cdUyoy&-6?5RPdmWU9@t!>Qn*YOOq<R47@daH<+9m8=9LQ74kAys>W{?joeCiZCLirzkEc<fxIX&ZrnC+N|;<aIDoK"
    "x}#sM-706DTdZcIQXHkC#jNBkx2iXwe6E10cCg*34>1F+)}(KrHJDMXjwZgT%qoGX4yl5sL8IC$BOuDG$R&iNe<_ruC9I~VjwEO$xSTPoE~qZ7*(EWa)+Qq+"
    "=c#(70jhDVnyjWG_9(!sIja1#<saRwP^s9d1g<WxW*$bV4kaS2swq{f+pIOMC#;yPXQT$JtE_^hmZ&Hw{G~yxEU50Lc`EX%C7i6Q|D`youdE9r7NzT>u&RJ9"
    "VXWw?606#>pQf!JudSA--ktxc%P6QS9VgJGuBGsxyskzfd#K8+r={Dn6sfKx_9WJyH>yjhYN%GQSRnByZzSm`1FD)FW3&3BA*rA%m8nu4<Cw>!*s7MQ9i=Cv"
    "xG3r=gRBN5ks2r{?wbg&p_=5WX`fuIXQ~9Rxg<3x7b)+l;wk1NV5ZL~R+vJnJt?f6X{>oJ%pfKxt1l{~Rw_*(7^vnShqCY~mLT~lj4Hsc&Z3Smyrc@IAuwpK"
    "|C@cOz?lQ9BcP0-4z1ItNTaT(0IWA2pf1^}Ri+{-yC?pty{u@Yh9M0g(=RxrDkuu8Zy6FKt)nC;HXvLrO{Y4kC?;2~`>CO(44h`EFC4`n`KVs0ZJsD0kfy?{"
    "6|VrR2&hyk!YV8(hNUzrHl@WVEv{82sH^`iHmbHL38mYsIw}CE1|v(QRv?P51SZ%ao2<B|>ZuPjN~{Q`Nu^~bUaStS$tCWqzpAJyDJ!+4j3kw;nkXDGF|Ea;"
    "PN*WN5H63U0;rc9L#2xyf~V=MP^eI=>#Xdi>8Zr3PNkPDR3}p=wkz7JzbEddX|M+@d#B}=!6?D0fG&Bc;H-V2yR6SC8KeCw=!MLtV6C<&;iXNgu&M4S5-RPg"
    ")+Ldu_@ry7)*qy-q^u^S>8x(6b0)zV(I_#mcqUq~IjpIyyrRvo=p)~#BPP+T(4Y4wV<Z}@x2OiH3abUGI~zYIT%;eGf|fKeo2*5tm8u%6ZLOA}38(g$tR>i}"
    "#Hd-FSRhp`7PV!q+oe9R;HfgH)TCXkm#XovC8zkJc`i_}iL75HU8<#@nydq?E3CmN`ze5<Z>V@HF07ldL!9oYd#Gii)~M2`=A?ukE~N&qF(Ab(ZK!9MO(#>V"
    "x+nZC1u0dmTCA@rqo4GvS(R6?(<a}v4Xkdb)vaK#;-#Ia;;OT(l9o#@Q<|Y5Lak|<51$MtoT}%fo36AehbUMoWhxz~>#La&TC=Gj0IYT-4IxpizpF{1pr59%"
    "z9+n&?yUEy^`Sql>7k>iiK=p}3Zf9AXRQ&eNFiS-d9OpL)TfUepONq_f+(%2-Kegj_@+N8#v*R7N~n@4`kzLpfF8Fp$}B~#nWtf_c&cqLqA543{H?sOZ7=Dp"
    "@-1vEhov8!52$6N#wjqYE2(HC-6veE@2Ipha~QcWtEO_Oiz{-bRVZ;O{j05|pdihrBCD&Ww5A^@Q7b4L4W4?cs}vU-pDkaV6C?Gi_$WQ1gdoSTFDGIhNGZ3j"
    "!Y4DPXQt37O02&oIi{{C1+GD<q$oqGTcmFxQ7+S|6QbRwD5{L5W2dDU=NQ)?0H=7Xu&rAqbExtsccdMt-K=k{#H91AY9<<{Br?XR3?<y5ysBxaFsO|v0i@<1"
    "8mP}F5GjAE1gvK@8z}s$RjmH3W~@A>3L^U{;;NdcwyL<E5~Px+D6EVqJ0|QUQW<rqZzzqUHn3~5cC51~7qPw^rl<*{tgN*t^bhT&cc=EBNURYlG^V4IR;RG8"
    "j;IN%&9D$2x~#aR@umkU{Hq_I`>4gUZm41@*(DdL37UkZqnFgBlQ69$)Fb#QE3gMKRHzCt0Vs#6xg7kbTB^CM^{byDZ>FFyTqV<^q#Vg3OcRkME3joIr!9yh"
    "EUc_0nS{lwnJG%CJS%IYf)~!FbRoE`uO!4NKB+S&$fba+%q3E=N~}(&O08-td8#%i^d@N{2qcuMd8*y2P@!Cw#3{)kA*3@UAFQ7skgRGZsvu{m(WTk0Vyq;o"
    "haq4dpsQZ0&a!AJ%d7OVnjkkWkeP9p1hMwJRy6CVAg$mfC@l4<La7`j*(lx}eJZ6QW+}2P-lsaW1SxtisU)MObT7FZBBN6&(V=K6j3`hkoT!*EZ5~^n%d>5)"
    "g(wy)o2wwH(4$?X)2tMy2(0)qkf<s!N}|=MiZleR&?bQ-tEJ5tajXz6RIE9lCnfSJ46G_4kF5<LOe{01dZ>dXQK*!s?kCcz_$<yN&neL=0IDjj=ODQ-m#62S"
    "wJ6$=2B#q}AsCJxt*cQe)TQ|lUL?ONl&T%9tf*uk_cC&$#Hj|Y5ilV%J2VEUu&KBV1t2~sL8*2vR;unOOP~U+S0*L2gRu^+mZ)Vc1|trwF(cI_(j+1=o0s0J"
    "Wh?SADy^6y!K_QDkgV}26Rhd0uB=lfv8B+lJ27RaA(_sq4>DS%y&Qrnt|_ah)u}bG8LRE9$EoD3W*8E#qNpmZq9-IIYO+A51D5k7nJM+LHzhYLo+)IkC>`Fb"
    "j-0BT8!6)_oQ0P$>ZRSOTBxn5Gp(zrCMA*`S0OBvR4EZ8xu^=QCnXOht~7t9R3M0}C!z4Ei4LNk+^oN@QyV3$3aiT_?kPW}&oBZiB_u+vZletnqN%j1vZLXt"
    "dn>uCl_^=R_%l<t3oeqOR4NZ8V6A<r2q&$vwJ94TS0qs@xF2k)hnrZexF_l}9jjld?I|Cr_NfmrV<$$SDYj2A!K^|j2&V5U#i^~O!=>91WuHl`(WwrwYB5_c"
    "?5V@0-Y5tt>zK!@s-4xPh^!^9GbJS}tte2RxiJ*3D6A<n=A^NqC#b8YGo{d>1EyRvS0chPnyPdt4mD`44k=Hk(kLUNsV4p|#;jr|=pd)56(&2ZHnBCPj4T7J"
    "rmVlL${${(*{MUM(JNjh7$!Wa+NyOVyCvN*G$^~Rm8^m!2_7=DRjg*H@H8tO|0o-#oUFE_E~{9o$f=pDnz3D~KPgY1hb$N|8yy#{(xeQhMiy!)4W}?IZYnA$"
    "wx(mJASl|j)3YV0XeEL!RH!Ai3#`p6KP>__^06Hv9;~%5#;B>RL#s3?6Qk0gMXbChbDt}yJS!Y0AhB_<w4C0mYOI2)E+m|$cOBX$cO18{K`alfKc=B2TbT|b"
    "WtfIANS$-3dMHPyA+4n-c&QJqhN<*0bgVg^!Lz2P(I{q^;i@g9BA`YxP#&uqYOCZX`l;e1e6X9PHLioPb}39N*{BXEou-JalBV~o;3(;;MXSK82`FJG7liUI"
    "2%(y*cpd4qHXJ>yskYpyE-K3-W*^ZbZK!dq)SyDFaiTXLZL8p_^De!*uq-Yr<PvD6N}oWf4y<M^*(L%am!rldjwQG;{HkB7Iw{>R3n2n7wI($t=q?m6%PjC5"
    "YbWb0M=3!n45>vTIw`8CPagLq-lmWzvZJM@HY`;!*DTDS$*tq4G^OGw94D=$!l}Kco~ZaS;36}d{5EK?%dA>10jV4$`>c$t87R-EtuT11@Q&0jS*V;GhAxdN"
    "DW$WgnJ9Ot$EZmzo+Z;K0+=WyaiMao3^K~BaxLyJQ6P*cFRT%(mLu*d1u&2%MJ2c;W2t;4B`Mo6=8{06)hY8N-6h|tbf`Y7jw_X`qLRNIPbfR7`JjBMWvQen"
    "2sC}H9-(ij4lLOzDJN2)?k2^j5FDzep{w$-Ijp1=)v4gCoU7-r2^e*)IVdwNK^|={&>+#PN~>BikS}DZ-mTFiG${%xfhpH3C#-g<5vxw7eW>@Gz$AdIjxFLR"
    "{i_rx)v`pO<t4bR=`7={rYP&2D6O=ulBvV2mnBH9{HlI2QYcd$uc_H5=BW4@h^-(rzO3gnmngv`H!o(ZkQgPb%&Oig2`KEeD5L@;53J!R>Y@{?B_K1Z5;M3b"
    "TCC5k3@ZL2<{lOx-L`Kj@v8r+0-<9gCMi~~wW)+N#UyViEvwKVj;VqsY_!OxMkM*H^Pi?AJt>K+peT?f?63lwX{_p=XDmInd8B2g;HfsF9IOkdB(0+@(iOuf"
    "U#ajN7AglIN-21nNvous^dRIU=Byg52q@C8jjr;YUodH{xu$j+GATi+iK(g~B&_)+38|Z+awg!Ue67E*HK)j^tgV41DkF_3JRdkF5T|LexGa7xDXOfgG^`z>"
    "6Dy*vZYaU39xhfSr=U?G3atIL`zKMXk*S6$0=3hx5v%{CNvc<*G@w2%dXbW&3M_FatflU(`>&#;Xs8_+RHfvq0j%w*{iu?vC!=zsNu~EE5FV@|G^Ai8<{Qm0"
    "51!tW3l*lV60Df29xWEFbSO`z{+=VKAgG9`8zz9O%_Th|>8x_BwJD&r9<j_Q+p8@f1f*rCB&=#EFsdLaRiz9g!=<Dx_o(ozv?bRrgsEnyX(5Xymayuy$2DiG"
    "EV2Wuf2gsknV`O^<*Sse;i>(s&n4icVI~kPx-G9QsjRf6q%E<iRI3Xq*s0H|ye2EAHl{VK9x3UmJgM`j(V96oI;{St1~3$@b*dt$fHQ?I?Wtp|;U2arm^zNG"
    "!>fg@+n(vGkgTP%{U`^itf$YcGpPqE12E1hH>=gIFRb_^Ev2riTB^AxpD1}HEGEn(Y^esVF)A9RWu@7$2dug!SE~%F8>N)1Co4uO->ML+x~SHwlB|>+$f>)m"
    "5Hzo;4<|CFNwR}G{WXFrgRDR&L#Hw*@TSqLAti1k<RnFzj;i4?@-UH<lc2*b_o)yqz@GdZt0|x`ps|0eDy~g5WuaN7rXy3N-X$2QA*hZa^s3UT)vKg0qch?+"
    "Td3NlovzlPtE@dLPpI0VZ>VS@T$yAnm#kT>!!u2*EvVYB6QKaAB{U->=OqoRj4$9YOss^mv#VVwMlAcQ&?QKz`zN@psH_4lJE=V@m#76OcBN*cJ1~c(95SjV"
    "q$$;<jVkLMjI2hiC9oQ+{-=woVyYvjl%_$i+^j&dL?_UzJ}IL!RF)1T2s9WedaPEdPbj#gyqoE!@S;keDK^EYL8#@M1u507CY{`@=By*F;;KNc|EnV{Jt~={"
    "(5SttFe=xu6|y6&04TjMJtaS^g{+>Q2_)Vq&@*SMp|$HA4W#<44<;L}i=5}BqA2sIOO<Dt`y-wlk1$xPekrD?OfGn=HLFsnz@>wsL90-tI3$ZJa-%e?E~PJ="
    "6f3$Us-!upaI_JuB%_$8>Ma$f5+^n(vY1V(XEAuIKdZMO@T(7`V<CbtIIT>p0wgq>V3-T2TdhwbaV*ZR`=W%a7^H5kO{_Yf1U2=evaE8I2O&1CPAKfFS}B;O"
    "3n@LNQ>;X+q$shfx+$S0k|+?Pr>v|hu&n5)x|gV{Gq#7Mg{sUPM6(yL?J1z4a;AVNq^2~f_YSSGu_TD7f+%~e7^Q!;R;O;J$)|QPw333UzNrDJ4zFP^#jB~R"
    "o3Owv6Qc>Onxn}qrKqT>trKgllOO^m9v|Vc!Y&`F1}BlLaj23csH!_DL7_Y+AgEHQDXkAD)u|69m$Fx=r=NwS0IT^aeW+EbW~n)*ai^6ShpIy);3#q}k1(jA"
    "L?WrH5TUQ73n(o#5+Q3OuBx`A|0kp!vnf&@d?ef*3!N4iwjwMf38_-6%`i!*%amoMU8*Oj#U|9O+^nZ6Ybp>dlcIL5Y^#(g2&u~|(kRg=)*5`N+#{AKIh1`K"
    "S)@6uB&Z^)Ml5JCU@VEOAs#B4l&iv_eVR}w=A3#Xcc_u6A)W87IVN$bIwjz$;3Y++zMz33RIvE3lq7p1e5$}H_^J7)TAfxXS}4=6uB>1pwJ3xgej#42@h@U9"
    "53PP01troZ>8n*5L#e``{H6;dizzoV{-^}2w=)n4$|%(=;;I3q;Vuj*|EUS99y5(9nkX)@cqp7G&8Y#bDja<rr71KW2`PIbDyf;Cs2?dM;U>N**D1TK-K}dF"
    "6{%sYODW$dSS7}+#W8fFD5yV}UaUVQFQ{y;QY0F>s43p08zyY75+sBmcAZ?Q8!2!l6Rd`-EUTNVd8sn2f3&|IFQ`PVBC!3aE+_V@)u~RU{j5@|_N?fnNu|}S"
    "6{k#|)0juGbT4(NiKq6inWkeV@1C=$0IbxtT`VcAQm>p8%cVD;rlszyd#kyiIV#PlWubwnx~j%2tE^@+&a8^0BQhMUrxk-KS0(MBh#vK*(55dbC#2Y@khC`?"
    "E|fE|kEz0<OEHb5c$a*v$1sE?4kRos)+4^Gtu}wG&7x&3?kU0~xS89kMkq6+_Mi={{i$XmbhM2r5wSL_>nSuTI-y{Yo2fG;Ju<7PQ<!wB38oaMNTw~Y{V2kq"
    "swy2M(<(kOxFd6_4m55lUnB>sq@dC#f~={duB($5L^PVDud5d&TQp!aT^7WeK^;`A_AHH_>Zoru9;wBq$S9Dfrm1c*;Ink9MI^AZovYR}LLUdJAuUn3qO@|Q"
    "o-MhczMU{AbF8+kn50A<8KDWOjVTQy?V(5|k}PJf(W5D#d@mcU3#>3BH6#L@Ql8DO)2SCP;U1)=$gs7lrzs*ccO?a-oGqLt_Na>;-mUhwm8+#ST&OarWHEQF"
    "(JEgLwIy67wyW)}AgM7a<|kCBVIxZ@__a1660gxPkfrG;>7<gTy&nT8kSstbwJ9kiWGBoiQ>=$EMXUI;Ih<3hEv(wIqO5<asj*h8geGqz;U5vDXQv^j(5$>5"
    "S};1RW*!hE>Mwn?q_b=z6RPp3DxH=mm?fGm<EddOqNjhK`X~CWxUc!F>Zu_&I3{Jarzq+s%B@MWQ?fXyyRR}RIV*}HOekY3AE}uqRw4DO+^j>YYN=YT#xn9G"
    "PNr?A46v-AKdjB5PZYVS4XTo?$rzF>`=U#zV61Z`Pbo?<ZK%MfxgLZf%^*miLntzy2c&(l*(UC+o-+Hd4<&c37Z!gI$g52;J*&Yc3@PO!mLS5b(KV;15~u>2"
    "ZzydgRiz=TVyo1wgfw-jjV$h<JEt5evXccU)1Qm9gsP|*n5=!QXsR$IL%DP&fG9PpG#dn|tRbl<53O*f+B6TWBq1)JmaihU)u;oiZL89(wWXXW1g#&e0;-Cs"
    "6eUuioF2}#Vl2TYWFaxI`75%oGbj<KB&>=mj;e_xB`!HFVx~HrFRY)V-lj6Jx~Sx-jj9T#L#Z2~wJZ)WEGP`C)-Px&zNpZwT%ZcAR;-Dn6DAh4jiT-*KQG6p"
    "Nu-ak+Nxu$axuK1qO3@(^RVcu4Jf)XdntvdXfV;AL#=zMsi8|KK%xXJ+oqqVW1?NDv?Ud*AE=V6F0DGKR1tnA+adp|Xrr~OW-uoo;iMv%r=S_AV5Jf$U7+7C"
    "ZY4#ifUBOj94UPuQ!dD!*(X(<ZJg031E`6h;HN>B@3s9OsGM9QE-y5$S1`dKg(*j<Sgd2H7OZrzyCW!}F{MzWu_$;abRSTs1SW^21t{mUj3E9bw64*z=B$RK"
    "cCCRk*rz+K!KmS@9G)DIbg8wdQ>=_A^&eH4vm!Mxi>Pd<0j=pG#jJO#0IH%WH?2(~xGYwz<SFE>nxu5B1FRmctfzXU8Y=3ndaIqNFq$JMYpnh+N30I5(x{{*"
    "8meQcN2W0(F(rv45~}B*=cO_v_M1#5{W3VL7BB@bVWY3AH>5)-s;UR7w=8@m3np2pNGRl>$0ElrBdA`pfT*Y))~vm;)Q!$5&?yEfQ7KWZ0W3x&4X5y|O{ih2"
    "N-_(qDX2uKR-qQ9kr>V%<(}vqNF`LOStlPdttn@z3MP=K{-y{p?ye`RO(=md*{Ccr<esakhox^UNh{c^%&rWbT_UrQj;!V(G@|yNSF5V6tfP3K9j7a>8m&{Q"
    "^d~DNmaVxc=c-02wHtS=&?(g=NGdb43zxj6YcMjJ2r5ddp{(Diaj>Z;u%LCN%(06ry`&N}m6|B4VW>2%JFUy6rz(IcCa8iiysCn!*QMzll_{qo3N>D-*QS;t"
    "PbANvK`QbdgQ<nAgtdDqHJ$w`1Sj$(ekbWIPM)MIJfyCwF(-hueXJ6sY&hs7?x~=kc&u9`1gnuDKCDcv0w=&Id#jD8D6Q`_Ei6PRE+}TK=qEp{Jf6%lEu?BF"
    "4xizvldEa6GZ*kEUaE(*V5uUgb*0y**QGEqQnCUm>npS~9VP{+Dyz7iqAG5nEUWAt_Nvh#sUa${*)el0?W*-BZ7x8pPp8Nt^C(!XoSd&FEGI@HRwq%UCbJB!"
    "u&mU#>Z|%9XEAH3ysG;mMJje7wWhSPkg0{M@35$>uc%0@jwDDW0UePvc_wY74XiAk)hhp_i>D^3Sui`OgQZ?3wV;n6@FXUqPBxt=Eva6sm!bBgm?*ZWk*R~N"
    "%q4W6KBKR&ajZ}xov`SuDk`?Af~e0cF{%%&+9#tKz&3R#*{S;}`!mX}?5qzWM5-GlRH;m?9G`NoKPoY-<*BZnOqd(A;50^}LaS~qW2qFc#VD?-7O<A8xh!$4"
    "=dwDkiYI5M0V=;HZmf~4=&5s@XeM2%-6?x9@G_Vy$|7s1j;aeNrlkI;m?vqe$)x(CR3;%Ou&90<g)u{<zN9EHPpUYjb|xIG=NSng1SZ_H(5xynm?VQOPBY=B"
    "$f(w+XD8bwNF_J4kEqBiBdwtzY$RkSKd^|V^eYLe*P+)QhpgDE9vn<8{;-~^DytwTpD4qo(x<Jkz!!$H@FD)GldLhJu&O&H9Wpko)SO%?6sqy7eysi-1*rq5"
    "0k9PtMU=`W-IwpAud<OQ{2(ML!>MYjKq*lvpB*He9IFF{6sHHRLa(i;J|PaYlPcM$+n${nEG_o1;VP=9dnYWhdZ?->5T<sZov1FR<0inEqp7_jsT3?Oc&&A{"
    "&!n3r(lI(J+zP5HG$&dn+b5B&W~iUB9j2J5EE~qD=%l`_BPx`vtf+XXnyZ{Ci>sfmo0?W71*O%ggfEY&>8Uy$Xr>e;;~=B4@~E^Z60Di5$eFgR$E|oLOtJy5"
    "`KdN3PAS|XsVOTHgEF6`tSOGHGNS}2ODJSEK_`4KXQ_1}YN#KyaHgcF+b}7l9igbJ*eVFA2_Ql!F(`DGhpc3sj;b>$kTLtTxU)c=60K4r5U1iM`=v~*Dye{~"
    "E+#4?+@RC32Cu`KR;y5}qA75tH>=E_>Z<cLg0hyZ46^MncAU8+*BB<M5~O~lAE)9dI-ta=j43xXsx(G4fU1J3R4W&(dnlx<W}<AV$D9JJYoMDhL9CpnX|S!W"
    "S}GB+9;|7qKd_-F`lw`~)i6XdG$@?6$ftazNie0ZV=1PrPAXxnNT^{lfUNJKdY*PDBdc^I3%7KuO|WyXORD!C(iYRJ3>!wO%s0U&`>a;1;;2)s%&3C3!6kRK"
    "%c>f!4xET4!>fj=t*!y6+9AWKpChp-8LQkX&M0T3B{>YL^d^_68Lo4)3$pU8CatI<A*E8SqbWzUAShm}A{a8IHmoeJ!YbFM#;TjJ_^AA_&#8PGRjDPHr7OIp"
    "T`e4xaH$@m{g@%ElBlz+zN;dsCn?1#t||{FIWX<2#iM1U*QIG0$)+(VS}BMp-=8KeL7u9x(W%(0AGGwVd8~k>4JCoAFentL{2#{{7AkM4_a*T&qpD*p6ErxX"
    "&LwoKtEK&_@26}qt*Tlam8kosIHXXl7O>H(Y7R%P&#3vUoFJ7ZvY<1mNTRYES10Ku4VT@ifTdJ0<fmOQOQ|xPfhZEHTdW|hOQ@SA-lvWw9jVu=|EKb*Z>&?S"
    ";4vwxqN(gB*eWSCoG~4#5~+<S@G8I(cB#B74XnSZkEZn`z9k8>7Bf(uub$B(<fC4+lC4y%XD3IgaUTX8Eu~DVvnWm|Hz;kOTq=klshA6_>a3Kg(X61Y1~h6e"
    "(Wii{AgW}hma4`o|EKXBWvfcBj;SoKRj3-KH?jMZrJ)n3JEf(f0;(7x^dmW}bu#m=-yWbcZmXxAsxcD};HsS<Stfj`tgFkFX|2DjfUORuKphRMIIIGwrm@*2"
    "oUK`_r=2z?@F<j^lQhC4jj1dolB~<8rm1%<a3$oiLlPA#jTl-d=qG!pJ*`!!O{Vy$-6)!;3$4T?(yBnCcQ9!rs;M-hd@%N^+p2S<(kO1JS0RV0ZzBRNaG2z*"
    "v!+(6M5`SycQGL-=qQG-Jt~)|S*yUTf2;T~PA$79tFm(|LMi5~mYm!q&?Wz@VW$?XdLnYCBq%zbxGo?t0;-gyn=pPV5UYczyd<G1A*{+6<s4};H4I81Pc_)6"
    "<{n$2Cnm5a4KTc*F{teztTGEVKBPk}0-6(}psX1u7O5kq8LS(UMWp2}EhZ1DVXKg;->3AUfvu6M)-m-T_a(<D6DVP=k*j>G)Hbposwq{WYn{s}B`N1G*dmIo"
    "u&j_I{j0mMWf}h;c_$<%_o=Om^P@*4BPp+?n5!BlWw+g_kqo%3g)6|T{x4gso}wnK=B=Nmf2c;TFRCsmNU5BsVy1F5p)WNRzpDnf6DF~)?I=wsovrC6d7n9~"
    "T`$Hj;jGH64y4&4$0#PSv#J!RW32NVX{<J=#HS-OWURs+>@mQp&#Mz2ma1H-vaDLA;-X|MgQx4LG_voUn<gr<6{%k%?w}W{O&q|fSgIGcr>R*a7$H2V*{cC8"
    "{v^|<!XYE8zpQMmF{cKtw5(L5S*r^t1s?~XA1y+l2q#1)9IJP&HYUNW*f!FvkgE75d>qTH+M)k0AFW5SW2~>L-mF)$Oq)ZfYOOY;d!MT*KCK{~TcjVDysY1&"
    "FE*2`*sMql8#IHifunk>imWy%RI4|wJ*ojJ!X#TIcB?v}ETmy6ot@?-SEeQ|$E(sUAFLFt7Ar!O8Ma%j;4%xN4Irf;2dY+_#whHp(J0-h93(C*uBmFQ_p~{-"
    "m88xlWUrE}9w)XZYOJy$n59Ok=coaraICPU4YWU|tSSewoTT-ibgEgMT&#a5K(Q?`P@w9qz@NY;pfFUXHy*E|9;_Ur1SiNcrK|-dMI)@D!KfZ3fH3K(L?`Z~"
    "Z>ftLho&{GB%>Up#IrLbWg?@WP$q4wAf}S3tEllQucUIN37j=BvZ|%3<SqXl)ul45mmvNWDj*1{1+7)7R<JOvn<;ax=CPqNWH4r{;Hkf>POLzxBp%eM)}TKi"
    "@Qq0&+o-p+L^RhR^{e$Mf~ftrji-+#93qN2(Xsa{6u8ha7AhMh|DEb3yra~oK&)$tqo*w>Tb=@?aVUl^c`08YU#b(Vw<+(Y*r_L(V5U2<IitTbd8i4h!nES7"
    "6smfnN~kv{akh9U>ZkIMkt1<1kENZouPINg*)qzn4k^nf3#)~gxto1D2`53Tf~0Y$0<G?&Jh&yPIjmN!T`6r4rL5Gd3#3(~%rfyPh^wX~6&3WU;i!cph$n%v"
    "t*qUuXQ8&D4XV7QF0!r`WFM`ptg5D}<1Dcy1Si+3A~R7b$0-!8F)nU1r7KpDnkk5_X&eI*yPqDb@1fhNbgZu{swPOW8?GU$Vx@I39IG%d$E+x;KB^=$3N%)v"
    "eXsWmUzt4|dz*fk?kAV5(X2V8S*+Ef?WA?C%`IXrZXmrRc&ITbSe!=`dYSwvi>t{XHlHgYt|`8n2r=rZ%PG|=h9_mEmnXF-w<Rg2buDl;-6Y{GoTWw`tuZ&O"
    ";HbqPrX)iqEg;1(0jLY7=_He@Rir~9vZ386(k#TLO{@1N#iq-hd8;w2cdA?@!J-YTb0h$%jwgVy?V*pZe<3d?CoL&1vY@^qC#<xpi7RHMMXcr`C?=OEeV%qE"
    "gERiA0j&}!GOFb{izho8bSMF-P^`hLO{^a+Ql_k{W1~^31gz^R%B{?%ohZYs*Qpt=>?P8i4y{x)P_o6UBCmZef2?sB`>S!BW~0ohH75fQZkpaEHLYB#hN*Qd"
    "DXb@_G&4#ab)c;z)Fnu%1}4y}*QX8?A*wR0>7$IKBPk-K!mH&e=p(kH38wg{fG&140<5kq)~f`c&ntMX2`8JQ=ctw@l_)VZz^M-^nkZSOYAU*_*r~Rt88Y##"
    ";;Uz@3#~P+BctV}C^t;0cr3IWMI^<naH9#JxT%&Z6sIJqM5qQJb13?%B(|!k(kKs|X`xuDf2gx1l_jODi3Jv^nX3Y<nWEpc+^KD-7OUs1o30zH38RxTo~wbL"
    "{3lSV{-okFBejL7608rf+on>fMX9Ew{w5u?ld~x&_pZaQ6(&io8LUvHZYb=l(IuX%#-I$T1g!-yY%xhSXsUNAyfU1u{2#}sWFXfl8m5e}o2up}N~?sSey)<F"
    "93a>ttCbwA8?NS{!L0Ej1T=cC*QjF~V;nRkBso;CjuN@2w5-1so2ZPl5~@0@im90-nyP^*3$z}rBN@OVWhdRNVk&4S`>KX1DmEae2PR0Qx*|iYFeYBH{2^ku"
    "Y@Rk0d8@{-wj~3qH?Ieu*rC!SxFA)Wu_j2QjjJJ~uQHq=HY)9_|1CTu&8>c^->Rx4YoXeyW2|ej1*S-*b0Zy~YO9$l)T4AMSSO>cJgSZ{Z7DUXY^6f6d@BMe"
    "sw~m0(4)_p(5bYn3z`8bs;4fky&pQJg{%*(#4!>ix+X}hh#y9*0VqbQYZ>dRCLFY+Hz)@zHXxm?ce5<5U8DJ|V=4cq`mFaQG^XGnrzrljd#uN?0jw#jAh4US"
    "4Jbz>$|Aq0@uJtNo2KEb;-C4PpQW@UjIb*v#3&50sUQ=nXskr6R3=fO#w@|804cvET&iKA=Bsn7prEv?TOpvVho}iKC9F;-gS3;Sv#dBE6RkU;hNreCfvIV#"
    "J2h;pZmO0f7ccK2KCj6o9H2R(WUCb+)1mXM2PMv`D<v%;04T<>Ff8q<RV5Ry0w=JuK_$whIVSS7KPupzaWQtSfT(t+)hLpsC?gQCn<;dqgeHb3P^w9>ZZXg#"
    "KdF?aw=IDs&LycIDXj#o+^C+WL9PC%1gIh;Z=w*P-6$HN=PBH!sIdmA5T_mw(W+pfbS12@=qX?&rZUK-o+s%j>6*JAJE^C$xva4##H-OAmZj()$)@L~m!-I@"
    "{h`pP6{Fy({i_zIQ8gqNAEs)nMj%NjUaV~}ejn|yb*$weRVV4NL#uHkIV+Q>e=6szt0;pgY%I~JsH`0ud8n+Z<EUAcO)?@d$}u0MbgS7YFDslKk}Jb6?WcB}"
    "qLXB-T&httZzhT*NS>%Ku`55WS*Q#kFe%?Q#<2OQO)}##;wez96(9nrG9w=!S*oF;45VBn=nU;FmbjX$Yok-9&@IiWcPAyRku04nU8y;+9~P>r$fqbFMlndF"
    "t*C;sqM;<LR4~n`SR6c`d#uqgZX=bk{hzEPmNPb`7@NPV+bf`>6(~Zhu^(BcV<uOkZYh%~nKF~9>n*x48K8)xr>T=5Sf$~qAuBH<*ejEw^BobN3a1n^w<!R!"
    "&ZuOfg{)yHY^)io-Z3qzq^R8}?V`@Cd8fgiF`WLK-7<orYp9^4{~%egFEFGfW1UW^Or6T4ASbUgJ*eWSfvSC}MI^baU#|tJpCvT3t*Xl?IjN+h;glb+aIj6R"
    "$}u!DRwt9Hwj_EfwWxZoiK@M-*{OV-TqXq{7BCk!{i&fRo2*r<?;mHZkEn7ai>e$f(JZeqORVs#ld7+)G^Sgve4Zd2lC`5G0;o=`*)*cJ+^m@=9i*PC(lkRV"
    "bEicV#F%R*1{{H^^{TzABdI*B!>ie+=`RE*iX%9xl_`iM!6D_VEh^F?dNa7I4WWvtAt|z-Cn^FkNTg3KZz6!HE}K;-Vks9Lcr9C;_N0oadZkpVl8clnqN~`Q"
    "TrKJ+=Bli#j4)R)46nl}5vgpf6)4=R&a4PAIVd}*gCxtWimf%ZBq9bVxFkQTnV=r2@})c~_bL-M%COj{3o^VcY$1FkXePd?=qb0UbEYn;Q7Shj>a6Cq^`xq_"
    "rXdQD@vr}=YNctRR;(f=D5z4bSEhxkyQ{^g0k^EJO`Zj@_9sCoq@}he`>Um@Nv!p?f~1Qwa2_KnC%Uz(Rwrbr8Jq*Fek6u8OQV&d5h{GFI3zKuQL2-uj4X?="
    "lAv{`>Z2v6FQwg~x+5K-Jt$YC`zdrNkgQm!u%M4Lk0?wkoGWRy&?85op0hS6Y9z@fRjkx0f2{ANbE#0P`Le64y&{|?Ew1Rd<D{IRu^K_D1tR63wyYzr2Ba6Q"
    "mneE9xvYb;f2zSAb&ftDFQ_vnz^J&WA+)70+$gjpxvgoScdYlU=b<_*E-6W)O{T1-PpPJ&hoQ_aCb5q&xvM%VeX|y+4XBl=Q6HJAf2b^|nHjDuh7${{imENJ"
    "RV6qrrzl>Te5}KsT%DAux1{~FA}8poSt2zdYBZOm0IH5CxvKpqo27&->n9PN^R0xNfuM7%b0e;*QyTWL+@wR2v7a=pF02PAE~C+<a~STaaIM6o4<kS@gsev`"
    "At~l4Jf_pHaw&!>@h(TIJ{{_+v>;t9PO6V2Rj7=qD6`ZgMkXjG8?qHL?IHms8k@zWx2yxKzN;ZD3MBg+OCjEutDuRkHmo!w%bnP>`xOoz0<Cr@+^xDVue6b>"
    "Wh_{)Z6BH-qN~0m5T{HhS12v5&?pwG3n)&oGB8RermS155+2;Ege7AiH<acq(yCpisT=XLNhKSru(fcn%&3yBVyDQW39;a%l_xNgP_V8oYo;`=>#G(lrL-HY"
    "uBz`PC#qg4xG4{@0VL+BWF7)2lc;SXd9Uz`JS~Q+KP-}~z9mns78_WoBeh8<$fSF!!Y2_Vf2e1%Yod{urYK6P&7rud0IR#JU9h{Sz9Z(Dt(?D>{U9JG6|6g~"
    "EHU4#J|LDKMx&jxF|b^$O(}>azA8PbBPCI=ydZn4peF#V#jNV9Q!Y-dL#u5xRjMbgwx4P#`KpgH9j%QjD6r!pVyogPuPHYp3aC9MNvxtM^(KFzVHcCE_bb9H"
    "1*}#dMW2zW>6y6<wxso_GARb6Xq^W!ud1#dQmJUGBPy<;Ri^|g%%+5_L8$wws4XrppDDL4o2mP$*C|h&FDEsvtS1I2`>6vh$tc~SOsmEzDy)L6-L4L&>9Hpg"
    "IwifRC@IFDnHwXkJSQBc_a#*&fgWm{<QPjFm?&*BY8s%V1S3N*a*@KISu%dDkErD&m8?7{GpzKfJ0dPA^(RRsC8G?j%P`@nbFXWvjiJOSx*z<cFsUOcgQ=4#"
    "My$H4_$h9-s}p3V)2t`43Z>bx8>|7W*eVb;^)61TSgf6-2dx&TJD({ecC19HX)2&4>8zNg^qVfVDY1R9rmS16TPs_f$|e-7VWf8`94G~^StvEDDyR#p|F^4`"
    "qNj4H-6eFWfFK>EoDsgKLA0AO%BWH|0jRkp>bViAMHm?w{iataIjc%Bha#+?IjK*pzpAmK8!pZ$pRUU<;;eruUMiES#Hm0gMzzJNPpihKTdR<&@T=UVGbAM~"
    "(x%g@VJJT+S*ckmJ+h4|BPj7CbgZMJVx(xG6swRSh_WNA11OT795Jr80<aOOimW6lFDQ$wgQ#mZ>!vxTdaNcV94q&%AgI?URVPO;SEMtt2dqM@-mNpTB{U%("
    "Q?ReEVyb#6HK{=)V<n9n!YHGxWT-o)(5y(aov%|g51~RHWifFP+bC12o-7L|Ybnkr`Y4X8V;~zSTs4@jn<EA?s;dO1y&_SoYM<OEtTCT7C@35^B%z$AusB{I"
    "P^)tuk*YhSovfQSR468*v#4LFZW-PvQ!;cYZM8<L#vJx3!l+9nS*(?*2QjxL5TP=vHm%epJ|(`TSF9_k&8np+TB*pgF{;TXFtMSko)H?XH=s}}ZKYBs6e#zk"
    "$tu>O&8z38og|1ZbFYUcx~yTFQL303-=74qEvzbu$EUodm#J+vEU3e*)~MLA9VEJ^gB^_=`=cT(xvpm_C^0B8!6Sbs;vcpwjjL9!eX3!tfS{}?;3c^yPdJn?"
    "44_}BQ6(EGS}4RSg_7Z{Mk#(O)g64fKq_e=Tq(Gv>m?zuVW;sPGp~B5`JV=tfHkfwwWSiQ*Cmjv%cZfbV<~Z{|ElyS9wh>?0;wCO{Gs2d4W*~4gtQf=_Ayl="
    "pd5*&->5pP9<8G&xh{37BdZmv9v73KsGGPgaUpmi+oD{n*C|D@fvK@4Vy!zOE~~t%bQ-X!nkjRu+^avBnX7myf2c_(gD_4o->+w?RIJk|L9AOOtDp|KbS0&%"
    "#1<B*S1C)d@wJYqvaCfkF(is6PbJ!=d?*()x+rC+Gq5<WG$^B}2doPos;prmuBcilGOW8OB&eAvIv~lfr>HEc#jMt>n<-eNo2Uk<RH<R8s~`$1I;XrRm@u8K"
    "YbaDQ38t^A+o>g_7^f5>K^i)$DkUK^TdC+JxUi9|)}m#tHK@v~1g+k)p{)<Bs+_GVEvoOPg0BIofU6EFj;kXiL@A>oFRJvUQZdG)tSU6DOD2(}0;~<L?58X+"
    "(V(6Uf~kJ5#jH=MVyw=k)hJb<&MTm)D57vBi>czMhqaZb5hRnV<t^5=nkY~lk*g)5ovMGP$SO)H2PqAwE+<o?fvI;etsH-?g{Tp+7O3(m&aCs5&!u%O^s1Dr"
    "=&iCa2^6-g`lG2FcPS1fg%mp{4TIvWV<6|Hjxu00*&tD#bF{;zkSOq^MyL%cJ|Rmj#wj<o$*k$8BQ$ZXL99_D7p#t}{;bm=ouxk^J2L+)qpTb<iypHgm8=u2"
    "d>*bH-lz(#!KsI^myv-d*r&;>*dt?`h%=caT`F0mEghyQ4JBtL-l1fmfHf4T1u3i|G$jrwvMEI@U8-O(@FRvI45wDNTBp$zC!>O>IjL+F6Q$3Ub0k`-izwYE"
    "B{aCG049m5xHO(ITC^b+xFP(jilvXCVJQ?F`l@auW2gYEWEm*305UzTn5)(_86^y|E0eIRf2)r-II}^jEHbY#bS1*7V<~MZ+#6OKE2LemJE=dZ!>dQFJgB&%"
    "B%vdqWv=3<U8ruU>lrC0ji~^w*{KIGKqxV+F|aJD&KC!=wyLG3L@(_q9<7BazavAcGATwbo}dUREv3&bVyX$N=P1Lg*`^aV+@n$+J*vp63@Ajag|YP|tS9@e"
    "m!R4xN1QFGiL9ln1};=0RH!Z{eIfB8EvNx8JE{IM!lvCLh$(EeW0|k4SGA}e%_yHJo20p^5G9<Y8K@JeATs@>Hl=x~>n^@4mmoK$Y#<9M`KgeoMW<q~@F)?e"
    "sHx(iJ*yEmnYd*p*eI7bfvnCUkSC2LHmJ?7$*_Z`Ua-b2EUjOvN*mLq<tfrB6s*Ld+No-$@*eH8VW}Iiag}B&+cNd3)~Splj44f_kttuO1Ff<xMXVku(X?%*"
    "LnThEv8<aXg^a19EhRrFR5F^jYNT2)UaLH<H8Z@exTqeV8mk7aZ>9t=JFM;~FrqXjIVm@&M>037iZL84^Q4%fA*p+&U93f|(Jl_BMyKzm-mEtp*`=y1h9>ni"
    "9jWQ2EUd&WSRFO06tz$*ogq4+_p03{cO)aGva6XJf-qgJ*{dw9RWQgK7BSPSOCty%DJ5E{5-CWv38;;%5hur_9;4f*f33f(;3g2Xd98Mwt09r43$r)0`ZI&7"
    "P_Qzkb*jT9{;Wx=8>|Q_*eO1&KPcxU93^-t5gULm8YSc?S}58eSeJVum#9jn&!}#!h$d7mv8vUm+o%O0Z763PvZ>*zrY}yNJ*(%NL#8$>|05--swEO8RH*;1"
    "rKr2Ba;u*h9w;R-imQ#OZmI9A1Sc{dd9j+A$uNAdlpF}EZLCe5PaXoR`7-hzDH(z(f34uEDy&VZrYXlPtE7P_a;NhuizrGb*eW9_#UYp};i<=^4kXhmn4Iye"
    "JhU;Zgd={biJcuWQ8MZ!4<+L!wX1Bbx*|(1p(A{$nWRxCzN)Gtvza!e4z0|wqN`G^uB+Ojo~4Mbg{FF~X06zw39B?D@hHX}6RLx#l_-U*0UH~rmaAc?KQt>X"
    "KAJeBBp}ABcqaZL{wQxCIjml+(5p}?&#QW>%%|<IOeX!T?yP8>TCJ6;T&&6{87Kp+LmmYvWt%=JPOvp9Hl>lQucZ2@Q7J#Ll@rXEkD`$&>7kG#RUoMyz^|hw"
    "@g`xYq9?7XB&=W@0X0&qZX_-#Eu{ygav&2fr>O(5#wmUx`ywYUMyGzMZ>Aq2#Uh)jY$#+Xsh5H%K_*Bkl@$)GJ}3aFR4zfW*e4R4?5VpbN+;4Ng{4`agdX#$"
    "w4i<+r5iQ0v#j#0ULty_*QI>0_^bt~`>N+PQ!s0(g|w`oUaBIgYnvh}OQ)zH<SBKme<~m#Q>>4m88YlG8!A~L_bYj*Q><{Pn5ns_V5*s<4;lF`HYC}o^|Eaq"
    "A}G7CVIW+g$eI1CKC9BKEFKN4dm*qaK&tC0$Fygy%B(yna;XZY<EcKGL7ZJE6f1zIAE-L5h%a?2Ry8siBqUZQ#Sbf%kfNBZ+%vwVm!-=f-l*fMZy|CwN+p&a"
    "cqmRNb*Ia+TquvIg)u%Sq#pt!IISqG)+Y0$C8ANGpRn5@qpSs`k~F`wMleaJz^9Waf}w<{O|9Xq&mGC4)~qZcP#hGr(ypPb5vg;qaI8JF7p1`*SghbQ1SX5A"
    "`L0tdf~!3wgQz_${3l(kx+B!3d!}xvjHVAKq$a8+(I-C`HZi=bMj<{X{3gn%v!snK6r75!GbaHoawET};HmpB9jHkv#UGfgT@Q^UHmw)5=BOJpkCHniGP6Uh"
    "w;V<&II7^O)25m-1}TuN0j_?fZK_(WtT0`x4laDJgRYFJe=4P^NF79{T%RB+kB{c5DXi3})T-4gVJBxaQ7UvSq$!xB&8n9Yd@3BB6)5y3t(w)U0Vq?XWg%Op"
    "QY!MHq^yA{Z7;VDsWDHiQY0{}wX096eknRJcOprtSEW5E(yV7N?4PzMASw7Hc_#*=0w{E#%L5=Y%rKoOkF=8_8?2_LNhsQ>(W|1X<EcC-WvH&D!Xq84E3PIZ"
    "%c?=A5-sbffgB|#1EQg-sjO+MN301e6e@wLYBgV#f++?vhp0p)V=V}o>8F?`=dcH|Lan)#IH{_n>9NQvu&S1=rY6&<tE~Sm4I*1CP^^-r(x_V>RH$66QZERr"
    "1uOz4GNEXv`6#8O{3gVz0w_PKtEwoeQz;20qNhbL1gl#qXC5Z9Y^y`9cQgVfznB>)(IhRY6R85MEv0&>AGNM1?W!Co0jzp1e=G)_cp=XzH?89%8YB6pj+UIB"
    "J0$a=UY;PVb1cuH%AOH1h$=@i?4xk0ZK$9!Mz7MLb~DJZovh6XejyB|M6A0eBC1>+rmD=S-m5sPks{JC&M3*N+bdL|yQy<3{-Cj>U!h;A(kz}Xx}W`@OtIu3"
    "p{R(p-5w&UCo77cAglYVtE40^b|h)8@T2Ig2(EOg+bDi0^C!BgAgh6?HLMh?z#sgo(yH1ZY^8vw=p<UMM;_X%E-2xwFrrqTC7jZw{HN=sk(U{uf)(hlx~#r2"
    "IH@qH7NXCtG@V1G$*&!(J|>^5Y^fHV&>$10v8(5#1T$QtPNk2hVXpADHM8@h{3q<HPL(hzS&?NJHmk;}3@QjH`X`Pk{V*G;pQHe<R4EZEudEm(C9WASp)j(Y"
    "g|4P4E};@B6(w{jOQ+nfiKud|3!iMPwI*byEv!l?7p5Dm>Mb;?4y&!KmnfU6jHKtMzZ`t29IMzHdn~f8*QApx;H%24$fG$akR+R|nx{ZAHLR_$CafPNOR~YH"
    "`lxuRtF67PGpUWJoTYFjFssU{f1{|VKdD)*wkevb&aKWOE1$$CjvG6zoie4Q(k#NO0iA-Q{HM4Vi>#R~#U|LHohiMlD5zc~AvBt&bf{^e_^dA~pdAvSn~r{^"
    "ov;@vD5YK~`L8rAe;D$mX{=`;rz1uv#+*BlMy#2rC7?kfEGdpIi?RBs%pu#Y&>a~lFe*-|kfaQ*ajz$+{Hhcy6{^-KD<g~~x2fZ<NFfy=#3;EZ!>J7+XtHFi"
    "CZ$84NtIWo+p6Fpa3`Ls)T|<{R;rk*Dk#UN<|$dMJ)<)$PN<3|WGr_jTB;YPM3#=NyB+1ISSUjzKOx7j60HIxpeD;H`=<~px+uD+2&j@Nj3mjcK&_0WR3Mfr"
    "@+g)kcAYJ)$|#Vi`mbf4oFuoPUL4UGQYHAT_oYKDEu1c_0vrRbU?*T9=_Y-o-W>NFE3K*{nIgz2f2nb)i7N9T&8!qDA0TP0&<?PpLn>vgo}>S%C#%vft|$wX"
    "uO=HL>m+Hg4JZgHfUKl7nI;7+m8%{mW39L@PcJZ#ohcBou%qKA?5g6Zl`4g*EhaoDKcy@pS)h%yk29Yx&7sn$A0~3DekwJnwWoI{f+z!-11I#RWhm|?fU)_k"
    "S*%~O<f*N!Y%JQM2&|tW*su#RGbReOg{Co(?X@wmp{C#@>!m`ixF(D-@|XUY$SBFF-JYZ;*|hW_`7s(QGOS*vX&t(#$r{(CS2Yr;A1rSvzpF>A+okj^8J?-B"
    "a;bYJSE%>0Ntc=>Y%}<d3LRpo3#-+uQ>wSD4kVExzb_1x_N$g0+A^Rp+OXxUl%8QF%%^y#FQ$sFb0PJpqnw+p8K2A`ASC1^52>E0%%QrdRUQwmH?Og(d@H*q"
    "5TvJ_Xs7C_AFS3U$0ZP}#G@D`lBlSqDWE{GEGjH2yR7IbXDY1|5T-e&6Rm?L)~K?u_@`eYIUYwS5iIs3<S9e3bg3w+t)_aYwj#+WpeucqI;nS{Ybuu?Wvo}O"
    "-6q|irKWDGA*g4uhZr!d#THbgZ6!e{0IL3}uod{Ni>DJS+$cE{l_^c3s4fB_E}tPM7OdQ->=<wj+^OfGUn;;Q;3*`h0jvrrHYjzfJ*i`uMx@=WjHHPq?Hvs&"
    "G%PciIjSQlAf_%X>Z@I*M6B4Qq^$v|X{2+g5TlG94Xh8XRw!~YlB7f?7b(6bw5kv=pQ>S|o~rh!L9)V~9x{Y3KBNMrSSO377pny(Ijnvt#3oBAe<q9~ARn5l"
    "Z6;x<ZmsztQ>u5Xh^m3AN+}(z>ZwO9kR2o{>#h>4jI61&DJ9t|g)qq{xT)H#$1jVYBq?$-A}LI(hORfOEGbN?kF4dX;Es&2-II)@Od@BTJ*|7H)vf+1SuNe9"
    "j-|IJ2Pk~3z@@8{7cdy8@Te-N+of=(l_yg$Af-PoXC$yACaY#KX&r<oxUO>)RVLLY1t{<&5TRD7l&EB&A*rpY`W3q<KOMQWg0aUUp{lkfpDV_vf*U9^Nf-sI"
    "d8GO!!zDN+h%SsMDk-w20~y#eM+c>;|EYs6a4=k@J+#~<;;cBSk);?dBdPc+-Kq(!LZWu3cdCl8@i22XQ6|G2$E}a5S0q^;fTe+_#ie{E>nbd&<*S(<O{qt#"
    "P#+4k6e30*i7A4tx2sqwEvu6;a;i}*aje6YAu@`u6`fcp-zf8}a;%H7BPAQC{i$~;OQ{VfAuUfNf}A-dWUHQ`GAb6OTq>$5R5zWT2CM9+hav?i;;is6IH^T5"
    "zNs}Lo+2l*>7ER!Q#F30dnnnTt|ogYVv|0o5}aujNi4M}5UTkpD6BTK#G3G<JS9gd%&qvW)1pl=ji;8T*Qh=sVXE=7O(+(nmZlf7K_!PEBB%HuvZP`iPb9G!"
    "e=wb|h^)q(Y$(DFd7}=f<ETHYVV$oh@vL32qctBa=qa|T%cL=>f~)<j$f$v;0w#j4VH!cPk){Hl2(hv$I;oN{7OG>U9Ve8e%BaGnCn>G5ORd+mE3GFENie*y"
    "d!H1YLyj@4U#WMtxu%>bL8^Hwd>?fvIH}nt1+7XIWuzshx)ZV}zN%HHZZ^Rw6e%Jg8yjn>t0=c9UMO?3lci{@bg8qbKqLexWU>e*>L(njG?arVmZ8`vB`EG4"
    "XD~J<W~YaqX)2JeurL1@e;U82>YyT|+oPkf<*Y&}Q>KI@fTL?JQK9gnW+*nUWrakfQ>EssDXgHb4>1la<tmA*->e2CPa`IxqpC_EZ>wA(A1Yj@QK2L#jw*Sm"
    "p`Cv!K`p4I)2u<N2B@PV-zlH2G9OA9ZYp>n{HX({!6XGP8L0HDE~oGwR;nDR<1HMpf~=J+JSG_@j4(s3Oex8xTdL?GWufaN_N(x#4y-OEHmO6Pys6x(6&U8Q"
    "u%RoS-X-Fl!zUmq^(=rX5U0|p93bZ;6Dg?#L8NXbA}J%K|C?N)d#p;RVXDKNN-Dgp-l=G;!6^ry)2ZjIks=<c*(qF^D<__-?j+QoiKgs>;i&j1ZKuwwP$!P5"
    "U8$X?qO7y49W#KWQLOYd0jQoTbEYjQtgufkt1l(2#hz;;^CqI9AFV%`)T_iRN+sB=;VI&(oFw=$X)Lxgj;MDdh^6?cUnk3>fg*{k`m0N=@2DOq9F4H4=&-r2"
    "R3Drut*LgW04WBoXrw%-y)d*VPO0^%dZ-Spo-@OtDI5==Xs0Tm)~NR;f~jF7(59ZI%ByswAF;<I&!f$()gU{ndK~H`@14#lBQ!6lB%@R*1gYbrzo00sbEulJ"
    "2oWG9!4--mX{Rrwq%ig=&8xqxof#~vbE>r{$euhZ5jLV8VX1<vJ*}^=2rD6=Kqp?O*sR8*1S9V#KC3jWcPJt#Oq_u&W~?}>8?1{h%cN^8+9)-c(y7NcptLV5"
    "fH=J>Iiy0VZzOFf8!8p7Hl3-dC@S-z@2SME5~!&n-lpg!EF%4=oT5S_Q>dt_t|G!JOQcF7#;ifBE4JV&m!`wDKc&HxZmNDL-KmBq>#lLF7M3NnEhxLJ@V4+8"
    "8mdOBAgnGZ7%5OR04F}I!l}b2Po#^gMX)?4U8$p}P?sR3<S4wXF{G*?4KP!x9jK(MC8Dk<G_10yZzNweM<op^uBi92VktbVHZ+T?dZ-wws-P|@j;NBWVV|%a"
    "B{t6`5vrM{=A2)+{<6v`eJaiw3YZ$K;jEgdD5yHB->f7mLK!@z_^lJIJE+gAQLKF}W~mJ+&at_wyQ|fw;V)L1sH|ZkJtL~7?yAozfUEE&Rjom-`5Eu9_a*MI"
    "@u>e9`J{j(-Jl31*`gmH?Iu7dSS!A&GAe$OIx*3x1glK42chF7U98-w2BcjhQmv9PXshfi$d8FAinm;^@1zK<f2?sPqNdle-=yuP1}X-ul_`cPWFDU;XQ+>^"
    "{;aR8z?Cf_D=H!**Q(5_BCWC{?Wx?X*cG=d=%aftd?>xAt}B@^5GXsUjjZh*6CuN^&!}Z41+CMn)+pX4m9j)4X(T<VdM<3T{4P_R%_wNCCoJlW7@5W{X{oZQ"
    "u&M^A0;|@h46k!2yR4}<5~nq)IH;qm0kJ<e@~&toS}y&dn5j^#9<3ps5GPfwN~%<zwV6^L=&X_@^sV_T*{q?ZN2G_P1}3p5hpJ?uU7@w8{vblI<|jBEXfa`%"
    "T_l$?B%)8Koh~FPo}~_=pfE$QX{C}d#w7kKMyP0@udHXRcdDr$RVfZMKb{$^5}-+};3;t>^fb+@l`&MQY?-7W6{NJKdL$kxE*&4H(j`b2Q6x+y*CnSd5vx%$"
    "S*%f{5GfBc=B$(_i8HgBlBG8#yq%Pw(Itwj9ju|K0F@Cag{l9m<{8&8)-Yx%ou_)653ErkgR4}VQz=}if2iA)*c_8EGp7hBMJZe+kf;~0WvjBPjHr$=@w441"
    "U^IK4%B0Y&ETh3J!lwzaRjY%k5Gik*5hJoHv83cMKpa7+-Z35|b*03tbE-`h@vNJue;kG{EGUR5MU^q7fh6rH7N(G;N3VjWz9yBd6Dlw&c%@9OY$%JQTd<fZ"
    "44(e0S1X^Xa3Rt%B`NVH>X}BP7bR^ZJtcr1VKd(;u%%R*)f||lXqsrO`?1oXTB_?R-6b2TBdp;o`5~PrS`}s{$E(XX>#Wi!9x=_T$fs12QlpxzPOWyVRH<>S"
    "elblb5UV$=4>FCUww!7mzO2V3VVuXKhAQec#i*w!87P;cl_)ka=oJy9A*S%O`6`sCZmMaaE2!<PsxyqB53|ZLgR8)(YOMUI?yGgHC94AwswpZW-Xm8rgRiA9"
    "lb|%IrZz~T8l{q{7#j1Y%c$_I3Mp|n9VP>u=rsbT)vRPRK&1?nCoR;fwk58mk*GKxe<!1^fg|i6_be``7agjca;X5V(;vsMy{Mw3b)ah^%B!j=J2!}()g@4@"
    "C8yJ?P@_Mpji?>0r7TMw4y-Vx`J^1HSSl#3va69b-V=JI*Q*GvsHI{eNinpZ&mLV8<0ZQ*=Liq1{Gu+ZXg61^oDu1&#vR76C^h{XVx~T<T&?9N6eMV}p_m=0"
    "<fbRANUYB@#jwYzA*vazWhjs=1gD3nf-pa^2Q34lR4}?RNh{Q+2qS$W{-~?379_x`ima9@{;Xbw1}NXGwWwUI959lhSEfOfVkLzsJ(iEIO($F_=p+fIz%*X0"
    "T&Bn&8l2s%m?;4yPO5aQl`OWf1gwj$KPnljH?Iz^C#$C<>8hcg?5w&h${$4_tgHtq7oD7@YqT(+ey6Y=UaU~1N2t1{2`Ri0(=5=arlcJoTc7x=#hr&NRGz#m"
    "jwyW+53FFeJu1Gc^fcNk;VF@<#UD~6Ijr<3@~g`kh%{p-h^3gFv8lQ#VlbVmO&)fsoUQPz-KsXNb)Nw#9U}4~T&(l3u^k;KD;}b<6dX^h{i_J6#;Oo9Cb5Jl"
    "@~m<v1}7J&G9=xsHmUWeUa5DhdML;!Jg5w$oipAn2dhe^44r$cf+F*(I3~WQNUV~tbRBV)%qgd-Ik01_d8h)jxuim<@Fp{>%N{tb?y@T{L7*q7!KLjWPqfOc"
    "$|x+Ld8Em#P$SqdD6RM>5T=frT$vuFwlm@>sHujr$*o-;ZK<^+IiYc=)-#wSo+&M&k|>O&(Wi_v;UYFF5+SFhl$`&iEu-+Lm8?`LJ{+eUvL*bey&?6f1gx8?"
    "|1e&vLae>0P9?vyb}UOFNun^OGAC0hLM>@0?kKe<n<N7uqp2>dI3RthR;CN9wy4Li=ctP)kE<0hPOVs|=bI0wL7F5WnirLp^r}>&cC5sni>b7$4IvMuw=Mv#"
    "4ye_rW~Ahuyr|)+*sAs@At|<$QmIrZX(EFv^{{oXg`uXcTBvHQe6FIa(X5airLlOePAFm|b18GA3bZ+`ekqcWzN8<mFsu(VRwtdL4z3Wa@0TMe$Sf<P5vxV9"
    "b|{Cc#-TAIR}UwuwK8s`bfk`}ORU|Qv8v%M{i)_IJSb<aUM35)NGf8gi?x%f7^wT9vl{cJys8GRf2`Q0n5;piF)6OBO^%wfzp-5<F{<wpccxUWVyP6Zzbb_y"
    "Iw?9Tj~dLhqN`D+114^-yecN8tfv$u6s(A^YciZ0O}19BVW)-_$|X}NovK?X*PbY=;;9I&uOT6^Ml~2PM-v7roh)Q3KcVcX&#CI68ml#^l%(6SAg$9W;Irte"
    "m8iTla2T1W3@k^eVXRZAr!Swbd8oXoXsq2TOfk={@}709&M4=mt0_{p39Ke4aIEI18K@s92eXi=3msZ5V5;*Zq$u00zodw)c{JS{bezqpd!{j}8?7j?qav*_"
    "gQ|xmP^y0{Sga(V*DzqILMOPZcco9Bt0WJs*r_d~eXeq<Qm6W-_Ad^yFf|`3J0kp@Z=G}~d?+@v!6P^%3#Y0n@2mo?dbGW%`z0Q<yQ`eFimTtGRG?k19W65}"
    "Dzv*Z&?MxX+^U)+8={J@)1TlZWvW-A<`gq6u_z6w<R?EWFf?o`G^?2<2ck_Wk*TPqx|kZW2&yeC=`jAQYpm}#l_s;P)h%Hr?5ho}Vly7L4W_~~jI1>#bTw44"
    "#jM$<v8<%3nJ0oV<ss6lNvvC^x~yxMvM~s&-?3sVLnmRY&neR<;;6TiS|%$hV5S-=Jflvie5>m(ttRFyzNeF&awqgHD62HA8>9cJQLH7bimX>EtgN3KN*{8l"
    "F}uvDMJcAM3p3H8@il88IIJ!xH=%Z_5-b8TTBeE~w3MBt*QIl!hOf@6$*Ub26_nqsNs9p~*{tKQSS^62?k3f#8=AwLB&8@Lbg8haajQ5Q|EbBTAFPHbFQ~Gk"
    "zaS>7A*OODd8%6^u&ZCIP9dtT6(@_RRv-$T3o%6`3L;}H!W~&9CZc{F)2W553NFQ;Bq-6KJFB0ivM+w32d!wWFDZU01FFuVSR1^lS*)WeubK~}EUSO3c_EQ0"
    "NGXY*0Vt9vMXKE=ZySE0oSMd{g{S?cA}GMCs-@#8+Nt9zU#qAo=pz}NY^Y)@>?h3{PppTeLMR0!_9PXoNwHoZ0<1Eq{V3G28miQ*ry%jE=%h&?k|<O#WF<eW"
    "eyQlA<|tP)XDFGhXB9uM9w@{p<DR;!=&Ay&#jJd&*eSp$Eu$``hN$POw<!iFT_8Fk38tzfktn^e<)#|6<tMYB{wU0+Q>;L!UnF8B46O;KJt*ETM6B1Q=_>`P"
    "m?fL9L95-WbRLQ*6s@r-1|*@dF(!dBt|jEC^P!WkfgzWy2(3`4Jf2UfL#t4!5v@6?Nt>akM=WiqfFtdtza=lFjVAq}Ehh1vgeZ}r1}BFlbf#yi_^4GZq^edi"
    "cC4eJ_$Ku%z8=-BO|RjnA0)z{eyR~A7pY{VHz?O8;jHu~(WddM{H}(r)Gt;iF(lZlVkTuMx0^?)2_fqys-zGo?5nx3H6$h}(x$+;Ng`7vua?TFk)`1?MYc65"
    "TQD~)U7_Qi`zQA)v8-*OBM>Mhj-%Hoz^v&k@+}vyXec496skU<NhYDGOQ+7LcqPZBaUX>w;H%=Q$+Yt#J}1+%)2C^y4XCWB7AuD-eYEc~A|e;7VXT29aJERM"
    "8LUz$Osp9wlNepF<tP2C^`=LniK0)XPB9=Ti>!63q^2gT1gT7<=a}Ci2&L$!Z7kavWvOkYORAD9Mx}%+Q6QwKiYDJ1y{la(3$*wt(;$4S86XrR?yTS`;jFG7"
    "g)TO$ml+AA_adLPC$jP>%capF>#0AXQml|CWvo=GVXPahx~I&hV5@p4f+WMP$E&-k$tk5FC9n%L->C>Gcqo}E)vQ#kGAH7xS*87{fs8h!jj4yBKqR3Yj<W=`"
    "PpZWvRUzOh@h969<|%+A<)kUBbgK|0?5mBe9Id>fcqw76o~$jU7^>K#o+$gP6SN+)9Ic<Q&?M}rUA4il!Wd{K>L{)!ovgh!IH$5DCa!a!B_=l{NUY8x5-lXK"
    "!lyl@h@t!-w3sm|eVjBXl%z<a@1@`;Z>3)_HmrjxH>h`=Hm#1W*_@=ONwm!-Q=_D%8mV@vOsS@*RUTO?$Sge>xguz+&Mqya1+5V$aTwjEtgW%7pda3{AEbz^"
    "FRVl;T&7I0ex+w1bE}UkPn;8<UaK4-6sEf}2`We`OSD?C)t1_;EU6YIEhsvz&m~T(8Yh${u&M#AZ8e`Rr=*xD0jqtcb|Q%&;Ut5s>!1o3PbtYI-Ky)VdL$y1"
    "j3+@b!zlfz(lMf_T&!-Y#3`z=FsHmNp(NKRiZJr1+MIcyL?K_3lAYWzP9S-#e<emLyr@Vf%PuJ+J+FtLAu2$rX)2_xE}`Y4jxlwt;;gVJTp-n~b|~MboTZMa"
    "i=_gqW~>&lJSl6Z5;J0_O`YnXMko}maj1bQK`Oi`#jQ0YHYl2@Iuz%tld9IE5vz(H>YVr}KOW(#jws_Okr+uP<|d-CHn7I2MWd)MHLFWAN~px7LZ?x%{Vqza"
    "@G#J@$s7cuqpWbK{HkrMx2O@Vx2lw^c&JFTBrOD~k*Im9II36_gc-Og`l2o*ysT)XL9M*2;2|fdQL&FA(W>6ExvMOySugD=>#Xl3WUJ?>5UpA&3as*=M5RTo"
    "(X0F)f2y3P=A=onNhW8Yp{3%b4XIA1(JXTyOE1@`3@7EKk0slbWvSn)hA5_~geeuJA1QRIq^#i~fT|xX@}e3kdLY6sW)!F+*CD$rjw!Jt!=oN3L>2}tRHz`K"
    "{}`eu^Q&|!$uAWx%&f?s6|9b^T&Rp7z^TtFBdnRMC#(*r|EJtAEj53slN@R*Nh(${^{Ahz+o)Km*fy6ZH@MfWoh70uHKm0t1gAf*g{*+7LMel!>ZupB{UgP+"
    "0IQ&@kfSl5#i@NLU#PLDwXFTCKrK-$xF_W(y)>L5k1A6z{;K|`gDOIy$f#tef~w%IXR1Oo=d0YPaw#ArK&*``q^f8r{hJT9tEio$6P<1*)vPzG1FV0Zx++qz"
    "1SU?LJgfRArKA-li>of1sjJbXt0gKI@uoH_E334qu&7cg7^-_PZK?sQw>7w)U!6&+u&e#46etLvT_?z@kGT3Iho>i}ma645hBiqmtEqM-%A?2}2BRXg464DT"
    "h9n%R@+br~*ef0+NvvEhBdb+25v(U69jV8)e=<fOz%kY>2P>MSE-36JC#>D9cqa?3ovd`M4=KE?-Y-!s5*{n2nJiByN*>*(lqp22Dy$l;+o;{HeyW_TG&7nY"
    "KdbT~V<BT9Y$?mEBq*$<w=)JRd#R2ff2hJFNHa_yLl}K1@uzUAnk7B9Q>k94Lmn3;W|fklR-H4ckuW$c;V4?A46BN%*{Vt*0WcIMcdE7}up4-)1*H=&jH<D%"
    "5~a$dYb5~{e;)FyX)^4rR;rY&KB-Y9`jzymwX9Yb+AJ$2HLK*SU8+qmX(u)*U#3c`o~q2K9HUFGu&M^FmL`2C9;p^DLABK;)|TeCTPYwmHmUO~Ijj`5Q!Z<("
    "RWp37r!2K74yYX|;jB2K<tecv5+GctysQx~!7ie#86q7ivM|A^pd3Y{tf+aZM6J~<o2NiFxT=1qo~u|WjVX#YZYIa9C@h<w-j9^1mauZMsTQL!`l&Z9p)vHZ"
    ")Tu2fWu#!DbF1<!hN6e3jw?u|(Vict&9@FATeOs>o250Pfhqy5(4F6&NUP+mJ}2uUn<&;K{E&sJ39RlgR3Wsi6|C|yQmja#;x>&OCLT^3AE?48^rR-MFentH"
    "zav$u8zvE_;4KC-<urb*f~4=P`K`4mS*5xtKqq;vPaEJTqa>0t*0ygdAF7eHEhkX7{G0$QP_XSQ{4d@jfix|$Eu`x!o+<99lprFcg)FO>46M^8uqGv}jjsnd"
    "R4O<o@HG^n1|>8l=qL>=Pbs;i${}?&vZxOnKCtnt6s>%>@gShAp|^~yBcsPE;5W!FODPVx0ja*AZLUwN3LH)vJ*hXOpsHFVmZk(K#~os*KOI&oXF2ewN;G)1"
    "Ya$LU45sI)$0DC6Ex0qLup3AwG9NZA(yFU9^P~Z@`XkS%ccvvck0VB}CAog2G@k9Mcd3&cFruL-SRUuBAuR`~U?i-Zur{x@kv2!A&Z%^({;KULq^$iqVytW("
    "wkUO-;G|!)r#!(VMJvfJ8mP-P$0)-p>!Q}Val2=jY_o+tf}%aGB&;H!=_zI;^c{4mAEPiLQ7bMw@;SXTzbKlLbGK}$K$QL|uAhIW45?Y4A18>oP$N_--lhC0"
    "-l6z4sEx8AdNueZlPUhJ38maE;3;G^uPCr3A~>+D#wKbM<0-|c^Q+`INUDsfdntvhL8PIo^R$U7ey0+vG^?d0(W+x6FQ|YgTe=!46r~L(tRWYyp&c;03nxf7"
    "pcAyH6(-dsPbuE53%UO)$e;ooU8<9;E2wa&5hkQ5+dPaR1ERaAKey>Q%({-GUMO{>AFNoK8>tny+b9Dn<*Z33iYjR|imkq>Z>k8lsh&x=E~UMzrmzSu3@$Pw"
    "=rlyLlcz(ak*hB(u%KL?3oSCFADFlx>8jo^wz7IR(<6bR)i&p+HmyJ;$Pg$Vo11g3wJ1qA8L4QYDX%@J5v<3!z$HW?R=Cv~OemzR-8Psk)T|-4jTl6xD6qaP"
    "bF34iimG-eR;0Qu4i&Gbk*K$!>?sNzKR9<Geld-#f+Ve<mY{E=J1Ly1wYW1Wz9a)GN*&g$U@0v#xh6@of2k=ccA%g)>ytmO%C;J+lBy-AV<!?VQ>vJ&DXQ?S"
    "eX50^z@!VKGC0SxqcY5-?V1Oo9Ib;NYN+8koU1)1(5Vg~D6HA66f?-GgQZR+W~&V{yC`=lhpa#_DXhCC*{J+1z9{?}t*l9`O)55}2b=>Y3#B3)))s^|JTwz8"
    "TdD}F7_gouz^dsg%qTi3?xC2c8Y3VrA)(l#lr#3Ou^ad;%9*~PrZg$4k|OCI<FGq0xEr;p2&z`BnKDwa<f((I+N_=&xTlS{h^oLQV5sD)oG5K1N32z=QMK?g"
    "n-{*Jj3h*-$)~Waa5QivsUQj`upFiwgsa`RNvM1*%_W<oOea0E$*Eo&EHgeSd?{b5I;udd<|;y|Xeg&Di7*SOW~v&i#i)QS4z!=Ev?ZdYzO7j(v!i0Nn<>nw"
    "S*&s^2&nYC&n^`zT&-U@QmCvs!6ly@Sg(Y(QL_;lT(*5WQ>L`1qpUD2HKdLwcB;*&psS1~bE!e9csbrQoTtqxFu1d$O(pT0sjNmUQ>yu__pCm*3n{~%;WRU+"
    "R;nB~0j(P;Agi3LXR0qGjk55zx2j+@x~kbDmN-|iIijngZ7B(()vMPp-W3|9sGPE-0Vh-?*|S8fnyV`<7OW#A`l=qG#3&#f3AA@9&nZBmd7-o|gDO+GU?P4t"
    "Gbn*6>#R1sP8I>K`Z7JP`lm6hCa5MXNGOD?xvV;+gE(m?%&7jF@Vucq{jiIqbE*g_Wv-bc)*#F*XRDv9TCHj;jVeXDnmjbD)TiS)?kE>I)h0-+;;fgrJ-ooG"
    "N4p<Ax2&`#lBu~KYOE!tQ6n&)Kc@y71g&~HFFkm-_Mjpk_O;0<xTC<N3Z3O7T&z#8>?BvZ;;gi)yET2K{V3Kr{id)O5j)eRMW|>ikGdqMZmb17B&^dY%Qt7Q"
    "ry*dZOR0;gU8+_yAuJlK2r8(md>^frM!99JMY&=p(Ign22_DOu!YC~zVK~F4vMh6~O{~kScqUT0lp6{<%BgFph^MHwfu<L$#T*orC9IIDt12WaZl$ZNeWGrs"
    ">pBFd&ZNvBD6cCnSiIJ(0j)rhda56)qpQrf_Z2*<ogl=c@T)i}39>h=>m@BSK`7y{BPN!hSFm<AL^VsQys*TzhASYYa-iFwm95CG9;jX+fvnD~!>oEBK&>dZ"
    "kSb`Zc{PfxWh05L`Kk2|b*O!-JEtqKp`z6s@FK{t@u(IxCaq+wh_ocENT-Dn;k9hFH7KB@{h#71d@kRoE~q!AQ7QSUcq&}97c4oa7!^UL_b7U&voH&ty|<Vg"
    "Nt{wCPOXk8#UnZ*mZ$ZsT`26Q_N8+y3al+M<*ORBs3pH9J*BCq+pNs2M7EHlvZz!j51Yd++ZlA7Xr<pE%&~#2_b0<9DKfRL+A~M2z$neE!6!v1SgbF!Z>v2h"
    "f|2H|XqvXP{;g4`OCUKhqN-Z0Frx9STCrEDqOn-2njbZ>;Gwr7aUU?ILzu*^iL6$rxT@Wya;J8(kudYEc&Z>I-n1Je*{D;gv8!hpnjBNE!z^sH=BV=~Sg@L|"
    "WvQB}v#75nSuzDGho{!5inHsqf+%V+ZmEi=l(E>au&V&A^sB2Wk*n&kW337$e;_2Q2rAC3T(Z@u@3RT6o~Ng%ag>3jqAB<&Gc+%spe)ax{HSoKilZyAIVYVd"
    "W2p%zbR-zGcC1h)i?!w`rm8R-45hy*7AIvXz^t7iqapdJA}RK%0<G@11E=kxNv0I7m8j#Y^p%b$=cvFZ94c5TCMW4KHo6C<yR2BW)~6gEho%%Ggr`}szc2o!"
    "x--?Y7L(JZjVw+p60F*<Cn>C?vLf>(|EnP^d8`<$Vxak?YAh(Hji?PDb0%CC5vYi%=q39sajf;C@~!Qx;H<1Fs-I=5XsyAi@RjJHbu3FXajPh^VkNPp%P}Ib"
    "wV$jV^eVHdrz`Xz8Y!8n5FaNc5uO7gD79dx(=Z>dZYzl@9IF(ppRCCsL9uQn8m-lgfU3oxGbB1RCMn3TS*qNp#~u(dEGpZs%C$nPUaV@WT`0gHhO03taikNd"
    "<}EfU>#Xmm&@!7Lfhb`iB`KaJR<4X7aw{~k*rW%pBB*OD{HC<BZZrrV$EpIfK&8hl0V;^7Jgt>2LaiRB>#*rA2Ptf$9-+;si!4c}O{+~Dx*fo&p{5HroFq)8"
    "_a02BL$pgQe;5)hGbY?9q#|Lk?j_AO8z=QD)|^$ZBMvK%Ppsl87celWz$L({oV4sEO|57!PXeu|gs&g0{ifTfNvvC?86+yIQ>(tD|E*0X&!onzXR=n8<um#+"
    "6Rd@+lq29IY^>R&hcn5aWvh0oj;f+0TBORf2%qFG_Lokj6RZC(^ClH0F*bCkP^20wF(~{aK_s0cfh1(9AGNWp2&ylwJF%)KCAH$B*_<3F;+lx8Td2>liJNX7"
    "CajU9SS)lPuPZyOb1I3ZNUP+kPo9ja1|~eIjT$nKxh&x(SgKg4$|wUUh@)OBYN*1bVW~H&!6+}PwyDq|1S!9(@2Qh31*o4WKPrYGt|_D<At<N<DJBmjHz?Yx"
    "9;eHw#-%Z%U@3$qrKk?6AS(u>r5!*fVWMIss;By<8LYOc4y=$X#;6!8^(dMv1gN#6r>iQgyQdr{K&!i`)u~6Egc#c;yc?e>Lmn!g)~PC{yQu6ecc}|0b*ibJ"
    ">?WowkszF`pe7v-BPp0G*`g7u#3E*^U#p6%f+ck-1}urFD<T0MX(rn&C88s$pDR|P3#>{al&gg-$*ZiZimZ*N;jMYK@GXz1X{lZ_n5N4wD=9pm#jxccuC(nH"
    "V6<%}TB;YRhO1(rW-0%o*eUL;wkVpb`68632QdY>*C~xAd$@Zkgej7%n<)S%-lbS6J*w5Vx+zAjJen!4I;Z+9;3RS=)Hk}OCaowSQ?;zNE+<Sgey9Z}GPND8"
    "R;#b6iK^x)ucwZ(RICN8X&NZ4vMD31^RZ>Dv$D3FFs5m#n<>4d%&E1eQ#Cs(5~!RhVyY~j1*(U%o~a8phNOWd=cfm@%qJ?X*enpM3@YZS$tusHNudWBtR&Z{"
    "CbTt<!6*|b0k)yDnY4~5t|=;?E~JX6aTczle5~&gFrbyDf~74fPOP}A0<BXtJg4umjirw%ps5ovvow#Z0j^%7K%87FAEEdx?Wkm@3n~R9W28YMHm$C;nl68^"
    "jx5Bil`n9tW+eZtG^*q(5GK7T^Q`tI9ISk*GAo9xTdQR)7p7sThpxb+v#fQXCn}mH%_6ZeNv&I-IU$Iy8!X7IN}-e|6(~)t(4;mj)S+9Y#3Az{Tr(7>4k3lH"
    "SuB|={Hq$L5~@Tjo-RnOWhs`aA}Fq%KBtZ~E-Y)Z+MeE{mZ>%`y(Ap5uC#%!1*dH#gCl*S<)l*_6`sVUB(9Gq0w~R=$}Y~bh%fG=h#~r{&Zy?4^COcZB&<8D"
    "U8_o^jjyvT#kR*O#Hu!{0;H3)!>s=$(5CS=_BDK^q!YilcqWZ1W~r&FIjf+aRjLlA^CTUqe;+X~#<VoB2%=Ub_%y{Rs;;>x5TrsHV;}<^H>)H#FR1OTh$ud="
    "6(v_LLL!c=H@APS8xWnTP_dA)%O{bt-lnoCY#zp~PozSnekm6sN-KY|(JTBa)2(+XrX;N?SuZxIhbNsdAE=)yE3j$``K93|BPKVYA}0?L!J|-}DXO6+(4uy="
    "FCgYD_aQqp03F`3y0pWsH7ORXQK+4*;-@$!j3SAm&9yctfhSX{4>EbL1~gKuBB|@F_pC*!*a>s339L4)VxCkh&I)|COrScTS0xiEo~BqcsjCsIAg;f(KC;Ig"
    "dMj!sU#vo`aVf^8#jL!mgQ!8Pq9O~XvZS7~0x&4B^Bfqcp}3W*d#328WGIuYN33$J0h>p#hO2BQ1Gd4eLo0=?hNc~?O*GUYl&g%N$gwQ4jI5n7W+@V;sjVij"
    "5~isrv#6yQ(51&Raj4}X_8y)m;S<N7L#!F6f3Yp5_?Vrn>#1BCII9yJ<1AYq38tnX%9~=SN~9aHFs+a>l&S0>u_)8DPpqz}DlKQK(W<4Zawkb0@F}$r6{IVy"
    "MX(|mbS4m&_O$pOIJDoW1+5Vz8LUw$H>nM%FC<T^6ev(A+$lh;3@{+8`y`Juajd2{Q7H8#GOcvARHP&)ZX4n-bDX9ms-Z$5AuVRBxe7$2aw0k#4k@KKX)y-0"
    "T&s#IW3_#xeJdK6)~M#FohON{8K+(@Bczn6{WhPhsH3ejWuQzf;xwQqCL>5FdbAC;Dk3j0O{a~Z&@_9najab|1RZv#?W(=B&8!S1Sg32On5e9&*0y%68?x;%"
    "Wg*V2Jr%Dep`sS2B{E1L<E6%(hNvQ~j380Bp(XY%z$t&Mb*%2QFRN1}AvM-0l&H5V;HY7&aHf}}qNqWv7O(ZGLz;~wo3v;&;J1Y-U#UbH4yyy4)1m~m(<gwG"
    "bSNvUgse`yVYrs3VXKZPGAqM8UL+zWk*#SY8NENOtGJ3hu&HhwX%RW3Bdy@3G9{WQT&i{}{3W3~r8(uhqa!06*}Fp`;v-q8pelr(RIJ%2%B;9Jain3ODmW%6"
    "u_ntoL97+5JG4x#GZ{Z3m%4hpd8fxX&>YezjxfS3d7bc}`l}Hjn=F;OMJbJ-2PVCvhax_#!MG}{6}{3J5GfQVxh6lWgsKE1Sg)w4d!~sVt0xL5(jq&)b|o7)"
    "sHny&e=8WYAs3>faxkYSKB8=^n5YmW`X#ZVL8t|-5j{C4&mbbHP`z?8i@PbL;i4xaF0S~fAtxKV<*UH0s-|=%?x~i#y*m;l3?|z)AFSvu@*!QT`m1%g>bc6F"
    "$hb&8zp7-c>8y^Zo+;a?d8kXNcc|VYldK#$FgW(K?4@2P(zY&|nxY{ny(xSgZKe>Knkvt^DJX8LGBm`chn&PU5vP5q^E%flWfgs_&bwv02&n-)T$U`N7cJwi"
    "T^S&v#;PZ($EOjg4yX+r9U{M<0IX4|V7wWpc)imy<EUDYMJ5ZQZW{$41340@6R9IA`l^&5=BCuVHL2V<IHdKgd?`*WHzrf6T{!M3>M3d{tgM%<T%yb+MWj5e"
    "KRDK^i6w=njWqx@v%6=ZZK=5;#i3rG2Cb*O*r-pdv#JiH4y+2b2Q}U%dn{A9uOKP3#VV+$Nv|R_L!wP1|29^uC94@J{hb-8M4=?EXQ*ha^DCVp`J)i6;;frE"
    "$eQ}3<S|<*lPV-EHLZ^y)G4W;m6sShN)y&8FS+%m9Got<;~y%h;I-W*Z>cRLx-v2{X01;sGpX_>s<oG?;H;jj?jS&_t{W|+Z>+$pO01u%Fr&k)KQd|_3pl|t"
    "tg2G2$fO*kbeNZ`mbkko{U~cGsu*UbB_PqTt0I1}w-XDbaSy#YshTOOJTM(CKB7M<iYX?n@+_Gt+NYVTytFS4kSZswsWwKk(y$vKr>qNx>mdZHU@2QTuPT<Q"
    "imG6qQ>iAhQMqiaCZYqlc&LlExG27-KCj;~0w@fvX0ooeVW;dU!l^JVzN|N`$}CDK`k^Z+_8=rR1hxOL#w?Q_dofifU!|;=_NV470Gv&%LM2i*w;^||ADc$6"
    "^sO=^$tHBIRkpJtz9crJ*Rkdm(kKkKM5i>Vg{wfX86X0xJ19Y^-Yi(PL8>P$H<aR|i>PO(ji!<&NG{m0nJ926il(b1S*xv~{vgkts--h1h^@dU*r@R{i6ZZ`"
    "7^FO%Un-+9@FPa78o9ir)22GCQz(Edl%yXk9w(6~>9w|@e5+;@-Z#{?u9&8&3n};~6(u4nwk26H9<BbWGbi;Z1sS`yf~^6phpPQEjIGEvI;b$L$*mo(P`8RC"
    "RJ2bzqnZGse<n{M3#5LhAgs2l1S=n&M<+ux`Z+l;U92r6=CyK}eynFHAtiYwI-AEG=O81wT^&ZMW-{rW9H@je-zoyAkT%Ms#3s-sOS4<G2`1_=ZJ#nJ&NL{k"
    "oFP}N*(iRj-<%vYWT>;EJtP_^FRh}fhq%S5uB|PsYaxlNekkauGO59!8!^BikrcP62%&@??x-ZLOd?A)d!$sXMymX_e<0GSRVA=0L@9ZuO{EGaSDSvT949p-"
    "p*eD_`KtS@NVyp`$F}97ud70-;jYalIH|-l-zu4)upTy^illxgXF0i{NSL}bOs`EjekO&h0j)~3{kJh8pQgn)Um<WA0j>C~sVXwAm8t8T3@SvYnyBYEW;;zJ"
    "Mkxj*O0oYZtQg)b60A%qR3<g9KcPsp#vBf!Upa88lc7g9_@#d;LODpLm>Kx1`!f`-i>fs@y`w*s-8gQp1FDOvL#@H5Cn-)U6RD}9i7PfLgQ?G|7pDNAv!?$r"
    "vMVL6SQpTydzwe6|GC|j5Tk3XG^~{&&Z?2P3#w@_Pc3<?#26eiL!~^eggHs6VylWP9IB(FHzrW4i!79^bvS}1rYLx!p0ZOoFStr9M5#%j<tMNu%qUN=sUor}"
    "l#gF5F|F&cKcPsNG^mEOIIuf3y(gHd4XjWwx~>wQZYl*dP^cs!N1P}S?ksn!7$i9uZ6S3hXR6Akr!pz5;3g#~8nZbioGjj{f~OOj4XoF!gQ@H&Nh%mA`m{2y"
    "X{6<=^es#%hb~?#FQX|bFR*eeE+u;|f2h!`p`?JRNG881&8xC1NT{e8B&!T4_a;!76{bF{w6vitLM}2eO{J|Tgd;nx9xEoQ>#gphnkgVC?<i27|EcV#p(jP9"
    "Iw`!P$|yWB+9nUJW-Oy4awNB;Ev#~?hbfjK?JN+bxvU?f%qiZfhOUz@rMHYM-xuO5H<zTVU8EVV=A|bt{;Y{62CToV5;Huk(<(NzysI!PccQ~7lda{n9JMW|"
    "el27%%c$+Fr6sH=6ROLti>8dFy{jvxNT6vq>M^OZMXLW7{<9M*+NL6=0wz$b2%a6UIjL?jn=8YlNhuVnyr+b%s+jR2h&5d!`yflG3AcZ`lOq<b=$=NUHmka&"
    "maE>V(It|gqpB&kIILu<0<0OVNuoBVvas2wOtgA1!XqxMho&;80xJ2d#x;W^Z>sL9NS%x(@tYR2fUMy)-76g^RjhO|ot@Dp2Q<1XX(-XE2`62w?jj(d1f*CU"
    "=CbUh?W<QKxGj?<9=GWsQmJ>NccuiFk|#l~$0pAy*CP6=P^`HS6|;6Bh^s9#uC4W~;;a{_&8T5AOfq?`1+kj76Q)ifU#z+#8?4r^TqH53mKoD2hN$SVg|EoE"
    "7N~M1urhriimWE9KPajrovBl(cqX;2FCh*X|D^M<CaC8yg(a-1H85<eU7?;Sx3$H$m7lIKekcj3z_Q$<S*M>Oy{hq>AS>s#1SGqx@u&==`>5!uZlvQOmAAF8"
    "s;R!GMWxrQ93hRU@H0iKD-tQF;vgcb9wp#2(;%QME2Km!XsR5sL!~>e`>?>9zbNV`VJft!XQ;BM<f&Jjakw8O^r`?TQ7k95Ry3*>u&g8{maGS;o1~YnjV0Tx"
    "^(M?GxS%k!DYzr03Zy{1Y9-{i>Z{+LpsqSND>j&?x;SjKd#oxZm?zpS<szi3L8x@7RHjj^3lx{P8nwPV0;riL1U0gs^Qk%|s;VueE2}W7FDXB;(Wt<tBD+PZ"
    "!KquhW+u9n7`=n4IGA!GIXS{QJ*=R*%cDc8E~NRaDyw5DXRI73ekm(Fg(&!|?5uH>Qz@092QAemOFGsl$f6@El&jk(AfeqUE4cux>ZIbR-J&%e9Vw+alBy!Q"
    "aH#L3VW!(R{wbxdA-Y7Yj2&dGS%VU+)~S-6mX(1i`l_`k7$~BukT)E(jy49QEUg46yQr0_Gp7<Uza$NyOrd)uYO8>?b-56#2&}WPUzirSza2ZQproiTqpqhU"
    "PO|p0hp8$i9xXr}-W@b4i7ck59HJPj@2QY90kZ`)cq<;N6S1SLBCN+HT&PB#&#W9OrKN4IFss<B<FA3Lf~;k<6RcyXBe&To9w1dLv^My(B%#Z;!ma)$CN7z;"
    "(IV-qA*`dSGA(<ob1XzD{TR<9{wyD#BR09HsVx4j>7{Rw(5iPPE2ImgwX~S3CZ}bfE~>mKZ6&;!AS(&8QK@#Qog!*7T&xtWue=wn$0uT;c%+amaHX~^7N(da"
    "4Kn_zW}-ElH!aY&8!z*$04RtW8y`z1eXGeiGN}5ha~P8>*s7Pd6g|4DyeCsUprej5=bWpdS0NL;-#5P{nYN=iqpO{$>n4(+&!LAPd#vgvRF#t}0W7z%&#tU2"
    "YN#D3iLP)d5GpDsm!ui1P9=^c4H*!=L@w+j6gcH3>MNBv-Ys3KYB*)27AcUPXtTh)_oW#)t1301X)g~dh^Bie;VE62(<z&%93)vK5~_S16s@PG<FqrQroh-S"
    ">L}N$@+4m#yDdH$!8wwqiK`zVtg4%=O(_*B;;d*mC6^DVC95pHd8xLkd8Ys=k18%8#}-wqb*JvEUn10$oi>XocPl0<X1A&@d8r4WmM66**{b>(*q*Swk{{_N"
    "9;rR6B&iTBD8lWcqpa(^h9$+c=BT(OY^P~H2r(P1Pc&e;8mw3*_$c8i1rzY81q}40mnNpG0hoEZ{<+#XF)0zL7dtc~fS-;gktuB-eW_%r#;hkjVkJQ&i?~iA"
    "{;b)#ZlC)nDkLbWFsA^eZ#9-YTqs((2d#dnkG7dA4h|2YJggd|Kq#;<UmztZXDHz+{uOkk;5+yrhc}I+!z>J)j+_>#wW_i#BfY<@Q>#5DHmo2iv>OX8OCl?{"
    "N~rcJa4g+Gd!>%CTePB@(<LRXM4_ZBH>h<h5Ur1?8oYohPptK+r95=I?lof(7_A2!rX&KRu_InSMxVZy@S@(R2PzFV_AZT;IjowtM<DmCXR4;8&Z#jt05^H8"
    "*(!vym!LbPAF5X=$))<NSF4?>>nUj@f2c1u@~|{EY^mI+Gdbp<8mzmlsjGG*+bE@=Nhw`8-zU_oku*WA8LK~{sH!<6)vnyDj3f4-9y9PV8>%I+x+487rX<a%"
    "o~&6J%c~wFEv+@UZKVgQF|0<YY^;N*1~`%)?lbT!0ISBROsuV{y{fb)&!A+bFsA4oR;YulUZ*83Um~KkQYl}h1DUrrfuLfpJ{*UuV5h39!5m*D4WghZ&aBa@"
    "NiX&$jHY=X9ymcMgfq||@~TUpW~ntN9j${jWUHvC+N1ugIVUW!BQjAXsH|Z!m89;oqpF6bairTRe-~P*impnuc`O?z5FZ?rOs#pTLa0Hf8mzpljI4Ph4zp^t"
    "f-IpKr7y-BUZK3Gi6ZAEAuSuK+bMWALaYTSmYdY8oT~G&sjUDg;jnj+A}Ek77OYLLGOWU`D<;??s<nNv-6}39@uI67nk<*FlO3)n4<|sZEiBfjqNE$D`L=YQ"
    "y(P#gH>su~1D~TL-!N>grzT>n!lp5#fhQj^^Qh3V*r&2Be5p#U3#>)2Q<LqbnV<C?h?1|ORH(wMB$!^T3ArAm@uMZ71}QVK5Hc~NHKhV2e5@L(b|?lfiJ~ef"
    "-x!%D*QoQfNWOO=Zy8Rsf~&EpB_0NozO7fXX(VeK<|u2n5iDG&<Sh9o=pizoWh=)f@u<KUyD5vU1*9sjUm%hw!Z4kmuqVQ!ZKd@rZlhPEAghlfvaKVS?zix;"
    "@+9@77^EAm^SBnMZm4~zn5sA>+^kQqzn0l4FQqlGiKUOJtQ764=q$rFBP@8Sc^)#VO&I?u>$Z`s>Z66Q<tVBw)EV@mv8z`W%_q7ht0B51b0}S)g{kl~nJ8nf"
    "!6izj#HJ;+5Fs6~?YLtc&>)2x@TPvE^d{1%{jAU=n6ZK+E3Ks`_%y1fq_U{0T&kBLoF-=|MJsNx5v)h67M+qRJs$eGBtfwypsNBjTBQ6sVX2EL&av|(i?wE`"
    "th)9&cB`Z%U?R(->8Q>qh9zaI^r-(R*Qeb&5j;7ymMMoRZo2TK$tnjM<|#X@ekh2l)FyYfQK&a6!aAZN^(6W^%%u7yO|cv*@T4_~L%Dsp8LHQ^1|?9bqd1_c"
    "@uw9k7b2!8(X5TR_a%*_d#mQ8KO{IQTfGsZ{k3hVdLp0}H!QcMxhmx-zNh)B*p0@h>>~@Q;3X!xgQx{M5~@0_{2*zw7ABsoRXFdb&#4il@|(@6wWg|~8Z5e}"
    "`#Pnpa;p;_5xmzlZMnH9xF`1}k*OA=Rv}Ql4kN6k4=OFHSEuAC)3B!~*eIhjEu`(W6CZS|vZog|<tvRPI<VBVq$Hc9%B#jK!lZ_(Whp!y{UZV(ysQ<l)usWn"
    "Dy$HwMlmF+XrX{8?I%B=KB$Z=imX?;K_3LB8YB#?@~D0;!ziRBmMoL0n5-(Fa<rE#I;#ON1*-WeGq5tRC#7N}N}>d)wWRB{a;V6p<*4<jA*=|j-6jmBeX=33"
    "LL@+;cBh@BWU7A%?lIIL<fLdOw5IGNbf`3|cdW&=_NNURBP6t*+$A`yQMKl$^{jELWhfk}+M^(>n50{#(l6d67bi#|!!b0q4>EQsFrH<s&7xH(F(SLL-ltir"
    "TqZCG)~M$!6uMEW#}>{l(G`)hVyBv{ai74h?Ww&Wcra$Qx-2RsIxS71A*qzD|0=&6maH?YdLP)T0koGOK9cMrS24P%oSRmvt)_@81S^giA*@I(Mkt*ngCQHM"
    "!>ntuXO+UIgR3f&+o$g<2r6Z;?x^9hRH{&z+%2524WO&3FDP&*StRtdhAN4mc&1;hR03(MgR-h3YAqMBxvCK>I-W5YpsMJonKM-#zNtj3JtbiuX`*2<N+6T7"
    "XB*WbN}?$(TqaPe%Cm;5bD%7uuBh!TTc++K7NI#Pgt5=8t0++<88L9NVlauG<EPM|?XBCLg(bu=qb1?3u9sY(s1lU7(=q$0;3WkvC#+yJBqidkL$3=qx3eZA"
    "Qnnf}5~zx)Q>UG#o2a6uI44@I!K(@&i>moEYcXoKA11LXfVC5>?Wd$E_o<$nhNU>JF(kA#ji>~xtE^$GW*!qU6RI&JlOdL?<R$E@y|#z6hN%WGsjQtR=e2F7"
    "rJnbqCal(}+NH@WuO_#wr>SWTFP^3o3a+xNvAJq6=OZbs%?K&2%O-)U?lJPH@~lH0->1qSry|R>ogMozBO{xZ1EH8D*qHIE;WHeo7o;7gw5U3(|EF=JLn#fY"
    "zP7HYnkuX!>ay&pW3+G|52j?MFsKQr|Dh_dv#bb&E2#vhg|A6EkGGJlEGiqar!g_SWT><zx2A<Uqc_hbS2|C(V5P(<%cuw@_Z=-LW+qK052%=s11fI1X1Fap"
    "Y8*r;^*bIUq^F#!4=e{Ihp8qpBB^9M+^UhF+qxq#;u|TvU8rEFZMqh!TdE_hJv=fuTdd2tEv?)j;<&)47AxT?j+nqG{Ui@L{1|7bG^%|pkQr5}*gZHR3Oc&9"
    "XC*T#8Z0U*Hlk6eS*y+>+nSK9Ppbo~;U@n%gQtJEek0hFD3%vIax0@WWWA~=i?L5Axu@!}YbbRqL?W@M+%DUoSgMaJMLege0Xq0B?Wpml6e6D{I~(ggWvN!E"
    "*{Aa+MWg??6PivZG9|_^Ca9k?3n-VUsIiN)<gj`vC$dU960ISus-PIBzNk{F4I<ee>Zp4h<D7XjRybNXdaA}OQMOGD5h*Ysi>5j#b*e3|i>WKQSEVp3x1NC_"
    "i>To(HK&HA9wIlaYbkS*YA&}fe5!#mDj0LBR5p#JZYR~OBdHmvI;x*FyQrC{lBIGTE~9=VK(_QC?lNL9Wu{uJ=$rAW8Y};%gSxmYdZMf-6{&=(7NoefXRE?7"
    "aiJQL4k@*?9V!~CGq3ce9;8~P|ER32Pp09cDk(;v>N!fR!6E~#^0%@$qNqG2KC2}owVFJt<e_LWL@K!~m?>DKJuAV#^*jcxH6VsPd8#Bm`X)7}&#|$;ioAFp"
    "f4{Ro+@(XCqA9|sH!YW?d8^+bW-Jb@6|2-e);-m@hO9{{lD&1PMJzR-fv6U(Xsg+-Jg7px`6^PR^gBr}zpPh1D=m|kGCb%c7Ac^p6TBz5FQN@S#4fR<H9McK"
    "NGlPi{iVnh*r_Qvs-SNW*QrL6At-hv`n;kjF1$N7f}~R*ajKCfaH&YDMYzDHYA6CA(=5NN04svO)u%B&A0)FS4yjPLNGdI}S2yS^X{^|g1R{*3awexF$tqZ)"
    "B0Vpr8Y6e8c)kBSKfZXO?krX*y`xa5Pbn3>G@zuYHLJ>?i>$dIqP66ztgJ4!5Uif8Z73e5f3YMjdbJp-^s0!ck*N`^Z>qc~i>tt_=qTo@IH|g;%&a6a1~Rj)"
    "IjoAN1+Z(G&?ayxJ1B0f1e44g)U3R;M<|*q>9NPC&Z+w-_9c`Z@i0{k$*T^j<+D7u>LHh<O{$@)nXoRf`Jk>O1gwlGhpfG{qNZ}Czo|^2CaD-CqqHKdH!zZ@"
    "n5o*Ug`!NXnj|)z_%cDFU@2anek0E$Xez_CWGIg^3aHyCrmG6H?jS0pezG_z1S{?*N~xA97M!%JV<wv=QL@gem#8)+hqCpxO|+V<o+1RPtE(%l-mIIqizqv)"
    "(IdVmN2oO-ZLRpKdaT?r<0BQUAtVndMxcW-<g6m4*tA)&TPQRv3MM|OU?AbC3MZba*&+t1r>hJzO0m7OmZ;vIjW6J%L#V2$p&6YlAS2BuMi`+m4XV(ooiU26"
    "8LCaFC#JZmW+F}^#;hhN1E+boA1a}(Kdxvjh_ofGo2cKU1}6BOBo%J6mn57ZhbO40FQ<B@%r2{`^RTY25G+C;FtCCwVxi3`i7Xf;8!W+~5vFRUN+@ln&m}3e"
    "8mm>B+A2aYRHHqxwJd$GFsr7iS|+cpj3`#3=@#6ey|DYJy{$N@DJVZEDlu-W2CNCD8l~|h&8jyp`>c+vycravC?{ktH>%aA$*b5b<E${IoS_4xN~;zsv#!Xj"
    "ZL$%u?yRVzVy2KK<)SFByd_E`QmC{irzs~d_NBVB$fCoMcQJ?;!Xx^mexdFnH7JOo*Q=T}2&Ad4p)vZdDyJ8<!y)`0{HRGOM5nPR2dTri-=tuy5v-o3F|=u^"
    "Vw=~fCZuYiE~8zwB9s}dp{wGmF)X{MyC(6hmaO=xZKfQm2&|5(@)=jGt}y5+p)Ba3POImvNF`<{6Df79f2GQyLm>V%tD%0aTQgam?4bCnuPcEhi6oYuo~7!k"
    "2DWmjX07X{b1sah)G?f-TbvoJWTdL79jCJ|0UhJ2=c^*B&Yc6gDKqh?DXrc%pe{BvPbhRE(XbD_WVmpsh_;Y9Kp{mWj}+6HT&8!ZAFyqyoT;g)Hy4RA<~1$0"
    "s;dK;P`nhTbRLtWrYzMgwv<}2cPJpgIIOuSDl%@dCacaj9VWLWoHV^5+^jsTFuDM@5v8#;nxN*QjW$#!>MJg!^CGgQQKf&XDJh63mlnC2rJ{Bt!@VvbWw-b#"
    "z@)dJ6|fd47_ADYLAnGTy(*unsiqR8gQ_36%NqqdIH?1y4J7Qm+Lk4)z_xC#zOEA>2CE^h?jv!WkE|pX$2d5nsI0jnr@S{X`LvuRKdOVIqOCzGg(x4sM4{27"
    "J(2b(Fs4Pb0lHx#CaCqQhpyo?1gq$$gRY0DD=7ykJE=OdM4$Sl0U|T42$avQl_(V<<D~qoJ*7Z2Fd{!KrKtL(DV;;5o}=C?ZmNQ+DX5f<`6`q)Ri_Rt-6+Pa"
    "mMMKPb*Eb*1i0>_<0ELLp0{=~ZmLYPX`yH(*f0jAoFzc2V5DRqb0)|uBBDdBex{eJ!>1yx6t-=uD>e5lDk{(*_!un}|D~8ATsOce;G`0&=cVVYWGE1&{wPqi"
    "Mxz9nGppIMN33I+AhaB#o~Y3vL@3^;gQvBmf2=*Hg|L>ZJ17h(zc4^0;<xpv1t>EnhoCzp-m1yEGAo*^$foJ1W2if+q^ldO?xsJoyC$`*@2P+#=ckCUf-`KY"
    "Rj=B#ZxGEZu_e}~%BlvgYaco*_N*zawJ3qNZmb=+$Sjqt?<||BA*`jVODHEIS0LjiaVgHJYpf&}RkjzaGNKG4rlaH^-7B&q7oC8ghO{{*mL(f7%dEsCRkIJO"
    "fu``O5~={G03p*GV<PD(nxfw+#3~pk9;t+^@~#}TGAlWtS*?Mj>ZJUsN~&9`L?V}*uB#lQSgTAoQz%ueMXR4BY^Yl>g(xJhGPkL$9Uq&dA|o0o|EIhs#jSIs"
    "A-H-fG@`qre>AAGJT6I^HmMD!nXM$Pfh2&b^(6J0zbFo>ld2oEjyd)ywxC%%myP8(?<O3myRG51>$Ws5VYqWQ5uy94!>TzX;SztJ;IkN@s2WWr#3i9MuQw~W"
    "V5C8;Q??JQ8?5RP9w?EVQ7Kt4EUUD(T`0b*V><+{jjlg7=B_EN<v97QW+M)u9kQ;wMk!S|y|64OS2Yo*q^WEtHY7us8mb4pFDbOBZ-YE2(IG9YJ+mPyMZABm"
    "8YYb!O(%CFs;HJFIy!tSft)HSNug6GDw+7VMX5(O1fYE@d#k6n8mGdnF*rl6TBIAOS(=5kjwb7x11-lZku^Q21t_E{Q@1~>4z(#I|C=iz8!X`}7^_9I_$O*3"
    "Zm6ECzpIM5Dm&Py&Y}sbgr6%qqaj)<;;cq6ShzE+GP%q+2`zD}JS2!K4JHhz0Hjc=RjOI57b!6@$v6zRkgE)=lDeX$mnns&Sf*DjqN={Guq0KsOQ@xuZZRIO"
    ";v_vb?x{<wgeyfU!KCM@<G2L5cdOs7rin%&2r$I1YAFb<a3*!3>ZLWQAE`ztkC;%boGDqSlfA^Mbhak3$tk9!Zm^rEwIzR<2)mG+yQ-}x1FUx`VVC+XUY<@l"
    "D5)kY3N7inH7UQZJS>Q%<0Ad5h9<BnIGQG?>=2HoH8{+y&>`fk!ndt554q^2lNlQx%%Xj&TdFL-Sf>)Hb}6tKGOfzJ-aQDR8K<kZcc<I1Kd8wn4YT~U1h_#g"
    "o4;*2Dj_|s!6nG1HK8LYoTox3>LwnnrYRRXI51nf)*>4#1-I-eET`_Oh$~F27cCI3FDsqAUYxO}3N+I$(5WUlM-)!1*E-s)3Z|1OqP-NdnyTzM&nw|4UbQr>"
    "mMY7Yvni@31{im^O(^Rl77^g3FRh%XDz~pB;JRKkE~F!)DXHG9+bQs@$E-W4lqC`<(IYRc`<mLdo~ao-Mk!k)O)1v6oFV_PU9R98vaMPZ4XUf96D(Ds2pS2j"
    "=bc)Xl&B%8u{0CA#khv3GZ|B*hp0}dEheM65hV~OG%Dw%HmZ*xK{1}IMJ#JA>ZBwwC7WrhR;}%!OCt;*S+KV+G^{G9HL5HoS}WA7a})!uU8zhL^Cbo};4J~I"
    "FspqcQ?ME({V6%9h#aw|qouZ}YN2;4Qzj@a>@sJt<0U~cFek(&9Wvi1>8g4pI<V-fi>WN2>7*^FP^ZtYGANUpmK`3TDyj{*c&T5f6RQm={HuAGMlIJVwzV5F"
    "PMmYBUa7hxAT2kgtT2iztSN{nfh5`?r72>xpR8#nh9Jo%Fdk{JgDq~T6fj_?q$VIJO(Y&8m@7@BqNqur=_3CoMl7?OsHcRd)Ubac;HIFcfULKy#UZV+q$~w2"
    "`l$J<_M<hZD>cQPoUD8`fvV>)yC_PirmiQme6-IhJgX5h9jei+87UQ>qpPW`H5Co2NSXz$@FQt6A~KgOY^npSAGAH3NvpS}Bdo+AN}b89)}`tuUL|&#a5i|Y"
    "XB=uVFQi{2XfjQ!FOqMYsI6+Sf2nsd;HkHuFECK845-4EL#kq{;wZ4T6qz_E@FWK)EhsH1R-yYLl(*$AP^bW`0;<a+eJBGcr!?;<5~6M-h@^`igQZNhq$M{o"
    "Iv|RmGO1OyETPV$MKN%z5hRbR5T-9C%_9P=IH)ouZZzMkswi5iKeW;()30i*R;bvi7ah!}q@gvmbgOx(Pn<FzFRfj(9W%2h7ZYqOny7IucdXx};;=|8Ewr~N"
    "3#|k;RVg45fUL<W$Eg{wfEik>pC~e&xgqQ_12#*r3a5T3$+s0LJgI7@#VAp$QYlQS=pyp73ahH72&~Ak)h6FAbEyHT?l$)+l^$iNz_n<v<Eia0nJ29!TddWq"
    "rzer1cC7WLVjjt~o~c19;GVZB(JWA{4zRzh6S$o)Y@x=a_ol?G!Kb>V@HSekU?|h6%$lF1NF{N%T$$Q6My3+0@g(H5R3;Iujw*R2m!zU4!=#cRC#p!Nx1!l5"
    "fF7Ex`>ar{Rk8rJOt%=O|Ep-6HLNoxYo!yn!K~A%6sa&IcPs6@XTPlpL#a|Yu_o3&M;=$Ij;zDHyS~Y+GO;y4;3?h-S{yPhs3*m!{wX3KfT>odH6U9)(mr;)"
    "yCKD_Yr(ZBu_5f5dZ@!B0jZd(ijm8~-KAr#={sF00HfbJ<0q@Ac(x0hU7|iE$+;fCVI&VUSDlC)9X-P#aVX}dq9=+OFQweA{HfHe^duE2m!s{h<iKXCQoZUX"
    "&??O%x+m?a=Bc%(y}S-38LKEHR2}IkmnjpzG_A@x1g)Vf-5r*~pQse8{5ia;yeki;0jdC~RV6qfxvH0}(?DaRBPAB9g~NwGoxS8KDXL8*3MLdL-zbE{c%?iX"
    "Mkmgx<*MSgFgKzkjVCR;x+fpFE-8AU9xpMs^f(Q$TRcX&rKt2JVJpBU8k)1JM=W(Lo}xM_3?qxW(6sqHkEL*;d_3<b->p}x9Gj*p)GN~;W2yc+-4~>(D7+x1"
    "vL^kyV;YpGYP^{sIi-uF{XAGax~EaNQK=~@t}K%&j4D|v4Ik93{-!`X%Pg%cm8Kvg-Yg>|O*jXwfHA0@?kp&%9H*J7!zG`mezm_C7pF9+MyW9^wIGi<cBu%k"
    "-J_0+%OR#bT&PH<owy;ZMyjMB04zKu^{CCL!mFSh*SPwmW~dOPuROlFOF5LL^_tfthNX-aIHD{*m#qRNVIsn#^PdYdRk1~<gR96e{g!O9^{J4kuCA!0|0yCL"
    "xG~DC%ci>}L@8G+QLO^4ilq0brmbG7!Kg&63b7+8HmDOQ>MjQ-lO%qi^C2%MYbfNUF0D(kNvLckJv1AsXr`8{@2k$LN3h|EZK>U;+cG_|46J9bWhm7uJ~Fqh"
    "?kn%Ah$%;^hMxwueUcR?4y}Tme;?4Fy{lNIj4hwDQY$;0*{uw#=_r;YH8K<_B`j>D@2Jr%s;OHqAgVI3z^o@O>!@!YCn-m*2C;6fb|hvdtt#E5$DTK+U!@+b"
    "lQPjGO0C4GsVwoZ3@p5z#G?tQtgDhK`5<dB2BHBbo27*#=&!do{jm<LW+-B)e<c<%GN{ukS|%zuw=`Cq&aecya-gXkktyw^qO20IQ>qxI$Eww=$ETpM@ug6)"
    "zo|{DfjN{PSf+z0M<mlKf-K!Ah^zlHx1EiwfHnNGAgrdaXQ&#X5;0|}%Aqc%2sCHBfup7^^sXPOkhJlwlB-WDLake<OQ=M=h^3|}!K!pAt}I)u+BTdQy{kGU"
    "o2bX5-J=jD+^E&5tUA}Mo~VMV#jIGV1flFPEiH$#l_sO7m8vo|l&21@lrP$udZ-mB&8QhDUndZy+NtCxiniM#SdUMnk~OooI5mH$<*S(_F|E}oK_d1w9ihvt"
    "W+~{9w<mfrawUzDQKmOCo1;cDt0y;|u&C)Sg{b-_bhEB3pr#<KU!X6nCoEO31*vW*WGptN6QMn=iJ&31%c<cdC#eV|87veh$E^Pvo*WdTS1Q1^#iJu812gQf"
    "$Shkk#up$dZ8gq~)eXR?@UKm|1)qg4T`K=5X)pY*fGI|#0jaZ?L?+F)qo!@5e4Pa;#j60S&@8m4v$IGbou!wk0I7JW&?bT>)-=f}BN`DU;Gq2(^{b1p11Yhm"
    "j+XYUpq@ww-XJfq!=k#Ypcz3dk}1@r9W5lH#i;A5Ei75BvMKkM)2nZ(l_P1L(kK+Fgs38`UMbeFZ!GAh52&!1z@zfHp*a*N!lODjAg9MSo+_KDm#|8{^SqfV"
    "7pg`)Hlr4&38-HvD<zek9j8De<0-tFfv7|}S2*0a!6PRwIJpt2*(Yrv_9&2u(x@-6DJ=1~s3**)Au@+AdLvRdB&KO396L8DY9RBg+PLGoxFyd!l`A?W@1}ns"
    "F)EA}f~p^yY^=Q~RjAe}W+FSObF7pqP`$(|47~|81u2-UD2=x%!Jnn9e<<ZG)gn!*Y9~RhqbcUO#;l4wEh|<hMW<-GWvOYfjjt#w5U!dhNv8Rwyr}yq=9%Cr"
    "={N)|ge?fFe>2#!J-n+WN~n~ju^EC9D=3+|$Sks>tEdm6oEdPU%efOK)ThxL)T=nK6sVD@EUyYRH!q#2C$0UqA}BH}GA!~enJ7`I1*zF7lZ}|EwJ7hfrnI}b"
    "VkXik-z_wx1t1oz`zVhd<EzA^*P<UbAFBhXuCi0F1gS2m%AE75eYEG4sHr<FD72@qp{v8KxDYKMK(u+R*CZCKLz{G_$0}X0t0kW*V<FohbSbf!ps$y#%(9cQ"
    "FD1>OuAyEjET{t-@-T6z2`ri@4XA3RJtFfk=&S;;=c!98UZVcAt|&gM@Uj%Fo}RQN?4@(5svxeI3nhjs*|m13WF$`{<}q`zlQZimUnnE38zlat$0h_3S*<Rt"
    "E23;C!<C4t<Ghn8Dy$p3Sfu8(@T<S9K(I(PF)(JV7cRoIPofbgY^W6|M6GF|yr_ezIw8<0Q6&&56}HYeb1Zr&$~3?te5E-k)F=!rCM*-J1fn>$k11HF#I{SN"
    "r6)qQ<EtF1r@FbE0H|dnh&4AjE1s>oDy6}wSE^C0ASjtEBBF1CLZsa_+$mh9<RvI5-K3PNE-qE9f;X$NFeqoL=qt{oy(ncMeyx2U#--#Y8l|2rQlr2(AtigZ"
    "#;9l|QYI-kCKKi*#JVh_Nv(|~%%q>O6eu*PR;(|qYqZdzlBq1JBR6KbS~lXVfG1|GQ><hl|0$$6pDA6e;;fk%z?|Hw;WLh_r<xQtl%v-*7^Bpx;H>O03a^SM"
    "pSGPQ?W!`LsVL1KmLfT=LMON=h^1Vt0w~We@-Pm#o}M+O60yOVx~MFsI~?Ark(vJ<3Mzsol&rv_?=^a_2_wWbfhg3gg*A;Rt0-Hk^{`gBJt&egZKQ3g<gR+I"
    "b)kAFcqYWEDjXuW`W^JFI;f?nUYn*T2_{LZL%HWE{3+9`#1%3pQ7ZhUU^aEE&!{;k7$<$E1R5)}o2pbZQ><2~jG!~DoGJaRMK$UvVXWIA04Cuae5nQ`Bq467"
    "Ww3uI38PjKS+dR{$*)b7+pKUV{U)R)LMaNc#;fcba4AhJjH|!6s5&?z#;92|W3c)(;38%st*_R$J+JL84Y!s!qa>@Sm?<5oP^!=y#jS0r?4|6hj3y5~T{3pG"
    "KdkL3xVQExO(=;fm8*WN6DWZk9v$bjDWvEa5;;{N<{@G`Q>>pN$TrZW|0VgW9<&>=S}3YEAgh_7**J}@GpSr5?yB*s!kkm5!zNWEzbLGva3CflnYKry0lZf="
    "TAvK8UZ#8`C8{KyW4h-c&nbl_J|h3DWULvyzN}j{6{+8<yry2a&8zRMcr>xD-X{F0grXHAuPeqV7AfDF@H20$Iw(7&R<^!0#ke=9b*jFnh^qjrWt)k(jH=-%"
    "q@sAIuBhWQy0IE445*i}N2&w3F(ua;I;T)JCOM3*)G$Y}HmHRw$EYqTnHYkt*C&>!oG3CO`X*elgR~<wS0?QjTRF9?^R3IN&?gBednJ-67aYekjH;%o_$l+K"
    "n5!_YC8!;$i@2$)4z1iQ9Wb}5kSL9^fv74fe>6d_6(W-+UXXGq@hLd7Bc?^E#j35R=PdIdB{!cbiY@W3mn{Dv8>rtZhb4X{_pimPrKUO@u^dW@$tIdL#F$LB"
    "1tpIvswhb?{;O)N{IfNwS*(7icqR~_H>}sJnj426wInzu;U!|N-Z)IHl{ZeN45pK(i>(Hx5G0i_IH`V}^(dE>JfB}QK)8e`Kd2|Q=NT#-;Gra`I;+1f`mDpN"
    "Ffwbk`W;#;hAg_G@TuXh6Dh}~FRDhUY9)`fh@qRXP8d0*WjM>GpRA#y^`hb{x2l(|<g2$Sp&4PS4zjncsjc;_BdR;6RkcMS467L}N+FA`F{NZHey!-8(6M!}"
    "iKL^dLalz8@+l~=`KhQXbgeccV5fGd2&9uK?lNVv38yn9@2&QwOeyUiC$#0P3L|5vO_c#GIG1uZ&#Sex&#0*<fhw;zp(EU)wYFIuHzY5uq$WwC0<4&!=d0kA"
    "m@S*D1Elhx-!`qR;xt;O#H(1M%&OKQ4ydZ4v!EEG<fyW${H(Gp2Eo^=!>M_^q#?(y|0Z4$FRuJJ{4HXvW;Q>y8mfY!`6eGC1E=99)uM$A-KSS89-fxA>a({u"
    "b0qL6qcLbHkfp|<iKYK6a3*}P@F^m?9I7`VIJji1E*YA%R-!ztPQFkl0;MghJ~f>=Z>U|pfTMSo^RJz#@GCy1qo{nTt0^iqz@}O!^Ptfvp`_T9<GIVM_BisT"
    "Z6Gu$rKP2wgp~TI_`B~QwhY-ONu$1|v7J0JR;=T>9IZmBb)rQ!t)c0$q`JqdX|0Q(AgJ3T0w6oBR3>~J7_u~}W2{yxw>ZhUzZD*+o2t;KwW-sh&jsnRkf^Du"
    "d?%ABo2dCLJ*73GuqDf>T$q8Dm=#7S5wAb2maYG!KQOK+o~VH+Cn?*iy{ToY0w!&wr73l&W2hgWH!;*JcPDeKA|Fs7QLOo>hMmtSvZhb4Ijz^M^(Ct)s;ma4"
    "iX=pzk*q+hgsd5>`y7BAqAEMCI3SA^)*dXWYA~Lx(yaZdccTI&Dx~+T8K*9+yd=h|%p5l+2(jX$mMopBT_BXIp`-AtnIprgjVXnJjU~0Jimg>4>#Q%Qx2v3~"
    "=%!b!cAx;L0;o}}2P+Mx9i~Qz(HcppjV7}u9;Pa+<S>pO?5y9YKa^W77bV}RRvE9Vw5y>YN~mqHDXcW0)2bpXST5BlW+(_IZK!jg*e%znXe!*P$}3_m$0|rD"
    "uB4JJa--@i2pdSN94XDKKOg8Saw)AQ7b+L4Bq}zd_#qgraxA+kHz^k?11yQH4lFq;n<OZx7c4#`|EX~;38?j~9<4<xT_^ypH!M`BZk%td7OvbT04rjwhbvnm"
    "ASpa3KBcQ9#4etsII9h)e=I?*@+<?Y%OQF!Tci@LOCX)0q^yf9nkDEZ0VxP9eIg($|ExHv{VKGrttHH;fhaqp(X7g%>neLIXDg?udM$P;4lFCIX02(d?IUk2"
    "Pbi!$0IKmFAgV5{?yR1we5gFEsU%q~@hM2I&@70n4XdNBzA8K_?yD^<NGVkvODtfmI-cIEQ>r2-c&3@Ed8^DP;;jj)R4qTJ60IkxU#O!jnXIRi5G-#bQ!1^M"
    "uBmIIdaDH)(3Bgan5um%hAFnJBCWA0St~THPb&H)#-oy|@+zhvd!{ceCL#^11Ew9Uo~BkN*QsPI=BV?fFr~(+Wi%wPF)qO)iK(h2>$W_ab+FE=0Gfp`e<GHr"
    "JgqD<$`*E~bgE`GY$&Co$gB~qGObsj12CJOVXA*5`>DdHcBJPc0IY}@9w8bmPpZHuo+$e%Vyp$VEwAgOHmZHB(=70Z3N5Q8l`y*|JfyIy0<k<SX0G}u=An+N"
    "7Oioi5w?9PDynm^*C~-G8ZeotiZVASnX68uA~CtEMXh?ZC9B%0fVRE2gD}&n^`~pBTcZ^^K_;TF3$WCouQR+LnI(fZpsTtp>=i*X;jCjOuC73})Fm@9i=i>3"
    "V<aIaG_K>U2%oj7nz7rYVyiJF*{m9~1}%B5)hS{q461sa)~u{6ZzDx3DXpQV!w|75DyX?F9i4Y8q@GMC1DREvai=pXOD!j^^AuGi;ii2bGp&7`w=6=c;;dM%"
    "%q&W#)uqWR2r4Nl3ZROmr>X%cYAjzR@tRF6?JSz27pzGvi77#(eX0;5Zj}`xuqo`ON~B;a!X}F;tEoeo<(jZ6nJ9jr)2J6Lg{-S644!SLk1Vn$3MwI>p{wvB"
    "BpQn@!mR}?y{U;O=pU1+o+jlbEGWjL2dRdnu&U0iWi03_aVgC#+oi^<z$C;ePnIeqjj61p>m=<eKboK`ETyI$#jIJZVJaLS9+{}BC9RvOC9cURjH#`sld4Uv"
    "cdbaSsIK**8?V@+izg4L0=JbZk1G(Y%aNHYE2I&vVz2Hh;ue0dkug6vtfbl|A**+-XtC)t$uh2_DxC@_O0~tQf-2@L*sN2oKCYKFU#y;|oGC;tye;{!Sgo+F"
    "N2YBkH7pOS?5w-4F1ATG52-M$EU+-6Lo^5({FPTM@2i|Ffh#Pn6RWGF_N){tg)A?mQYxgYBC5(ST&zy4WF%A{`ylhB6{3I~2(A4pIHQK8XCBEZJf*s<39S^X"
    "Oe91oPO3^O$f@}zW2w-q)F=xn=_r$^-zQHhr>&eT)GRrnFRbsQwI^(>%dNgDQ>}KbU#d1NUain0`76*YYOWWlN-*=GrZSbU?yI}72DH_$7c*U@5w0SsO)%oF"
    ";HX<PQm-7Y^{7QK<*2c)FecQdT&c+~XD+<45vL%qy(YP>6(BIQa<Mz4bE{gd>aEVKDXc27y{%ppWv?iu39w4AJ+jLrm#V_Ar8B3mQ;n9WQLxXQLnte+uBc?K"
    "@+yp}$|&ZmyQ@T`J}h0OC7I2q8X_qr04blS9IW%F$t=Dr0<C7P+bn#iH>`RbNvL6{%c}^g7p@4bNhq3??yE*AIxM9f9IR3#wkmicxgkoXqAg#gMJdK9XfEWU"
    "2cCl?kfk!E0<B#p)-F0O%B!BP<)=0z{U=2xp{$%Klq^ZDoFvMRB`yuCY%EcxC8GYVcqSsPJR};drY+2?PA7G(CassL0j#<tbFEyg^_oYg1r#%!J}fbxiLIa`"
    "I4m)$%d5Z`4lL*_pr|vc*r$OgDl4L?d@OFMZK^e-n=F&2rJW<KIv#teJt{D(nIV6ni>FvD!>Hh-rL2;VKN<}yu_+?0&M-EuA0DMA<Sq-X+%3tb=cR3_BPQdf"
    "DXR6G$SYN)6eB(+*&;(BpsRW)nJXDCU#M^%{-znOXRThUwj_d}94mgULngDVC!}g6JE)Vb6e}DkD5_{EFsq5EpRMRAWSog8_^CLiAS-vQE186*cB+UW_avE;"
    "wV<P=sF;+l(jW;cX0J4^b+MAESuqTm)2u8qrY?IaZ=!{_@T6*~)-<muQm_H4Os6lW%_$qHWwQ*eCNqaJqBV7*SgaW_8mUkzaHwCeGOmxS;HergC8u?&jI0l("
    "wWM3FRWC-Z<|nzVYPct`SC%ZU`lSZ8wzO`o7p+AkhOZ8;RWRYLjj%GZk*-Clfwh0Fe5bJ~+OKV{rX~lh9j_;@oe^uUY%NSNq_X_4`l@KG?W~8e2dEpcKCc9{"
    "%`(%cuBr+%O|2`d`=(Jbv>?i@ZmSHSek6#sK&U1x=cgv9&o3>lp8|HQC@|$Qc&dyj|EQug=`dO(zNsg!*R5-;R44=~gsaP|GOOq;B&>QYeWwYkHl@I=tD=yk"
    "_8=RrOQ=4hW~{rf1*!8Zt|%_7)S$N_Od_Kw*{lnxgqemXmMpBS-<UzI0i$TGv#y3GKd98KIiOpaKr06=(v~!<FC+`62ctBh{w!rGqa_P1vZ>>y^Q5&Zo}hlM"
    ";22=AT`I#OSvH(8XRZRSOS9~$%Ph*QDye}o3!6L{V6ewANV7qzhcrc|z^@aqsjdR4$)?FEBrC|NRVslqPq_M$FtGhB7ap{!;h^BL!k`kY`mDC3JgjT94yd>+"
    "V6XzHl`>nhg)*kF?6C{ChM|J5y|8YsBQSt0nW<T*E+c%b<gVqgRvIj>)U7Wj8;lLEtTgwZ{;fDMS}zW%6|A(i9Ibqs5~)V9&oZMNfUMQ1Caixp6e$NGNGg`I"
    "!m+9-t}H*fY#X1cwkjm3geFobd!uwPFNWkPG$tq~$f0ha+Ohtt->?;^#<WGW@hHU`GOnPkX)sSH{3+=eY^*<+39Y3oe3|Af9W8SvC@ggud@E<BZ7GSZIjj#W"
    "MXf9)mME4hyQT~#L?`ts<EHYa=Bf~^Af;!gO(@K%iz#_1zN?(3)u_B7QLPXrY^yb_Jd~oWfG$?7>L>55KPxAxXrR3<10&|EJ+8K?a3;H~Dl17X=&dU#JT3_>"
    "IjC4J!>xd;;i!u(hOGD|tRNSzgDsw=&nO)%a)oxSYO5%!A}YVB;3-C}PAnxQ_pIBaA1ouTSshm)oT!8(LaOqe_$<IJ^CurIIxGXM+N|NMdyrDBtEZ`)dal)|"
    "p{#l<8!T<C=pJDx60PVaZz<fX9;%2ajwi4!*DTeZBb7m`0VuC5T%_TvK&6qb3MW1&wkYT-ZzoTz$)@%uim8kv%cz#C>?BMm3Mp)^f2n$<pdc!(60Fs%zAXQw"
    "s;gzGsV)bhOsSlvfvzSc{;D`GYb(R0b*yS7xTl|_?x;jAXe>J|=%d*uj-mS{pe+8ZL#TVG11levQ>rU2ogcNOk*X~#FRX|r7b$<EfTuMr3NGfV{3~yuA*`<?"
    "F|28>5g~Dy?IndOUnvJGC8W+B#G(wWJ*!--yDL$k1ELbBIw~Zh*%^MWW2z!44y!mW5G+)vFDBZktgE-Fl`6iN6QU`o5-CHVCL_V4s2m-vS*b*>mac0oJ1t!<"
    "H?5v56ehc=(=1}4=${fT;i|u^(y4)|WGsUywx}p2KB~%~5u0rtmn2HAuBj_1QY;QEud9?NEh~kig01|V;hPk!|100AJSIe_A*@!b#HwMbR3+xBq^D9U{V5tO"
    "ODJfqrYVxG!>HY)7?Fpp$}0dYL=(*{LX&zc&nuHGm#pHe5+}7MG_6~r$t*!BmZD3l#F<SX`K$jZMzMgck|`S?fGV%0hN73OYALa-QlluR2q7Y*GOmOyr>c0X"
    "eyN46KdTX`{Vakhhb&H~)+-7rEG-8iU8=mS%_NZ_Kdtj1j;Yfn8m>DnV<A#0=M=al9jp$moTe?P?J033cPTO~&J>%d{GThU2dmAZPOXG21TJJKY%F6fvnJW4"
    "^C>VXIH}nt;vqMyp)0el@|P5<-zlN0*s58nekO&fN~k?8DyHWctDttP`>gsQ<t+awT&~ZkvMI={KNpp$#i(MDH?4~#^QxkuPb6`teJj}|x2w*gLn!wr)1wWe"
    "Os$C@dn>c2_$J97^(Iv&&nh31;;1L846N*|6sMb{SuA?2HLUEclOPtXNh823_$q0rm@IaxWhyGIiY&#cdn>4`2Q31uT`c(?=9nz1nWsmnwkIm8KrP>-_bjTc"
    "@~HQ$ZmpUs!k|^E>#M4o_pN@Y7bzE=oFybDNvn{gODJ+A<))e@{hsx$WU1#afGZv=)Tme})g?9~0IUiq(yU@GiYj0$gQSfe_J^pgOsK)BbgL$&uqcJ7k*oqK"
    "b)@H}A}3EJ@~jV|t|{QBucikpX{+6>JSzJa?y0FP6)a>O?W*b~z^#C+UaC^8D6V@e(W}s_#VXvXZmyi4Od`mvnJ#OqfUc~pz$=0sq@*mY!zX{N#VMzr3@l`!"
    "=&NunYpYtQoi3dpPArP4b1XTlyCk%qb}am;Ppbl<&YsjPHm<5H<tm(@rlG{FzN)t=<*J%3Tc`yfyrPOJ<P=;eL9JOR4J%SC?<k*{NGSj)^%NB*<t;X?X)6;f"
    "DXf;QUKvZIj->yl!l<DuB_L%hfTaH_IV+kbB_`{ba+cDc6D9kjS}YeXP^eugm8RRR0jv}u6)8xmfTCY5#Hx&}ULoD3zb;X(H7#K*uB%ckAtM8(T`I(=SD`H~"
    "W2kN!@+zz%U?m!;lPrN0=^(QvwkGDO7A~2n%^ugHBCq$Tp{gCJ&#+7{%dE+%ASVK_y0A~G6RIaH7p-fq!>e+y7^SGLR<N2UjG~ROWvL4(E3kAF9<9f*lpXl8"
    "pEV_~#VRegM3{Z96RsC3?yiQWm86C-cBEvqeW%1GsTg>l?yzsDYc2|@D5v<Z9jry5?y##X6}A5@nynwLZ?HtJ>#$0(F0d#zldeCQ-!bzarJ`}M7bV&)#wkOs"
    "La?;1W3T|QSgkj(OQ71Qh^+9fO|2d$i7jEQfU#4mO0ZI|&?daNyrjddXRI<WgP>Bb(y4AT9ImA^*sO`6sI4ffM6o+5kgy1_d$41rgRIP{dMd^<Sh8}epCqNL"
    "=%od)5HByZ2&fmeWu{Q7Au@a<qcFFpKAbQ$Z!BjX<*GKeX|2ko`z{8mC#kC_h^>4rFtbmrYqJ2cN1!V*PdBNmX|K^Uys)h+0<BQ00VZp#KP&+(k*(4-6(Dq}"
    "Ww8e-a<Vue+nMwv@v@67NT=%~R;oTWtGCIdZ>H(3Jr(M!K`Cr0!!7ErU#dea6)a9Bn4};d)u9nAx-QEsB&X9X44$2+jU>US_N?Zq45?Zz_bC=3Eh;T74l0tY"
    "ajABsou=EVJu3Do0vwzyxgukT>L_k1T&m(A3M)~hBBdQ49GG&f<g4E$og+OROe=IO3now`BP=ngQz$j5&nVX@9xgMh;jNJ(VJn@cFDS|>IV?6PJ|{7)t19EI"
    "Yb?i}dn+6uuBslT|Ef(Wf~cV;`YJV{B(6}aTd0+-v8hX<K`R|02&$Q;gP@tBX{djyl&GeyyCJBcCM&k4jw!1p0jxo*D<r8Y$)%_&G#>vRn68$n)v7M8=O?16"
    "Q5?7-t1;@Z>YI_YC$1GM#xrWLt)^qJn5>Vh+ps&aldtA260vZr4=-LQ_O+C(Bc@56K(EiV>#Osq;}~l!MKK|!U9FZcCaL+XYpAQHC9Uu%#wD;K@GKuRX(@du"
    "pCx0jl&MgyWFRiCRyDS?BP)X{5+%el8?qp-da#Hn$d$jQiXam!@*oGOA0_T3d@3BN!J?ffP^`JD;U|Btw4&A@w<mC?*C!w#wybTfE-1k#<DhRPU@9>rAE{HQ"
    "f2&R$@T$};gsNyKps7$G0-4AvYNu?hA0wNsIH+JQZY+o>ey4LQ=a)dM`Yk;u6D$EIJ}mYvnyNUiqO35k)2nc-P^m^D8LFEsYN#5it|bgA3!LPsC@cpm2_k~2"
    "G@$?~{-nK*AgPtEsw=ISlqD0b6R1`!8?1DwqNgRNyq>rzo~d3Ur=>|MWGVZi52em3Zm7VjQKz4(2q+({r7RsJ6|P$+<f=BG{i!dl^&+Gu$Sx`(7p;paGp<9H"
    "bgEaZGA!L9LLopT(kag_U8!iQo|y3|{UgUJ7A&Q$fT<NH`KRHfek?C2H7SOmHzpOXJ||Kpn56We!5~#Exh(%4-752|!5N1nB_5Y1=PK789IhU#xg<v_;w|nb"
    "D<EL5PN>T)b*iGOiLBEs^_`(9Agsx!MXubZ|E(t~E}j6T*PPs|yQqgDDjOssUo0ywIw*Q1B`Lft3MgW(lc!iLJ1n)Pk0qrjw5K_#q7g2xI4v=)UakeHf2y)0"
    "izuiR9Ia!cCLks!#Ho^|su}a8o}?-!Xd!7Vu&R!(A0-+WWGsuPqoRu{eJP+S)|~^Q^cw6X8mXJ8J|>y07ADXv0WB-7!KoQ5i>*a2h@;CO2qYpX0<B3TFeMr("
    "Bq1&>j35WD0V!jt6)1qM(<<L2A+1C!+$V4=lO;$a0W8HVS}Jv@j44Vi&M2O#Z6~6uT9incovZt+?JQfOHY|m#W-1>oIW4-SQ7p%*RID#4=_;HigQ%<$@}cS^"
    "RITVA@~s>v;HldyODmnMyC;mJ>no}&ye&PLXewT+Xe}5e$|?w`D=aOk2r9-aj;V|)*eE8fpChlWV=SDYw4YI?nJpYF4lA&#6PEs{(51#71*E#FyDp)pIjK1+"
    "PpDHalP0RGhbe!hP9-BNNGwRCG$fj?94S$pB%mWL3ZLFAlo%PJ9H;Z8=&AT82CrYJIk09LnymvZz@Uq(m#Ju-&M03bc_=3+KdfaZ;-qjWG%X*l&agj`$R`%6"
    "ODv47)E|>5#;aPY=B)p(XQFATtgL7(o+pN>2c>HvMVjEOUacmob)_&Ybg||y%_6O>KPQl)Z>P>9Bppg41FbWhj4c=~J0`v^uB<C7@T;w+94uHX9w_c2TdIzx"
    "T&jdEL8OwaAR$#MqbVRRSg2;Lb1jZ6HLIMd@2Zrg>7s0{w5w+)6D3g}1gr!gb1k?kQY&&OF|PO~*A5XTS*8T2@*5p2*s1@iODoYT@~R&m(kkJN@GC$k6fDA^"
    "aIyWCdo@3#u(*b>wX6ZF6|i2c%C-tB2dXVJY_shxHYgJ`cO}1|c`}VJG_>2YV;8ij;HyNpEw{!bs~{RIf4I!7;jhOxHJ`64UZ66xPpOQpsHPmS0HZuJH7ifA"
    "POda6lBv=sAgM4Ug|!T?3aJnveym@r8?=<LW129hWULRV=BWrG7N3|bP_62rJ)xtd6DAof2C7%A-zxAXn5XX>94uWc+#@|FH>@`#r=jnp%ATaHGAxv-i>m`1"
    "Tq_8iE+i=|o28<v*e6G#9->yQ11ayS1S}4w6e$86wyZy+B(7Zqsw7h)lPxc(kgT~R_^D~E52XVoDXhk-u&T<edMv9cJ*p?J9xQ<-JEH5Z1*|-({U(epl%I?!"
    "x)eGrsHd!|N*GtFh^!{9Fey+hyQ15tX(x^-4y-{WYM>J+|0sQ^lBR>J1fUY9T_~8W!LDj5d!_KFsjTuSJu4@m_N!{EQ7o3MPN5Q~PNga-@-0s#$sduS6eu30"
    "yRJ8{aU=w(bhM(a0Hh!%V5X8NgRGXQ2_$W;!7#3`L9sJ5p{G9~O{v~6gC`WN(<Nt|L?nwW(=iON60^s%F*R8z5HMgV>Z(jDhO!wlETX2Ye6C$78zmsM@hV9o"
    "yse9;GqZi945&9CaiW7RaV15ohO84Wez&MCJgQ@-)T1J-A1x;)C@XoYq^?^m=b1ewE~?O}lP9V(qoACmiz(qN6P@KHwydR`gesP-Lo3dxo~qs_6e}sJ1+7)C"
    "dMtUQPAcuEydHg^0j%7qRjp#IJFAtfeW{Bh3ZyKn<Q|D3e<lp54=m!Tsi%LceJjo@)u_KD;-nFr*(dTNIIbit9icC%zN&O7k|`XhFr?zFR4jxi5~|QFzL+&5"
    "Vk#dkkSS=bfGkg-f1W-b+nqeD60K#b=__ics3%<$n<uI)q9>)6-z#k_ZH<7chOLVvYp5TkBC01TZ7lsHxFysi=&f-p>#3=&2c>tdd#v`Y!y$g9EUQo_1*|tL"
    "g{@tw@2>-~v9$FseXv%lgsi!$$D^vS5U)9~x)>m;AR%8bBCXb{ld;w?E-(zPVXiB%@2v{32Pyuso3I76o-m29oUU20y{$g0j;stXr73)>5TZvZWf}Xj7_TZN"
    "1t==1{;d6^U8sqxdnQUM$EfI~Q>=k9Iwr-gp{|ImL#?1I-lC?cQ>q9mQLUFLbuDx%5~+forKkg?gRQZy<fq50WUPd)q^N?604waOB`1BP$|*x9ODUYJS1jVI"
    "WGs{@swh?&3Zy_Rhblm+dZ}!z_^fFxk{}Nv`m9Tz<E+;#{-1`VJt`%mE++sZ0IIhjHL9f=Uaavb7!p)04=hQoyCPPkm#Ijfl&pa+nx*!qwj{4DD<^rV{UkE3"
    "wWmv<h9_vQ8z>K`E3K!je64>eSS_tA0j_YLF{yv86C$uH7c40*;jEo3*{&z0N32sS6|0!64X&*tz^qLk6RJQYAFTSR1uO@yq9q`$D6Z8dtE`nKG%5fprl)`^"
    "Oeuk|rL;$}{;Aivj;)@o0wrLiYoH@5f~8Hb%CLQ{ovi#QL8|&G!nSrNk}!EA*rMsDPOcd-zN{~<X|RGQz%&T2K(4X1{i>5IP_bn#oUBT!e;xa-9i&Dn7$k_7"
    "XBo372Q0s=<g8Pta<JsINF++ABCHgy9yDkwD5K-8Kq<~A04%#HZ7VA)$EC`kQzXr<Y$qoy5vR^4g(7sShN^)rp{-A>Eh_4$l&TdXhAU4bLaYa@%cgayTcN?G"
    "@Tw!3mn;<|)2&Y`#4I`_C?+c`{3#?X-z$HrCoT-9QLZu_0VOXcS}evUDlQDEO)JtH`lu-)dMtaM?Wg~(?5qDI*Qgk+$|%Q?4kEXx{VKtyup&vW%N>6iw;5il"
    "imidDpr<IQ3aX?jU??H3>>@WIcP)x5ACS(fOs74ocB1mD1FC;5zbTF`AuMVt`7CBFg(mbVmMFHS`X^$g3M}d+YOF9Quc+{?&!+pR=q;$MS*@{|I-^x34yny7"
    "O)DKND4CC|iY8<$tgEIcxhWE?n5xw#AFR!$4XT2tldU2wt1C*PGbppIznh_|xul+_c`N>_@0x)u#;Veo7o@|ht);mj0xX;^4wUCCf+@o-0<P{UUz$p%S}R(p"
    "lbiG@uP1$~K&&Sxt*F~06D}(#k02tc9V#y_@u|)uw5tuQaxS<Y5i>R+!>^RFUbp|V8m{=Oy(io=gsA3<U#_dJ#is+WXfRT$@fwM+A1cP23#{=lG&1I`NEu5h"
    "H@N*Np0406X`=0+>8DF6haDoWOQm?TBCY+k!5V9-E3oCF<}abF3#r+u#kH6eM6r9Wf2@KuE42u(ni>Hh!K}NeU@(5Kj58UqMzNNmaV)c};3<G98>-niYPM4>"
    "I<O+J5UxqA3@}qQ;IQhSNvY&0sjpb52(j{~<}3^{U#@kW10}#ajIC&^IjEGhnxK#=JFJ?orK6Ur+O7Pc+N-A!kE{%$ovAP^vn2f}!ygbTXs$*yLA45~kgfJB"
    "yeqLR8K=6W@t4f4pA`Hl#u}EXNiAiqv81%8i5vzYaHJclXRJgcjjJ;(J1AkUS1GwHo~`IC@~p%vLMaO?wIK<cuc^MNnksE8Nu+?Sc`JLYAS_!SBpyv9(j;-L"
    "6_}wcYNgdHCMrxU)2mP`t|c)nzA5q+qNsr;@+_RB0<QnBJFT9gEwS*hII$<KJS_?*@h7XW$R@9~nzBu>W3Vf!1Fj*iRk4*Y`mCO<oh#?8;HZNw@E%pEF{whd"
    "J*}Xu-YBTG{ih3`dy|hbY^~WL$*di$SgiCd4<{BQbguX#KdRcUAgNKP?XJZyCapXvy|4wOAgHgdQmjg?(5)vRjH6sE@vGn_W1~hb)ht0O;V5IMt0kVQg(<V6"
    "Agj>|mmD^w;VdyKcdS|~B_y$^KdtYqVJq=1EU0!G&MOxx0j}IEjig4Su&aZpxhjLKNt6Vr<t%2XJT6WoS|(wx_oJ4eEG!YKMyZx8EG)pO`Jvz|{i_BnT`4%6"
    "(Jf-Fpeq0><0<edB`FD`KPpBkXsQh)$|ydqp{bWAKc+yeJ*?5IIF&XU_$igHy(fb$)2TSCP$N~SAQ*=nFD`ANVW<Kt{VDGx>n&*~^rcoTpD9l(4z2H^87`+M"
    "-Ky**jiyhmovU`NJFT@XW~)Of7$a+`LoR?VxT-0lASq$3Q7=xNK&Nx9bF7D|FR>k&FDRa@;;J4jWF|$j>#EkRn5mAdv!a<1{xGYQjjnQ{sj>Mk0VuSvn6%a@"
    "u_p(pTOdocsUC8zT%JBNhOAO711BRdTPaVoc&Oc^JCP3?VzI(14;2@zX|YExkEG<PT&%e`da{EpG%U=eo2P=ThpFGAjxX1r8mWAp;3pX<zAk+%mn`h9UZTdT"
    "&#Zr~mz;DTQKHtbhAE;V3#U&k`YZD&7OT%Jx~OiZil{ZMaVa>kzaUaA+a?+x|EglE1S{1n7pya>KrQAdU?wyu>?a4Q&!?0maHRbxEvG#rC95$gBrlgKR4u3&"
    "?WMt}d?3=SpCN87sj0^+U#YJtwx?q)LMc3}5~?Sz$0ipoXqo{jw;#Nu(JNsf8Xf^DIxQNhrlq&5fh`!PwkOXl&@G}NBdqc&ub!7J2`hIhsw#LWgC{toaVT*t"
    "t}5B7ZY$89elCtE6|HG4{3tvqzN9#=nT`l3oGr#K_9jHFIih$e;;06ztQ;k&g(UZ@EF;<~P^V8IRx8S)T_7~9grVUlf2{c?Bd9E<rYt}uy(v7ZCo1zF!Yf`V"
    "ldKG=+^qg6?W8@dH6wbg`z$W2Z6sJKP_3aXEGAm1oUO_zeW?H{$|_tcKPU~Ym@C?>lpORXZYSp%W-K_YNvxSIN-AEiIjz4dX)Tc^`>g#Zq^Jd~dL^r;(ke!*"
    "_^WEF2(6<oKN&zIc`VK?Ii4=8AS@Ow{3eI3UM$C~V5iwC44X_T&ZWGb{VA2Kyep5WqAr}AX`&CQI;g`epBrqgz9xq&-YZ)rL9E%RE2LAcEgK^s$E`>x7cA?X"
    "BrZs-D5|xef~V*vte_Jr*d`DxRVl?4MJGWbV=99tfG6^t=N@t`e=I2~A**gI{;UTqpCoLn<fJMss3=*izNaKCHm)HkY$i;q#HE+5R;~CeI4p3aMJB``Kq&;Q"
    "g{Ob5rz$8XU8Ard#RoPmfvXlD?UZD!KqG6Q{;ZuRWGovlyeYk{8!MYE$*e6arLM&&i=WvjE)}7yr!B}Bm<{WziYc2bo~UmpJggZk7Nv@&FDTt8g{Vm)!l#d}"
    "aI9{sSE&dtQj~@xdMQ4v@1))<37N&NeXWe0gD1@@My7$R`J}fk%dDsz)uPuX%`8J9nI+Aw_a??7cB%QOr6_El%N>H7rz|2V`>4XLOSnC*4=o6;pRF-4<1ALO"
    "?WiQQW3I)iGBOJ;L9V;1tflL%fv<!q&9I&(SS)a`I<#}IEV59rPpxCF1fy##ZLU$SjjqM7Yp;5&=A%3+C8}ttYOE))?4?SqF}MXZV6V!o0IXZE<2A*rE2liK"
    "HyHdVJ}R;(;;Y;#)+mssl&nXqBrJBS(5liY11)JMb)Xro0V#JQHXZLJ-l3@}wJ1}nXeHk)T_Hu2*Qu^6@+fmH8!XJLEUKn0!YU9b=P8ycdn|&XsHtZrIvh8x"
    "1T5$#94N=8ZmU8n@2zi|w;zZpQmzS@v#LlY1R=zxkR^nyD4fcwbFPLic`Yj-zAEY~aHiy_Oe|-t(yiO91u1YS2PSE#bt2}hB`$%e{i?zcl`RD&D4^*qrX&I`"
    "+owh;zO7O&<SG-Px1(UHp{aSS{-tB6qO2OHM<j-y2dy5VC9PyEBct0a|EgH5JFX8a!K&e`-z9&mvZ^4fimJyfw~@7~W~e_bgRRdet}Ia}ZmkumnWWt>)U89T"
    "d@Syykr?Br<(ZrwVXImzMlFmj=OIb0|0tI&SE;)!!>m-Rtt<knpQMc~%_?E4_^8XM!mMYkkt!uBoFBL=h%H<z`Kw1Q3a3G;Yp9$ol9+>|1gP&X&Zzk*yR1Pi"
    "#jEk5=$HthpP-hk<t2P6=qPutI;I1!38?+2n5juCD6GsTWUNr7u_^wpF|0eQfvt@y3#qfIS*XRWt0c}L^`#7=_^h9(aHct~<tMl-6Q@-x@F>x&tt)0H39RfW"
    "AEB8TS1e{Ms3M4~>m22%zbRR+<ryw45+<}Ot1OzP!KdpfRx1fAc_<R4zOKEa${qr#NT^LL0Vj~DcCC3Vr7Wzbsi^Cxm?avbxhPC5jIE2M9i<Z{tt^KvQy~AP"
    "^D8c-Ya!~XuPN{>{1`MQTd3Qrnym}1zO0KWm#tSTWFcs+!<^x)i>)1~gsO!lpeOGs2CPCY$P?ir$SiUwi5Pb*cq6o>)2<sV->Q(R(kw$MUncvh;H&>EMX8Cb"
    "d##fy$SIsBCoX=jWhy}^9V(h4LoKQ$VkPJx9j$LF`K6kzF0P}iIxJ_c8mQhWcb>x{QXm%^2PvB@X(it*ASw)~?xX@H2d&bj-ly9t<*J0Jkt($*3awQaa2#4I"
    "ZLmNnFfiM(MXy(}qOn0MhOyG3@*1S5MXGbN1Pjq6sIR>>ho#RTZXrW9hp?ZrT%dxf0WOxaF{m7^X{;TtS}@D3qcK}G-Kx8$3$2@#QK(j~6e<a=T&xnT=_t0a"
    "X{vB5Rj809KCXhSy0dFFy{?R=Q7wP8<f$W~Hl{_a6r#$l!kxV-x1mBCTBLL+D59#ao-2#15w3YFD5ylIX)PwItsFP32Bp!g<|p+l2cs3Ju&HyaFs{xglBR&9"
    "Vk<Z!t0;gdJ*Vp!%`HZ%_^5uZ+Nysgsjb^6aVb(AyC8ooIIRvS=BG?5&M0K0f+S29PbnH8a;##ll`MOwFtA{%04@WuKD7n2Yp@@&3AEmyyDhS-HmII4!M3HR"
    "v#%w!Tdf|X!ZS24L@s=&L#-E{J+a}h$G6uZnlZsFZ8HF_7qBC=GpGD1!6Q4c->gusbSfycOs+kx3a~^i5U}2?iKh982raKC52l8!I;<-weXJF)nz2%-6R<$3"
    "QLF|nS~0aKvaH1>eWi9S8Xw!O^RkAdEFAu{_OMr<2`L~Zax82rSuEc!PcO-+l`M!X5+)q8tgPEC_$WE1fG`&s!LbY~G$kLbR;_xlqb%$s1g4v=(jtf{LZ-hj"
    "G%PYK$0x}wU9DRyNGL6=rL9yME16uS5~g~tRITSEQXqjQq^@nOYN*ku79K33Q!H4mi6^in<tq0djwz6&5v`^y$EjN-DXAPCD5B`B87K;?o~e_p-l<loRw0=f"
    "a4hqyVyp$839Z~Ed7T)nkEy_{psvX%ot|y1Q>}ik_!>5(4JFzwudEFuVl1vIGAt&o{vnbi60az!D=o1smMNT?=PWKFr7iiWiY)`D#v~Rg^P=;nysXkC`YooZ"
    "h%E~r;;2L{Z<VE}bEIacN~K|{4=ght-KONJE}=gyYbPtH9WAG=GAm##5UG`^(W(C_NTvB7m8pH6ld88Ylc+u@O01VCVyvt#s;nC<c9@T@Af_rPN*wR4L@i;f"
    "^QTKHAsRoYr>q_+0xIUH<)vXK9;}+I_pQ{fqbD9IH>QN7Qz<X3`l@8C9<Ix&kEk)DSfhER<|~3MMy4JtC@r}vdL;iM_bk&KZK|!OuB}%e)~b4_;-<x_!mGm="
    "`=N3qB_s+Z|EiRwKcM`tCaoK+5~OLSbf%>urL2dnl%{Vb>!^<_@2oJTr>tYA)~zKd)~hWiQl~SjbE#vjeJuB?Po$?SKCC4vA}H>x1|+<vjiXYk`YZ;lR4R#_"
    "T_-{v_Zcp!>#Rd85GZgRwyYVev#MDk)TwwZVyt1P04402My#o<M4NZ0O|FKiRIQ4wArnw3q$(CJtgTcW`7BDQT&Yf}o*DnF4W-(qO(<R{btVF-=c`sFz${EC"
    "7^!M3yDU1X>8FpV^QNjNN-4^ywJN?VZ72vU-K-8DEu<wWQlJo>+^nOl`zl(dYbrb}0<7OBaVG#PF)Z>W4yc=}ZK_PJ6s<;~`YTc^IwTgPek_kDH>Vz`ksu(c"
    ";3R)7TPpRf+^M@OuO=j_11WW=2&{FkOsX_3qo|Coxh9hv(<;y^zaqn;SFZJ?6{<9)fUQBR2`v>QX`y*4s3eIk7A#|~8?AR4eyHClj4QDvAg!<;d8-_&mZ=x6"
    "M=9l~`YD1b`>PWl#HbFgyr~wcttv(-FDy$fK%sgrAFCIraID>|C9yoQ(z3#-zckvfcC9z18Le`-7_s57O{e29P@h7r_^vjxW+f1<h^hXgz_5@hD=r(Vaj-+J"
    "oT)Ubiz>^YqpV`1bgok<!=$*Wcdn4MJ1d<v<e_++nj_aBCabfs_odULpEO=CzN^=+9;T+M_o%0<U9MawA1bA%F{hENvnWd}k1V?^yBrFqr72n{c&tS#0;o%z"
    "FRi(%*Q`gMs}lgK|0un#GNK5s{wy${pd{reFsuM9Ck<L8)~RqV%_%$>^CNGj1FeB6V<i+I{;HuW$SBw<6Df8k;jFl#t1RE8N-49Ryex#Qy((a-Mk2{7ZmdkI"
    "+O0sVBP&lW(4|MN<{ccX{vh!y(Iu%U1Sm48x-6Tl7OgZUI-~I=vnmp&J*Uhl-!0iCWF5_+PbQNhNTPtMKP;vz^r=y;xu#4cBN}onVXfe(_N`K`g(@Q@J|sM>"
    "sH$qIc`2%*2`#v!w=3){v@4%1e5@}i<&=FY>#GDU#VDe!%d7Y*eyRto?4)fi!YFzwAtYEWAtY-bEvR0s#V7tJxheG^;icpt1)Q6#k)Zh{L8(xzd?gaCODr0x"
    "K%fgOj4fa-A*~do^rm8{8mR56ZKyFSUo4*_8XUT+W3BL{wkEt5BBFq+fS}|aP%P%Ex~rL@LMCo3wJJ)B5heO8W~5uJNg#hK$15?Dn66W<v#A{^z@=s+(<Xzb"
    "_be)=F(|Deu&f87kr+!Tc`W!W<fVHi4W4_gIGy(=S*ZgoA*?#4SFUcBTdiQMB&ryv=AD!&LMiMay{Nma|DXvj#;FdcTdMS==%}A5pr5^`tf`ExmnSwYYN${w"
    ";;quDKOj>fv?-OU!<pKuL##|D<)w%yD=o1nwW=8_O`>M2k0N!gwW|@VKdoD+G%ofiQmcij395o8=c}A5iXgNgjU=V2keG}aMy_EdNvQ3U1S~@<1uBTBQ!H1l"
    "u&X($xUPsS4=76~S1co}%B15fZYxNjT%o_F1TA12&!Z(Kgf3R7VXbAX-zYVq?xF9fWGQ&3ey55mJg$f=^elNSIw_H>XDV7LORZ-o(IzFFO|4TL&6umK?y5;4"
    "3mllLiYqdzhN{x7ji*hm_o)gh4k$mavng~e6fL1C=B%A6xhwH2!mSXcy&|Kg_pJV=>zKP9$Ss#3jHL%E4zRJTH73iii89cXm#_`8hcC0OrLLi^XQi;P6()M8"
    "?yfL3hqEXiBryT5;;#CqAFa%>#IU2XDyHnPHn37GDYOEqw6oqVV<Mlk)T`UA!>=<VFRoItwy?-Dxv!eA+OjjTwk8KHyst^Kc8^aq_@kSwNUWJDRx+%u4zkOy"
    "ovlnQNGO~uEG=%R5-5u+kt(?=1TF`x8mJ_wVku>;lB+?W>ZL2BGOYG0C?Sg}qozQta~+%}ur5j{<tRQWVJz&bPbmGY*s1NN;3dHx7OmK-2`ODF1S;X7qooS2"
    "94bOCT_*}I1Sim^ETLGWY@vZEQY$T~7OUy1MI}-${v)y<6)ry~k~Mv-y{vJphccij-ZWUG|EUtPTP|Cy4WLpnO0H(AgfEaU>M+D2PN-$AZ4tpR?6ShGW+aoU"
    "46|pfZmdD9wXf2dupv>fBB}(fEvrGUtt28aV5lmsC8pc1#W2#SZ!EH^Atbdfk)>;{ysY-KOEJ-%#3x0qH!AR}-zu!C+N3*|52%bQgPtv^XsINqX`@T4qnt>t"
    "FRZgI_926)1S~kLZJRSG^r$D3Dy?Cuj4T5#E-S^VTrF&=HY)TjFD+xOKdYcDs;$kWl%%kx*(qKr>@CbEyCFa<E}w#|C97H~*()cg%cG(!X(V!{xT>5eFf4p2"
    "Y#+NQVWXTY^CT`D&!xF6(<%L}9;&}5C!;H<IjWYf`KItDS1fs~F`xY<(XE1(&n>x|(k7=Z2&1K{j;j8w5TFPrJgknRgsjA>N1_ugC94r7Aga756{6}YO(vi!"
    "3Z{@KsI5dQjieeWAg;!%crB%$QKGD=XRWoU`=;J4?=6X}-5pjett~F1W+d;X%C6igPOOP3@T@#7)~ocCGp(VnR<32PS19bP=B+6w*($lM?IaK-&ZSzF9HcfO"
    "Wh`*1#h{KUP$FKawIs?TxS4mX(~Zz67OF-q=PG}${U*SndZ`GW*CU~<>noF~fGXE17^SNat*pYROC)Qk9Hsatb2B2Q!MOdR(5WJ=0k$0~lCplQdaYq9QL(qJ"
    "XQ`<zj;Y)$r!EgPqOmC}NT34}&aBM1gtf4yZ7|>+FDZB^D5$SG-L1Z;{w1@s&7%M%MJ3a*FD-Abq7wNaZ5ue1?kkF{Rjzp?p|j4e(XE}Nd8SRVWh1_&-Wu+z"
    "jF4QWfTEYGnyNRbwX9{SP%bT{*{YDN@TF6!Vl1a7bE&Z?p)JcNg`+Vk_N{lVODf}^)TG}lDl4|AmMASGh%G9duquoy@2AfznJuKGlPgA`6Qzx-lcm(D4=mIs"
    "I3&)cpee<xWgG1bs4Si-GNNOqW33}B#GGfNY%JcNaHYZ_2dKEL6{okQD5x?hnkbH~^Q3+h6Q<rE0;nIW-z68TjIE2L<SQev0<LtYhb;IfV5}A|Xek{h))o4!"
    "^C-2cprke}a4fefkFC6?C#KP<sVAnckR0o%D5|0-2php8#-+O~^(NY^Ijdr^f+`HD4lFXOhpoD*nklBM-KgZQJ1z6BrmYdPEwLc52(ad?3^Nz43n(}-Ha1SC"
    "J*#&jnIrP9T{EPxpQ*hmP^-EiFt7A29WrC00k5hpJTxJz4lm@hhOlX<gst>1Ih|uB4X2~EzM+V)DX!xzo2mh>?J^Iqt**PQxHX`v0jxl);Hyn4GO-=8WUTod"
    "Iw#{Ah%HgA@Fl9GlBmt8>!?$y|0>cYO|4|7yR6kE{wSxYxvTjox2q?smnQA4s3=aLD=F|S-L2due5@p_Cn+<jr=Uiwl^r~%L9S%15U1^{V5}=CvMQ6MvMTqW"
    "P%Ad5)+D>B?xp^q+bwjkvMUIvQY=C!yDUMit|<B*=&fukVJVlK@vW7q%_^s=$E9f~m@8!~uc_iIXsnQ_iLFc^P9{1hT&yas{;g`KF{0t2lahBVpC`tvovz`g"
    "KOpj~a284~%pgCl@+oH}93}v&_bAFMJ)}^gGpwqe&M9)N?3T)@|Eo|YBBItUyQumoWUQMib|#Ritsr14=qMGe2&_`A>8$xFS1VN{52?v2h%7p*do2DY$|-3q"
    ";iU+w%`O$H+bx=@7Z}K-tSp%+Su6RiCnU2hk}Q>{+bjkomZ`@seJs?fNvg`A2&7!A04h!`gQH=s2dv$zz$I!dH?8a?Ago}jkgO;zXsxa+OsYny)T*5<o+$;L"
    "#;vw1?JUnJm#8J7o~el{2&rza1s*=C>#aN@8LICp(kYCrtgTX*j4605lPlt_^N7(X=$&dNb*=a&PbeB5Ev!^32P_mXjV%GKpsFGr_9jClULDG)1t}CQ?=9x2"
    "2COozqbi;$Ca!WGOdU<FLoEEMBd7;0W-S9FWu`8y+A0>FRw`+%ej_oSB(2LR8YFn7g{cv&iL8|;1}MO)A}#$Y+A4CSd?4|xo}r7a6DA3)n5rrtiYogf2dvnv"
    "Zmmr$aVdu=Lna8S{wkd%=qENT7Aah=;Hn2JdLTfnQ>jL*T_={PgR52{G^Bf^7O1DJ)r7Sy*P%bE{Uz(Alc|oV{Hy{bov8I9Wv*)}x+=yetDDuRm7yUjA}+`s"
    "Y%E(VuPF^IJ}dI2-=HohH>|8J<*Y_6LoB<jStru0WhkF46f5!}RTd>JP9WAHm9G0F*{ymg$)cJdAT08wKq)#du`0qP<*3E27_L$&Q!Rg^peU*&u%&k{7_1pB"
    "7b@T?qNn64l%aH<R;+$2B`iOwIjJQjYM4AK_M~L4izWLkkSC}uL#F_lC#^53UnrF!P_1$vY^<0oVk#RY_om*gRIHV&8Z0U*b}5FTS{U&uwXE@|&MN+<Jtt43"
    "BQA?A-JTsH2_*NZ{-sQwH7b5Af2ijsQlVBXyQwiQOeS$FO(`d;8L4lo%BJxxYN(c|MyNKSBdl^OuqXPVBrEqQ7NqU0JS*C$5haGLDiT60f2>X{Pb@(#SONvC"
    "^C&N@XeaS3?5M-4E+)E=AEe4CfGWW#c`0lZQYD!s$RqrvNG8{;tfP}2O{Dd$j;tJ|+$pG_uq;cYhbrzS1(-;w^e%ZLm8usjqbi=Mw<#m6g(G^J-K8U~EU3e-"
    "fUVOd@}v1E2rK}m+n(wzs-)T|+NAm{=Bins6RPJP6CWWh$|Scc->Bs)9i^cvPbA(a2&xS%`>8^$Mkxa?sVBaty_Zd(1EGg2TB~NPT&@@_E-4i!@}p~~2CdJj"
    "^{gl^1uK28?K8G0d90P89j)V{)-4yI#VDaT1GL4g46=2#bt%WJ&@33LKPs`LjvxfBC$5k+F{}uz5*=H!ytL`2G^gLT$*7wrOs++)dahQjmZD&*aw({>^Q1H+"
    "A*7wFgDo5(r7ahn`Lz75=cS`0$f<rc4YMGq!>rmUWh~s6S0n_jnka`UKdvVs%_#(vT&LBfGA3WGC?Q}e(i+#QlB@qJWv1jCIISrxrz$Ee0IXlFb)5gLU#K4)"
    "o2!4P6fFm<-X61}#3#)ry{_Y^LMddVQK@mJWh5ji%Pi54^(iMTAS9EjV<gb1jjQ1$lP)KlJ0zT^q^tg_!zuqE#h_y;@T4QA&?=lQUoKoG$|`xQS1VbfE2xj7"
    "9I7!P%%;C6jVd*+t1FJIVX9EBJgVEN2c^BGI4d`)QL6T*0<2bzA}lK`H=)I>sjY4#%$!9lQ?83DDj_?cwygdt4WpPWQKLMnJEXTGmns9USE~ILYpbj)+==fh"
    "ttaNH*(^M)MI=cp2AS-sJSd~ASg1TL8LL{V`zOvP<DsLU0j;d8w4eekU@Km!t1K}qF)XX6h9b!z6Rnq~jjLWNL8Kn5qbPN)Zzpmkx~69=d8uQkkE%+Y2`)h^"
    "0WF3siYH&IX(i|+mo2g>h9#LJ?<;aE46386-yNK%uB=9@PAw|3S~T&pIjNDbpfM<^w6UJBZmf(T$FeG~e=G^9e6TVo`K#D20<8wAqnG=v?5bh51G18^Jf*6z"
    "7&Ec3kFg9b2&^@&Sh0+<dnwqh)1{xbtE?b0E3phA7@>r!RIL%K+^#L3psS;#9V{-cYp*M=*{>q638oaR`m4dI95KA7K`yeegsuXt&$WoI+AXoC6`~9&Mlx=*"
    "=&%tly{ZMJzAx0Pd?Zh?uplg`KC3P+?;n=1GO&%cS(pE>DyWB~%by}1qNqqOMy;N%+Nd!s4lO9QDXr@wa;#9R5GB>F?j^6NB&-1_;;jv-l$PZ%wKHKQg&{R7"
    "D=4q5DW~wRoT$sRdZhlU*eYSLpB03tuP6Sm6tO|Fhp4?UGAAl1nXAdOK&#lP)GN6pc&D1Ol(3Mm_^~lC`L?O4LaG@vm?S~0fw0UYSgWk4E2vs0_nq|_w60UC"
    "oG9t3sw#r6tSS*K%`m4erj-Ass44X_>#D7;ldhkxM6B^CNhq)?maKLtaE|Jw+ATn%xv4fNGc3m|4<lM6-77n!-7Lzj(j)e)DXdnf#-|l3|0-fBwjK;85UEV4"
    "5-a4TC@AzT>ZJxH)Tbe$Y^<XtO0J(QB_@e1`>0Q*-yHF)WhX=^7%V`Wm#d1bhNR%8@ghQ|C>?H^k02i;w<@)$8!9&^;vpZYqo!`5tB}SnS)qcd-mLK~BrJ9;"
    "LnS9D11xGPM62{D8Y&hnNvI$lB&=K}@U2@VvZ;iu;HW{WiY#a@(k{rXb0l1%<SFKyfG$y>hN-Zlwx8sf94KO{SSSY}2`mY#AEpK-YOR5%!z=wON2&uO9W3Xl"
    "iJHxu*DCxY0<2ssPARx6A0`7Sw5{-_04wY)`JWA=@}zzxVyXloCo82U!W{6ckt%1W8m(-tY^N3{FsC}EZL19#KBbE)*Q>&oXsog*11g-Qa;#t}AgTTw6Q$!R"
    "11u0MJ12Xm0j|NMODMG{M5|6K2&}#=<0`N$X`+c3eXUTYXrMf+3a-?p>n4~g6sTsa<|Rg~LnT%ydn8IK9jU(}TPc042PfhxI;Nqhkf(jDpeqm;A*w|uMI4YV"
    "P^{!E3$3s$3#^JChbi-}?HwyDHzuGgogz`Jtf)C8+p4jtCM{+wwi=M3W2_h~H7UKQxGW?o`mTMdv!Dhd{wVb+cr5-Wtt`2uKc>4SI4Nqbw<QrIlqgpzPc6)="
    "UM;63fTi=N?X1C|XQ+58bRtqM?jkRwR4Ey*Pb6<DMIr$#HmWZx6RivvJ}WLJh$keh+pHj|CMeLURI2kQp{vasV<?574lR$U;VHT;V4U5n4kLb~v!WHLMk|x3"
    "?i*9BODx%)!>%l=BApZ>aUff(|E&3{*D2_#MXn_+z#H7Dyc%|@L95iB=BO~M_$y^9#w>}ZW~v4&W-X{I(yL>p->giktEugrEiRm{GA${qH65#|Cng%M<1BKW"
    "J}RUv%qfQ_Ocr*eVk4$5BP`jZaVg#_`zGHUwWgD$l&CSUD>K@zr!TIsx~$Eq+OIyW6fVD?cpdmHMXO9E39qiT{H?PjhB7%KS+GK@#we|<<0_D|NU@tEcBr_q"
    "Bec1t#jW8u8>{duLn?=|yr-<FoTF$bC?p#(?xON3#i(^Fda^DkAF{luBd^sSP@f&7)Gk&qi8v3Gz^o#kr7Xs*5U5osPNi@vl_DLc=_?c^{wh->GNmJ|iL6_#"
    "&m~VN+^zhn>X<GawxNV5pDdfHnym?`zo=}ifRWg$7b=D%wJE_YrLD54WfUAN6|2H2|Esi*vZUIo(WwtB;;dV&S*<FruPVH&I4*gpup&yX2(DiyHYpV>=&rD%"
    "XR5=k5~r>w8>!4Dc&HZ}zbAhv5-6ChcqUz@1|vl#rks2yk1P@>3#-$ix0}W!)+U>+r>lIfu_HAk3al2cfUGAZ<)Y*%ov3{$xvJo%V65`2^q`HYYbwU8=BR_6"
    "c$QtMmmvhD4Xw8*+@pypnIz(?XCntF5GEuigP)-+W2UOC!YYHX=`K$&z^Fu~)2Du|yD^%u;jU4ss4Oa~^r$K;hOTn2A~NKuxEJ}W&aIZKKd)sdMJxZTye&N}"
    "fVG^kX)PGFb*{FmcdPy^Hy65~U@M9+g{WdH^CX+7>!@O>=c42w0Wg~$z_PofLakV>eXvh4z%EH4<E|s3_OF{NqOek@5iZj&Mw!8<(WYD`elbBVwk4pglP(&q"
    "A+bQLH6hHWSFydVgtHPS7AgEJ*&T>9+%a{ijHywx_^hz0!7y~VxS7~39-&$-=A-^CwXU)=!!8XgFs6{OJ}vSq7qVI|Q?9tIMV>sYoF}}hmLMdO7AWMc79hJP"
    "r=)!(NT<lE#~FaANU9kuETkMQLMU3U%Nd}m{;Ex@#G0?HlqWK-L#`L3ZzBV$(4P*Xkg1U-d#H6KbS%m#P%Tp)J*-|X=$L7!m$1$!3nct5q%3KzsVW69=A;ZG"
    "Ca5PWSS}tco~ynvD5G&I8Y^Zdu`j(Scd9`yI4tidnJpEtKPl2QCoC8=39NT0QZFeZkS|!T6Ey-PT&``PG_Fe}nK25tY_B4u(J>IKm$3k{_^qv{{W6y{V6xvU"
    "L^MydGp4>K4<*MiFDkUA-z$=`VJ}Cc)UC8H_$raD{j9qztE*BpGOX*d-LFC@ZX#1L`Xg2>V6DciEU71>I<DL~8mvCD`LnDf&NaiTKsF$!UpXBxDLAz<Z?&zW"
    "BB=;4DlDI`>a0#QaWoLCf-zUK{48OrTehM%`m5S9nKLr93Mvq`wy|}!2rzIZHZfu>1Tt`>`?NT+jxF9D3@W0rtF?EutErqI{;B*gtFQt#3MmyS7r2_Tlq~G9"
    "J+~wq4k)>(>oFQB1}hY$XDsZg1}^Nb11OuZbSyg}AfC9Uvnw1jbtd?w(5+`Dcpy3`tSMJ4#4m#^%po``5iqqauq7lK2PHKxKAmqd#3R<NqpGZ{;Vjgpajd+X"
    "VJea?l$|Lk4J4=`nyP9l4J`hknkEUYWgfJr^C>s0nkzf7cqIwCSFn7z)|}2NQM5QRRkCBa3aDSZoi^R75374E`?xqcyrj{vt0m~F*f<QUS~o4EoHaABU@&hv"
    "Rx182B`P4E;4D=v8!jg<7OXL-QzmvJF{lf%!l$68P^_3Ops=ScODXp${G=x-@h%Rl1u8}w6(KtyA1GBYvaNSGh$}L$lQGpWr!EW{3Nr67;xl<Lia2X6=(p;n"
    "cdMH%RH;C#Bd)A1n>Zn_AS=zVv9(97<{^kMojK<)-Yq_;G$NUoxh+o|FRd;vge<Eo2r6T&5~h5uDkoqm_AH1i>Zl5?wI?Jf)F>dP+o|{}D=57s>a2Sw^ru~-"
    "d@9*5)Tj3=D5sGoVyp?TyQK3f-kxVDd#xoZ%_uS~<|Y-ZQKML>K#sR4p|1a|Vk$_f(JUORSS4$zP%HVbt0FBh1gVp?F1SrMW;i`Ha5##&lr;^v-YHkFq!z!b"
    "!l$`4d^4D~r>fL8w<63Z)Ul?!eYKF5ld%gpgfO!?BRDIvFDW!JNiwcBVzF4U_^qfdkfm-efHFq4wzvkc2Bx+$v8V#Jfvgg&jWh|G5H)}<&@h;wsWmJp{x~+M"
    "Q!u+O^D6VMiKrtlhpQ(sZ6$xPl`0e{38(|9Y^h--ZY*#uNhlC1m!w{&`znvA`6nhUYA)lcb}OeLULstrH?7btN~-9ld9213F(|XHqOLhB?Ix};GcDFBFe6Z="
    "z?=aq0wrS@5vEQneJPwFJ`&>`-5JOp#i&NB6D}GiktZj)3a9Kj%Ql>*syN50^t=o;wll7`&nq#pr?5h<B&V%5ZZlmp*sK&Z4Y9Nzs4vqsH!~Wbx1?vZ1h6JD"
    "c`;unAgNxW!KmLXWU7&;9jQOACZ#+lT`fo~C@pXtXeZ65RVbz|6eNGEc%7b{r>MxQQ=|{5F(z=We~Pavl_$rjk|yn@cO4a}>nuwrqpY&5{ifd_$g5<nji_#+"
    "vM4PmjjRJKDXMHNCn~8Oq%2k+<|mJ)LnolCk1zl#94Xo_|D_PEW-(wcJug@=dpF+|N;W_-aVlUiEUurZ;1yaZG%i51?WR{Q4>=tc(zsMGzOu_DlqqsGO0mW*"
    "lQHcucd3Il@TGAz5Go$G*Qn>Sx~Xp~<|M^2jJU<CT&yH79ISS@xvq1qK(hL=G`rcZ@38Bkpe+6&I<SznEU1Ag_N;I!2BN7dT`Q0w$*+GiffCpij;V_%Oen=7"
    "3M{&?qNZS{$t95|t|#Utj<A;~IwXRm&Mc=bl%-3r#j+`>ekxF<&nyk3MlR>2rY>xzB_vL;D40Mh@~e`n$ft#}qcE_otSw2ZG$dcF0~<6TO`rCq;;9}U#jJL$"
    "a4N=|4y<%0aHOa#u&9wCH>GkUH!UF|JS$HnHLW|QNE{@rDk{&c?;#c?@FM9cq^Vr0YAZLW1FSl$7OQR`f2^)3KrGm$%`BcPVWj6MT_tNQrl{5_fTz?gAfB`="
    "Ev!MRHW@~jjU*o|@h>hZlObcLSrG9lYO0N?7$P>V(kWplpCbP(VJK6xwk|NP_OX{Kx*lAtG$_s=0j~WZwW50$#4Y<O9V{U<k)fxoC##gGpRHRgMJ>#%Ii}LD"
    "#h^$zjjXh;Vy{*(Iwt(G(=0wDjxY+aN;a1-{<Ai!$EAm``y^Pd{U*dNMK#hS?kWAWOSs{wn5*6}S~LYQB&;;8E~*YVt}W&>*0L<EkhH5LGcaDP*{t@kva<4_"
    "NvvKe!7f&<SR;L=39+iI87slBlB|21CoQnG1T|$T0Wse&FDxCfh_3P~l_{DnxgyXk>7e?mnIZ-#si;e$jjKhl)*~b`AtU1?<f03#MX+xuwk;;DkE{qRHl=Q_"
    "Mkj7AP$;Id(;`hV{VriN5j5c}S}#YfHY_<Z?Xn)M;hz37g|N;pP^cv_r>tWq0xy!T#xDG&JhPBAm8kqAw5}el>nj;B=rtfPX*EAC=_blFMKQZA!!H7;j4IkB"
    "Q754?GO%?t+n^XWEi1wx_^?kn9y1HA`Ll#7DKvBzCbxmMxFPhbGOozE)2^zpUooe#Up1vQBeiq4x-+FJ6rXdnX|sSRcB0j%kt6u8kvGOTqAbU(b2-JfXE!Oj"
    "S+Jd~pAvwcJD_qWl_)eEX)IqPO00z+Dl5Y&8=-Tn;3|KjF|6V%POCqlm?V2BL#&~yM<{VDNvutv#wm}er7Qt1(ktsM5ibU@At|OUJs!BOe=$6)d8$c<b*t~F"
    "1E-s-9Wrz@4<fXyz$Dh9im))RTrI*W1G6V5bS)Y%+NOf30jnvh@wDhJE+G)M%C5>XMJ{nI+qUg3v9}YXkfF7#R<feC;iy)z-8TTMayjC%0wqNyS}vEhU^K8Q"
    "owao;+bxeO7O5mE+pI7zGavvSVx<AD6s$fY@u$To2c7sPm8`6reWSB2_pA6T8!CP+s;ILkttbi`+83@QimL7`-={UD8>q!2DXga~2&OG46s3Kx_aq!Cmn8ov"
    "DXk~3m8J@sOso<o4K1uGcqfje<*cu%kglXGR4hoX3ah~_Y^igr<QAc<o+zf9-78cmi77%YcP)i2sVzUO@+n&xxG>HnF(A(pT{20k?5xizG$~lFC#jpOq%9ey"
    "`lqR}hM-6^+o;bc>b7gO61H!#inJvz`>ofp9<<e`=&fb0oR;#lIIq&K=(8xXw3xyv8np-}*fcw||1>AEM<I!)WGV`*hpB!eI3UO`V<e-bPpOV9GArY(o2I5I"
    "-ljS-nW1E=h9d8+rX`oE0xHca%B<b2hN~ngc_f1{L#nE$rYET@OeG+!(xCjRnk@~cRjThOJuGUaR;H7tBCXn{e5jQtUZ=AwQlGjjSs^Db11o<mG%39*37#9P"
    "At*7R9Vm*X`zY5aR40ljr!1Hgy)BlabSf~d9jw->A1i$<L9KeLdM#F{*`hrhe=H2Ex+>hAtt_CaOD(vfil8yA!zJ0Rg|Sw!!>l(llrm^9&^I};e=%$|?y)hY"
    "*sT#TqNP!=5v<8212Y9HB`_)~Dl-D5IJ8AHW~h*$#;OS{I-Z57hABQIJFaIca4CwWHLlPvuPl8m;;0NHORF+0Y!gc@xvT1_R-O5*Hl;x&%CCPC&!F_JDJ5em"
    "lcy-Lyde>}D5+_*j<Tq%nK6Dfs<bm4GBhZ-T{pofF0RhEK(8)2{UjtUqBKM(ST>w8o;j*4MKkt})H0_#l&?AsajQbA4Wap{t{+UQZ!S})Ei2D06)SkGb0yuZ"
    "Z5@#&b|QhW{w#5-K&=EFuB1mRR+K8C{jBAX&Z?iSUnUGIM6Hr0nJ%~|DXL1T`Yh8Z=%w%|GM5f8?;)tDj;aJK%ptF<oT~V(EghyRAuf$4z@x^i&nT&^ld4ms"
    "7#;|$)~p|r94PKA`mSXo-7!HfODt!oFRpj5jF}~<m#v~Go3WN7jIOsR>l;}nnkOwR)ug<ud#yI8L>{rMATSlE<*C#tF{xQA!>ReHE0?4eWhZeZ$S9j2Gpwbc"
    "7pcapfu+_j|E<6)O`h2+AFhKbs~b3_F&&#H<fj|1tgM@?8Yo4u1FBuIEi93x$f=$&3!}p_Z?tZ)cdySWC8~5Op|Mdkx2-s&m#V`rzcN%Pp)N-#aJ8AJ>nk=d"
    "^sa8NLa24InKGoT1~k_)Z!X<1Z7piEo~|maYpcvCTPm=z*0k5Eh9j;nj4<+?POa`TNGjVZ{VUv`Qz^PCBQkw1rLAbEXg6gr!ZZx7{xUB$Ybb}WdM<__>8cMR"
    "rmY4eFf8yW8?8$$L@Ylmj44<opQRrt!mi<>qb<>^$}erI5w6Li;u%CN=Bk+`=&EckJ(3Hn5-H3m(W=!U3@w!!q^wRSj;67#K&F?e0V?Sw|ET9EhN17Kai=pV"
    "*sM3V3YZKxH8AWfk2Hofow^MiI5dm4n5$B@&NNS^K(1UgMKzBrPOQT<$1nP<l{6$Y12F)raxrJL=e0{Ut~8{w+NgUm;4f&iKegDesI%;>DX<zeEw~}2HY}*F"
    "Hm$CyvN1g^WvOteKQK72uC<*tq_Xs=_%u#6g01$hy|H~JdLlO>)-B;IC9HQWL9O|s-7zd5<}6e(C#qGgORa3JyDkMFo~cx-I4pjo-7G0CXRLuM_^QGvMx;ij"
    "9WceK#VgI84z6XYA1uhK-Kf7LuPenbeWdrI`zbRl*{dipZzFdr)~TE;T`k!u*sJoYFRLY%C#6;@l&Wc|GaSqnwx~I)_bRNX4k;)tbe;981t<?C0wQA^3#vY#"
    "C83k1Yq8oS1f}$vvMk~z(4b<Dp(-CHNgN3v{v7NmX{B|vb|NMy%D5w~KeMH=-?jg<qp9YvhqP6+1}tc+F{;q4*f#UD->=rK^RarXJFon=^|RcrB{3PYcd=J6"
    "UpQ~AFsp^RA3RvGRIrRVYqQ(3_%vcNwJ{7i<}GWeKdqFsCaF26P9@1Kt2J?~-Lkzo!L(wo04y)EEi~(>6t_Mp=bC0FLo(>5I4&Klg*3)2^)m7-KCA$(x2+qg"
    "RIU9ZLYT%O1+D5SFD>S*;w8kVn<;B3!<-%<)1~SdM6fBY&>#1%BrWGA|0bKFjvqUsU8<Rx;VT}jXeG9+z$h6gBPmoTOQ<KOxvCegRjhBHk{a46|0_ePSu43F"
    "Uaz|+CMb}tu#oDhM=AX#maO%t)g!<f{3O{abe>J4iYY!Q9Hb{M#jXA&#I1y=kS5xTE~(!k{HtXjg{iYD4Jb<^0<DiAvaJ>=z8wTKI;#?^F|szX9wOW-5w=38"
    "N2{_l)hrUWM<C2KNH7PlS~1o!YMjNb>9UrrQ?8Dk6EQq5Y^-*y%Cr<S^so~+ax<2w9<C0nV>6~PWvinsGbzNPs<WoEO{3Z}!mb0X8!+3o39PTEEw5Ivm?k)}"
    "Ofr%zv#k`Uk1Fx4*{C8eJ+FbRGOo}iWUyhc)3r*ed#H%7F1hfpjVpPq0knLrcP}!r1gMs+_%Q!4n75%cgtR@ls;W0ETDH72#k!g}T)j54EW61%r?Z(dtF@e~"
    "JgWvbFuiQKZ6dU{{D}RfjkwylOT5P>E4;$Hv^SqO<Gir1z@#ZA$S`WFb1+qvt}g;JD6#;u2Cir^UNDxa>LA26>@Arxa;BR#2r*Qxu&&;+p)(CB0jOoI1S}6I"
    "RjHaFAgW}vOe|@oUo%>&@-G0c94-egI<x$&88%g?x*$X|{Icz$WUGR&DyU_x2(rYT5G){}N3RGm*qC;yV=qQ9HLdrm0x{{S3bVkhGc{*4zb%V26)uFP<uHV*"
    "Y^7_k@id{X*PN8Oye{snNvH_0Juz^up)H;<#3Yw5h_nH)5+pgX46bc5L$by-&aeVBmA4PBaW;G~Br2AwBA*X5Y`1Z^Rj3L%@iZ)_I;NYPTeIM$oh<7qJf`?C"
    "3^ebi38;s$?JUhKeKMJ_vMW!l)39nGU9bZu3MBHV@~kg0_qKVeDybzhezY#1&7l>gC#D>zbg7CdE3hjq$|8_3%&7G)-Y@|tkha7yHZ%jWM5u$SB(y{+4l*^V"
    "kfoS3@iEV}A|;A67c?^_b*+&zFEt>ogf=TM9VeGENG}H}J1B6i46u$Z`K_F-Eid^k6RbI^U#bc)Wj1rIUaIr7%dKH7C7zG8w6(M+B`r9tAvHg(fUM!Me<abc"
    "ZLwOl8lxC9VWqULs;Ay3rnZ<cTCwmjpt7B?WGy<Ym#MunlDMs$JFQ%`D=w0#rzN%|O)PLIbugGL>#k2TogPawn5smuSRxLoE3)=1)-Yf!T`ujWp)Q@QfTQd#"
    "c&r$u`ZV3KIj88Sx2V~orK~ls>obk2Su+4G)~o|GwW%$+T&=$`MYp>!rM;3h<+!`F8M`kzd9;qHusALzF(ehWqPXk0bR<5trYDXpd@0+t*qo0eN4jad89Dzp"
    ";<D+c@F{I7kRD_-EUqOkG_cAw{;-;<?5P|wEvPOn&#m&d`m+HuO00`3aW%{+5xSl+b~NXyK(Gq2_%1{+?jX%1j~yJdWhyN&fiHzE_AF&4MX>}d;jbI9_pz)R"
    "=N;Rnt+p?)rzJQoYaLK4=cG$AF|{5f!m^pGd#S^(DJ=sfld8t96ESJ9%`zjdrYfYY39JN}F|8V;)3G%wj3a5Zv!{?RQ6|>3%d8Zu0keXz4J}TtShXLr7q5P$"
    "WUX5%T&oiu9<cMQV5V}g|12D<9jS_`Rx!DwurJgg$fOIhTDlJ>LKjS`U$K3s&?%0o6{Rw)88XQ-&amU8sITy_`>Zy#2C^_VRw&pp<u2{DyRDKl?5qeiKPeuh"
    "uA8wUmb$yRwygg&l^8UvWi_m$y|R%OYN#-+3NgwlcpgD7eJD3DBQhDY2rMcvC!ZiOuckvORjvONx~u-JlBo_U>aUcnEhmAlA0|hdinB{IBOE#=ye$ngnk;v)"
    "CaCB##4YNu3@zlZ&NKnF*D3TawVt6g@vhCZ-6h$mMyM;Ybu*hW11s4nV66qMAG2vCbS`ul0kfJZfuPj1T(O(8r=|-hvaedHL9Aaj9<jK%7^NCENH7L1I<oYj"
    "YpjZ>b1+aZ?kP98#j$&=UbRM{a5ikN4KJCjVKD?NYpj_u{;6uQpQ)!YWFMU>CNQ!lEv^Wp-LN#SSTF!3Ca<wFKO%^-C#o|t!m>lJur5v~XQY5B(JPrOQLvXO"
    "P_4!)SEXaLF(~Sv7qJ4UORQHV0ws{GL$Bs4vNrUsSSHyj*)Y5??XK1)3oGraWidvqa4i_B1uT;=jIwUEXE8oBu`8f5q^wsh|1@^1e>85eQ?5-k7b`NZiLMVS"
    "c&BMK+c@_yJET!G6t&o_m$uljQ6&VJtggHuf2b+4aI{w<#T?QkuCpdC$+c@Xfwfw&rKlM!=qwyK)wQy#+pSY5G`P38{U}p2rY}q=Teax0+c{#amoV|I@GV!a"
    "-mn|9#GNXfW2yNv^ssg{*|Wl_;I6@~#;vb0EvvB~OD9<<t+<n*tt0|2`!y)1;<AJ$0xJQoa4kD8Z!#G&<~1%bnkULM{4j>D8ZF4GvYJ(^05A}xpsuE|>Myjd"
    "U#mT?C$+jJ*rE)&rlZuYJR%n{*|2x3=qu4GaH3VRX)!jnprq3>>#3wLVK!i|39LxC%(X!@pR{%)STNM9FeT|Xp|+7OccCC5Q?yngdaX&h#xhQ*M7fE!hc{F*"
    "RJcGL2&#H5UNnWR8n1}9F`=U@cD1u5p|Ys3>?|oP-6?pq>ble{_N3vpg{~7N1-H#GwzfJXiZSRhe=zPWEVbewnW_6N{V=_;y(j-H-Z8zZ_ODE)y07Oc-XP(u"
    "b*B8Zv$t_Gh#<iw8n443csFS<953M-9i@&gZ?w@Yx~!?Ifhu_|lPh5;0WA70R;(Sg+$2IUZ8Np5HZOmw$}7UQtT1#gt)>OKb+Y*!H?(7{|Ery-O0bEeCMzej"
    "QMb3Ma3i}k+ph$(7&J98Z8d&4y)fUg@HGN0ySgGRDWo|u?y-ii6RC8w0y9V~q_R6OrZONTR4!sPwX77mL9~3go+(nT6rz-_d9{zQW-5KRgDy(3tg;v>rLIh`"
    "%czvH$+)yGl&#CN`>t)O^e((JQ!O5<J}#=K5V8}k=CcqfNvjJq-7%=EO}QB_YqBt_DlfFS!Wt?qTC!R$Jt<Q$aWl^>U6<deUmBUJRxCCqe6S*|s5LeyqA&q8"
    "88Q&E`=b)4t2F#EUA6o&6uRdk1+-ABaVyR>G&Z=agC+JWZL~l%(5$|tm^LY-`8g;w|FMuO7A}&nNi$Y5Cp9st%B?E312lfD$e>}jfhu;kq%l#hhBU>uW3+Il"
    "3$SOUy|o^)h_17_^R~bu-m?NN!?1FsV=%8YXs|T49v=5MoF{p;O{g0)^Ry_b<tcNpuCAJ~N2l5|+cZ0?_A2KsH#Q$MiKlrtptD4(kGPPn{x^rLwlEp5cr$6O"
    "F0^>I9;GR-=(Dh|=e1=w6|h@05V{*KfVZA44Y_ZvyeSGcI4*-XRjr3CHYnDsjW0a3qAJ;|F)^>P53;(m3@ui+Ata49WUG?3E-#j}MKmio^)W{^=dZ`Ics1pi"
    "w44;UTC+_tIIL^6z%GR$8L%ldQ7?ro9jt{jbE&<yjIbQ5$f}99={24)yRW~rdn{+R>au7w{vbiDiYe=<eXA|BqALfqJ*Z!^?=5kUwX(-GtT)W7!LzxvPqCV="
    "@-GaVdaPlud@5%%gfIlS$h26y$gRw{2dk#ABQC2aZl%(){4Axg7cA^5M6o9vWUrYp^Rz9jkFce&*svWljW6A`JE|Zw5U0*G<h9`|>9^UmG_fc*_O?wn<Tah8"
    "qNhk86R?pkNv^puH8B6I1Fhw<WwNiO-K)p5B{-9==eU%x=Od6SD>4!);W8qzf-EF7*)4`A1vRLtZLY$pO)B=V@3da4wJMOR!Lw?r%P&<bg0xSp!y*PV95+uW"
    "skAU4s;-qbr?8|ZxhqI9II?6dX|y^se6<xWkh8O?oUT_YEwdlBZ7Z9xP%*Zv`ZrOn4JflDKCO1ENvvTnNVDj$S|%d7U9|bIwX}0AF*pG;4Y8iBxvt2v-m%M|"
    "0jpCe8nF5^G%OG)k}!X*G_(A+`7-k=v9KjA^e_;*C9NB;6{xf;x-PFGhbIZ9+A(1)J1R1_9k27VQ?Zh&4JMhcak+V@Vi>ukA+{i`Avvios<Xo@8LD=!*{<-c"
    "aW2HQiKIHZp0_$O$FMQAuQ1)Yfv!s{YOe@0imV5$qMWR>;<Q?{sUvx^p)mg`6R~+O^09%P&m&4Q!ZQQ6u(ftLx}?XonXj(2IWBKCSU9~XCoN03wx~j~7q*5f"
    ">nVFS4z8A|pCw@|M!HfYq_VWIJ+@D+C9A+N=ef-#;;!H~x2=J=c(LIy`!aGWt1=<6RxNa{5inykTel~xHK9x`RkV0Ew5d*}#VjMNK(Ls#Q7{FnEU?y;L#~~("
    "1~XT$;he=W$+LPgz$?x)l(pC;BC6^!AGA&}J-PU*Oq@$Drzjz{B#?oxNhcO7K)PnL5wR(%XSSWIl`>>7aI3Gd0IkrlhM+UDcQSUcDk*U+oHAfEFf$dl2By2N"
    "pP?csuCgIAO09GsiM78ahbMooJha9v+%Q)%nXgW?%(A|*Zl->*r!ns;hp#}Wt*bSxC$N7powDJu!>tFQtEe-m-L04_oUA~tS1%Wg7q_G@G@DkfS}6D`K`nc-"
    "*fg=M6{c1#eYN#5F10l+eXvZdDz53MKQWp$Ofi}u8Z09*SF`FU;3Z<UcQH_{7P9dxm^5A}`?3MFA~VLQU$elh#VAlWcBbN@%rs^wGA0Ez1}z(~)UXOLPPzOn"
    "d#r%8!Zlkae<cbrFs&o3?=#7$pfqi*l(4m`*DJrZl(?rfMyz12cQMMYOfaaQ^fGC<KQUpnfh!U-S+iUzgQZ6_G_q%}jV8OZ9l9bSbG9xdfwc#&&Y74k!?5Zv"
    "$QpF9bFFx_S}``UnlPcZGBaAaS}`uPWHlADoT-7Sv#d`tbFG51f~^d+AFAfA>9I~UUbB}d&Mb^EN;t+Ifvu6Jn5?{}B&P_p1u!$T7cyzLc`$6G_%rslkE>;<"
    "U92fH4mhZ|i=FALUbm4Ym9}`XU$`i)G%H{*543}u%od$Cy{QGcyR(2ZN-97x2(EXkKeW9iezM%TFtk&wbgNr4;IJ>Ko~l~8*svk3f4Il66twCp0xuY_T&pK6"
    "#WL%n#;o(Y!8ph#;<TGIUoDuj;<f3qVXgTw7$~o-q^WDNiz-1jlBONEZ8B*nK{^mGIjb(Ld@xb5m@cTX!75}T5T)L!53w*W**9!95HPbeDYQ^G7Pg`^nlzKF"
    "J+GNDu(g6UG^67-$u2vt#UnkmJ~Cvk?zkSbAFAlIYPwvww5>}uOt1$rpSTb)j<%MtA+z+gp{Z3fLAg(@QmGCt?5Q;{E-0;(3pBH+Yq%pT!J}U%VXbViXfzwR"
    "ucaa@MX7YP4zdWWZ!wmz!ZVjMr7eH0lQDiRrXYMO*CFktl(MC>*B^ASjko=!r!;pkRJQ>rJ}TWT?y>5$MzmG4YoISU`<TfwJuX2p6S_z+`L6*shOp8z$+vp0"
    "*CwkqN-R;Y*r+lxI4<L=kGB~zowY|JcBpZqw>7yko*uierl@<gMz?=3i7-{Hr7j;dm!^_6m#$VWEi;;|UaeKB)v<D{Kc_z^PqgW+)-|2A`7-CMSF)k4Ahh(i"
    "*Sa~b?5R5`3OKzrK(OdCfU;3BTe&f%T(H756Eqm7NhxqRCMh*D{GLEKNG^-20XN(=2Pl;)Yp#B_vagXeR5p4xM64PtJF#>o(J*?nj4V2}>oB4(f37*W&aW7("
    "=cXj7{;vVCg{Y&rr?inEp|_4EK&}O?WiQS!k}=FEBO=PN*`mfZ8KifvgRuiJy1A;VX|x8Ky0h7;;<yGRpQ=AGlCkoz(Wn3>DlP%4DYrf@UbHir39peZlBb9;"
    "7Be2M<gEEFDK5RO04OE7W2=cRq#Q#rTeV)dsxn)yC@JZ*$E*o7kffg|?I)Qo)3Vs6{V?mRfh-azo-6gWgD@pFcB|>O-m>H|d^D;!StDsQjj??;k0_rtPpjCd"
    "m?D8T@v#LcL9Mzg^)LRcYBIsKoiI`)AFf`oqoepTH@Dv@KP)@5d#EQYB(xhX?y9k@VXr4N#xr>-o-Y<Eav+4Q?6fK{ovWa+gt2TT(=h3&T{i}uFf3)M->U?;"
    "aiR7y86>&3@3K`kM=07fHnjFHy|4YYA+Y$cg|yzTyeU5~Ffn4YHLRyNOD{|;5V?i1q_F#}W-W#tTrKFW3^Z;n)|wSA=By>M>?Ad&<uJpT<u5Nd;H+%1F)~}E"
    "v8~0m#IlvJAE(>3@hV}K#V~KJi?gpJaV*3zO}3u7TdwD?aG&6)2(sa&IWPLOmMr_WVJMX^rXVA%2qAN*;Hp?5D5R6IzOCA|PqhOkAFwL3iZ6<q6D`CjlPI3G"
    "(zI7G7%62Xwy;*PV71+-iy-)|R56$}KC)`7_NI6&RvtC7usAj}q9jML@2prQFSxa`{V;qeD>ei$nJ>^R{Io|lT&+a2Bd+N!xiM+AIyAU2zA_{-QZ!?=gtm|%"
    "ODi5Q^smq-I;sdA%(KC)X{^(<i!gSm0<&%^Jt?29JS2}ONUmQtjjAK4DY3vPXR;u*K`Gxeak90tj+g{2psG(QQL#Zc5hkv?jj=JNC9z&G2sIQayEAmFPcOlb"
    "CM%=0e<!0POtTRyd??(qAFh|S>mL2IWvb^bl`y-kzARF<?=Qo&%bo$YnzN84(kef#R=9PfBCG(f(X<Y>J)&i_E2OG56f{vPDl`it4z_is$E0aE3OInE=d4sH"
    "l_u%9%Cs;oqOBh>`ZKMdV6zi1bfuiFl&-@j9I^>8GP5?UsI8H;3aWA_uP;)wG^AU+>L|#x{WY1gH!k87Fs#3hFfAsy5UZCnbGf&vjIAP~3Az2DgRTxS`n9d2"
    "z%bDl0<HD6+$Zs^p)BGtOr`y%ZLapKcB?5ZBd|rUIVZ@m;VMiqWUBSCqAe$+nXpDE8MGy&R<S!VNUAxolq~)!riwBz1vEjl*fZ?2Q!Jn)WURrxJ2L4tdA10l"
    "i!a)^J-02g9WK8#LbsHwgr=;br!loDVK%2O)U=f|+P43()T?JAPcRZO<FI=*o~_WUfU0$@owTMXbg{9hmZ%dTjJO1_RH>aJwK9Gt^{+iO)v=naQ?1A?_9<I5"
    "B{*ceY^Yf}jJ>ovIKY=acfP(cg1+29Ftw3Ap172(o2f=TA+ee@|ECD2lR9OhLBJolL@}luroec<uP)L$XhG;bEhD$9zaX5s2|IhT{5Vjw+c#mn`ZS9+?>U5-"
    "X{DSmVYt+~jH%nUN3bL*5;)<s?6-3&xi=a(F|ma<))73m-K_UG!Zif2kh?}QSTe#khb*8lIx$|eps+8b=>~Z-xj3V}Bdk=iIW@DcVJW#aDl`|Zz&LL-nXtV#"
    "5;nCwma7gaN42)JRX4vim^OeeBc~a(c`JcBv@-Ih1Rc{LAh><Fi6v^dl&_DZrZM2ToVE`mMlvulgSBTgt+ZV^e31;krnUhnpEQKH8agVp)h?wrcr}5u!Z?<#"
    "5u}^8Pq`+%!JAIER=e%3@Hk1W{JfJRS|ENlCA!MET^lnnM51e`2eN^)6FASUs5ADj7%#)MhqNEJVmY}aOr*!R=`{DaOsCi`O|uE9L9&^&j<#&9ZKTbj^|d*+"
    "1U8v9_^i3GF);qJgg1aM+B5N_a4&eWXflL16fn6Yv86h^qAxxzHz-oECo(n_k+jY)(y_;;E3*<Y7Z4w|9F&Z(fF=>NRw=ZxiY~J=WT_3QSFr^tG$D2^Ww7$C"
    "v8xKSekwvS?Vvcb7bqL9d9he8$*`KOD6%3X0<zGqz%HOQX)%pBf;8o_n=}Wto;FsuuQ4vSfHZ2gE;jcl6fm*39XUt1QXu5GzO~`5lQp$8nz^nl5iuMrm$k99"
    "Ew<>z";

static tronn::TronWeights g_weights;
static bool g_ready = false;
static tronn::SMMCTS g_mcts(65536);
static tronn::FeatScratch g_fsc;
static tronn::NetScratch g_nsc;

static void ensure_init() {
    if (!g_ready) {
        g_weights.load_b85_fp16(WEIGHTS_B85, sizeof(WEIGHTS_B85) - 1);
        g_mcts.c_puct = 1.3500f;
        g_mcts.fpu_red = 0.1200f;
        g_mcts.draw_val_2p = 0.4000f;
        g_ready = true;
    }
}

} // namespace

int decide(const tron::State& s) {
    ensure_init();
    int legs[4], nl = 0;
    for (int d = 0; d < 4; ++d)
        if (tron::can_move(s, s.me, d)) legs[nl++] = d;
    if (nl == 0) return s.last_dir[s.me];
    if (nl == 1) return legs[0];

    const int sim_cap = 40000;
    const double margin = (s.turn == 0) ? 100.0 : 9.0;
    auto sr = g_mcts.search(s, s.me, g_weights, sim_cap, -1.0, false, nullptr, true, 950.0); return sr.best_dir;
}

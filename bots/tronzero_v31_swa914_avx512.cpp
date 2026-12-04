// Auto-generated standalone TronZero-v3 Neural Network Bot (mcts, max_sims=6000, margin=5.5ms)
// Includes: AVX-512 TronNet + Persistent Isolated Longest-Path Solver + 1v1 Certified Partition Prover +
//           1v1 Root 4x4 Matrix Minimax Safety + 4p/12p Unmodeled Priority-Headon Shield + Subtree Reuse.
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
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define TRONN_USE_AVX512 1
#endif

namespace tronn {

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
                int kbest = -1;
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
                if (bestd + 1 < nearest_dist || (bestd + 1 == nearest_dist && prio(k, turn, N) < prio(nearest_rival, turn, N))) {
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
        int my_prio = prio(player, turn, N);
        for (int k = 0; k < N; ++k) {
            if (k == player || !s.alive[k]) continue;
            head_prio_grid[sh_head[k]] = (prio(k, turn, N) < my_prio) ? 1 : -1;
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
        g[5] = float(my_prio) / float(std::max(1, N - 1));

        g[6] = (conn_cnt > 0) ? 1.0f : 0.0f;
        g[7] = float(conn_cnt) / float(en_alive);
        g[8] = (nearest_dist < INF16) ? (1.0f / (1.0f + 0.25f * nearest_dist)) : 0.0f;
        g[9] = (comp_rival >= 0 && my_prio < prio(comp_rival, turn, N)) ? 1.0f : 0.0f;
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

TRONN_AVX512_ATTR
static void pool7x7_c48(const float* __restrict f2a, float* __restrict avgp, float* __restrict maxp) {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps(), s2 = _mm512_setzero_ps();
    __m512 m0 = _mm512_set1_ps(-1e30f), m1 = _mm512_set1_ps(-1e30f), m2 = _mm512_set1_ps(-1e30f);
    for (int p = 0; p < HW2; ++p) {
        const float* fp = f2a + p * 48;
        __m512 v0 = _mm512_loadu_ps(fp);
        __m512 v1 = _mm512_loadu_ps(fp + 16);
        __m512 v2 = _mm512_loadu_ps(fp + 32);
        s0 = _mm512_add_ps(s0, v0); s1 = _mm512_add_ps(s1, v1); s2 = _mm512_add_ps(s2, v2);
        m0 = _mm512_max_ps(m0, v0); m1 = _mm512_max_ps(m1, v1); m2 = _mm512_max_ps(m2, v2);
    }
    const __m512 inv = _mm512_set1_ps(1.0f / float(HW2));
    _mm512_storeu_ps(avgp,      _mm512_mul_ps(s0, inv));
    _mm512_storeu_ps(avgp + 16, _mm512_mul_ps(s1, inv));
    _mm512_storeu_ps(avgp + 32, _mm512_mul_ps(s2, inv));
    _mm512_storeu_ps(maxp,      m0);
    _mm512_storeu_ps(maxp + 16, m1);
    _mm512_storeu_ps(maxp + 32, m2);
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

#if defined(TRONN_USE_AVX512)
    ops::pool7x7_c48(sc.f2a, avgp, maxp);
#else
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
#endif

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
// Persistent Isolated Longest-Path Solver & 1v1 Certified Partition Prover (v3)
// ============================================================================
struct IsolatedSolver {
    static constexpr int STR = 43;
    static constexpr int SZ = STR * STR;
    static constexpr int DEL[4] = {-STR, 1, STR, -1};

    uint8_t wall[SZ];
    int16_t dist[SZ];
    int16_t q[SZ];
    int16_t idx[SZ];
    uint8_t vis_dfs[SZ];
    int16_t tin[SZ], low[SZ];
    int timer = 0;

    std::vector<int> saved_path;
    int saved_turn = -100;
    int saved_me = -1;
    uint64_t rng = 0x9E3779B97F4A7C15ULL;

    // Exact DFS state for small isolated pockets (<= 24 reachable cells)
    int best_dfs_len = 0;
    int best_dfs_dir = -1;
    int dfs_nodes = 0;
    int dfs_max_possible = 0;
    double dfs_stop_margin = -1.0;
    bool dfs_abort = false;

    inline uint32_t next_rng(uint32_t mod) {
        rng ^= rng << 7;
        rng ^= rng >> 9;
        return uint32_t(rng % mod);
    }

    void reset_memory() {
        saved_path.clear();
        saved_turn = -100;
        saved_me = -1;
    }

    struct ChRes { int c0, c1, exit_cap; };
    ChRes block_cut_cap(int p, int par) {
        tin[p] = low[p] = ++timer;
        int col = ((p % STR) + (p / STR)) & 1;
        ChRes out{col == 0 ? 1 : 0, col == 1 ? 1 : 0, 0};
        for (int d = 0; d < 4; ++d) {
            int np = p + DEL[d];
            if (wall[np] || np == par) continue;
            if (tin[np]) {
                if (tin[np] < low[p]) low[p] = tin[np];
            } else {
                ChRes ch = block_cut_cap(np, p);
                if (ch.c0 + ch.c1 > 0 && low[np] < low[p]) low[p] = low[np];
                if (low[np] >= tin[p]) {
                    int cap = std::min(ch.c0 + ch.c1, 2 * std::min(ch.c0, ch.c1) + 1) + ch.exit_cap;
                    if (cap > out.exit_cap) out.exit_cap = cap;
                } else {
                    out.c0 += ch.c0;
                    out.c1 += ch.c1;
                    if (ch.exit_cap > out.exit_cap) out.exit_cap = ch.exit_cap;
                }
            }
        }
        return out;
    }

    // Compute exact parity-aware Block-Cut capacity upper bound (steps AFTER start) from root
    int compute_upper_bound(int root, int maxp, int& reach_out) {
        std::fill(dist, dist + maxp, int16_t(30000));
        int qb = 0, qe = 0;
        dist[root] = 0;
        q[qe++] = int16_t(root);
        int par_cnt[2] = {0, 0};
        while (qb < qe) {
            int p = q[qb++];
            par_cnt[((p % STR) + (p / STR)) & 1]++;
            int16_t nd = dist[p] + 1;
            for (int d = 0; d < 4; ++d) {
                int np = p + DEL[d];
                if (!wall[np] && dist[np] == 30000) {
                    dist[np] = nd;
                    q[qe++] = int16_t(np);
                }
            }
        }
        reach_out = qe; // includes root
        int hcol = ((root % STR) + (root / STR)) & 1;
        int first = par_cnt[hcol ^ 1];
        int second = par_cnt[hcol] - 1; // excluding root
        int pb = (first > second) ? (2 * second + 1) : (2 * first);

        // Tighter Block-Cut Tree upper bound
        std::memset(tin, 0, size_t(maxp) * sizeof(int16_t));
        timer = 0;
        uint8_t old_rw = wall[root];
        wall[root] = 0;
        ChRes r = block_cut_cap(root, -1);
        wall[root] = old_rw;
        int bct = std::min(r.c0 + r.c1, 2 * std::min(r.c0, r.c1) + 1) + r.exit_cap - 1;
        if (bct < 0) bct = 0;
        return std::min(pb, bct); // max steps (path.size() - 1)
    }

    void exact_dfs(int p, int depth, int first_dir) {
        if (dfs_abort) return;
        if ((++dfs_nodes & 1023) == 0) {
            if (dfs_stop_margin > 0.0 && tron::budget_left() < dfs_stop_margin) {
                dfs_abort = true;
                return;
            }
            if (dfs_nodes > 400000) {
                dfs_abort = true;
                return;
            }
        }
        if (depth > best_dfs_len) {
            best_dfs_len = depth;
            best_dfs_dir = first_dir;
            if (best_dfs_len >= dfs_max_possible) {
                dfs_abort = true;
                return;
            }
        }
        // Order neighbors by Warnsdorff (lowest free degree first, avoiding dead-end splits)
        int cands[4], degs[4], nc = 0;
        for (int d = 0; d < 4; ++d) {
            int np = p + DEL[d];
            if (wall[np] || vis_dfs[np]) continue;
            int dg = 0;
            for (int e = 0; e < 4; ++e) {
                int q2 = np + DEL[e];
                if (!wall[q2] && !vis_dfs[q2]) ++dg;
            }
            cands[nc] = d;
            degs[nc] = dg;
            ++nc;
        }
        for (int i = 1; i < nc; ++i) {
            int cd = cands[i], cg = degs[i], j = i - 1;
            while (j >= 0 && degs[j] > cg) { cands[j + 1] = cands[j]; degs[j + 1] = degs[j]; --j; }
            cands[j + 1] = cd; degs[j + 1] = cg;
        }
        for (int i = 0; i < nc; ++i) {
            int d = cands[i];
            int np = p + DEL[d];
            vis_dfs[np] = 1;
            exact_dfs(np, depth + 1, first_dir < 0 ? d : first_dir);
            vis_dfs[np] = 0;
            if (dfs_abort) return;
        }
    }

    // Build wall array from tron::State
    int load_walls(const tron::State& s) {
        const int maxp = (s.H + 2) * STR;
        std::memset(wall, 1, size_t(maxp));
        for (int y = 0; y < s.H; ++y) {
            int row = (y + 1) * STR + 1;
            for (int x = 0; x < s.W; ++x) {
                wall[row + x] = (s.cell[y][x] == tron::EMPTY) ? 0 : 1;
            }
        }
        return maxp;
    }

    // Check if player `me` has zero reachable alive enemies
    bool is_isolated(const tron::State& s, int me) {
        const int maxp = load_walls(s);
        const int root = (s.y[me] + 1) * STR + (s.x[me] + 1);
        std::fill(dist, dist + maxp, int16_t(30000));
        int qb = 0, qe = 0;
        dist[root] = 0;
        q[qe++] = int16_t(root);
        while (qb < qe) {
            int p = q[qb++];
            for (int d = 0; d < 4; ++d) {
                int np = p + DEL[d];
                if (!wall[np] && dist[np] == 30000) {
                    dist[np] = 1;
                    q[qe++] = int16_t(np);
                }
            }
        }
        for (int k = 0; k < s.N; ++k) {
            if (k == me || !s.alive[k]) continue;
            int hk = (s.y[k] + 1) * STR + (s.x[k] + 1);
            for (int d = 0; d < 4; ++d) {
                if (dist[hk + DEL[d]] < 30000) return false;
            }
        }
        return true;
    }

    // Solve longest path from root on current `wall[]` (with wall[root]==1).
    // Returns best direction in 0..3 and updates saved_path (starting with root).
    int solve_on_walls(int root, int maxp, int cur_turn, int me, int last_dir,
                       double stop_margin_ms, int max_iters, bool use_saved) {
        int reach = 0;
        const int max_steps = compute_upper_bound(root, maxp, reach);
        const int max_nodes = max_steps + 1;
        if (max_steps <= 0) {
            for (int d = 0; d < 4; ++d) if (!wall[root + DEL[d]]) return d;
            return last_dir;
        }

        // Exact DFS for small isolated pockets (<= 24 reachable cells) -> 100% optimal!
        if (reach <= 24 && (!use_saved || saved_turn != cur_turn - 1 || int(saved_path.size()) < max_nodes)) {
            std::memset(vis_dfs, 0, size_t(maxp));
            vis_dfs[root] = 1;
            best_dfs_len = 0;
            best_dfs_dir = -1;
            dfs_nodes = 0;
            dfs_max_possible = max_steps;
            dfs_stop_margin = stop_margin_ms;
            dfs_abort = false;
            exact_dfs(root, 0, -1);
            if (!dfs_abort && best_dfs_dir >= 0 && !wall[root + DEL[best_dfs_dir]]) {
                saved_path.clear();
                saved_turn = -100;
                return best_dfs_dir;
            }
        }

        // Persistent cross-turn Posa-rotation + 2-cell side insertion optimizer
        std::vector<int> best;
        if (use_saved && saved_me == me && saved_turn == cur_turn - 1 &&
            saved_path.size() > 1 && saved_path[1] == root) {
            best.assign(saved_path.begin() + 1, saved_path.end());
            for (size_t i = 1; i < best.size(); ++i) {
                if (wall[best[i]]) { best.resize(i); break; }
            }
        }
        if (best.empty()) best.push_back(root);

        std::vector<int> path = best;
        auto rebuild = [&]() {
            std::fill(idx, idx + maxp, int16_t(-1));
            for (int i = 0; i < int(path.size()); ++i) idx[path[i]] = int16_t(i);
        };
        rebuild();

        if (int(best.size()) < max_nodes) {
            for (int iter = 0; iter < max_iters; ++iter) {
                if ((iter & 255) == 0 && stop_margin_ms > 0.0 && tron::budget_left() < stop_margin_ms) break;
                int p = path.back();
                int choice = -1, best_sc = 1000;
                bool explore = (next_rng(5) == 0);
                uint32_t off = next_rng(4);
                for (uint32_t z = 0; z < 4; ++z) {
                    int np = p + DEL[(z + off) & 3u];
                    if (wall[np] || idx[np] >= 0) continue;
                    int deg = 0;
                    for (int e = 0; e < 4; ++e) {
                        int q2 = np + DEL[e];
                        if (!wall[q2] && idx[q2] < 0) ++deg;
                    }
                    int sc = explore ? int(next_rng(12)) : (deg ? deg * 3 + int(next_rng(4)) : 30);
                    if (sc < best_sc) { best_sc = sc; choice = np; }
                }
                if (choice >= 0) {
                    idx[choice] = int16_t(path.size());
                    path.push_back(choice);
                } else {
                    // Posa endpoint rotation
                    int ro[4], nr = 0;
                    for (int d = 0; d < 4; ++d) {
                        int np = p + DEL[d];
                        int j = idx[np];
                        if (j >= 0 && j + 2 < int(path.size())) ro[nr++] = j;
                    }
                    if (nr > 0) {
                        int j = ro[next_rng(uint32_t(nr))];
                        std::reverse(path.begin() + j + 1, path.end());
                        for (int i = j + 1; i < int(path.size()); ++i) idx[path[i]] = int16_t(i);
                    } else if (path.size() > 1) {
                        int span = std::min(12, int(path.size()) - 1);
                        int cut = std::max(1, int(path.size()) - 1 - int(next_rng(uint32_t(span))));
                        while (int(path.size()) > cut) { idx[path.back()] = -1; path.pop_back(); }
                    }
                }
                if (path.size() > best.size()) {
                    best = path;
                    if (int(best.size()) >= max_nodes) break;
                }
                if ((iter & 255) == 255) {
                    // 2-cell side insertion sweep
                    for (int i = 0; i + 1 < int(path.size()); ++i) {
                        int a = path[i], b = path[i + 1], diff = b - a;
                        const std::array<int, 2> sdirs = (std::abs(diff) == 1) ? std::array<int, 2>{-STR, STR} : std::array<int, 2>{-1, 1};
                        for (int s = 0; s < 2; ++s) {
                            int u = a + sdirs[s], v = b + sdirs[s];
                            if (!wall[u] && !wall[v] && idx[u] < 0 && idx[v] < 0) {
                                path.insert(path.begin() + i + 1, {u, v});
                                rebuild();
                                i += 2;
                                break;
                            }
                        }
                    }
                    if (path.size() > best.size()) {
                        best = path;
                        if (int(best.size()) >= max_nodes) break;
                    }
                    if ((iter & 2047) == 2047) {
                        path.assign(1, root);
                        rebuild();
                    } else if (next_rng(4) == 0) {
                        path = best;
                        int cut = std::max(1, int(path.size()) - 1 - int(next_rng(uint32_t(std::max(1, int(path.size()) / 2)))));
                        path.resize(size_t(cut));
                        rebuild();
                    }
                }
            }
        }

        if (use_saved) {
            saved_path = best;
            saved_turn = cur_turn;
            saved_me = me;
        }
        if (best.size() > 1) {
            for (int d = 0; d < 4; ++d) {
                if (root + DEL[d] == best[1]) return d;
            }
        }
        for (int d = 0; d < 4; ++d) if (!wall[root + DEL[d]]) return d;
        return last_dir;
    }

    int solve_isolated(const tron::State& s, int me, double stop_margin_ms, int max_iters = 220000) {
        const int maxp = load_walls(s);
        const int root = (s.y[me] + 1) * STR + (s.x[me] + 1);
        return solve_on_walls(root, maxp, s.turn, me, s.last_dir[me], stop_margin_ms, max_iters, true);
    }

    // 1v1 Certified Winning Partition Check:
    // If a safe legal move cleanly separates us from opponent AND we construct a concrete survival
    // path strictly longer than the opponent's exact parity-aware Block-Cut upper bound, lock it in!
    int check_secure_partition(const tron::State& s, int me, double stop_margin_ms) {
        int opps[tron::MAXN], n_opp = 0;
        for (int k = 0; k < s.N; ++k) {
            if (k != me && s.alive[k]) opps[n_opp++] = k;
        }
        if (n_opp == 0) return -1;
        const int maxp = load_walls(s);
        const int root = (s.y[me] + 1) * STR + (s.x[me] + 1);
        const int my_prio = FeatScratch::prio(me, s.turn, s.N);

        for (int d = 0; d < 4; ++d) {
            int np = root + DEL[d];
            if (wall[np]) continue;
            // Skip if any alive opponent has higher priority and can kill us head-on at np
            bool ho_danger = false;
            for (int oi = 0; oi < n_opp; ++oi) {
                int opp = opps[oi];
                int oroot = (s.y[opp] + 1) * STR + (s.x[opp] + 1);
                int gap = std::abs(np - oroot);
                if ((gap == 1 || gap == STR) && FeatScratch::prio(opp, s.turn, s.N) < my_prio) {
                    ho_danger = true;
                    break;
                }
            }
            if (ho_danger) continue;

            wall[np] = 1;
            int my_reach = 0;
            int my_ub = compute_upper_bound(np, maxp, my_reach);
            // Check if ALL alive opponents are disconnected from np
            bool sep = true;
            for (int oi = 0; oi < n_opp && sep; ++oi) {
                int oroot = (s.y[opps[oi]] + 1) * STR + (s.x[opps[oi]] + 1);
                for (int e = 0; e < 4; ++e) {
                    if (dist[oroot + DEL[e]] < 30000) { sep = false; break; }
                }
            }
            if (sep) {
                int max_opp_ub = 0;
                for (int oi = 0; oi < n_opp; ++oi) {
                    int oroot = (s.y[opps[oi]] + 1) * STR + (s.x[opps[oi]] + 1);
                    int opp_reach = 0;
                    int ub = compute_upper_bound(oroot, maxp, opp_reach);
                    if (ub > max_opp_ub) max_opp_ub = ub;
                    if (max_opp_ub + 2 > my_ub) break;
                }
                if (my_ub >= max_opp_ub + 2 && (stop_margin_ms <= 0.0 || tron::budget_left() > stop_margin_ms + 12.0)) {
                    double local_stop = (stop_margin_ms > 0.0) ? std::max(stop_margin_ms, tron::budget_left() - 6.0) : -1.0;
                    saved_path.clear();
                    saved_turn = -100;
                    solve_on_walls(np, maxp, s.turn + 1, me, d, local_stop, 40000, true);
                    if (int(saved_path.size()) >= max_opp_ub + 2) {
                        saved_path.insert(saved_path.begin(), root);
                        saved_turn = s.turn;
                        saved_me = me;
                        wall[np] = 0;
                        return d;
                    }
                    saved_path.clear();
                    saved_turn = -100;
                }
            }
            wall[np] = 0;
        }
        return -1;
    }
};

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
        bool term_me_dead = false;
        float term_v[MAX_ACT] = {};

        void reset() {
            visits = 0;
            n_act = 0;
            expanded = false;
            terminal = false;
            term_me_dead = false;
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

    // Priority-safe 2-step aware move for distant unmodeled players in 4p/12p (v3)
    static inline int fast_bg_move(const tron::State& s, int k) {
        int best = s.last_dir[k], best_sc = -10000;
        const int kp = FeatScratch::prio(k, s.turn, s.N);
        for (int d = 0; d < 4; ++d) {
            int nx = s.x[k] + tron::DX[d], ny = s.y[k] + tron::DY[d];
            if (!tron::is_free(s, nx, ny)) continue;
            int deg = 0, deg2 = 0;
            for (int e = 0; e < 4; ++e) {
                int x2 = nx + tron::DX[e], y2 = ny + tron::DY[e];
                if (tron::is_free(s, x2, y2)) {
                    ++deg;
                    for (int f = 0; f < 4; ++f) deg2 += tron::is_free(s, x2 + tron::DX[f], y2 + tron::DY[f]);
                }
            }
            bool fatal_ho = false;
            for (int j = 0; j < s.N; ++j) {
                if (j == k || !s.alive[j]) continue;
                if (std::abs(s.x[j] - nx) + std::abs(s.y[j] - ny) == 1 && FeatScratch::prio(j, s.turn, s.N) < kp) {
                    fatal_ho = true;
                    break;
                }
            }
            int sc = (fatal_ho ? -64 : 0) + (deg == 0 ? -40 : deg * 10 + deg2) + (d == s.last_dir[k] ? 2 : 0);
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
                int urg = (md <= 2 && FeatScratch::prio(k, s.turn, s.N) < my_prio) ? 1 : 0;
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
            nd.term_me_dead = !s.alive[act_ids[0]];
            for (int i = 0; i < n_act; ++i) {
                float sc = terminal_rank_score(s, act_ids[i]);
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
                        bool reuse_tree = false) {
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

        // Precompute mask of my legal moves threatened by any UNMODELED higher-priority enemy head at root (4p/12p)
        uint8_t unmodeled_danger_mask = 0;
        if (root_s.N > 2) {
            const int my_p0 = FeatScratch::prio(me, root_s.turn, root_s.N);
            for (int d = 0; d < 4; ++d) {
                if (!(my_lm & (1u << d))) continue;
                int nx = root_s.x[me] + tron::DX[d], ny = root_s.y[me] + tron::DY[d];
                for (int k = 0; k < root_s.N; ++k) {
                    if (k == me || !root_s.alive[k]) continue;
                    bool is_act = false;
                    for (int i = 0; i < n_act; ++i) if (act_ids[i] == k) is_act = true;
                    if (is_act) continue;
                    if (std::abs(root_s.x[k] - nx) + std::abs(root_s.y[k] - ny) == 1 &&
                        FeatScratch::prio(k, root_s.turn, root_s.N) < my_p0) {
                        unmodeled_danger_mask |= uint8_t(1u << d);
                        break;
                    }
                }
            }
        }

        int path_nodes[128];
        int path_acts[128][MAX_ACT];
        int sims = 0;

        for (; sims < max_sims; ++sims) {
            if (stop_margin_ms > 0.0 && (sims & 1) == 1 && tron::budget_left() < stop_margin_ms) break;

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
                // In 1v1 competition mode, force-expand ALL <=9 root joint children first so zero 1-move traps are blind!
                bool forced_root = false;
                if (plen == 0 && !add_noise && n_act == 2 && nd.legal[0] && nd.legal[1]) {
                    for (int a0 = 0; a0 < 4 && !forced_root; ++a0) {
                        if (!(nd.legal[0] & (1u << a0))) continue;
                        for (int a1 = 0; a1 < 4; ++a1) {
                            if (!(nd.legal[1] & (1u << a1))) continue;
                            if (nd.child_idx[a0 * 4 + a1] < 0) {
                                chosen[0] = a0;
                                chosen[1] = a1;
                                forced_root = true;
                                break;
                            }
                        }
                    }
                }
                if (!forced_root) {
                    for (int i = 0; i < n_act; ++i) chosen[i] = select_action(nd, i);
                }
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
                // Cautious shield at root in 4p/12p: treat unmodeled higher-priority enemy at dist-1 from my target as fatal
                bool unmodeled_ho_kill = false;
                if (plen == 1 && s.N > 2 && (unmodeled_danger_mask & (1u << chosen[0])) && unmodeled_danger_mask != my_lm) {
                    unmodeled_ho_kill = true;
                }
                tron::step(s, moves);
                if (unmodeled_ho_kill && s.alive[me]) {
                    s.alive[me] = false;
                    s.death_turn[me] = s.turn - 1;
                    s.cause[me] = tron::HEAD_ON;
                }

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
        // In 1v1 competition mode, inspect exact 4x4 root joint child matrix Q(a0, a1) to guard against sharp refutations!
        float worst_q[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
        bool term_loss[4] = {false, false, false, false};
        int alive_root = 0;
        for (int k = 0; k < root_s.N; ++k) if (root_s.alive[k]) ++alive_root;
        const float worst_w = (alive_root == 2) ? 0.35f : 0.20f;
        bool has_matrix = (!add_noise && n_act == 2 && r.legal[1] != 0 && total_n >= 32);
        if (has_matrix) {
            for (int a0 = 0; a0 < 4; ++a0) {
                if (!(my_lm & (1u << a0))) continue;
                float wq = 2.0f;
                for (int a1 = 0; a1 < 4; ++a1) {
                    if (!(r.legal[1] & (1u << a1))) continue;
                    int cid = r.child_idx[a0 * 4 + a1];
                    if (cid < 0 || cid >= int(pool.size())) { wq = std::min(wq, 0.5f); continue; }
                    const Node& ch = pool[cid];
                    float cq = ch.init_v[0];
                    if (ch.terminal) {
                        cq = ch.term_v[0];
                        if (ch.term_me_dead) term_loss[a0] = true;
                    } else {
                        int cn = 0;
                        float cw = 0.0f;
                        for (int dd = 0; dd < 4; ++dd) { cn += ch.N_a[0][dd]; cw += ch.W_a[0][dd]; }
                        if (cn > 0) cq = cw / float(cn);
                        // Gentle optimism on tiny-visit unrefuted children to avoid noisy 1-visit veto
                        if (cn < 4) cq = std::min(1.0f, cq + 0.08f / std::sqrt(float(cn + 1)));
                    }
                    if (cq < wq) wq = cq;
                }
                worst_q[a0] = (wq <= 1.5f) ? wq : 0.0f;
            }
        }
        bool any_non_term_loss = false;
        for (int d = 0; d < 4; ++d) if ((my_lm & (1u << d)) && !term_loss[d]) any_non_term_loss = true;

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
                if (has_matrix && any_non_term_loss && term_loss[d]) {
                    sc = -100.0f + float(na) * 1e-4f;
                } else if (na >= min_lcb_n) {
                    float lcb_q = q - 0.50f / std::sqrt(float(na));
                    sc = has_matrix ? ((1.0f - worst_w) * lcb_q + worst_w * worst_q[d]) : lcb_q;
                } else {
                    sc = -10.0f + float(na) * 1e-3f;
                }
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
    "EIh`vBe60tuc?+dx;fmv$h7~wp)XQ3a<t*MD!FPlQNA>>(K&uR05z8}8n(?iP$#K8Dm6_y9X6n}YOA|6YCPSn%)3>jh`2DS<+e*K4YLQmR=BOacfBpZo3}VH"
    "{h~iBVYfauhqZsX?ywd$g)0I*bg~q_L7YG_0kD}nA+vs|AUOQ8z%(>8V>cGCq`Yl81hAVhwY>T}ezZ!s4JCdx<1rpK2ezZXo-=*8mb@1}tFwJPuqu)<NVzvS"
    "e=(~+@w#cTOuh9j1Gw5c9XSuM*tih8L%gv*$}rWo;;HO0Te;*kOtiYURv!Mj^tSsv%CdF60V#+vNi$SC&@Lr9O`i+0{y90ep}14D3O>j>g0!@{ML@Yg4!jbv"
    "7O<c+6h~@5N<KxuD7eA8R3tb&53ZK2AFB~FgFHt&d^epiCAod9uC<o8V>f!gIJ?=n7c^oZMX#HzK(G)!Q@JI#V!%+s=D#E|d^ftel`i8v(Yq==CAMC?i8@5O"
    "WH|=GNvPB$P&R3|#lpBaN;8VUEj&gxM8P+^?mdS*VZD7lXgh;KioTsPeL4NOa=1Z3NI}aw8?%={+c+aALqGYwOgE^vRJ&5Dv_2KM6Tpu?N;!!;2)$4)+&Y)1"
    "+(1*XKSOmtMMa9fDX`YHfWi2?XhBLjFStQF1HB_eEkP-*A2~m`$22&xKS40aCo!D9Z#|eeX~a3V`n>5f=eyvxQAi6i1VQ7zpE~9-Y_Hm^{lEjhF1Qsm0kRIX"
    "M7|C`Ogh}QNVN$p^*uH@KDVGXc(C%nT|9=nd$e`2g+EU{ow)Qe<hiN6UpZ8-AGfYP|2amqKe0eIH#ibI8bBo|ZL^@aqd4Wa=Qr3q8L@3B@wFa3l0bt&WW7f&"
    "Zn-qNC%@pjSHVENTsYCVcsp&o3AOsMTDGscvpO8Q1GL*S;<WuAA~q?wytg4ZT)tB{-L8tWD!x@bn7xlMFF9W|j=VZG9JSd$s<VE$^}Ij56}?X^k+ms0eX7u~"
    "V>s)%k25E=9laJSFGNK-kiH2%+O*8LNI<MW)W7JpzO5OmE<L|B<+s_p{I!-dN3@y0G%C8gR=8<4L9cK%0y1;EL^V{WQLWZCkwMBZ>AhaNLAT64rZyTsp{--4"
    "E4J6MazGidfVX|JN47J%eIU_2<S-jEZM(-XOf?ofvc5+-Q>P&~KQ@Ihc)A%r#Xapkgt-DXvOaG-a5Oo*r#dpce7@DcKCo#%7`V7Kk35~hH@(2On>a4IYPfs8"
    "H8oN^V7P_AsX5s&O|&w$wmP@9`MlFC?zrEw3M-{HVl1Yw0WDRocDx*{5WJH!gDoMoIx};#F(}KbBfd8_O{lFs9J0<o$1`X+d^O-Y0wx%@A+#L1pr4|%k2DFk"
    "thtf6Xt2XKmNj@YP^mI4V>wK!x;09p131bjAGge>Gc{X0R<*yt8#*v7-?eVFg*s5T?z~1WuDIB<f-T*?4lb#$1|`+4M!dWtI6EOR<SNpt3^d=fz%kA;&%JlE"
    "2dMr%T(7S`WHlo>-!!v2zO7HUd$rWKkS9~LEj2zi&or627qAjGwKb?Tz^gHkq%+F5$F8U<^Ef8B47-Y_4=&0*n>{GQV6=NYS-b8%Zn%KCPeg%0EWB7TX*wo9"
    "^t1)KTQ1BtsXLE2vM*IVK`HV%^RimHExH!9{XqG%Hl^h~vmkpvV>GZhA~lja*P>pw54Eqjts@b%6g7Y~VKhg%)3t>)mo-2!6EWK^5HfDC8L!tYqcj9GkGoK|"
    "Ni}Lb-nF{Gj5*;el(Y`D4LfAE=Dboa#<*3p?Jcps+MI2%fhX;-KfHJz4Lox+J0qqn3pCTTs4}Cp7rx;%Wt*ElKqkXK4>LA6$2G<}OstKzvb4sy<E4DG2sB-{"
    "ytUW2T(&+pbTuF|h%h@bCbYS$>og}aq&ga~2e`;8N;N|~;kazT`#DrJ$+VZYj5?3D2fa@(vA9dJG%Y?jtSL*f^Dq7`cD&UnfV><s_%A8A-!oCQiz+&#CBA61"
    "__!XwDL8^W%)CmyA*(sMPP^|tLpDRLz&imw6}|H(<s;5NxH%`aMl*1^D!6OB47<iK1iLpm(7V4ZmON{+2(}fn$*sg3b*~|>R3;I$x1&6^jW3!sv9PQ(M=Y7H"
    "jjy?<E3}rc7qN*Z>^L<qE~*M5OtPP`dNac<4Xy&5d#c2<K(MMXd@vp_3a@Rm47jJdG%Sp*^Q&X9x3T!2D6b5#!LS4^*Ok*X05KG+V6fOTUoo(;Ix$fmjjSXz"
    "bFgA3WH7m@PclESTrM3d^sg?l;4msT6fwLm7c_UJi!C}bzcev1HYF)B#58}eji{!qv8lBzHzcAmr7@>2b23LavaMh)fhvc%jw<c6h__`kf29Yq5wxzUfg&Qc"
    "v7}ZYS}v<F^P7G$@v$EwDKz;fGP651-Yye1bu?D1Cb$a~6t258I56BUeK0Jr*0c+^doO4*zb{6tX*Qj-ODu!1#<c*mlB(M<3nDVHn5h^r^R4VQqZb^oIJgrs"
    "`!KUCTDI=0AhLzA*tF-cm9JSOVz&D=^ReSK`!XLjF)U!S`7atUVXXl$bQIY&+^MoLZYj|*9kQG-jiuBqOSU$#Z#BFrJSd8?xG>GH{4kKMzASK<7`B_S0WV3i"
    "+^xedktsW^hnF5J>nKw+KCqG~;;tbu-7&Zw{V^t_kEmIyC#Y!{O0AGBimyko^fCM}ay9uhvNQ!DOf-bBo2scSKDwbMODXC!u(ALvaxA_%l`?-aog7`S#xF`L"
    "nWn0%<1OeajyG+nl`w6$eW~-cz9vzzMKC`wn6uurm!KD@38amxy0O41TrD%MI4vcy>@JD8`Xpbi54g=JG%ho)lrS`-4KX>f!64qRBQX^+j3ov$4z&w0Q#Y10"
    "ShNT$r#HN;kTB)A+cc*n0y8_Y%&w_1d^4#tkTppst}Yw5*Cg4rvZ_Wn@Glaz%`y!!O0}Xa88JI8;W+RwFsxiMm@%*^aIIIjLNAjsVW>8mOSA^2v$DZ8mNrVK"
    "$~O_XF{*MVh@r4EgD}x80x;6GeXj;CAGB{Y6ta}8*{%+?zOV<W?6erHRIR2mbhNrN1G5?^rJTJn8Y)Jx_AD1K11U(XWw>mrBCI5=r#L3Fma!ZsF0<*eJvG!d"
    "BdrY~l(wy{C^0oCnW|l{d@zc!N-@K>d?R+S|Fae*ez6xhYOO%AqP6lWSt*C6v@#SfF}36}NHPsD%`!tUD>5P=pQr*X2sGESzbHDlQ8V+cge|}}=QT<ltT=J5"
    "y{@b>1Tr@^M5|^nc(ApxmMk>5BD6CysxmD$lC?=OjIIZ*jj`V`?Wq$r#5Fmz541xs7d4A4eKCo$n=tgJm$I_2O)^=sd$6B0IwycNs4}W8-KH-u88SMsN2|1~"
    "GOI$Tuq)dvDXIanrL-+CD4}JnA1>Xpg)vw&`z_?F`8O6OGNI0?2OZ<4QmsR=^{;@iF{gH_RjwDfA~WErfU=Re+bMlB{~1=T1T=Cp9WUxIK`;cda4{>NBdxTh"
    "XEum7Q?tH1hAI&%j-p;Jnl5v$-!S(zX|z8(HZ)?i+oU?N^DHa0zNytRnKOPf4lk!G^t7O~C_DWw*RV1+V6w=py*Je;6|UYfWi+NPuCU>vX{_rs#xue-wl7q("
    "D5|-pC9K$}c&XO1Hm~=w;V7)AOt1zw)HEz4128!*bvJP=QZL=PDzb1j3btUXyE3ILEV7=sMJcwlKO)L3Hm_|iYbvR<{;V^Znl{ENQK*QmY9>ZDR=3D46|5$$"
    "+bD^x?=9pnXsP_F$)+@^+$lOF5H;_sS}9yL5V%w|p*8C<C@{h+9VfuL!!?bwoG?4K&a^Kvur&mbe=~qBrZpg~2{lc$6f=3NbFg=^uB;I-xvkr>K(oR%m@UJs"
    "u`oiY6tR>nI4o_jW3i7gVlCmcJ+YZD?W+GUShJTf^RwWyN;6loxu^Cu<fec$Wwul-Rw3@LQ!z-fV61Jh>8!OThNHVKajoyK<g+2BW2MoUlq?9gxu~=+MXrgW"
    "k+dHu3M?zC<FxWMU8<cXT(JK&#;83s9i{Rx-7#e?=QJO*AGAR%4K69MOfZ%&<}?<klCbnOC8^Ri=rPnSRV_)epRR4N`!G<jiLJe|6EK`J3$8^msxFJQHmh)|"
    "{4e~lmazq?S1cT`mK=yF_%b=7&arMLl`&SZilY>*;hq>LhA?`xPBM@*s3|ToY_dZzwW>idV;?y-<}bFO;3(HF7%kDLt0VF;k|p)3B&mR`moCI8H8qejkup83"
    "LO19!0i^x7T(Ly47%q`D_pV#6DYhOazN$;MIkliL0If<cDlB}ory*mc_c3ZRu`?7Dmn<)_EVZbka~U#>cDKea95i1YoVbND%{0a^@UCdDHmS-onJgzU%CUwh"
    "Gb&aln=Zj5F0A`4MXidl&^0EoTdvWornJE^>@jCC8?}2aN-v5t)w7wLLloS)ZYPT;E-l0}6e}+^v8<D*1vD@xjxOV*@26iez%j_AET?KLr>>8t%Br`ZMW%`&"
    "Zm3JP0I^HB(4287->9m#?lA={#xG~DvMk)O!K-U5_a}C)`mKtw8KUtk`m@Eeb1XrqU8Ytq2eP)TbS+$_4JuS9S+m-+X&%Hg7PLAvS2Vb%2(n<ZWG2M9sW`c|"
    "UM_z#jVvuMSfpU2!!L?38L65oMm4juH8mhJ5h)<DT{F(JKq=y=1SWJX9jw+g#4j=_`ynE*2`m1zcCocDr7#4hA1}Qv%%sXE_^<G!r!Kr8RwIk8V6|tZ$1>Wj"
    "yt>c1)VTkxXgSQgimxm>X0;bHDmk;gqB*a<Hoe$3akhG~jJ7B>H?p`oyuHY_GP#K#Ix)z$|Gh%L<hql)Q?q+F0JtGBqqB#wMK)TuW;e8^U$uTX%O0a18aKEz"
    "7_XwLHm>%yQMel-+O0t_6SnEI9W<!1S2Ywk#V?b)$F#IH*s_*2*074R<F*K`AhBycTeTOty*28jC8x2l7`aS1y0{&<G`)p1qbNT+A2_JBnKd>xLZ}xyTD8(S"
    "wz4@lP_NM<2C>zyXExuouC!#OBeO|3(j-7Atv5k3)+mvz2d-_mg159RP^En^|FjphL^G4Di8v29eKbqE_b<3Mz%79+$+SzXRJW)krL;&s>9r8H<uwbj`>g4-"
    "__kBKow#2(UcDSN{hm%c1UHei<~1ZN5hT<(-mOeJVXQc=GAUZToG$}DgSq*)^C!2reXuq-8LIfK8@d|1Qa9r>va$?36+B<7(YRN?dO5Q<g1*hH<h2{LX*rs^"
    "z_Rr=o2%Y7MYT$|Ew_BENVRZ2!>>-Yyfv|~cBGoK61i-<gSehITfK!eytLUmdNmNWfHoYmpt2A;#I^D{`!cUKFtR8uv8->bD>ja_qO>5Ptg{<7^B<WqiZ?DZ"
    "+OAKvjjj2%U$;pukg&5bB(VgvmosN61~@%9oV8B7L@nkuP%Jq%LbXn~gSML>lC@nv%(JYt+BIIU*rFJ+v$m2td$<a?d%Y7hUnPG!5Hw}AE;bXi$gdhYP%#iX"
    "%d`_VQ7peKjIT*Cc{bX$j5rghbhQzkrX<%ksW!qgTCSG0eXR($I=I6pgRI9hCb3DhtTRY7OE@7oK)7kUva2Jy-!w6$I6Dxnhc#R}1g~(sI6IB0Hn=9Wptg8A"
    "K|KyKCO;&oWj|WH_%$!Q_P9SiY`I^we!3L7y(Moun5yTpOQmHqlOaDYEG?w9*(hcq5hH*wuBzBDgR)sCiJf(<Lnc<V3NVl`jwR2qST$%e<*>P~|Et!qEGx38"
    "@+RZ0JFhr5F1BN_Wi<z{#WZ@cfGKY=2Q=s;ZZOTSurT^Ir?3|;60jC9DJ+4pH?}A$g0ZM2-6{ewTC;#OY@!Rb&#}fLgR~j32(8SlA0RF*x+?^!%qBQ5hoDg{"
    "$u3AUXd`&604JL$Sg|>;LM=Hjv#5eD!L(g5J29OEHY=O7Gp<**{<P90Rjrw=Gby8@lrYM;rzK~w$te3UEiL3NFeqFxb}i*HL$aVP@GzOGFD~OSqq7_-KPyb1"
    "e6SO!RyGwh5HLqJH!d4C6|8nOX0wT~_a%iXGAE3)+Lg>L<s^`!ZZT@Lm8mPR%`~YnHLwq?qcQWZWT{QB7A`L^H6$LfV>GL)Ww3uR$t-WDbf?!PX((!;^Pv8v"
    ";<0$L&Y+mH2Au)49W>^q(=$S^Trh1bueSCz2{Es><}#(Qu!Ej20kzsPL^V0EdNRqhrmIt_Y_Nc@NwOfb7c4NYwKPkzB&-EAAguAPi8QV<b}u3_yRb2?zq2l|"
    "5UbxT7`L1-6DZ!Xp|4{!STC2Z0;`IygDX$0Nwe*+=`e6HHyBQ^j;{eS39$SuLa}}_NU=sVBQJ@urmb`_kuk=hH7Ibj60mit+bGSlL@UcBBO}eUCnG$mN-`|2"
    "5ib}o2{VbX;w-^27O>DW&LOL;eJr&uov9?O6rg^s_$v9QeJ?YvHmrm;1+=&_sWPM@JGDtJ$gW7XWiKhWEV9NhT`ajI2{a11+^<Y9$u!<CmMx~UkuJ<Nd@K^V"
    "O083}4lrdWVYzoQKP+Y^7c?d`889w0<En8uy08PI0k7jU`lJMn_Z$$lZL+wpI<<&3ATa4JJ1O=sWT_@4WHbsclDAp02e7TB1F}Xi4<AXiSF(I9|E!*{5UNHp"
    ")vD^Oo+4zJGo@j$wI%~D=q*~V4k~6cL$@NelCw{!=d?ely*8S&Jt&bcLa>G`gsIUi*{=dJ$+2{$|1gvzN3BDu%`X%<qcFlUd8t>hb|fn>5-Ei>@3Sa0XDgbp"
    "zcBJHyS6N`1gvqVJF<W;mZ43uP_eWs?5VG?Td2S?o28+xVv+7Gbg4J302oj)`6#ZfoGMQ+o3_=ol(B@PHK-q`LN2AW#kR7mYpipy*0F`HVXinP7c9!JZZo<y"
    "D74ES?;l<;4lv^)M69H(>aa#3dNH{#wJd71DKM+6+O+>9zp$Ayovk;nnH?`Sxvf63Xe?PUc&ULbwlVaqBrk&`G$}-`z@{CjGciCkmar770<=>uq^;AjOSYpf"
    "ldsq?LNI47A}+)<i8B<tkSs~8l`V3oMX^CJRWDwzjG%I^6R{SslC+1fYAm2Ij5V&OX0Qz~4l{r*9<vv$2s4~9)FT(QpdxFqhN&Aiv#?{HA-FR!bF1IA&?fCO"
    "53m6>9W0eMmM(1<ek{^2-LQEd?=Vxf;IIrZS}T365;|Ba&awhAW;9Zp6E`<0(X2BveJ=*I-79T5H8!2J3^q|N-Yicy88w?Z5i~_CnKJY|f;6<SN;QBYd7YOu"
    "i8Y@y0xhbxfi3D9pr}ALi>3mlI=DYB)vFw}Mya+m8L|B}x-1AWCn_B*+b>%xHm_?RH!v=;nXz~-c`kLU6*MR|MzI_{eK~A3fUEPeye<DRge-2cg|2}$@Gnj>"
    ";j~+&L$#zY%`f6AO*AmAjy0Y&lc@hR?KLSginyM%#4ca31u>tqys*72_^=zd3aNXv%A&)wD<UMYUL-B4uPA%4^s%tE=drV?`835e@~$1K*RU8en=n-}V6Lz+"
    "oGt??(I&(=0W1<Mfviih+p|(MA2b@MwJaz!CoZV0RGxCLq^j335VBOUVkD#}dM^GnbFGV@)ial`bt(BS)G_O;VW*NbT{Nnx#4`Z37cc}XyEJsLS0*boX0vrI"
    "RWLBOoUhxnAFd{`>@Y*EWw4Ah`mz)@?leWQUasmiDlw$1aW;oIF)ER-h#e<4BQ|$2P8|L&049tuO)t(Ynz6t*Ei-;K4mS}sDkoqsQ!u_U+%gd_&#AyMh$hvo"
    "0WNhac(hrmAG36~|Dj$q#xT?{exA><Dz0!e5U+=`4K7qVpDf)k3#@*sA+cDdE-|OD{;)l=M>G{T@F=k(_b*T@_AvOk#wSdm;WA#eeJ>laDY&hy?5tR@8nm!5"
    "0x3GUVXqJ?^)ghoR<6(~2CE60f-hnxmbJ>aY_wReD5#w$P$|8v3$0_QT(Qx!X|bpxWiWZI{G%MN4X=H!k}g-NaT?085h?RAXDwo{->fO6)uj6`Jgl25UnJ<M"
    "WUX+jShX{-*RpRk=_Qya87Vd{R5UXzN+~+AYNk=IA}o2ZW3a2GK^(9nA23KUi8iD&Sh4^#M6T8{cC`^SRiXAc88@4`JFk5;HMEDc6tf4jldzzz+_V?0PqM=`"
    "9WCQA79`TNDYUmNfh=n%R<ivpQ!ueKkG0>kA)%18MJyq*OQl{m!kjA}h9o1mFRbaS(J&ROfi2-Q->HVF1t<-(RW4VvOf1r{6S1$Z12L(nCZ>KO(=9SF?JxAL"
    "pfQ)T|E&5nqOqwqT(u;(L9NKR{F)ju%A;m7Ots4yQ!?EyQ?6t%6f+>SrmZR)5-{yBwj_o%$+BLrHZWMSlD<f}QMVkwUp0EY-@2GM$+-h4O*@k^bU8S^f3PSn"
    "T)W}BU!{(^e!3s5xV5;rEWSj*)wJ2ZtFn2!syb*i8M8OBLp98_Cb3jE9k9BtJ+Pj(C9$ovc&-;Ly)-T{`7gt?IWHip1Gcp+P%J1cU9GYvXe(==<uD^H0k9mf"
    "Rx+lw+%ktVgQiWZjyWAHystejg|x@4Vzt06DlpYC=s4iAx-aT5+^>c&NwlG`Dzz0fr7<I~vm@uMS2pjnhO@gT;52Ks8?iAraj#;qf3nE7k+80`XRlc;k2H5N"
    "8ZZ{M-Y!Zm{I#Vkz%81!ajL-~z$%lez%cu_1F&+gwK7REU^84ZA*Yz5fjNmOPp<?n2etF9#<i*~B`^ar&^WrXO)tT!g02`a?y`)sZnc6l95RQn$RcDhcs7%>"
    "VK`<mHn%^xOSR88-@N>|XS6^$Z?xUBBf2Iv3Ns)s{x?~)B{>kQs<?S1jW{Kt->&>OX)~;`(KI@=@-{rUcrw?uelw&pBdgw~b~y_v8m&Alue6P=ueEh9RWPtI"
    "*f^WA%q}A_1+n8W+q53CAhiiJ9WgMkUYhr`T{aT4WV0i<*fb}#n6Q^OkFb@mHnGjNw6JBgHm^S|g)}oUJTTF;?k=shB(`ZQ$t@2rOsg&@X)0}<bueu&EwJ;h"
    "qB0~R-!f4%jI7<LpgDai0I)kSXS5it$h9ag2{H3A<2e4ZVlN=BiLZDtDzwh6FSXD!<uDDcS{$D+r#98J5wn}7`ZVLT2eD{34zOderm)(!;;`1VajvH;urwzz"
    "2r!?t880EIR<_|O)h&duX04(nqb(n-SuvL_wy*22GO+z4MYqyAmpyj0>7o2PpgGz#q(KHcr9gDNmb}ch{=3gVdbnAj1U>S)IXO!+$~;%Rr@XW}1if~#=DZL*"
    "BdaK`k+H8Xn<<Ja0VruIz^)pwOS0}Qr?S|wa5OuyBCU+9Cbj>tWw6k+gf^}ugsP`4lBis?bf^j(fhu|}*dOLB?Wt5Ou%u_MBpv-KK(zK9IjZO>PBgBOZK~m@"
    "7czA$xGcdiJSVlWJ+g<Y*`m5AO)<Q$&L~<cwXZ2GU!>!z4wN9UQl(R^UM?84T(NGYv8igaOE4ZSh^HbefUMRmai_*Av!viI%c~GCk108;Eh8MR{H(7oaHTvg"
    "Z?`BdX)jeI-Leg+*QXn<QLu2GnIe0!qc3Eqo2QW}=q6q)9I!&HL^4FNiYp|rM>Q)f;H}-RU$iYRmakc?v9w{cGMjs^)G=`|6_#WzQZRieMW!z<cr{(1%_#J<"
    "q_m+d{4}MejWR*CuO{oaF)&gyeXMD&bF7}EjH=-$i6}rZ5F`q&1}QbIK{VAU#w=JOP^?m~@GL^9(Xa5VEw0k4y{;aoNh_SGEwNJ|LMFwsx1{&1VJ0px|EapL"
    "u(CQW8Yx~dMx{lvL9n{7-?DbGEHlxtAh9(sU#clFur5Hcp|t8H!zg(!rL(vs2B-xs2rf9FYcPSO=A}=u5u~#$fGm|AJ1{;lNUjR24WXK>yRn`uXf)I`1GB2E"
    "rLPY#elayH3n*qWoHU~{;;nS9$tSQeqbV)0sV{ae+$@7I5hH0Y;io*S9kmcCt}st9>aAC^7OyL<khA15{~?hrNwAD8WUM%{s4G}6&nlp#$19nx$f!rM#Voq7"
    "Y`3thE-tpK(yI?KbgS&J04-{z5}mJ^A}mL-Dyc&tqbqAHp|xZ%_Ox;;iJ<K<v?folQ!j0;uPQ($VX@RC-mE>S@E|#~nxtYT{Vv(3Ixq;7=&htEK(mvsY_Ezd"
    "PPLS;LoXLJjxY5r53VS*ku9e!z9kqjwxJ|3RIU%NmNG#v7qFhL-L7=2YY?0uUNq#WysT|8o3ZS$EUIR$iKd9JAgscwr>BV~h^>DuHm{2=nla3%?5Iz)F)79!"
    "XfTu_WH1sWZLothsId|<X{u~6oi5BK=r7tW->|c(;GyXuhBD?5Jg7`CjkB_(M+_9O!50oJR-x{o&8#mhw=Yz)&loYN=d8D<AQ_t}NU1d@2`)V_>8whu$1pRY"
    "p{z+G`z3iWRx+Ne*s?;ltT8Aqye^_M8LFSK4U^|Di!-z>ov0`*2`xr2n=wMNRISCbr6rLt^0EFbu_u)$Ypl^FM=c8}nk?0#0H&6p)G@m#d9pt-7%+#YqA6&w"
    "*t26WIV?A$<1`YiXD<z-`7anT1F#saCN7;ZdanvBY%hJR)HKksmM~{A0<h*B*fKz<j<Z&>3^YF&Hnp3t-m*Kbld5$qYN=SUfTpXi_%xuhtT2<b=q$@LEVcS6"
    "&oCM<LL^+XM5yVjUoPb+aV$ZoZ7^iAjxeJz<FkD+nkft<?JHcUzpP;~&#(ou7O~ecrmsLIaWHnQlCVNAd9b*wS|-e`_AKKd1E?@8nWbK>%`=Izprx`j_@RTR"
    "QMA*szOHdAs;ZN;im{NGTD1bM>a-UyM6UiXVX?0ppE)Zq46@C!#Im2T61R*pCN5kZAh6c3)GtY~Q7%fa;~X5VgD?-I4zRj3ajZHUeIBza4yZvcmzXat4z3rk"
    "9JI+U^r49?g0prn*Bhv`sGJwE_%1)OC$+?_f3%#jV5o(&<t`Dk7p7P*zBG9<FRCG;EG<#ChqB5My`N~Z1Ec}51FzbwtFC=24i&L5HyA!DWvxpl_bi;Xt0=Rl"
    "N~Q~)>L~~?aWHc*Oe|Y3h@>K<=(Q=SB&;ng4Jd)IDy<!|%c3%>ho-nRB{c}L>p5Sl94rs5r=_keMlj#7l`S|i_9hB2*bUFKP%d{PuBx7>T&xf+@2p)h!ml1E"
    "ejwYhVXzjqMJ;YG=&T7cDl9mx9j}!v1g(cCJuS#GrYw9h&a$Vk<1{F-sxSdBU$h}7Z7O9iDkmed8Y!Hxh_X?uXf%Yfr8EyUJ*^n9uq#Y4axQ{28!!+szp<dO"
    "JvEy$qNyCOld-d|wwxe28n33Rcr2eQXs|Z3mowg_r?JwqfU?OkY^>I+J~H>Vnzh`k0<3be1tJQpdnID9B&MdR=pf{<mn~l|nyuEcC$Fq8Nv#(!xh*8GbEU$q"
    "lQkW(E3e`+D6m2{ZniftST&U@BCV7$EwGy^khQtAg|5u0t*falJg?puPcU37>7I|O0WDrB{;|=l$|S`y;VZAGVkuT7WhkDpMJggSUb9>*BPGBrBO~;zt~4bq"
    "ZnC{EYcJ$9qoIy55U`E2z$#^{zb#HPt1_l4DKVlhj4%Q*La-(yLA3O?4zo)z=(CHmsVmjAn5c}b^DfUS0HlsD2r_}KJ*v1ih^Q+p=b?Hs{E(kC{;n}Fkg&6{"
    "kQlw9$S-oJo3D4B`Y)cUurEw1(6Di>s4WOE!zh|9BP~X$YcD6NcN?}YNiHKV8L{dkcdi95E+a-M{VlH~xhJzM&o0)cT`7k!fgq%&Y9Mx{hOiB&UoVs?4kx~>"
    "`znyI6)1}{*eOjg6S6@xz%^^9EF-Qhr67bVn=2J8j5UKWD6_JnG_r;?EHG_2fHT;kH!U@-hMw!QF)Yq0vZ-3Lrl{m251hdv_9=^?7^}>uW2EaRD79Fu<gj)t"
    "fT#*CA}mfd46vFk1u9y!doI_oH8mF?2QK_5=Q4hwhpo&qQn6vF)G$-E`m~a^!Y?JMur1QCMXw>KBBFP!y{m^T5wK$&Ln#I*yQtSGsI2cXiL(7HVk`|bvz$<)"
    "#Vv#_8lup($t_<m2`p+gp0OM+UZ&VDj4ey3DzPFfBChHly)SzyMW`z^QZW6lfGoZsfh_%`YcAZZX(;Y0urC8BK(DN=0<RsJ>@1Whdn-Al3@%Zz*s?CA*Do3|"
    "BBj6_ODF~<_#+-IhOL(-kf?Ap=`Mt<j3E;;crFnz|0|R$2dz?_rYgCwYAMSoL#|pXSC=>?QmeJ345TY80Ikm|#3}}>OeZR=Xeco$H!GDe6fLNzSuGqeC$W64"
    "D=nZeHYUe2Tr|h8Pb+RUurbvu1udtnMy740j->LkoUz+7vZyDn2QZzmm$LRD@Gll6lBfBy*s#y1TdZd<e<Vz@U#r6^Uo}H7zAIgvEvzUjQ82}?8Zreqp{z6{"
    "XDWoHMJh0+@UK`kE;BkU8n8aH&oM!?0=Cz$dNR+qg{XwEE-&D%FtY74T(o;MkTg)F1~Csd9k<7?jI>~`5GiD-!>})}Wv^zhCN4`SQ?D_t%d{l0Vk-8ccO*Kk"
    "8?u)!4=!%7R;wT>I<purEwa?B`?briX|NfyfH1GLZncK9!ZF^e6)++)DXky1qOr=Y_OfR!$*(N0#;-1{04>w2F0Ht$xuq|!F0JRXUMM}TQn1ml&@iVf868Ws"
    "pe&`WXPQ;Ei>6Ad7_a;@v8|6NN3OXoi<@5+ysRZL9kLXlcB%g{f}=3246>)Plq6au#H}Bsi7JsKDjwY)IxB!K>YyYj2{6+!pf1az&@5=M&opMGKCKI}yC_C0"
    "L$&~|46Ifr0I_W^Jt*odlPK7-)-vv{Xs`$=ke=YI+pTD@P?s05FtAavx3MF#Af3h-Dlnp}`7iCMIH;nqCa6v*ajeBGBCEBb)2$V$Y$<&!D6~*5PAon&53DdQ"
    "V6P}EF(oytxUHb7?lKUx;V^WtdaJ#x!!A!B4Xmjz?kuyhKqnoq%BsL9%PmK$11)Q$K&){uvLRKUmMj=1_bU&p8K)no+byClET})NTCHoWGoTu)c%@0Euc4YK"
    "A1@;@&M&~Qu_IlsCAiwHShbsxpf%npwydo$OfQBqa4H&<IWx#H|1O+1inPlwksMW`XR6aJ0y8wJDY2a`maI^*tt>aQ2?6OY3a~3IcPvIR$~0&uB(caaO)gQY"
    "P&M?c%A4S{vo2Dvt}?bX0jFuMnzU{*S~LeFTP@wPtE(q9mLyBDaIuuDurXRM8m8~C$gmMEc&Qegs3n}D)~`M+wk*CSa;}S|z#dF52dN(^0xzGa1E;tkz^yDP"
    "+&7xES+|d~cd&4~(K|f6s4!hNtSJDtpE7p2WGq`VoV-o8*DwJwI4nK14m8lS?6o;KcBfA_c{Q#&!8=Yhs5cck&$Kx=Wwn#Hv@Q3w>Z(1kRxbyvTf7*(Z!r!$"
    "9yb>+LAZ~te-)56aVStRm^JmZ@V9Lz!8_DLYqhbp!a31B(>ZxKmb`;D)wyptC!+1XvNmfiCOVP5B{&hlD!HS%iM3|D>c3gAO1wKXYCPXK&N!ww4m-Or?!S;Y"
    "20AD_0y!KqcD7cs^)$4$3pL%m`?ys(6gt&GOS-<fb2}xh<v(pgi@KMwCb<_ktSqU#WjM4vGq7~IZZfsFPQI(U)w~lpqb`~v<vhW@qcv@|iml@^HaiPDr@X*8"
    "MmMc2jJRhsRw5#_imaP5^f#9zFSq#=7d$LN(Y4pL;5nK-!Z}hnti0U0N4bhPZz?6fJUE*ypE?r0`!_JaCb_b?UbxP>dcUtVGrV{-GCWB+|FAqa#X3AMxW8#Q"
    "7&<*X8#$V@9yh7BA~<3(DmN24xVSeteL25A_qqhSojZo9ls`p6AG)kDzPUIzH!Ezs7df*$fUW1aAu@uv9==+-9XLukMKF1^#X7vcL^Sxa*(OLSB0Fh2U%a0<"
    "3pb{~9zbNbPct#QmbmJ$&NWA}SFZUss5JAxW<FW9-@G8aPq|{f@<7nNo;v2b3b0T-Ek4~lV887{C@pBQbE<JQdAOlN$w9!gvOy0!cf5_jS2_Hzle-BrC_z!d"
    "Ogc|IIXDL?r!=^<)wU)rN;S(lPPh;`u{nA|l)F&5mpjv}t3P%^`?;Sqr@0w7<SzKUOgD=>%(L3K=P`1)%)W5CbGY<3D;-ETCp@0Mn>C5Jq%IG#)H-=P+q}Ox"
    "l{S4YQMll+PA;7`@FbPHY&JP67`SFB5Ipukn6nAC_&K&cK{_}&vAnLk`?!2KVYnN=-Zn-eI65r8Y&clJrnqRibUGfqzrQxLA-fecQ9L6$_BGqJ;5ue5Jixv<"
    "E;=$iy*PO=HMbMDm9c!ej5Zp&PPw!=-8nKuQ@cI6zB?1GgFkvg0=n@xD7n8j#k0P=e>lrL1+50T&@sEWRlX{^{5>x@GAYWkzB;VF*fl)46tFI{5Ig@mO}v~q"
    "D>vCM;I}3)J24VAm9mStEjE8Kg18eO?>l)x(6U~(J2}WbP&uYIu)G~6(79|l7bfPuNH}LF)H-#(syJD|MY+qlRx~ZVgTIF|8oXUJP&~vsO1B)j#ySly&%d!a"
    "&#{%bp0s+e8L)S$Q?=BsYP^oJygYWb<F4DYbvcVZb*msG3$5|Eo<0<wr#f>hFs(H}XuCGIy{|qrcDZXkT|Xy1461jv<viQ0;I||^__yRX{kgBM?=-Ber93q+"
    "&akwTD68V88Yn%mj4vl8gRfAnYOR$jKPa!L*R@Ee)+MT>O)A4Ope!jW)i84|&M34pF1LiPkgS6#MXfG22PZeGwJE)_Os6g+E-#KS{H`%0XEA`O(5Cva1||2e"
    "Os=Oe7A~ft^D8MZrZAbctgiYlOesXDlqtR{U9VRtH?d$WtSl+9U8-fS!LTB!?WQuG5iFXr94l%uIh+r$o~2l*LYD?BRVxy#FRBSBcCDf&H!%sW+p1?RB(jkx"
    "N2vEG6)3eY|01p~$D*pVSFM?_*sCC|zo-MM=CG8ll&ZcmN2)2YT%Ycyo3NQDptK6DJ*}yy9j?SAE2+V>z@a%Wsw&v3HL$L&yDCktbuXMG6s|s|X0aTm=c+2L"
    "w5Up-2&s;!?5SF(Pax?Z6|6R_m#g_4r>Zj|$Sf+a6CMsRqo+bCBP<h|jV@gwAg9<c%rm|mKcwy@!Ku6~>MScT|E`TK__9nSdmPUbqp&!vx2jvK`m9};I45x?"
    "fvNc`2^y5EU8zZ}#3?c;c%IWOO0*Q4E3Pi9t}o)BU8|QP<D?20#HzTcX|SFZJ2Abl%LzWF>8Q~tl&(3fEv*Ko?WG&73MnBiY_2mdH!PMT46y>NiK#;+!mf^+"
    "zpgkaX{~!Kd!}Hg;;mhz^s4PC5UCR>nI-b1btwO=dK_#tcBa0n5--Xrd@!jQdM#xz6g7}4eX+wR$tVCaY%s7Zjj3TNMX`#h3oG=b^(g)x!K`wsII!{@UnU-{"
    "YOAiF&!iu$V<+UT0wDY_Iw_Q_q^eITPbjY*A27b8O(^58nG#YBnIu7{E+;goS15+Dim-mE{v+Y8CaKA*Gbfa&jVbM`{G!+}%cklf?xI7e{;ka{N2tZE6Dk?2"
    "nWho1xhm`>FtDwwh@>bXM5U=Dzp9y~<dkJ5)1WM($(9`>^QW||NT{)_)F>CQ?lHD7EUYP_-m7XWryvup@hH114J>J`ORvN(Vyl%Yxhwvx&$87fL8uX?tRwIs"
    "9wsNP(XfJ~mMs{ZzAxUg=dq$O9581n;<3gk<D}=VZZZ}ph_b;d;iT9ocpXc#cP|?>rLSQr39^eY_?^cov8u8#^R11iO&`FDz%0+JqqGPat*MJ6tSG&y*QqEn"
    ")1XeO$|oN!U@LQ}A27hB9WhEMN3jkg#vaZlOsa$`oEuA}*d+d}g`wjrSSmy)|DkiU$SH0ef+@EmEFbc$yR85v{3<9gcQ1snpe%f@87u@XudVSd@~J?s5+LWL"
    "2rodfXsj=&izt#ShNUR6(x?3*$}7bsFR|DpH>;Dg`LJ84gQzL0gew^+=d%GYsjyZo%PP$)mbLz}WTdw*4zpjgw<#Ve#jW2iIj0k<Q?KHsA1W5Ep{qkMAFQb*"
    "11+_vcCgSaZY=C5QLdk}Bq-^tbSM#>S+Ietk}OfNQ7Ias*s*df;;I>=i7UjeMX0zV7pZe7Q>opsNia&VtFJe*|E;7Ywz4&-DJ}4_b1QBmpEKbpjigU7p{U9$"
    ")2r*8#;RYUnI-eEv8;TpzciL3&aEMrB(6!V#VQ7}Q>Ae%AhgM{Hn7I5<uALeHLTMi-X@1DY%2+{xG;CB*|0RYqpU5k{v!b(Vl84U-?K>_TN)oN%_z1lg|V(K"
    "k+QRxsxcEQ-7W|+UNILjv?7=(wlB{ttgu$Ct}S<{AE%%snyMlx1Ft<IFtMp6&8~Sg1+0CnXDwf)bFVS9Xs&djyd__)11W1J2P;W0p(cx{jkJfU@vb~FKoym("
    "H6S~!P^}oNtgX;3=duhiJFEpMlci%QaH`@Z2rUFLvaIPZ2&GK0)T}44ny}2QtDOWXLa0S57bjMvm!yR=Zm~_WfUcIXE}%;=_%5(5Q!HSeD6V+1wX4Fgp&$?@"
    "1}*;~p)I|pR<JEF{~**Yd$8lJBQyG~(yrnxpR;DD1Egp$rYwl2Eg=*v{xCPJlrkGKfUQre5VHI*9=3!v!Ly1q`KVnk8?{{_E3ex$a<W;h0<b``!6jIxUoz6I"
    "L!Zc=PO!7AnJ(-x=_OVx|E%d6#w8{!8MQK==dVbsWh<sKXPro<A+4ydJE}A^eX#4PaUiKD=P{A2G%k#<0x2T0`>fJ1WwkJ?Auz2WdND^W9V<gGqo(~XTA}VS"
    "{;le&yRk#8KrOH>o-e~Im@*h9N+pOcy|LP`^C%jv8?S~iBCvNYS+N!>K{5iGe=QrYH>x+HRk4*SBq$0r&8EyTP_4kRFDbbj`7TMdvM>=Xv@s+uR4LRdMyTqo"
    "GqI?nQZI-vGc5lgQLL1*;Vn-ufg~fc3Mpx(ceK7DRk1j>RV5j(vnop^@u=7%mauU!WvW7+1hplha4g`bGPX&tqAjyAi7UXfC#**;6R5+eIW)W)q@y^iezZTa"
    "0;im=k|%Yo;3e`f=_MAgmmU?dTr5zl>Zs@{<*@fFbE-xjfhz$nsiCT_ATa?6Hlm%g53S0fKc6qJ!?4q_g(-WpA+55WZ?sY`5io=)(=Z>e$TWbgNGj#BYcNPA"
    ")FUD&&n(B6Zm;^VE}>E<kfkxO10`p$La_*~RkJ!93a%9_KcD`qC$3*8xhq{R{I3A2*qOL6PO)||*fc_$PBucM8L~(#TPvZjSvRn-A1c+H&@fuCkg8QDAF7n7"
    "gD#yaotX`s4k(`~0xjz-wW*V@lqk`yN2!;j=`Jxai6l0%6{c&li7K%t`7pq%1TB;-9I;6rV6c`bo2H^KTCC)yb)I=F%A}(!^^wdg$g<s~-zR6W7c6)#5U_C~"
    "M=WTsDyKCq)}()<cd?TyZ80^Px~T9d|FAGD7&9@Yk0w2_oTyr;|1i3<?J4uA6r=hsVlPpogt9BHQnAganx}pny(@03Y$V;NQYxb{38#dptS?)w+oWx+mNSqj"
    "6EwW2uQ9x+3!s}R5-UJ3p0P`;3oHpJ_p&P-$1t(6{+}wFda-#h@TP~gN;70Mji^dBAg;@>eJ%j9fGe%EDw9MiL9FAa2(5H10H<QA3b1`E=&zD1cC<n#y(fAs"
    "fF9SJxv4a%s4d|r1+9Ff2quQKMlDgQX{vZE9<AW2cOKp@V4*Rr&L)kfHLL!pC@iEfmL7w!I42Y-psyLPfFxrsfvBD&f|%>9sV&>AKCBTUudYcaU99b|=BbIP"
    "Co*3t$SZ54`>V69x+#$+XDdT3RkL)jpQ!SiJS<kEBCjpAf1x|9uc$4pekeJ$j<C-p4JEgq;jlKThOjiV;Il)eo~xy+DlqCULZslS1hg%giZsI}IxTf7SSl8!"
    "N2toNfTS)h9;U;qJEq&Caj)SlKPq>xu(cpC%rUmIb}QU4X0xHJLamXl`I;`Yz9sXnZ?AG8t+A*q$CGR>1+Ou&IV+^BdZ~&n2^-6rxvVp)39-el@vuLxx}<S0"
    "wYRmafTQLVAh8*#2eBWi0xdtIR;($dd8ghf%(14jCa`8GWGhNBL#x&>KP^eGm8m!^6)kzE6te)HZK&olP%4_TsH?xQ1FzgHaVXcU7_U{S46yqpdL%m?AgnjE"
    "d#OXFnkyo$PcVrsY^{Q=Dx|$E+qGgWh^QVaDWhGUN2WQffT@MB<thWQ^|wT@2CSAbJ+AB^?=)Mf0+>`J)~h43x+kO^i802l-m&VPAFGR>JG8K?#;OmlV<5Vn"
    "{4bcT{vrmUkE+`)?Ix<SS|`M#y`rA4+p%}53M>Y(>Z_0}cBwok!7x;_QyJ<ki!gYl%C4O&T%{wXEj5KQKC}Wb=C6b=m9I6f(<pGIyR5aT;w@pR_baF<w63Qu"
    "KQc=cTe6O?k*g>zJFem~+_P9QJ)U$dtu1dINwm1B)+-vUbtGXd46gt!XEGD8M6>>?YOIhh$f`Xnv@!=W@hvJWqO$R%S+TArg(GOI9ICOVQ!EZC8ZjrS&@6#3"
    "*C%zQ-7spcp|QTLA1oTKa<W?}1SoB#j3+%SaHwV`Bq@}lXQhX%3aUygxGZ?6QX*P5P%z-B<*ipN)g>>rYA{(d6)vQ+?yOQR3@ySbpsrG)hqH?;uO~9D4zyac"
    "U99J;y{s^-jjx@rR52E`>n|8H>8w?;Kqlg`=`AxXh_Z1rZx`{gYp|O$@v4*_L9o%ZYcpW4_M~L5b1|wb$*uISkD-XL1gHxsKr9xp_O$7spfHLXge|QiOs}%3"
    "nyWuCZ7e@CjvoK1*C=lm=P84u+^7k$s<At+H!hVbXsUuP0U(hw_p8V*?Ik-j4KRx|W-`*Tl&j<^_bsj}&ap%;DX?X!G_2V!m@v00OtSwekE_+JHZ1Qk@2}Z0"
    "z@pTrv7@lBM=&}p#ID7u524+tmMwWD_@UD$vang3Lni$yG%K?$RjQ&brl)x-A}C-fpswB^z@W+~%&Z+FIx5j6`5?}#W-VMXMkXn=h%8wq6)*NPUMM=Hmnsk}"
    "da3Xnv?y#SwyFv+J1V3m=d#wZ7c#6OysN}62Ck4P388?npPt65f}{SjGq7>6<E=TaIjm4AWF^Kirmvr%wyY_tMJe`-f-3j1(kXK=!>)oEb-0hNUoZ}@1}wO;"
    "^sTF;bTO|lZ7oqVt*sCy6fPsD2Qq)IK(St~vNI#1t)soNV63AkE~-bdFER$PKCkX7?l7$`w5-=G6R@7PFtBDV6Dp)H4KP)&Tr+I0r={7brJa)_(I@jU7%6nK"
    "bEMmz)uj!vIxwLwfvRn)4W1scDK9Y~?weO7M6%VKEGMxfd@b)SMxn_sd8w%^rYoH;b+BVDsT?9K8YE{bwkT_*W1%&twy4=J2PmDP4ln5_r!S;5Tq;%|>M95("
    "lCiQZu`tY}N}&EPBrX{*s3AbKqO2e*39Q8}Y_I_&4XQ3IL9A@BSgemEt)*@hWiXd3!mrmLI51nT1FtZ#R;;D3#wp>8zO1h?lcf?OxiA;0S|*s8*RR$k!!5uj"
    "DXbr><|=wF471NFRjwDYbuoIaH7QpmrYe%7zO>RYTd_p4&Mg5nDJVuUQ?mN4moWacD>Iy_qcOs<11M@SZ!IOUAgeqr1+I^%^C)hnxGs>X&@R)KbD8=r7^$qP"
    "e4{(BD6pccRxj<aSge6Dcq}0;zOpT_M=3t8kC#`kN+Q}XWh*hSFRn$lh_?PQ!J?qEw4hBWM<+$9{wis+Nvw9K%P&W;9W5uZqOj+z3?auUn6JMagD-9?`=fxV"
    "&Z#r3NhepWqAG_jL#|jU>?}7dC8Pf@h_N@El(zn;`>CoeFD_;-8Z6tW=&bTBS{$`4mo4I|EG{x6!86b+o2-^B1|>o*#+uHtSg9tl;VfvU?W?CMgQ6g%vLj<A"
    "Sg=4P$R)NNc`T5vs}eyj11dHrcc`W*l&tI^ORh$yn<=I-DJtbC7^~STV6^X{#~oCqe5gUH)-8%IbFpTyw5^Y*Z!qqvVJq{j=PAvnn5l%O|F85YOs4^%>MJ3u"
    "ilM}+zp1LP8!FN*NV3nRPNfC6oG*7FY^5V9lCp!NpB&Jcw=0V-&mluBTB%|g2b(S@*RkWL9;W22U?|Be0;cpRU8L+Kda;hFh$T6!q$uU8<0@4z5Gmt~sF&#("
    "G9fLt=Bn?j6)FT7nyiYa0kiX&n=Xo$7BM8JcNWtRmLJ0~uqW)UysXPHY%BsX9HQndoTEmxx~s0LohkAt=d@s~7A_908mbPkY_80)?<xr=M77H*7c&Q{ydSqN"
    "fg;Va8nQXG^)TMC%CktX4J=fyV6@~aY^&d}=_m!LkgwA&bS!Z#RF`m|@Ti)sS*2~5P%s;>B%?X8A1pu_L$flm!6_ZK1uFxwP_cHUZ80({1fxVORxP?O_^+fe"
    "fu<g)x-EFHM6GtH_$mCblPl@2J1}pr{V&a}bR%^zA}kiQ>MwV)Qm`5_)S7;)gtVh37cw_2lQzAo&N2`wp0eN{`7J1*G%%U5Rj(SX|1>-s?WrX!kS%YWo~&80"
    "w<Yu}(Wo1!dYl=rfV0Z4RWT_g*D(7utgLw@pexv@=`IwpQKs)N&n~|)D6ojFmahdVjV2>5oG92ZSg_YC3@&gh46Ot&DyRJ`2p~-_Y9&J-3$f~{BeICGe=KGy"
    "wykkGd$j8?I4eB24KxTfKs3azBDo4S+&v*U=QnpbG&sYr6FE9HX)<xJ5V3);4LKaV=(WVC1~_^h(zvv>C_S1ml`YOXGc*S;47`{m6E&NyXe}KuxVmVtTr|xu"
    "PPbDw+`4x%_P3_9S+rujPq>$_C^3sH=QiBD2(0Y6^fNg%!Z66R6guLrhBa_FYA_$UhPR!&NH$_LfH+^e_cn(!kG17E*DiOqe>Ly3Ya<!8;WVK&z&(&O+p@<s"
    "-?DQ$8@kmp{kJSIakU1lK(UaxZ8gBU;xP}VO1bH?%QdMob2kjSJ2{#*u`z2hNV(-OVzwW<v^6Cw3?J+z(ljwG(z*~e!!VY#3q0gCi#kd+Kr!DovZO&YA~_2*"
    "{<a%7Kf0hZK(`070JK!RK)6P@6Ej9B1~(|ZQ>_rXMKp#rb}nqR{yA5#IW?a+w=p`oV7PX;B{rQg-Z%fbYBx?f1h$|!*)Je7yfyo>9h#sn8#OqXusxtO1GFqP"
    "ceD06fV#^wySD=}Pb}A~p|Qv|zcm26lQPn+ez{DvWHqxgIXC0E{WvK$k1_Hy5V^6f`mHEDsy4kT=BV;4mNXqPGP~3@Ybgn|5Ih4lpE?J)0x|?PU>+zmRXKw+"
    "PPjlcOSFqL12#=TbF85}=e2M+$~0=WNvv(QqcGL8ayi7V0xyO*_%ReYfU;n{sWfh~<T8}GC@NI0Z7sm7R4ezg&o_6hkfNNWHZ<lsFe+oU7&qat=)kJ920D``"
    "6|-DACc4ru6SyKUj3|$%bg*(PJ~RQloiYloJ-K+Y3^jH!EjRbMJ~=!#k1-H4DY-$k_O9SNi8ijY!zS4vsWcuK1G^hF3o3i80X#}Ho;u<?elh2@NfqKVCORWE"
    "Hn;3GZ@K_7zPG=#Z7yxRYPjLBH8L42u{IXHUaPaY!8DmQxiHGK!8s<bLp4-5XELL??J`ulLN+2H9608=d^c7(>9lt^V<uZNoi*gL*B^nj95t{Usy%x(v#~Wb"
    "&9j0!c)Ij3RJYwR{x)Z-Rk0H|;57WY{xbHkQMs<OH8oi>j5h(gXE_`;UouHE9l3oJCNN$+^)-91!JWY<qcmYG3%dq2$FGg33p~y;#5%ArJTaHHI;V>>H#yxj"
    "(zZ7?QM&6iwYIRb0x562O}I9&Pc-}{mNxjjC$L4j)HLHY;V`eX|2fjEQ8k!2b}>-7IyJ?+JT`5+9XQ{)XE#?hRkhDJyrJYXel=*Zb0RM*CN)^IuRSz1kg^*!"
    "uRL<NM?U<zc0TgC>b2Q4O+Rm>;<%_hJ-X#RH$2Nep}Kmy8n_8R8LL;i?7B3qm^^hk4YxY2TeOX-F}amIF}!NEy*$^wSGZ84vA)}~LAv>|47dig0I(*yAHC$h"
    "ak4R_N;DlXE3135Eips0Tq%FCSE`t*_O5j<owV1iZ?T)OM5&{&ilmM$EFP1yPpfIPVl5XmNwSDE$+S2y6tH=);UG#cTd=XQ?5}1qF0MK(#3IwIC@cZ8G_i6o"
    "B&}zuS+SxrMJ!n`2`#FzpQ&{$S}vfmhORoW{3=|nzb>*G2_$5qk1&-iqnp+*Ah9L4pBkSlJ19~snX?iqy)4Kz?5yB0aja=As4aA?`YPKkZM5XASDbvWRjie="
    "`>nyP9J8mlL@;cm6(@hEmb2xsb+NQBCaSNl(xS+)P#;b(v#O}7qOr>@3$b*v^sK+Jdo8oCd$8;^Bd4yZ60g0iW~fRq4>8{<7_bbrc%(-)eY7F3%C5_<OE4rP"
    "y{ca&QYk+q?jwb=0kl{l05CPT6D>8R#3|}6yex_=^dx<<t}7L-*rpPUzpyedGc4z%)0xUBb2Ra-T^vfR^0TCzbgcR=EwCcALNTf|cPn8l2r6hQJt6fbb+4f*"
    "aW4j_5;FND2eNE1=cv~(^00=hbg(fkm@u;~gQzdBAF}1Ncr3uM7O(Rz>oU8x79@!=m9$W;fUgZWVKEOcldht!=CmsvI4FXtb+z&(0<;||gQs|+YOIShRFCqo"
    "b+z88F`bFBL9ebW6R@SQ!X^-~_ACuBhp8yEr=(~qi?ZmlkSTbsQ?o*<DYIL(s;z32MX!*yKQ4qRuByf%wySHbmZzMvK&Lz^x38TqKDEZH(J;xhG_5?W^0GFo"
    "JR_$q;4S?n#T{uXQzW7@;-fb&QJbTnb|`}>bS?$0Zl26B7^wvy#1POWOCbR+v9FRWb)=c8s<8j8@F7Q}ATs$Yhn)zks4PM=EG&j5hAqIZ;v%~xB`NnLUM!&`"
    "o~j_Q?64ZOHLnD%^{@c1W-SY`Y^;~CmawrPIHL)on5?m>W-5OpOeV*uQz;FpWTtejcCFH!E4QmCt~S7;Kr8pP>91_9yD4du>>pCGT`_yJBCH0lLoIJDvL5m&"
    "_%XYnYqb%yw6H}sdMx;zYc0LAYOK;7JTA;MGOSrInI!74$us1w$E`}H0jy#%x-DBYuBz!OkTg@LDU^gTFfS~!ex;KmF}A8P!ZYJEye%=aPO@SxrZ+6CNve<|"
    "*{$2D5Sgr?)+~lDyf4G2PbW<*MJQJ;Unl~nnyD`*p(%JKhb6bCv8Eub3M#oJTpmQQ$tbF>gfZ@|rLjFM(<Jw;HKXLH%_#w?m#8SMCN1Qx5heYrrLjaFUM(-J"
    "%`lgxVlXePqpnJ}V;BlFXfXRQsic%KJTM)#3@<6JO_XCV3NVkYY^yvU6f;7ztgsrf&@XSL5U#K&U9CVUfF!#y?<NGXyf9p$VIPVuv$Acc+pjw;_nDxY-Yv<X"
    "X|0#6*)U2m)veMc;HoaIJRl=5*C|-2tFKV7Y_k5Zw<+5&hcaBD3opwoS}c|-pdJ(?Ni2J_VzP%cM=;(nf3=vP?W3MDH?VfJ*tl#sGbzX|LA2nbfVSqW0=2Lo"
    "EiE&#U#zPh1+Z!^k1%Ddh^Sz=NGPPSKrNdsbGF7VkgfE!<umCfJuS?zsx%(3399=jd?m%LZLYEsj<C)&z^Z#JU8N>2jjY|NeyDdegsr74-7qd1udcSJ5i1EO"
    "m9l~}^{Mx*W3TD4g{g2f`6>>yf--2cF0F^OsVt~3{2+m{qq3@{618M7wm0-EGOpFH{;uJ%`YH4*7qMR~yeEFB@FV6U)w6Uo-=-U;C$p%n52gyN4YM4omI~l0"
    "n6mgUvnvuX{jPm0p)cR6JFP_{RWU6zp{XV@God1{le2lT+^cIUb|V!rTdr!WeW_KkS1z2dfwJW>Ff>@J9;F<z!J?%urLLGPr!+URN;E4mf-k|XA2bapEipZ;"
    "j;bXw1huj)<)E!H)U+z3elo5$fGbHd?5-TN_M}TK-mKoYZmPYm!mHjg)hw8<_6|m&Nv*sk$+RG>uQoLx8nJz`Bry)M7PbAZZ>+a3Lb6$`DkzO85i*S@#wQ&f"
    "@T-lqm?Md^MJN6!3n7dqtuA1#7cj>#N2NckwkaznAFSdjek=~D7A6v-n5~(xA0lQjWv&A*BQo`(12*}sQm*r_2%>+gY$!w;1G7phzcR`*GBOP{vb8a#L!^J9"
    "Jg^uqcPlci%P@4WI<xCD_OFtxnV?`aXtHXo2ePU#;V_r8lBnG&g0pce*0MP;PBJkuQmkpPf3nuE0-6dZZLl>WAT++KYcg7`W3aL;0kZS0GpXpRwyh^F8Lk>A"
    "L98(@j4f?0{iV(^dnu8$^RMBvKdW7?XC(M7m8hN~h_aZjZ!M=M_a~q+YOLQV$g4Fnf~R4!Ml9+wS1hS9?z5J)tuG}p@v=21*RWwOi#1;<QY=EG!ZBH_V54R&"
    "aW8wTMKL-ftg+oOu@@sSMKc_*h$%3rA+L_C!z_a>^)XW~3N2HvODq&HUNNJw>8}wl%`f>iNwkD0ZZP~TMYGH|Dlj!66Du36V>GTc6|Hxy4}+U9I<<Ees<2cT"
    "SuOi8NVQV2>8LueJS_q(B`WGPORP~cBCFP}ow2&H+@=h(oFfLS5vvR=MzGDa)UkZG`k|k>eJav0+$$EA(kLIL6RBM>fidWvdbTF412rG9dbBpO4YjH&95BzW"
    "{H$XhB(I1hxg&f704%DtO`k2Xtg>mb?kyNET{5*WprS^h@F+~3`lp1bsjZ`}POy6^cPmjg-Yau2*0$N9UL=XK>#Jp*?6O8N2dq#Y5ipycR;+@mIWe!JrnMiZ"
    "2o|s&<1EcE7^+@0Z!qPw9i-ncJ}U{YqAS|1O{?=Vo~)0p&og(h>#!Ors;9fDS10+V*sS=jdM#P4zqBDOCor$CX|i~ug0wcWL8M(Qjjh8dYB80sRxetn#H=AM"
    "5Ulzskg&EZ3M+^*nJ{p$sj(2VH7kTMbEc54Mzq1HmojB67pd1KN3+ea-Y}9j`YcB$G$>l72QB-vg*8?(PA>+uDWEGb1gTjoF0TkQ(;@aQ`z!${!KenTv@a<w"
    "52fX?ce6Dl9jt4$IWiZqA1H|<POB~<qAV?`xU8P1>@DuI-=gs>R<ek(UMMHFm8>eG*Qg&dP9Lf*xib1OZI-yO!>U*)iMJFmLa|{oldhLBd#;486d_rqORO>@"
    "7a^UZ<E&mS&#%g{>M&&`&no#cJ)mza$tuz?2d6<VWFu&<?5pu7o3C`Lsj|$gswws`$fk`n<DyxpL?`DeRjDa7ASNU#m$P88`=L%T@-x*k&Mx68S*vERi>wSK"
    "^DJJjp)cO9=c(H<yRP@1>nK*RkDnN;5iJiMTN9ulysS4e&?xh)lO-W4J)pg??6BypXQdvoh%ni$Ews$3SS;?WM=flhm#aXhWiO;K|0X1~cPK}tU@$eLU@hJq"
    "S|(PfhOHMZ$S%(@k1Vt-=pCK1fT}7gc&LG)zbYr89;5mt<}O#P6tDy;hbL$+%&~!|MXA&-$uY>E2dh%6eJ2i~#jS@ctE~v7vaC@iFe$$=b1#*p8n6hc(6L{t"
    "T`oYeinYbCx~Z-&Ei+~?0IxW-f3l7s*skO=q$v?E5HKGyRjX$tkfYMI`zkfCUM&o<KQ3UaleEb#BP(Q~ktxG3JE#jKuC52J^fcEhuCP$B5VcM**eD6G*t8xa"
    "sjWA$1hJ!_lPonb)0hISz9M8Tx-LmD1T1o;q^ajES1)EVekm0wR4TJEpeX*Yv>w<ihpSGhASjqDmM@s9xhy=b{3*Dw$SW`}D=?p$4y;8kg`8P1!zov&87*im"
    "r?IdqII1=&GA#43nIvYMyR&Gp%AmC+oUN9vN3zB&*)A%vDy=9fh_jNbk+Cl*@h;FVE~e|X8n8#O^fAjQc`rk)ny$Vo^|Sl5Qnan9tFXf;w6rs}(XV_dG_XrB"
    "Z7Jii-!%Ir&8-@&T_Qa&F)fR>8m-o`JFC&E?k}t_W1^O@2{3V~<D$B!>#smCL9RctA}}tiaI`(QRIv^z;G=tu38?`vDYe}sZY9bsG%7)`6fg?3v$K1#b+7oV"
    "5Hy@DdaLNPHL%dIIHj60Jum{V^epfw3MbJf)hm87Ql<GMd^3ry_OG)n^)JgMRUx{stgpi@X*l{Zd^Gg2EHWpo5iTvRzOZmGd@ZT6S~MarxF>!z?kwmn%qS|F"
    "{V0^IrX=mER4Vr^{V!)R!!Elk;ws@P%`fGtORT#k)G*;N#VDF3u&W8Eohl!#?k7z#$)z-?yt0rk@~#P}6tK@QmMo&Jk~7||oUVBw;GYq%iL&4>4;P^>k}S_A"
    "+bggvmMW#Gd$F4>Dl#0a(U^3yMlt%d%BZO^0w8KMx3UYgjxq?cbF%g=`=(tlr>-|5p(LU-8mv<@dnoR#ttr7UKqwNYd$LC`axv&D391P*nJ+f4j4%Nm%B|h5"
    "SF)C|NHUruye}!Tl(JPUva(9HFELgxud$7$W2gQum9nHL0WngrFtdWM>9A9@^|KnUa3l*TXRt{uPck7gU#sFPOS0rLN2jE;@utNUL!%=h{V?{j(lN`dL#6$$"
    "4JkG+kE*7y6sh5~tR8Kl@G0IV1T3MZJ}4-yLMcibVHlCCQm}=Z*&(eYd8pN{_pL~-rl~Y82P0Q27_|<o`=snCz$b&7bRre5wxHoCIV|$7aT`mlHmnRPb1EDt"
    "b+B%ylriiqd8&Ff_^2$e>!zuxfvH9-;H0A~%ddqn<f+-Phb`wQbueS8&Z-qG&?wO;aH@?iu&2;2{x5?sS(W9gv#M8-xuNo>MyNTgGqCcm3^L!L&@W-AJuasx"
    "0xq$h)v~g)`l+=X%&cgv5-k3*J}thjrY@VU)UK2?^RDDDhAMHXc(Y_IcQ7cicCAvl6R@NxQzHPfnJ&h);xe$X@Fy*<i?4w%POP}8$R#^71TUPiR;<`77$_I6"
    "?j%VbNH0DvGomjlh^<yL@vsRrAg#tMYpUL_8>lI;;jzmbTr2^xk}O@D(kvdOWGU;VE~W-5w6eJ>h9&r{+A0IG2&W{g->`hO=$SdLFD~#iIxY|_ezQiI-<e#h"
    "o+|;aG%pyaQ6^8b&8$_nMzI_z`?3YGhZ*E9oGk4kd?yOE$*RVZE-M+b9I#NakR(H_U?D`R7o%XY-LrbB*(qVLTr@ea&$0}%q#}eY;;h4>;;MhFKdhy-WwdZ7"
    "#U=5q4li0L*ewAq_^+OvOeJC+`6lQn+ab;`U8QF%hO4_Tz!Ekpj4d}HkgX;yo-WHMr>Jl%5iI?&@3FV67A;X7b}hTFVKCP(A+Qf7w=Ef|@0pP?8Zud|Mkr}0"
    "kh6O+@~}dzgDQqGaHDUk{3xZd*d@)iW~~RU1t^^`?XTl3>#qJGTCB&d1-44Dt{5;gfg?Pyub-;5PqZklN-6;`U9aA$s;xJl)-tTB>mY2hHm;Vmx-f054=}Q+"
    "9U@b#aV+$xuQ9tYA+JiTk0b0PWGL$((;<p5qpQy@O{>){h%PEDFfIKlZLZub`z?VXl&qaB(ky7OAhErwoh{C#RV_fUtuIkBMjPKF>n#|m2rqy%qB26S5+{Qs"
    "z!V>~MzIaEQ>BD5ohm6Xv$nmpXR~jz@~D)k47SIm+oO}MZ=trR9;ySelr3MSW2l!f5G*3B!LYO?LbRl*F|B;4q%p`bB`J0+U@&JbinKK@YN-?}Hnq2<RxZLV"
    "C#c;h^sUOQbuZ_&2e3D=YOOh^p|J@u4XE`hFtBzlC96iYEvnh1ODVCiVYF+nc`)9wrL7$=^s!4V)~)WYA+PSJS1<*j0V&V6o3IA0N-#vR&#!2!(=B+cYOWrn"
    "=PGwFEhyKp1T7G;B&E`<#Im$A5G(a8T`!ESeVwSUUa#4wjxbiSp)}MiEikh)g(yd^?=bAO%_v_e&bS3C+pwauYo=T+&?<c+BDMLhuP_8Cz^|+(;3o8`$}CN!"
    "`69F^fv?D{y(ZPECbD268!&JzbRz>X6f&Z*I<Au})~l+cJF2~{WiAP&4XH%0gfgHuTdZau)w6!G6D#_%>n+nMa2+eKsH&#1;3Lwm3opAc&$Lc4`7f3y$|(gP"
    "oifodZ!>&4-Zz}Mf3o_vb14x$Ahf)-9x-05eK*d$M>-undc4{-Q#=*5ov=hbLn{U?5wSuwjW{^H?7Kd?lQjc15w>KyEj|h@N;XWsbhx0ria1F)OD;P&UOSPo"
    "wlpa$wKAEdjkp;$T(79IKpbJH)2v9a5Hr0n0IU)yOt^C~FfomnwJeD??5O#rnzJ}E<28mc9Wu@|11!R=@wE-Hg{fw&E;k4*{xKW0A2S>?Gr)(SMW_BUAH452"
    "J*=}Mma~<!cQM1QL^cd2_b`Vf%Q8eT@hWgIWv+y?rYRu2!yVHrq%`Nax}qPW88Nr4fi1GJJFMj`?XsdR9XF1xnyCh~Q#EqAFR?MKgRvMfaIrWpStxL_(ze#E"
    "_BM$t?JYvMjkqE-D7|<wt*#8Vb~L^*le9~;LA3_GimE9yBCPc{iLb&l0=Y<~-mbN+b+qEMy{+0VLb5bCO0|bDW4RA1GC2RbbTdY){jAQjo~lwXb|!!;)i|Lp"
    "*0tBBcs0nlay0X}|2LSAp{5x#m$W{xg|~LPy|%wO<+0ASRk<NEc($iDD7ne2AFnpH4mn0P{Tv`DiZ+$GP%y=?*QW(IuB~6XFS(d1jkJBQ>M?&RnX~@1nzOhv"
    "$ufVi=Qa^8&aziEMKb@cxHbMI5-mNk^ED7LiM61tvb%9D2{3>(Nw2Ugf3QX_H!KS_^)39V<2f%hUog%wX15P9Ei<&NpEYK$dax?C<d}vt?6r}gY&2oCGPnRQ"
    "ccoFa91w)Pc{nUFy`TuOJv88{k~g)p*fD!D!!>_33^OXVsx(-r`yrOC#I&ikS{_p~zo${NZLUkP;IV`-05&AIAvY+pwJ`-Xq^(S_hr9_gT{M=mU9@>II43Hw"
    "jyB4<ldXrfi7uQi6fL$YAFT&4qBTG%r?`JIs;wh6ATLfd)~Mk%ud<pZ#;*vo%pg{|c``4uN~VXXzN*_WtuC7=E~}}ny{&66n5|K;ur4jDSF%)}Pp>tnbSF40"
    "j-$RR{2WrOV=Zhd&Z*`wtSuca7%48P9VYE7xGID&JuM=wX)j2yt|@3Tv79=y_$MhMwlL8xrZ8<HSfFGuD=-YIAg*s5g{|2v4Xo}lv8mcI#4Wre^eZ?kW2pBl"
    "y0rqjRIx*#VYN!QbTRKR6|a6SP^tJVQy~^ITP^o63N+=WX)oLi*SD#&<gdCfQ90|f-M19C7qiBvY%>HdCbd8<XfPTx9kw~R$h#Xdi>mxGB(0?|?=)mK39!z%"
    "03v6tXe=_NFflhO#5BP&?XlH0khX3$<*mUmfv@edv8>p+nz1=8-M8$sbuu+A5iH}SJgtN+Mk8S?KrxguN43Yb0W(u7`?xT+&@efsX*is?qqG*d{kRmgWHezc"
    "YPu<?i=a3&BDiL_NV^`ghcZemdM$ylB{3*0Z?}B4p)6)Gsi~p31TaM@>MT{Cfwp)vleXb7Um=^X5-e=7h%}b2)vSE1)GW_5Eiu9<y0LLGDz9v=N;BiFBd(4z"
    "`!FgwF19}=Gcg4(Z?CAf2rN`E(lq2b7c`@%YcxwWQ#edA{Iec20673TbhK`?z%W~{Xf?nno3&h;Nw7sWEi;ZQ+q3#8tT~1<$TS%!!Xinv7%x38WHCxCudc?n"
    "Mlanfd8vS`T(BW8IVHBS1vJ4bJ*M-eWv|hu;~ge1%n+{(HKU3y<1LpY*rZ;l5-8p*OrU5T9H2s~rl*`O1TF)yGcdQSPAd5^NvS_4_pm^xbuo0aurXsLJ*aaq"
    "@hT9iw<ZcAL#p>Ix2ORwEUCgVQY>IB*e8xEud0-yp|PANyr&+tX|`ZB+c3W_*D|H6xvkeMx-k?r=&P->Larb$MH1Dh>@5B*XR^q&9yIPOys~<)9Wv^q)h`=3"
    "Q!f2A0xW<myC&){xGR4wPAOZd0kl@GTQzX6Sg^D&m9v_%MW~B43^Io>UNDHNOQX~^g|G#!)3b{)p)8%KK(&n^EU*zY2r~e<_BYlscPqHD*Pv`NC^2R=2(e-;"
    "fVUC2Xt&m>$+Ks$jHU>m={Q-q1h#Iqjk#|!g)OJAFtqbCRwvV~EU>k;W}^W!^f9&|Z7yatVx<o<a<y}};WH30!m(7b9lQ%M>^MF$in)$7(Y0(g__f_K6fncN"
    "uqh`tnk+gkBQ}LHk}4^&|1AnAqO2S*L9Qz<?=NjL@Vhgw3b{wI=o&#RYOgu02Qg-|UNLGi&9*T#R;+-v8@A3XrI(1PF*Lfa6E!w1rLnym+cSHrm?fw*b}z^<"
    "$fZRwr>FI`QZN6hqckxr!?M(=kF>}&qB5_r^DYOp-!3LH@FZq5V>8*O4zHKAgd;YrJ+NM<d9v}WhArPS1G)FJ@3r2pzqJ1_Y_dMClrhq^_%CcMJ+Q7Q*03@Y"
    "Ft@^|LNQ#XoGJ#Wg_wIUaxr)<mN#TCC$*(8#j{$opfLwCk1f%(<+om_pEW)vD70%RA+$R+4mAd)Q>ZerB)LQ}cDl7TI<2Lv$TS@{wXNAPX(_fgDYjWJE-_{_"
    "H@T&`gSyYCDJ*U<CNOj>H8|J1>$uXg=eeh_DXQ|bNwDrMBdqZ>LAYYKNHj4s3nb#Mh$$sE<FQ9MlC&GP8#u2um@$E+jJqGHlr&j5rMQ7Cy1D&0fvb<SX|oo)"
    "STf8j+AgIoX*l*Y+OMcF5VBb~SFxHjh_LOo7%-_ZGdKk{FgRnTI5Jf+Pc?uvsIp(Bt};P0svnFmpRX*p<g+fc3$ng5Br|R{<urvPKD9|Nh&$}9D79=fXfE0`"
    "xH2*~el;F4Gq%mNl%!*?KQ*JY(TpWEb2hlNXt35aRWOAyC^369gg3j0PPEJ~O0_~U5V7+zH?C;03pLQD@~zdfbT_Z305WGZnJH>8M7X{!kugFpGKRY(;<cx-"
    ">$w}ZJhgN*A2K&IL^JI*RJ4Y*LOD1sBDUByUZxQ=J2R*<NH<a_h_U0dr7&cwMlx2o468vj(ltf0=(YSbJhvq?DYnHk;;?wOa4}*yK(+X<psBqybFnwGvNS6*"
    "8>wTvB)XBcjIeJqccP9g%r?-rbhMkYEwgm38?za>KemQ7KrGfQ*d{c%qqI#mk+5>Gt*G=X>!7JP6D<F^SvJr$jWyx1^0-njAUC%-wY4p??zrqVg|ZQ^#;};V"
    "n>9Q)EH!PiSR_9vE+~;Eq%C2y`={fub}s>}-?9Rxzq7R}&9`f=5G_|Nc9HL{9VxCXDK=>~(<~Y>%dd2_X|j<lVKh#&rZxt$DJT3b(=ke_!mf0)c&lYI52Z@9"
    "jUrzy?6U~33pg4x4>;K{6|o4e4KtQ6^DkI4mo(t4#wN0~B&fHtm$=!v899VA;x3xF#IZyyW;Ihas<EWD5wY33M7I_-4YdHbGq<0!89Pd~hB7C%4Yc?$nK5Ci"
    "O|8B-@i92H<TYx#{kIb^aW;N7^Qf4zTsDU;_%R>6owHQ5dbIhSx3wfSi#xM161)sG{<N4bQ@O}9LpP4On6+cLi6`(h_%J81k2b)!f2-X(vn>j<4zch#0k-8e"
    "qpm48Ha|x-zPYWq>@oZ(`ZV7qDz_s#3AT7VH#*8PQZcKvKP(J6=dw$&Iy<Pcr8TiQSv0gU=^C}R>9iX=lrs6Mt+i{g@wMSAEj3xNgDe6&*e!9dUplfhS*}g9"
    "38;Cr&oVbOlp#j8tTrtrB`n~v$|Th%)+szWmaHi>jkSoloi-V<Nw|x+0Vw%3a<gzV6SZTxUM3$pn5mLBv#y;j`nGK|Niuu3$1$;@oGB2rJukdC%(Nl3*02+-"
    "lQh?{@-(U`@1J8dfwGmc2(gi`;<cW%E;D2@Ewv1|-m@M!Qm$mNj5AN6s5cC;+bsI2|0?{mX*BULUa;#c5GjT;cP|pFL$XaVrmfDkIwbEfE49op?VtfMU9oGg"
    "oE-8j^|X7huBzKJs5>FB)2>6YZmB;rYBJCzYqTe_!>{QwF{JP?kgTYxTd)KzWi!*VAGCTcIyrG8!!l5@4XPTj{;fT-i!+KWs4W?&=qPw5ouz*$3#>~lkRt@8"
    "nKb~i7&P~poH!9Q4>6D~1E!d`jHjlvJ~<e#*|5|oEH%R|>@m_9*RiEF5;XQQ!7{Hhy)>khuacFrjx?~g(6aQhH?0S_+`4|O2{ddi$S)tQHLY;4%dFV05HLSB"
    "-J5Z;3oU3e>NcLQ6R;vBjIp^dp{rCg<gB)_E2My{&a}=sh_bM%-Zq^ns5AdI%Q70cOfKFzA-)tX{IkCoBs;jNNVMv(KBbZ{{J23fBeRRF1Uj~|{VjI5Hat+P"
    "!ZBsCS}{wux-AYaYc&5bJT(L$M6@WgAtd0Z2(gU0HZ#aL`U*@eF|_kCeKfKtRI8S;AgNEU11Z%mPOWOL9JQ7>s5DWn1uc9u5U^-2Ni;IDv9&fiRwpN<a4~hV"
    "6tjFaWwT~1d$3zD@;TKZ38dpDWv)iEE+)P#4zW-#6)>l%B`-g+y|Lh~3NaWfq&VWLp0X7pZ!WeoV=Fzki=@7;WHN*)2{foDRxVGju_2MI@u)<!+^^WCq_OX^"
    ";-)09bgNb=Ln%(2E+NjUgS29=0Wk%#k+jgOyRUJr`>N0_h^=F&Nht6zkf%DS)-lnrI4YO29<psNGp!RbxG2ml!6k>Ja4Kst5+~xRy|Co1#;qi<FtGJ1J18)*"
    "QJ|D9<uD5)7P11J@h3_+R;i{g8L_!A<1U&cH#Kt|W}lR>)iKs2wXkP4AToBQSh8<22`%8IdaTm0VKn<PpDzR<zb-a1rY>SI$)%#NwyN<im#HH!;WQmAO)tZ("
    "FfY|Hw<vF=oT<XJF141kfT$O+kE_}yD=z=AdnM<w8lMfe&azdy-76<JL9y^9**tMFnk(Ee5-^%7U8y9z)h^;Nelfm42(zlSi#e9Ox-9E5F|<vv^DU(@J1{N5"
    "ODRCDNwA|ZcC_g<GAkWC1-5UK#wc^bZ8<lu@334k+%zj0UOTR-`LbQNv@j_oqa>!XJh3-04zw7j5HPbUL$=Q~)V35gO)#K3LbWzG5w~|XGAHsk+O;>exi&C1"
    "Cbp<EOShe}<1_*{95f>}+Nigv$+DFxL$fHi`midp6Svy3(6w|p2)KD5do_zQ-mFiy2(T700kRP}>9ia;y)%C{6F5+{J+)`Ev$T^np*CW%+pMBDPdI6~Cb(j>"
    "Z8#XU1~`bgSTbU_IyN$|L@(&Hz%HD%D>J({cC;qAr7{q=$2Mm-u&?2`fwiZ#T{k{4FEu=}ud%#1E;yDjIxw6sp*3u@jW~lOvbAxu(lZe>(=;-%sWNc4&M~UB"
    "?6uIeBDJ43(ywAQY&ik7%eZ?sUonEV^|+Zh#5FalQ?Zk)6R({i9Wi;dBChf-ktud57_uv{U9yZYDynR<C@n{~6Es;TG_6i3R5Rl+Vk8(fs4RB0!Xz51W2XK#"
    "imdUhhb=ZVucy&9^0PuWX0Ttc$tQ!dSFjYM!>V5|3oMGD2oWtER;&rKuAl6*h&1UhXR*B?r8I!A&@6eRWiEEF`K>W9S1>^&hOZJRk1ofr6t6h2-z<)>lQA!%"
    "Gc%Q>2Q<R2$u7F4oig>TX|udFf1lB&@v!+V6RRPqe>C%|W~|7oWU%xrq^jyDcB;=VQmmCSwX}&MgD{9M<*NHIyst?&G_8awAgwjApsB;K2sRQayRS4VnlKtS"
    "JfKIQ+oZy(%&AkRMkwPfL9I+MmZwyyy{@OLNUkrW#Vu(sE~$#F87JziODadI%PI+~2_{9XSD(VPfiCMVj3lHS9jPK3&#b>G*p|eoc&Ie1Q5f|xI}qloHnCr;"
    "1tsgUmnm;4FD!K?NhhhP5vI^GCMV1?5}leRZKWfq(ICjGxvWpDC8TpVYpsl@QlFlvcciE!5D~4aGBHgo03NugKcar5A*y~KJf3z0U?g*?4JQ*RJSZrn*(ib}"
    "1gv<gp{%nrz#&Det1!H*WS#S*WgTy&IwMo5EGW$*x~K{$LZx&mgDm$mc&95UsVM=hD5*st_7ej!;-%81Ss9n72`SgGs;M-kf~-NNwxG$asH)(m9<92ptf0@S"
    "@h=sml&PW=k)q(Ls;V=l{T)@S)u#n0O&oACDk7IJI;nOl)*#@cK&U(%HKSFcQy)LDhp3b$<E&ex)~NNZFR2(LJ1W+xmMh<*>8q%rM=bU!UL|!Zf~#|+<Ee|R"
    "qa^bj?kH6mhpfdk{G6<;vZI|TB&#H&!?fJ0-7pxeN+C+BL@59yX{lTxJEw}NjU>9PdL;F$Ua9P@5T%(bAsVrz8mOi%Eh-?ZDJ~tVnW~zr^QjW2eyOS_S*uzm"
    "wk$TNW2%**9j-pAeyyP;C!+AHAf1q)t{B3wP%5;fBq;KzmaHc+{T*DZN~&QqU7kaw7pP(vjI0U>uQar)RI~xFKds27KBRsiF|1FmDk)m6bgTWSJ0~zG!lJS$"
    "&?t<o@+6QcL?Iukzo+S^m!&bR?X2LW1}aghOErS2JR}M;5-B<!ov;wB(WFMHg)yTo%oz<cVkz92$~U2(hNL^JAgbOerJypdiYSkw9jz}aY9bS%6|_^V{j687"
    "(W+9Wd7y5l;wb>6jVnDNwI^LCU#x~F!zNZNvZN`q-Y5K{yr|c-{itN8$Fi@f)ul-pQIwY-y{1~J7Ab`!xid#6KAjLD_9a&|*QjHrji}G3$D)`h3L<f|QLI>}"
    "4=RhOk*dKltSRlO@+7emx~KmqrX67@p{`FZ<u4Jb8!kVo;V2j=*o0~+B&1fYo~v4|K$~8vpr+O^a;Q?OwWE}&<}$OWtF4G8oTxLb2C4|J;-3L56sUtLP&7!a"
    "{+$slQ79j$c`je62AMmpGc-&th$6wPu_VT%Q8fjo?5v%v%&0u3#jMk^^dy_7I;*Ft)1OMHw67<nIkUc}ttRpw=OfJ`qbN=#xS;)@e5jwTu9GIG3ZU#L7b9RG"
    "Ag6sGNUQ*{2rAgBU$Q|d86`6)_#`GE&?phDF(^}@{58uUEGY62D=-|R1Eb*@M5)-T!zTP8`lm6qsil;taH69n@2mr|bF>$#ohSyl+$;F7C#*{$VJI%Kq^=*W"
    "JF5b;H70H;8m)aLge7~c2%+I1<E(6}$EhMDogn`$4i;am52uW(JE@5zEGL<(F{wPRX{lJUXeM|jw60XI+^pcPO(lJ)ceFgI?W7j0zpTHqO|6Nsh#M@W8?vaX"
    "FeYjxF)1aWr>qICw52?)S*mBBb*kVg)U$xAn=cR;#H^&JR3gcx@~p|LzA*2kE3DF~_^I%!oFq>#2&e<K>ZtshL#IhG1g+8w46=l&AtA)8<E&Pw%&F6>3!WFO"
    "QZd)4K&y)<i7ZL9M=Nw7?k7H~+o&QXfhVM`;Ue}Suco~zrzxK)(y}b587Iy(VkD`uqpWW!!mTndM>T>dIkIK1R42`>`z3p*nyieiTPyUYGOQ7rM5#2f+OTXa"
    "O{x>1wkMaY%Bi9vCMg@KsHm~5%BS8kIVkujw=MV<H6~y*+^ou>BPEup@F5K*pD0_h=d8plE+9y(;WHSojI6jRjjS4{0x7yOwjs}{53cSUfhpUkhct?;f+Se0"
    "u&CrHqN6n*G9^o<TCv_I=_DQ~JtrwBS}FUepQqrl8>nWah^8N|@u{?_=P6Svv>mP*ASs`$1|XBD=Bbz=TcHLfBC1lMjxdg_@Gk$UrG&z)FRl3{Xq-AF&8&tZ"
    "z$gJ8-=wxIJ1Zxw@Tbe9yd{|{3#KU?`lz}rK(70$ax5z?nyMqKlBzbVxF=1ar>s4vqzzZBbg1(!x-bSI7p35;uc(%W>n3k1d?{+Dd#OXQOD3YHPbpTcNvRvA"
    "KCB<GxhZBSwI(#G`K&*ldL%)xzN>*SE39gz)iN-yil{d!<f~Dn9IVo+C!L8QG$Mnn>;XNhG_XG^;w|?kz^JsSA}T|wr>N_wq%|8SVJL&4o~q#~xT?S{J|T3d"
    "&LIk{9Tm=~?<eS|1Et!kJ)TjaysR!Lo2QzrM5I-w@i8qYIH-HABceXC#jISN7^=#t_@-H`fT*RgiK<Vh8>n(7ZYm715F7I&2&^nGi6mq!VVVsjv9D1hBCif7"
    "cr1Z0)~hd|-l-|3U!Y#CMXaBwd@0Q+)vSK5Agnhrz^ovtbtKHIZ>IDp<EmS#0U>{`<fh~z?xn}4+ooZkk|e~lQK+V@6&3`ocO-Esq%UwYTqryiD5z(wizcO}"
    "C#?~s=^ekPMyzu%>ZPEp{i{MFkDYWVb}{9sj4)`fZ>(yl5vpFK60GqfLaSAvNUUp`cBs23Tqx`>U#u>t@S$j|qp80yBpuT!o2mw^w;DmE>7`(#EGQ|fTdE<R"
    "YphD14;#ZIm#|-_MK7KxcPZZ~IG|>&?yEO3(4-h6xhP{Ekg3xy94`N*UMAeMf2tF%_9h3Ko2r-`0JAMAcr?>1Q7PW1jHPs{-<tv(V32~Xo2rH<dng?;3NmOk"
    "*QqWlrXK*MSEK_XfGC=%a43|f@hFh6PN5X6f~RM#H>u39oUBW!lq>C;yr`%sE;aQg11WQ{L@1mm3Yu`HAf}F`d!%!eBaz9jIVByb46OVeS0W;)ZnH|J*)TgL"
    "Zzqnb`==?UIwaz&BD659qO2;bv7BEC@R+%%f2+)@<f-u-(W)*qpe8&hGqbU(H7G8rG^&cK;U0&qlB|*@!ZlDQ1+7gd1gH+JO_^}4v#O(=NtimR$tVoCL978L"
    "A1UOdz^1k?%d7h)_NizXCzO~n=qQ*dYOyh}d#TQ)hctsLW2-E!JghGyWhZs4CLx!owIxZcDj`TOi!HdRl&Es32CI!Kq9@g?*eFP>RjZh;W~lz8L?zZKGbF01"
    "OsU`>W~!Db3n(_LZJscuU^LsV<tVALpQqlcVX(ojd8iMj)T?0`ji;v*^C%6X*s2kjfT^A$&#`r#JEcgi7^w}Z_7c6Ue3`EyUbe=pUaNGhO|9jkP^a#z{UGb4"
    "j3dFOB&HxQovWm(WH7ZVoT#F#CagxM$rwAT-mAK-Kq}&_W+ob`kgSI^K&ag(TON5S$)J3#LMLpo7^%Od5F3@NA1D&5O*99rswc-6@gQF>KCD3~+pRS)V5t!*"
    "POq>ozpU}Am8-a{RV8;Pg&}6G4y*30E2$l;EiD2uf~=q<4JKBpQlBm)ha&^5jHTeK-ll@E*Q+2V5HaMfJ|<kEL#*qmjHHyT1gQ8VCNOL*B&nM$u_&RVlP-v<"
    "K%<<j|Ez2&rW}hfEUJjCrIAOdK_y(Oxi2=PpDh`$b|ai9Tb>mu|EJrjy*8SvEvvhxD57ksXR9bERw$XNeykl6Q74KSo2mV)qczK@r>GhzR+<Ex2`Htgji~3W"
    "mMKUl7^5$o#j4FO?k~=$?WWeMPbJK&3@P<3HmjAUMyw;C@T`-qxDyhb#-o%nF0B44)S{;)0<nmy1+Hr)(W@3EtgJ4pWhm0D|D&C)Y^FFLtEi8ZEhr1HrLk!&"
    "prjQi9Id4(O{xDS0H$Ikpduiwq9_|KaikTj`i%FfI->+Bma8TZ*{@a{*sKbtt*~*iS*^IQ5Ui@DIIknBYn`qjbgV%pT_}4rN~pl0f~c}64Xu5o#4y;ExGScw"
    "BCV+^WT^fmf+~k6{Gi{g6DHXwwje>FW1wp<Zm6fRz^VtVuc~RO+@`ymvMyAr?k3!;1EiI#Xr+E5d7qY|HM62AY@tl8II<%zKQZws;-u3NkRY=l#H?2^#-wp5"
    "kSLL<u&k0Xx2lb)^&tl;@hGk=!mE|6bE#9I+@dh6?=cuDA`=IsKc{%Bp{)F-@+l&!Z7MRW1RzVbBdsnd`Xfy!=`7wRGbBr@>8rx1ZX@}mP^@e$q9cE+c(8n("
    "PpkW}Vx){AB&OP|ogarIDJcmom8_y5|0ujDcddG*_@J(<k*KF4H=_A3ucR=coS5jVTqbm<e=^)7mM{n{nya&`m?r-oz^ZAbk}mBj_^eVSoTyEp^&;CcB&@$B"
    "2&sdpq9{)=>nX{s)-a<U8LY=Cq^dTl-l$I{z$as)sVE7d8>@mGQ6>N`h%s!U?<PL1K&$5_UZ@!@AFLsy6eP(U(5fh>kgypdxtXLYU#d_vGN3G`hpV)!C$z98"
    "dzZwj3a3XN0Un!)v?-G&Bq<20LmND;Z6L|9PAqvW9jgi{4z8uDBdM__#;EA1?w}j13Md9H7^B=ICo9n!3L;{y03-{bGB2-|O{7z-^szW7GbSLV?<(D_vM|c2"
    "9HwHYBq)Nc)U56>#Edm0avcsLT`All%&_RFGcXJ;udA^lOsxK_ZzhDG);0K`SR6bfU#%~x2PxMp)~4#NS0M$cKPiP6_N;%aS}cAkQ>=5S0;%RGv#gP<H>F=B"
    "k19E=M5|VzgQ74finFbuuczY}Bdz?VI;M~b#Hp?*ZW0u$U!dMB{3I=^(xtB{rKK?|KCJ(!BCcqyH>Btth%t69Xsc}`1)XIb5U4`0ldO4}JE_4X5GDUA1SQZd"
    "jHTfwY#*N`Jt@X25Uqry2dmSq0;<|DR;$#h!jN07$f*RZ@2di!z$o~n8Kx7d<|u78_M71?8LS~G7b+F4IIK0Q<*Tx*6Qr~*o)oPmB&blJHYiuCfwBy#+bM;n"
    "k*u61G%ABA1t+r}45~e>3!wQZp{-Y{X&rc^?5Gzn*(Tc_5vtrV6dwVr-Y8701*>-;2^E^A`zTYV+ohtR$udT&!>hljm96urHYBwvNS84wo~TBdMJY|Ly{tbf"
    "jgcs(psbFqC9&tKXsJ*skE|>&rmUQ%;-1-_C$d>5Td`lJk0=@_&M8(D7OID=JFIf7o2gx>@t@zYN1M_v2`E;d0V?dMNT@F${3KtV#;QiFLaRxv{+dP~Truvb"
    "d#tf9f~;Gsoh`p46DZ}QprJG?&M5Dskth=+a56BdTA4|$W2_&mgq@8tPOSGNxg-Lu|ERO9I;nc4%PQ`x9j0)pTOFz>yQwoA@i3RB6RdV0ldNj1jV11Z1*o;O"
    "ilsX$gQzp4hbN${=O;5FUmxiq;USbL<|TQmRH=lfi=-N?Kd37s4js&?!=e!-+oY(fv8qn04JtV>daL!U?IX0Pcbto-C^TB6HmB&Z-mFBTn4xMX`LD^VYOfTm"
    ";HYJ(>#8rSBdU-nYaw*6fhkX{VSv1x<fT8RNin}MEUQo{W3IL(dnqg^ye5*X=&XpX60BOYP^O5ioTdA$TPas9KqVojFR#)lz$g-*m8yd+vXqakMIh{}W~~+<"
    "N+|9n->9^w$tNkO0;we=KpBgop{a1KP_4qOhA?@dBO__7)TA?~z$Nw}-K3TsxU3ALB&{MBmaN(=qa^*WYpma?r>q(*nIumpKPsK4l8y(aCaGJgBB<vdFDMbC"
    "Q!aZa{U{Zp3$pg3T_}GjeJIKzIVWSRyry`l0IY+k=_O08St;%%AhnRI2B>bcU?xDVTql{Usjd4eU9hny!>6ROucOT-fU3Hf2Po^Tf2hf;o+hcG&?iHyEHAGt"
    "MHfvfC9ZL*OQ^6WjUN;uEUmz+87XqK<|YHIv@9x`C#-7}UKrt~1F{(;-KqE-r?Jeg9I7?04J0C^m8j^g38@$$swS?ZPN_7o*rHygiyZK&Ypf@%I3^^j@32BB"
    "CaggoC@Slx!KtGqM=$E904EQsI~<cCvaJ0oF{+2QVyyj`9-b5}K_&qy46Mwk4jLn>Yb9f)-mKiLJfi(4A+RzgajPyUVy)4$Iid<ATByjSOst9<|0%tst*I@n"
    "Ppdbr`lS=Gg00IXRjh$B7_5mf;jDD3W28zdYZfb-(jUbxZ6bxMo+*E+5t&k_jUN}OT_|v?VHpFkIWB}KvZrmUh?(;npd<99B(0tyc&tUPi>ov(XseW{CMIMa"
    "45_s%#TTQbyDdqqgs4O*OP;f;YON+Rx2V%8X)oWdWhhaeHLQUsI;^}fizq@UcPO5!P^EdMrJErm6)<xr-l<lstf-DBaj99Tvn`&csH<0`TB#PCD4{c~d?eN_"
    "*do}a^`w;<z@+-48!aNLeW|yqsH<?Q#wn$&gsexbRxGU*k0@3thOZPekgznLXen2$lcyG}D<*!c5TnVQFs#KW*`-9JgR&r|>mIu#F)FjMpR8-C*|1Tybe?4)"
    "FDvV`JRk<G#H-dHK&q0i-6STgPoY<;Zzkk19<Wa`(<si2+^xkWNhxrw7aYqXKC1VwcPW0bM4*SP8K^(5kE*|;UaG;RX|sT($EejPoE~woD5)#6PA4-ZC9D{z"
    "6s$R-BO_a^2&KiTH>edRC84*d+a7A7n6Ou+cBoV*PAGLA&aCFF`X{HUIx9=6(5oURZK?hyqpUP9oUCiMho5{LJggip^^*6Pp|pY`eJYtLb*w8U%_q_pj;!+@"
    "!>HRLf1;tPQ8A>j<E;**rlyG==%sP2_^PX}y(yC@wj`LPKCFN+&>}G-w;?dDsvsvSsGfDAi>%qF%PtA3R5diTgeX(0F|A>ud#w1c`5(8f{Hcr_q$HNDT%m=o"
    ";idH_Q7~{Qk*VCMi>e*0-JOZ97OeCuXr+fI(XGO)=qPNjts`ouf1wQ{6RhE@gDrrlr5q!w?;Ovek*K1rPATjtpQM75daIPKt*v^j?j(yP1+3yI5v5J5GblVK"
    "Dk;_}MXR?cKPd|w&9F@=1flyJ#U!Vw45p(mJ)C7OUaKA=3@9TVHKXaQ7%Y<=MV_Oq8Y-@<(yZpGuPKtM46h2THzKSf5G_TkJ+0*?ccm+;jv!m8k*KOBEvB3!"
    "O{pQR6s8iXlQ1)>5v{E=Z7M{t8!EY~L#qQZuP~M;s4ST;F{eo%ai<9>KqTO(=%_*)cqGZJ%d2p$Z!F|3uqZ~W*(tiHA*e4V<*8pOV<@Pv!6>ydF{93_!YmQ2"
    "e5C&{L8`&3*Csiv-mJu?G&Xp$`J$FAC9D-G^r@a3IjFiJ-<>O_uBq57b{TRgMjW-8qa?>6889TPlCTG@jHqFpWGFeQJgYOUF}4kg@T_MjZKC3-R;!7rh^$bd"
    "609?%tEn`lF{*>9pr{2Y*d)~{W~{@Xdys^y<Cq90SS;Tr1g2N0V;DXuPp!YGO0D0i@Tfy5uqJUNl%O-Hj;v`Ee4I)#K{DQ`*Qq-y9;!*ME~pNi$E@cl88oh>"
    "oG_3pS|h-r#w2yA#vyB@Wvb#JUaZ@uS*R_rmMT9g>!<@F9x;9<(W=<1WUPuL;i$r`#H_#w<te79@+tnVA*>89b}At#VW|47`l<e;gD++-?y6BT=_!C9!!JOv"
    "gDKXcgR91%7bX`mQ>>XM)2siewWY_ZLaHyR6E2t?+pJM20jl__Mk>LY_aRFuc%_^wh^zxA#3PHFjHLCf<0-MKAFOUH(I&jC=`z!*rzFRy3n#p*<E6NvsVOs}"
    "7%f^82BSrqQmdmhL^Wz5ouUe?h@(!clcSL_+^kg|04Xh`Nud+9129~zF03%I5v&@t<SCb|>ZPKxleDQO+^}u50jB({pdoRq4kw$W9IUIV38V|AA1HS-{VjpB"
    "POK0ohOuZU!z8^au_!VRB`L<J@2nP)n4z_-C9%q`Qzr^CfgN)kSgf_I{HiG)2elkEcBZ;3@}DIsh$>GczpN}Izarn6G@&jp*(V~U`lnT)r>7jKBDuOLfUyv$"
    "ha=!8@gT6J$*eRX7cWGkU8rRyrK0VdF|2;96R4iF$g3HwQUU8O<gB?TL7FKZ(J2BaBq_D02qf{S|D>d>pS7Z>-y)c*ez60xP_!Q>q9F1kyrXlb!mQ=8V;~_Y"
    "D69u4tf*|XhpsxD>7yGiKPmqy-6>M4?69yeYO~Iyg0Mj?ilKp=&#S(twkkib>m<mm#jM?`iKi*1@FZO^-lO87^RRoTYN>*aK_uZMFeIL=u`Ez2yrZWnjj3v^"
    "vM8vpj;o&@T`&}^6{p9mDzGRt->X5WtENRK+Olq_0<EVhDI9npohXquJ|PP!2COxuUa2dU?=VRw?y;~dy&%9QqNh5Z?;=Aex-k1CNU6rF7aI7ZC8~rcl&6O)"
    "^`_4%)hE6&&!qyT3@<GqXCyJKJQ`Q07N*`H9~ep^E3!YWOQ+c-EUyhErJd)gI;$?JGpVnvHW@1^(WOAEt*9m`qpEAHNj1QXd8(E&!K&aXXsLfC%dX+GG98vA"
    "w5nq>MXOMzRjl8t=c)Uw7Nn;n5vSQH;Hg5OsVpBP7ON4c?yxE-J}6eG3@PfWx*UM6>mc&6v8;KTv@Omft03#FeIuD9<S$Ml38o4m{w)n0+n~-g9v@I2qOE4I"
    "0jx8m$*I?+xT?S~il|wo%Os|mC?}yPZK$WKL#=Wfqof_E{wKMlbF9oK2rf6Q5v_}-0IMq;izhcQ1FY#JF)BZ$s-)YpBq`jb&nthdhpbhkNvZNBwW*XT{jATa"
    "dN8FTqMWC!jIv82ZzK>PCnrm*9HZDFDk_2u<)t+r7^~=|j;f(B3@#BRwJ1@v1*u9XG#dveqp#bjHYjMTYp-*#Y$cZ_@EI_sfFQD{8>%I&eWT5++^N#7HZ`g&"
    "x~jgU8z+^fAFI$PS1AY}s35<r-6e*zhpB+76|1AFXrzWIJ1QKav#@rk7AF!KFew|egREdJtd&cnC9d48bgVilL?*bV^&A1XOQsJd%c5+etEphD{IFaji7ogd"
    "XRNHKxTr=Xp{CEODK88o#jD9B#i2B-YN>uKP8Sib4W`2=il_gp-K)l@^((%jSF5wBgQ#((gQhpB>Z{kFQ>Wgf5~)=wm!|rwjV&ypI3<m%Bd)k1^&z*e9x8gJ"
    "MJaizkSKwq#WYEy4Xl4G#VL_6&L+XAIj_zz+^<5cO|TX&{F_#*tE*C{!76Afm8;dP1u3qqX{>uOd8vRZA}4?;+Mz9~{ir3ZNUAd_J*SAS3$0J88m!W#EGUz$"
    "m8_McXR3ZDa3pFW3Z`i#c?eZ37^q66Sgfh3k~OBSU8{ntMx;ui*QdNP2$#>O#;hHwDyV3tceLrNZY(+?r>k_Vrzz;HOsp)dCN&VNohNZAK&m6EW2<W&J}3Do"
    "9Vo)9ji$ma#Hb;tsiFfao~%Er4y@x9jHBu)sVRM<3okLKvLr_+yd(oL)3NTXa4Aoz#HGt8UaasZb0pE6_oZa2$Ei=Q-m*lep{PbOy{RfLgRIk{{;hVj!mN89"
    "y0T;~KAzF6mn2Z3yrKmqJSSVNI1eDK3MK!oUn<5eX(<@2g{?XvhNnQJe<xlcWvINQ7bM4@=byJ7KQD)=D5cvm2o%2^P%dVw2qc`SH?d?e#GPp~<0}8EVK8#7"
    "`yDu~yQ>wfh^!$o!W@*QJSPn&I;>KyDXwWMAtT)@L7+0KAS$1y2`P7|)iw7hpQ~`5G_AiV6evNbxU79B6emES$EgG`c%;3lgsn>`xS$*%Ri@3VXRGfeL#w+P"
    "A}!Obc_|E^mM@|#Xsu?d$ta-`&7>Nw)1pi(4W!JdDyoO3Fr1XK3@gZ|Whulke5lMSDkAcv^sW&!T(IpWGO%<rIHpafB&fWmg{YjWx)__FZmYp0>m=i^vnri4"
    "k*iE15Uv>=f+pRp1SkTf6{-2IV<;}F;--42qo`RMBqpt}%BXLsXsQmV9<AD+1TSPJ#;Z}PW2BU*ZlP7LIHc1heylGgjjK>KDIztf2OWE+oU1LXC^223o-;M8"
    "jgM<47NBUSimH;V9XG41*dkA>1+4U`Q7XKoI;{w%zN~_&MIj2RUMh&Dj5H>!6soN!Q6^uhWh84UXsWd+X(vmhRH!qo0wjMiXsPC^MXXmMSFBU5JtT}Vrl`mz"
    "{3r{mlBHU<FEwNvBceYt<s~w)Q6l}Tb*bi{XtM$tLbC=k$sZA_oT&n=)vI)_UaYC1)+4B_(yF{H>oB;oG_5A8VX%R$yd>cy+LiRI0<BN13akJyTp!sej;j@|"
    "<Ep|it*aNJVyktgEv8>2cD9<a$Ecz-?jR^4zA>z#2c~?iZ>Vo3e5Exw@2F;_{ijVEQmmvD=d>%O0Wx-}o2XnQcdK@+eypUS$}iKa&?jmov#Zad5(HATovO31"
    "xhZWZ>Z~=c+9<`K1uZzN$*SF}wyOCR6e&6*DWjAooU5xO{HR%=v$7a4>90Ge9IKNeFev=1prs72WTX!y#VP+OyQmedZK@3^yC_C6R40_NQ=<i_@2S@)RWTqR"
    "HZTLIEv-MOfTsbiOrZ-WGog<tcA{z}C9O=aO`<NXHW{ra>@5eW!ljCuE3G!E;i!nDaj2m(5-9|yg0Tmv#H`^Y;URUb3nuU>B&Rbeq%U2#daMU4C#UqQ+OCtL"
    "S*Rkb1+4n3O(cmh`>eU5;H+>UL8kYlUoGq?YN?Z`BPIl@LY%>@KB@a8_^_X=t)#r8kRn1Tj;Qmd%B$6+NUS-j!y;L$z$Ln;^0HB?2&+~kfT?d7hbfdO52acv"
    "xE<)H=d5O_A{<kxg)H?c>89``fgWG1Nv2jKE3E0I{v@WUNTMpR@GP68#Hs%>0Hh8o`mAUrX07TW8n9I-N3!uVSSTo|ZYUnCk*VLTQ>J;U3ahj!-kF^*q%I;c"
    "i>w5xo3l=*UL(*aDyOci(5gzWZYD3PP#Ekev@jy7uc6>D%_lOdPb(RpTo|gT)2xXwrKOuNfUM&wE;A&qS0-jDl&D9gIVPwy)~E?30<3!{4Jm}I*0N@$sxZ=>"
    "r7B{UGO0GIFej}f{WNB*iX$(m^C!9}nyC%4O01PE;~};vEFsJ$I3f9@KQw?UM5s@!Afnu;{w2z)(5wTg{w+GFuOnY5r>$Nxt+9kA#w9<hrjeSY#;i0h5Gr1x"
    "k0>K1`zS#*wlV0eQz@#gGo(qf|E0X6H>jU5GOS{$)F(!)94IL%JFEGu3agf-YoRi%TC8v>IipRj7PFfzlBg^e+B2{xgsh{fHLb@fsH|?R7o$lfX{$me)hb`D"
    "s1eh$*(v-f$tz#1y(YONZYhu~l$!Cd4y+fbE-*=@M40@kzanm|o2>M)3ag7CtF1nqe5t0a8Z)u1;WJn-dMP}mRjd4|)*&dZLo&Cl?5m3@Y^=B>Y^w`4mMGP*"
    "#G>;gf1?5{i=~;SlO-vt3ni2!rYAe9r>i(9k0v6h3NcKfW~=m^y)!$k88aHJ+N5fwh^mFFOQJU=fvQuiq^toXR3r(mx-1l}cB_%ND<mtd53Iu}7Nsb*7^=S("
    "da-gWup<GeO{_nyr>vH*y%W_aua#mc11IXRlP~NtFChUZ&nI4_5~Y?XNv2h&L98_^$sHB7t*Ry{iLSq>sHll4^r9##_OoOteI_8O4k(kfVXAzlhNw5JJFv#2"
    "^QW~K6sD=GVH&Tsc&*;7s;n#{v#fk1fUy83Nw9~NpR5Tc+olMm$08gcU^Eb{L9F$iVIm%x(VDp~T&SU-b((>z@gH@vV<~y7+pAHk6e?dMP^PD(gBo!r8Lf+?"
    "hN;RRnyjd)K`c42?kxeVeW3iIQ6z<(Fsd;wi6`Q$uB>z$8>a%OL@n4DC8-Fdo~mXoX`^qf_OEv?ktm8JDKi!zUZq>DMj*8**dy<&+#}5-oT{mxs+`}l`YUj!"
    "vmKMA*DAQIq$u62q$ud9-6-*;jhbmKO{x2#4jJgI!>DzzJ)^3t87wfOnw=dZp)V7(GbHLOu&0%*mn>VZ6s-g&YbiV@FCZndNvr57mM8R}@g|uhIIjqxh$oz`"
    "O(WW=^`*<IXeeK*Rx!aSWhb2|c&fUrwxUO(!>qJ4v?k>#^$};Y+NcAqR34bDrmS)$K&L{Skg1g<^r;abJud^TK_g(ST_#K~F)WIuv#eViJ)*=Y39MSN*C|k_"
    "F(n`+5U1rYdN6z_j;xTg1|;h&F{1ygv#%<#3@!VqUNLYm3ay!|%ODvgN~NN(Rjfy?^r*nB2d5XVfHS8y(VzaM|1&I@yr*X=5~VGzaij2}M5ZjTGODAeC$AYB"
    "xvTrIT%=5?R<m*`^dQ!#JThUm0IXD?kSGVJvnwR9#U4ecAFXRB5vo(Q0IWK!QmE3R`jnrm7%^9@uq~z_46D7OAsJ>UW2fn<jw3FnkR&>$c&IU^=cHsW7p$13"
    "r>LNyaV52{V<p5WQ!)$}?x;>EIITq@iKHQ=OeqAY1u`HcJfTddYAD2?I5Q!mkEOJr&Y~zBUZMRo)Fhm$d#7(G-KjaRl(90a^eGB3c_r|&K&qOov8oZS2r!AN"
    "z#hP}rKnV<wWsPSHza(k%NTpD2dZ$GdnI!--K^Ilxgo<T6RKexgQ^Q8VyvL7LMY#?ai9V*j+eh3S}Gr>FQqj!E+$wdEU+Y`Y9}(C_^@~+?<0jR&xr>rvnL0w"
    "DJin6CaDW3W~u2iY_0sMjwTo?s30<|Os<=qGcJ3rYAPWd>7)>syd@T_kupD@-JlLBI;FRygQ_2@>LfF@gs3PfU!a05+N!Cl!l3b}`Y6vI%&37JldD*(J|>eW"
    "2B3+iLn=L~->sggxGh?#L?_an7bplPhZ<Hbpelc)gd#N`2C4R}1twA<4<S${{+2Z?W+`H;C$2p%sIuX#(y*U0i>w(VVI>wO+a=~K{w9l*^s8hbFec$IEv}a`"
    ")2bsX1+uu93#yMEZ7DdZj3ufd<{lIy$E+bI>>m-PKq^kMqokOuu`g7tg(zXH=BXbk5FsD3dMezj@2IM%OswOokS7zOpsIH>)2INK&XwA#jVO++k*_%@95MN&"
    "C#*h|P!K7rldQR@bv7z0o~!em-Jt2H$0>lSC8E40*s8Uo2Bo$w<f5)5PcacHe<nmKT_jbk1gSG8B@lHf9V_yz5h4MtDy#}I<FHqvu&MzWwxrV{)vMAg=c!UD"
    "(J5ad5vHCkwJaDYj;ORM#;O=8Gplc#2qDlkD>R)baG}JiVyau8L#W{v(X0=tU!_v3Bdgb?S0g#CN15!h&8S`_C9Vf46)3{1v8JydG#>h_hb7al`m0x+vM|u7"
    "c`21HnjBxHDJ`d*OdviQ2PHEsd#P6@x+tow#IV1w%Bwq|Nhl?w|Ez?wG^K7R5-6ss7OR3L{woqDH?Cu(MWN!RJf%aZ9IT_M;I2Qam#Jx~L!)!6{i-S@dZ10Q"
    "Q6`+AM6C?4o2phQY%KbzE2g8D*csp@e5{BiKqt#6j}bYlFDJXKkFHHFek}APY^gCHsjC#Kd#X*eQ<+Vifu{+qqbR^FHZf-?m7mPAA1I+P94Fc)rLi%$#jUlZ"
    "_A~}D3MhfCx~T)HZ>VpmeJLxW5T?Sc#U{S7wJ~Wa)Tj`myrAK%*`M60iX`)<Ypi~&%&W<<AEsZR0<jsc503`2{-wCA`5S<${i_VDBBY}(1|vTyPn#L7JFr`)"
    ">ZU;_2&<qU?kIbv<0B5FIiba>1+6%!2D1RIYBX4_P$cyx$E+Hy$R&KLi!c<Z<0#oFb*-SQU#Yey8lg}!t0C&3dm%s^lqqMeQ>_%K{U|Fb%cvTp{-kFi;;Y9b"
    "-Ku-2IHd&?v#r*wgR3_nE+D}sx2yD_CzXaS8zTFuKdQZ?2%b5w{42;L6r^yeh^Z2x2`6%_tgQU8mZX`W^Qj=Mwx*4uMXc)}?kS_M{3?N`*Q3`b<E$&J=&6jX"
    "I<57hfG(DufDoRg`==iyO{wswq9stTE30%V9ikeT_n_|?52>K37_+IXJtnxSoUu_ea3%pLN2mm=k0Ac6gsgxjmaKQDW~@>y{2_g)daSh?GA8~ed89+Ce;*R6"
    "f~noAhn`Lyn5#V~Gcxt7)+r#Xk)bvyE-LRUFs+%emn0r5iX1nhjHv~wDyLAZYNnTx`KTGF=A)1)tto?|#Iv%eUZ}1pO|GS^W-9EfyQOBQK%{dS)~ppClB;f|"
    "*eNijBCI>Ez_t~v;Hxz;Hmc#V$SF3g<E?fujw-3E$&<jX(kTcgXR5EMtffS%ydlP^cqgo#hag@q8?IWZ)~e5{k}V~w<*C0Vf2+kQ3Lf;W9jIt5M<+z8Ij<J1"
    "{3(;LohKBkz^`ziKoC`_Wh{}f@2MRn3!uX$9xUIg$EfqFudECl!XHO2qNz=+pC@4`;;0cQGOKwi#3VtlGNfCkS{+!cEFCVU1TZuxZLA8SvaR%_f1&4?L>p8q"
    "pCu}&uAXb0m#pq5FSyAi%%q7DucnBo*eH%7>!I~2F*5_HU#wy&#4LQX1SqnoASQLGbgG0PZ>&nRima)r%&8$MN~nt|fT{Z>POGCZVXLz;TOC8G->~Pcq^?S="
    "_@f>rkgAHQ+^V!89w-T?h$^QiKCFT!kt8dr*0HiPSD@7=mas^v5F~mitQb<O?U)lIJSAYKk|12BJ~B+H$di3AJ0p&y&#i|b;U?~=M5(PXWTB(3<fz~$f~HNU"
    "I4L2lGbD8=1*yU%xSSR!K&=F=iL9%uSTmz2zaz9Lp{hizG%1uOdmhCdyDyWhs31Hd#wbUr;GhpIlcYJY0i)L;siG;ST_-B6EG-4B3?BTdc&4(aCl#NhE*cW2"
    "KB@Vt%B=gPf~&<R0jdKeN+ZCb2CZAI6|9^tbDL?apQ>veP^=2D>MsVR1R@YIpro-aWG8hcpRQT00;vQkBd%;PNUGEwO_8vaN37$lG$kgSF)3`OWhId<8ZPE6"
    "_6GSQ>aFpr;iMTVmY?Puj;vj$=$^5t(I`5g>!;r$52aP2FCQ7GmM%-GB^nVZ2CWP$Nh#hlv#d6lZZTx8(x|nmYARkOK&>`3)0mAWDxX)WAS!;WYp@BRZ6~6m"
    "Zm7#7TC8RvK_(`scP(D4SF0DJ)F`T|<0OQ!q8OerW~))B+$BD*zniWofhqePRG@LDM<MYlM<m@NMkL21jV&6jc^TFwX`+8FPOv#6F_c-V&#kDex2(%4J}KX;"
    "yeNn#A1Yw3!L!Y)DJW30gRR`Hny6AFb*$j2ps+nBiz3~xf2^w~l&71lAu4OG$Ew+#+9}nnr>SZ%6sOoO%Bk-tY^43B<td07q8WCgo+$&T^Pn-YgCzE(O|R6e"
    "7ppTZi=<qtzph-UjEW#AmamhoRVR$GFd)IHDX<c!jHctMF02Bp%p<BYLZz&v`lEZS&8SkWC$vAOl`dW=)v0u;%%~EoaVV=Ld$B{NUZ<+4Sgm)daiRUF<|rAg"
    "Myxihs-qY!_bDT%=&*Sv#U5}Q@Tvr=sH!a*<0v(&&ZHeCQ>BKe4zJ)W<{+!3xS$%VO|0&!K`EcA@Fr*{Ris)e44kGZ4KaPK%c5N}Hl1TJtso4h&$HLB3MB9)"
    "-7lmw7#(ycSSR40KqO%fKq#}U<gB?UD4E|bAS@9yE++@8hOelsb0jIJI;FO(VknuWLnJ}0fv0w>t{$MLJ}R)O?i2AOuP!X9rlKSz<1D`}_@qIkz#_&eB(EQ="
    "5h=TrPpSQ^Q=|+uHz53}DI}kzSRhR&)G2N$LoocS&??6zi>iU7%^Di4h%S?wo~44MyByRh=A(+Qd?iFI$*4Lg`kCA>tfh#l6*mScb|t>3%b~cepQLM}H>|HA"
    "!JyZm9V$gBRk0;DF)lKyv#c&8p{%~F@+qG&dLyW*<Ef^obf^rjX)GM7A1bV<)u-#ExhYsFcBxdUOR-%hpDzV2OC49DL#kw`E33M$|EMOa949WVgsib9cq#QS"
    "zN$wWx2=|}kgPncnJBiWx*r*@&8i-;dZmjV03#))kE{(W{2XbiGp;x&4kop#OsSeO=p}HfX{X4k?Izl+kE+b7Td4}GrKNT<#+d7<4y~Z2W~5rIc&qB4o+M+d"
    "2Pnp*&8Cg0s-$M99Vo6RW2|Z^&Lr)qdm;y=j;9W=K&eu!$((SgBq(Vq-Ysb(E+|JM?I`Ub!>5?3?kH}oi6!x&7pFh1RIeT?lqa^M1dwj5eWq*}Vjx2-=q1dl"
    "Ng#ojwIhxiEUyMA%A}(&uoBX)>#Wip*sVP?kTByY;;afU8zW$?3MI@Zl^ZRpr>X)S`6w5xO(<h5kQ|FG&Z1|KBd+2nk|_P5)T~9IPpj0Y0iZD}i6n5K`-g9<"
    "K&bdHfu!fGysp9!KPa{*a;4NH&?FBiVJYRTC?^-IDyDOaWF<$ea;oPtJfMvz1f<=hL##ink}2yaeknkwaHD&uJ*f<>YOFY`O|$^0kfg_?C9LVHZXnmM7Oi6|"
    "7pbnPtRc89ftIPHq$#hgXetjJg&eP}<)IZR$f@0^_AHtaY^+QuKd@~!;xA;N=b&FCo2<$tl_Yg5|0lqt4ywH<d#rUJN-JwAG$u_h0Hv~(o2z*#53f`(@1;y9"
    "9x;v#vnT|uX(*kclP9dG9;`Vb3amRR(xSjG;HA7I`6wc&ma5+-5UdB8Qmp5wry=L9&!&<ei>!&NkDFJY0voKHe5igTI4OCj+$nx3B`^afz9Gr3^`KTHWUQU6"
    "Bc&v(3?bX9m!$hK$gFlHMyQ3PQKxYx7p(rQo-eefSgjE${wYqZ*r_P1E3ufRd8kIK8=(}f_Ny<iW2VI|gP3Wma;kMN-6&Ec)GU`McB*)(WvVYKT&f-&Hl-M<"
    "g{f_;VVpXveXLF}YMCP-z#kkS+p6uT&?MumhOD=pN}>~t+^10+pR{-;K_T5JFsePQOdWlsF0W~*tSeP0V6bqj0VRPZD5%<`6($R?gp$vs2_>wk;3oAgoUKr+"
    "swN<%n5d(uYpK(yl&m7GMkTPLAD}*|(-}vke=EqWKbdD9s-|}*z$TuktE{-D1unU#5UA>#e4@80SThl@?H|V}Bds;8ks!@2+p5W{jIEffApsJskfngD_OBAE"
    ")TI)ukE@`occ&An)+U%C!6-VcE2~>4&50Qq%c{Sn*sKRESR+@nU=<!HW3r5@GpxF*sj9&w7$R7x&mhRB`7np19IVojYAi}APp^BaZYXf8$0buJJ|wTNyR1<t"
    "Ev#@RPn^c1|FKo9RVv)6mZ<ooHm6>zA*%APn=rtoQZRO?_^gtt->NLD4i&zxeJZA{sv=q>vx}ZEw5Z;#n<<2Z=P*vFSEHOGl&DcDaUra$5GSpzj;xBD=PR$A"
    "3#d^np{hiu8n6DSH6!k-&oFE!Y^~w3ho;l1ST%L7->grp%&haP5S*bc2CaP^K&QJX+N8~^(=2bGey8oPTqlPnGpng6Pa_$v{;ohIE~;3qdaTbW0IBGtZK2?&"
    "4XiXN5Uuqh6B`bw&#9y;dKEP!0i`G@&nVxlaVQX~Nhjnc2COiseyTSz6seP|{Ht{)Bdm+9<EaU(ekqTbyQjMuF(}@!<E^+OS0dZ5xu@%`bEZwCb*MP7M5y|k"
    "lB&(DlcYH)Nh2PhwWwC9rl+T?0VRJW1*$%(HZL5kWD@<Se6W$IQLHzss+RyEi>k(|uBZd6t|N`4T&kd~k*qVVys2xVX|0E(SSVvCO{;sewH$yjz$vDwI<<_b"
    "0H=$lLaa=r2(79uud3^;#Hr$`*C>Fi1SG<xZm;hu4Xf5EP^50G#H!z<87)34U##OMQL3dT<S8&H?xn#fdnPrc#i<@DEhXEkKB}%Ig{YIOE~E#kpdZnlEGA;4"
    "7P5(-)gb;PDlL4h%d9A>Br3KkccCaJg{&ASo~axtgDC5ygDHunj4<9JC99_?Y$%zkf~uz(R<1Fm^e&RD=_nl}!zddi4y~~!9H`l?`yALPxu}Vzh$N|^CbVOv"
    "=&KAWX0WarKcy#^N~z7PXry|lMkYTlSE$P#b1Y}57oF`f$E-P>VlLo>l&V`PSg*OU$fPqVt|TL<D6d(qZ6&rLh$*rtb*%j|#3d3To+1XMl&0mYj45!WzAqo9"
    "_^fKIL>yQg)Tbe>XS9<jqo8%IyQ-BaCmkZO#iyk$&a2C*87UXBLL(KeJ~S??tgHSY@F*@SbD$(6_b5FkuCUUjTO@m@C$88o87QHnj;!6Pl&mJ7*rU?24WP-Z"
    "pq;9qvZ6sRNv)MAAt#=z$*ljYHKUmyH?WkQA+46EEicTdza|{5WhU8`XRD2`&?49-7pm%~1}2p((4Xn62dRmyS*+NoTdFjoWvCUcV63sI+$2b?0wJWV&a11e"
    "kfyyW7n+i#ZKo`$!mOelJf=skud2?5(W|(sS}TpCxFz2wKCMQl#j6OEU#BgpSFWq4I;@i^+N}kuh$yBiFdd#F9V&;aUZZcJUMdZ&zbTfhl&r0$mLB{p2&mQ^"
    "1*C8!k|nw&z9=uI+NQOrR4U=BRIF(ux}~0>lBifHged;36{hK|tRMTR#2b5{>8KYbt*z0kPpOir?Wi{-2c|`=v#j~BCn}?>&8bnY;TD`QX{el}kE{2jh_K(J"
    "&ZH?VXda~<4JZh#qbhK$X((kNwWD((t*S7tI4uq;h^W@3$f^w^C#ZC*R;uZgsj4oiil@OYY$DI4$g;GfFRNUzcdGZMil}L+2_z`3Ijrj?`>baxfU8p^$+4=f"
    "Vj}yjhOCCH^d|WssjYIX0H-9Tha9>kSg*<+<1VqKDk(>-*BOVHEu+bt@~;Oa<0z6CZl;2)j465{%_&MSF(yDLimQn-d#RqQZ6-k{<)C=1ldMrGRIC^x5GgDw"
    "_OHsA+a=5>!>tym?kQuWMV)0PN+k)Zt0a&xcpAy9X($va?-?a7t*r$pI;>u_JSh;dCMxrz2&iHv46-?-IWShHWUA(@gr&!+SQ1mOEGh=9QK<5#Xrj0;ZI%=-"
    "A*_?BPcV0)c%+N0h^bSm8>^zF9j#8HE1}&e2CexXd8&u4E37xH(x?Tja-qwsf-DcLO{}Z2{Hw>P2d1*Cv#j&1L!zuHw54pXvZhg_P9@nWXeSydzNmbx?Icz$"
    "Z6Z`Ajwwwgd8<$+C$ab@Js`3s!6+Z8ai+AWJslCKgQ#;DcBtDh_MIE6*stmpE~T-e6(#7T_Ny7K51z-S3Nk$>*eIl|d@A;?y%Qd)C@03O!L6YlF_+D>@tq~7"
    "G9^8v=Bafv+pN&1JFK*<B^ZJ(nI^QITCU@;nx~&C7&dS!u&i9HVXNh)@EHTFCnvJ2V<T-Kv8qg~n<||sNvV=3)1@OEY^M#Z*Q}tNW+>L6g{$hWxSZmkOsck|"
    "RjDwthNA`~Z!m8ub11(ivobfahO5)DGb){)T(5boAgoL$hO9`cYpH)MWvBkDF0D$c@21KnLoV*8@E9JbCMspB1RmlfF(zNE;j-zh1+B}h%AnDoU?s*bEFZ%w"
    "DIP7WK_$?eZ>+ha$SvNdK&c(3)2d0R!m8RQ86LEz!YGWVbf8_VQ7pnS?<~(K&Z*k09I2+PWU5Orbtz@6h$Va}K`NFof-vA4PbzS$L8@6auNoJq*{`xKl`lyt"
    "DW@4RWGU<=?4Y})MXK1US*K5!^{eTq7pyIyL8Bup>a4D)wxrLgcNJAC;G#MpGOU5E^%&T%uc%e0wlH3+i>zcM7OaA!G%H-Gq#)0%FrNi2MW_O%q9{e4WU?cy"
    "DXo8`BBdCuub@1s=^zZOD<z+$`68l@U^M)!$}Kmh3#u}whO7y#)SSep+%c9UR3yx!-ll>nrmVRyQXn=lA|dmk2q+)4N~wY<?lqPi{E;sqbgcO*XR6+)^dvr{"
    "<DkP8-XU8hJF&(w3NdJ@^{6hZKBQwPe5rdc&!wBA>LX{Xn5T^~wXE%|j|~T|<em&HR3i14a<GB0j4<FFzb^TyCaHTUX(!OC{;LhF44@3H8!6JN2OrTa;;`ea"
    "52{qB8!EM_#Hf#`5*ZGmh#YIJZmY|wkD&sn|1iZS2PG^r-K_B>QY||v`X?44YpvF=IIEqi93)RA?we(;C@6U$svlz}NvA@m&n5(|-l|t8vLyPaVKmREEGadr"
    "c_CP-`W<(rNGUC+uCVf|9H{@QoUPxWNg_Ki;H-tI79v)qRV4DSjid&rlcp4`0jvU~9GZWq9j$k)KA@E$1G5t;XDYuaKq$mAurk`91*r5U<((O=Ql2dy*&Spl"
    "t*Bb9Gp9l`VUrrDOd<v?CL&rPHmQQE=&Z@A?kf2y!7vV?SsMKxx}bQh*rX?}UaU2!YN&y$o2;*}ZmqU1HLYbSEiJ+$FQDlhX{kpgaikKjcBx~fLMF_mu^FKx"
    "2%=l0;Uk}*uqTwInXEV^{xLbDRI6{WbR~nRQZ7@YjH09`tfz~pgPmlsbtoyVJtX8O9h>!}#xA@f7p|cup`{NcDUKqa=&RGL`L3BHPOO|K1RK5~yePmReXA?6"
    "IGyq*>#8WFfvCWw+b7u_@f;wm+N@5V%bo<Pq$Q@KJ2A+qIH`jqH=DT)UM-WQv#iCXz@(rjxT*0Y5~!`Lo2)FN5Tyn(kF5l(W~m)5#v~*u1*jFMO|TWJDX_e$"
    "88m~Zrl=|)-<`}UrzIb(Kdae}+a*7(x*or=c(j$O+9`CbOt7se0i+$M9HSf|gQdBzcbESxGbvT2xG#FFK&)RZStR+WXfL^^)2OqkC#*Rw1*tBu#i~203!)9K"
    "Tcvv^>8g{gjjR`<45@-2?5UEe>LpR2S1LKE*rSv!TBdZPL8fw~i=x^j*sRPNZ>cFILMQ<#o2i>8Z=bibps3g<za923D<;&bVlM2ZjjH{kL?nSEqou4UQ>l-r"
    "4y|b+)ufyy@t^}R->pKXXC_K0K^zgKTc5Qot|!!~$Ep>jXDR_M!ZR+ZJgmYn@u4v&LMB%vCb57mn<x*P;4qP=E2*TTQXvej$0$s#R;i{9cc{;(N37SUv8%(R"
    "D4%Yq<gOd4wy25{sVIM@uapX<nwk}^rl+2%O)hh+uq6aB<)ziBvZL>)5Um2OGqgu8?xg6c?I>xaE~$aA6DEJGn<ap#X{RD4x2o47F(LRQ{h<pa4=psTx*>ci"
    "qACBYTp^yN3my|BRJ4qx0j)<Q+^3tU7N$C%RveV1lc_x+Sfh6;im8ev^(}L#^r^(EJE;REP@%7;60LO{^A?n>!WTxO1F@$qoGP!V!l?_a*sT_-2CWt(uAfsV"
    "(5l|3MI>&b0k%-5e;QsbmaP0IMk%Zqu^G{=K%qvgGOUED03359$Ru^BucW`KHYgJxOr{X3Ii-QI`LNL`zA0EKMXfL;rmQur2qs>YDy$Kt#-1vf2N{T~!6M15"
    ")hI5Z{;Y(aIj1(H8lb7HHK}K%iJKfSU!|9s(5c#{g{T^+BCKAk%_)#B4yi&VcCM)?z$Y0bR4qrWd8bL98X9Y>L8|d6fFz$FsWG{x=Ba|HuPDK+6PT+Tr6qE("
    "WF{x4Nu=wgx1|}X>a9kaSgJT2<|xw`G9llrNF|A?2dWpX!6e|QQY*%<!mBx?@vJtfP_6$ZJF7XTyeWIE^BQO+TdS_F)3M8`ORV%TCzf-q`KGZX(yZ<(F)nwk"
    "9kO|-MJYF}lAFz=93-Z&{}_Iyi=6QoLa9M2v@qx>5+x!i+OSuoha{mS9<5!d_#w=x600JyP#Z|3IWH8a4;)b}TPY7EO(vkEMkbReWi0_B^Chh?kfbdf2rf9U"
    "ca)2)1E~t4$fMydys0Iv(WKy)<g6?w*)2IB3@8OC#;GEtAS&3b5v-o3zO44DEFcA}=qM1XG^s8e8y9ddF03RN!XEM`#H*mGEUk#7wy1I_BCWrt-K&MGv?#G8"
    "D64_2xh9^Ltt40|$EvNS=BM(kORRsWl^vU>4y?$lxhVdsp^zJ##;>~`1e7|mW~ZGYf~>=<)~>CTFQu>~zOhcOT&M~l#HyaD<D~+seV?i%lB{*4Zz6RlH!0Gv"
    "=P3!OI<b8!V5}l3WUPFuDkpQS;3DL-)*`bi)+!e!C8)D7iz#p_ORg^y53GwHKCqgwZ6Hjl^Pl9aBCj~G-6aL91gtKdqA3R~r>xVe%dDv-v8h$5<{0;;-LCZ*"
    "XCh{*>Z+NcajBi5lCY<%{V05@2be&ukgIv99H=;`TPh2n45L{o<g8JsVlaj&N~}bw!>l<U4XZt>EGHuzE3_r8gsAnSz_2o|o+-I0;VB#`P9(7>{i9y3L8$?v"
    "wkb&{TOkgp1FhL8_N6u{U?h<yAEdIV53foxG%hG1c_ZMUi6Dog7NnM_(5F%)uPCLhnIpifVkso8JFEbxps0?ftRXL{x1qJ8uOJ|;6|Lc}dXt$X>>&3hRvNdZ"
    "BB-&Pc`1e|;i=%MP$v5#1T6p|L#yf?TBp^Z;jQ1Fy{a4|=d2(j#3lqW>zgvI5v9GNE+-5q8Y)*1DK2HHlB!jhl`8t7vZ75T@U#aTi>z9!I<2Q6^r?cLpC|;a"
    "%qCN)uB$DvXsbLVrz;Df6{$+91gR*fW~@J{<)tJiJETXgrXt*v`4TlVFQ?P2Q5cb|pRNEU8>q0bnI=yfwkV6O8>gBu8Lq6Jf1p(@j4E@kJ|=~#`>ztQ*ro-g"
    "x-X`z_#BI=$f+hOvMMjIU7=m8h$$khKCDDCxRrjS{Hd&|^sPoIq$Mk$OQlgEE+aj#_o_dqA0X4D7^%shW+3pa<|NlBZ>$<A!>n?u$S%_=sUrciDJuOaKd&IL"
    "XQ#I%`l?YWzogZzUndN$KCX8tsU(o8Sf@WFLa~#b$EDXOZ79Vj<f{Iuhp3;P5gxxJJ*gb3My#kTq^skw91#pGIH+i<qpY7NK&x@2Dy(0pQz@jVS*YNbIH}{R"
    "CMpml`JTk7<}vNBPOpZlouPIogsms4Tp@I@i>zBA*PUvMlOgydwySZfza}=Ujj6IPxuI9AEw4hd2%-9_K{f%bbf=!Hej_lbP#o2$X(`F6`l}PCjHr{aEvp77"
    "vZ-*7JE|Nb@hBv$btq&gc&0U~G94i@j;ll@+ObovWhw}@P$>Yc94gL|geHZl^)M5tjU{NT?3UE2_p#5eaI3(cA}YJAmMC|o$E&ibZLGzk$tDb$>nNJ2Q!Egq"
    "5v`3ScqlL+Agp5^2(UG)zn4L$NvSQT*&WL$^Qdqv?I?jHoUFboCMa>L6)rL)tERW6(X4%(#Hos?ajD^|r6@71{j0O6Wi9F|Fsm!9->MO;n3~ckR;Z*Z&8cM|"
    "p(p#RPpnI=dN8r5t*n1BccASe<gBKtTCcw`fiO2HH8LA1uAclAfvSwAwkrE4{3<dcTp?c_MyHIf6Ebfv<E+sg+9bs&ZL5E(Hz$LrN1phqRT{4{_N7xD0xG4a"
    "m7D;iN2@lK@*<_Cn5<+ZUNp-uMkoy~0w`dgEG=i8N+TqxP$(B7TBtoTN~Oe=xv1BhkE$V?FEClGB9z;!eW({4B&Z*%N}XmNr?yM1d8_Rs2&TxY8>qdixv4oa"
    "ud6#F-X!F#GpFVxtR_OLA}MU3nX6}<&m`5Um?g}t=_!V!IH?Y(8YuEHK&z~r3MQAOdal%@M=3-w&m-!q1)@wDm8lOeyf0&^k|NtJK`1z^G@g^CeXAufSTL-k"
    "DKGpjAQ_{m?<n~w$*cpgWUJb&v8+O)#jFP{E3y!#Xr-ek+pE8#izxrA60F)K5~z5mDW@$Ex2ZX*s-;Y!kEpOQI<2)SFdd?+Tdd8iXBM?Ek)AgzMXEBWCoMXz"
    "=Oh%XS0!Sk7bi9}3L+9Hqpd-x5h(T~!?PhINHF57vZu!?XsnE<H6{S9GqU{`N2n&PajI&lMkzk61FWB|r5V$n602)6KqwBZj4^T|SEk9J*(iIgQlh7*XeS;i"
    "7cLR4ou&Dx?6T!G?kCu#)+qa{5vfh2gseTRo2ZGYza!TwK_+P{!Ksg=k*O)OHK>B8GOEO-Tp^XQgEQSGB(N~5{wTzw#UMhd<DDa_4=J1_H>6yl&a8keIj%3Q"
    "$)DmQ%OwXWjjACktE@{XESRdP&!D}rQ7PCVf3Vf7&ZN{R)vK=~kFw<keX1EGV6dGvk|-dnA*{hD?=icgZLD*s8LN_|&Y~?cdMF&7QI4;xYNscn*|Vi77o5|r"
    "ET$zOR4A^j)vO+>H!z$e?W@|EORC%{nyMBpwWqzT;HjUh+N>$A=ATT3ez4yr1dRY7rYF&<!>Kf?{-YzSew~0POs$Ws%`T=OMyPfuh^#23$*h&7+aSiZIjRpR"
    "R;#V287f0CfwC>9-lkcx_@pf}NFs}+Sgm3!0H~I$ys)FGpQ(SSLak7xK&XVQM<@oYpsBj59;yd1MJ($s9wqA}P8kuRPph({aGxZgrzEhb&?z^Ry{HHzwJx}<"
    "1S2~ohAL_&NHW@_D-9l{sju=dcN^%g2&glyVln=&0ICuRH>$FzL#_5QiXlR+g{(fP87XF^0kV;*b}3D(o|6Nm9IPLuN2nsJD>QH^xU0jg=c%@qEGSkkL#!e&"
    "YbJTDNGGGNy{jc6IUu#19jD5u38ZSMr<He=E-Ahs^RN)32p8HN8>m1rETx7eqpY^57@2ybnx$B@X{5O+87hDpV<3~DNi6;&AFAju_Nloc2Pt@~wy>3*UoJo>"
    "2d(U--6t5Pys3jL>?jYeJEOp<b*urZ8K`zGSF98wd8ZYo8m8)@mY&TZJ{aU6A*nH_d!?Q&*CV8(x(xxU$tmQieXI>CSF3QQ;;dvPS{F2}qo*&NxEr9JE~t&I"
    "WvuNZU93K>iX2cg=&7$Lt*Yy*H6r?_kFd9^t1XqHlpcJm`KzR)@2o+rS~I7rktols<EQ4SU8!m;b*GCb0;ho|@T>}`Q>%g|oG|~X?yM)N!mLuF!=^B;gC>zF"
    "vMF2$R;e#2(4B=a8YX(8Xe#(8A+G7F)g}QivMA%8&m-}uE2=uF=`LNQqo}DIK$mKiRwk*XwywId2dtl@cr5cO@1?b=1*bcxX(g7ZH6qL<&LZBX+bHU(voRL1"
    "RU4YCvK=L+8L0%NE~uKK#jNYA<Ee12xEu&3^Pxqqd@5p^)~8LV;-$c>W+LXQ+o;O0Os&!|=c-#7w6T(_=qc(SVxW^KW}#B2Kd2TdRjL84PbL(p8LQ-}2C7Cb"
    ")}bjAs-xd06qxfT_at<wSSc2(_N+=M@vI#yIH*f7@F>8kSd@7sT^K~CBq&On%&1~1tSI*>qNcK@V<V|3Tdh7QHmMJ(AgtOe+@%(oHLd=pBp|UJ(yVGQ1fYki"
    "d82o$G$W3$N--R*8X-U}psARsJFJ?KL9XYY|Eff&k1)P2o*r7Q@~B6s7nBUHLaN#*jwXsAX&6PYim*ATTp_k4<{<$dh^x9JJSIIQxu?OLua@4gA|W^<MxTlx"
    "(JFAUgepiS&MnFy1g&AI-z~N+rKl_}tEobw11hPnD6N1b-KEnf+pF_4Fseo=BcSA{RjJt}aHKAp1B@xHP$hM%*{e1vbRa6J&MNe&B^`~W*{egV_aI3#H>|-a"
    "Wvf0LyD3yGqpUBeNU^J;RjBDDIV1k6LnLk~wyb0)Brj~82OaRJ2Qm7hVXxyT*rYlrMXZ7)L73z*yQX|29;wHy|Eb9^_?gM6b|mvCajY;V9~4g~6|fhy6)ydx"
    "F0omtiL6GS7^Ms-ekXmd=%yo{!kzA{;3y-nQz!r|44guvb}(Ej1Q(Vlohhaxi6$JZd!5gv^ciNUFEGQb0IM?`UMfQ-jIRcu?WHcPM5~;w7#q|pTOn5^NitZj"
    "l^J;;!6@jfQYCdM465*~0<6EQ^ru257b7W=h^%8K|Ejd3iWq~el&s09uP{m>%cte6XP_9Jx2e4>aV1l!x2f_dLL<*B)TrC5rmAP3L>#6hk0=VNBcidUyeP(@"
    "L#@E20;ff%KrfvgASX#9o+iSn=cM(h@uv_d*sKz)<eJSR-K)f;bT7-QKdccieyk)dYou!>d#HLZ$tU5f)v&KJGA4Maud1@FR;mmaX{qn1Qy<YFeylzx*RE_d"
    "qm~@2R;=+TA1I)!ex~*&|ExW%rKWAF%cR+xpeu(Z#*P@RLLa}PJ);{Y@Tiz1xh<!fEF=ak!zv3XVl6MPMW_~sS}3fjMXXgYQ>@df&ZM=XpeQIFy)|wid@fEV"
    "mmSTkF)7d}P#o&4^(^VE<*DPS&n7UeZL8HS`l+ZcHYx0@$*jMy2p#z&<S(VF`=&js91+VZ4VYl2X&4%-aW12)6(=$%GAOSwA0<B_S}9s1lqK}6NU4G@AgIf#"
    "qooa|->UPlktU)HXq#R%5Ft>psh5+iOt1T<Suf$HiLYugizrvA3nw+LHmAX)nW`)$VXCPluc~;l3bQpTU8%;OM<yMrmL&$O$s0&1e<#(gYblp9IH&+5X(-vP"
    "JD<`fj4GR|u$7^ztf$+jK&HE;l&gO&)hT_f0<du+5vgUR3nrr<@2mqc6{PB^qpX*u$0_isnK0EUkSqJHg(X+16Q(z<eW=$cTC}RH69*iqH7LQPPO4lgD3nmK"
    "IH`0cRjCLrwj30!nJnC<k(q`k60Eq5+9yt@(W||z9I3pjB%qY6CZ?k?+%c-E2c_*Lx2?6CznJ4M)FnM1KC3tvN2G?XN1%}?ccV)z4XDbk;;D$Mn4|otJ|=pg"
    ")S#-U|C`z*?jeV&gC%&STBKd4E+;vyo}o@Kjv{F*tR!+O<gg5>MH{iF0<BJ|^rTUcBB?YVg(|x!2Ou}0Ul`9XyqbR;MKAXynX3?~*emg|ex=hWRw~@7G_I$l"
    "=B%C-Fr;pxTc$pyT_WQsf~X=QjwE-Vy{a{<|E2`6Qm446u&3sqVy4)pDYOx%+^hhs<s>7lW~%VA)g?x(m7sqo#3a-ma2+C`ps)U&#~}(Ta;(p&ohHR1Nt79?"
    "9;ETA;ij`7M5HIMWT-N%SEB{0nIm->lcSla60Ghh{i=kl>l@iAxGK0OIVWu`ETj&tKdd__kFU$FKr6MYKB_D(N~Er;9j4QuGOEY0m#oJkDy*X*Y^=&JW~>G="
    "7_FzIJEzYjha_j8i>CS*EUH<Y?WsPf?HX*WStmrSte=i3q9+q6#i>y!x+x;9GAsroF(`;8+ofNrcQ8+<4I~z-Qz*otWS<E$ETbAJP_CM#)1D-$nx@qzVKMof"
    "Dy9dV#;Fn?)T>P>yRU4i(yLG?o~_a(=cVZ<LZlh6vW3eg*sOmnim1M#!X3b?cPRL%f2_Ema;rcoLZk?xh%CSur6`G~s;>kxzN8!`yrmze7AlFX9IU0Mk}1(A"
    "FsUZ2Or3zKtt|AOkfVjE4JZ4ov#F*g5vi#zHn8L+M<K^7T$cl=-Kk+Hz#H(W<D{k&9;i8>(IKZRey5)w<Df~b1g^}e&nOJ0WUK%mKcKFuE2}uIktnFFIw?Y}"
    "I;a4z38n*{E;LD$Oew%9?<4sqN~{Yi@Ty;_K^|?dm#MChn5*s~e<+oqwWyh*(W^-(KBo*G-K%3Mq%h1V&>a*Rs38s^I;BA<@-0>-4I}NTi>L#qvLG-ni6vbw"
    "ogqT1>>*(=J*q^lBQ2yOhM~!<r7B{nov1#oZL4r23##`fLaEaxrYFp#r?B&?j;hBg;v@>J)*Cb|`Jja<oCtBOb}1^Z7BLR2!zr1tf}|=f-l3u-U#J1NkFBmK"
    "nx|_phpaNKN~~V2)gW81_$S1s(x}-Vs-$JH!7<n`UnGhqouNpmd8r8`aVT7@OCz<YF({0#PaxH(2(-$nmmeCg<0FC{X|OpcL#<IM=_qrscOUgHB_I2&6SNPi"
    "UaVKF!YGWXl&YdB@+f{NC9ZR+0;jDb!Yrq$c%T_5sjVBMJd;HxUL^ae*DVjJX(r*UhN{q@!5N1pvZ${!j2=R)C8jv3<{efc>MdF))SSd0f}P)<%&KjyZzwdY"
    "P_48hGAZ1ws4rcuVX2<09;{iX9H-^0MJ3NP)+mgqE31X8P^1_$^sy_ZuPAOSeks?Wd?kgdPpx>a<1eKoQKxeY#;p3O1gmGNA*>3n^{Iy_T&duyGp!sib+SvZ"
    "_$6p4Q8BI*nJ0H7J{YB}+N`3kk}1X}S1RqGQ!o@JktyCQda4nf3aIR?>8AFoLNQUXSD-qq^Qp)s05gTJu&R-)ODFuR)~YnI7Ofbc&8;<{ovi&RH7(?;qpY!="
    "cPUz_%_w`RJ*q0CnlO!^*`?=|Iv7{0b|lm&j-f2AlOM#X*R0I3g`Ops>$KpVVJgk3xgl|>iy$VP#H&@S`Yu|mz@wm@kS-}PCoul0_Z);A0;|rbi6BlDW}qRe"
    "QzcrbGAbW26D%#FpRBU5AE5X%jI6LIimKeUaIhSzFf{QZlP4V})2byYQ>vz}Qm6SH_9)3EF0H?>LM)y!)FJe$$}mx?=odQ}4<rJpt*m>lg{()mUL69gs;@1q"
    "Mv@b-3MwKfYp2mBSgcv6&#Y^#QK9`ak1AiR;<WUp-z3$jX{^w!(4JJL(kR`i*(8uB3Z=d#elD;n0I<fR6(xeKuB^T%ji_TItuB$PMymX*D=BU%(j~euX(Fbl"
    "siotn!>ofHnyI&-VlSH?{3=o*Q>xvZn5kQ=+Nen=+c88P$0uJSQL0y}mK)frEGC~N<*kw>rllGzwXAn1XR6_+VXO2geKA+1#3-FL@T}XfvLqv|0kA}=F)sG1"
    "AU54C>8#PDc_|_&kgLL~D4c~Tl_(FZ<Dv5_%c=CFz@~Goswj`E|0YSSim93*L9IfopQw>CVW>~1wkVyZULoBw!mK(aq_2*srL6F%b1ttUSR$gJ;tMIKmMz|_"
    "L#scmt0ROVTPgf0-l;quNv>NaFD2Wol`&E(w55@${HwVj*&m*yiK=cXQnc_WxFLR{fFyb;Ba|PYCMRIChoR4`$E#l}m?Pq>S||`8DW_$qk0~RW^r`G95Uiu1"
    "zc9Ze?IzW!g{e+5S1_BXo2%8V3#xCSXDK)=4<tM&FD5x8fT_DM;VKFvC86>zktg{Y5h`e`R<77BZYMdc2`*zSYN!Gtj-;R-g{+XJSg4{X#3bUWz8X}hawvl{"
    "RVSINX9Mym60Ml3At4MXG$qZa)v1p$rkGW%XfD{S6emNn+^k8bmKk6l6{%;d12B`Q(IX(TRIHz@Ei4kSCat8UZ=rP}S}A=fKB~g1<ezq_aj2fF6ft6+KrlTd"
    "FR7I((yI8SY^ejM>a1oc-6eah3M8#28>A*B0IcC9g(&x>1*&u~0H{c+KOlo9SF3?3IUtlOET{P;yCWc~lqI^VYN<0L#;AiaF)J4-ohgo&<E*w6YN#YH0jwk_"
    "TcVt*8=EFC-k`%ES*5J5`K-4sU92ghdaa?aP%VF|F(vRNZL91j`l_R>UZ~x!E{%Pn`>3TEFQrv6jiorK{jAv{0<nv%ES#?;H6C!OK&`&5ODjOEudC9liz!1P"
    "g`s3H6(wVv$gK}3)+Gh31u#r3hN>^EmZJk5(KGn2ZYM=5-Jz<d)TjQkr>&M9rmPSsvZC4<_ppAdP%bK|xT`ZLT_*IYNhv?61G2UlFs)%3<*O>KWUTkGQ<~4M"
    "=&Z`9`>2<#>nY5phO4e7ttlR;NGC@ow<HxL^sCt^(JKHbSE%W%tEfsep)H=PLYp_HAFe;FshnK0YM1`3S)&mt3MU<@+bdY9<Ep(S6(NQ$hpS8?Cb8484KU^<"
    ";xV@|3#~?-(xrAJt{@z+I;<C~>Z%i{x~P+;TBKdC&ZiZreV&}EkENKX1ge;+oh6X0c&qKKiY7uI5wMjdU8r5M#i66AN-P7P_pGL-Z>fB+z971=psG?S_pOSr"
    "MXU`ZTBeq&x1|~}o~-{Nza#gl7N9gJ%cwD_+%c=IZ>!6yE~hcA1SsJt(X4MF`KRX|xF<uc(j{@GLn+HE`X>^ikf9bUe5Y|86f#GsN1y7TDI^(?)~xTW@u-ND"
    "h_Gg?5vEBgBdmBWJukB;(uqW=n5X0<)u|vdt)%=Z2%cZ5fF5ru#Ixq9`>KAiMW!LJxt0U1e6K6BTPzPFzN}%a@~K27GNq-Zh9Wqp4I%oeBB<mh2PS7J;<4JX"
    "OsVFqPckedoTMSEmZ!U{JtgC;OCf+NbE{?{&L-WekSg@0+!<q=m8L|bRw<z(9<t^zDy`QlPa{yN#IEA0r>lFO`>VXD_NR5PTozj?Bdil7gsgU~cO2iW<g?<S"
    "0i-Xi{3&y(WvLD&YcQ{@{j9j7W~`U1cdR}xy&<}<5RPdmWUAw?!>Qn*P^~<lR47@daH<+9m8=9LQ74kAzp-x~?joeC-7ku!VJR*s<fxIX&ZrnC+N@M4aIDoK"
    "x}#sM-6|cShOK6!QXGk=#jKJox2iXwe6CffoUq-fw=o>8)}(KrHJDMXjwZgT%qoGX4yl5sL8Edkgqks|$R&iNSSggHC9I~VjwEO$xSTPoE~rAR*(EWagCrv+"
    "=c!t#0jhDVVXdYj_9(!sL#Vj3<sZ_mP^s9d1+FfyW*$bV4kaS2swvy4+pIOMC#;yPXQT$JWvqgw^Qn0#{G~yxEU50Lc`EX%Or@-=|D`youdE9r7NsMnu&Nd<"
    "VXWw?607*JpQf!JDy^2N-ktxc%P6QS9VgJGuBGsxxUNPbd#K8+2&4eBj;gLC_9WJyH>yjhYN!>kSRnByZzSm`1F9<>v9kK3A*q`xm8qa4<Cw>!*s9g6w5BJd"
    "j4C84gRBN5ks2r{?wbg&p_=5WX`fuIXR4vDAty;H7b)+lyeH-)V5ZL~R+vJnJt?f6X{-b<%pfKxqAx0>Rw~FM7^vnSv9j<fmLT~l5G!V`&Z0&zyrc@ISTJa>"
    "|C@cOz?lQ9BcKnZ4z1ItNTaT(0IWA27B1PU$)tZNyC?pty{u@Yh9M0gMKCy|Dkuu8Zy6FKt)mktHXx8KO{Y4kC?+?p`>CO(Y8YmzFC4`n`KVs0ZJsD0kfy?{"
    "Wv&3L2&hykrYZm_9;GxYHl@WVEv{82sH<o#HmbHL38mYsIx2RjMkGt6Rv`Va1STn>o2<B|>ZwyRD69ykNS`ksUaStS$tCWqzpAJyDJ!+4j3kw;nkWo0$*o7F"
    "PN*WN)Gm*u0;rc9L#2xyf~V=MP^cWJ>#Xdi6{^IlPNgs{R3}p=a3<QTzbEddn6RoTd#A~w!6?D0zAbsE;H-V2yR6SC8Kajd=!MLtV6C<&;iXNgX{zohUn~u!"
    ")+Ldu_@ry7)*qy-_^c+R>8x(6b0)zV(I``|cqTxwIjpIyyrTH6=p)~#mmATn(4Y4wV<Z}@x2OiH3abUGUKl?oT%;eG<ss}Yo~T8sm8u%6ZLOA}38%=ItR>i}"
    "#Hd-FSRipNx3p!g+ocAv;HikK)TCXkm#S{B4X5~`crJyoiL75HU8<#@nydq?E3CmN`ze5<Z>YB^g{(5LL!9oYW2t4L)~M2`=A?ukE~N&qF(9NWZK!9M>nBsJ"
    "x+h331u0dmF0QXBqo4Gvqa`7+(<T_T4XkdbAg*Ar;-#Ia;;OT(l9pO6Q<|Y5Lak|<51$Mtv#IB#=&i&mhbUMoWhxz~>#La&TC=Gj0IYT-4IxpizpGZCpr7ck"
    "z9+n&?ySb3^`Sql3!|f_iK=p}3Zf9AXRQ&eNFiS-p|3-z)TfUeP8>chA}g(_-Kegj_@+N8#v=NyN~n@4`kzLpfF9a1ge*m^nWqD-c&dXgqA543{H?gKq%Y~L"
    "NG`N0hov8!52$6N#wjqYE2(HC-6veE@2J%?${wUJtEO_O^DA<uRVZ;O{j05|pdihrBCElsw5A^@#VaTq4W8nss}vU-sVrZe6C?GiW+}C#gdiEQFDGIh4Jo&-"
    "!Y4DPXQt37O02sjIi{{C1+GD<q$oqG-lK0J3NE@G6QbRwD5{L5W2dDU9+KA|0H=7Xu&rAqbEtABccg2n-K=k{#H7@#Y9<<{<}t>o3?<y5ysBxaFsO|v0i@<1"
    "EU3>X5GjAE$EzbXl_>nGRjmH3W~@A>3L?2G;;NdcwyL<E5~Nb6fvb!tJ0>C^QW>zRZzzqUHn2Xjhpe+GIk8$8rl<*{tgN*t^bhT&cc=EBNURYlG^Wy@$fj+s"
    "j;IN%!mtn?x~#aR@umkU{Hq_I`>6A?Zm41@HzOCR37UbTqnFgB12C;5)Fb#Q<*&jpRH(u)0Vs#6?;QN6TB^CM^{byDZ>GaATqV<^q#Vg3OcRkM@2_Phb1csx"
    "EUc_0nS{lwnJG%CZ7XY}f)~!FbRoE`uO$8{KB>7S$fba+%q5?$N~}(&$*pQCd8#%i^d@N{2qcuMd8*y2Ul3fD#3{)km7=>F1FN4PkgRGZsvu{m(WMElVyq;o"
    "haq4dpsT5@`mksz%d6kAnjj=EkeP9p1hM72=`-u7AgwPbC@l4<La7`j*(lx}eJZ6QW+}2P-lrC{8!B8asU)MOx-PjJBBN6&(V=K6j3`hkoTx4_Z5~^n2()di"
    "g(!I}o2wwH_KjVn)2tMyq^<%okf>%bN}|=Mb~FU7&?bQ-tEJ5tajfGkRIE9lCnfSJ46G_4S*;BqHI<f}dZ>dXQK*!s?kCcz(k;#-&neL=0IDjj=OD>2m#0J>"
    "wJ6$=2B-flAsCJxRjE-Z)TQ|lUL?ONl&T%9tf*uk?lN+t#Hj|YcQ7+F)H4RCu&KBV1t2~sL8<R7R;unOOP~U+S0*mBm#z-2mZ(K61|wdqF(cI_(j?h1yCvSM"
    "Oey9tDy^6y!K_QDkgV}26Rhd0uB=lfv8BndsW6kMA(_sqd@)+3y&Qrnt|_ah)u}bG8LR)S$EoD3xF-^>qNww%q9-IInz2Bq1D5k7elE_jHzfoto+)IkJE7jI"
    "j-0BT8!6)_oP_`}>ZRSOTBxn5Gp(zrzax?z)tfM>R4EZ8xu^=QCnXOhYBYbQR3M0}C!z4Ei4Jh3+^narQyV3$3af1^?kPW}kT3!&B_u+vZletnqN%j1vZLXt"
    "F)F#Ml_^=RuQRB(d@YipR4NZ8V6A<r2q$i_wJ94TS0qs@xF2b%J)T&sxF<I>9jo`J?I|Cr_Nm1$Q!7TG?X`C=!K^|j2&V5U#i^~O!=>91WuHl`(W#iPIWfC0"
    "?5V@0IV%V#>zK!@s-4xPh^!^9GbKzbtte2R-!c@gD6Bd(=A^Nqd!(zTGo{d>#Gg7eS0Y9;nyPdt8#QRH4k=Hk(kLUNsV2ZL#;jr|=pd)56(&2ZVz4!)EGt8="
    "rmVlL${${(*{MUM-z#1v7$!Wa+NyOVyCo?xG$_Qam8^m!2_DR`Rjg*H;xsEA|0o-#oUFE_E~{9o$f=pDW3pYUKPgY1eJubo<{B5Q(xeQhMiy!)4W}?HZYnA$"
    "wx(mJAShF`#<C@-XeIM5RH!?&3#`p6KP}odWU(D02(2A2#;B>RL#s3?6Qk0gMXbChbDt}yJS#XWhp*VLw4C0mrKy6dE+m|$cOBX$cO18{K`gAMKc=B2y(<nP"
    "WteO)NS$-3l`Kc6A+4n-DXcxQhN;RibgVg^1+=E8(I{q^;i@g9BA_`jP#&uqYOCZX`l;e1uCAM<M6e;Tb}39N*{BXEou-Jac&GQP;3(;;MXSK82`G>y7laos"
    "2%(y*cpa3qHXJ>yptjtpE-K3-W*^ZbZK!dq)SyDFSgAK3ZL8p_C@?d+G%PME<PvD6N}oWf4y-dR*(L%am!rldjwP2dP^@37Iw_GZ3n9cTwI($t=q^JrUoG$)"
    "5+s%^M=3!n45>vTIw`8CPagLq-lmWzvZJ%5?kRmS*DTDSr>*0tG^OGw94D=$!l}Kco~S=E;36}d=r(Au%dDm@0jV4$!mf<087R-ERWU%O@Q&avS*V;GaxIN2"
    "DW$WgnJ9Ot$EYeUo+Z;K0+=WyaiMao4>HQEC@x1XQ6P*cFRT%(mLu*dB`}aCMJ2c;W2t;4B`Fay=8~wW)hY8N-6d$Kbf`Y7%qo?uqLRNIPbfR7`JjBMWvQen"
    "J2ZW)9-(ijl`OX>yeLwk?k2^j5FDzep{u~LIjp1=)v4gCoU4kkcbs*tIVeXhK^~tk&>+#PN~_~9S}tU%eXnRGG${%xfhpH3C#-g<5vxw7eW>@Gz$9I%{Vn~T"
    "{i_rx1hYh-<t4bR=`7={rYP&2D6KTGlBvV2ODRaM{Hm)mQYcd$?xxu%=BW4@tE^u#zN~LFmngv`z%OR2kQgPb%&Oig2`H1bD5L@;53J!R>Y@{?>ZdcRi8BQ%"
    "TCC5k3@ZL2<{lOxH@0sn@v8r+0-<9gCMg85wW*sk#UyViEvt7aj;Vqs9JI)$MkM*H^Pi?AJt>K+peT?f;IIOkX{_p=oh$dXR-<L6;HfsF9IOkdB&{?m(iOuf"
    "U#ajN7AgiJ;VF2UNvrCb^dRjR=Byg52q?6$Zm#m3WH24Axu$j+GATi+iK(g~B&_)+38|Z+awd_ec&jw9HK)j^*{y*kDkF_3JRdkF5T|LexGX;`DXOfgJF6X{"
    "6Du*TZYaU3g)LSjr=U?G+^Dj)`zHmhk*S6$@3hme5v%{CNvc<*G@uYJdXbW&3M_FatflU(6|kbDi>8k&RHfvq0j%w*{iu?vX{B<bNu~EE5FV@|G^F$&<{J$#"
    "51!tW3l$@*60Df2IV~2gbSO`z{+=VKAgG9`8zz9OA0<5^>8x_BODMm!Xt2yE+p8@f1f*rCB&?Y%FsdLaRiz9g!=)xKxTEl^v?UEKgsBN7X(5Xymawk1b~R_K"
    "!LeYdf2gsknV`O^<*Sse;i>(s&n4icVI~ePNHB#gsjRf6lr6ESRI3Xq*s0H|ye2EAHl`w_9x3Um2dwj`(V8zeI;{StKQI)nb*dt$>oSio?Wy>w;U2arcRG%)"
    "!>fg@+n(vGkgUD4{U`^itf$YcGpPqE=P%AFj;egHFRb_^Ev2riTB^AxeJOb*EGEn(Y^esVF)C`GWu<$t2dug!SF0VZ8>N)1WGqH1->ML+x~SHwlB|>+$f>)m"
    "@iVWf4<|CF^09t93O0f&gRDR&L#Hw*@TM27Ati1k<RnFzj;f+E|1go1lb};A_o)Ufz@GdZt0~Vg-LQYF39o@OWuaN7rXy3N-X$2QA*hZa^s3UT)vE(Ar!!SI"
    "Td3Nl1FqJftE@dLPpI0VZ>VS@T$v{<m#kT>1T;;nEvRg;6QKaAxicdq=OqoR^(`wgOsvYWv#VVwL@N8M&?QKz`zN@psI06mJE=V@m#76OcBN*cVls!NFEVH-"
    "q$$;<jVkLMjI2hiTCEzZ{-=woVyYvjl%}_=+^pNOL?_UzJ}Ij+RF)1TATt;#daPEdPbj#gyqoE!@S;ke^EJh%L8#@M;wo&gqMO{T=By*F;;KNc|Ep{)Jt~={"
    "(5SttFe>Y?ov$OT04T>WJtYFIg{+>Q2_&v0eKTjOrnK1~4W#<44<;L}i=5}BqA2sIOO<Dt`y-K|m@xgNekrD?j4gPqHLFsnz@>wsL90-tI3#~5a-%e?_NXtM"
    "6e}jAs-!up_OlVJB%_$8S1_xo5+@5MvY1V(kTH0xKdZMO@T(7`V<CzyIIT>p0wgq>V3-T2D6UT;G%VVr`=W%a7^H5kO{_Yfm^AgHvaE8I2O&1CPAFNdS}81}"
    "3n@LNQ>=EUq$shf)GDDRk|+?Pr>v|hu&n5)x|gV{Rknwug{sUPJha=bxGA8aa;AVNq^2~f_YOj_u_TD7f+%~e7^S|n853@%$)}|;w35E4zNrDJ4zD#Xm8Gew"
    "i?7Ek6Qc>Onxn}qrKqT>trKgllOO^m9v>&N2Q0{{1}BlL=%kV)sH!_DL7_Y+AgEHQDXo|))u|69h_P3wr=Kt-0IT^aRH;>|W~n)*dLDeBhpOHs;3#q}!Z4_z"
    "L?WrH5TUQ73n(!(5+Q3OuBx`A|0kp!K`l}q_?e}x3!N4iwjwMf38_-6#4$;z%amoMU8*Oj#U{|J+^hvCYbp>dlcKV&Y^#(gVyMe1(kRg=)*5`N+#{AKIh1`K"
    "NufEbB&Z^)2P+#gtSyPGAs#B4l&iv_eVVW-=A3#Xcc_u6A)T+SATM#LIwd`;;3f8yzMz33RIn4V3MzXd*QcT@_^J7)TAfxXS}4=6uB>1pwJ3xgejy#NuPt;i"
    "53PP0#3#}w>8n*5L#e``{H6;diz&`B{-^}2pED2%$|wje;;I3qsVxjC|EUS9b~L~xnkYiCcqp7Gg_QxUDja<rr71KW2`T9nDyf;Cs2?dM;U>N*;VHYU0<NH~"
    "6{%sYODW$dSS7}+i7|AeD5yV}UaUVQFQ^HwQY6B;s43p08zz{o5+sBm_ljJp8!2!l6Rd`-EUTNVd8sn2S+u_%FQ`PV$gqZ~vMTng)u~RU{j5@|_N<$yNu|}S"
    "6{k#|)0mI2M=*7$iKhUqnWjvh@1C=$0IVLhUM(rCo3B2n%cVD;rlszyd#kyiIV#PlWubwnx~d>7SFAKM&a8^0iZUFmrxk-KS0(MBh#vK*(58qfC#2Y@6|^@c"
    "E|dkakEz0<R4|RDc$a*v#W3M04kTeJ)+4^G(>8ys&7x&3?kU0~xS0j4Mkq6+_Mi={{i$XmTeOWSkgzx!>nSuTI-y{Yo2fG;b}_4{Q<!wB38oaMNTw{X{V4jU"
    "swy2M(<&V?xFd6_Bs6X*UnB>sq@dC#f~={duB($5GBlc`ud5d&aWow?x+KJ!K^;`A_AHH_>ZrFh9;wBq$S9Dfrm3AU%d&K;MI^?vovU3lLLUdJAuUO`XtZ*r"
    "6D)hEzMU{AbF8+kn50A<8KDWOjVTQy?V*{W{3r>o(W5D#+b$cd3#>3BH6#L@Ql8DO)2Xg4;U1)=2e7rOrzvzZcO?a-JujRl_Na>;e6JX_m8&{6T&OarwJ>+A"
    "(JEgLwIy67wyQj@AgM7a<|kCBVIxZ@!nHOb#jqVRkfrG;>7<gTy&nT8L@hulwJ9kiWGBoiQ>@T2MXL_9Ih<3hEv%)pqO5<ays}oSgeGqz;U5vDXQv^j(5$>5"
    "HZMA>W*!hE5Ha?&QL=0!6RPp3DxH=mm?eEL<EddOqNjhK`X{@o!ms(P>Zvd{I3{Scrzq+s%B{n(s<AkzhpZ1JIV*}HOekY3AE}uqRw4DO+^j>YYN=hYSTcd7"
    "PNr?AsIRP`KdjB5PZYVS4XTo?$r#Tq`=U#z>aKGoPbr8nZK%Mf{ilQ?%^*miTp(#32c-D0*(UC+<uLoN4<&c37Z!gI$g3_hJ*&Yc3@PO!mLS5bm^P=UaHYwp"
    "ZzydgRiz=TVyo1w$uxDTjV$h<JEt5evXcNV)1P;<gsP|*n5@{UXsR$Iueo$4fG9PpG#dn|tRbl<53O*fe>D%RBq1)J>#c{iN2&v=ZL89(wWXXW1g+w$0;-Cs"
    "6eUuioE{gph%mt?WFb1R`76t<Gbj<KB&;DSzNCpGmM;G)Vx~HrFRY)V-lj6Jx~Sx-jj9T#L#d~z5hN@yEGP`Czb|MhzNpZwT%ZcAR;-Dn6DCHqjiT-*;V;Lh"
    "Nu(9A+Nxu$d@#JAqO3@(7OeuD4Jd{%dntvdRWQ+?L#=zMsi8|KK%yEf+oqqVW1?NDv?Ud*X(N)Wx~#&kR1tnA+adp|Xrr~Ot}iDa;iMv%r=S_AV5Pq*U7(>a"
    "ZY4#ifU9!194UPu6EMi0*(X(<ZJg031E`6h;HN>B?6v(LsGM9QI4@_fvM|9Qg(*j<Sgd2H7OdE;yCW!}F{MzWu_&%5x+hSl1SV~z1t`<Aj3E9bw5|=az^jI&"
    "!>$rE*rz+K!KmS@9G)DIbg8wdQ>=_A^&h>Y-XdTyi>Pd<f34{v#jJO#0IH%WH?2(~xGXEI<SFE>^Q3gF1FZL~tfzXU*C*<%daIqNswM#}Ypk~~N30I5bg85z"
    "8meQcN2W0(F(o1;5~}B*=cO_v_M1#5<1#p`A~1|DVWY3AH>5)-s;UR7TP%Df3np2pNGRl>$0GYKBdBDvfT*Y))~v{})Q!$5qbdd|Q7KWZ0W3x&4X5y|O{ih2"
    "hBFJSDX2uKCZ=bn04L5K<(}vqNF`LOSttE6ttn@z3MP=K{-&EQ6tE|&O(;<>*{J(4<esakho$~3$|~5atFP#sT_UrQj;!V(G@|yNSF5V6tfP3K9j7C%=BkgU"
    "^d~DNb+5T7=c-02wHtS=&?(g=NGgJ|3zxj6W-v0E2r6x+p{(Dic(AD_u%LCN^s+@Py`)hzm6|B41g12tJFUy6rz(IcCa6y^ysCn!*QMzll_{qo<}_ZZAQ)^b"
    "PbANvK`QbdgQ<nAEwy_oHJ$w`1Sj$(ekYYJPM%0EJfyCwF(=2geXJ6sVL0d{?x~=kc&u9`1gnuDKCDcveJQ{wd#jD8%B+DjODaStE+}TK=qEp{Jf55}Eu?BF"
    "4xizvldBN1?IrLiUaF|HV5vl?b*0y**QF9LNwNYdhb;0k9VP{+Dyz7iqAG5nEUWAt_Nvh#sUh>Qa4|D1?W*-BYA-;nPp8Nt^C(!XoSd&FEGO?MRwq%UO0o>C"
    "u&f8S>Z|%9<1uTgysG;mMk_%jwWcMrkg0{M<glo$uc%0@jwDDW0Ub>=c_wY74XiAk)hhp_JEkV7pfFRVgQZ?3wV;n6@FXUqW;UHDEva6sm!bBgm?*TSk*R2|"
    "%q4W6KBIB4ajZ}xG_mNbDk`?Af~e0cF{%%&+9#tKo;GzT*{S;}A2h44!K)7<M5-GlRH;m?9G|4FKPoY-<*BZnOqimx!ZSvqLaQq(W2rB&#VD?-7O;w{6fAM9"
    "fU?M~iYI5M0V=;HZmf~4=&5s@XeM2%-6<O~;4%{}$|7s1@~jIerlkI;m?vqe$)x(CR3@@0u&90<r!YgLzNFSJPpUYj{v#Z$=NSngyC-C|(5$mEm?VQO0W{&K"
    "$f(w+XD8bwNF_G3kEqBiBdwtzY$RkS+^>kHEGUPj*P+)QhpgDE9vn<8XtAEEDytwTpD4qo(x)4-z!&AR@FD)GldO)Xu&O&H@i8{6)SO%?6sqy7eysi-1*rq5"
    "<gXPQMU=`WA|lPHZnBXk{2(ML!>MYjKq;grpB*He9IFF{6sJh87_Y6UJ|Qr)lPce-+n${nEG>btd?>1?8!XYVdZ?->5T<sZov1FR<0inEqp7_jsT8#>^{vme"
    "&!n3rATc^B+zP5HG$&dn+b5B&W~lqI9j2J52BF5O=%k9TBPx`v#iDqqnyZ{CJ*gn7o0=0E1*O%g-z|@+>8Uy$Xr>e;;~*rm@~E^Z60Di5$eFgRBCdERi?V5{"
    "`KdN3PAS|XsVOTH{4k%TtSOGHGNS}2ODHckK_{LsXQ_1}YN$rDaHgcF3Nb099igbJ*eVFA2_Ql!F(`DG1*~M9j;b>$_b{fkhqFMP60K4r5U1iM`=tk|Dye{~"
    "E+#4?+@KM#Ij6&#R;#(9qA6gYH>=E_>Z+GEDzTQV6S250cAU8+*BB<M5~O~lAE)9dI-ta=j441fel(agfU1J3y(|~3dnlx<W}<AV$D9JJYoMbpL9Cpn&#tYl"
    "S}H5C9;|7qYp|gx`lw`~7cvkuG$?Pk$ftazt}msoV=1PrPAXxnNT^IOfUNJKdY*PDBdc^IcD8h@E3hK4ORD!C(iYRJ3>!wOB{;z+`>a;1;;2)s%&1(o!6g8-"
    "%c>f!4xG3t!>fj=3#|dD+9AWKpChp-8LQkX&M0T3t~d;;^d^_6Wv~pgTCwu1CatI<A*E8Sqbc^XAShm}A{a8IHmu337%<nS#;T{U_^8aV&#8PGRjJUJ%`Uv9"
    "P%QSLaH$@m{g@%ElBlz+zN;dsCn?1#t}4%~$}jh<#iM1U-K1$5$)+(VS}BMp-=8KeL7p?N(W%(02DJ36d8~z}4JCoA_9hgl{2#{{Hz@U`_a&$_qpD*pWHUIS"
    "&LwoKtEK&_@24X$t*Tlam8kosIHXXlRIbsgv86Jr&#3vUoFJ7ZvY<1mX(+NAS10Ku4VT@ifTdkA<fn}=OQ|xPfhfbNTdW|hHl~{;-lvWw9jVu=|EKb*Z>&?S"
    "Brz$fqN(gBfF!Rq0y7<{5~+<S@G8I(cB!5$4XnSZkEZn`z9l`fCp1u=ubzRO<fAyWlC4y%XD3anEGGsWl&RyVvnWm|Hz;kOTq=klshA6_>a3Kg(X7+0;4=Fy"
    "(Wii{zNuuUma4`o|EKXBWvfcBj;SKARj3-K1+n{+rJ-@BJEf(f_ox^l^dmW}T{B~;-yW7SZmXxA&oC1Y;HsS<Stfj`tgBU|X|2DjfUORuKphRMFRTKnce3KF"
    "oUK`_r=2z?@F<j^<}|`2jj1dolB~<8rl~0{a3!m;LlPA#jTjpz=qG!p+N@QmO{Vy$-6)!;3$4T?(yBnC;4o<<s;M-hGB6yhKc#b|(kO1JS0RV0ZzBROaG2z*"
    "v!+(6M60weYB3=w=qQP>Jt|76S*yUTf2+(cFD<(#*0R4WLMi5~mYm!q&?Wz@VW$?XdLnYCBq(eg7A;sX0;-gyqA-3c5UYczyd<G1A*{+6<s5S`H4I81EH&7u"
    "<{o{eCnm5a$u7L0F{tezA2h!-KBOTm0-6(}&#M_H7O5kq8LS(UMWjeBEhZ1DVXKg;->3AUwylw>WikS+_a(<D6DVP=k*j>GiZ-$zswq{WYn{s}B`NYR*diaS"
    "u&j_I{j1`zWf}h;0VyOW_o=Om^P@*4BPp+?n5!BldAHrEkqo%3ZYq+jk}zAWo}wnK=B=Nmf2eb>FRCsmNU5BsVy1R9b}%&+zpGid6DF3f?I=wsovlS2Jf}IV"
    "%P{&d;jGH64y4&4$0#PSv#J!RW32NVX{;Hlz^U~zWURs+B{ION&#Mz2ma1H-vaDLA;-Z=?gQx4L0<-U&n<ksG6{%k%_oo-CO&q|f-K9OZr>S-$7$H2VxvT*!"
    "{v^|<!XYE8zpOi~F{cKtw5(L5S*r^twW9~1b}ewJ2q#1)9IJP&HYUNWMmEx{kgE75d>qTH+Mxk1AFW!jW2~>L-mD|BOq)ZfI;}ROd!MT*KCK{~TcjVDysY1&"
    "g*KC{*sMqlgfnKYLZo`DimWy%RI4|wJ*pNc!X#TIcB?v}ETqLI6Dj5;SEd9p$E$WQAFLFt7Ar8RleSx|bu+-C4Irf;2dY+_#whHp(J0-h93(C*uBjZcpS1q9"
    "m88xlCb5#N9w)XZYOJy$n59Ok=cwPSaICPUU$j4_tSVKooTT-id8t{QT&#a5p|DCaP@o{Lz@NY;JTX+JHy*E|9;_Ur1SeZFrK|-dMI)@D!KfZ3Z7}Jm5GxWS"
    "Z>ftLho&{GB%>UpezP+qWg?@WP$q4wAg0@-tEhS_ucUIN37o1hvZ|%3gE0Rc)ul45mmvNWDj*1{1+7)7+^{gLn<;ax*0NYLCopEK;Hkf>POLzxBpxoQ)}TKi"
    "@Qq0&+o({qfiu@2^{Wmnf~W(wji-+#93q1`8?g5)%eU?^7AhMh|DEb3yra~oK&)$tqo*w>Tb@{;$)yZ0c`08YXsHvdw<+(Y*r_L(V5U2<IirU%d8i4hXSCw1"
    "6sl;bN~kv{Wwv-I>ZkIMfFJZSkEKzxuPINg;4#Xt4k^nf3#)~gxtqf}2`53Tf~0Y$0<G?&dAB90n61^TT`6r4rL5Gd3#3(~e=_kXh^wX~6&3WU;iw=bh$r%}"
    "t*qUuXQALJ4XV7QfU>R@WFM`ptg5D}<1Dcy1Si+3p)ye^$0-!8hA#dyU@KOTnkk5_X&eI*yPt2V@1fhNbgZu{swS?n$)X{uVx?*@9IIU}$E+x;KB{OjAv9K`"
    "R<Ju7Uzt4|dz*fk?kAV5(X2V8S*+Ef?WE<bEiaTTZXmrRTc$B6Se!=`dYSwvi>t{XHlI}|t|`8n!7%En%PH0?h9_mEuOPK3w<Rg2U@T5G-6ZcSoTWw`nld-6"
    ";HbqPrX)iqEg*$40jLY7=_He@Rir~9ji}uz-YheyO{@1N#iq-hd8;w2^r~DW!J-YTb0h$%jwep9?V;PQe<3d?CoKsqvY@^qM69%`i7RHMMXcr`C?=OEeV%qE"
    "L^S@X0j&}!kE-K2949*(bSMF-P^`hLO{~)^Ql_k{W1~^31gvH)KdQ{8ohVkV*Qr6S>?P8i4y~~>d$Pr<$*yrOf2?sB`>S!BW~0ohH75fQZkpaEHLb|0F{+U%"
    "DXb@_$}>tGb)c;z)Fnu%1}4y}*QdcBA*wR0j~<MqBPpC7!mH&eXePF!38wg{RW1rL0<0Y^)~f`cQY(0^2`8JQ=ctw@l_)MVz^M-^nkZSOYAU*_=Bc)*%rO(H"
    ";;Uz@3#~P+BctV}TsKUqcr3IWMI^<naHFRdxT$$86sIJqM5x!Ab13?%QMRh6(kKs|X`xuDf2gx1l_jOD<)0R*nX3Y<N1T4Nrl)PF7OUs1o30zH38NY^o~wbL"
    "{3lSV{-l;O#<7K{60Cf$+oqNvMX9Ew{wANa8?h-T9k7Y86(&io8LUvHZYb=l(IuX%#-I$T1g!`yG%#&7XsUNA$ugX*{2#}sWFXfl8m5e}o2niuN~?sSI;@hU"
    "93Ye>tCbwAQ?KTr!L0Ej!Zi}B*QjhGV;nRkBRN#BjuN@2w5-1so2Ur15~@0@im90-nyP^*`LZ6YL!8g3WhdRNVk&4S`>KX1|1}_|2PR0Qx*|iYFeW0g{2@=a"
    "Y@Rk0d8-qzwj~3qaIFWQ*rC!SxFA)Wu_j2QjjJJ~1~Z%?HY)9_*eflb(5il^->Rx4YoXeyW31$@1*S-*b0Zy~YO8!IYpHZ8SSM(%JgUYqZ7DUXY^BbzmL>uz"
    "pDfU<(4)_p(5bYn3z`8bs;4fky&pQJg{%myw=%URx+X}hmz+kd0VqbQYZ>dRCLFY+Hz+17HXxm?!?G-`U8A9_V=4cqBCPi%G^XGn3n0F>d#shP0jw#j#IT#M"
    "4Jbz>$|Aq0@uCl`o2KEb;-C4PpQW@U%djgZ!6*T-sUQ=nXskr6R3=fO9xcJB04cvET&iKA=Br4pprAdfTOpvVho}iLC9F;-BeavHv#dBE6RkU;hNreCfvIV#"
    "@ic6!ZmO0fz%6N@BCyFN9H2R(WUCb+)1lX{2PMv`D<v%;04Nc%B`@u%RV5*>0w)5pK_$whIVKaeG%VnqcQMnffT(t+)hLpsC?gQCn<;dqgeHb3P^#*%MKPJ6"
    "KdF?a&@6!^&LycIDXj#o+^C+WL9J$>1gIh;V3!b~-6-#l=PBH!H?jt)5T_mw=&6*VbS0m$=qX?&t1`%?o+s%j>6*JAJE^a;xva4##H-OAmZj()3aaO(eyi55"
    "{h`pP6{Fy({i_zIVl^ZeAEs)nMj%NjUaVs<ejl-~b*$weRVQt+L#uHkpDdH8e=6szt0;pgY%I~JsH`0u3Z$&5<EUAc%rTuVx-lQ6bgS7YFDslKk}Ksd?WcB}"
    "qLXB-T&gxSWE6@eNS^mCu`7|SS*Q#kFe#2U1F`w2x-xJw;wez96(9nrG9w=!S*oF;45VBn=nUp9$+t19Yok-9Gc3)icPAyRku04nU8y;+9~Mij$fqbFpD{?J"
    "t*GX)qM;<Lg)q&iSR6c`46Io$ZX?C8{hzEP5;HcX7@NPV+bf`>6(~Hbu^(BcV<uOkZYh%~PcoCKAurW38K8)xr>T=5Sf$~qfh#W~*ejEw^BobN3a6Yhw<(md"
    "&ZuOfg{-wHY^)io12QeDq^R8}?V`@Cd8fgiF`WLKr89z}Yp9^4WT3{c;V+~mW1UW^Or6T4ASX98J*eWSfvSC}MI@rAF0TctpC$ORt*YHDIjN+h;gl`0!mv%O"
    "XE8}JRwt9Hwj_EfwWxZoiK@M-*{OV-TqggiXfISY{i&fR)v8si?;mHZkEn7ai>e$f(Ja?5ORVs#8?3LZG^Poye4Zd2YPF*z0;o=`ku(^%+^o(a9i*PC$}~eN"
    "bEicV#F%R*1{~?E^{TzABdI*B!>ie+BrpUhgAtmpl_`iM!6D_VEh^F?88o=74WWvtAt|z-Cn_y5NTkFqZz6!HE}JziVks9LrY>8Y_N0oadZkpVl8clnqN~`Q"
    "&nfCB=Bli#hcH$!;H<+b5vgpf6)4=R&a5pkIVd}*gCxtWimigQr6C3=xFjpAnV{3A@})c~_bSIV53$&%dNL0!Y$1FkXePd?=qb0UbEYn;Q7Shj>a5zeo1T2M"
    "rXdQDR<Hl4YNctRR;(f=D5z4bSEhfeyQ{^giMFh*O`fl?_9sCoVjH$6`>Um@S*$F#f~4p&a2_KnHM+H{Rwrbr8Jq*Fek4LPOQV&d5h{GFI3zKuv8a=%VkkGT"
    "lAv{`>Z2v6FQwg~ZXq3^Jt$YC`zdrNkgO=Eu%M(gk0?wkoGVPU&?85oNwYR6Y9z@fRjkx0f2{ANbE#0P`Le64y&{|?2d-kbbEBM~u^K_D1tR63wya>T2Ba6Q"
    "mneE9xvZ449InA0b&k6vFR0`qz^J&WA+&2P@gcM%9<4N@cdYlU=b<_*E-6W)O{T1-PpPJ&hoKBFv9R4QxvM%Vva=Sc4XBl=Q6HJAf2b^|nHh~Mh7${{46QA&"
    "RV5fNrzl>TwyVRQT%DAulBkxnA}9Q*St2zd9yFJv0IH5CxvKpqo2BS1>n9PN^R0xNfuM7%Zy>I!v!<J?+@wR2v7a=pF02PA5+2c|a~STaaIM6o4<m#ygsjml"
    "At~l4Jf>@`aw&!>BrZp)J{{_+v>;t9PO6V2Rj7=qVzbmFMkXjGZ?a1=t|I{@8k@zWx2yxKzN@b*3MBg+OCjEutDu>!1gtb8%bf?a`xWP(0<Cr@+^umiYP6B6"
    "`yN2BZ6BH-qN~0m5T{HhS12v5&?pwG3n)0R_c0|SrmS15S*YBrge7AiH<acq(yCpisT(!3NhKSrJhgDI%%}mZVyDQWD6!zBl_xNg>aYhaYo>Ls>#G(lA+#H;"
    "uBz`PC#qg4xG5sC0VL+BWF7)2lc;SX6tM7%UMr}nKP-}~z9mns78_Wo1hh#f$fSF!!Y2_Vf2ifKYod%LrYK6P&7o4R0IR#J8nC;kz9Z(Dt(?D>{U9JG6|6g~"
    "<uc!_J|LDKC8!v*6s}yXO(}>azA8PbBP9T`ydZn4peF#V#jKC5f-6p}L#ul<RjSRZwx4P#`KnwpAgzrmO0Y>NVyogPuPHYp3aC9MNvxtM^(KFzVHfhKV=P4~"
    "1*}#d(y5WD>6y6<wxso_GARb6Xq`naud1#dFsf*)BPyDtRi^|gfTo13L8$wwZ7jMhpDCy>o2mP$#3)akFDEsvtS1I2`>AOz$tc~SOsmEzDy)L6T(1tN*RU}w"
    "IwifRC@IFDnHwXk#3dZ2_a#*&fgWm{<QV3qm?*I_Y8s%V1S97!a*@KISu%dDkErD&m8?7{GpzKfJ0dPA@E}PgC8G?j6EVE39I<PvjiJOSx*z<cFsVf$gQ=4#"
    "My$H4_$i*Y!YpK_)2vvq3Z-nY8>|7W*eYu@xGPSoiL7cS2dx&TJD({ecC19HX)2&4>8zNg^qY&dCa!+7rmS16St?tc$|e-7VWf8`94G~^St!@2DyR#p8@Q{N"
    "qNkgy-6eFWCMF%FoDsgKgtVY7%BT!D0jRkp*SQg?MHm?w{iataIjcx9ha#+?IjK*pzpAmKQ7g_U0kEGe;;eruUMiES#Hm0gwzS2nPpihKTdR<&@T;(=GbC9q"
    "(x%g@VJOzBS*ckm`ml{EBPj7CbgZMJVx(xG6swRSGO;7811OT7RxpRQcCZntimW6lFDQ$wgQz<->!vxTdaNcV94oA>v#Qr9RVOztSEOaJ2dqM@-mOTo=Q1H4"
    "-mT5AVyb#6HK{=)V<n9n!YHGxWT-o)(5z0fhpvP)51~RHQZaE6+bC12o-7L|Ybnkr`Y2|oV;~zSV>Otqn<L3Fs;dO1G9po{YM<OE=rKSvC@66@B%z$As5o9A"
    "P^)tuk*YhSove5^R468*v#4LFZW-PvsWNmZI<*w5#vJx3!l+9nS*(?*ATYNj5TP=vHm%epJ|(cJSFC2K&8np+TB#MYF{;TX8L^?No)H?XH=s}}ZKYBs6e#zk"
    "vn<x4&8z38^d(O(9I=Ncx~yTFQL303-=9mcEvzbu$EUodm#H8%tuMo@)~FY-9VAK~gB^_=`=iGy<EdvVvM>QM!6Sbs;vcpwjjL9!eX3!tfS{}?;3d(ZDLDEt"
    "44_}B2P7LQS}4RSg_7Z{Mk#(O)g3FjKq_e=2rRgz>m^>WVW;sPnz4GP`JV=tOEx4bwWVpQ*CmjvxT3MFV<~Z{|ElyS9woG~0;wCO{Gs2d4W*~4JhT<2ATY75"
    "pd5*&->5pP9<8G&BQSNTBdZmv9v73KsGBz~aUqi}+oD{n*C{5kfvK@4#i~0ZE~~t%bQ-X!nkjRu+^avBU8Q&_f2c_(^edAv=&Wa|RIJk|L9AOOtDxVwbS0&%"
    "#1<B*S1IbS>a~ujvaB&QF(fG{PbJ!=d?=qXIx1zT|E^xHG$^B}2doPos;prmuBcilGOW8OB&ho-W2zvqr>HEcaje#?n<-eNo2Uk<RH<R8t03kkI;XrRy)d1v"
    "Ybcd638t^Ag{dW^7^f5>$|b$3DkbqUTdC+J$gq*D)}m#tHK@v~1g+w;p{)<Bs+_GVEvoOPv#tTDd8&(|j;kXiL@A>oFRJvUCNajOtSU6DOD2(}0<4>@?5Arm"
    "(V(6Uf~jb&#jH=M2&~Sf)hJb<&MTm)D57vBi>czM61J765hRnV#x4N1Lnu%jk*g)5ovMGP$SN5q2PqAwE+<o?fvIFL9VmaTg{W7t7N{60&aCs5&!z7yFR7HP"
    "jjoa~2^6-g`lG2FcPS1fg%mp{4TIvWV;}>e#4@rp*&tD#n6$&DkSOq^MyL%cJ|Rmj#wl#H$*k$8^)qp;L9Eaz7p#t}AFk6Nouxk^MlldBqpVpniypHg+^G|+"
    "d>*bH-lz(#!Kst5myv-d*r&;>*dt?`4l|h~`6`nlEghyQ4JBtL-l1fmkTn#j1u3i|G$jrwvMH@CU8++t@FRvI45zZUTBp$z&Y*&*IjL+F6Q$3Ub0k`-izwYE"
    "STwk(049m5&otgKA+#YDxFP(jilvXCVJWz#`l@auW2gYEWEo(wSu#DXn5*J686|PDE0eIRf2&|OxUxa2B{GLFbS1*7V<~MZ+#6OKE2LemJE=dZ!>dEBX{JA_"
    "B%vdqOs(RlU8ruU>lrC0ji~^w*{N1BKqxV+!LKZ-&KKmcwyLG3p)Ktw9<7BawV5TQGAS)Do}dURW2Vn7VyX$N=P1Lg*`_)++@n$+J*vp63@AjapRx5NlpQpz"
    "m!R4xN1QFGiL9lnxGhv7RH!Z{eIfB8EvV2iJE`(A!lvCLh$(NhW0|k4TD7Ph%_yHJo20p^5G9<Y8K@JewJ`mqHl=x~1uy$7-l8|AY#<9M`KgeoMW>vv@F)?e"
    "sHx(iJ*$B=1Gr@-*eJm_fvoQ&kSC2LHmDG>x37bzpRsW%EUjOvN*mLq<tfrB6s*Ld+No-$@*Wek|EUnLag}B&v@-Rn)~Splj44f_kttuO1Fh&TMXVkuZM1Es"
    "LnUgdv8<aX(UGa5EhRrFtuv^#YNVVnUaLH<12ep>xTqeV8mk7aZ>D!HJFM;~FrqXjIVm@&I5Ib@pfUL+^Q4%fA*p+&U93f|PA?9pMyKzm-mEtp*`*&Yh9(y^"
    "9jWQ2EUcz4SRFO0p|nsdogq4+_p03{cO)aGva6XJ0x(^z*{dw97%v8);xW^!OCty%DJ5E{5-BOQ38;;%5hur_9-}>@xU9dc;3ng<d947Xt09r43$sPE1T=%H"
    "d9d}Sb*jT9{;Wx=8>|Q_*eO1&KPcxU93>wsrw}+U8YSc?w<p>lSeJVum#9jn&!}#!h$g!%v8vUmcBcg)Z73}$vZ>*zIWSJ0J*(%NO{hF9|07AKswEO8+^7Gp"
    "rKr2Ba;u*h9w;L*imQ#OZmI9A1Sc{di?N!SP%e6{lpF}EZLCe5PaXoR3N!K^DH(z(f34uEDy#{qrYQ?8tE7P_a;GgUizrGbG%6!0#UYp};i<=^4kXhmn4Iye"
    "bF?w5gd={b@uVa%NHXdr4<+L!wX1Bbx*}>Vp(A{$nWRxCzN*G0dZIR@4y|IcqN^XSuB+Ojo~5>(iKcq35U%i@39B?D@hHX}6RLx#l_-U*0UH~rmaD?34>XM~"
    "KAJeBxFW`?cqaZL{wQxCIjml+(5ty9&#QW>C#vnQOeU|a?yP8>46c=`T&&6{#44YpLmrVRWt%=JB(OCqHl>lQucZ2@Q7JgEl@rXEkD`$&>7kG#lpm=b1F%>k"
    "@g`xYq9?7XB&=W@@HA4ZZX_-#Eu{ygav&Nmr>Wtu#wmUx`y#q9MyGzMe5M~F#Uh)jY$#+Xsh5H%K_*Bkml_VNJ}3aFOfIdlc_|W{?5VpbN+;4Ng{5tzgdX#$"
    "w4i<+r5nh!VXX43ULq*2*QH&s_^bt~`>L@tgD-2TBemWpUaBIgYnvh}OQ)zH<SBKme<~m#Q>+*y>M)Ke8!A~Lkt}(rQ><{Pn5ns_V5*s<4;e)*HYC}oCbDfF"
    "A}9*6VIW+gl%)NuKC9BKo~yyIdm&^jK&tC0(6eW)%B(yna;XZY<EbMlL7ZJE6f1zIAE-L5V=#3pTr^M*BqUZQ#Sbf%kfNBZ2{XQ>m!-=f-l*fMZy~-mN+rV|"
    "cqmRNb*G}VTquvIx-mW{q#pt!IISqG)+Y0$C8ANGIj-9wqpSs`A~f8y@GnWIz^9Waf}w<{O|84E&mGC4)~qZcP#lP~Rh6Nv5vl2|aI7D)7p1`*Sgap46D^CW"
    "1+kbVf~!3wgQz_${3l(kx+B!3d!}xvjHWRk!z8vO(I-C`oiMzsMj<{X{3gn%v!snK6r8`UGbaHoDkQ(C;HjrC9jHkvldPDmT@Q^Uo~16c=BQvYkCHniUa~{1"
    "w;V<&II7^O)26R81}TuN0j_?fZK_(W(lA}CmoUDugRYFJe=4P^NF79{3#K3{kB{c5DXi3})T;3+VJ8SRQ7UvSq$zoy&8n9YA1WN36)5y3t(w)U0Vq?XWg%Op"
    "<Sp`{q^yA{JubnczcEj&QY0{}wX096eklhscOprtSEW5E(ySve^P#pVASvc3c_&mS0w{E#%L5uSp)s8(aI_nn8?2_LNhsQ>(W|1X<EcC-WvH&D!Xv(`M6EU{"
    "%c?=Aw=C<ZfgB|#1EQg-sjO+MN33fo6e@wLxiw#vf+;F8hp0p)87l~x>8F?`h^|MlLake(IH{_nq_M~<u&S1=rY6&<tE{mu4I*1CP^^-r(x_V>wx?XIYB4XZ"
    "1uOz4GNEXv`6#8OzbC}10w_PKtEwoeQz`BoqNh_Z1gl#qXC8;JY^y`9!88IUznB>)(IhRY6R85MEv0&><g~6R?W!CoR;@QJ*DVH}cp=XzH?89%8Y8foj+UIB"
    "J0$a=UY@0^j3m#Y%ATw*h$;{=?4xk0ZKzu?1hCSfWHX+yovh6XejyB|M6A0eBC1>+rmD=S-mBNFavqE>&M3*NzA03pyQy<3{-Cj>U!h;A(kzZHx}W`@h_U1#"
    "p{Q%M-5w&U1}uu6AglYViK&n-b|h`C@T2IgV61eh+bDi0^C!BgAgea2HLMh?z#sgo(yH1ZjH!U903npCM;_X%E-2xwFrrqTFdovS{HN=sk(U{uf)!V=x~!-$"
    "IH@qH7NTCQG@V1GMX?>MJ|>^5Y^fHV&>$10v8(5#e>7a9PNk2hj<3_U{j&3;{3q<HPL(hzS&@0DHmk;}3@QjH`X|aNurM2`pQPHbR4G{*udEm(C9c&i;4reC"
    "WUlBaE};@B6(w{jOQ+nfiKud|3!iMPwI+0;#H|=67p5DmrY|(A4y&!KmnfU6jHKtMzZ|rr9IMzH-7T`M*QB~F;H%240joJFkR+R|W2QeaHLQKHCafPNkg>t0"
    "`lxuRtF67PGpWq1oTYFjFssU{f1{|VmZe#(B_-de&aKWOE1$$CjvG6zfik6}(k#NO0iA-Q{HNU*i>$jS#U|LHohcWqD5zc~yfd1obf{^e_^dA~pdAvSn~r{^"
    "1h5w=D5YK~N3U)wqb2gCX{=`;rz1uv#+-N}My#2rC7?kfEGca*3$psC%ppFl&>fN~Fe*-|kfchk6|X0#fT<!X6{^-KD<g~~x2fZ<NFfy=#3;EZ!>RZh2C`kO"
    "CZ$84fr3}2+p6Fpa3`Ls)T|<{R;o3vDk#UNgeqCAJ)^lPPN<3|i7Iy`TB;YP+9u1ayB)o%SSUjzCnCqM60HIxpeD;H`=@{^x+uD+2&j@Nj3mjcud9rurX$uM"
    "@+g)kcAYJ)$|#Vi%C2ReoFuoPUL4UGQY8|v_oe$QEu1c_0vsl+U?*T93n+c0-W>NFE3K*{nIgz2f2nb)jVtpY&8!qD>L3QL^qsJyLn>vgo}>S%C##k(t|$wX"
    "uO=HL>m+EeYbyvTfUF@knI;%4m8%{mW399=fG{wSEiT%yu%qKA?5g6Zl`4g*EhaoDKcy@pS)e_&v@uRE&7sn$x-4?4ekwJnwWoI{f+z!-11H|AWhm|?wX*rF"
    "S*(_`<f*N!svO#)2&|tWYqC`@GbZA+g{Co(VYM-^p{C#@>!m`ixF(S@@|XUY$SBFF-JYZ;i?j40H8cAoGOS*vX&t(#$r{(CH#8EdA1rSvzpF>A+ojGd8J-KO"
    "a;bYJSEvBBNtc=>RWkUF3LRpo3#-+uQ>wSD4kVEx=P(SF_N$g0T{E99DzW9Pl%8QF%%^y#FQ#Lyb0PJpqnw+p8J}Mr+MVPj52**J%%OItRUQwmH?NhcUMssM"
    "1faR0Xs7C_AFS3U$0ZP}#G@D`lBlSqDWKc0VJx~VyR7IbKr5{i5T-e&6Rm?L)~K?u_@{%RIUYwSZ!7jB<S9Y1bg3w+WTtwkwj#+W3@me{I;ox=Ybuu?{;XH7"
    "-6q|irKWDGA*lPXhZr!d#THbgZ6!e{t*QR03ny8mi>DJS+$cE{l_^c32rdF4E}tPM7OdQ->=*+G+^K4$Un;;Q;3+kv0jvrr5G8f0J*i`uMx@=WjHHPq?Hvs&"
    "U@J42IjSQl51d&ju&iCCM6B4Qq^$v|X{1G`5TlG94Xh8XRw#ckL8U|{7b(Rmw5nh*pQ>S|o~je5N3z15jWL!lKBNMrSSO377pny(Ijnvt#3oBAe<t-OjvzXz"
    "Z6;x<z^(ZqQ>u5Xh^m3AN+}(z>Zw^QkR2o{6|WMkjI7PHDJ9t|G%?91xT)H#yD)GeBq<0pA}LI(RIWFxEGbN?kF4dX;Ep7&-II)@Od@BTJ*|7H53l|yS1o;}"
    "j-|IJ2Pk~3z@@8{!!H=9@Te-N+of=(l_vo%Af-$zXC$yACac>qX&r<oX|8h=RVLLY1t{<&5TRD7l&EB&jH#`u`W3q<kP@=Au(HP@p{lkfpDV_vf*YYSNf-sI"
    "d8GO!!zBeN8Z3+`Dk*fR0~v}lM+c>;|EakyE-+lBeYANX;;cBSk);?dBdPc+-Kq(!LZWu3cdEj!*)Ik*Q6|G2L9LIfS0q^;fTe+_#ie{E>nd8T<*S(<5UEG2"
    "P#+Gm6e30*5iEkNx2sqwDXyq3a;l3haje6YUoeWV6`fcp-zf8}a;!43BPAQC{i$~;OQ{Vf!YofDcA~Q`WUHQ`GAb6OTq>$5_cooL2CM9+hav?i;;bAoIH?^o"
    "zNs}Lo+8k)>7ER!3pIYDdnnnTt|ogYVv|0o5}auj{42F65UTkpAE<7#E~xOMJS9gd%&qvW)1qoHji;8T*Qh=sVX8s0%PtnBmZq(;K_#sqBB%HuvZMj5jViGj"
    "8Zl|Ch^)q(Y$(DFd7}=f<ETHYVV$oh@vJ_v?KH+I=qa|T>ZUQNf~)<j$f$v;0w#j4VH&2ck){Hlhp)0JI;puX7OG>UAt{uk%BaGn7cK;`ORe9uE3GFE5iz{5"
    "d!H1YLyj@4U#VZVxu%>bL8^Hwd>?fvdZpPWK(V*3Wuzshx)ZV}zN%HHDmK9>6e%Jg8yjn>t0)F2UMTmolci{@bg3nxKqLexTCoTw>L(njG?arVmZ8`vB`EG4"
    "g)lZIW~Yaqcc;InAu#_Ke;U82>YyT|+oKb)<*Y&}Q>KI@fTLP1TBz`%W+<tyWrZ22Q>EssDXi?ROfe2C;wzo3->e2CPa`IxqpC_EZ>wA(A1Yj@QK6?KNGj>5"
    "p`Cv!0xqbf)2u<N2B@PV-zlH2G9ND)ZYp>nhpPjp!6XbV8L0HDKC18@R;nDRy)A;Sf~-_4JSG_@qA)|POex8xTdL?GWuZzZ_N(x#4y-OEHmO6P=%n1LrI@s^"
    "u%RoS-X-Fl!zUmqHZ6cD5U0|p93bZ;6DcN~L8QhaA}J%K|C@gpd#p;RGpxg$N-Dgp-l=G;!6^ry)2ZjI=93<&*(qF^D=Y4;7$el5iKgs>;i&j1ZKrmsP$!P5"
    "U8$X?qO3NmMKge;QLL;q0jT>YbEYjQtg!bh-Yq4pJDy>q^CqI9AFV%`)T_iRN+sB=;VI&(oFt(#rYy%Yj;MDdG^Y5eUnk3>fg*{k`m0N=@2E&C9F4H4p0T;E"
    "R38m2t*LgWc`F93Xrw%-)h>}NPN`_AdZ-SpDKo>NDI5==Xs0Tm)~I(Vf~jF7(59ZI%Bysw2(iZ`ORB;h)gU{ndK~H`@14#lRx~fDB%@R*1gYbrzo2ofbEu)R"
    "2oWG9!4-QYX{RrwxG(l8&8xqxof#~vbE>r{$euhZ={2GrVX1<vd#rA-_$VQuKqp?O*sR8*1S5|oKC3jWcPJt#Oq>!hB&#^88?1CK%cTA*+9)-c(y1Rd`?4=9"
    "K{#0~Iiy0VZzOFf8!8p7Hl3-dC@S-z@2POD`m9qP-lpg!fF}K@oT5S_Q>dt_t|G!JOQg~(#;ifBg|*-+m!>baKc&Hx(W!nY-KmBqXRODn7M3-%EhxLJkGAj{"
    "8mdOBAgnGZ7%7D`04F}I!l}b2Po#^g%db2q?yAtCP?sR3<S4wXF{G*?mM>GP9jK(MC8Dk<G^}>0ZzRt&M<op^uBc74VktbV_%e&DdZ-wws-P|@j;NBWVV|%a"
    "2sh6q5vrM{>Zty=JhI9ueJaiw3YZ$K;jDwHD5yHB->f7mLK$VGnXMD8JE*3sQLNZ3W~mJ+&aqmoqO8@YX)wi<sH|ZkJtL~7?yAozfUEE&Rjom-`5F1IM<~~@"
    "@u>e98K;0G-Jl31*`gmH?Iu7dSSz}%GAe$Ow=mJD1gkEx2chF7@T=UY2Bcjh#jFZ3XsahI$d8FAzqeek@1zK<f2?sPqNV|{-=yuP1}X-ul_`cPR-K<FBPFz|"
    "{;aR8z?Cf_D=H!*RIJRZBCWC{?Wx?X*cGxY=%e^9d?>xAt}C}L5GXsU|E=vE6CuN^&!}Z41+CMn)+pX4Y_dcmX(T<VCoev;S1wbW%_wNCCoJlW7@0*aX{oZQ"
    "u&M^A0;}_*3axV}yR7Lq5~onBIH;qm0kN<(&#q`Fv@RB@n5j^#9<3ps5GPfwN~%<zwV6^L=&bLN>#w*e*{q?Z*`<f21}3p5hpJ?uU7@w8{va2x<|jBElrUkN"
    "T_lM!B%)8K_9`SPo}~_==rJs-X{BT>#w7kKXQ*hPudHXRcdDr$RVjZoKb{$^5}-+};3;t>$TZEXUNN+)Y?-7W6{NJKdL$kxOQ|2G(j`b2Q6x+y*CpL95v#*7"
    "S*%f{5GnUG=B$(_6Em}#lBG8#yq%Pw(Itwj9ju|KA1o0lg{l9mlcuRKTQO!Sou_)653ErkgR49zQz=}if2iA)*c{R^EgT3aMJc>0kf=JYWvjBPjHvf8+_T*%"
    "uQTB*%B0Y&ETh3J!lwzaRjY%k5Gik*5hFG&NGo|RKpa7+doUg(b*03tbE-`h@vNJue;imZEGUR5ohC7*fh0*F7N(G;vaEupz9yBd!z(DIc%_-HY$%JQ2CkSX"
    "44(e0S1X^Xa3M-FB`NVH>X}BP7bR^ZrJH~rCo-}pu%%R*)f||lXqsrOow3rOTB_?R-6b2TBdjbW`5~nuS`}s{$EzJR>#Wi!Rx!=0$fs12QlpxzPOWyVRH<>S"
    "b23dR5UV$=uP#0#lc;JPzO2V3VVuXKhANXZ#i*w!87P;cl_&`=ftV4bA*R!``6{OzZmMaaE2vqm2Q!SI$Fl)4gR8)(YOMUI?yGgHC94AwswpZW-XnrBDXo|="
    "lb|%IB{oQ+8l{q{7#j1Y%c$_I3MsZX9VP>uKQ;oV)vPBpK&1?n>MYc%wk58mFQ}#^e<#hZfg|i6i7hUu7agjca;X5V(;p|Xy{Mw3b)ah^%B!j=Za0XXnkzG~"
    "C8yJ?P@_Mpji?>0KP^ig4y-Vx`J^1HSSnAjva6*v-V=JI*Q@WVsHI{eh%&UE&mLV8<0ZQ*=Liq1{Gu+Z`ZrgsoDu1&NTdC+2sQm1Vx~T<T&?9N6eL8np_m=0"
    "<fbRANUTIMma)gFA*w>GWhneC1gD3nf-v2%Vl4xr4KO1zNh{Q+2qS$W{-~?379_x`ima9@{;aqu(k#NLwWwUIU@(%QSEfOfVkLzsJ(iEIO(&Wb=p+fI%`{%D"
    "T&64>8l2s%9V!7NPO5aQMJ`UT1gzSuKPnljo39S8C#$C<>8hcg?5vb5${$4_tgHtq7oD7@ue30r?Va~0UaU~1N2t1{2`Ri0GA+=krlcJoTc7x=#hn=_RGwca"
    "jwyW+53E48Ju1Gc`ZU@q;VF@<#UD~6Ijr<3@~g`kSTtiNh^3gFD5qhdR4<*XO&)fsoUQPz-Ky%Xb)Nw#9U}4~T&#7m)2JOND;}S+6dbXt{i_J6#;WfzRI!98"
    "sH>?Z1}7J&G9=xsHmUWeUa5DhdML;!Jg7<><}!vX2dhe^0i1iQf+F*(I3~WQNUV~tbRAHg%qgd-5U*pbd8k>kxuim<t0^<9%N{tb2D4u+L7*a`!KLjWp0vuW"
    "$|x+Ld8Em#P$RJ}D6RM>5T=frT$vuF|1;t#5T+He$*o-;ZK<^+IiYc=FEp4Wo+&M&k|>O&(Wf~w;UYyW5+SFhl$>9uEu-+L#H~~*J{+eUvL*bey&?6f1gx8?"
    "MKE5fLae>0zbN3dNh?bsNun^OGAC0hLM`$j?kKe<n<N7uqp8)b^`CvJR;Ht>wx~|8=ctP)kE;?eL#<e-swHfwL7F5WnirLp^r}>&cC5sni>b7$4Iv+>UM~l&"
    "4ye_rVxr`oyr|)+*sAs@At|<$QmMZrX(EFv;;?nEg`u^sTBvHQWv-&D(X5ai)3AT6PAC~Ab18GAMzlGtekqcWzN8<mFs#=yRwtdL4z3Wa@0TMe>ntmyzo?|J"
    "b|{Cc#-TAIR}Uwu9W!pEbfk`}ORU|Qv8vrG{i(w)JSb<aUM3Z?NGf8gdbN|O7^wT9vl{cJys8GRf2`Q0W354@F)6OBGM<XEl(AhUF{<wpccxUWVyTg<zbb_y"
    "Iw?9Tj~Y$1JS9=4111fzyeci9tfv$u6s!iYt1_G$Rkj4LVW)-_$|X}NovK?X*PbY=;;9I&uOaNP4>dS0M-v7r7cFEeKcVcX&#CI68ml#^l%!R#Ag$9WOta{!"
    "m8d8*a2T1W94SYrVXRZA4KiA>d8i+&Xsq2ThB42s@}709&M4=mt0|SX39Ke4aIEI18K@s9s<M!&M5Pa$V5;*Zq$u00zodw)AT-?@bezqpd!{j}8?B76qaxuj"
    "gQ|xmP^w=fSga(V4KiS<LMOPZcco9Bt0WJs*r_d~8m@AxQm6W-11?vweKj8`J0kp@Z=G}~d?=u@!6P^%3#Y0n@2sk#4zs<f`z2<xyQ|8!imTtGRG<T~^D;9l"
    "inEzA&?MxX+^U)+8={J@)1TlZWvW-A<`j`Cd9Dwp<R?EW`7~@QG^?2<2ck_Wk*TPqx|klT2&yeC^f3ObYpminl_s;PS0Z61?5ho}{xo>C4W^(njI1>#j5JiR"
    "#jM$<v8<%3nJ4Zu<ss6lNvvC^x~yxMLNo}gFR{5GLnmRY&neR<;;6TifuJiYV5S-=Jflvie5>X$ttLV(zNeF&awo+sD62HAudM&6QLH7bimX>EtgN3KN*{8l"
    "9lOk^MJcAMyD}{-p*CwEIIJ!xH=%Z_5-cw?TBeE~w3MBt*QL**VXn@r$*ZN56_mlONs9p~*{l|@S1o|1Ybfog8=AwLB&8@Lbg8haajQ5Q|EbBTAFQ$`r=)wP"
    "zaS>7k*IPgd8%6^u&ZCIP9dtT6(`23Rv-$T{4hl%3L=au!W~&9)u(<P)2W55D=%}VBq#==JFB0i)GvOb2d!wWFDZU01F9SxSR1^lS*)WeubK~}<EekE3?wfl"
    "NGXY*0Vt9vMXKE=*dTtPoSMd{g{S?cA}GYHs-@&A+Nt9zU#l@I=pz}N(5PZ7>?h3{PppTeLMR0!_9PXoXR%%%0<1Eq;wXu-P^#3cry%jE=%h&?k|;bdWF<eW"
    "eyQlA<|x@Q)rpy`XBA_v9w^i&<DR;!=&B>ExvYGsmMhgHEu$``hN$POw<!iFT_8Fk38tzfktkWP@~4Ee<tMYBrzy;*Q>;L!UnF8B46O;KJt#CTM6B1Q6f6a)"
    "m?gEZL95-WU>S-i6s@r-5-L2eF(#Zct|jECi=dOQfgzWy2(3`4Jf7jEL#t4!5v@6?Nt>ak7%Xk5#U#g`za=lFjVAq}Ehh1vxF(UI1}BFlbf#yi_^1gZq^h?t"
    "cC4eJ_$J9Nz8=-BMy}zfA0)z{eyR~A7pY{VHz?O8GOqL{(WddMajt)@OfFU@F(lZlVkTuMx0}DG2_fqys-zGo?5ifQffXhx(x%$DNg_2Hua?TFk)^3J3$`^W"
    "7BE~YU7_Qi`zQA)v8-*OBM>Mhj-%Hoz^t+@gf3vOXec49IH*3MNhYDGOQ+7LcqPZBaUW46;H%=QUbOQfJ|{!6)2C^yGpDSm7AuD-OSDWfA|fWNVXT29Yqm(H"
    "8LUz$Osp9wlNgw><tP2C^`=LniK0)XS}`Cfq^h*5q^2gT1gT7<=a}Cim?Y?@Z7kavWvOkYORCK!Mx_ELQ6QwKiYBJ3y{la(F0}Y5(;$4S86XrR?yTS`;jFG7"
    "sVz3Eml+AAYbRi|P_ptV%capF>#0AXQmnrsWvo=GVXPahx~CtfbF6wOf+YQ|$E&!g$tk5FC9w4~(WnS1$th$f)vQ#kGAH7xS*87{fs8h!jj4yBKqRuD0J99U"
    "PpZWv=^@}L@h969<|%+A<)kUBbgKs*?5mBeyQ;jRcqweHo~$jU4y)Lso+$gPYqLbM9Ib({&?M}rxV6Er!Wd{K>L{)!ovc(gIH$5DCa!a!B_=l{c&pALwJ!gz"
    "!lyl@h@t!-w3sm|Hy|`9l%z<a@1@`;Z>110Hmn>gH>h`=Hmwny*_@=OGqlYnQ=_D%8mV@vOsS@*RUTO?BP=}`xguz+<t<R9<f{=UaTwjEtgW%7pdbCQAEbz^"
    "FRVl;T&B>f2P|hGbE_pSPn<lQUaK4-6sAWpe=kTX6SPFJ)t1_;EU6YIEhsvz&m~T(8Yh${u&Q~le=}$=r=*xDD64&@b|Q%&;Ut5s>!1o3PbtJK-Ky)VW+Eb$"
    "j3?zR!zlfz+AyN1T&!-YuQ02yFsBqIp(NKR;V|;3+MIcyL?K_3lASFwP9S-#e<emLyr@Vf3Na}o8?N`OAu2$rX)2_xE}`Y4axZnP;;gVJTp-n~b|`kBoTZnj"
    "i=_gqW~|__JSl6ZtTJM!O`YnXMko}maj1bQK`Oi`6sa{NHYl2@6QstPgQ?b|5vz(H>YVr}KOQ%!jws_Okr+uP<|eSQl&!|8MWabCHLFlFN~px7LZ`*CIxkAC"
    ")G>yz$s7cuqpWbK{HkrMx2O@Vx2lw^c&KQz<0>1hk*Im95vo`egc-Og`l2o*ysT)XL9K_X;2|fdVzG}R(W)V|xvMOy;V$hd>#Xl3e5~B45Up1z3as*=V5UW_"
    "(X0F)f2y3P=A@pmNhW8Yp{3%b4XIA1@GNs6<Sh-Z3@7EKk0slbWvSn)BrK+>geeuJA1QRIq^v?HfT~z4@}e3kdLSw<W)!F+c_O<jjw!Jt!=oN3L>2}tRHz`K"
    "oFSqp^Q&|!>Mlnv39ZPU6|9b^T&Rp7z^QO4BdnRMC#(*r|ECKtcQk*glN|LcNh+o>^{Ahz+o*D;;5L^hDYz}Loh70uHKm0t1gAf*g{*+7LMel!>Zu{LDjrR="
    "0IQ&@of0vh#i@NLU#PLDwXFTCKrIw3xF_W(h%}rbk18K9{;K|`9VJ4c$f#tedZ#k2XQ~l1=d0YPt0*8OK&*``q^f8r{hOV%tEio$6P<1*)vPzGJgR@5_$<Y%"
    "1SU?LJgfRArKA-l;;b&4sjJbXt0gKI@usXOE33Mzu&7cg7^)jFZK?sQjy1TRU!6&+u&e#46etLvT_?z@ySVx!ho>i}E~rQ|RyIj0tEqM-%A?2}2BVv@464DT"
    "h9n%R@+h)2+bSL;NvujPBdcmN5v(U69jTDDu`)&=>@h(u2P>MSE-36JC#>D9cqa?3ovd`M4=FUP^)MAJ5*{n2mn=^wN*>*(lqp22Dy$l;+o-&+eyW_TA~TvG"
    "KdYr4V<BT9vM9@}Bq*$<N;7ROd#Uvzf2hJF3o}d~Ll}K1@uzUAnk6{4Q>k94Lmn3;W|fklpCB`-pD@uY;V4?A46BN%*{Vt*H82z=cdE7}up4-)1*PRKjH>ml"
    "5~a$dYb6UDe;)FyY%=VuR;rY&KB-Y9`jzymwX9YbwJa+oHLK*S*`--7k{vcFU#3c`o~q2K9HaWKu&M^FmL`2C9;rYvXtdQP)|QI5TPbohHmUO~Ijq06@-l0y"
    "b~AXer!2K74yYX|;jB2K<tecv5+GctysQi`hN7IN86q7i)iS}Upd3Y{tf+aZM6J~<o2NE7xT=1q9FJHijVaYNZYIa9{*;@a-j9^1SgdWZsTS2R`l&Z9V=(lv"
    ")Tu2fWu#!DbE}#yhN6e3jw?u|(VictgtZPK__W#}o250Pfhqy5(4F6&kgVjaJ}2uUn<&;K{E%8H39QI4R3Wsi6|7)0Qmja#BsPs4CLT^3AE?48^rR-MFentH"
    "Y9m#u8zvE_Q!g1b<TZY*f~4=P`K`4mS*4UPKqq;vPaEJTqa?#KC$?`YAF9x`Ehpi({G0$QP_Qs6D>B|9aWovWEu`x!o+<99lprFcg)FO>46M^8uqJ-3xUl~>"
    "R4O<oUN#h=1|>8l=qL>=Pbs;i$|3(YvZxOnC$I6V6s?K3@gShAy0?t0BcsPEEI1P}ODPPv0ja*A=B`hx3LH)vJ*hXOpsIi-mZk(K#~os*KOI&o#yRk)j5M>f"
    "Ya$LU45sI)$0DC68n`p2up3AwG9NZA(yA9W^Q7*x`XkS%ccwNtk0VB}S-F0sG@k9Mcd3&cFruL-SRUuBRxAgpU?i-ZHa8Tv6E{bt&Z%^({;KULq^vJHVytW("
    "wkUO-;G~$eygb1qMJt9d8mLD$$0)-p>!Reji@Rr-!?Tz?f}%aGB&;H!=_zI;^c{4mAEPiLQ7h6pM>@tbzbKlLm$z)FK$QL|uAhIW45?Y4A19@_P$N_-3n2U{"
    "-l2FksEx8Aay9rRlPUhJ$|o2x;3)+*uPCr3d^oVI#wKbM<0-|c^Q-+hNUDsfdntvhL8PIo-?WJ;fF_5mG^?d0(W+x6FQ|YgVY(VA6r~L(tRWYyp&d!P3nz&;"
    "pcAyH6(-dsPbuE51-bt!$e;ooU8<9;E2wa&5hkQ5=RAxd1ERaAMYlgX#=4HAUMO{>AFNoK8>t?*+b9Dn<*Z33iYlr!6Rf_eZ>l@Dsh*m+E~UMzrm(gxD={)7"
    "g)}*|lcz(ak*hB(u%KL?3oSCFADFlx>8fThfwE^e(<6bRU^nNdHmyJ;$Pg$Vo11g3wJ3Qw8L4QY(5*eE5v-uNz$HW?XSmfGOemzR5I0CJ)T{`$jTl6x5U{>1"
    "bF34iimG-eR-~OS4i&Gbk*K$!>?sNzoj7+PyfF%_f+Ve<mY{E=J1Ly1jJPu?z9a)GN*&g$U?~PPxhDOyf2k=ccA)z=>ytmOdbb*?lBy-AV<!?VQ>vJ&DXQ?S"
    "s;q^ez@!VKgg9HY+%wFi?V1Oo9Ib;NYN#GMoU1)1(5Vg~D6GA$H8jYogQc`2W~&%7yC`=lhpb#Lq^!FoxvN1fz9{?}t*l9`O)55}2b=>Y3#B3)))vz?k~GpS"
    "TdD}Fl(3#Az^dsg%qTi3?xC2c8Y7S;A)(l#88r5;u^T@w%9*~Purw*Ek|OCI8nNIkxEs)>2&z`B2QpHy<f((I+N_=&xTmtXh^oLQV5sD)oG5K1%B)qZueJOz"
    "n-{*Jj3h*-$)~WapEPhJsUQj`upFiwgsaoHNvKgR%_W<oOeYYr$*Eo&b2C0Ed?{b5I;udd<|;y|Xeg&Dy)X-?W~v&i)~g&Xp0l5;v?ZdYzO7j(v!i3On<>nw"
    "S*&s^2&e?Sj3*T;T&*=ZQmB$S!6ly@Sg#$nDYOw8Otv~YQ>L`1qpUD2HKdLwcB;*&psS1~bE%k&7CA#ToTtqx9JsTiO(pT0sjNmUQ>yu__pH0O3n{~%1~oIM"
    "R;uJS0j(P;1g@N{XR0qGPO?C^x2i@px~kbDaX447IijngZ7B(()vL`e-W3|9sGPE-0Vh-?&a*_UtDi<N7OW#A`l=qG#3&#f&$D+a&nZBmd7-o|gDO<HU?P$>"
    "Gbn*6>#RS#P8I>K!ZAIr`lm6hCa5MXNGOD?xvV;+Z#Zcu%&7jFz`Ptftg(xvbE*g_Wv-bc)*uisXRDv9TCHj;jVfTe&pb4&)TbXh?kHM0)h0-+;;aX`AH2Y-"
    "R=ZL?x2&`#lBu~KYOE!tQ6n&)Kc@y71g$7KQawGm_Mjpkm$u0$xTC<N3Z3O7T&z#8>?B~i;;gi)<u!e!{U|y({id)O>N?Y<MW|>iWxAxNZmcIfB&^dY9yn*O"
    "ry*dZOR0;gU8*KDAuJlK2r8(md>^frLb+wFfw^?9(Ign22_DOu!YC~zmN>(vvMh6~O{~kScqV|klp9Do%BgFph^Ilffu<L$Pbd_WC9IIDt12WaZl$ZNeWGrs"
    "?K%Xf&ZNvBfw2BCLA=(i0j)rhda56)qpR$<_Z2*<ogl=c@T-3(ld?Cg>m}SWK`2SEBPN!hSFq4F0yRsj7_s-YhASYYa-iFwm95CG9;jX+fvnD~!>r*YO0EUB"
    "kSb`ZV>ODbWh05L`Kk2|b*O!-JEy*{p`z6snk2}u@u&+mCaq+w2DK!tNT-Dn8@3C!H7Nb1{h#71IW6C(E~q!AQ7QSUcq)Fh7c4oa7!^UL_b7U&<}eGL%eU+%"
    "Nt{wCPOXk8#UnZ*Zm0FET`26Q_N8+y3ak(^<*O64s3pH9J*C7b+pNs2fVPmMvZz!j51Yd++ZlA7Xr<pE<FSFP_b0<9T{6(G!ZSy#z$neE!6!v1SgfkDZ>v2h"
    "f|2H|Xqu0-ORiC;OCWVHqN;|jFrx9STCr298M0Wa=nXfq;Gwr7aUU?ILzu*^iL6$rxT@Wya;I9duQ1`Rc&Z>I8?_rG*{D;gv8!hpnjBNE!z?7V=BV=~;INvm"
    "WvTn6v#75nfHDOtho{!5JG6_nf+$TfZmEi=2C~?%u&V&A^sB2Wk*ngcW337$e;_2Q2rAC3*0R;8tFlY1o~Ng%ag>3jqAB<&H8d}upe)ax{HSoKilcR~IVXiE"
    "W2p%zbR@F0cC1h)nYHF9rm8R-45hy*7AIvXz^t7i2^{&UA}RK%(yT7H2B__#Nv0I7m8j#Y^p!p$=cvFZ94c5TCMUHrJh}&_yR3G!)~AFbho%%Ggr|tGT`&Hn"
    "AvCbF7L(JZjVw+p60F*<Cn>C?vLf>(|EoDHkFBh!Vxak?FfAyjji?PDb0%CC5vYi%=p~jeajf;CTdwV_;H;J?s-I=5ldZw2@RjJHSS~*_ajP}6VkNPpGch8t"
    "wV$jV^eVHdrz=pY8Y!8n5FaNc5uO7g%(P&qRWMqpZYzl@9IF(ppRCCsP_S+#8m-lgfU3oxGbBzlCMiy@S*qNp#~#-%EGpZs^0h*%UaV@WT`0gHhO03taikNd"
    "uPrty>#Xmm$TIh#n=D}=B`KaJR<4X7aw~tZ*rW%pBB*OD{HAiVX*CER$Etv{K&7%S0V;^7Jgs~zzO5dow6I?=2Ptf$9-+;si!4c}O{+~Dx*fo&p{CR}@+<tP"
    "_a02BbhJw>e;5)hGbY?9q#|Lk?j`Ux8z=QD+8tG|BMu~}Ppsl8{x2}7z$L({3$$#ZO|2d=PXeu|{I4IZ{ifTfNvvC?86?fAQ>(tD|E*0X&!onzg|b$c7c%ZJ"
    "6Rd@+lq29IY^>R&5;V!5Wvh0oj;f+0TBN<S2%iEl_Lokj6RR6B^ClH0dNy>YP^20wF(~{aK_s0cfh1(9>a?+}2&ylwtg;j*F16yK*_<3F;+lx8Td2UWiJNX7"
    "CajU9SS)lPuPZyOb1I3ZNUP+kPo9ja1|~eIjT$nKxh&x(SgKg4$|wUUh@)OBYN*1bVW~H&!6+}PwyDq|1S!9(@2Qh31*o4WKPrYGt|_D<At<N<DJBmjHz?Yx"
    "9;eHw#-%Z%U@3$qrKk?6AS(u>r5!*fVWMIss;By<8LYOc4y=$X#;6!8^(dMv1gN#6r>iQgyQdr{K&!i`)u~6Egc#c;yc?e>Lmn!g)~PC{yQu6ecc}|0b*ibJ"
    ">?WowkszF`pe7v-BPp0G*`g7u#3E*^U#p6%f+ck-1}urFD<T0MX(rn&C88s$pDR|P3#>{al&gg-$*ZiZimZ*N;jR6&5iXCYX{iG<n5N$@D=9pm#jr`C+O+Kz"
    "ZM4)ITB;YRhO1(rW-0%o*eUL;wkVpb`6802wlM^_*C~xAX}EhSgej7%n<)S%-lbS6J*uO(x+zAj<fJLCI;SBm;3RS=us6D<CaowS6}C~gE+;=Tey9Z}j<p@F"
    "R;#b6iK^x)ucxcBRICN8X&NZ4vMD31XR>9iaIgohFs5m#n<>4d%&E1eMm0Ms5~!RhVyY~j1*%-Mo~hw9hNOWd=cgjJ%qJ?XTrCi*3@YZS$tusHNudWBtR&Z{"
    "lC(9B!6*|b;<Y5SbhM5rt|=;?E~JX6aTb}Ue5~&gFrbyDf~7AhT&%dO0<9S|Jf~c;jirw%psA5DQ8kaNlCQg`K%87FAEEdx?Wkm@3n~R9W28YMHm$a`>?u~T"
    "jx5Bicrb9RW+eZtG^*q(5GK7T^Q@>R9ISk*{ws#8TdUqJ7p7sTg|NV+v#fQX;wVBY%_2rINv&I-B_xQh8!X7IN}-e|6)2*r(4;mj)S+9Y#3Az{Ni-CvC#0&c"
    "SuB|={Hq$L5~@Tj$t_5&Whs`aA}Fq%KBx9IE-c8h+MeE{mZ?24y(Ap55Ve7>1*dH#gCl*S<)l*_6`sVUH?5B+0w~R=$uKFip)l^Fh#~r{&Zy?4^CMF%B&<8D"
    "U8_o^jju5*>9)ry#Hwbj0;Es0!>s=$(54zUs5N}0+Y{HfcqWZ1W~r&FIjf+aRjLlA^CTUqe;*DozqA&x2%=Ub4>iRos;;>x5TrsHV;}<^H>(ObFR1OTh$lX<"
    "6(wmdLL!c=fVY3G8xWnT8L_Ui%O`)b-lnoCnV!b2PozSnekm6sN-H?C(JTBa)2(+XrX;N?7cVxb!6d^lAE=)yE3j$``K93|<R>?wA}0?L!J|-}DXJYO(4tti"
    "FCgYD_aRd?03F`3?6kwJH7ORXQK+4*;-@$!j3SAms<k#KfhSX{L^4RQDl}57BB|@F_pC*!*a;4*39L4)VxCkh&I)_BQz1H_S0y+qo~C^=sjCsIAg<@M&$7oH"
    "sVj9SU#vo`aVf^8#jL!mgQ!8Pq9O~XvZT4QJ1}*y^Bfqc(72VVd#328WGIuYN33$J0h^hzhO2BQAhyA*Lo0l%hNc~?j5O3Cl&g%Nd9v!VjI2s9W+@V;+N>t8"
    "5~isrv#6yQ(4|l_aj4}X_8y)m;S<N7psg9F^RO=`_?Vrn>#1BCII9yJ<|<nr38tnX%9~=SN~AooFs-98l&S0>u_!yWPpqz}{wrsy(W<4Zawkb0@F}$r6{IVy"
    ";jbbXbS4m&1huB9Xtdv`1+5Vz8LUw$H>p0XFC<T^6ev(A+$oB!(J>&a`y`(;ajeZZQ7H8#GOeGrRi`8;G!)!0bDX9ms-Z$5AuVRBxe7$2aw0k#4k^|*xG}A>"
    "T&s#Ir?q{geJdK6)~M#FohON{8K;dbBczn6A~&C`sH2KAWuQzf3^kx9CL>5FC$vYkDk6_BO{a~Zgfx4wajab|1RZv#?W*;(&8!S1Sg32On5e9&#<q5>UbFcw"
    "Wg*V2Jr%Dep`sS22r@_@<E6%(hNvQ~j37t1p(W8Tz$t&Mb*$jAFRN1}12xttl&H5V;HY7&aHf}}qNqWvNUrs%Lz;~w^t9<SxwnNWU#UbH4yyy4)1sZU(<gwG"
    "bSNvUgse)u*tnLbVXIsyGAmv@UL+zWk*yUeJH0=ws<>%9u&HhwX%RW3Bdy@3G9{WQT&i{}{3X9T13A9Cqa!06J-kCA;v-q8pelr(RIJ%2%B=r5ain3O95^N@"
    "u_iw`L97+5F}6&tGZ{Z3?7FkNd8Z~g&>Yezg)PD?d7bc}`l}Hjn=HP%MJbJ-2PVCvhax_#SGX#yh`c_h5GfQVxh6lWgsKE1im<4td!~sVt0xL5(jrB^b|sBA"
    "sHny&e=9S$As3>fyD6t9KB8=^n5YmW`X#ZVL8t|-20b|^&mbbH621B_sk<qp;i4xaF0S~fAtx=n<*UH0s-|=%?y1DO9y}5x3?>jaAFQ)5@*!QT`m39`yt&Gs"
    "tGHS|zp7-c>8y^Zo+;a?d8kXNcc|VYldKatRyf|Z?4@2PYPK$#nxY{ny(xSgZKe>Knkr$rDJX8LO*F)%hnz<>5vP5q(K^>DWfgs_ySoXx2&pYRT$U`Np)2FA"
    "T^S&v#;PZ($EQZ34yX+r9U{M<0IX4|XS^Awsl9$M<EUDYMJ5ZQZW{$4Ksger6R9IA`l^&5=BDVpHL2Y=IHdKgd?}kMHzrf67dY-I>M3d{tgM%<T%yb+MWj5e"
    "PdL`9i6w=nMm5Yd?z?B9ZK=5;#i3rG2CbsJ*r-pdv#JiH4y<FfRyE!xdn`G)uORHR#VV+$Nv}gR-X2XOA2+P5C94@J{hb-8M4=?EXQ*ha^DCVp`J?2lxvYdZ"
    "$eQ}3I5Jx)lPV-EHLZ^y)G4W;m6u>UN)y&8FuC=n9GqXb;~y%hShn3JZ>cRL^)q5KX06^SGpX_>@3ohy;H;jj?jS&_t{d7QZ>+$pO01u%Fr&k)`7&xAMK=&K"
    "tg2G2$fO*kbeNZ`o4C6t{U~cGsu*UbB_KAit0Ggew-XDbaSuT{shTOOE-oD{KB7M<iYX?n@+_Gt+NYVTxwJ11kSZswu{NW!7O@*3r>qNx>mdZHU@6)-uPT<Q"
    "imG6qQ>m!2IJs=BCZZI$c&K`|xG27-KCgc<oG1*fim`>YVW;dU!l^JVzN|N`$}CDK`k^Z+_8^Kh7`3FZ#w?Q_v@umDU!|;=_NV470Gv&%LM65~w;^||6R1Y7"
    "^sOVQ$tHBIakjG}z9crJTd>U@(kK(RM5i>VqpU!$86X0xJ19Y^-YllIL8>P$H<aR|i>PO(ny8W{NiL?bnJ926il(b1S*xv~_$bevs--h1h^@dU*r-A@i6X?b"
    "7^FO%Un(sx@FPa7>$tq6)22GCQz(Edl%yXk9w(6~$hEeie5+;@!#4%DRw1UT3n};~6(u4nwk1R{9<BbWGbi;Z1sQ*~1g`<ChpGlNjI9qgI;b$L$*mQy8@Gxi"
    "SF|KLqnZGse<n{M3#5LhAgs2l1S=n&M<*II@;TNpU92r6bGCAseynFHAtiYwI-AEG=O7okT^&ZMrZVZB9H=KW-zoyAO*hJ<#3s-s53?_|2`1z*ZJ#nJLo_I@"
    "oFP}N*(iRj-<-=cWT>;EJtP_^FRh}f)wji|X{G@tYaxlNekkauGO59!?=rw2krcP62%&@??x+s0Od=vRd!$sXMyhPLe<0GSYn-quL@9ZuO{EGaSDSvT949p-"
    "dpUBf`KtS@0J)De1h?g)ud70-;jYalIH}Gv-zu4)upTy^ilm4qeL1<INSIPJOs`})ekO&h0j-I&dABhkkgDA{Um<WA0j>C~sVXwAm8t8T3@SvYny8^TjXUh7"
    "Mkxj*n6dvStQg)b60A%qR3<g9KcPRg#vBf!t2uC~lc5wh_@#d;7dc3#m>Kx15;Uf%i>kjjy`w*s`#5f{1FDOvL#@H5Cn?1&6RD}9i7PfLgQ?G|B%T1EpsaW;"
    "vMVL6SQpTydzwe6;kn(F5Tk3XG^~{&&Z?rg3#wQ!Pc3<?#28XEL!~^epgBpYVylWP9IB(FHzrW4i!79^UpRs$rYLx!x3ZNu61Yk%M5#%j<tMNu%qaJ-sUor}"
    "l#gF5F|E0=o*hV-G^o<EIIwp#y(gHd4Xh?Gm9G+>?<^2BP^cs!N1P}S?ksn!7$i9uZ6S3hXR1A_Y%}?+;3g#~@3T22oGjj{f~OOj4XoF!gQ?FeNh%mA6SXq0"
    "X`~pf^es#%{w-cBFQX|bWv*c<E+u;|f2h!`D5!v`NG881&8xC1NT}o{B&!T4_a;!76{bF{2eqLrtSntFO{J|Tgd;nx9xEoQcCYTDnkgVC?<i27|Ea~Lp(iS-"
    "Iw`!P$|x@~+9nUJRV$+-awNB;Ev#~?hbfjK?JN+bK&v04%qiZfGO%_o1-OhX-xuO5H<zTVU8IY!=A|bt{;Y{62CP=Bw=+Df(<*<mysL67ccQ~7ldTW6^|URh"
    "Vk`nN%c$+Fr6sH=6ROLti>8dFy{jvxNT78$O*3e;MXLW760{R4+NL6=0wz$b2%a6UIjL(gn=8Yl^ePmpyr;pds+jR2uQgpG`yflG=(gv&lOv<5=$=NU53RbT"
    "maE>V(It|gqpG&GIILu<0<0OVNuoBV!m!z=8?_}Z!XqxMho&;80xJ2d7&e0>Z>sL9NS%x(@tdTwfUMm$-76g^Rjh3?ot@Dp?=!k9X(-XE2`62w?jj(d1f*CU"
    "ceCuI?W<QK%`6}&3AgDXQmJ>NccuiFk|(^b$0pAy*CP6=P^@AgZ?kqGh^w43uB|+*;;a{_&8VO<rZIV~0I{mI6Q)ifU#z+#8?4r^TqH53mKoD2hN!BsHLu6I"
    "7N~M1fHHj{imWE9KPajrovBl(cqY5AFCh*X2&VI}Ca702g(a-13ovY}U7?;S6}AVsm7jJnekcj3S+m@uS*M>Oy{hq>AS)2J1SGqx@u&==`>5!uV5s9EfVWz$"
    "s;R!GMWxrQ93hRU$1_E$D-tQF;vgcb9wn(W(;&_)E2Km!XsThaL!~>exv;>SzbNV`VJft!XQ;BM<f&JjlDHov^r`?TC@e3vTQsT`u&g8{maGS;o1|H;jV0Tx"
    "^(M?GxS&F{eYYc}3ZyZ-Y9;Kq>Z{+LpsqMLc{Z4*zBoj*d#oxZm?zpS<szi3L8x@7RHjj^3lx>NxwWV}0;riLGc>ZF^Qk%|s;VueE2}W7FDY=a(Wt<t?7Bs&"
    "!KsP4W+u9nGrfbVIGA!GSvib4J*?2W%cDc8Rv7uLDyw5DXRI73eknpcg(&!|?5uH>Qz@093NO_rMLKXK$f6@El&jk(AfeqU5xD@X>ZIbR-J&%e9Vu%#lB%n^"
    "aH#L3VWxUE{wbxd7rI2Oj2&dGS%VU+)~S-6mX(1i^QyHd7$~Bu_BOn;Wi|$+EUg46yQr0_GpD34za$NyOrd)uYOC|KQMnMR2&}5GUzjeqza2ZQprk7>fv%?{"
    "e6qN*hp8$i9xXr}-W@b4i7ck59HJPj@2NvHgR>Decq<;Nsj;K1BCN+HT&PB#&#W9OrKQuXFss<Bpss<cf~+^R6RcyXlD63>9w1dLMK@KnB%w;S!ma)$b1j*#"
    "(IV-qA*`dSGA*U7b1XzD{TR<9{wyD#Ha5Aa!7f#=>7{Rw(5iPPE2ImgleCzsCZ}bfE~>mKZ6%<lAS({DQK@#Qog&pST&xtWq`Vic$0uT;c%+amaHX~^7N(da"
    "JTd;MW}-El1uZbR*e>&|04RtW8y`z1eXFoJGN}5ha~P8>*s7zpOg*}*yeDWpprgJr=bWpdS0VkoKsdi8+_v{PqpO{$>n4(+&!LAPd#vgvRF#t}0W9jVm#~2>"
    "YN#D3o2_su5GpDsm!ui1P9=^c4H@sfL@w+jM>yps>MJEU-Ys3KIX7jb7AcUPK(UFu_oX~It1301dN2<vh^Bie;VE62(<yZ(93)vK5~_S16s@PGc(gO4cEH##"
    ">L}N$@+4m#yDdH$hB=a^iK`zVtg4%=O(|X};;eKyC6^DVC94s>d8xLk8K?j$k18%8#}-wqb*JvEUn10$N;ZoqcPl0<DYqFhq^t*^mM66**{b>(*q#r(k{{_N"
    "9;rR6B&nq=6~gVJqpbG4h9!ry=BT(OY^O**(kvUS4m5eV8mw3*_$c8i1rzY81q}40mnNpG0hlbh1-WoIF)0zL*E%#KfS-;gktuB-eW_%r#;ox?VkJQ&ZMaS%"
    "{;VFlZlC)n^eZT-FsA^e^fZ1vTqv@+2d#dn9=4e(4h|2YJggd|Kqwb6UmztZXDHz+{uOkkpgZ^=6E}&b!z>J)j+_>#wW_i#qP)MXQ>#5DHmo2iv>RouOCnad"
    "N~rcJa4f7qd!>%CJG7#j(<LRXM4_ZBH>h<h5Ur1?+q-}%PptK+e>`-%QZ-`{7_A2!rX&KRu_G`(MxVZy@S@(R2P*S5wJ(j8IjqCBM<A)IXR4;8&Z#Fj88>;X"
    "2q}ECm!LbPAF5X=$))<NSF4?>>nUj@f2c?{h_LrHY^mI+Mmgr78mzmlsjGG*+bE@=Nhx7C-zU_opfo|P8LK&^sH!<6F0kCIj3f4-OEdK`8>;rNx+487EFjIO"
    "o~&6J%c~wFEv-SgZKVgQF|0<YY^;N*C^(WH<TLsv0ISBROsuV{y{fb)WuIiFFsA4oR;YulUZ+?sUm}9EQYl}h1DUWlfuLfp>>h`!V5h39!5m*D4WghZ&aBa@"
    "(JuBTjHY=XEjS7*5;V{s@~TUpW~ntN9j!q%WUHvC+N1ugIVaJu*D_HhsI2lam840uqpF6bailpZryyFX{;oE(c`O?z5FZ?rOs#pTLa0Hf8mzpljI2l^H?yv_"
    "f-IpK;V;G-UZK3Gi6ZAEAuSuK+bLf+LaYTSWt`NjoT`+tsjUDgz_53bA}Ek7KB^+BGOTW{D<;??Znb@|-6}39@uI67nk;OvlO3)n4<|sZEiBfjrKKCHMYl1l"
    "y(P#gH>su~1D~TL$S`cJrzT>n!lp5#fhP?y^QiN&*r&2Be5p{W3#>)2v7hawnV<C?h?1|ORH(wMB$!^T@wgtO@uMZ7xha;hT{1DFHKhV2e5@L(b||zjiJ~ef"
    "-x!%D*QhPE2flY9Zy9T}f~(u5B_0NozOC1>Ng8V#W-4;F5iDG&<Sh9o=pizoWh=)f@u<KUyD18+F{fm%Um%hwhcBI<uqVQ!ZKd@rZlhPEAgdWEvaKVS<hSs!"
    "@+2*y7^EAm%(xb)Zm4~zEvQN%+^o5<zn0l40HrmsiKUOJtQ764=q%zkBP@8Sc^)#VO&I?uv9^({3a9k1<tVBw)EV@mv8z`WIuyDlt0B51b0}S)g{iVMnJB)l"
    "!6izj#HNb05Fs6~7P(^_&>)2x@TPvE^d{1%{jAU=nX!T-E3Ks`z%-Yvpt7i{T&kBLoF-=|MJrUX5v)h67M+qRJs$44=RmO~psTerTBJHUVX2EL&aqJ>O|@pI"
    "=(=(_cB`Z%U?R(->8Q>qh9zaI^r-(R*QZiDyF2%^mMMoRh`R8k$tnjM<|#X@ekh2l)Fy?tQK&a6_Bx^>^(0L?%%u7y@39;z@T4_~jky!K8LEG>1|?9boj9PW"
    "@uw9k7b2!8(X5QQ_a%*_d#mQ8KO{IQT)h#a)U+2ZdLp0}H!QcMxhmx-FDUt{*p0@h>>~@Q;3amsgQx~N5~@0_{2&3h7ABso4mj_p&#4il@|(@6wWg|~8Z5e}"
    "<vOLTa;p;_j=S12skyl*xF`1}k*OA=Rw0bM4kN6k4=OFHSEt@8C$Xm}*eHE7Eu?0(6CZS|vZv5Ca4L-@S+TFQq$Hc9%B#jK!lZ_(Whp!y{UZV(ysWscyQAB("
    "Dy$HwsxTy~XrX{8?I%B=KB$Z=ima8nK_3LB{V5Er@~8wa!ziRBZ7q|jn5-(F__Wh1I;)j11*-WeSg|s%C#7N}N}>d)wWKY!a;V6p<*4<jA*=|jXCe%x1+<;7"
    "LL@+;cBh@BWU7A%(K6H^<fLdOw5IGNbf|o-cdV<m_NNURBP94I+$A`yzO?42^{jELWhfk}+M^(>n50{#crM;07bi#|(=ZUV6f$-xFrH<s&7xH(F(M7I-ltir"
    "TqZCG)~KK^lDSc;#}=R~(G_^IVyBv{ai2=AE3CaBQ!y*Gx-2RsIxS71A*qzD|0=&6maH?YdLO8(F0^TzK9cMr?J&BioSRmvt)_@81S^giA*`7!Mkt*nDWn^#"
    "!>l2(XO+UI?4~M{+o$g<b1P1;?x<w3RH{&zQ!JdY4WO&3FDP&*StRYWhAN4mc&1;hR03(MAhW6>Sua(wxvCK>I-W5YpsMJoATw1RzNtj3JtbiuX`%};N+3_O"
    "XB*WbN}}K=TqaPe+OvkLbD%7uuBh!TTc++K7NI#P`LWNet0++<v@lV!crb~c<EPM|?XBCLg(Yk-qb1?3u9sY(s1nDwvoias;3Xz6C#-KYBqidkL$CKW7_=rM"
    "JhqH55~zx)Q>UG#o2a6uI44@I!K(@&i>i||-7&?tA11LXxV00k?Wd$E_o<$nhNU>JF(f!Oji>~xD6L_uW**uw6RI&J5hIqX<R$E@eYRh;hN+(~sjQtR^R;cJ"
    "rJnbqCal(}+NIYluO_#wr>SWTFP^3o0k5*F+PSMN=OZbs%?K&2%O-)U>M`=D@~lH0->1qSry{+zogFeVBO{xZ1ED@D*qHIE<ue?s7o;7gw5U3(|EF=JLn#fY"
    "Qns$BnkuX!XtT?za<p(C52j?MFsKQr|Dimvv#bb&E2#vhg|CG=LAQ{sEGnO}r!h;sWT><zx29Y=5ID~zAUcA#V5P(<%cuw@_Z=-LW+qK052%=s11f{Minu8}"
    "Y8*r;4Llwsq^F#!4=e{Ihp8qpBB?|>+^UhFs=6aE;u{3KU8rEFU%D2mTdE_hO+4l|TdbbAEv?)j{kXuV7AxT?j+nqG{Ur4`{1|7bG^%|pkQr5}>^(RlTsm>J"
    "XC*T#8Z0U*Hlk6e;;7Cd+nSK9Ppbo~;U@4ogQtGDek0hFD3%>Oax0@WUcIU)i?L5Axu@!}YbbRqL?W@MRx8_}SgMaJVmwu>E;{%u?Wpml6e6D{I~)2vWvN!E"
    "*{Aa+MWeL1o1ji7G9@xGCa6?13n-VUsIjfICb4=cRkDye60ISus-PIBzNk{F4I<ee>Zp4h<D7UjsyLZAdaA}OLbpu~5h*Ysi>5j#b*e3|i>dCoSEVp3$0C6u"
    "i>SmYHK&HA!WlQLYbkS*`!K04e5yV(Dj0LBcQ%csZYR~OBdHmvI;z_>yQrC{lBIGTE~9=V?X~nEfiyKRWu{uJ=$rAW8Y};%Z@RcEdZMf-6{&=(7Nk_SXREI<"
    "aiJQL4k?ee9V!~C?yvNv9;8~P|ER32Pp09cDk(;vDLP85!6E~#1Gtwsf2}+vKC2}owVFJt<e}>@L@K!~m?>DKJuCXZTRjG?H6YkMd8&y$`X)7}&#{ZYoV<7*"
    "TE7ZF+@(XCqA9|sH!YW?d8^+bW-Jb@6{})B96pY?hO9{{x4m_!MJzR-fv6U(Xsg+-Jg5-9`6^PR2RunHzpU&$D=m|k`#b0)7Ac^pQ@bv=FQQpJ#4fR<f;*qC"
    "NGlPi{iVnh*s1L}s-SNW*QrL6At-hv*}S4CZ@VZof}~R*ajKCfaH&YDxVXTlYA6CA(=5NN04rj@)u(_yA0)FS4yiY{NGdI}zBlMBX{^|g1R{*3awexF$tqZ)"
    "IXy3?8Y6e8uf26VPQG}d?krX*y`xa5PbsdvG@zuYHLJ>?i>&V@Y_{a8tgK+R5UeAuZ73e5f3a;Zg|!%|#iQ4)k*N`^Z>qc~i>tt_=qTo@IH|g;%&ZnL8ZmRL"
    "IjoANSFdZC&?ayxJ1B0f1e44g)U1rOM<|*qz_Q1v&Z)GZ_9c`ZWi3?<$*T^j(zAKD>LFgOO{$@)S+Xv$`Jk>O1gwlGhpcL~qNZ}Czo|^2CaD-CkhCJKJv5l1"
    "n5o*Ug`!NXnj|)z*E2z)U@2anek0E$Xev#$WGJdK3aHyCrmJSP?jS0p#IZOj1S{?*N~xA97M!%JV<wv=e6!A~m#8)+NwVm*Q?#0_o+1RPtE(%l-mK5Iizqv)"
    "(IdVmN2p^c<E{9rdaR2v<0F5nAtVndMxbRf7p@|uzqIeKTPQRv3MM|OU?AbC3MZba*&+t1r>nCvGqE+amZ;vIUoYUJL#V2$p&6YlAS2BuMi|^M4XV(otuczM"
    "8LDX?C#JZmStw2-#;hhNZ>3|mA1b)4KdxvjSF|Oqo2cKU1}6BOBo&3Tmn57ZhbO40FQ<B@)-9{4+Og%Y5G+C;FtCCwVxi3`7%dnj8!W+~5vFRUN+`Ce&n5P="
    "8mm>B+A5hcRHHqxpe=o{Fsr7iS|+cpj3`#3=@#6ey0H7Gy{$N@&m;;eF)?nd2CNCD8l~|h&8p-s`>c+vycravC@0S^9jMi($*UAC<E+G{oS_4xN~=*RvaQIh"
    "AhH*+?yRVzVy2KK<)SFByd_E`QmC{irzxi`6r}dE$fCoM+%bq3!Xx^mexdFnH7JOo*Q@O{2&Ad488Z5=DyI~+!y)`06{txmM5nPR-=avi-=u@95v-o39kgkw"
    "Vw=~fCZuYiE~8?#B9s}dp{wGmF)X{Mo+k0E%C0M}ZKfQm2&|5(@)=jG@-XNrp)Ba3POImvNF{YB6DdQif2GQyLm>7wtD%0azcX2#?4bCnuPcEhi6oYuo~7!k"
    "3AS>mX07X{PA=1+G%}o|TbvoJWTdL79j8q&0UhJ2=c^*B&Ydf|lQHqADXkDTpe{f&PbhRE(XjHoleloGceXM)Kp{mWj}+6HT&8!ZAFyqyoT;g)Hy21WkTu1%"
    "s;dK;guE1{bRLtWrYzMgwv<}2cPJ#kIIOuS?lEq$CaVEB9VWLWyfnQb+^jsTY`XTh5v3kAnxN*QGd5Hv>MJg!^CGgQQKfCIDJh63mlnC2rJ{Bt0=_OF47a{7"
    "z@)dJ6|fd47_ADYFuDXCy(*unsiqR8gQ^X<%NzDOIH?1y4J6*Y+Lk4)q_=LazOEA>2CE^h?jv!WkE|pXuQ)iPsI0jnpS*7>?6jOEKdOVIqOCzGg(zOWM4{27"
    "J(2b(Fs7`u!?|H1CaC(Yhpyl?1gq$$gRZizHL3?F_Nqm(M4$Sl0U|T42$avQl_(V<<D~qoJ*A5^kt3EXrKtL(Y_3D4o}=C?ZmNQ+DX5f<`6|6MRi_RtbtcBF"
    "mMN7nb*Eb*w6*S|<0ELLH@IssZmN&6X`yH(pD+fcoFzc2V5DRqb0*9xBBDdBex{eJ!>1yx1h;LfvowG$Dk{(*_!un}|D~8At2e+Y;G`0&=cVVYWGJPo{wR{O"
    "Mxz9nGpoR}N33I+g0vi?o~Y3vL@3^;gQvBmf2=*HTCbL?J17h(%rKU!DY*5h1t>EnhoCzp-m28QGAo*^$foJ1W2m30vZ@=b?xrBJyC&kR@2P+#=cjzHbTe$K"
    "v97zcZxGEZu_e}~%BlvgYaco*_N*zawJ3|XldcB1$Sjqt0WF)TA*`jVODHEIS0LjiaVcG@Ypf&}Ikp$8GNMqLrlaH^MkcZ&7oC8gv$T^TmL+H|%dEsC*s~9+"
    "fu``O5~={G03mK2V<PD(nxfw+#3~pk!>EL;fw1qfGAlWtS*?Mj>ZJUsQ>|O7L?V}*uB#lQSgSiXQz&n&MXR4BY^cdCg(xJh4Y#SR9Uq&dA|o0o|EIhs#jSIs"
    "JGgo(G@`qri8TGQa4$)kHmMD!nXM$Pfh1$3^(6J0zbFo>ldANy#X0sUwxC%%myOmq?<O3myR9g;7q>JnZMdyB5uy94!>TzX;SztJ;IkN@s2WWr#3g|>-#1RU"
    "V5C8;hPDr@8?5RP9w?EVQ7Kt4EUQPiT`0b*YC8n3jjoY4=B_EN1UdPvW+M)uOtNyjMk#VQy|64Oc{LHIq^WEtHY7us8mbSxFDbOBZ-YE2(IG9Yva=y7M!Y_;"
    "8YYb!O(%CFs;HJFRyuquft)HSNug6GDwzzpMX7r?1fYE@d#h!)8mGdnLpVdOTBIAOS(=5kjwb7x11-lZ%r!lz1t_E{bhi?#{j@11|C=iz8!X`}7^{D?_$O*3"
    "Zm6ECzpIA1ggMx#&Z0r8gr9Udqaj)<;;i>EG`KUY47qDK2`zD}JS2!K4JHhz0Hjc=RjOI57b(jzfH<bMkgE)=cDtgbmnns&Sf*DjqN={Guq5WTOQ@xue=#1f"
    ";v_aU?x{<w1Sv%+!KCM@$++vdcdHh#rin%&W-r99YAFb<a3*!3>ZRJLAE`ztkC;%boGDqSp}oYa)3u$e$tk9!Zm^rEwIzR<EW41LyQ-}x1FUx`VVAEhUY;L0"
    "D5)kY3N7usH7UQZ$0&%U<0Ad5h9<BnIGQG?>=2Ho8#v6Y&>`fkLb!i0__*k$lNlQx%%Xj&TdGmNSf>)Hb}6tKGOhl-Y(5B~8K*V2cc+@JKd8wn4YLNf=C?sC"
    "uD=vIDj_|s!6nG1HK8LYoTox3>LwnnrYT1{Dm3c4)*>4#jJND5ET`_Oh$~F27cCI3FDtCPUYxO}Q8d#o(5ZJgM-)!1<2u@`3Z|1Oti3I>nyOwp&nw|44Yf3_"
    "mMY7Yvni@31{g!QO(^Rl77^g3FRh%XTDPwx8@pRBE~F!)DXHG9+bQs@SfM+qlqC`<(IYRc`<hU;o~Z*nMk!k)O(~1HoFV_PC86LOvaMPZ4XUf96D(Ds2pS2j"
    "T_ReRl&B%8PBXo_M!1HkGZ|B*hp0}dEhbL75hV~OG%Dw%Hmb@XF*2U3MJ(AZ>ZBJjC7WrhR;}x$IwcGs<FI@$G^{G9HL5HoS}WA7a})!uU8zhL^Cc5BYA?mD"
    "FspqccCZ>H{V6%9h#aw|qouZ}YN2B#Qzj@aPcvt*<0VEhFek(&_%Yun>8g4p8nEN3i>Wvo>7*^F)v3>~GANUpmK`3TDyk^Bc&T5f6RQm={HuAGFfG?9vbAL}"
    "PMmYBUa7hxAT2kgLNSUftSN{nfh5`?r71$RpR7A5h9Jo%FdoyagDq~T88Bd{q$VIJO(Y&8m@7@BqNquri6#FgMl7?O$EabbX|R7G;HIFcfULKy#UXjIq$~w2"
    "`l$J<_M;K0$u-5DoUB4MfvQX}yC_Pirmo7fj<nAzR;*Ss9jei+87UQ>qpPW`H5Co2NSXz$@FR{hxiZo$Y^npSQ?xytNvpS}Bdo+AN}b89)}_UyUL|&#YBqSS"
    "XB@CGFQi{2r7}&cFOqMYTCT0If2oQw;HkHuY%ox*45-4EL#kq{;wU7y6qz_E@FWK)EhsH1I;Hy|Ubn+5P^bW`0;<a+eJBGc`84k+5~6M-h@^`igQaw}q$OK1"
    "Iv|RmGO0(kETPV$A2D#N5hRbR5T-9C%_9P=IH)oui!|S>swi5iVzj&@2d`?ZR;bvi7ah!}q@hu?bgOx(Pn<FzFRc)?YcsPa7ZYDBny4QxcdXx};;>~aJhZnc"
    "rLN;ORVg45fUL<W$Eg{wfEik>pC~e&xgmcuHa1_e3a5T36}S~CJgI7@#VAp$QYlQS=pvD{3ahH7Sgpvg)h4PfbEyHTfHwCjl^$iN?6oto<EbMsnJ29!m#)>T"
    "rzer1cC7WLVjgU?o~c19;GVZB(JWA{Kd`^78MxdoY@x=a_ol?G!Kb>VNjF-oU?|h6%$lF1NF`ObT$u_sMy3+0@gy#_R3;IuCMkI(m!zU4!=#cRC#p!Nx1!l5"
    "N}-yp`>ar{tg=qEgSQx_|Ep-6HLNoxYo!pk!K~A%6sa&IcPp^GiodN1L#a48u_o<3M;=$Ij;y4-h`!0Judkjz;3?h-S{yPhs3*m!{wX3KfT>odH6Uj`Jw5=u"
    "yCKD_&cU@Pu_5f5dZ@!B0jZd(ijmO4-KAr#0X$tO0HcsP<0q@AbhZndU7|iEn7L)XVI+AnSDlC)Dm}v?aVX}dq9=+OFQvAy{HfHe^duE2m!s{h$-ri+HN3DM"
    "&??O%x+m?a=Bc%(C%q0O8LKEHR2}IkmnjFnG_5;11g)Vf-5vD8pQse8hB>^dyeki;0jdC~RV6qfxvH0}(m-RQBPAB9mBT|nslDVWDXL8*3MLdL-zb5^c%?iX"
    "Mkmgx<*M_xyEmdFjVD#Rx+lK3E-8AU9xolYMmY_zS3LZ<rKt2JVJpBU8k)1JM=W(Lo}xM_3?qfQ{kGjakEL*;H$3kr->p}x9Gj*p)GN~;W2xyo-4~>(7rY>*"
    "vL@xaV;YpGlf0QAIi-uFFg=Jox~GS@QK=~@Ff5ZPj4D|v4Ik93{-)MD%Pg%cm8Kvg-Yg>|m^cTm5-^Gx?kp&%9H*J7!zG`mfVRIF7pF9+MyW9^wIFdhcByf("
    "-J_0+%OR;eT&PH<dAK2~MyjMB04zKu^{CCL!mFSh-njatW~dOPf;@G(FgcW_^_tfthNX-aIHD^)m#qRNVIsn#^Pf^Pma#>rgR9Xk{gyVe^{J4kuCB0^LM9>~"
    "pfLrm%ci>}L@8G+QLO^4ilq0brmbG7!Kh!T^RPQ9HmDOQv@QoHlO%qi^C2%MYbfNUF0GNVNvLck88jQIXr}wA@2k$L2(aOaZK>U;Dl#^)46ISFWhm7uXfd~~"
    "?kn%Ah$%;^hM#Y?eUcR?4y}Tme;?4F&8%3Zi7!~OQY$;0*{uw#=_r;Yw=xtdB`j>D@2Jr%s;R~<AgaZ$z^o@O>!`6PCn-m*%&=~)b|hvdtt#E5$DTK+U!@+b"
    "v@y{mO0C4Gu`F4!#4Nm>#G?tQtgDhK`5?$J2BHBbo27*#=&$uR_OTAEW+<nqe<fKlGN{ukS|%Sjv@}+n@URECa-gXkktyw^qO20IQ>qxI$Eww=$EO&v1EQg^"
    "zo|{Dg*lWTSf+z0M<mlKf-K!Ah^y8zx1Eiwur>U$Agsc$XQ&#X>o8@i%Aqc%7c>&QfukNS^sXPOsI>8|lB-WDLake<OQ=e`h^3|}!K!pAt}I)uzc!o~+p9Pm"
    "o2bX5-J=jD+^E&5#X8rlo~VMV#jIGV1fk9`EiEmwl_sO7m8wNHl&21@W-!{BdZ-mB&8QhDUndZy+NtCxw6@zKSdUMnjx}VqO*Mb0<*S(_F|E}oK_VqK9ihvt"
    "W+~{9w<qv1HXx0XQKow`o1;lHt0y;|u&ARi-KzQ~(6cZspr#<KU!X6nCoEO31*vW*WGptN6QL)ruogD8%c<cdA*%=^87veh$E^Pvo*WdTS1KO2#iJu8(=+U_"
    "$SjOA#up$dUNz2*)eXR?U9rHp1)l^kT`K=5axMI?fGI|#0jaZ?L?-aIqo!@5e4Pa;#j60SjVrXLr?d4dou!wk0I7JW&?bT>C^g9`BN`DU;Gq2(^{Xhc11VOd"
    "j+XYUpq^JK-XJfqjU~FPpcz3dk}1@r9W5lH#i;A5BPUs{vMKkM46T<N^CD@T(kK+Fgs38`UMWVfZ!GAh52&!1z@t>U@HrGH!lP$5AgA*;o+_KDm#}HR)4Z7~"
    "ma1<&Hlr4&38-HvD<zek9j8De<0-tFfv6`sd^mx)!6PRwa=8(y*(Yrv_9&2u(x@-6DJ<=`s3**)OfiQqdL!vJB&KO33p+O{Y9RBge7FL;xFr-kl`A?Wg{prb"
    "F)EA}f~p^yY^-1}RjAe}W+FSObF7pqS-r$64!vkI1u2-UD2=x%!Jnn9EGXqI)gn!*Y9~Rhqbc^e#;l+`Eh|<hMW=nbWvOYfy09oJ5U!dhNv8Rwyr}yq=9%Cr"
    "=r{x{ge?fFdouK~O1!HjN~n~ju^EC9D=1;Q$Sks>tEdm6oEhDnhPe|a)TaQL)T<t^6sVD@EUzRr$Sj?x%B#S(A}BH}GA!~enJ7`I1*zF7lZ}|EwJ5r<akRj="
    "VkXikVJ$SI1t1oz`zVhd<EzA^*P@0sAFBhX4YO0P1gRFM%AE75U9{(vsHr<F6tq&Xp{q!(xDYKMWwd#$*CZCKLz{G_$0~)et0kW*V<FohbSbf!(y*7Tu(HOm"
    "FD1>OuAyEjET{t-dN6UQ2`ri@4XA3RJtCJd=&ZW0=c!98UZQTbt|&gMQnD1Ro}RQN?4@(5svxeI3nhjs6Sj7zWF$`{>M(?{r!(s)UnnE38zlat$0ov@S*<Rt"
    "E23;C!<EOVzr2$vDy&7jSfpsR@T<S9K(KZ-#xQ2A87+>qPofbgY^W6|M6GF|yr_ezIw8<0Q6(%Yo3`>eb1Zr&bTq&se5E-k)F=!rCM*-J1ftHgk11HF1GY=0"
    "r6-EC<EtF1jk>v<0H|dntu;M3E1vhdDy6}w8m3XKASjtEBBF1CLZs$3+$mh9<RvI5-K3PN$S_r`YBxNvFeqoL=qt{oy(ncM*{*#b#--#Y8l|2rQll3)AtjWz"
    "#;9l|QYJ+<CKKi*vAQgyNv(|~%%q>O6eu*PR;(|qWVFzslBq1J%{Gd;YBu7lfG1|GQ><hl|0!!YpDA6e;;fk%z?{#iEi{g+r<x2ll%vcw7^Bpx;H+mb{;!HB"
    "qqYqx?W!`LsVL1KmLfT=LMON=h^1Vt0w^agRxus8o}M+OXtBYWx~MFsI~?Ark(vJ<3MyWql&rv_<TZM)2_wiffhg3glr@bgt0-HkGO<3mJt(^}ZKQ3gh^~6B"
    "b)kAFcqYWEDjYet`W^JFI;f?nUYn*TS{_NNCAsLN{3+9`#1%3pQ7ZhUg*J7p&!{;k7$<$E1R6`Uo2ryEQ><2~jG!{9oGJaRfHmqVVXWIA04Cuae5nQ`Bq467"
    "<*$Dy38PjKpt6J{v#(8++pKUV{U)R)LMcD6#;fcba4AhJjH?W}(>gdJ#;9~OW3Zq#;38%st*@@O_OI<NUAMM4qa>@Sm?<5oP^!=y#jS0r?4|6hj3ygBN;2cL"
    "KdkL36}a{(O(=;fm8*WN6DWZk9v$+uDWvEa6ggEP<{?KrQ>>pNYc|lO|0VgW)UyJyS}685Agh_7lQ@m7GpSr5?yB*s!knU?!zNWEzbLGva3CfltF}j^8N8G<"
    "TAvK8UZ#8`C8{KyX1eDf&nbl_J|h3DWULdszO1Y@6{+8<yr$%~&8zRMLNu|i-X{F0grXHAuPeqV7AfDFi8F7kIw(7&mA0!i#ke=9b*jFnh^qjrWt(8QjH=-%"
    "q@sAIuBZkzVzL@245;C<N2&q1F(ua;I;V>^OgW6MCNMLyHmHRw$EYqTnHYkt*C&>!oG3CO`X(N*A+>rmS0?QjcR97J^R3IN&?gBednJ-67aSNgjH;%o_AB$K"
    "n5*cjC8!;$#ki@f4z1iQ7BG#NkSO%Bfv74fIW$496(W-+UXXGq@hL{MBc?^E#j35R=PdIdg*Trms4PvWmn{Dv8>rtZhb4X{)2_v<rKUO@u^dW@$tImO#F#I("
    "1tpIvswn9*{;O)NIJ7mXS*(7icqR~_H>}sJnj426^`ST>;U!|N139#;4meJx45pK(i>(Hx5G05*IH`V}^(dE>JfGAwR=9*HKd5T8=NYvr;Gra`I;&SOVXMQd"
    "h%yhg`W;#;hAg_G@TuXh6Dh}~FRDhUY9&y$0j!>{P8d0*l{m|$pRA#y^`hb{x2l(|<f|Pnp&4PSOtH7EsjX74BdR;6#kEBt467L}FDOE-F{Oekey!-8BeQj|"
    "iKL^dLalz8@+t4I`KhQXbgeccV5fGdTqKhzr!P{m38yn9@2&QwOeyUiGqmNb3L|5vO_c#GIF~dw&#QE_&#0*<fhrg{p(EU)6Si3$HzY5uq$WwC0<4&!=d0kA"
    "i7uO~1Elhx-!_7&L^WEb#H(1M%&OKQ4yc?ev!EEG<fyW${Hy^fOTpKw!>Nb7q#=^6|0Z4$FRnQ`2P<N%gEncj8mfY!`6eGC1E=99)uM$A-KSS89-dLQ%CmDf"
    "b0qL6buMTrkfp|<iKYK6a3*}P@F|?R9I7`VQMhEQE*W&RR-!ztD85i90;Mgh#xzekZ>Vs+fTMSoEU=xZ@GCy1qo{nTt0{Xmz@}O!^Ptfvp`_T9=DEwP`8da&"
    "Z6Gu$rKP2wgp~TI7rgHvwhY-ONu$1|v7OB@R;)9+9IZmBb)q~qt)c0$y}HM$X|0Q(AgJ3T0w6oBR3>~J%ds@6W2{yxV>rmUN2wmDo2t;KwW-sh&jpRMkf^Du"
    "d?%ABo2W4@x}Y_puqC~!T$ulvm=#7S5wCHqx2^xAXD}ovo~VH+Cn?*iy{ToY0w!&wr73l&W2nQPV=;3pcPDeKbP-S>QLOo>hMmtSvZhb4Ijt|P^(Ct)jI0Kx"
    "iX;_?k*q+hovazF`y7BA`6^PbI3T8#)*dXWLolAK(yaZdccTI&Dx~kL8K*9+yd=h|%p5l+53%B-Wh}v`T_BXIp`-AtnIprgw<(2zjU~0Jimg>4>#Ulmx2x}|"
    "=%!b!cA!6+0;o}}Nh%Gd9i~Qz(HcppjV7}u9;Pa+(=d)7?5y9YHk#rrL?z#;RvE9Vw5y>YN~l?|DXcW0)2bpXST5BlW+(_IZK!jg*e%znXe!*P$}3_m$0|rD"
    "uB4JJa--@i2pdSN94XDKKOg8Saw)AQ7b+L4Bq}zd_#qgraxA+kHz^k?11yQH4lFq;n<OZx7c4#`|EX~;38?j~9<4<xT_^ypH!M`BZk%td7OvbT04rjwhbvnm"
    "ASpa3KBcQ9#4etsII9h)e=I?*@+<?Y%OQF!Tci@LOCX)0q^yf9nkDEZ0VxP9eIg($|ExHv{VKGrttHH;fhaqp(X7g%>neLIXDg?udM$P;4lFCIX02(d?IUk2"
    "Pbi!$0IKmFAgV5{?yR1we5gFEsU%q~@hM2I&@70n4XdNBzA8K_?yD^<NGVkvODtfmI-cIEQ>r2-c&3@Ed8^DP;;jj)R4qTJ60IkxU#O!jnXIRi5G-#bQ!1^M"
    "uBmIIdaDH)(3Bgan5um%hAFnJBCWA0St~THPb&H)#-oy|@+zhvd!{ceCL#^11Ew9Uo~BkN*QsPI=BV?fFr~(+RWu~99WLIgiK(h22e&+$Zm-U&0Gfy~ydsvT"
    "Jgwp~$`*E~BB^pUbRwmq$gB~qGOY;~1~8kR4XQ4s9jn5q5+gPz0IY}@9wEIdPpZHuo+wD3Q?53(EwA~WHmZHB#4Way1TCv2&M*TeJfyIy0<q;PC9PPg=An+N"
    "7Oioi%eH+fd7-Va*C~-GaV?psdo(vFnX3w;IWoDcMXheNC9B%0bGI+JoGH_(^`~pBTcf2qB`cz@DX=!AfHJ%wcqhs=psTtp>=p4c;jCjOuCCj(E~bGpi=nWZ"
    "V<aIaT(RS<Dyg-pcd>t{VyiJF*{n~q^)5}P)hS{q461sa)~u{6ZzDx3DXpQV!w|75DyX?F9i4Y8q@GMC1DREvai=pXOD!j^^AuGi;ii2bGp&7`w=6=c;;dM%"
    "%q&W#)uqWR2r4Nl3ZROmr>X%cYAjzR@tRF6?JSz27pzGvi77#(eX0;5Zj}`xuqo`ON~B;a!X}F;tEoeo<(jZ6nJ9jr)2J6Lg{-S644!SLk1Vn$3MwI>p{wvB"
    "BpQn@!mR}?y{U;O=pU1+o+jlbEGWjL2dRdnu&U0iWi03_aVgC#+oi^<z$C;ePnIeqjj61p>m=<eKboK`ETyI$#jIJZVJaLS9+{}BC9RvOC9cURjH#`sld4Uv"
    "hOJ1h#jf?Ds;;l6izg4L1h$nan<)^i%aMmA6{8WYVz2il;ue0dUolxX`6${ZA**+-Xt5MD12e9q9w0p^9ks=&3M`^3*sN2oKCaL;U#y;|oGFVexGL+fSgo|I"
    "N2YBk)+`UJaI3qnN46O^52-M$EU>ntH#Bb{{FPTM@2i|Ffh#Pn6RWGF_N){tg)A?mQYxgYBC5(ST&zy4WF%A{`ylhB6{3I~2(A4pIHQK8XCBEZJf*s<39S^X"
    "Oe91oPO3^O$f@}zW2w-q)F=xn=_r$^-zQHhr>&eT)GRrnFRbsQwI^(>%dNgDQ>}KbU#d1NUain0`76*Ym#!D76EO3ko-rt}?yI}7MzqzhSu<Uw5w2#dPcY)H"
    ";HU{SQm-7YP^gG7WF)b!FecQdT&e0VxGuc0VJ9rJ>LIzUI2ro0a<Mz4bE|}{>aEVKDXe<3e6P@rWv_~)39w4Am$D-!&#1z$moo{lQ;n9WQLsjxlPZI)uBc?K"
    "@+yp}$|&ZmyQ@T`J}h0OC7I2q8X_qr04blS9IW%F$t=Dr0<C7P+bn#iH>`RbNvL6{%c}^g7p@4bNhq3??yE*AIxM9f9IR3#wkmicxgkoXqAg#gMJdK9XfEWU"
    "2cCl?kfk!E0<B#p)-F0O%B!BP<)=0z{U=2xp{$%Klq^ZDoFvMRB`yuCY%EcxC8GYVcqSsPJR};drY+2?PA7G(CassL0j#<tbFEyg^_oYg1r#%!J}fbxiLIa`"
    "I4m)$%d5Z`4lL*_pr|vc*r$OgDl4L?d@OFMZK^e-n=F&2rJW<KIv#teJt{D(nIV6ni>FvD!>Hh-rL2;VKN<}yu_+?0&M-EuA0DMA<Sq-X+%3tb=cR3_BPQdf"
    "DXR6G$SYN)6eB(+*&;(BpsRW)nJXDCU#M^%{-znOXRThUwj_d}94mgULngDVC!}g6JE)Vb6e}DkD5_{EFsq5EpRMRAWSog8_^CLiAS-vQE186*cB+UW_avE;"
    "z@ek1Q7e?LEuR)8X0J4^39yo>1u+bn)2s?HC@y;`Z=$@m@T6*~-8AnkL9+p>Os6lW%_*U%R<aDOiZjYGS2lH`m#Z8w8mUkzaH#pLGOmxS;Hk<neyBF7jI2-("
    "wWM3F2QEgf(kQvCnz${pSC%ZU`lSlBR<%a37p+Akmah)3gD~N(ps#zek*-Cli?x5PmZGsK+OOlRB`F829j~mdoe^uUNiF*@!mj+U`l@KG?W~BfQ>q)VxUllG"
    "^fJ?@g{lWLO|2`d`=(DZv>?i@ZmWNwogI6%K&Wmf=cgv9JTEP+8l`rugfJ;Fc&dyj|ET3O2{39QzNsg!*R5-;R44=~gsaP|GOOq;B&>QYeWwYkHl@I=tD=yk"
    "_8=RrOQ=4hW~{rf1*!8Zt|%_7)S$N_Od_Kw*{lnxgqemXmMpBS-<UzI0i$TGv#y3GKd98KIiOpaKr06=(v~!<FC+`62ctBh{w!rGqa_P1vZ>>y^Q5&Zo}hlM"
    "yP06H(<#FuWj32IXRZRSl(SZ<%Pq>RDyhOU2PZrkV6eO~NV7qzU^Ggoc&-z$sjdR4$)?RJ-zvzds4T59UAX#^sIB@f7ap{!;h+w(!k`kY`m80V>8$><4yb=8"
    "V6XzHlQK%O)H0^9EwY8ThM|J5y|9$8RWOSwnW<T*7a@GCsjcO(lcS)m)U7Wj?5Jk0gEaS_{;m2j?=B9h6|4}p9IbqsVyCaLI5MLgfUMQ1CakJ9Vk`$CnJpu<"
    "IkKuKj4n~RY#X1cwko-(geFobd!w8#7^!nAG$vFi$f0haxUg}nZLbxmBemYM@hHU`GOh=$95Ajd{3+=eY^*<+39Y3oe3|Af9W8SvC@ggud@E<BZ7GSZIjj#W"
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
    "W2kN!@+zz%U?m!;lPrN0=^(QvwkGDO7A~2n%^ugHX|MOF7^)qqt*~1#%dE+%ttJt$)vr&g6RJ%owykTf!>fU?7^SGLJ+a0nDW{FFWvL4(E3oz{x2(sp6ql#7"
    "sx>9ACM*TFM3{Z96RyH2?yiQWm87^aXQ?u@eW$1zsTg>l?6L8vF)s?KV5)Pl9jry5?yw9hMzt+2nynwLZ?HtJM6gP+KC-<vldeCQyD{P%yq|Hg7bP<*0w+VQ"
    "La-&SW3T|QF0MYXgeKakh^+9fO|2d(G%jJRJ+ft~fw5Ar-YA;5yrjddXRMelgP>Bb(y99~D6iTx*sOA>sI4ffva!`F;;sm=<FJUSgRIP{dMfTRm$EJ?pCqNL"
    "=%od)UoS7TGpm5LWu{Q7mN0xI7BIJ`KAa6TB`;?l<*IqMX|2ko=q|peo~WxRh^>4rFtebm&$0lqa3aw#V>hX)Yq3r=ys)h+0<Gz(0VZp#KP>j0ysvpR6(EbL"
    "Ww8e-2eN>mTp;u${IVS`NT=%~R;n5{k+;bpZ>H(3Jr(M!K`Cr0!!7ErU#dea6)a9Bn4};d)u9nAx-QEsB&X9X44$2+jU>US_N?Zq45?Zz_bC=3Eh;T74l0tY"
    "ajABsou=EVJu3Do0vwzyxgukT>L_k1T&m(A3M)~hBBdQ49GG&f<g4E$og+OROe=IO3now`BP=ngQz$j5&nVX@9xgMh;jNJ(VJn@cFDS|>IV?6PJ|{7)t19EI"
    "Yb?i}dn+6uuBslT|Ef(Wf~cV;`YJV{B(6}aTd0+-v8hX<K`R|02&$Q;gP@tBX{djyl&GeyyCJBcCM&k4jw!1p0jxo*D<r8Y$)%_&G#>vRn68$n)v7M8=O?16"
    "Q5?7-Y&7byRIE9)C$1GMD>7=Z2diVSn5?X*6R|t7ldrKZ60vZr&N7=U*0q$ZBc@56K(7L|NviXx<rNez@G&8#U8Qw0CaL+XYp5=(C9Uu%#wDDo>MOl6X(>G^"
    "pCx0jm#$E)Z>KJ<BsJNzBP)X{5+x%viLq0#da#Hn$d$jQiXam!@*oGOA0_T3d@3BN!J?ffP^`JD;U|Btw4&A@w<mC?*C!w#wybTfE-1k#<DhRPU@9>rAE{HQ"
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
    "aIyWCWi~&g3c35RwX6ZFldfK@^|lHs2dXzT9<=Q(HYjT}cO}1|)HByGPqf>zV;8ij;HxyZv9`t}A);n3Jh;rP`LJ6!HJ`64UZ6I#PpOQpsHVTLo~o=eH7n4p"
    "POda6f2z_aW2`VF#<jVy3aJnveyoC^n6s9wW129hWULRV=BWrG7N3|bP_62rJ)xtd6DAof2C7%A-zxAXn5XX>94uWc+#@|FH>@`#r=jnp%ATaHGAxv-i>m`1"
    "Tq_8iE+i=|o28<v*e6G#9->yQ11ayS1S}4w6e$86wyZy+B(7Zqsw7h)lPxc(kgT~R_^D~E52XVoDXhk-u&T<edMv9cJ*p?J9xQ<-JEH5Z1*|-({U(epl%I?!"
    "x)eGrsHd!|N*GtFh^!{9Fey+hyQ15tX(x^-4y-{WYM>J+|0sQ^lBR>J1fUY9T_~8W!LDj5d!_KFsjTuSJu4@m_N!{EQ7o3MPN5Q~PNga-@-0s#$sduS6eu30"
    "yRJ8{{U!vdOtiAB0Hh!%prw*1&a9TG2_!|XEHSRHL9x{{p{G9~G^=Ydt0xq#(<Nt|L?l)%sWA+&!mw1dS~XcH-7gL(>Z(jDhOz}RETX2Ye69^CP^0>^@hZ+H"
    "yse9;LbINvWvMqH$f7zfaV15ohOAL8ueZuAJgQ@-)T1J-A1x;)C@XoYq^?^m=b1ewE~?O}lP9V(qoACmiz(qN6P@KHwydR`gesP-Lo3dxo~qs_6e}sJ1+7)C"
    "dMtUQPAcuEydHg^0j%7qRjp#IJFAtfeW{Bh3ZyKn<Q|D3e<lp54=m!Tsi%LceJjo@)u_KD;-nFr*(dTNIIbit9icC%zN&O7k|`XhFr?zFR4jxi5~|QFzL+&5"
    "Vk#dkkSS=bfGkg-f1W-b+nqeD60K#b=__ics3%<$n<uI)q9>)6-z#k_ZH<7chOLVvYp5TkBC01TZ7lsHxFysi=&f-p>#3=&2c>tdd#v`Y!y$g9EUQo_1*|tL"
    "yscfSKdu9@J+$dCeXv%l(5eKh=cTH!5U(Mys}vxrAR*Z<BCXb{wy~WsbuSFAVXiB%@2#n>&?^41kFMmisW6GKl&xa1y{$g0j;sPMr73)>5TXt%QK|~E7_Z=_"
    "1t==19IfA>pQVYb2PK6l$EfI~Q>?o(aU313p{|ImL#?1I-lC?cQ>q9mQLUFLbuDx%5~+forKkg?gRQZy<fq50WUPd)q^N?604waOB`1BP$|*x9ODUYJS1jVI"
    "WGs{@swh?&3Zy_Rhblm+dZ}!z_^fFxk{}Nv`m9Tz<E+;#{-1`VJt`%mE++sZ0IIhjHL9f=Uaavb7!p)04=hQoyCPPkm#Ijfl&pa+nx*!qwj{4DD<^rV{UkE3"
    "wWmv<h9_vQ8z>K`E3K!je64>eSS_tA0j_YLF{yv86C$uH7c40*;jEo3*{&z0N32sS6|0!64X&*tz^qLk6RJQYAFTSR1uO@yq9q`$D6Z8dtE`nKG%5fprl)`^"
    "0x5y8=d?$$H>^6jj;)@o`ln!|1Slgbf~EDa%&&c|ovb)0L8|&G(YDPesxNsX*rMsDPOgA5MW`>Xwy^#pbu<XC6syp+{i>5IP_Z2^oUBT!e;u8&Nva$q7$jUK"
    "XBo374;jC#Hm_5sov^XANF++ABCP+c?=;~oD5K-8Kq<~A04%#HZ7VA)$EC`kQzXr<Y$qoy5vR^4g(7sShN^)rp{-A>Eh_4$l&TdXhAU4bLaYa@%cgayTcN?G"
    "@Tw!3mn;<|)2&Y`#4I`_C?+c`{3#?X-z$HrCoT-9QLZu_0VOXcS}evUDlQDEO)JtH`lu-)dMtaM?Wg~(?5qDI*Qgk+$|%Q?4kEXx{VKtyup&vW%N>6iw;5il"
    "imidDpr<IQ3aX?jU??H3>>@WIcP)x5ACS(fOs74ocB1mD1FC;5zbTF`AuMVt`7CBFg(mbVmMFHS`X^$g3M}d+YOF9Quc+{?&!+pR=q;$MS*@{|I-^x34yny7"
    "O)DKND4CC|iY8<$tgEIcxhWE?n5xw#AFR!$4XT2tldU2wt1C*PGbppIznh_|xul+_c`N>_@0x)u#;Veo7o@|ht);mj0xX;^4wUCCf+@o-0<P{UUz$p%S}R(p"
    "lbiG@uP1$~K&&Sxt*F~06D}(#k02tc9V#y_@u|)u9;^+lA27Hc4KgpH!>^RFEx7-)1F-n3y(fAzETra&U#{Y<#is+W;V=fLprMJdA1cP23#_0q<}&83Ga%e4"
    "^0)md6|WF5X`=0+>8I~0haDoWOQo5!X01)O!5TiRE3oCF8ZV)&=&0GL$F(UZM6r9Wf2_4MMzw*hni>Hh!K}Nef-ior_A(i;MzNNmaV)c}i6($48>;d)N4HZf"
    "I<S?o5UxqAqc1i!2dnCzNvY&0sjt|mmay`t=_>IoHmG%+10@SPjIC&^IjHxvnxK#=JFE?`-lH-l+O4!E+N-A!jjar#X{|6Uvn25-!ygbTXs&NGaI~nEkgfJB"
    "yeqLR8K=6W@t4f4pA`Hl#u}EXNiAiqv81%8i5vzYaHJclXRJgcjjJ;(J1AkUS1GwHo~`IC@~p%vLMaO?wIK<cuc^MNnksE8Nu+?Sc`JLYAS_!SBpyv9(j;-L"
    "6_}wcYNgdHCMrxU)2mP`t|c)nzA5q+qNsr;@+_RBJ+A++lB}MhN3o!=II$<KHZ4RZj3}$H$R_`_p0Z7_W3W4`1Fj*i)UmxV5wM=Eoh#?8;HZl)+9p-0l&GDw"
    "kFB7rT`A7B{ih3`dz14qY^~WL$*d-<{j4W14<~jVbguX#?x{YmbE{FP60e~zCapXvy|Bup$Ekp;Qmjg?(5)vRjH6sE@vGn_W1~hb)ht0O;V5IMt0kVQg(<V6"
    "Agj>|mmD^w;VdyKcdS|~B_y$^KdtYqVJq=1EU0!G&MOxx0j}IEjig4Su&aZpxhjLKNt6Vr<t%2XJT6WoS|(wx_oJ4eEG!YKMyZx8EG)pO`Jvz|{i_BnT`4%6"
    "(Jf-Fpeq0><0<edB`FD`KPpBkXsQh)$|ydqp{bWAKc+yeJ*?5IIF&XU_$igHy(fb$)2TSCP$N~SAQ*=nFD`ANVW<Kt{VDGx>n&*~^rcoTpD9l(4z2H^87`+M"
    "-Ky**jiyhmovU`NJFT@XW~)Of7$a+`LoR?VxT-0lASq$3|1VCR;ijprbF7D|p|Bm9U@4xg;;NY`HY`Q5>#A|Dn5mAdH4`BvP%x{MjjnQ{sj-zX`YE)qK(lus"
    "UMB~rm@6T)sUC8zT%LF{hOAO711AVAQXx9Cc&O~EJCP3?1G2&@^dc9mGqG4MkEG<PT&$8f>$3YUG%U=eo2P=ThpFGAjxX1r8mWAp;3pX<zAk+%mn`h9UZTdT"
    "&#Zr~mz;DTQKHtbhAE;V3#U&k`YZD&7OT%Jx~OiZil{ZMaVa>kzaUaA+a?+x|EglE1S{1n7pya>KrQAdU?wyu>?a4Q&!?0maHRbxEvG#rC95$gBrlgKR4u3&"
    "?WMt}d?3=SpCN87sj0^+U#YJtwx?q)LMc3}5~?Sz$0ipoXqo{jw;#Nu(JNsf8Xf^DIxQNhrlq&5fh`!PwkOXl&@G}NBdqc&ub!7J2`hIhsw#LWgC{toaVT*t"
    "t}5B7ZY$89elCtE6|HG4{3tvqzN9#=nT`l3oGr#K_9jHFIih$e;;06ztQ;k&g(UZ@EF;<~P^V8IRx8S)T_7~9grVUlf2{c?Bd9E<rYt}uy(v7ZCo1zF!Yf`V"
    "ldKG=+^qg6?W8@dH6wbg`z$W2Z6sJKP_3aXEGAm1oUO_zeW?H{$|_tcKPU~Ym@C?>lpORXZYSp%W-K_YNvxSIN-AEiIjz4dX)Tc^`>g#Zq^Jd~dL^r;(ke!*"
    "_^WEF2(6<oKN&zIc`VK?Ii4=8AS@Ow{3eI3UM$C~V5iwC44X_T&ZWGb{VA2Kyep5WqAr}AX`&CQI;g`epBrqgz9xq&-YZ)rL9E%RE2LAcEgK^s$E`>x7cA?X"
    "BrZs-D5|xef~V*vte_Jr*d`DxRVl?4MJGWbV=99tfG6^t=N@t`e=I2~A**gI{;UTqpCoLn<fJMss3=*izNaKCHm)HkY$i;q#HE+5R;~CeI4p3aMJB``Kq&;Q"
    "g{Ob5rz$8XU8Ard#RoPmfvXlD?UZD!KqG6Q{;ZuRWGovlyeYk{8!MYE$*e6arLM&&i=WvjE)}7yr!B}Bm<{WziYc2bo~UmpJggZk7Nv@&FDTt8g{Vm)!l#d}"
    "aI9{sSE&dtQj~@xdMQ4v@1))<37N&NeXWe0gD1@@My7$R`J}fk%dDsz)uPuX%`8J9nI+Aw_a??7cB%QO9Vl#{W*CB-Xf3TO`>4XLlDIvttt<$xpRMpO11?sv"
    "?Wi%dW3I)i)iG-?Ag{ZstflL%fv+$p46vRi!!Crd(zA1~v9X=6PpxCF1fw}EZLU$Sjjo!oMzCkB=A%IzC8}ttPON&bubN7%SGW;0V6V!o0IYbh(KYm{E2liK"
    "HyHdVJ}R;(;;Y;#)+mssl&nXqBrJBS(5liY11)JMb)Xro0V#JQHXZLJ-l3@}wJ1}nXeHk)T_Hu2*Qu^6@+fmH8!XJLEUKn0!YU9b=P8ycdn|&XsHtZrIvh8x"
    "1T5$#94N=8ZmU8n@2zi|w;zZpQmzS@v#LlY1R=zxkR^nyD4fcwbFPLic`Yj-zAEY~aHiy_Oe|-t(yiO91u1YS2PSE#bt2}hB`$%e{i?zcl`RD&D4^*qrX&I`"
    "+owh;zO7O&<SG-Px1(UHp{aSS{-tB6qO2OHM<j-y2dy5VC9PyEBct0a|EgH5JFX8a!K&e`-z9&mvZ^4fimJyfw~@7~W~e_bgRRdet}Ia}ZmkumnWWt>)U89T"
    "d@Syykr?Br<(ZrwVXImzMlFmj=OIb0|0tI&SE;)!!>m-Rtt<knpQMc~%_?E4_^8XM!mMYkkt!uBoFBL=h%H<z`Kw1Q3a3G;Yp9$ol9+>|1gP&X&Zzk*yR1Pi"
    "#jEk5=$HthpP-hk<t2P6=qPutI;I1!38?+2n5juCD6GsTWUNr7u_^wpF|0eQfvt@y3#qfIS*XRWt0c}L^`#7=_^h9(aHct~<tMl-6Q@-x@F>x&tt)0H39RfW"
    "AEB8TS1e{Ms3M4~>m22%zbRR+<ryw45+<}Ot1OzP!KdpfRx1fAc_<R4zOKEa${qr#NT^LL0Vj~DcCC3Vr7Wzbsi^Cxm?avbxhPC5jIE2M9i<Z{tt^KvQy~AP"
    "^D8c-Ya!~XuPN{>{1`MQTd3Qrnym}1zO0KWm#tSTWFcs+!<^x)i>)1~gsO!lpeOGs2CPCY$P?ir$SiUwi5Pb*cq6o>)2<sV->Q(R(kw$MUncvh;H&>EMX8Cb"
    "d##fy$SIsBCoX=jWhy}^9V(h4LoKQ$VkPJx9j$LF`K6kzF0P}iIxJ_c8mQhWcb>x{QXm%^2PvB@X(it*ASw)~?xX@H2d&bj-ly9t<*J0Jkt($*3awQaa2#4I"
    "ZLmNnSTNhMkFYzjqOn0Mud&jisHmi<MXIK=qM*?wsIRLvho#RTH4L6Mhq9ltT%dxf0WK)Ckfa=~*RAiY$S}*SPcf1;-Kx8$3#|eWQK(j~6e<F+l&qnw=_t#q"
    "X{vB5Nvx11Ww3&*v$F6ty{?R=Q7x9V#;B96Hl{_a6r#$l!kxV-x1mBCTBLL+D59#ao-2#15w3YFD5ylIX)PwItsFP32Bp!g<|p+l2cs3Ju&HyaFs{xglBR&9"
    "Vk<Z!t0;gdJ*Vp!%`HZ%_^5uZ+Nysgsjb^6aVb(AyC8ooIIRvS=BG?5&M0K0f+S29PbnH8a;##ll`MOwO0Zz6mM;UbF}2vTYp@@&4z%8%AuY12HmHv=0=A{6"
    "v#-6hTdf|XXf#bQD=d7dL#-E{J+Zd09k|ya<1(WtZZiO`nyo#wGpGD1!6VwQ->gusbShx7j;y_`3a}O`5U}2?&?NbY;VrKx4X6#QI;<-weXOLfSFt;%6R<$3"
    "QLF|ni!ik)g04<3eWi9S@u}ObtgnWoEF2ZJ*sE8c2`M6{ax82rEhQ>0wxG$Vl`M!X5+>iRh$7o8J1L^5IWHF(QLN7?G$kLbR;`b&qb%$s1f~wF=c2GELZ*l+"
    "G%PYK>nq|cZLM1?pB|B`rL9yME19sTNUgxFRITSEQXqjQq^@nOYN*ku79K33Q!H4mi6^in<tq0djwz6&5v`^y$EjN-DXAPCD5B`B87K;?o~e_p-l<loRw0=f"
    "a4hqyVyp$839Z~Ed7T)nkEy_{psvX%ot|y1Q>}ik_!>5(4JFzwudEFuVl1vIGAt&o{vnbi60az!D=o1smMNT?=PWKFr7iiWiY)`D#v~Rg^P=;nysXkC`YooZ"
    "h%E~r;;2L{Z<VE}bEIacN~K|{4=ght-KONJE}=gyYbPtH9WAG=GAm##5UG`^(W(C_NTvB7m8pH6ld88Ylc+u@O01VCVyvt#s;nC<c9@T@Af_rPN*wR4L@i;f"
    "^QTKHAsRoYr>q_+0xIUH<)vXK9;}+I_pQ{fqbD9IH>QN7Qz<X3`l@8C9<Ix&kEk)DSfhER<|~3MMy4JtC@r}vdL;iM_bk&KZK|!OuB}%e)~b4_;-<x_!mGm="
    "`=N3qB_s+Z|EiRwKcM`tCaoK+5~OLSbf%>urL2dnl%{Vb>!^<_@2oJTr>tYA)~zKd)~hWiQl~SjbE#vjeJuB?Po$?SKCC4vA}H>x1|+<vjiXYk`YZ;lR4R#_"
    "T_-{v_Zcp!>#Rd85GZgRwyYVev#MDk)TwwZVyt1P04402My#o<M4NZ0O|FKiRIQ4wArnw3q$(CJtgTcW`7BDQT&Yf}o*DnF4W-(qO(<R{btVF-=c`sFz${EC"
    "7^!M3yDU1X>8FpV^QNjNN-4^ywJN?VZ72vU-K-8DEu<wWQlJo>+^nOl`zl(dYbrb}0<7OBaVG#PF)Z>W4yc=}ZK_PJ6s<;~`YTc^IwTgPek_kDH>Vz`ksu(c"
    ";3R)7TPpRf+^M@OuO=j_11WW=2&{FkOsX_3qo|Coxh9hv(<;y^zaqn;SFZJ?6{<9)fUQBR2`v>QX`y*4s3eIk7A#|~8?AR4eyHClj4QDvAg!<;d8-_&mZ=x6"
    "M=9l~`YD1b`>PWl#HbFgyr~wcttv(-FDy$fK%sgrAFCIr4XfR(F|iG@(z3#-fi(HAbgeg~8Leu#Ua;Y?O{WntP@h7rldrb1HX#tLh^hXgz_4R0KQ0@pJF$kW"
    "$*DA|@FxVIqpV`1bgslE!=$*WcdkIRIw+zw<e`b4nj_aBF{x{?Q>D|RjWo_KzN^=+9;SD!#ibghU9MawA1bA%F{hENvnWd}k1V?^yBrFqr72n{c&tS#0;o%z"
    "FRi(%*Q`gMs}lgK|0un#GNK5s{wy${pd{reFsuM9Ck<L8)~RqV%_%$>^CNGj1FeB6V<i+I{;HuW$SBw<6Df8k;jFl#t1RE8N-49Ryex#Qy((a-Mk2{7ZmdkI"
    "+O0sVBP&lW(4|MN<{ccX{vh!y(Iu%U1Sm48x-6Tl7OgZUI-~I=vnmp&J*Uhl-!0iCWF5_+PbQNhNTPtMKP;vz^r=y;xu#4cBN}onVXfe(_N`K`g(@Q@J|sM>"
    "sH$qIc`2%*2`#v!w=3){v@4%1e5@}i<&=FY>#GDU#VDe!%d7Y*eyRto?4)fi!YFzwAtYEWAtY-bEvR0s#V7tJxheG^;icpt1)Q6#k)Zh{L8(xzd?gaCODr0x"
    "K%fgOj4fa-A*~do^rm8{8mR56ZKyFSUo4*_8XUT+W3BL{wkEt5BBFq+fS}|aP%P%Ex~rL@LMCo3wJJ)B5heO8W~5uJNg#hK$15?Dn66W<v#A{^z@=s+(<Xzb"
    "_be)=F(|Deu&f87kr+!Tc`W!W<fVHi4W4_gIGy(=S*ZgoA*?#4SFUcBTdiQMB&ryv=AD!&LMiMay{Nma|DXvj#;FdcTdMS==%}A5pr5^`tf`ExmnSwYYN${w"
    ";;quDKOj>fv?-OU!<pKuL##|D<)w%yD=o1nwW=8_O`>M2k0N!gwW|@VKdoD+G%ofiQmcij395o8=c}A5iXgNgjU=V2keG}aMy_EdNvQ3U1S~@<1uBTBQ!H1l"
    "u&X($xUPsS4=76~S1co}%B15fZYxNjT%o_F1TA12&!Z(Kgf3R7VXbAX-zYVq?xF9fWGQ&3ey55mJg$f=^elNSIw_H>XDV7LORZ-o(IzFFO|4TL&6umK?y5;4"
    "3mllLiYqdzhN{x7ji*hm_o)gh4k$mavng~e6fL1C=B%A6xhwH2!mSXcy&|Kg_pJV=>zKP9$Ss#3jHL%EIIyv-X(r3B6f+v9m#_`8XfCs@`>mm^XQe8zge!Wd"
    "?yeR!hqEXi%`o<@Q?L4`AFa%>#IQuOrKs$%uC2Z&`?CV62ee2pV<Mlk)T=YD!>=<VFRsM0x3JJMxv#;o+OjjT5GM*QnXpN-QXN|~_@kSwNUR1ZfHDWM4zkOy"
    "ovlnQNGO~uEG=%R5-5u+kt(?=1TF`x8mJ_wVku>;lB+?W>ZL2BGOYG0C?Sg}qozQta~+%}ur5j{<tRQWVJz&bPbmGY*s1NN;3dHx7OmK-2`ODF1S;X7qooS2"
    "94bOCT_*}I1Sim^ETLGWY@vZEQY$T~7OUy1MI}-$(;>1SJ}f^cYc+1Jy{vJpj50VV^fXwc|Ecn_jxJlQ4WJ7#O0H(AN-Zich%&??PN-$AZ4o6g{ISBVB`Yeh"
    "?y_gB<g4newXf2dupvvYBB}(fEvq)KHIyzfV5pF+C8pc1LNLFkwJox$d?)HIk)>;{ysR#?A2HS*#3x0qH!AR}-zu!C+N3*|52%bQgPtv^XsINqX`@T4qnt>t"
    "FRZgI_926)1S~kLZJRSG^r$D3Dy?Cuj4T5#E-S^VTrF&=HY)TjFD+xOKdYcDs;$kWl%%kx*(qKr>@CbEyCFa<E}w#|C97H~*()cg%cG(!X(V!{xT>5eFf4p2"
    "Y#+NQVWXTY^CT`D&!xF6(<%L}9;&}5C!;H<IjWYf`KItDS1fs~F`xY<(XE1(&n>x|(k7=Z2&1K{j;j8w5TFPrJgknRgsjA>N1_ugC94r7Aga756{6}YO(vi!"
    "3Z{@KsI5dQjieeWAg;!%crB%$QKGD=XRWoU`=;J4?=6X}-5pjett~F1W+d;X%C6igPOOP3@T@#7)~ocCGp(VnR<32PS19bP=B+6w*($lM?IaK-&ZSzF9HcfO"
    "Wh`*1#h{KUP$FKawIs?TxS4mX(~Zz67OF-q=PG}${U*SndZ`GW*CU~<>noF~fGXE17^SNat*pYROC)Qk9HsatUNa)58o5ZR(5WJ=VYMA9-m`wIdad##Yq7Vj"
    "XQ}Tlj;Y)$v@U8i6|*TTNT34}&a4Bu>b0<@$1gRjP%C&S!L08&-L1Z;{w062&7%M%MI}G67%hsfq7sBGZ5ue1!!3%esjPV<FtXRL(XE}Nd8R|L3nUt#-Wu+z"
    "jF4QWfTEYGnyNRbwX9{SP%bT{*{YDN@TF6!Vl1a7bE&Z?p)JcNg`+Vk_N{lVODf}^)TG}lDl4|AmMASGh%G9duquoy@2AfznJuKGlPgA`6Qzx-lcm(D4=mIs"
    "I3&)cpee<xWgG1bs4Si-GNNOqW33}B#GGfNY%JcNaHYZ_2dKEL6{okQD5x?hnkbH~^Q3+h6Q<rE0;nIW-z68TjIE2L<SQev0<LtYhb;IfV5}A|Xek{h))o4!"
    "^C-2cprke}a4fefkFC6?C#KP<sVAnckR0o%D5|0-2php8#-+O~^(NY^Ijdr^f+`HD4lFXOhpoD*nklBM-KgZQ&@1z<KCUyfEwLc5F0kgTRWlc@3n-;AM>bBT"
    "J*(lMnIrP9i83;<j;XyVP^-EiFt52S6Eb6>3a_dxsxu+0TrPIAhOlX<gsmemIh|uB4W~!82&mApDXyR_o2mh>gfkDXxT(9W%rywA0jxl);Hyh30<rS1WUTod"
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
    "1g$78i!Oby%Q7q`d90P8N2=qZ*en;J#VBYv*R#c}46+=ybt%WJt1lU;FD$X7jvxfBC$3>Nb{q(-D=2ldkF@EgA1D8`$*7wrOs?;(dahQjmZEE{tsd91^Q7e("
    "A*7wFb1fVp>@OFb{Ir&>=cS`0$f<fYX0oBG!>rmUWh~s6S0n_jnka`UKdvVs%_#(vT&LBfGA3WGC?Q}e(i+#QlB@qJWv1jCIISrxrz$Ee0IXlFb)5gLU#K4)"
    "o2!4P6fFm<-X61}#3#)ry{_Y^LMddVQK@mJWh5ji%Pi54^(iMTAS9EjV<gb1jjQ1$lP)KlJ0zT^q^tg_!zuqE#h_y;@T4QA&?=lQUoKoG$|`xQS1VbfE2xj7"
    "9I7!P%%;C6jVd*+t1FJIVX9EBJgVEN2c^BGI4d`)QL6T*0<2bzA}lK`H=)I>sjY4#%$!9lQ?83DDj_?cwygdt4WpPWQKLMnJEXTGmns9USE~ILYpbj)+==fh"
    "ttaNH*(^M)MI=cp2AS-sJSd~ASg1TL8LL{V`zOvP<DsLU0j;d8w4eekU@Km!t1K}qF)XX6h9b!z6Rnq~jjLWNL8Kn5qbPN)Zzpmkx~69=d8uQkkE%+Y2`)h^"
    "0WF3siYH&IX(i|+mo2g>h9#LJ?<;aE46386-yNK%uB=9@)G#WtyfW&uIjNDbV=ytP1GAp6ZmcAeVX`W(e=K*Ze6TVorJ%|%M6d>_qnG=v?5b6^rm~W-C#XiS"
    "_A{}tRI^Pm2&^@&Sg~@mdnwqh)1@}Hnynx*E3t$q7@>r!QLx^s@vkkPqOIPl9V{-cYp)rw->!PB38oaR`m4dIpD?_qtuEZKgsuXtUbTp>d@Zr36{3D9c`|OZ"
    "=&-acy{ZMJ?Jg*+ASh3<uplg`KC2Eb+@Y4R3b69FFP{IeEUVn6%by}1qNwsNMy;N%+NcsJ87o4zDXo2?a;#9RDJTc8JtwcIN~(b<;;jv-l$J>`dovI#g&{R7"
    "D=4q5vZU~?_NjcddZhlU6DDD>R-%NcuO~LJg|9)fhp1UFGAAl1g{&B~4XxOz)GN6pc&C=KNU)Hv?yUeYe732nL8=`zm?S~0fw0RdSgWk4E2upb1EMOTw5|!Q"
    "oG9t3GcA&?-y;z$;xJ_`rj-Ass43bq*QyY(ldhkxM6B^CNhq)?maKLtaE|Jw+ATn%xv4fNGc3m|4<lM6-77n!-7Lzj(j)e)DXdnf#-|l3|0-fBwjK;85UEV4"
    "5-a4TC@AzT>ZJxH)Tbe$Y^<XtO0J(QB_@e1`>0Q*-yHF)WhX=^7%V`Wm#d1bhNR%8@ghQ|C>?H^k02i;w<@)$8!9&^;vpZYqo!`5tB}SnS)qcd-mLK~BrJ9;"
    "LnS9D11xGPM62{D8Y&hnNvI$lB&=K}@U2@VvZ;iu;HW{WiY#a@(k{rXb0l1%<SFKyfG$y>hN-Zlwx8sf94KO{SSSY}2`mY#AEpK-YOR5%!z=wON2&uO9W3Xl"
    "iJHxu*DCxY0<2ssPARx6A0`7Sw5{-_04wY)`JWA=@}zzxVyXloCo82U!W{6ckt%1W8m(-tY^N3{FsC}EZL19#KBbE)*Q>&oXsog*11g-Qa;#t}AgTTw6Q$!R"
    "11u0MJ12Xm0j|NMODMG{M5|6K2&}#=<0`N$X`+c3eXUTYXrMf+3a-?p>n4~g6sTsa<|Rg~LnT%ydn8IK9jU(}TPc042PfhxI;Nqhkf(jDpeqm;A*w|uMI4YV"
    "P^{!E3$3s$3#^JChbi-}?HwyDHzuGgogz`Jtf)C8+p4jtCM{+wwi=M3W2_h~H7UKQxGW?o`mTMdv!Dhd{wVb+cr5-Wtt`2uKc>4SI4Nqbw<QrIlqgpzPc6)="
    "UM;63fTi=N?X1C|XQ+58bRtqM?jkRwR4Ey*Pb6<DMIr$#HmWZx6RivvJ}WLJh$keh+pHj|CMeLURI2kQp{vasV<?574lR$U;VHT;V4U5n4kLb~v!WHLMk|x3"
    "?i*9BODx%)!>%l=BApZ>aUff(|E&3{*D2_#MXn_+z#H7Dyc%|@L95iB=BO~M_$y^9#w>}ZW~v4&W-X{I(yL>p->giktEugrEiRm{GA${qH65#|Cng%M<1BKW"
    "J}RUv%qfQ_Ocr*eVk4$5BP`jZaVg#_`zGHUwWgD$l&CSUoHE+3U@A<ox~$Eq?yx?rK`FnVcpb|urL0UQ39r_*{H?Pjy)gqNe6m8T#we|<<0`JR#Ic(r53EzN"
    "FtoX)i>??s8>{duLn?5xyr-<FoTIC(mMBy)?xKw=#i(^F@vtr^sjs}L1+KLyP@f&7)GlN(u{aANz^o#kr7Xs*5U5osPNi@vl_DLc=_?c^{wh->GNmJ|iL6_#"
    "&m~VN+^zhn>X<GawxNV5pDdfHnym?`zo=}ifRWg$7b=D%wJE_YrLD54WfUAN6|2H2|Esi*vZUIo(WwtB;;dV&S*<FruPVH&I4*gpup&yX2(DiyHYpV>=&rD%"
    "XR5=k5~r>w8>!4Dc&HZ}zbAhv5-6ChcqUz@1|vl#rks2yk1P@>3#-$ix0}W!)+U>+r>lIfu_HAk3al2cfUGAZ<)Y*%ov3{$xvJo%V65`2^q`HYYbwU8=BR_6"
    "c$QtMmmvhD4Xw8*+@pypnIz(?XCntF5GEuigP)-+fv2jh04js9kS`7}z^Fu~Zl|rS*D;!~;jTEUI4vrw^r%xRhOTn2gfTX$B_#Q)&aIZKKd+1@*(v|5!!On("
    "P_>+}*(?yXb*{FmcdPd-Hy65~U@QMG1*?xN^CY&a>!@O>hoG$`n=hLlv9hP7LakV>eXtWTJ}&>5<E|s3q_3MQd9hNb)-8!JMw!8<_@=!jc`-pQwk2P!_AVN&"
    "A+b-aH6hHW8nV!?)3XvM7AgEJ*&RwX(lK?Yw;27hMXa!?QZU50xS7~39-#~`=A-^CwXU5qZY@74Fs9V4J}vSqXS01Sa;&(l`k=w9oF}}hmLR62NhAZQ79hJP"
    "Mx}iuNT<lE#~FaAbE+9EETkMQLMU3U%Nd}m{;Ex@#G0S1lqWK-L#}(GZzBV$(4P*Xkg1U-#He*8bS!5oP%Tp)J*-|X=$L7!m$1$!3nct5q%3KzsVW69=A;ZG"
    "Ca5PWSS}tco~ynvD5G&I8Y^Zdu`j(Scd9`yI4tidnJrkbKPibcqAS}ohpeL_Y%FUcd@u&D`ZN`w46SXTG_FJ-5-|(6Y_F-Q>M;<j2C>$$MX#-=Au=&EW3s6%"
    "4m3}+Gp4>K4<*MiFDkUA-z$=`VJ}Cc)UC8H_$raD{j9qztE*BpGOX*d-LFC@ZX#1L`Xg2>V6DciEU71>I<D6_8m#8A*Rrml(lyYhh&7t3Sve3fC^#lE_qDB}"
    "BB^CCFf8V+>a0yPI5ZHeUolX!?kr)d61L|yuB<sSvNI>M3Mz)RW3lnI+%Rn^lrc#xjxk!L_qAcN9WdS<3@S#k3$>)QtErTs$*ue^?XL4Rwk{PZ$G1GQ=P4Di"
    "Ew>~a4k)>(>oFQB1}hY$XDsZg1}^Nb11OuZbSyg}AfC9Uvnw1jbtd?w(5+`Dcpy3`tSMJ4#4m#^%po``5iqqauq7lK2PHKxKAmqd#3R<NqpGZ{;Vjgpajd+X"
    "VJea?l$|Lk4J4=`nyP9l4J`hknkEUYWgfJr^C>s0nky==cqI_JT(DEPC@RJ(p|g83u(B<<B_!awo;Ka8538{)<+xHgyri71QY7fAy*QzzNH;B{Pd6N^G%<!b"
    "+bI4mB`P4E?krU-8!q)NVXQHzQzqIY52y>V!l$68P^_gbps<=PODXp${G=x-@h;@51u8}wZy`G%<0n-xn5}#`h%11vZ!tSCv@M`0wlT6Wc{3_8t~i1$(6{QP"
    "cdNH9AgV&CBd!rGt~epDUMk_RNVP|;sG{01uQ_2bWiCFbG$NUoxh+o|FRd;vge<Eo2r6T&5~h5uDkoqm_AH1i>Zl5?wI?Jf)F>dP+o|{}D=57s>a2Sw^ru~-"
    "d@9*5)Tj3=D5sGoVyp?TyQK3f-kxVDd#xoZ%_uS~<|Y-ZQKML>K#sR4p|1a|Vk$_f(JUORSS4$zP%HVbt0D?81gS8!H@KcR1UM))?Kf_@FgDq?jw;u%-yFZH"
    "!l(W<Z8EvFr>fXC3nk1ajk9>Wg0+yAKC%)xCNZr!J~*(kFDY^`;W3FeKC#}g1+8@~gQf>BZ!&4Mc(?|z2BxbrP^rANfvjY!gft174>gW0(=eEzDm5`1Cpkr^"
    "TQIvW^D6VMiKrtlhpQ(sZ6$xPl`0e{38(|9Y^h--ZY*#uNhlC1m!w{&`znvA`6nhUYA)lcb}OeLULstrH?7btN~-9ld9213F(|XHqOLhB?Ix};GcDFBFe6Z="
    "z?=aq0wrS@5vEQneJPwFJ`&>`-5JOp#i&NB6D}GiktYMW3a9ru)ixFps5lj>yS(5uc{GBz-6<`xZ?QtIB&X3f^D<F1*sKIJKC!ePKQR3@mogflT`0!1R<FY{"
    "ZZKabAgNxW!KmLXWU7&;9jQOACZ#+lT`fo~C@pXtXeZ65RVbz|6eNGEc%7b{r>MxQQ=|{5F(z=We~Pavl_$rjk|yn@cO4a}>nuwrqpY&5{ifd_$g5<nji_#+"
    "vM4PmjjRJKDXMHNCn~8Oq%2k+<|mJ)LnolCk1zl#94Xc>|D_kLIx#ISdM+9-wl;y9^EG-gperyhv8|t|;1$#-O)Yt{?WO@O9622p#kgxQxw6Y8`=NC;{IHHL"
    "05Xs;cd6YqwxI$w5hypex2O=bOsTdjKqPH3bGXH;T&(vlq^eA~xvm|p#IyRbOuGTFaIx#54k<dMFR}2nTdh7W_N>AxVx4;{^(*x%`>c5~P7Yx#K&V?RG%Up;"
    "3M}TWQ>i$n$t5u*Ga}|CZm~%$sV#z}BrGE_2ofo<SF<UpekxF<&nyk3MlR>2rY>xzB_vL;D40Mh@~e`n$ft#}qcE_otSw2ZG$dcF0~<6TO`rCq;;9}U#jJL$"
    "a4N=|4y<%0aHOa#u&9wCH>GkUH!UF|JS$HnHLW|QNE{@rDk{&c?;#c?@FM9cq^Vr0YAZLW1FSl$7OQR`f2^)3KrGm$%`BcPVWj6MT_tNQrl{5_fTz?gAfB`="
    "Ev!MRHW@~jjU*o|@h>hZlObcLSrG9lYO0N?7$P>V(kWplpCbP(VJK6xwk|NP_OX{Kx*lAtG$_s=0j~WZwW50$#4Y<O9V{U<k)fxoC##gGpRHRgMJ>#%Ii}LD"
    "#h^7gjjRc;C9j?^eIbIesVoyDwJ>0>$2Ji#AG0>9$E9ws|0Tw({U(nuA2re><|%EpL%89o!mO|{4m6K2KdcU|E~?cx^e=rhQL-$otFu5L7%|tY4XsMB8?*AE"
    "Nvt?3!!L2ISR=TdUa_jIo-E$5gROg;T`u*t7&V3|d@$cIFDxCfh_3P~l_{DnxgyXk>7e?mnIZ-#si;e$jjKhl)*~b`AtU1?<f03#MX+xuwk;;DkE{qRHl=Q_"
    "Mkj|YP$+D(_aXQ&m@w-zQ#7h1^)Pp=$Sd+Nzp@^z;hya@JFwO-P^joJx~pR+W-p4bY%u(#cC+C!L!gZrAFF<<>nrIl7B;9Ztu?+Y^rav)95FX8_bt_`UMt!p"
    "Q73aT#;?^h+n_);xh%pU8nFyG*D?#OH?w0Z;WNdi*|xE^xFL|NN355*8?5)R8#4~FyEU9Og0#=Jf;6Qn6rV-3{<5DecA|hK=$-hl`!`)URVBx)DmoyyS2rEH"
    "zpkCEpAvwcJD_qWl_)eEX)IqPO00z+Dl5Y&8=-Tn;3|KjF|6V%POCqlm?V2BL#&~yM<{VDNvutv#wm}er7STn(kr(uvoNEs_bYWL?<n1{{xR~b4XGw7BCYSJ"
    "1E>0_t}-1p4<bC6kCfJ;K(Laqr7FTHWU;*=S1+$H?5FLl0jq?ngtW>nQ!G%nv#xJ5(=M?ry|!X5HMbL_kfC6%ud(g5;i##w<u?GUXF0R7lPN_ddMx9$=rRT^"
    "Xti}J+bxeO7O5mE+pI7zGavvSVx<AD6s$fY@u$To2c7sPm8`6reWSB2_pA6T8!CP+s;ILkttbi`+83@QimL7`-={UD8>q!2DXga~2&OG46s3Kx_aq!Cmn8ov"
    "DXk~3m8J@sOso<o4K1uGcqfje<*cu%kglXGR4hoX3ah~_Y^igr<QAc<o+zf9-78cmi77%YcP)i2sVzUO@+n&xxG>HnF(A(pT{20k?5xizG$~lFC#jpOq%9ey"
    "`ltM{hM*uc1*YL6^|mmznzgI3e6(yW*sbBQf3wx6=&k6jnI5~dIIoqiF|;VL#UY_5KeY%ZZZr|J4mCisgC&WlWGV`*hpB!eI3UO`V<e-bPpOV9GArY(o2I5I"
    "-ljS-nW1E=h9d8+rX`oE0xHca%B<b2hN~ngc_f1{L#nE$rYET@OeG+!(xCjRnk@~cRjThOJuGUaR;H7tBCXn{e5jQtUZ=AwQlGjjSs^Db11o<mG%39*37#9P"
    "At*7R9Vm*X`zY5aR40ljr!1Hgy)BlabSf~d9jw->A1i$<L9KeLdM#F{*`hrhe=H2Ex+>hAtt_CaOD(vfil7Cp!zFsId$De^EUZE^A~f4Bh&PS1u`q}<2(U4w"
    "*sa<yLZkw*5v+A7@-YP~|1PmBD>MS7G_?&hwWReJ{+U}VI-VV>(I@60*RI$k?<uLK6Rv46`7B8(NTv)VORMlIC8hE#xvMg%{vi3RNT@|71h9V+Hm2gOmLokW"
    "VX6kPydmPa+o(3N^|2(Z(lN<3-n4?A%rw%rSU15aF0KW*P_0He{UnGluQWs`CpJ_wkU6R>Y&BUf8ZxdsX|OsCajQbA4Wap{t{+UQZ!S})Ei2D06)SkGb0yuZ"
    "Z5@#&b|QhW{w#5-K&=EFuB1mRR+K8C{jBAX&Z?iSUnZL-M6K2&aW1MXU8$fUJuG-Cry<iC+$9SzZwsiXj;cf}pCTTqoT`eclOm=nhc3J%E}_P&Cng@OwWk@W"
    "QzZzj)~p|r94PKA`mSXo-7!HfODt!oFRpj5jF}~<m#v~Go3WN7jIOsR>l;}nnkOwR)ug<ud#yI8L>{rMATSlE<*C#tF{xQA!>ReHE0?4eWhZeZ$S9j2Gpwbc"
    "7pcapfu+_j|E<6)O`h2+AFhKbs~b3_F&&#H<fj|1tgMc#8YrHy*DCX{04y=1Gp=zkz^Q*T3$$XhXt2*IC8}F2EU+&%x2;MbbgjcL_A|aKOfN?$EVYiK3N0@#"
    "bgVY7La24IW;4R91~kbs@h;skxGj*g{jMskaI4HHTPm}$)3k=Fh9j;nj4<+?POT<0ZYtX<ODj;IQz?}z6*53DrL8xhOg9`by)^o+XfgdXb1P%7#V;JD7_JW@"
    "rma1e3NGm^8?BNr_$5CpWiI$De<U9$!ma|D#V&xR88U6E5w6Li;u%CN=Bk+`=&EckJ(3Hn5-H3m(W=!U3@w!!q^wRSj;67#K&F?e0V?Sw|ET9EhN17Kai=pV"
    "*sMsm3YhCRF)&yzTr`n1c)F{mLNxofP^|{G*)&h4K(2T+>@@o*POQ^4$1nP<f;0v+(k}q3Ycb-qG_`s)qBIM$+NgFhFfi(}g|&&W_p`~YM6ee$Hn?h+lq{&O"
    "Hmz%_b}^$ZWvOed(=Rx$q_yrfn6mV!(lmiJoUL!J+p&EndLlO>)-B;IC9HQWL9O|s-7zd5<}6e(C#qGgORa3JyDkMFo~cx-I4pjo-7G0CXRLuM_^QGvMx;ij"
    "9WceK#VgI84z6XYA1uhK-Kf7LuPenbeWdrI`zbRl*{dipZzFdr)~TE;T`k!u*sJoYFRLY%C#6;@l&Wc|GaSqnwx~I)_bRNX4k;)tbe;981t<?C0wQA^3#vY#"
    "C83k1Yq8oS1f}$vvMk~z(4b<Dp(-CHNgN3v{v7NmX{DF6b|Nkuq_|$Lue0v42et*Yqo~ZUd$h>3a4u-8F{;(Ado}^J->*lmQL%cf{jS-!+_T)S*)VajO0h;S"
    "i#U0yFsp^RIy~C3N3dl$hqUdpH#3AXMllaLcP?wFKdqg#r>0`1P9@GLpfz!<2(rRCdbDD$w<uk*#WS|58n@jj=bCksC^84A4JbXW(KN^|-!ZW$$Eqc*YN;Ek"
    "RIRrrX{-4f1+6<LQzGW9sUvP33@&RZ%P7Gu>8Adswy!C!&>#1%BrWGA|0bKFjvqUsU8<Rx;VT}jXeG9+z$h6gBPmoTOQ<KOxvCegRjhBHk{a46|0_ePSu43F"
    "Uaz|+CMb}tu#oDhM=AX#maO%t)g!<f{3O{abe>J4iYY!Q9Hb{M#jXA&#I1y=kS5xTE~(!k{HtXjg{iYD4Jd~l0<Fy`@2uD?jiHM(Cb2fH-mz@2E2Y#dQ?^2="
    "N2{$g11>1GM<A6oIWGsV|0#bj5)j3$6SR!2rL0yeSu&a{Y^<-Rsk9z6q_8G9Ei^%?F0C-8>oejpyQ!lrGbx7=7P4%!O`~x$)vN=oJuz;z)UB_m;I3M)!7LTA"
    "mNWe&v#rvoek&rbW~`$w3a&)0&ac`g(6A)1ptVY=d#L%YLb=ebjVpeve6xJ5ZZK4^qNJ9s7%|~65x34XakLz`s;bm4MYiBG1G_aiCcO=``nqX42DE4~(6pSZ"
    "JgcfV>bz~aZ6fuz4XXX6vA7<&YrMxMRJ>oiA2*3N>AV@Qz@&U5Ofa#lGcU88OE3U4Z?k2xW35Fonl6^9>LB|z5-*H0a;6wIj4)KK5Umokq%#dEuB_ay{wfhD"
    "g{-$FAgXb+eJjZw-!govLoJ1_j4mNCqq5GZ!8KK<x*#eujIu|9WUFYfC8=et7_>O57b+m3-mc{@Nu*h;x-UmCHLa?vdoX#djk55odNmg`&@6W}nl8Ylr7(o5"
    "Y^7GO4>feI*PM;Hq%H2OY8ZO36)|wGVJ=}YRVEWKx3tf%5+pjXpsr3bQnOe!XRre^u(t!Q4mLtCVl0-bBA*{LC$}`XRjBwlp)@R~#Ts;?wX@)*?JN~2^rQqa"
    "m@`YL38;Lrvn^UJ>@q^JgeVTI)~<dc@2(Fdwkz_e@~prxG`A!mDyix*!L%-)pCL4)rYIb!468ybY_Rew^q>GS%&6BcB{8EU1-5W7LNr3NF`u8L8nf9cqA)e7"
    "kfjGT!!mWXA|+WgaWgX}Pp!K$Ej1vmFg9>6jwXvTB`%*VJ1C{EF0c|VRIb{sdM_w2c&X^DSENfYHa2suUaD8KIjuu2C7yb<(zUcFaV~GJIyFD7gssl8*`qwL"
    "WU!~S8l!_U%cc3RAE&D)__d`k{jpgugR+~k_b@uEm#I-RtGKA5JFSkjmoAd1KPw<894&Atdoe{Wg|Fl?fSLp}n5x~dMk61oUb2}hdoTzr|1AKhk}qDZ9HZ<m"
    "c&uU}5;Z-sIj4N88LQc%j;R2z>NAb1Br+c@tgVGJrmH5oT&?XfPPdgXsJ((U7`fuL8M`_;f3$R{fH*EDF(d@Ej=1Q!bR^rg3ZRZG-7J^3tt5{lfVyzI9XZf9"
    "AF$}9@F~PC8Yv+(9k353;;=t8Rj>l6gsTlP<D@Pv&#h#)y|OtpN~}65H8spA9=fM8?lkAAWUq;^6fPAlMX3fKj~)85K`huX128`>Bqv@dQ?cYM60jez!Lh6w"
    "=N%TJ0JmMRrzNW@vmj6_OQ@AH$+R9Mjk3tBQ>j9)BrR$rld4*-gE0`Y>@wo5M=cYqOsv7F9IXkcim^2+j3aWi+o&fnQ6~Mg*{u|-m$5>xWGzmvE44_m=&ubN"
    "1Fsq=T&q$bMX*1s<f+K894!f~U#y*|x-cuK1u)bg$fUoqE4mdcLKmi}aIt--Oe)E!ppG)E95S6UK(IQbEw3iA`>YAIrLmeeYbXOU$t@4IWv&@CwybkCGASOU"
    "uA539v%0gmwyfhcm!dSRF*QM;Z?cgVx1imuOELo~5hRx`eJHyz?=k$d&MAa09;Wdy->6F{m8)N>X|4XPlBudB60Z%cEhjavf|y5|Ua}-J$S67{u`UTSZX?XF"
    "N2+Ku#4UKPRxeJm=QQxNASom-nIJ1PeXi)V4=LHGMyRr}2Q=L=11l*arLG07*t4M*j4pH-Y_g6d@~djJ@3KL(r=~?IJ+2NP1g>l~1hLP!A)#P45HDygt+Mo>"
    "YpesMHZeml?kS_T60&=&skJYn|21r`!7R9{*fFdg{;B#g{;8m{cd76(Q!4i+m@sZ2Osl-7La))Re=q<gCa={p<{gf*C#pU%p0Y!)8!&bz3m$+eEiURVwXp3S"
    "->ge1SEV<!qb6h^b+DtU+pScl5-5JH8n4VNO*izdSSCa$WiZb%?XFBEV=V2e0y43z#VQ!8<}FV!Lb7nRfHBH5u`81^Ijk)$2Q@gYJv6tlajh~m3@bpc(yR|E"
    "c&8RMI5|BsJEWO3Mzz?i_qL|6H!1{}{j4n}>#A3?O0<F}#T<Jox3gm`JGJsPa<x6Mks~ZDsxOr{E4H$$+pUkNueWEo{V1t34lYb6W3?%<>N#Spo-i(`hb+vn"
    "8?w=|#GNvrjj7)<jj^9KAGCz3AFx8L@vY%8maVZLODD}Lbhx!1tt784^))D`+Onf2aw-9?m@Ne_OEQKr-Zfk>nkV-(PchrC(k&mTVIniDFEEm*n6A38hAy<N"
    "U#rxvO|=&#*rEiwaH!O+HYsK?#;|v*KP-VQKc*qFATe~bpri;hcd2kMQZ}Zq!l!?@e6^c1)UyDmz%10OFeO7ckG8rkccG>o%d}P@wy0jYlrv7KTDc9jKR2>7"
    "Ik*BR2&%CxDKrwScdzlb?w}1T<F%hEzOhcOu`DSp-6?Lgz`7eP_N2VE?XMFhpSL$J7PmSi^)a9^9x!nxNVQffnW>E}8ZnQtYbTB=cQE*?39wX|)vnwrJ}lv^"
    "b*8Db;kNQKh#-Xy>94~erZ$BwA}`?@3Z)n<@3crO!>l8#fhuV%sw(;=x-5||m#Q+eFeT|Ni!*MohA)4r$}4@fk}z2>t){TK3bOeeiL%|SA*`LKSg;eJHz*LZ"
    "DYt*9a3h*DB(SHm1T^<Bu{Di2aWE*e<~3|A+qohwDWoqk%(7ap6R8!m$1+GPg|Rv?IWiz5t}lf&8?WBD7PREIo+%)#{Gjx$dA0hl8!8{SmM!YA>az4J0j^B1"
    "%c%OXN4Rz{l&vANZ?J8uVJ{9eIV~Ql?=BIeN3y)F(zAXjNvr5H1u=H33b~Fi&9REBMl4adlOT&NM6y~gJt+n;<1&seU6-S%&?cFx&@JVspRgjW)ieT-Aum2O"
    "!ZJ*<`=hL$jx?h%ue2aB&AHqdBD9yOCM;Vu<~6vhgC*x9@w2Nm(5x$|JvJ$%>p9vp__B~I(kn==zcR})urx-f%B@PZY&3eR*OyMWJ}d;bt1+Uig*5NBnzV4H"
    "3$Tl%(zW5Sh_21KHMhVbld}>n*RgV>1u?=jOt4|LK^|i_oF@ylj;IDRSG8WGOekounynSG;im#LVKqCe_9}cWJ2nY4iKmA*^0Gv#l(;Ob2RMhUF)_BSpEFIX"
    "!?dxs9;HmIOtbB;{k3p6f3PVu5W4d&kGD}Ql(=uLyeT?16EK4}Rjo=Z)+g4h8Zauf<SE&!`Z2z;`>_|aiYqv_AtbCe9j$Y<rY#$^NHiumhB53k)vw60ur=kF"
    "w48moqO*@NIIM29KP`nJBCcXI<S&IRC#`rh;;Uh{KCXVJ$f{|!VK&Jyudwp8`7OG(;ITn7bR|=)yC>_ZeXFXpcPyK-J*X72tSNDiXtP~5**DCqdb1w1r?D=r"
    "tS+-7daV7fGcB1idoc*OX|w^mPptO1B&yi33@xiCZl(6KEiiVm7c3hrk+CNnr>{vdx3n#+g0Lj9NU}{cNi7JrJF1T~g{oLI1h(-klDF=(GO>>~thP2bDmI;^"
    "qNix4<gN!VNv>WoY%l+;<EhEBu(GeE5~-fD3OLHG^teB;=Oa)l*D+}=&@zLv2QIBMPA#k`12s9PRjtCQO)4(2XtaZ>wJM;k)wF7=XE1CknzT=>IG)Zk**29V"
    "BedfYs;+J}?yu<~Kr9V00<ps^V6<&ARJA}WKe4l^oUS-64YMh=Z7aL6Ju$Yc6*wlX_M5XLajnm*c&yJatg>dYS|$Lw7PC3A(X<0B0yuCoJh7~-=&gveXR*tm"
    "0juaLu&`k?G%QLgX)u4SVY9ZjP&4x?3a=9_-7q1#D6OHc6{v$H+b^vtU!HR%IWYn)8Y#uLHLnS>ld+Pj4JJvgSh=R5Vi<O*SGFLnvN-QAAGE_OmafFFG_QQE"
    "#V&ZZiKI8WbhpSey|C%DEiebVQLZ>Gd#?&KPOJy4qMS3djI|lGsUxtnfiM3l>#&C~Qn7)Z$SDaka5VF_`m}U7x}-j~RIfg?11}CWWH{t1LM<1#f~ldg&$Wgs"
    ">nTw-n69&_pCte+GP+VEX0h_GHMUQ!ey2_`%ei?S)2`Mxx2;3CPq5oC+%uagqB6m;zb~PzXE0JUg0?5CHKFJ&S+p@Ww5eIDa4sXP@UQr^a4!X_9<azFnym`7"
    "x-z4%;hgC*m$P{>(JgZ{KD7v#P^+aeQ?msylDPP)Oq>cT$1A+FB#_6iA|w_oPP#m^6tO9)*0w08OESAIPpvnx0Ie#pPL8RuyfJ&QoTc_C^f8Mx&@$+?lq0*Y"
    "pP|(#W3jw3O07Aip|!syLnsHXytKwF(=Z4z$*&l-%CZ=;Zl-gv!7@xKa;`h7NUp)GHLoo)d$O0YRIUf1tEd*Jt*lZloUB@{@-7#QF1L6vtfW@0o+T<M&Ma@U"
    "W;D*N6{dzPa<z~#d9*z$*{^n}f2$#-e=#RDuQQq;8Z5OgcCw5p;3XxsjWJNI6tlA_tTbLITC^6j^fNuIC$vki#V9H_1F63rx-%0mFs4E^_$!{U=CO(~&$#?7"
    "d#v}fR5hU{e<h7EQL7`Yku-g(c{FXUwXhAXYAnIDMYtF>My#o?t}$1waWQnHNHSu$TQLu`%Pb%?fwNpGgQa^k&aoe`jV4I6R=Of0nYNiGptT3Ch$VL}oUv9f"
    "Z6bEDbFI&{T`}0NuP}MGn=_5MB{8M5FE!Dz%&38>v#j<pv94OOf~~c)m8#~hjj?4kY_pdrX)Zi6Z#bwETC7l}n5=)STB*9S$uOv~Ju|7deK0Jc7&IrgF{)*#"
    "U98kH88=k8i=AApmbQ^4NVXTTL%1leb1e5T6tw>+aVJwYy{QekhqLK3i6wk7?yn53dbI4E1GJsF2DDSGbgN!7*|9UKo~lZ@+pr<6j=0RQ6twCpQZQ_=rl;vF"
    "douGT#;nh}9XUItinJj#n=XR0(6uA7RjM*EZY{5@q^X6nwJJe2lBT4#crj@xRyx5i45%)w$S}dMWh}q3?<ts~5T)g&F0qC#95^^Ot}u)=LA3ccKejhC#Wj<x"
    "J+IL*<Fz+6G^2?&cP~4xbt2NUr!r)&$GB;;?x)7IR=P#Fw5>ih8n6X0bhxE3G`1<Q%dtncEupV6Ke<n>QmIuf`ll{0E+}mvGc&WO0JvQ$w5VSv{jNK%qcb(Q"
    "S*s)~MX8Ln;IodTA2NKf|1;JzCoUDN)-f|LY$tpw*CD&8rLx(x*B=70U$_0G0yWJr8n*!`zAmLM6SC~I;Il%rYoI4MJEVj$X)tLp#knLefv?9k1+cF(3AcK#"
    "*Cuy0h%8mF*r<{*1})>NWVhHc{<TLV&#1|aDmF<m5T!t{rl=OQBDZQVC@~YNCN4xY`lKK=j;`-6D>Ry{Uadf;^s&^gKc_k*j<o5m`!y1^%`)e#^spJL;IpZ>"
    "p1K3A?5WTvO*k1f{;gy)5wcY=D7liT2(aljU^5t}NhxqRS1c4X{GLHLKQ4=^7B})WO(>NrNUhSgv9Jm?EH*wiM65k4_pnVTz%C86Y%MIcJ}^8l#jXOl$*>r#"
    "=cYBP-m%NDg{XtLc(joqI=2EP+N}kxCNIA*lrniLi6LLH*`m}n{G`{fDzPOm$+;J-leC%{L9*Pf$+!k2pQ>;%n6aL((WrKp@hkzVwze@XkhC+IVz9w1POJ+s"
    "wKAWq<gAu0o-Jms6dzZ)daJQ6>l%?UJ+%k80Ww>zC@G}0x2^OukfZ=85-6E2p0enr=`ic7kSV4nu`4pRQ!vprcB{Cy#<Hm~gEaX#R45fRBC$p`e<rClx~15t"
    "m?Akg>#-CkL9J~j|1bWm$}%9e2QgA4jjUU*XsAImKDSOQKP=<24Wkb$dbH&)gsls$7qCk-Z!-fcQ!f@Oav&(I8nxpvovQ@0C9-TKjWA-RF*gRCvMrCS%&XM5"
    "f1|B486<7C@v|8=FDs2ShO-YZBCkESDy{ahyt3Y|yeW|^r7>BwHLS!qAuUWS&$vCYK(YI*CNTOa11lu3j5Dt*)|#{|U9MxX6De(;wlG1bwJbz9!>vTISTS3q"
    "v8^k$O0#OPAE(^4UMyjj*f8*|2ehvwbtzsij<t=s3ao{&aG$ZPYO>Ct<u3EItu5cTOeuvgUx-1dNGNlt;Hm(huBOnjzO7ic%e4b0f3ME6$S;bTh%Rs}I454U"
    "g0wI(7%7z{;;?_P%(eNVQ5cD>)i8lIy0NgT@2hw$Rvsm>n>aHxq9nqxuB=!kG`L!{4l#TvI5xL0FD@uAg0zD+T&+~IG_AcXOEHbLlQgX`#WKG!AT*A(@U@U2"
    "ODoqd2eDu&I;!xOVza@lC#%%7cQAISi?ib_lPaXGf*^JyNUlRR^{Ec1bFgkI|FLbgtRM|DiL-{WJ){IIpsEBY*RXgu5hiQ9+^{jG$*&+V?=%!B!ZMSpyD&YO"
    "Ff5d{e<#2sKeJgXx+t}>o2yE;?j-iKhN%WGEHJyQzAOf}XD$@9%bxtTPPC9EYAt@Kc(`?>Hm7{5=d^vbP^Ox*E2NG!cr$}22sB0``n3$Fo~9Hy3pm!OBcoI("
    "l_t-)ue1U!qOE~26*H}%l(P6PVXK_26|cJ|;Is8FVzcn6sIA|%#;F%74=@n4UM5YvlPdSL2R2!<{Vw7ZFsv7t2`urq5UV>gZMnCpKCOG9^0@t>39S<{)wT4I"
    "@-R7;0<G`0>L|FbD=g(PhNefS7q4Qhe5*w*5wJzCIVWSWSSr^sWU5)RTP!D}DzN@1Ewm-1fU)W@sHy<4Lo6#Qri$q;Pc&t;1T(+1*DN?5AFRi{a58u`|F;OC"
    "i!Z&nDYw9|9WJ3XOt+M)0ji*^nK88~i8b*o@w5#z)V2h&)T{rMO)%9kKe2%|{;MmjoUGNXtF#d*OtG=3mZ%pcl(;vqRH@;dZ!&%+p00g0;<1{nr>xE{x+*L*"
    "AvhttY^aqwe!Yr2X24cHdcU?Yx4!>C?6;>qySS9Bo2j2XA+d@z|EIaEN;+ktp1{nxL@}luBf-PIjxlIEu0iTOEh9>=&nbYp*gDX$7CBI~jyH6?DmCCX<vE0z"
    "X{FOIZn(g@jHwN`+^!@k3pkdwueWn5N;eWXWw5X|vZq<L-K^C(Wi@!Pal0`xYBM-C3oFDh<uDYpD6lW2=>`fk);P7jBdp@G0X4I(4=v6$>oXUv-8gnM$FHzA"
    ">ovbTmaEw+gSDr!IyS;J*)(u2ovPNdza|hnW-;=n1RY8%F1T^Hi6yGI%CC>4@hwQZV73n<rY%z}Lbc{JHnU|pe32u*nzqv{h%|+`-8nh5dM?~HjWwpSyEvAu"
    "5u|Chd$}6C!JDMFU%TzC)HtlK0KJnVCYUES1G=fWnI~H>M56nnEwLZ8JvdISPBfOV{Vxx;cC_iXYdN_jOr)N-xisRqOsC&2TC)kMO|S^G+O}-0=$d{b?zJ7Z"
    ")is7S_^d3joG_lUSU2%5P%;aoYA{N&p)$KS4lcPQv85-xRxdp+Hz-Q6Dls+{TD71oAhO4%hqPcXwxD3OJ&mZafF=vHQz{p-6fU+i0je^otg$yJ9U+q~Q?T-_"
    "v8%7M^(oCU?Vy~qAtD>D3b8aV@vxe$QnGs<8nRxla4yR=X)#YYyEKKeZ8W&FL^l1lXff@!T{QBvU^e$C6fobmnK&r8QXrGKqP5|!DmKwHuDPx(L^8=O!?jbi"
    "B)06u";

static tronn::TronWeights g_weights;
static bool g_ready = false;
static tronn::SMMCTS g_mcts(32768);
static tronn::IsolatedSolver g_iso;
static tronn::FeatScratch g_fsc;
static tronn::NetScratch g_nsc;

static void ensure_init() {
    if (!g_ready) {
        g_weights.load_b85_fp16(WEIGHTS_B85, sizeof(WEIGHTS_B85) - 1);
        g_mcts.c_puct = 1.3500f;
        g_mcts.fpu_red = 0.1200f;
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
    if (nl == 1) {
        // Advance saved isolated path cursor cleanly if forced single move
        if (g_iso.saved_me == s.me && g_iso.saved_turn == s.turn - 1 && g_iso.saved_path.size() > 1) {
            const int root = (s.y[s.me] + 1) * tronn::IsolatedSolver::STR + (s.x[s.me] + 1);
            if (g_iso.saved_path[1] == root) {
                g_iso.saved_path.erase(g_iso.saved_path.begin());
                g_iso.saved_turn = s.turn;
            }
        }
        return legs[0];
    }

    if (s.turn == 0) {
        g_iso.reset_memory();
        g_iso.rng ^= uint64_t((s.y[s.me] + 1) * 43 + s.x[s.me] + 1) * 1234567ULL + uint64_t(s.N) * 37ULL;
    }

    const double margin = (s.turn == 0) ? 250.0 : 5.5;

    // 1. Completely isolated from all alive enemies -> dedicated exact / Posa-rotation longest-path solver!
    if (g_iso.is_isolated(s, s.me)) {
        return g_iso.solve_isolated(s, s.me, margin, 220000);
    }

    // 2. Certified winning partition check for ALL N (concrete survival path > max alive enemy Block-Cut bound!)
    {
        int sec = g_iso.check_secure_partition(s, s.me, margin);
        if (sec >= 0) return sec;
    }

    g_iso.reset_memory();
    const int sim_cap = (s.turn == 0) ? 8000 : 6000;
    auto sr = g_mcts.search(s, s.me, g_weights, sim_cap, margin, false, nullptr, true); return sr.best_dir;
}

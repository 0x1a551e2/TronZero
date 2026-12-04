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
        if (s.N != 2) return -1;
        const int opp = 1 - me;
        if (!s.alive[opp]) return -1;
        const int maxp = load_walls(s);
        const int root = (s.y[me] + 1) * STR + (s.x[me] + 1);
        const int oroot = (s.y[opp] + 1) * STR + (s.x[opp] + 1);
        const int my_prio = FeatScratch::prio(me, s.turn, 2);
        const int opp_prio = FeatScratch::prio(opp, s.turn, 2);

        for (int d = 0; d < 4; ++d) {
            int np = root + DEL[d];
            if (wall[np]) continue;
            // Skip if opponent has higher priority and can kill us head-on at np
            int gap = std::abs(np - oroot);
            if ((gap == 1 || gap == STR) && opp_prio < my_prio) continue;

            wall[np] = 1;
            int my_reach = 0;
            int my_ub = compute_upper_bound(np, maxp, my_reach);
            // Check if opp is disconnected from np
            bool sep = true;
            for (int e = 0; e < 4; ++e) {
                if (dist[oroot + DEL[e]] < 30000) { sep = false; break; }
            }
            if (sep) {
                int opp_reach = 0;
                int opp_ub = compute_upper_bound(oroot, maxp, opp_reach);
                // Note: after our move d (1 step taken), opponent still moves simultaneously this turn;
                // if our certified path AFTER np has >= opp_ub + 1 steps (path.size() >= opp_ub + 2),
                // then total turns we survive after current turn = path.size() - 1 + 1 = path.size() > opp_ub + 1!
                if (my_ub >= opp_ub + 2 && (stop_margin_ms <= 0.0 || tron::budget_left() > stop_margin_ms + 12.0)) {
                    double local_stop = (stop_margin_ms > 0.0) ? std::max(stop_margin_ms, tron::budget_left() - 6.0) : -1.0;
                    saved_path.clear();
                    saved_turn = -100;
                    solve_on_walls(np, maxp, s.turn + 1, me, d, local_stop, 40000, true);
                    if (int(saved_path.size()) >= opp_ub + 2) {
                        // Prepend root so saved_path matches s.turn!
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
                if (plen == 0 && !add_noise && root_s.N == 2 && n_act == 2 && nd.legal[0] && nd.legal[1]) {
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
        bool has_matrix = (!add_noise && root_s.N == 2 && n_act == 2 && r.legal[1] != 0 && total_n >= 32);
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
                        if (cq < 0.05f) term_loss[a0] = true;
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
                    sc = has_matrix ? (0.65f * lcb_q + 0.35f * worst_q[d]) : lcb_q;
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
    "G(5?)C$TUv!l{}!x;fdsueAQWZ7(x5JGAh(A-Q5UR=!5D`#Fp}6g5pTCAQHx0w$|G3^g)37dEZ5jjOpdbv*N|$-8!>gt%0y&9<p5;Iak1R=BRbYrQPMhPN>="
    "x1-T2gSQ?wg|&*g4zUC^MJoY4qp}UY2AV4|6R@H?eY4A{9ysW-!!$57Q8&@An7nQ|8L(<Fq`d7rc(hNrsU&bUd@}wu1h%ceV>5ram%JW6)w5(gFe-jAQ@JNN"
    "B{8!<?z(WXPrcJE^0(_cB{>|g*tih8O1!f^moVS98>-VWZMncSKeUs##uE9t(zg3N`Lb`lxhZflNHbqMDlREH2A=G(5jr=voVZ@J_C32ginO%4KS0hv0lXox"
    "B(Rb+DMyDtO+He;D7eA8wk0+^cdksXgRA*6kUUX4RX3V2EV-PlwzZVEMmK)HCA-hK7c?#(zpu-zOt2F@O}QAicEDo7_P>}id^ftelrHK#$Ga&#Gqz*Ar#ei!"
    "V>t`KV5p5GSvF?3%EGuf7Bh*!Cp>~SJHaly;XQ;rX}xznVmpaKioOUlbUFOEYq&^3Jwe7g6|<N?&p0|MM?d+!Q#Y5lUb`)-w>}BD4#0{&OgXJP1ifP}=sFFk"
    "-#{d=O+$-6N=2T&^sm&lhr#;0YC%vrF}OlI6ul%wEkS0jBsn#>)-*G*HbFDU6fu^*X+5bpVZ=kX?!5Ri<h#kXTSy)<2SN9~jXLBp9Ir{N^}zJKGPn&iEwUZ7"
    "O}-L8N;=K9SG5`}_&q{7LbsYVTCn%OOgxFZ8nkV(i9b(0tGLrL>AA7JWI0Q(EVsHo4LTgOF|kB8MmQKd9YC!pN3)N&usG$n{Ws}6II%$~^R+BJhCqlxXuUfw"
    "Ww|xFNWbX1W5H9sNjTEDgF9-wCA9^zVYaWjz&angCbY^k&a^BaC^jj$*0&NkP`+9?;jRg@BEDEWj=g#?HaS`~l)Otd1hwlwma~4i{Jb)~AH8!dn6)W7E36H%"
    "Q8@m&nlm1?Aieb}Geki-hQ0_s*0jjDK|rlQ#J|C{wXLG5IX(C__P5Zx*R`56Pqe4M<|(ebUARUzps#c_sxf=JMm2t>wXNtjmO%nB-@RPBM7PpDjW#AfhpjB9"
    "F}CWlh(L9)gSSMoQMNF;=OW)drZCAef4jIaT{R0luf9Y%kEIbfKsGQidb$oiwms=RWx44!n?80tYBVvtzB(qndA`-Za<FSY-nWP~jXa{kBE6QkkT?>$RJeb>"
    "H#K5BT)3XVpgG_$RJ19!#yY{Z=)4Lo__*M*(JGQQbS!PJ<}6gMdAt~`2)v^+f-M8JFf)0xx+v7D8NNI=OsK#;8?x;`p)+wfg*DJROC}Y!3A7rybD+4hgER@Y"
    "q`8f_U$D0~mNkbnGO02xT{)7fur-RJ3^<o3(zds!IW=iKO|{d&6*^BW+O=)9kUC4Z<GhY8xVXTxj4jo^3@(GO>?HiHN4!uXB0C*1(kh;+1T@*R#xb@sy}fL+"
    "0;n23k+0W3PBkz&?liGFqOC)>Yqiw4fhSP3A~h~H%QTO<4zL3@tu?hY(W})7p);+wxUR}7@Hig0<GLlM|1IA=pgl#yJhYHJWV_-$Z@6~3Mnr!=IlMeES2`a*"
    "@3j57KQ6g8s5_iE-7i}`V=3M_>att9B)SN-_CWKqJEitLFCC#jR5ZajE;WuidZSdf5w)<maUu(}5j9;kSTsAi#I=Prk~LH@<S@N14>E7C0k7mNwlw22U%OJa"
    "QZ;Wp@3qIkk2y#ynY8@07CT+G+PqdS%D6qV;w_!N-<fZ*`X>6YLA=Bq1Uzyy_#>Ar1T@&RqB5Vf3%=nrmYlFX+$HBf|1v^2(KWt0Ypj2^sI<qpqNRDX_A_9&"
    "u(j5=O}02Ucr_w3Z!ktN8ngkd-83aKoH`1y?6=e^Of_UY(71rW`Z-`U&a{KJlsbvF`n*9exVS>HHZ3<e$0<s(*Dt9qcf7GEb-WTX{x1}`&@)lBv?^kx6ux7$"
    "{kSc^Dmail$GlO!7OO0}O}p(qJ2ok;%{u@+4!u+-EF8l>uQ~m+QZskCC%A9C5xcA~^}04W<hzS3i#%nr7q%9%)2*o<TdxeSTP7Q{v!h0~voDi0y|Ah@TP)44"
    "c(3rMGqi`V7_sst>^M>{`Kd1=Q?ik<cr&Oi9Io-3CaS=*RIt1-elYzm1FvGU{I{#RP%LGw&8vs7!Ld=F6t5q!z_9o%36tG5{V-9hT(HzLSuwk@J299YwX7~Q"
    "o3Q#Pb}+%IE;2K)XfDqw!LKo~=rABR2r;iN9W+j*hAmSv!89;2LM0wC%QUF3v#6S^w5hBt!y}_IxiPvfgfdh&)U9<cnks*|sw&;Id$(#cGo>!F3$z`or6eh}"
    "nxv~BL@ul_5S(r@?XkQfFErdIF|$B54lfxtcr<gXDY!%(Ag;MILNM1Zi7-g8+O!F`moHs1qAz8vdp4uAUo48S$hGdWzpBqLCn7hoO{pO;$*tWs$rvfHJGc%q"
    ">M)%wXSU?3{IP|x;<Vkc$ghDTa<=s~<+0;63^N%uJ}hms1TYXVW33f14H4xv0;;SrRw<M*Dzc+6RHfG}KDJJ=ay7asNhpi5yfEdj>oA+G#Vi7j5VmKr{4QLw"
    "#;waPttlw27noTqrzl`FQ?R!v|E?-9<}vOa5Hc~O?x;Abl&EkRMy;7Gd9O6E;xQ00d^Pqoqcq4NP&A0Jt*W{#HoB1}PbuLvx3cFdGc3b7mojxS;T>SF;4c>{"
    "OQyK1>@8d?fj1|pp)h5)xvBWI-X=G(H84#uth3>?-k}nxSfhceys?=nWi30dIxQTr@-B?H1toy36S&PN^({iKnlL}2`7koEF(Le~7cmqv!zKMP3$+t5TsN0A"
    "TC^%Fnm3lLiZJ82*EH%R1T#mm*RHTJlryR`mo-u+qAnq~ASK$g*s4f4?Jxhd(J~A%SGCS85HTPv=Qsi|GpuPco-w{Dbgf#q9WSCWlBk53MYQFmxU$DJpf(z("
    "%r_0VC#nu7R-mjig)p=&05H(CkFO>!C$w!eL$a-`-mVh0t*}t3?6eH5c&)NBaJ0xX1haT2MWDzr<|#?A+bjw%*(f=zShz>3PpnX^pg1nGp|O-EA+y@CJT=TU"
    "GOfZOk+yrSB{B3T*Q$fBeK3`=VKJz-7bJhM6SNg3ov|P}daXaPp0&#=S}FRbt}+fTJhjy_NirEQ;xbM!D>9xSiKrbc1~kO7lqgZRSu^vknJvIJ>oxEktT=M6"
    "(5|U6|1mo@o2zv&eXymmv@A8aDzqyyqB1l#jI~ZNnywM8kFnS>=BXAn(ltM{5VSro7&VnFfiZ}(r!dT?hq9=zUot(iWw4PnYbS9vrZS!_+onb@12R0YudBnX"
    "7po<wlPlCL_^AxBue3BTHK9_hDK6Erd@*4&{Vf5k?Kg!cE1`L*k{_t2Q>`qq@vo7vO{Z<DMXnsUGBX&eeX^Cf+$nQ2J{nW4=`(*b4lnC4LoolaV=*+IO0Be|"
    "Z8nZJUbDYD(JI<0*rGiyT`p#><}mj)X|z5&JTz*w%A_^1(<~#j$Em|IpEHd!3on8z__Um~C_4l%=ddz1OS0Om%QqA$1Fp<5X*7#2rLeA|X{_Khzca`+{x3<h"
    "II0k*5Ukj!bg9O&9IpqmGbx;?PO$nm*ECur`7c8*Y&U)^RWIJTA+mKf6Sg0!(=x&=GqRbuZYjXDb0WbkJ+E;tKPscN{;b=Xn>GL|tEh~vawa)8U$?a_0IVjh"
    "=qQG*11{DtfvM1{6sP8>KPo9CAvFc8e<@xy61Y({pEdO{D=@(;TPMD{$Tg$0lQ1{7%(NUav^8^(nKO$mtu-yJ88u3@1v7f9eXwY<imV_o*{!~^L$k*<ge|bF"
    "t1v03C9#|=GAwnla<QQ>Q7!AVM6r`EkE#zbaI={(-?R0zYcol*L8$9Bs-|%?LbgRLDIpK9QZYcWd#p~d*{oG2ucMwWV6DNg=d;<SOQnL7o-F*euBg8+SFY%x"
    "mb3&Y4=fw1)U@d}TdE2sRImXy1F1SR(WLe;<S}b4<TM+!BeX#*3N9b9LolT;*)-;+k+AYLGpW@z*)i5FS1neto32r?^)N%Qk*&J2=P#Ty9IiSsvM!Ic9IIBU"
    "@h|<blCcA+RV){<GaPg&>N51A*Rj_ojxk-ZIiwk_f1MI2gfMZmTr!O`yD1woQnEcT=&C|6Ssgnz*e|P~?<njp8!h#yGbGzF)g%O~W2t<sx-Ow8Dm95RjWSKF"
    "IydJrbENgSP_ap|8!m%2?XF#}F}7JH_o_>_H?^KH2(4W%2rO>2mm$WZ@-dDwt}}-diYz6uBen6OcNZ0vb+^|qDl|hNmbiT~*EFm!0<T@KAgQ)8lq@<i(y@Uk"
    "7b=q`oh}_EJ*)^WHm#Jg)-^A%Yp#{6skF#3-!Wz}7PWUROD~f%va`XMxdhI-FDI5KI4#06Br7d7xvZ_I2sCCVgf2m)^ruxZ$T4T72&YLbs;>K{&#HW&PNvx)"
    "UZ_g82eC)E51of77O9H1!Z8CZ*e_wPt1Q^D4Xkb~0w{E@&aHT{YNGus3AEa?TP#?pbfqUR39{9!Yb}tbrYbThRkPQ#lpee@A+$0yOEej%8nRBZ4JX98tvI>1"
    "a4wQFi!3QGYorOJlrM%b7paCSOf}K7J~b{g04XW5Y%|)k4k_ZO*d<IY9<0$csxKrd0U{T$4=eYyW3j|9s4#7&IxnOx&7?Re2e8njhAzV(pdz}hW3}p~$};t>"
    "s=DO4&$#`rOgY56RIfccYqdc$E;+Bgra7~{K)vZUcDBf|f3^TMH?p@nw!Oc$EV+RrI5D!e0=`GT*SeIuN3(f1@V6K-uCqh1EjCZLL^oxpN40)9yB$Iw7dN9b"
    "Ag}(a1g-_POSs4)ysc(1BewIi6*R7~TQvqan=g#Jy|lbF)3T8@*|4{>?Y04}4Y5-`QMDYoyfrkXjHkM=4Y^A=v$z?!KfR4Kz9?BcA~=+_jWszo?WYDhLbb&?"
    "tFl2iI<L7R39+TFPd47Pm9+Pz8?!<<M<hTfus29DG$@g**{x=`nzz9$>7`&W549DvKr@-Ff;a>?Xf!&z%P+(>jxDk*%e0cLUALwrnY1}R(6t)2@HG~({jBM<"
    "0=G`PoVZswVZ9tQWuIO<2seea(={b5dnCX);;lV8U91bPA}L<Ht}ppLdAaGguP3v&dayY-KC1St9=a2|UN_w{lCldt6+CyV#kg|6hdGota=yE)(zPA5QaOOT"
    "xw8K@oU7C}LbWruG`D)JJGE0j-mg=&!!^CI2c&$n47p*ugSekJU%iAhr?l}pi8cJRZ8j#diL&`QuC?Vk-7>5;7qTcV$gCBtBsP|`jkIl`kFyvyGasEYdp8j?"
    "4X-@4Y_0OPVz)>wfUwpuNwEjCk~5Jh05~r=g|$h$EiL6WB`h~KLA6M@g|-7Ag|${by|c2k<~4?|z@rngueOOga<~V$g1s9w$|amS6*N$_EjARiudf9<A~6Lz"
    "#k3JNEiASyps!OgWj5QjayaOyaka{rvLxR&r#8DXcCLW6Z>{vUJGccXm8{A$QL#L<s54A7NH`ccEx2L3BCHv@*fb)dHaj-0h&5a~aj$W_AUnmVIJgeAineq*"
    "K0U`V6F-}%UO!yC<25q8`M5$oZn<Byh`Q#uQYLackgDLaBBe+(d?9}>A}yD-6DfTl1tfkj!m8OYld@eWV4QiZVJ2I&1u%^;$0gseK{Zb@?y#b+8LZ5)GAnwh"
    "SSI(aV6QwkC$?R&Yc&wB*fejkcPV=@5;Pqpg)q{uvM}#9udov?8?X&9ODvbMCAKXpc(Ix#!zutUTeEpI6{8xp#j*Y&c(fj|^Q`Nv8Xy=gpDQ1!_$Ci88lg}v"
    "&n{FmMk9HwK_{6gV6jlIS1my=n5c9vytG#_DluLd^eUXR9IisP^t7uaRjre)PAT!Dn=s3`oF#Fv=qU6sIW6riJ}5geX)WY3R<gw{{V=JjF)q|FhO<a1C@XBB"
    "ny_A{ST-0m2QXPSP%aoY7_4_SXS0y76DGJRY$t)UNS5d=0VQ;!Y%yoGbE!_S!!)iiDzM(GoiVqsh^c6=IW8?QEF}uDS~NVYVX$m4>MW0^)u(nQTPT^L^r88s"
    ";jx0Ux1f=;GMxdm9yAiCn=?+YT`+kosJ8Ak{xGh#12e3!7MhMP0JZZnL^Uk1kutrsr>pF!bg+!CQ?eto`YRu<zcfX%Osobp4XhBbb~KVQc`qI^udoZQva=Vk"
    "Rjbb|Be$$DF(~S>l&@hlW-oNE<Ep%_!YiMwT(kYK=`d_D9vMckmai=`8L$B@Cb5AsJh4AC^e%O=m92>}v@!Od|0ia&7O-%s94W)HQY()oBqPnV!6J^SS~3!@"
    "_%66E5Ho_X&Me9?6tLej1|gQLoGi31FseVS$Dog`D=Ye@mM>hcNUV@H0kp(2zA_*pHnm_b&#pMOf-fDnA+pFYTr7bk2{abD>91BWv^4!Mh%L~wu`awdeJm2W"
    "o2_TEC@^0qUAdStQ7r8yA2cj94=^q>#Hw;Q#<0|)1h3~b5~V+ykskxKbF$m7Cbg9{6EG4leJS}cnW?rVeKh|qiMLv@@vj@D5wa~XZXiUoQL>ONA+4jZJ*q!4"
    "<EjX)ZX+0+&!t?j2Pgk6<}G`!Ln>b~DYq20m$OQ!__QIYyf%@u6DX@MJFurLqN(^S&aW6U(y^MQ6)_qlORaCJ%P$x>pfJ5Mm8n;-NFqQm>?n*i;IkVvFDs?6"
    "-Y~*0w6-9z!>f*_MY3`)*P&IiMX|Ul9ICmnSE#u%h^3*eIS$}0z^Os40U28{o+!kvs47=5g|^PLkg-Lhji_9xVlJ4p!?t^?Sgc;K>al;VOs-ia87!!;dNaT^"
    "F0`*85g$k}A}|mmTdcvY(y%%qXED()&n#rLBQUqC-?U35wXk$De62~Y9Uw0@$E`rJV=QMdjHzBM!!gyYEiZK>87XS6@uoniNHIe+hp+>y`m-r6q^;JmPqwly"
    "i?7%)R4{5SI4;#RdNUTggDh{XnJsXqPq8;JO)pokC!jU1C9x5(l(deokSwP#iZzC(W3UG>1v8c|DYFNxHZ!O(t0Nq>d?IqNgsB`hw6Iv88n`$ykgMgjSSIc>"
    "2(bP%7c81Ld@dT7iY(_Z$FQj$?=Via-?02IIV*#$D>_Xo*0KmObu`SJ4mTkw@vJv8dM^vK04!}eLN=GQ5H@`-)+|sr8#SdlA~ZEDjxzr|el)+ZMm1+6OrM!F"
    "oHdp+9xbZ2IxVCVmZ&~9a;Au-Ik+h<#j6{&U8%D)9<c^Cp)3h87%C?$`!8QAI<FidG%zu;bg^SDjV@%XAT%d7Sg{*DfjNCOl&kl$ye;@KXe@WJm9B*~=r3O~"
    "=d{YCMYX0c$1m6_R5VAegEg-;y{P{*-Zd&Sh`64#)h=SN@-U>cs<6x~_pl$gz^Hk&lcL14G9oRoQzRIvswjN046>`X-?8VZ{4~cj<E}8O+pqyLnlL;vcdolJ"
    "(=Hz=Zzj4p6D$NQldL?k?Xy}m8#L3W$t)x^EH0z0bDdVN%Bs0B|FLSZUnGYpgf0s;eyzBnwlia|H7OD=-7y-hi>8J&TQqE`v@-&=ATY8jxiogLP$nfbfU{~X"
    "V=yYW!>`e^53WhE3^72hW3ZJo0kbDI;xst1NUrKMKQXJTZ#IHB5-OLkz#SnsFE(>AavcjV=_QRYRWHsgp|Qp|F*AHM4mTh*{3c*8UNFHi*)ka~iK)LaxFxWy"
    "B`(S;g|z3W7_*JHdZA!6(=gaD#GTr)FRpboCa;9E4lYhQrYzSl`m0l_FR^H*J2A7c_OL&)JTwM3sVF-n1u$+a^DynW&nMNO(K1`Le=ioXBe<`u2(3b}A+)71"
    "2q`|eW3M|a@G?fVRj&CdhpT^_doQ^rc(uE?YP5&0YN+}qY$@}sH?7X7SFzi(bFs1^SulRB8>9`dEU$^Ki7srZz8TN4C@JYNXDwu}^{g|c_M{guAgo3!qa+Hd"
    "pRH4>U$rQ(zp{Qb7$$Ef5h)lhR5V5`K`A=1P^NINBP@HcWU#rVAsr+n3NTGEh&HP;QnL0lCa%6RbhQUG5}^J#A2*h{IIoX2Ikbwj2($OHfv~Er<FqQQRkFo3"
    "DJ|YHO(e{;BedNtaV%sgP_pkVOEASWh_&9c-k^-MQY<O5F{NZSTA(B!x+EgEEUeJ0yD(g<k}cXa5~_o#?kD@QSuRtvJuKm{A+fct&@hsyT&CnA&n+r3^Dp|X"
    "xiOow4z1`ks<F8?ShYE~9<9f?GMyPQf}>|LSG9o!Su)}-WUgH>6Eh#Qp{>&x2rvUNcO-~4z_Nm`HZV!Dp1w@ETDKy<EH#O}<GQgp-MLODLOYo<cR4t{b+8*Q"
    "U%UCc9Hfl8f4ZWq%eAYxDZWd<!nE4H`m%kywmL{O8M8OBKsC^`9I;Y27O<(VN3fo@A+e>jm98Ev%QP!7`!C6~87~s55w^N4Q!F(sPpv{HQY(<4<S;5Nv9Bqx"
    "P%@3R;xc?Qwx%bmnK>&g)URkRg|y<VWVOvLH!#F8;W*{8rZ3zu^RJXIJG88@8?_!ZoiPKiS0nDMH#YyXjk8uK;xuu!6R|8e8?RQdin7|aj<Bb+g|A&Lnlx%L"
    "7BC>S!7eH;3bwl|wJoBxRH|7b)GBDHzc2x~sjrN#yD~5`T{BoSey1a&i8)y*U#|%+2({*|!L`9HG%)%x&^YU|FfYNXt*#_6+OnClTD6rk12Su{<RVuwXf~g-"
    "XgF0cE4MtjM76;;=e+f}W3)gyZ?w>}E4nE)88a|0{WoK@6gdQ|qPU?Xgg95BoUQ;kSu>Qe*EB)2!!|j%doshdaWkYcEURRuf;l89IIYJkthA%8v9*ORNid%="
    ")i}4Z!!8stII-?9$+Rf42(=0{6fp{~Fq;3gL^d6>YqJ%&+cYJ$kFcvZl(3SoJ+aufu&`vbC$C8@mNYFfK``I6+%BE9DYkhluPqoajH`1eKPus!crbY{_^%zW"
    "mNH2q$}&tdiL6(sr#X}=4zNHlZnO@q&$T`-4>9I3-#7@fQ7`|k$*+VkBDC+VB(>Eu*)aO7W*m$#i8k7_8?(Ho_B7wL0I_g4$**9rvasQ{;jq%QTduz=xHK3s"
    "6)>T+3@;z3Q?~pmye*EfSgpw=lr03TSuw6HdanwwI<OuiNw>y2kUdefQ=|GjqdCGgq(S~Ut3Y_Xro5oF<-6HGT)20k1w8}1B{?}W#5`oYqP(X%1ifsr*}M`w"
    "`l=PKlChvJ+bLZt*e41qm#!YLPO{!Dv9jW^Xf!;rA+3O{CAA5$V6e=zlQ!ujgsPq`ji_0)aHu95c`9!$L?F*B>Zv{~Af<_}-Wm-nL9}2SeX95=STqZfO{&YN"
    "_%UfLsw}=RJSV}iAhNltkE4?)R58S_xF~`ujjtmtm8AHpCYmO&Jf%;qLoOt=cd>V+r>SnUOE3{F9H$s7e5~0lFsI!r$E4jZr>hb#wkaa3)*>IS(yY@iWu-bT"
    "a<?}vVK1K~|FRRPgQxVZKd=^_YaxNLt1qUfj;E<9w<c>W60l6HQ!+-efh!`gY&9_~>#ex1XS5YBldn;%wzOWeNt<M^;xT<Nuar|QO)!HfDW)<meKlO6ODN>C"
    "q_mVQ@-(}qlrliINhj5}6)<5la;$Eyd8}8Yh^osci6}KOydy8JBPlzrKQ!Pd4=vFmSgc#G;4B2Gv9I^6E3Uz+*{=DfTq~NXDY4cd+9koV<D?9&CMGQ~DypQg"
    "xUxkp?<i<6*QH9bFR+HMyRw3@Av4XeBe66uO{y+2t1dIKptQav<tU^ssIzP&_NN3b3NGxQYcOG@v!zY38>G4{c`Q*KH!x2yLar{WIiZBC#<7VkWi-w-?6Q=s"
    "*{}UCb}>RMB`9k#jx?Auw5@%vaVMcM$SE$csxOW%&n$~DCL?<<L#I@$Cbh~a$}m+h@U2U;3a=}zkh9}4b|IK8R<L_4Wvn%_!YfEG+A6H1%PW|!=BO&Np)9wr"
    "a<|T_04~(4yQ>s2lB?;k`z&Im0Go4{KP*PE|EQE8b1Pabm$h#&>a?IL1flRTL?=$KPA_k*%_=q~QL*SG^{h~+h#)JpFr;uM^DgP9IWXCi<E@7%PP2cmaj$SI"
    "O|^TkMlT>VrY{jK^{pnfcrBzYyd@GbIiedeK&}t3f-+?<5wN(f;;x*lj1*BIWi;Zb!>n&Hld<8jR;qQatEPCbEUdMv^rwd=jjetyH?M;(oiWU)%&1GWJt@c>"
    "crfZBUNEO5X|Rbjn6dmZC8}^RlrGpN@h{IU<gjt6=%ETBk1`4nEvQd0xwA{96q6OOdKvsH@}LQ!#jGtXv@cn+4HrMC=B%Tq!x@1oQmG&&1};S~%B)zdurO$$"
    "yR04}mnM8LYcgZ2;j%8aelcV&oi2$pK&qRtj}Xf*jWeVzk*GT??kqMiy)iDbf~~-^*(Gx@^|Add;wMZeZ>*CgJ}v(!rz~lsPNr|5)-kszin2N}9WW24kSSfT"
    ")3aVMH!P{6>of$cW-qp(%P%A`3a~D%FD|ArVXqS`UoVTS(KO$&pfGDO7_dMc3o|aLi?d3y3p5EBF147i<FY`lnyOqYcBxXaYNoxe_%xxixG<2k+APsDB()MM"
    "<uLRvp(IwbJ*e@kdoE}wODs^Rf-q&Wm@u(0&a;^@cPS+#8!Ta{xvWt!-LMX_FtOG#w69wxcQ93~j<8-Ye6XslY9^bl{wy*f5U46FXr+~{)-!>!fTgiC0HTej"
    "UbNA%z^-2_%c`8Tbg^rlJhcO^=d=tkRIcbRU9oH$nmIo(2(sR>y0V<G8@HD-5H6A&9I)W9?k_*FTP|U*WE>T(e=tI%9<aSMf~?#b^&F-uTc|27BA6sC`K=MJ"
    "8??+WH=>9vl(T^^j~k}6ew`h$=PoU=FtyRGbhMbUgs5+`#x5bVm!@$q%ruQM{i&y-E-gd0o3djJA)$7%7^DHQ0k77q)vjkMtPZX)5En%%cdg?k|16)iuPDT)"
    "RHnb2&M5#efiQD0N-RDv#H8S(-nBQWC9EqfGAM?yL#+w2p`$XYo~6MwH8uFL20Co294rN`tfi(bIWXj~oh?H#x+VoMT#ml8O)gI&m#U4ZU##vd=B#otv9BB`"
    "-5|%XR<IqmS}k!e?5y!I`zt`K6t93R3$21EA}z}@mn@7iyt1~h+%z(=x-j!DX|xX~fGS%rBqt8CB`KJ&j<Q~>Xf%7WsWcZgP^}fPnJY>$fi8nI9WVtjzp<gP"
    "JT;6mp{X9Pow32LJ)RUf0k6KQXDoXwZLmnQjx*n-v$4gpi?Z7>XspDmKQjNeu(iIc{i|`Y7b5(td?j13E~d|^(je5Zmn~*4ovqBVFt4mHPOS?twk<fX!KJ{h"
    "k~JK%7_Z+mE3i>EUbZ(dJ~fjn9Icu$FR*+nfVI7}hOXhMl&i5UY_B4aVK7=N>Y$IR{47T)53<Ruk0ik|*ekNASSe#Ao+z=gG%6@HU$avz`Xs|FRwEIup)?gN"
    "X0pC7U@z%3JE4~`8nBVGZz_<h$}K%JtTMnVBr%~bj4=N&QLv07Gqm-#{IX6k{IiU*vMbNDf2eS*`7XgKc%ytT3o>A>a;msCh^RI!v7vS{LyVg=`K~B1c(Aas"
    "wGr5&wJ)@&k*|TC12843i!U`Q%CJtYr7a6Ex+sw?GA(hbXD>slsTjI0buJMvL$N|6ajwrUBO^B{3ohCu?I*P?%`Ug5bSZ)`jUcwBMj%$DgRlXpV=uTV`6jfi"
    "`6`027ATD~`6*d22eL9Wqctq2N+YT*;~*|7Rx2hfhBb{a7PDfbFtU9#MKE$WlQZ?9F)bmj;-25LA1t{kxT#pP#i)NHGn|$o)+w-_Bdh4A%cSEcD790p+OSnC"
    "ai{_=94uKi6|jpeJ1SPRVJ_&fEj3Oc6E5&5*fOr6YOT&PPqC?~(lArC`Lv$4%r6b8t1ZB=Qm+uGO`>(I(5sa!7O?vrekmv@w5ZrAo2>0Ima+mZRV)iMp`16P"
    "mMwrS=%CEC(JgE*^ebmIhp`$j&8EyRn=L=65wX!K4z9f&<1cV2AE+QTV=(-#MJzWVfGlXGa4ycQStu$isV@g8MXz<O7Oz&E>@1QfhAR)G^es}c&$5=J$S({r"
    "v!u@*L@2~0t0M$0W~~Y)oTzs+?=Fa}jv*B?Pc9lT04%aA<*fIet17#%)hPfeC$3~Fu9X!fc&oRhGovvq`K;n9tST9+%qAABKPW0GBP)wA87+;dTrChVAF*(*"
    "L@lW=>?O`KZZyoVKr3Q3lQ9h}`Yf!hex_cf>ZIzjoUzI>c&IwA@-L*Yv9g{Z3^4E{UZ?c3;IPi8MyzfxawJi*X{)O$YBeV>tt&p9G_2?<WiYR=DKZ2&udI$E"
    "k}9&LZ7Qmz0<dB=A2T^E0I)x@#W6gz4z}#CW-`;ad8mo7GcVw+8M62@Q?!6Iqcl9E2QdUTD7U(=khET|^e8K-$guvdbgx&hBQEDATdzB<(X=11Kq@h#JtRG?"
    "9<rG(4lY-)fvYVkJF^lm6SC*4{I%1rY_J-$axks5Y_)*1x-sUeBQP>DHLWVOk+He0`?72;+OHn3v9B<!3N65^E3LJw8m1wyEv@UaPAEsNQ?RG6&@hiHavVmq"
    "mMpTZK$u;&`=<7(5wF}ckgbm>E3T<6FPvf$eXJZY9I|Jihp7uP%cC}{60)eWB_uW_!maG1iz=!liXJB)S1XAwE}$eR6fo5>r!M27)+}VO&@{}YU#$eO<R~#K"
    "LALg+9IUz~3bA-EM=0tnfGFg$+A`CwcCh&<jGf4=&#hUo;hH6|FR)RusIe-tE1ty}Brt)i?=R}9La3^+PN;||eXPtZX{)TD%dHowg(-3?DYQT>JuE*o%Bv_Y"
    "RIel}^dx1gv#q77+cNXB&@gzgj;p1t#4cnX_N&P++bpoL<|Zny?yC1FvMq?J9xYO&G^}SYqajY9tt>Gn@+<$U2&ez1=`D{g6{u6KSFLKSP@wCo`=qd@ilLM!"
    "OfMBNxi7b{BqMFEA-LhKLA5uFm^Gd$!>q_JDKCvOaVjo`E;Gw9{Vtp~jkMe^B_I-_daArF{4!LjF0r63oUBN(wJa~Qrjze339u|IfGkKc)HLHJA+g#pGA=f%"
    "R5b^zPMYhqv@T??q%x{B(xytTl(bwjUo<x)J}ua?!K)!P@+3^LWwDp5rZH_Vu%+&>!?64<aH(RQl_lPy(61^itSpr!gsz~aiXKESEvY6c9xtb;w5Dkx!L3^<"
    "*f*%OSGS$BX0U?0$U8H<*Dzl;2`b^W>oRP)Ff2+llDucOu`oh0i7PX-2{f~_GqyE2rl(3boHd&|$2(Lt!#5W>xwI`eOtqS~11{{fXsQvgYA>>@V7wf?QZWuZ"
    "05@JQIk<<dw;QZBODHQblQrzL<hLOxqC3VzMzyT9#yQD7xjCFTo4iss!ntZVnxf#oz&7qJ9Xg%8GB^ytE4hiehP7wB=f66zE4(B$bUgex#yGS$96Q-C_`i=h"
    "?l~kp6FL1cZ?<Ey@id*b5H-%c?YK=j^f|vlL%O-SWIJH1+dpVRh`Oh-AGrcInk=5YaX7*}EwFOAb~3rRRlc3N*1Quq*)E17<vg^$wl!C_f35T~MLQuouDr-N"
    "H#e~?f4E&VULqj0fUJ5l<~Lm;Ew?Ba3Op)8*0ssC)H#toz&TksrM$wqH@SK^M=Bk^Kse<rk2)*905~kb9=V;lVYt@1d%vPJAH0V&KRjVM4zWQu*g8Kiz`tWS"
    "|2a539661%B{#IT95^yDB{%yyr?@mZZ#maK?7IEAkvo*Bj6Xp_D7tqsxValQ6f1DNB00r8zpdi9Gct_0A-+z!A2?w-X)tlL$vUmRM>I6EP$qmSB0GgUZoH*9"
    "_coru9Y9vMQ8PxnkGSZt-Ze(DEUx}Goiql(T|P^-)4UYC`?yfO{XoCHaXQJm{;yCxLO#<wRKEs90xe{*)vHG}dAO)U(m|ZFsX^^JguIi$Oga3ou)6{>B|%QX"
    "J~~T0I5^ZOqcp^{(YEC*PBpPPMz{w#oH=?zjk`s;d^`TEus?G``?-lUnz{Hk?k@biWH*#N>a*3jzcF^W%)VN>a<~RKt06NtAv}@3k2Q$6WiA-9+&YCj>%6@<"
    "e>S`>Qn=T!aW2F*<Rp5#Wj2l}5x7Aq2t4>ej<W=|?m3-3AUYs9x4fFW<+x`!Vz?5&_BKc*LOM3SZ#Y%JueeFMbvhZm$-g7C3%e9FRy->@<~7f??mE0KKES~^"
    "5IQnEzBp(wFt;4Ho3U-Vi#8OxKe?_r%Q+}SMY}z@q&p<7fIn|S3A(;F9=WGBxU;aljX2XhqpSwG$}yz3TD~5-^*uc~GbyXGs5+^>(KS4|AFwd97CRg}PrRTw"
    "7dH?v=(i0pKQSUUnX-GhEH*eXdboBU)jMuMu(DdVH94(4PC2AEv%K&nqq$)?gC^g;PdM)<(mIE}oj6OtLb<KER5UTXioa?y47@@#Q9R5#R<|0t%Q{;w+rPFr"
    "zOkRUnzVnf9I&3LU$y$JV!UUvuRLwFh_0)%Upa<8+p2vhL9Oq&ojxa^qB?ynMy)VFa=S{myRR5DdAVdgZa*YF^{I@t<2)j*+_xq??6=xB?zy_I?lg<6n>@EJ"
    "&9GIJAgi>dDkxa6m@g<LiLX_yTdkQYQz)yb)U`XOV<ilvOe(K3lq~Ei*)UixuqdB0F1K^8qpZUzPpvaHHzzNu#3`t<1E<&{Kre+b@vbE!UNL^D1gGz@5+&=e"
    "NUoSL{4EKh=PN)kwJ?yiz^?Bufhl;Xw<(t@U$0FlF|m6rsw^0>PpW^e!>}o-1*Za@6D*Rl6Dx5sb({>aaHSHc?v>#xJS!)xI;!+1VXdkrBryf9(yE3n7P5RO"
    "E~v~X0Vt9$Un1QuaigTPR;_}tovSjf(x~jI;IMbCiK@XeM5-6DhMv2ony|emo3t9O7OjD&6|RLONvX-S8lo64j4BDM6|kzU*(yh_iZ7-l;;mk$WwCLl+^QL^"
    "!>HJv2B~_e^r?5JQ6OO;6|5VqqN}_dy{gS2yDSy2iya3sTc;l>DJ%(@g)X2W0H@h7(lZAf38d*I<*BPI=qwvB>aK__-Lh#U{~CxGov=Bq$Eszk>#T&AFDE=E"
    "nW@byejIhHaj8kI)hPfd!JghNPqcTK46YTcx-YGtMytFdhNN5=y{fgSZLsndH!-`fq!d-A=&0BztFAPxMy)@l*`*z=@F+1YkFHHFKP+w|5U~QRZ>cRMrmhK_"
    "#;!3abFFSHNv3tD(XC0O->Ro6*{BdHcO`D6dMMzmSsQ6IET)C33NPL%dN5QIel21!7By`ud9lbSw<!8CaWI`Lm8pv<EU}8IM=Lv}@F=h!rL1bIL9hcHbS5XQ"
    "sjJeT7^M=dW+&gR<{$PjK`D8xxT<d{B`6Ue6fn-DH7MDxZ4L<vXCy(VswVxXM<|4`hOlF)uOs5FU#Z=z2Pev?nkn9^%Aw3Kwx)_9?xH-X(XGKONvON61S&DB"
    "e5U-arYhDYF|fm{g``;_X{B-`uc~yVOOjzGx}OB1r<GeH*{80oMyP$P`6wE&<}s`=H>~-gxvPpR*C6k#;V7Of6)aV)C9lFRK&x{p<SY5C%Ch_>J*Wew4I}^|"
    "J|-Eh%&=ahs4cIZ!!OOU{;`lT8!&Sy+OfGPG^Ne1WHL!7eX^b^7NzMZK^`)*eJ>X@uCGTa39^zf5uT<ghpMVD^{vFG7aood%PhmIqO^k;m#Oz7$tazv^r<Q`"
    "XrMK!G$;)%gDZQfA~1fXA~Ag^N3rK4tskK#QmU0I1RS2F7$w}SF`?HglPWAI*P(K=?<uVut|_Y`w;cwpq^&b0`6?hVOfP`2j4WcV9V`qjoUQLI3#wDDeIVkc"
    "6)!ijK&(HgX(+`jv!xrc*QXaFwkzBv9kCN76sv=??XXU$cc?C^mMbYJ(6jz8rLayc+bZlUg0%^=grub}2eVPLhbaju&aDD3F{ccwYp)2VGb;YAj;lW~7_1N`"
    "{4A)be6YbRaV+d8YOap6Kq$VeX(;HNTd;qtk1R#8R4LG)*|BXb)2a=mX)Cd=k*MY)2dRuGB&pu8NH9XMmajIl39is3sIoh#C@tTzqAS89lr!TgHl$N9wW!=H"
    "$g6OipQ`zynI#6X#;kO$#WYhR%B^>k4z5S7+bZ|57NvG9Beb=$HL%gF#V@X`JgluE3nySJcPj+2xiA{4(6BPNpsX&iK_sjoWi3@K>a$WE=Nbkr$|%Y$gt4|R"
    "o3a<0qA}|#=q@5MZZR7%og$+turJpvtgtz)x-FNeK&SB}psM^R53fBUL9wwV+^&T*>Z^UMaV_ekg0C;MldiU*7bae<2`N}6`6@RrvL=P7i?n8`|E@(c(HNJl"
    "C?FKAIIa4sx2^0g{IUWt53JoNGNp7VSgHpm?kw~$r>xa42c<%=(yT79k+90F&z<ThMyOLN2q(Lw?WA=xYq2@9b*_uBCZ9<#^)9n5F)aU_6s~o#!K=Km+#tIp"
    "{wy0Jl`VLtRIocRyCKOfcd)swBQp%H%&zY&qq9b+1f*jyp)7=^njsP_0WnvslrsG>cdaw346^w!E4F$yxU+*a`>1Cw3AHC6JFnU_Y_edi`>!~%c_qK5S~B9T"
    "lApkyP_VSDpDqG2t0inJ{j3rkz9lg%7`0oT_pdaoM=PE(Mx73(8?CXgB&skphOoD(fFO=1=`n_^EG~<$04XA}3$4yDR<#|gCNM=Id@))r2`f`Cbf)hvH=*w_"
    "2Cmksys=KKPA$eQmM_FBpfX`5QYE4;y0Oi$*(ejO6t96WBd~QXTd@!-GBOgCYAp({Q>sm(Lb2H@LMRI~{-(S!Uah#X>nP?N|1LwdxiB6rrZFfkPAT*%8>r!}"
    "G_l^JST9j8Ff6bkSFDV(<t<e&s3az`Hz{tWbF}RuPO&bwJ|+0B&nkH()2QwukFazwL#hU!_Oz&>Z7gG_EVfIpr!AK;Z!5^NB&<6v$fwk(Iy5O65TsbEb+kFL"
    "NvD*qJSS(ZAtwGXfhF&*vmXwzcr0_P?x?;h&am?<aH{1WRVx85@u8Hi4KW6i!=a0_C9O1}NuMdN!LZD+ZYf~12(6}`TC_wj9x#w8*)Sci!!&NJOe)s0XfW9("
    "wIe+!+bnLFg0CB~exY_JYo#Kv?j&)rF|qfoWU~$&_^s?K-=FBKFRptihbv1i0<h+(>6x!EL$QJ}-!#^nKsFqt8?s?5KP#oLTQ{JvCMr#w-Y{3Nda9l$>Zzxw"
    "k}i%a?3xvvDk#J$3@!L9si}mom?+V$8mVcd)Gj43Y$PPIG^S3naw=UX<1nSG04<>`BC&=YU$B`dv8JOhCakTcsGU<RL8PfGAe6c*%Cf_yq$gmp6)b@+{IC5Y"
    "IxJ<cf2SKQ9;I!ff3ajLb}?(1x2V}D?64Os{W9F7geFO`pr~o612Mm|lqo%`aHIV$TrZWReX=#KS+QNGZl}H*$SZ2AIwi`eRVuGB3#Y26u`h3}45eDFjx!i2"
    "6Ew!Cx-p%o_n(j{5i3S8p0Pr#^()gS^|IO;yD+G+)}Kk7bg_Cc)TWBHQ8QsQbf{M~?5)DEZ!QY5SSzu#*p>4sPOJ&27_D+F8mAem2C%3r)32Q?b+m&gz9)Dr"
    "q8)&ot*IEPrY+_u1FfB;0w!>@KrL>nd8%qG8LhUenI7IQ2%#se&L)_qBCG$XL@byvb{~7N-zFI;udgMqrX*c1eyH0d)tKz8xh=`8Jggida;{1zTdeS}0II~P"
    "HZp1{<tvM%?yKvq$SJBON-G*IQ?qohVW@ALMJ!FE60a<^KcP9S-KYbt_$W8EkFc{OlO-FU&9E4$kFYwkx3l%6(5r8&7BCAhC8Xl12DIUrhBW&oOf6(8V=C~Z"
    "Td2UXt)wz7?xhT@NTwd6gRj3VK`M@~s<jv}z%iw=UMtKnX0xcQNv(OU9GWGxC?@o-cdv6Hw6V-Ac7aGP<E|yKM=O)8bg6+YF&syjyR1K|0<pEO@USzkuB3A>"
    "w70mcd86tSD6tT!7_kkh_bf`HKderr1E;_#+Od(cBd{4LTq`&+H>=e!94$bvo2e`;BrR;G46|XKWvJ^iaw>?jtE;!L)2_rUg(&8%BClwv`mgIH3?$hb4Xix0"
    "KB=~*k}D#uS}?0EWvyeanxlv;-L-Zsz^M2s|Dleb^rbGWxv7A#%PIh|@V7j$+N-QFL#~M+?KD@Zs}E2lyQ>Vc;3qX3aWT5B?6JR`!>S0MG_;kg(5m~bqaeqe"
    "05FBE#3I+BO{(@TB`2M-OeX-OR-&4(&ar-~2`uxlzpH61R;ghpwlGJt#~i#YjWAE8yso_~iKQ&2G&OZHEwl(Q@UN3Ea<4D0)hO_#)U2(k<t-Gc`YXvOx2|?A"
    "OEM}JO|omRp{qPCTCU+T<g-38^qq7poh>aLOti(R+bbKaZX{VO46h9>VKM-)PqXc+WUP%YovKzVv@!}Z<}Dm7p0eJgQnBPFl_P(v3#xghR4f!JC@~VL+AMu9"
    "+9yk;(lBYQr?JJYGc4<^hq5Io5GZS<WhXH!6sQ>{|0s{5LZyzZ1gc^y@GL#3UL#yKNif2x$*oT;8YU&RWH4ki04|oZudFUD8ZEFXtFBw3inD|)_9rZ^2ee$X"
    "YOLj}xU5R7rLVBBU@;7|*)Iw+0Ig54WhT|J1}-5iezIRP>>1~=YOs(qxvIY%II!5Xb2Ch@u%v6RcQLLjovjJ5WTJ|&@uy2ENh}Po`Lq|IqA(>Jd@bZ5I<Jta"
    "t*baOaV#-2*&bD@+bC)h<0+D&9jOknma#0ZB`%XHbgEk}svv$c@T;LNTP7?t4={!_YBI{PovXYl-7Qlp#IY1EGO%!|Ev(uupfI{BNwVH4PpihPCM@7F0<haL"
    "BBS4@SEHk^Mle7u*{+kR38B}hpDl4E38Hr=vaoxZCMMG=J1e6tO{#(|wx@I|`X`Mkqpp%5$e-3I%B(9RBr3io!62-wTP<2KC?+Pfm@Hl<9WUoIO(?IVrz!(1"
    "j;SLa#wb=O%&HhLHY)rj>$1<W88Q+hxvSGI1+IN5kD!RK&Y#k%$D`}ACa`+2^Q|<lJgjXgdnL><sjpX{rL63!G%2Wvaw-9`uPI<K#;zF|bhwnRVKDx#_bbA("
    "{jGhZcrk`AfGuq^udNLxA}+F~3o@3jJF!Eqo-@s%QlrYUbF5`3L#i>c5HbL<Gq3q7_b{F=pRD056|kJPF|chd`zetx>@P^KS2IJd9j3pisGCkBbSL&PNGXW3"
    "&7{$u7N!EQIxwj&f~rfZFP;mrDlZoxADc2IM6!9D0VgFScP->CAfdf4T&bKabSs-KZ?IM_h8ry`R3mOG!zfp!@1f_WbEw`g7AQ)h6EEv1!!MgOMJli$`zp*O"
    "oUx)Tu`to33!n=y7A_7i0U|cEqpT<^46Mg3X|U2GBB~cGQLI_8L#*Z`L#26>S1^Dp)vxs+FEC23?5;MkOst2m+$p9Ev8<{wz@@w*#V{hN111xh;IB3&wk@?L"
    "9;_Ct<0@V*8?z!SZ>|-wfH8`#3n^?Rj4Gj{wY0o3Pq9q0wk_~8Ehs}VRI>i9qA>cjEHj;{lrhV(2PkbZS1lZ|G^;8t*{z1CEh%HBoi3WG*e)cNDxBLb45^x`"
    "oTEaoBCyt~STFLhW2}5JhAbg1#<DB0F)22#e~wYF$syM-b}JaK8LmgRfwuKAEux9D<De5L2Pa{w7As-1R;>7@$}di^2rVeFsj$?nK_R^<h_5spj4y>NGo)^*"
    "o2fpm#3xj(s4BNEO|D5P^(-1J$fEZzh_OzckG3_b+^MH6DK29!A}r;o#jM;dsT|%dur1@N|1Cx&)HARvovgAf^CU?v0-4LPZK*i1w=8m}(5t5^nWD?2C?s4a"
    "TChANqa|b=a4eOrniwxG{weGxeyGDKg{%T0N3Keyfhn0WIx5g8FRPj=UbGUTkR8LMF{oIoxGkqHfU#e&ysf~fZ7}?*Ml0d0>?y^kyQz<+>96A`E~lEH>?<Ry"
    "ccHPW+o_<hM=I$pRI<CJW2Nu5m@g$FhNb=}iL!g6^&E4Xvn!V_f+036N~uj6T%1`a&au*`XQkn-XDGTWqov>|NTk#yQ?Y`nttC#Z&M4Zd?<!3%5Ghj(k(U=4"
    "8X+dO_p0BkDk?J^qpXRi2eS;Cq%K626ft9`KNymZcOK0!#V6^mtgN;%Z!GpO3ZmXDucJM*pR1v&ohiB~-n3h+0xtKg45}NjWUj}t&MM3%L$%y088a%XS02kQ"
    "ej>rLB(gHJ_%QCV(X%SA4lFgUV6^=zMXTPh`zQ;jjIY5ifGk)oWR?`6;HaFeBBgVdL@*DpouV(XBP_2MH?uUcttl0@4J-MuRIy8?b1^e3?4m&|Q7x!1_^+uj"
    "ex?nmvMq10U9DB96)OC&ZY$reHZXRt>My#jK_p`^C@dDW+b?IbORym_ahi^+c(lhR4Kgh(j5g7#*fJR@i?W&^=`A6kB`}b&J+CFK{WOsp<f$1fr!D54p{!7_"
    "_a*8qy{H$cMw~CNm$S03TQTA!*f9AtqOATTfh*pq)-DpUn5Ne+*Dkd&Ca_<vgRdzmLnaI^hbY@HR<O=1;4K3y`mFda;-=FpP9R+`UnM>t2C?X=CbELDgDi9^"
    "TdiF>m$Vfz>nlFDAvDZ1KQsZa9JvZM(mfV9=r?aUF*qr&7dbpNXfiXfMzJBU1vw+U{k7bv=r@8E#JHig9X-4-F)qzI2sAA(54?#XCN+kw5G@`sxw?9=IyCez"
    "7PnzG|GIKA_qX`7UbJYuOSrMG9x;F{^fuhQ2dw|O1T-f#z%a?Q20GHNd^Kn|aWFZ#mAA9IIW}1|Z8%T505^U!o3-OO<1Sscel^3hEh7!J-ZY>!$vu`d-?F<k"
    "!Lo!pN4mx`{kKFgc(rP*Cb5jTV>P|H^D!8xH@W$<%r%EHayJROBsqjOm@!W>Qn~anYPK}Ht~EO==N;%J)ih2m>be6pwlIXW3q0R7nL0E!JTcrhMx;hGFgXu2"
    "<F+I=VY-zwNw-R}2(((fKDbG^6Eh4c9XBhzCaoa4STuGuk}hbp?m1bnF*T7mv@uY*X}E~E8#a|OxHs{+Xg4=G1h$$u(=Q1#v^ChWs++4W9W^nPu|1<S3bZ6O"
    "PqPX-wz|hNx3?5BPAoR8v9ZfGyEXZ`jxukqYPnmqWi_NSJ2&jP>Np-Yi80+X8o7O~^Q|;Ip*FiIRH(TupEM0IG`rF@hAHv05IpuYsyg?#05StMf*mk4Z8?iH"
    "G`LkXbhLsrBsOV5XRM(--?eo($TU{AeXOLmlrY`1ZaJ~8<Sv3ZxiJJeYqDFtrZii!{4%+@Bq}|wZY><F=PJaq;x~q@k)nsCPBh#)!75X=6*uLu@W8CJ4mubp"
    "{jzO3RJy@03b-yXa42f1d$3b1Ks5ilp)we)Cb@UA7d3J*G&lRXGdUnOiZSytIJrEu?5_Pge>R`9%O<iRuQUT15W5*QDk^HM1w2kPt~$j#e=+2><(Td>G&(Ic"
    "1Gn`xnY#WlySM+dYA$oUXt?OGIx+_=wl*2P6|2U%&NPZOyD-MI!8z@%IyFl;buzEH`Z995JvK)n3^?Ptem6Hc0=0TLSSB?xhc(Tzu^w`?8a16AqCJ5%ma!-`"
    "r?ZhdrMm4fO1IlF1vfydO|cX>;57ES{xTu4Jh`^BJT*r$f;R)YXE_EoR5C*|BDwG#IWTWL>or`jT%B(yuryFC5W534v#*q>3_QFt);gpxJ28~DqNtBEO*!N="
    "s<urwZ@T0(z_#hK@F;b>Ot?m{Of)nmrZ(}s1+ZJX<}}ka>oC5w{5j~XMm3K(fiYjXN;U4gI5uay4mjDlYd1kPcD2tqWud<_Z8b}=1S8QZB{fa6vOPXErLr3}"
    "sXTSKN<Q_vb3W?1?6u`IK|lYa=(wIdN4n`fCp^qPth!{nBe)Ac-l|Z#<GPKkpge#%6Svr`U$h3QBDs`2GrV23y*$~ySh$g+t-issM!NK|47dWc#jhv2A-(9n"
    "cCx6XJ2VwA8>?}$Ix#l0aw%D{f2xbB39oc6qO{Yjh_QvRMX9H-J*1T_;T@o}U#ohweJuktKeC22(zG}*9<X4rQXye4La?r}&97WB7Oo#GSR&4>>MIelGqGPU"
    "4y}%<L$RqcP%JkvEiIq1qN!0VT`rfghps}f_9{cI$Sxlpvm<h%kT8%e1)j+-7_lg~&Ko}~sVH_Ur?W09uq?SX<gDW`V61a3fh~lru`1s!S+w%4G@Y2QPOO-+"
    "@~xGv1+$~KJ1{q-(kG3lpR@n4Z?U2;J*s%FE2GV@=^sKcovO~NjIqfr@UVok6Rpj$iY-;Ij<E1Gd8e1D7O&W>UZ`I%^)Ll0@~<JaPNh3FVzdaanXb03L@+NT"
    "uBxIXPboAcmm_qt3bbh;0Wd1J2`v+);VJMfsw{gfs3lFZjw>gvoTdzxtFSRIODvY8nwWDabu{a(nI3Yi0kln=aje=dJg_9RR589Z<SR=n11i8O93l@Vk*}yJ"
    "S}$j)3o`B`2C{1~;Hcd&?yzU8b+8^SqcE5)kEk`TEV9qEk}S)x4X^z!+A_ViTO^h-pR`x4bFT?Fb}=C@rmk$R>$JNYFDO^3Znc~x2ei;ANvEKqeyoo(vJv&L"
    "ZMCzg$(@z5Jg>YfEU=ic0w)}>?ko#1jj1QJtE6r!o3g{Qy(x;WNwYhu46|9aq^-@BNUwLcKQ6~9zN*V1=c`<-ji;}(^QQqSv#+`@GPS>}yD-JH3awPE3bQe*"
    "8Y7b}&n+M(;T^jw4kVc~kE16qNt#ZeUMQ3)a4z+%f}X=MD5;enu@lWDSs({4ysyA4Vx)qpnXm(`Pa&(MH8KJ$E1n;#n=C#vA1pj4buFr{03#D7FDdjSS}d|8"
    "xvD9!;IJOG7_Sbk1F;FOV=WJ{gRGITt*|8_=%WUsv8>3cT`Hs_z$TZd;V2TR9;TwLY^|o9FSnm4v^HX+R4eVZ_pf=a11d-q>Ks<FNHJow60GR1@+@5~dL8>I"
    ">@ohJUbP#vvam%qhb(rTcP+BBZmeb;K`z5I7pyuji6rW<-!tv4*R5NolB;bov@K#Zv#ReZiZpVk1(AF(J}(KfcBR@PCbo$&pEL6`pDih~HnKe}rZ*+5TdFH0"
    "x~-|HNS7L-(JWRj$1lUD1t%>mUMPJoS11gpgsEL8zbOeO>m}Q#1*Z_KKq}`YeIH1$wkVUXk}=<{v9Vw*?IioH2&2TPg(>@}ov0(NFfHt@)FkJtkg*6Lm@PG}"
    "$T0q;LNFezsjf-3{}~4~Z7}vQwxpRcN-!L?2rn$IeSt|Y5HP8&YOA&#^)foMrm!cm=PzlcC$7jSbgcp?ge0;tDkmDTpfE<EIUlesv9ejGystwneVcom>n-S@"
    "cCC`E#V|xM-L32;=Bh@m`5-wk-6<fbuCG$CZL;65xhbzOn=-DU^)B%&R4jEW1s_5qODt`(Sh9mON-*UxjI{!v_M@XRBCvh5&A5IzzbUXSJG2<2dba+o2DLIC"
    "J}oA(Mywbf0I*yxpfE_RS*TjLCMdSCU@ea=a<-~2r>*a`^D`wU6)nWDkTfo^II8q0XeH^bhOVR#m$23}iK>n)sHGq-sjR7~XsC}gW37TLw=kz0udc1A6Duev"
    "jIxC@8LA_$SFhc%l&Nnt<0=HSfHGLKIjw-S!7Q>bU?F<4sIv5>4Ygk|mp2P6F0Sma1h2WV%PHn87qNXT(<iW~-6ISn)3a?f-KHj{6|=9cLZ%3;2(uKbT@?%}"
    "jk5DEgDVIy1h021m@k{EG_4gQV=*Z-vZ)s_8=(}htFutC<EvIGcOw)rA+BAkyQyNaXD)KDakA7gFEmxFWu+0aHKL*}aIShRq%>BtOEe2HfG^;!8#It7J~270"
    "m8u;v_q4+;LZPcN-n3Vwgfgl&sw-PE?5-NLBc)U==&Y@`V5-lqtE<>D!z_@lP>(dDG_Ct3%(Nt|r#4a`E3s#>E-@3b2DSCBP^{iBFtTB+HYjQ+I5J%)xF<gz"
    "`m2z%RwIbB`6enUnIV`asV<SN8Zf;uIHf?Wt10ItD6AJMlq@!>^(C>Rb*-7Ocp_^saIV=c6fz5=1vU__ORfO05u=N$`X}ZZ46|P<wlcLdEHV!@skJVpEu=l6"
    "L$DDqFe_QC&M<<nQnS@F0kDg#A)#k9aI#CR2eP9u?J#<?nyB0<akEY<#Ii#$N-{JtVytYihO(}&Oql^EaIl9VCN$2gUNTj!P_V@;_Ob1)OR3YUsjV<B9Ih}Z"
    "L#!$;e=RjG@ukQyVJVKZ{jbEcL91D=pCs5VeyE@#rLvl?axL2@q$j8`XRN;{%&R~$kf&*~Wh~e-KrE**{Ih_yr7tKk-LhvV)Uc2)lQr-tEG!kIuQ6_{`J!ws"
    "U@xSrFEQOBq_N~NTo)-YRx=B*b14?6D6fdD&@5mr1~LLK87*C|GAtS}RWYBj@vr+X-Y?@dQnX1Zf-v$dSF^k~E-*$R-6}n-Ry4Xb^{j}jn31Y5KDD(MudvP-"
    "RxJZDFSTf~$*4oHQ7s281}f$>TC7MiAgki8p|P{EP^aj!@*@PR467L|L9pJm)Uk}W0iu$*X)4$-sw<M13@NOnHK}bedoc!`cD5R<0yQ78a<nqC6Sci6ATZai"
    "`K&`78?PHA=OP3d#4Dt=CZ80ssj_*o`7H=9Z!)?trlMq_{wOD&)2C{vsI7>tOR#7umMb?l+bcOQ=C;P7q$GE;4Xgv6#IjN`)T<sH8Ze)rU98BeFfll!rL`BQ"
    "4iJYP!YtY_8LD11f-vE<8>D_OVJi)<uq)lIHmmG1sjNk<>@$I|)v!(}!KZPlmnYq(;;iDXiY;la$+S%^Brv?Mak3Yre6%&P1Eg^*ovq_2SuupKqA#(g&#W&l"
    "6RZs?iLk{h`6`1ltT1`7uCXt(JS&zlji!sPM6|N0r7|rn?5Or8JF~&Cu`ru9{Ve1rBq&m)B`xo>jx}5|YcB@0oS-W(XQ`qq8?PQTXd(qK?kwgfd8i4jvM(|%"
    "!KB@>akDcd9IRutRWcs2Cn)|PH>*G)m@L?+sjO+I{Vm$FccSAgO|pTpAt)oZldKS<*{C5hS|7G8zA_OqHkZ7x>#9;Hg|`(jD6xPtj;@C>a;|Ky(IJJUUaZw4"
    "g&;1Y>a27v!mq=z0Wm-&%PP<^PoaP;uPWOxi>4(nF(f&z+^gUxoUdA{jIwmAw<#4d*`|dwn4>+YI4JunY^feJ6(%<-i?d|00iswj;WNN8m@Y&rsjGIcwybm|"
    ">nugCvM<c8;Hla%$*xPC@hC>Hx}Qa>AuUWD5Ef`4!K@TA6Db9)Y$YNp2%y8T>ag{!n57-DelWVNIJCs6Z7kEQNG+kB-K$KeTramUH76akPbgxgSuhu*b}ft@"
    "geHEcXssnJ%`U+)ku1tAQyr4Bk*Xgmf~ZBIzA7D|1EaAf@h)Sm;I9HI>LztB+p(CZEUCsWyD_|=I;(oCBqs}@(XFs6g{>E*%B;F21}VKUcrQSu9<Upz=&?|$"
    "axOrzcD32Cq^XxLJ2PQ0{;oW<hqBKf*{<?4!zu7C9x(PXgsX@o_oLLc@+uv$RxJy$G%h!*p0u(pTPwn#(kXv0E2st~zpm}A;52?J!LUBC1GQl>vM3F(-L&!|"
    "uB|w+^{{xLiYzfO=#~ww8Y5XPy)IBN`727Luc_B9XD?PVgef5?LMpE@jwt@G+8+KZjjLs;Iw*Q9hA+0Ntt=d^&MCLB04yUfDliV3AgnPi*_>7|<0(+6AT3=i"
    "m$AhvWU53dC@kQxq$Fva$Fp{@dY~pIu&sNoLbAs!;w~hyEUh6adb5_RgRws-{4UlmH>T0GAh1TT`!V(?g)dUAxURt}=(G2<M6|}Kqp-m!pR_f$rLT!8JFrVI"
    "c`5R-&NK%m(5=_2&LKQ7L@jf+9<AQ7d8?AD^)Ik5N}`ys5io_R%%iubuCH1!TCQWVDKG`AYqUtWVzJdIU8KL1$*A)$8ns&_5+&v>Bq}_x3@`(<u(N`(im&dg"
    "3p9u<nXBNmF0iq%P^F$SI50=A|1AC}@+NU6^($>MGNrR5motv7=&z_O(J%8Q<{_W2ysxS)X*dNkg){=PGcqfz9xgeqv9M?`Xf3<4PBbqstS5Lh*evxe>nO09"
    "^eD5e`y;@rSSt1{1u$$e&Mt&2+bYp2)-T|xB&=8^=rFo4$|!0jrmHNdRx0+a;3r@)3#KQi%Cd<r*sc_)Ah6Fcqb#_sg)`x;l&%XP2ch$>YO>%ix01Imr7Zd;"
    "&nv(zfhsepb+L*qKQiK~PMvtNOEL4b-Kd^1Kp=25&a(Bho-z`$U9#aVh^AgIv92Z|rzDm%Agow3s3_yCvnjDKIVi`bda^t)axwNRJgWXOqc3T%moT0ky{+1="
    "Q?jD5FEWKAxGy5IwX%CGuChJ0C^2s@y0QAE`=;(Lp0Zyk{V-Xu8?%kC*RWBv{<A8t7$l7+Xs|piN-`fZqN@ljQ?lbSTBobDey8#inxe8H>oD}PxiQzQQKkQ`"
    "xF|6%t*WoE6RF^|jvtev@+rn82Q2QUQ79R$J1J)uF&Mb3Td;?liz168cBs&<>a9Sosi_Mt#v)lO7qtefA*B>50w^Dv1|kTq7@+Ma7A)(orVvrAQmh9mb1E7r"
    "cd$;UhcVtPQmSe-K&d3J5~uK~d#M#G`lM$o#;=Aj^r^hChArkOgD_jE+o}vK;3(rLYpSg-x~J1F^)HYwEScb{fU2UD)}R-tE~q@LC$R6X@-a1{t1mdHIxe#)"
    "_$~RK$g;Gv?5PbN=d4|<2`uTd9WAb{t}d0W(XNs-7O%@Nqbhi*WV1vpN-#FDYpq_m7_inTl_Tu2sxHm7=Q69X@FzvCiLYWWE3CSyYbH1|^DdsTJgf*TASe*7"
    "7A5!{VJ}!NtD-<Ef2~0?_OJysEv?xsRjS>uJE$<Q>al7cTPz8&i!3Ug)+|q@WGVEeCZ-)Kz_R%&u_Xen>MH87!=@Cg#IS?4j}}j^ATHB02rd9DakC_v1e!#u"
    "iz^GR8!tJiUnWhn`>aj2OR*Fw2(tsR9~j{-p)9B(c_;g{ysAqL_bMQ=60k$DdL%@wydZ0;exhQr*RzVL{wZUyVKi2+*Rlq(AtH$^)T}q6$Es$mTCA?MY_x_a"
    "kR|S{*e+Kn(JcZk0I=wuCM9+q3@6<vC?eD^n5AAUl&haF%o9o~iY+oAgsmwpoG!H}s;Foy@GJJQ@UgqBFfA1vaV@>CTrk%!53n~Tye;>rDw&co5i(n>Iw*B0"
    "fU|!w^{`p2SSolinxkQ=1u3Sn(k0HdcC7}jASkgg53tNE^RCDtQmn_V^R->E@)$!i;UgZff1R7PQ?wPWYbxC@WUt_<cCBKc&@!Q_3nEmqF0Pie#xQoQ7cjD^"
    "pCL1>E-cKbqcOuUDz8(lp(D8@b|}Ol6e5Q((W}!gimS^lmM$<XCM^dlVXn?B`z=BtkF1C++$>+P8L`N!s4bVJOD#dLt}jzEBOg#B=Pl-_;VyqPsxn-!@+L|o"
    ";uI9MCb1o}5T$rBi7FT{wYI3WX0v&+1F4ay54HrR$)m8XD50&WBB}$ibS?Fzaj2v)9V{!X$gr3tOSA#19<5ubnlaZgEGarHW-z5KgS0Cy+NlpKD77D@Q!dIa"
    "UZ~Y50Iuz<d@tg)6tF<BU#&@}ps@=v_opE%D6nWPU#mB@9;y?iY$>;}P_$dGfH3#5wXOIr{;^&y@2vu_Hm~%kX)rIK^C-}^eXtd+NiadN#;;bZ$1Q}cX|52Y"
    "*(zx;Mkva#?koYZvZTnY)3Tv6>M9B?ZZBc2Bc8#pZLc$@m@sFtn>4{J6fmtbgD7OK0x{OLzbM5h-MINF?XZBeGp0o?x+)YS6t(xRqA({Yj<19!#U=`>)GRop"
    "CnK6Daj&?nuO_akKeF{8957rg10)DBAu^n?NUnJ-*Q+F>TdK{iOfD;>0I4gljWVz{cdW!7(zBDY<|+xZ^ev4k4jeVG^Qw-qY$VjK@-DM5vb0n&5ipY{$SFf0"
    "k}~r!Tr-b4=r^CZp|TIRaw!l!5VX{_KrzCsXE(~cQ91}cg}ewhOFRj+ov=hb!Ye;6Ah9Ynl{hoK-Mc`#r#1I99JX7!CO(oaA~smQd$^FiZa73ZDK1GkVmq<1"
    "wlpa$w=#UCkhmE(NUx`|mK$8C)2vCb8Z)sl0IVM<Ot^3{F){X%&n${I=&0nSlCw-Q<u!aU3Np_$5G>xU@wE=IHmPH*FgF@4{xKJ{A2T5{GQhf^<)#8NAH4E5"
    "IjqDZoU@g)bTPiIMK%Z~@h})9?J`O*4J&*wWv-sHr70l1MION`tTgnv^P+E}H!+c{fi2OobF3dO=(4RXA~(^kq^Sn9P&IJ5EwMDLim?wdPO<wf4k>7|+qRFb"
    "?lzAr5-vlyfVd(wB)yq2>aGyBbTs)fptMr7FSQ1}jH(<n+pGOIhOf*s0l7h?^{%k3kF@Wzzpbk-J+eADWVMGdW4Wy<EI9qTgENP#`K<l3o~lbQs3xK-)i`u6"
    "`L&;?do|3sVl?u&0XV^&@}?Oxq_l9bez$$PySBnP&#}_AUAZ1JmA11sD!IX{8LvFH5jj9MkQ`wsgf^wQQ84qcc&G+A)U9T^Hn~+QskDf%=P^4fp|cgWptH#`"
    "#xj4f=r$HE(y~@HQ8NFoxHbMI5-mcp^)(1Fh_#rkt-Dh#2rz>*I<LPge6U9@F)R=^{4GJM<~c4jU@*xsW48`5J~Okdpfy6Td$1(7`I?6_=CwGWZ8Tl9GPnyb"
    "M5R!*u?>K|csMUHyPyWKI5Z!soj0?y-!XtP!!>_34KpgWsx(Kas3MoG!L+Hh1Rzf{zo%NWQm$ID<*|n_1U4<V88;NNwlM}ZzO7ZThrA6kV>F4fUbK8MQzt91"
    "fHu&%XRVI4lP;AlN-YR08m$j7u{9+rrnrSNe61ukDKAen=cwg1xUxbguCEHS#vNU`lQJu^>7`q!*s9bpo-UgxL93&!)vaVNeyvHc#4a|gSF+=tQLl%mk0&`S"
    "!=gwkY8*MNdo6V;+NtL-tSvb$6)9V(Y9`++lPZ8PLM;)kcrQn=rYUkVwwo!l%_j~buQ28<sW9&%O`vQrGB6UVGp_6&n62F`0<7;b;i<(j&n?X)^ea9qLZ}@q"
    "yR`zkQn5pzX0=MVfHCec3$J`GP^s!HoFNc0T`l-93^Z=1YcHY{)wiXy;IFkWP&wbS+P59I3$w_lZZiTdCbd8<doUR@9JV#M$h#~uud4kr7p<-^?=)sM4zSI*"
    "BO+_9VJz9CDltha#WcS%`LWJ5g|=-q+O5bifv@4Rt*qF&m$5l5<G1azgEBlV8Z7IjJgs{zk|R<qK{1swO0~<i0yA+c`M58(&@ecrX*ig;ptKpd|F{*jW;9(a"
    "Zn`R{be=ggBDiC?NV^ZRfig@ii!FVyEHN@HbGLc5q%34HyQ!qO05DQ1?kq8%g|=)nh_>P|)*+Cu6f9-2iZqt4(5#WH0WHZiF)`REy0LaLDz9R$KQs8P53ZOp"
    "_AoFxF19@;GBN!wTd%0L11wH3)HLHcB{cn~XEaAOQ8-F6>9Z;`067IYezaz^wJ=n#do|T4q_tj_FR(i{F*8vs-Lu3fr#X)@!Za8t1tU_mB`-lPV=+K1zplEr"
    "O)uRmW~q9tU$7-FNhP|m1vJkpJ*H}=Td&ZjaUCr$4vA5cxuSnA(k-wgyQF=n?<d?Wn4b?DaGg4;FQ=a^?=1zfLNLIqT`C1KWvP58{IL6`gfW7%rZI^nE~s)a"
    "@+twU%qBP_L8|&JzNqglR;j-+k}O&*`6r|*&#DrmqOqJOnx`MMb+%tM?J&nK*D|K7xvkMGz%djx<EyN*Lar4rDHzwN`YZ)5VY0`xAT$&$y0W~lFf#0<;4d3E"
    "Yc2scDlCmG#U=?bd@GhLFezTC2edk_Uo~v6X|T>Om9w9+S*VjW3^If;T`+{Ib)wWYaIgxk(X)^-sw{1&LA8w_DX<bW_A&vu{WsDvVk@|@*Pv-KEHPv?39)D_"
    "g|`p5Ww++3yt8DmW2R)D>o`)l1h#v%jJa_#jV-^gFSPnI_9xA)D6p%w8>9>~?J?ybPcCaUF{KeQcC~J|<1-I1%dvN{9lQ`R?Kna*g}IJ2#kFoW_qFCS8!*JV"
    "wkanzrYt!vA2xt8!74Mc@+|-;qO1%rHm)Zw=r3(E|GNyY2)RwMF&#!MW3M!<3o%HuW-(MU&9*Z%ORR*o7q;6gWfg>|H8g>)5H&+Bt+7}f-7{^f$0esUQZLys"
    "%cVjw^QQy0Suf|Qr8G4xuCmgpeYD9nsxqXo1uq7)<Sr&MD<x$#Rx=H#@vfb;I3qo*J+P&xa<cHOd@bEG2)XXF>b2pny0rf=YO*`7nlZz*0x&x)Ik3kl&#)|t"
    "Ew`+vS}|XyyedYgnVN|&Z83%|kT-EJBekM1%(GInpD_Y6cP-zv<F`SmqcuAw9<+HV60|!t4>g*kD5y2DCb>j0ce=PXVXdUA%QPN0$*tZoX(_liDz->3G%;#4"
    "Ik}>_gSz&pPAqmXF)*PkHaO9{?6~Z*=DDk|EUEysL$LTQ0<88lLAX`7Kr}!zU?b+PNGU2e<FQCNnY0(S9XPQyl`+nyi@PMLlQdg6pSXN1v$+5{W~+|0XtNl*"
    "S2D~i-!7&uW;pdU!>_C{4YFD|SFxBhgRt+l88E6bF*pJ?F*p>aK{8e`Q8j@yp|Z)OwlXy{4IYj!l&>zg>$5Pl^Rd1&Co^<5<un&1LA6gWi96n{CADlcdoJ8G"
    "xH2#|do|`UH@3;NZlr0iJ~gMbHyS22bT+fJX|U2XR4|1xDlvOBem4+}N3_^4Nwq;S5V7wvC$4O<3^mfGDX!hJbT?$D2Qp|hmMLj4K)Bm2m@y|Vv6syx-nFc;"
    "?ztJaF|~6vB{DoTK{NI>R<wk*ML9q%9=6vtcBT_FJ2Ry+MK|;&ld;*et1xM*KQdUjo2o)I)HOS@=(YJYKDQ+^DYnWp_po@jd@*4-Mz!{@psBtzZ?QnLvotX?"
    "9;sowB)XNgd$4;lOQM@B%r?fhceJ&#9kXw(9J3v`LAH)HSS;Nv(<U&urnFEsny_@R?WhYZhoGuBQ!M$pS~k!%j5X}B@wiYgAUC-<vb8p|>A3GTeX;?s!LXOP"
    "n>9Q)E;VYh4kR}yO(-NLk1bxa`={rydM_2M-?G`I*|YyD%C~r~Gc9f{_X6Io0V(e+DmGs>2rV5k%&&R0YqFLsYBWo;rZ(!aNGAd=$uUc+;I3`6ZmVfCM5I2n"
    "pdw%`@Us@L4mcPy4mjU11+f~gDl?xi2QXnXnl#F+_$IQn`lq|How(b%9yxb2+%B8A#IZ6gY&BFhv9YDL60z31JhvA$2DSgTG`F6!8aq9;hcY&{1+)Y)p)q=@"
    "SFOT01Ts0b=rv}#0Jsz|aW;ZBIH``ZV>W><7&08ZqO(}Ef3!TGv$ZBQjXSe35xfmG@wAmLQn}ePNjHqSn6+cLOegI$_%JW9jyAowj;r80vn>y^AF=Z}0Jh~d"
    "o~|Z0Ha|@@$how*_A&k_0yQ2cB)1<r8@6{mJ37!ZbuqiNXDkvq-?B=vI6IiKsWrAZSv0RPNf)}d^|Ti|oHE*~y|s9-^|kCPEH!Gdtt<*V+%0^sS~{#WQm$sR"
    "_osQZ%`z}F=^#h8wKk<CJuL9C$|RL1^(jO-v8*37khP4sqBaPzSh$n8VJGl4Q?r0G47F&vI3*xDKB<{Dhpw?L?Y3w$U^0cayD{mZ$SDJ~JTJL8#<VN7^RPCo"
    "k2K@4<urgPd7yAKZ?c}T53x<J-L<H+88c)uC$$Z@*0UZsLat}Ak~1WttTzI&)hsfq|0)KwZZrrnYOtRxA}NS7e=h*5N3t<7$F0=0?<DFlC$+pV9is~|QL%Zi"
    "ARf#t?6irmNvhj3s5>LD+pasY6{$HhZ8B^nd9*>Y&adP$fu!d!u&i*ZOR)DWX*0sICbVTOH#tlr(lS@EL8=<C39d4-Z8L@}sx7{!&M25Bouz;%3anQwEhOrs"
    "lQsOY7BnN7oj4LS4>6c7qotX+NT;l`Iyoz^$FQp?D>afW6f$@k+OeoL5i|ia#WKD!yEH5mL6?lOel)ta$Fl3PDXj&#*Sd794K#5r$uA$Rgso+;>#W?a=r21q"
    "Qk`+K2`zRq-8Pc12e6JMl(D`qp{r6e(yXwtBBY3`)3nJsjIxrd+%~Q$q%#6H;4&7tFfQ3SCB6?W<Fo34BRkKjFtq2eJf)W~{J23f9J6t(13Id*{4I32F+9Vo"
    "%`slGVKGRy?=2H9ax@Y#HZ@cpCA1&2K_vR853z%}Ju}ESq!vglFSO<|g*5FbUaO?BAgN-nC@BmtU#*O;8?~1>rZhdRG%ap4A+TaDSTsPgthF;a^CdB(eKCNt"
    "8nbaVR<lwpVz68=@;R#^2c+R9KCVc!k0z2V8nGQO5HP%{7%x$>$g#w(ATb&%r#O(Rt+G8LV=llmhbu_8out05XEKH<1vF?UXD&#tR3VkE@u)?#(ytV!qp|I>"
    ")21-6VXI#$V=29yHzBsFgS1Sq2r(eChqTPAt*>;g?yAczQLS63WhekK?x+5!)-lJhQYwhDBC>QYEUgSN!zjfpiX~2@f+}w@MJLLs!m#|Ul&vGMEwBbFJ18Wv"
    "YoC-Y@-THG2eR&+ZzxDOBB_)v8L_J{2QTj=Fg3v(A)bJ+;xSw$u&`z}6*9@DQnGt8DJ`F+UaY~eXf*dSxGxhT11~Q!$1Z#@fTWYJq^b-rB&irL<TM*BVlU0D"
    "Dlf`0dngB`?5Vu8CbgNfc&Hn&ajUr|Aui~!;U(a)xt$HR!LnMq-YX?II<Y+_+dNt_nk%$0A~3uvi>V{L(=PWgY%#t-6|=RqhdH3U%q;FQE3{y+3ND>7L@+DC"
    "YbofgKd_K6Y_#h%@hTxa0=E2;DJgiuZ8=V_@vvnv)ik{nYC9*X`?68DxiFj|RwRtFDzPLm3be_l95BHuMz+s2*0vWlKro>?KeaeF61RFbGAHsk+O<8ky*4y9"
    "C$^X~Ot+n~=rjj6AT%a5>ZpCF#<EQ*II}Ca`mims61Us3$hCGj3Anc*dNrLh^{i301h5`41hN!4@U$K{#4~|56gX71KecMJwX~Hro;Go@sjQ?oQaEY2C%9d-"
    "Z#WpW2{?+lP%>w?LpDOMQZMVYz%Hb<H#599d9*0Fr7{(_%r<Q|q_5(*g0-r(UN=iIH8oGNsIk5{F*unpJ20Iut~G76k2otOvbATk&odP?*fcD$u`+SD&M~F6"
    "?X}gkC$*+F-LGafZaD_E%(!|scQJ*w^thck$TbzJS+SF=E3XA2BQbEaEv_Cfg(;;e7_u3#XR>!N;Hg`(N-Z<D1T^y|Bdw|^aWnidQzRobi!6P#0VRy8!lw5&"
    "N37Vank_ywB&gvv<FidSd$5eJ$tPs8T(F~}=&EBc8Z3aHn;5?pK&%+D1)<%vl{C&TRk42|q%@_kz$`PQVlH;C^{p{5OfWYjZm$q1nJ&n$6t6$9=q#16lra^e"
    "H!~ll2Q;*<(Jq~)pECKZZL`8P&z@hW<*@iI4XY)oel+x|K&;KHVz3%4rK&3_nyS$*MXa7OwY0|~elU|S+^YC6#IH{`K&_W4AFVgB&#BR{6E+4Zu&+%jnlK<Y"
    "JfKIQ+oZy(T&Yv0MkvrML9IM6mZwyyy{@LKJ+3dLz%5lTE~$#F87JziODadI%PI+~2_{9XSD(tXh%WRlj3lHSQmG;u&#b>G*p|eoc&Ie1Q5g3zI}qloFtJ~&"
    "1tsRPmnm;4GAwl_NhhhPA*ReSCMU=;5}leRjin=~(ICjGxvWpDC8TXPYpsl@QlFlvcciE!gAA>zIWcK003NugKcar5A*y~K-ko*?U?g*?4JQ*RJSfkj*(j1D"
    "1gv<gp{&6(z#&Dep)kCxWS#S*WgTy&IwMo5EGW$*%BTt`LZx&mf-LkiHm55nsVM=hD5*st_7ev&;-%81Ss9n72`SOAi>WlFf~*LpwxGzZsH)(m9<8;ktDw)R"
    "`!C6(l&PW=k)q(Ls;V=l{T)@S)u#n0O&oMGaU!ZOI;nOlkRafrK&U(%HKSFcQy)LDho~|p<E&ex(5UsTFR4!?J1W+xq$}T}>8q%rS}gl1UM1Knf~#|+9jc40"
    "qa^bj?kH6mhpfXi{G6<;vZI|TB&#H&#I)S1&M*<IN+C+BL@59yX{lTx5T}Z%jU>9PdL;F$Ua9M?5T(Z}AsVrz8mOQxEh-?ZKQ0}rnW~zr^QjW2eyOS_S*uzm"
    "t1LFCW2%**5v~@hg{`3_C!+AHAf1q)t{A?sP%5;fBq;KzmaHo=upV5iN~&oyU7nPs7pP(vjI3sqvoy4;RJ0DSKds27KBRsiF|1FmDk)m6bgTWSJ0~tElcUZk"
    "&?t<o&?Jy4L?Iukzo+S^m!&bR?W~ui1}aghR5gOBJR}D*5-B<!ldur1(WFMHgfXTq%o+YNVkz92$v2^&hNL^JAgbOerJ!T3iYSkw9jz}aY9bS%5wugR)2w^1"
    "(W+9Wd7y5l;wb>6pDR5fwI^LCU#x~F!zM;7vZO1s-Y5K{yr|H${itN8)v~Xt)ul-pQIwY-y{1~J7Ab`!t}{m`KAjLD3MN}L!l+}Wji}G3$D)`h3L<c{QLI>}"
    "4=RhOk*d=%vnlPV@+8O>x~J+VrX67@p{_|T_b(BtIxaP-;V2j=*o0~+B&1fYo~v4|K$~8vpr+I?gs3^HwWE}&=rXgYtF4G8oTxLb2C4|J;-CF16sUtLQ#44d"
    "{+$UdQ79j$hAv;J2AMmpIW$==h$5=2u_VT%QZ)sp?5v%v%&0u3#jNeJ^dy_7I;*Ft)1OMHtFI@eLbDgBttRpw=OfJ`qbN=#xuE@^e5jwTu9GIG3ZUsI7b6KF"
    "Ag6sGNUZd*2rAgBTCzbY86`6)_#`GE&?phDF(^}@{58uUEGY62Ffgv6CZpjRM5)-T!zTP8`lm3psil;taH69n@2m^5d$bp-ohSpi+$-#`C#*{$VJI)LwXPqn"
    "S*!iCH70H;8m)aLge7~c2%+I1<E(6}$En^USRnN+4i;amHK&ZKJE@5zEGL<(F{wPRX{l4PXeM|j#jaGZ+^oZ{O(lJ)ceFgI?W7j0zO25oO|6cxh#M@WEwZSp"
    "FeYjxF)1aWr>yp^w52?)S*mBBb*kVg*t3AEcrO4O#H^&JR3gcx@~p|Lz%cKmE3DF~_^I%!oFrH;2&e(I>ZtshL#IJ81g+8w2eO2zAtA)8<E&Pw%&F6>3!WFO"
    "Mlsi@K&y)<l`K!RLo0M3?k7H~+o&QXfhU};;Ue}Suco~zrzxu`)3Pk687Iy(VkE1wqpWW!!mU6rM>T>dL9$%0R42`>`z3p*nyieiTPyUYGOQ7rM5#Bi%CKoH"
    "O{x>1DJPe#%Bi9vCMg@KsHm~5%BRaRIVkujwk`M;H708`+^ou>=_Qt_@F5K*M<`3O=d2?vE+9y(+A|ohjI6jRjjS4{0x7OCwjs}{53cSUfhpUkdNhixuOw`%"
    "u&CrHqN6n*G9^o<VX@vP=_DQ~JtrwBS}78#pQqQc8>nWah^8*C@u{?_(<xIbv>mP*ASs`$1|XBD=Bbz=qM-&RBC1lMpfIGY>@NSQrG&z)FRl3{Xq<;6&8&tZ"
    "z$gJ8-=xkgXDcVH@TU)@yd`QY3#KU?`l#D19IpGSXDlHtnyMqKlBzbVxF=1ar>s4vqzzZBbg0lRqcDLX7p35;t*DlU>n3k1d?{+Dd#OXQOD0{XPbpTcUa1?V"
    "KCBL~xhZBSrY1D1`K&*lza&+#zN>gJE39gz<1#R=il{d!<f~Dn9IV8uC!L8QG$Mnn>;XNhFR(u<|1Dl8z^JsSA}T|wr>N_wqBR>QVJL&4o~q#~xT?r4J|Tjr"
    "&LIk{9Ti%r?<eS|`lQ;bJ)TjaysR!Lo2QzrM5I-w@-ZzZIH-HAtD!ft%B)<S7^=#t_@-H`fT*LeiK<Vh8>n(7ZYmA2#vSt`2&^P8i6mt#VVVsjv9G`)Hm?pR"
    "b}Wf6)~hd|-l-|3U!Y#CMXaBwd@0Q+)vSH48LT@oz^ovtA0*7HZ>IDp<EmS#0U>{`<feop?xn}4O{QU=k|f`=QK+V@R~ZDYcO-Ess4s3aTqx>*D5z(wZ6>9r"
    "C#?~s=^ekPMyy~k>ZPEp{i{MFkDYWVa53eml`u!HZ>(yl5vpFK60Gqf60239NUUp`cBs23Tqx}?U#z#M@S$j|qp8j>BpuT!o2mw^w;DmE>7`(#EGQ|fTdE<R"
    "e5^{I4;#ZIpRjAES}&d`cPZZ~IG|>&?yEX6(4-h6xhP{Ekg3-$Cocb`UMAbLf2s|x_9h3Ko2pnG0JAMAel#8|Q7PW1jHPs{-<tv(V32~Xo2rH<dnhO}{4r=W"
    "*QqWlC?Ei(SEK_XfGC=%a43|f@hFwBPN5X6!l!4gH>uaKoUBW!i!1G#yr`%sGBr~t11WH^L@1mmG@EdyAf}F`d!%!eBayYPIVByb46OVeS0W;)bhApP+A!iI"
    "Zzqnb`==?UIwaz&D6}xFqO2;bv7BEC@R-S{f2+=_<f-u-(W)>spe8&h9<#BkH7G8rG^&cK;U0&qlB|*@!8K4P1+7gd1E|uhb(?Ukv#O(=NtimR$tVoCL978L"
    "A1UOdz^276sjK@Y_Ni=;CzPEs=qQ*dYOy4+d#TQ)k2Jn3W2-E!JghGyWhZs4CLx!owIxZcDj{4ii7kSul&Es36040Wq9@g?*eFP>RjZh;W~fG`L?zZK93-l#"
    "OsOayW~!Db04O%AZJscuXEf8U<tUZ1pQqlcYOuksd8iMj)T?0`ji<5)^C%6X*s2kjfT^A$(Xn-%<fSgH7^w}Z_7c6Ue3`EyV7A7rUaNGhO|9jkP^ayy{UE-i"
    "j3dFOB&IDdovWm(aWJ(ioT#F#CagxM$rwAT-mAK-PAcN8W+ob`d#sZ*bEw@XTON5S$)J3#LMLjm7^%Od5F3@NA1L6eO*99rswd<U@gQz5KCD3~+pRA!XsHn@"
    "Gq1WXzpU}Am8-a{RV8;Pg&}6G4y*30E2$H!D=qynf~=q<AtqL-QlBm)ha&^5jHTeK-ll}G*Q+2V6fxwjJ|>Z(L#*qmhoqFO1gQ8VB`|_5B&nG!u_&RVfG&us"
    "K%<<j|Ez2&rW}GWEUJjCrIAOdK_y(OwJ$cLrY#(=b|ai9Tb>mu|EJrj#5S6$EvvhxD57ksXRARdRw$OKeykl6Q76|Ko2mV)pf$^=r>GhzR+<Ex2`Htgji~3W"
    "fGJ2P7^5$otg7KJ<uA^t?WWeMPbJK&3@QIDHmjAUMyw;C@T_~SNfi>D#-p7wF036Z)S{;)0<op42(D`-k*g3TtgJ4pWhm0D|D&C)Y^FFLtEi8ZEhrGMqp?ve"
    "prjQiC#|I^O{xDS0H$Ikpduiwq9_h7aikTjsE+rkI-?9Jma8TZ;;&X5*sKbtp0HxES*@+F5Ui@DQm-SbYn`qjbgV%pT_}DuN~pl0f~c}64Xu5o!Z6sCt}B_Z"
    "BCV+^WT^fmf+~k6!l2)*6DHXwwje>FW1xC3Zm6cQz^VtVud0Zt+@`ymt}axn?k3!;1EiI#Xr+E5d7qY|KeM7KY@tl8JF*imMltaz;-u3NkRY=l#H?d5#-wp5"
    "kSLL<u&kUhjjD~Q^&#yk@hGG$!mE|6bEyiRS)wqj>@g}SA`=IsKc{%Bp{)F-@+l&!Z7MRW1RztjHmyG>`Xfy!-YniGGbBr@>8rx1ZX@}mP^@_@q9cE+Z?Jrw"
    "PpkZ~Vx){A|E1cjogarIXek^lm8{kv|0ujDYOQ*u_@J(<k*KF4H=^AyucR=coS5jVTqbm<eKOo5nlKnGnya&`m?r-oz^ZAbnl9}r_^eVSoTyEp^&;FdB&@e3"
    "2&sdpq9|-I>nX{s+AyOY8LY=Cq^dTl-l$I{z$as)vnUCn8>@mGX(kXZg)wZR?<PL1K&$5_UZ@f+AFLsy6eP(U(5lI&Yp@w2xtW_PU#dhjGN3G`hpUjQBebw4"
    "dzlrh3a3XN0Un!)v?-G&Bq<20LmND;Z6M~cJuIgz9jgi{6RxGIBdM__#;EA1?w}j13MeWr7^B=IR4dUM3L;{y03-{bA}_C&O{7z-_OSsdGbYZZ?<(D_wlK=6"
    "9HwHYBq)Nc)U4_-#Edm0avcsLT`Allz_943OE4)eudA^lOsxK_ZzhDG(>3^@SR6bfU#%~x2Pxev)}{)tS0M$cKPkc-_N;%aP%M5aQ>=5S0;%RGv#gP<H>F=B"
    "X(~CaM5|VzXrdk{fwQfluczY}Bdz?VI;L$B#Hp?*ZW0u$U!d?T@gyy((xq=HrKL<OKCJ(!BCdO_siWu}jxld8Xsc}`1)XIb5U4`0ldO4}JE_4X5GBqkX(YZa"
    "jHTfwjv${UJt@X25Uqry2dmSq0;<|DR;$#h%$QrP$f*RZ@2di!e<=8*8Kx7d>?m(G_M5OR8LS~G04f!&IIK0Q<*Tx*6Qr>&o)oPmB&blJHYiuCg0c*$<0(w0"
    "k*u61G%ABA1t+r}{HZ;x3!wQZp{-Y{X&rH+?5O`P*(Tc_5vt%Z6dwVrk0?y61*>-;2^E^A`zTYV+ohtR#xh2#!>hljdadoK;3TyvNS84wo~TBdMJYP2y{tbf"
    "jgcs(psbdy9kJ)CXsM+skE|{)rmUQ%;+_JaFS1!DXR+g^k0=@_&M8(D7OID=JFIf7o2gx>@t^ImHkr~c2`E;d{weIJNT@F${3KtV#;QiFLaRiq{+dP~Truvb"
    "d#u$jf~;Gsdo8~t6DZ}Q5~4FJ&M2Ivkth=+Wil|STA4|$W2_&mgq@NyPOSGNxg-Lu|ERO9HmQ20@G8Hn9j0)pTOFz>yQwoA@GzIA6RdV0ldNj1jU}%R1*pEX"
    "ilsX$gQzW}hbN${0Vp#fUmxiq;USbL<|TQmRH=lfI;9${Kd37smL3GEVWJTw+oY(fv8qn04Jt)2daL!U?IX0Pcbt8vD>Pc9HmBgR-mHwGn4xMX`LDaHSg#bU"
    "AgPV1>#8rSBdU-nYaw*6fhkX{VSv1x<fWIUJTbK~EUQo{S+2Gvdnqg^ye5*X=&XpX60AnEP^O5i@1^^!TPc7oKqVojQ?Jq}z$g-*lB#hnvXq^yMIh{}aIF>}"
    "N+|9n->9^w$tUcm0;we=KpBgop{a1KQmw+QdoX99BO__7)TA?~z$Nw}v!s?CxU3ALB&{MBmaOwEqa+cqYpma?r>qn#nIumpB`Te#l8y(aCaGJgBB<vdFDMbC"
    "JT7}D{U{Zp0<xH-b|`-+eJIKzIVWSRyrxvB0IY+k=_O08St-FKCAE;N2B>4RU?wiDTql{UsjcNIT(Gex5~!oHucOT-fU3Hf2Po^Tf2hf;o+hcG&?ic(|1P2|"
    "MHfvf53X^lOQ^6WjUN;uEUmz+87XeG<|YHIo-8VwC#<L$UKrt~7_u28-KqE-u(83e9I95X4J0C^!l>x238@$$swS?ZPN^WU*rHygiyZK&Ypf@%RVE~=`mlZ|"
    "CaggoC@Slx!KtGqOfTxE04EQsI~<cCvaB^LF{+EUVyyj`9-jCtK_&qy6s*js4jLn>Yb9f)-mKiLJfi(4Jg_n*ajPyURjuB${h<mZTByjSOst9<|0$-Vt*I@n"
    "Ppdbr`lSo8Y^}>BRjht87_5pg;jDD3W29y(NfaxZ10c^XZ6bxMo+*E+5t&k_jUN}OT_|v?VHpXqH7<-OvZrmUnVa()pd<99B(0tyc&tUPi>o;;XseW{#3p1O"
    "45_s%#TTQb+AT?}gs4O*DxR;ZYON|Vx2V%8VlUsWWhhaeHLQUsI;@*8izq@UcPO5!P^EdMZk!<_8Zdb$-l<lstf-DBaj99T$t|9ysH<0`TB#PCD4{#7d?ey6"
    "*do}a^`rwGz@+-4AT1)QeW|yqsH<?Q#wn$&gsexbN-V7vk0@3th_4<qk+3wMXen2$lcyG}D<+ex5TnVQFs#KW*`?&8d9om;>mD*CF)FmNpR8-C*|12p1)pUh"
    "94qRyJRk<G#H-dHK&q0i-6STgPoY<;ZzkU{8n8?<(<si2@~y=sNhxrw7aYqXKC1VwcPW0bM4*SPET})OkE(*BUaG;RcC&z`$EejPFd%END5)T`PA4-Z9IP0q"
    "6s$R-BO_a^2&JW|H>edRC84*d+a7A7lCW2$-l&)-PAGLA&aCFF`X{HUJ}XPA(5oURZK?hyqpU+OoUCcKho5{LJgg-y^^*6Pp|pY`eJYtLb*w8U%_q_pj;!+@"
    "`l#C?f1;tPTQRAy*R2kvrlyG==%sP2_^Ot!y(yC@wj`LPKCFl^a3e7zw;?*NsvsdMsGfDAi>z>`+b#*JRW&cPgeX(0F|A>ud#w1c`5(8f{Hcr_q$HuOXrX?t"
    ";idH_O)zjMk*VCMi>e*0-JOZ97OdqfXr+fI%dNt!=qPWmts`ouF`*436RhE@sx7amr5xs|?;Ovee5j(WPATjtpQM75daJIkt*v^j?j(yP1+3yI6s1k86eyA>"
    "Dk;_}MXR?cKPd|w%&<)<1flyJ#U!Vw45pbcJ)CkbUaKA=3@8gAHKXaQDJ+v6MV_Oq8Y-@<(yZpGuPKtM1Fs6KHzKSf3@rz%N3G>1ccm+;jv!m8k*JI&EvB3!"
    "O{pQR6sGj3pD;725v{K?Z7M^s8!EY~L#r4uurQV<x-70QF{eo%ai<9>KqTO(=%_*)cqGZJ%d2RuZY=vPuqZ~W+9|rIA*e4V<*8pOV<@Pv!6>#eF{93_;VcoX"
    "e5CU*L8`&3>?S#^-mJu?IyP>y`J%uqC9D-G396nOIjFiJ-<>O_uBlEdb{TRgMjW-8qa?>66EGyJm9QJFjHqFpWGFeQJgYOUFSZSe@T_MjZKC3-R;!e$h^%j*"
    "609?%tEn5MF{*>9VyFcv*d)~{W~{@Xdys^y<Cq90NG#tb1g2N0?-+Y2O0B=BO0D0i@Tfy5uqJCHl%O-Hj;v`Ee4JV_Lo(i|*Qo+39;#5TE~pNi$E*}795k+^"
    "qcD>zS|h-r#w2yA#vyB@Wvb#JUaZ@uS*R$mlqyCl>!<@F8!>(+(W=<1WUPuL;i$r`#H`tj<te79>M8!NA*>`Xb}At#R;c={`l<e;e=l<`?y6rh=_!C9urENc"
    "gDKXcgR91%7bXWWQ>>XM)2siewWY_ZQmQYh2`+>k+pJM20jl__Mk>LYogzyqc%_^wh^zxA#3LV=jHC#y<0-MKAFOpO(I&jC<}%Z&rzFRy3n#p*<E6NvsVOs}"
    "87*292BSrq7^|Z+Lp5q4ouUe?h@(!clcSI^+^kg|04Xh`Nud$7(l1=CF03H25v&}v<SCb|>ZPx;leDQO>#%aP0jB({pdoRq4kw$W9IUIV38V|AA1HV;4=#_h"
    "POK0old)(h!z8^au_!VRB`L<J@2mltn4z_-EV0V2Qzs)bfgN)kUaYmO{HiG)1hp46cBTO=@}DIsZ7NSBzpN}Izarn6G@(2%*(V~U`lnT)r>7jKCAqpOkg;2*"
    "ha=!8@gT6J$*eRXDKA8$U8rRyrK0VdF|2{C6R4iF$g3HwQUSa!<gB?TcAF_4(J2BaBq_D02qf{S|D>d>sI{V~-y)c*gRva4PP88<q9F1kyrXlb!mQ@9V;~_Y"
    "D69u4tf+0YgswWA>7zR?KPfXR-6>M4?69{lZL`j#jIdZOilKp=&#S(twkkib>m<mm#jM?`iKhsr-XvTx-lO87_ON@WYN>*aK_uZMFeIL=u`Ep~yrZWnL8)r2"
    "vM8#rj;o&@V=xq~6{p9mF0d&y->WL9tENRK*s^Y@0<EVhDI9npohXquJ|PP!2COxuUa2dU>o7?s`LX^hy&%9QqNh5Z?;=AezcBkHNU6rF7aI7ZC8|9ql&6s^"
    "^`_4%)hEO;&!qyTAulZ<XCyJKJQ`Q07N*`H9~ep^KC(ZpOQ+c-BCpRRWuE7$I;$?JGpVnvHW~IP(WOAEt*9m`qpB{fK{ddPd8)B8!K%b5XsLfC%dXV3upO2p"
    "->OwJMXOMzRjl8t=c)Uw7Nn;n5vSQH;Hg5O#Vpk#7ON4c<*+I!J}6eG3@PfWx*UM6>mb^(v8;KT=q=78t026reIuD9#V<}G38o4m3od6J+o0Gq9v@I2ovmiD"
    "0jx8m$*I?+xT>%)il|wo%Os|mC?}yPfT*XdIISxhqof_E{wKMlbF9oK6)rcd5v_}-0IMq;izhEI1FV1~F)BZ$s-)twBq`jb=PQ4#hpbhkNvZNBwW*XT{jATa"
    "XE3EAqMWC!jk4Jw;v^6tCnrm*9HZDFDk@e9<)t+r7^~=|j;f(B{VfqCwJ27!1*sw^G#dveqpz%}Vkl^<h_7w1Y$cZ_@EI_sfFQD{8>%I&eWT5++^OoVFg2ho"
    "x~jgU0VkEFAFI$PS1AY}s35<r-6ejrhpB+7ORJ-*Xr$mNJ1QKavaoij7AF!KdMPKfgREdJtd&cn{jJ=rbgVilL?*bV^&A1XOQsJd%c5+etEphD1hHHroGpJN"
    "XRNHKxTr=Xp{CEOFfR-v#jD9B#i2B-YN>-PP8T7r4W`2=il@A*-K)l@1T4OySF5wBgQ#((gQhpB>Z{kF7pLB&5~)=wo2L1zd@U@YI3<m%Bd)k1^&z~j9x8gJ"
    "MJaizkSM66%`{1)4Xk!7#VLF+&L+XAIj_wy%CADKL$LoX{F_#*tE*C{!76Afm8;dP1u3qqX{>iKv#G8sA}4?;K%p(F{ir3ZNUAd_J*SAS3#}EZ8m!W#H7Jv<"
    "m8>76XR3ZD-6Lut3Z`i#50OtS7^wfHSgfh3kTs^QU8{ntMx;ui*QdKO2$#>O#;hHwDyV3ta<u8IxGc~ir>k_Vrzz;HOsp)dA2krGohNZAK&m6EW2+$^J}0m!"
    "9Vo)9ji%8p#Hb;t{GtOYo~%Er4y@x9jHBu)sVRM<`z|r4vLr_+@+AH+%CYXOa4Aoz#HGt8UaSl#b0pE6_oZa2$Ejzo%(6tMp{Ox3y{Qu}gRIk{{;hblzpQ&6"
    "#<Er|KAzF6mn2Z3yrKmqJSSVNI1eDK3MK!oS}NErX(<@2r>#06hNnQJe<xlcWvINQ7bHHQ=byJ7SucmFD5c#o2o%2^V=iW@2qc`SN3mis#GPt0<0}8EU@&s6"
    "`yDu~yQ>wfh^!GY!W@*QJSPn&I;>KyE3RoO%Oe>qL7+0KAS$1y2`P7|);0GipQ~`5G_AiV6euF6xU5Pj6emES$Egl5c%;3lovlkKxS$*%Ri@3VXRGfeL#w+P"
    "4=vNIc_|E^s4t5wXRT(c$ta-`&7>Nw)1pi(4W!JdDyoO3Fr1CDP%Fr%WhuQde5krADkAcv^sX5+S+MOTD6nudIHpafB&fWmg{YjWx)__FZmYp0>m=&0mMXC`"
    "k*iE12(B3&f+pRp1SkTf6{-2IV<-Wt;--42YN%NoBqqPG%BXLsb*c`i9<AD+3omCT#;aSZW2BU*_@Py=IHc1heylGgjjKg9DIztf2OWE+oU1LXE-_u9t}`vG"
    "jgM<47NBUSimH;VA2+M3*dkA>1+4U`Q7Vh1I<51izN~_&MIqOzUMh&Dj5H>!6soN!Q6^uhWh84UXsWd+DJM&$RH!qoMI?qXU8&}(MXXmMSFBU5JtUJcrl`mz"
    "{3r{mlBHO-IyGb)Bcf3<<s~z*Q6l}Tb*Y!3akBy$J+lHb$sZA_oT&n=)vI)_UaYC1)+4B_(yF^G0Wra{G_5A8cCdl0yd>cy+LiRI0<BN13asNVTp!seqpKCI"
    "<EqRst*aNJU#oSdEv8>2cD9eP$Ec_@?jR^4t}(2l2c~?iZ>Vo3e5E!x@2F;_{ijVEQmmvD?X)YU3o=cqo2XnQcdK@+eypUS%P-Tb&?jmov#Zad5(HMXovN#^"
    "xhZWZ>a1(7+9<`K{46-E$*SF}wyOCR6e&6*DWjAo*{iE0{HR%=wz3B>-mg2T9IKNeFev=1pr!GyWTX!y#VP+OyQuN3TdEByyC_RBR410PQ=<i_@2Nd0RWTqR"
    "HZXptEv-MOfTsbiOrZ-WGog<tcA{z}C9PMl%Ay{vHW{ra;w=ZM!ljCuE3G!E;i!nDaj2p)5-9|ycCiPj#H`IE;URUbV<zw^B&Rbe$S+#BdaPC}C#UqQ+OCtL"
    "S*Rkb1+4n3O(bwI`>eU5;H+>UL8kYlU@hz@wyDIZBPIl@LY%>@KB@a8^RS<*t)#r8kRn1Tj;I}{%Bz5+NUS-j!y*E!z$Ln;=(16&2&+~kfT?d7hbfdO52acv"
    "N*?H^=d5O_$Q%l(c`WrQ>89``fgWG1Nv2UFE3E0I{v@WUNTM*X3oV<Z#Hsx<0Ho$A`mAUrX04hb8?aR;NwViNSSTo|ZYUnCk*VLTQ>J;U3ahj!-kFv!y)Gv)"
    "i>w5xrL#__UL(*aDyOci(5gzWZYD{pP#Ekew=g2Auc7BK%_lOdK`R-bTo|gT=B$b^rKOxOfUM&wBr_zgS0-jDl&D9gIVPtx)~E?30<3!{4Jm}I*Rp1%wJ>g+"
    "r7B{UGO0GIFej}f{xoK+iX$(m^C!9}nyC%4O00$~;~};vEFsV)I3f9@JT!nRM5s@!Afnu;{w2z)(5wTg<}Es?uOnY5qODglt+9kA#w9<hrjeSY#;iRq5Gr1x"
    "k0>K1`zSy)z%l5oQz^HtGo)Cu|E0X6H>jU5BdlVnC@5U494IL%JFEGu3agf-YoRi%TC8v>IiqT=GPAZVlBg^e;xn)(gsh{fHLb@fsH|?R7o*4}X{$me!zy2`"
    "s1e+<*(v-fqbpymy(YONaVdl>l$r>!4y+fbC@@K-M40@kzanm|o2>4!3ag7CtF1nqe5t0aBr~zB|1(i9dMP}mRjd4|)*&dZIx@Gc?5m3@Y^=B>Y^w`4mMG$|"
    "#G>;gf1?{Li=~;SZY3$I3ni2!rYAe9r>i(9k0v6h2Qf^cW~=m^!813k88aHJ+N5fwh^mFFOQK*UfvQuiq^toXR3s>_t}GO-cB_-PD<mbX53Iu}7Nr!nORB#X"
    "lCgd)up<GeO{_nyr>vH*y%W_aua#mc11J2jkT2#kFChUZWhY*w5~Y?XNv2h&L98_^$sHQCt*Ry{ny$a7sHpEL^r9##<+EfceI_8ODJY_}VXAqihNw5JKCs55"
    "^QW~K6sD=GVH&Qrc&*;7s;n#{v#fk1k+A?KWw5UmpR5Tc+olMm$08gcW;772L9F$iVIm%x(VD|9T&UNeb((>z@gHKcV<~y7y{l2G6e?dMP^PD(gBo!r8Lf+?"
    "LaE9inyjd)I4n!B;Vl8IeW3iIQ6z<(FsdLfi6`Q$uB>z$8>fY*J}uZ7C8;;1o~m3eX`^qf_OEm<swj#iH#7PlUZq>DMj*8**dy<&+#}5-oT{mxs+{h!$}2Xf"
    "vmKMA$||_5q$u62q$ud9-6-*;jhbaGO{x2#`55S|!>DnvJ)^3tE-Wyjnw=dZwJ#O4GbGL{u&0%*l`LDX6s-g&YbiV@FCaFuNvr57mM8R}@g|uhFs}%pAt<M="
    "O(WW=^`*<IXeeK*STVsUWhb2|c&fUrwxVC6!>qV8v?k>#^$||9+NcAq@*SA0rmS)$K&L{Skg1g<^r;abOD_YhK_g(SSSD*PDlCenv#eViJ)*=Y39MJK*C|k_"
    "F(n`+5U1`hb})P>j;yJ(1|;e%F{1ygv#%hr7cKj#T`_nt3ay!|%ODvgN~NN(Rjfy?^r*nB2d5#fcQdIr(VzaM{4*?=yr*X=5~VGzaij2}M5Z&aGODAeMXwnf"
    "xvTZCT%=5?TC;K~^dQ!#MlxTu0IZv!kSGVJ!Yd@O#U4ecAFXRB5vozO0IWK!QmE3R`jnrm7cp0?tSts246D7OAsJ>UW2fn<L?bSykR&>$c&IU^=cI8j7p$qK"
    "r>LNyaV3_oV<p5WQZft|?x;>EIITq@iKHQ=OeqAY5HcVnJfTddk0=qKHZvikkEOJr&Y~zBUZDUr)Fhm$d#7(G-KjmVo3S#h^eGuIc_sL=K&qOov8ws41~7@L"
    "s2#?$rKnV<wWsPSHza(k%NTpD2dZ$GdnIf$-mJYMxgo<TS*l?igQ^Q8VyvL7LMY#?aiH@sj+eh3Mk*htFQqv&E+$wdGO#41Y9}(C{ICHf?<1Zq&xr>r6ekC*"
    "DJin6CaDW3W~uNpY_0sMjwTo?s30<|T&|m)LN0EtYAPWd>7)>syd@T_p)x<8-JlLBI;FRygQ^s&>Le?*gs3PfU!Y+v+N!Cl#i8-2`Y6vI%&37JldD*(J|>eW"
    "BB6<<Ln=L~#I4|{*ezPAL?_an7bplPhZ>13pelc)gd#N`2B`<FKqgWl4<RKc{+1LhW+`H;C$2j#owDJq%dnR+i>w(VVI>wO+a=~K{w9l*^s8hbFebe(SFWHk"
    ")2bsX@v*p=3#yMEZ7DdZj3ufd<{r!<$E+bIGaeD9Kq^bJqokOuYA;l*g(zXH0ICTo5Fs+MdMezj_Nc0;OswOokS7zOpsI*7)2INK&XwA#jVO++dapSsFfsq7"
    "C#*h|P!K7rldQR@YBnk=o~!em-Jt2H$0=c|C89Pa*s8Uo2Bp9)<f5)5PB9TGe<nmKT_jbk1gSG8B@lHf4J-1j5h4Mt7_12~=df3zu&MzWwxrV{)vNg{=c!UD"
    "(J5ad5vH&$t}GZRj;PEk#;PDGGplc#2qD%qD>R)bN}`3TVyau8L#W{v(X0=tU!_v3Bdgb?S0h@j4V?S3&8S`_Ij#pO6)3{1v8JydG#>h_hb7al`m0x+zA(_J"
    "c`2+enjBxHUM;7bOdviQ93?I+d#QpZx+towzOcWq%Bwq|Nhl?w|E!p^G^K7R5-6ss7OR3L<SP;;MXq9`MWN!RJf%aZ9IT_M$F4uBm#Jx~L!)!6{i^CDdZ0zI"
    "Q6`+AM6Kelo2phQVJ!NoE2g8D*csp@e5{BiKqt#6zz{jAFDJXKh^}NVW-Rn1Y^gCHsjC#Kd#Y5lQ<+Vifu{+qqbR{GI5B4^m7m(OA1I<Q94Fc)rLiiv#jUlZ"
    "_%shO3MhfCx~T)HZ>VpmeJLxW5T?Sc#U{zIxG{1m)Tj`mhoRxD*`M60iX`)<Ypi~&%&X0@AEsZR`>+|V503$|{-wCAj2(cg{i_VD{Gxa+1|x$hPn#L7KCoM-"
    ">ZU;_2&<qU?kFm!<0B5FIiba>1+6%!3$p;NaWp-xP$cyx$E+Hy$R&KLi7*tX<0#oFb*-SQU#VXw8lhk^t0C&3dm*|YlqqMeM6DF5{U|Fb%cvTp{-kFi;;Y9b"
    ";;MV7IHd&?$*rxdpQ|?@E+D}sx2yD_CzW+B8zTFuKdQZ?2%aOa&@0F!6r?z*h^hUc2`6%_tgQF3f25h9&8ac1wx*4uMXc)}?kS_M{3?N`*Q3`b<E${O&Z(TN"
    "I<57hk1m#-fDoRg`==iyO{wswq9tFiE30%Vc%mAZ_n<@@52>K3EwibsJtnxSkg;boa3&xqN2mm=?H>NDgsgxjmaKQDW~^l_{2_g)daSh?GA8~eaHK=3E*}M|"
    "f~noAhn`Lyn5#V~H8S<9)+r#Xk)bvyE-C~pFs+=hmn0r5iX0}RjHv~wOQ%q)YNnTx`KTGF=A)1)tto?|(6h3qUZ}1pL$0i>Xe#WhyQOBQK%{dS)~psFlB;f|"
    "*eNijBCJoY!?qQy;Hy6|HmcpR$SF3g<E?8jX)39!FOHS1(kTcgXR5EMtffS%ydlP^cqgo#hahM!6s~%y)~e5{d@Uua<*C0Vf2+kQ3Lf;W9jHkxM<+z8NUs*G"
    "{3(;LohKBksIPFKKoC`_R4k6L@2OxV3!uX$5-i`U$EfqFudECl!XH^KqNz=+pC@4`;;0cQPOEt;<|JURGNfCkS{+!cEFCVU05CKtZLA8SvaR%_f1#zEL>q}K"
    "pCu}&uAax7m#pq5Ex5@g%%q7DucnBo*eH%7>!I~2C^G}8U#wy&#4K*Jn<uiUASQLGbgG0PZ>&nRima)r%&8$MN~nn`9I5*yPOGLcVXL+>TOC8G->}!Mv93z2"
    "DWv)&kgAHQ+^V!89w-T?h$^QiKCFT!kt9{A;IXnZSD@7=oUll#5F~mitQb<O?U)lIJS7CDk|12BLNZLL$di9CJ0p&y-K~cp;U?~=PN}mnWTDKi<fz~$il$Ac"
    "I4L2lGbD8=1*!HWxSSR!K&=F=iL9%uSu>+3!Xx4+p{hizG%1uOdmhCd%`cOzs31Hd#wbUr;Gi%plcZ6w0i)L;siFd=T_-B6F)anG3?BTdc&4(aCl#NhE*cW2"
    "a;f>M%B=gPTB|`P(5V9?N+ZCb2CZAI6|Ai;bDL?apQ>veP^=8F1~3Mt1R@SGprny4WG8hcpRQ=F3#kMtDz0BJNUGEwO_8vaN37$lG$kgSF)3`OWhI9#E-v#d"
    "_6GSQ3$F31;iMTVmY?Puj;vj$=$^Hx(I`5gv!~x852cHtFCQ7Gr7laVB^nVZBCQlFNh$0zv#d6lV=-i|(x|nmYARkOK&>z|)0mAWDxX)WAS!;Wbg&7a@h1eM"
    "Zm7#7TC8RvK_(`sg)LsISF0DJ)F`T|<0N^pq8O4fW~))B+$BY?zniWoY$^L4RG@LDM<MYlM<m@NMkL21cr6;Oc^TFwYNBc`Ot3j4F_c-V&#kDex2)kQJ}KX;"
    "yeNn#A1Yd|zO&7%DJVp<gRRP~ny6AFb*!(cr?5RIt0L8}f2^w~l&71lAu4OG$Ew+#+9}nnr>Sl*>ZaN*%Bk-te5C!R<td07q8WCgo+$&T^Pn}cgCzE(KCjfP"
    "7pp@pi=<qtz^+`VjEW#AiLZaHRVRkAFd)IHHn0+>jHctMF02Bp%p;;QLZz&v`lEZS&8SkWEVMtTi7s&{)v0u;%%~EoaVV=LaIr(CUZ<+4Sgm)daiQs`<|r4e"
    "Myxihs-p=l_bDT%<FI)q#U5}Q@Tvr=sH!a*<0v(&Hl-aVQ>BKe@2<owmLaR9xS$%VO|0&!K`EB1@Fr*{Ris)e44l0w3^9GJ%c4~>Hl1ZLtso4h&$HLB2qf?&"
    ">My4=7#(ycSSR40KqO%fKq#}U<gB?UD4F3dBrFs(E++@8l&`3)b0jIJI;FO(VknuWLnKtJfv0w>ydI#ZJ}S4V?i2AOvMwyCrlKSz^DNFT_@ug{z#_&eIj<kA"
    "5h=TrPpSQ^Q=|$sHz53}DI}kzSRhR&$ti9rLom{-&??6zi>iU7%^Di4nl6)?o~44MyByRh=A(hHd?h|C$*4Lg`kCV|tfh#l6gLJbb|t>3%b~cepQLM}H>|HA"
    "^PtzD9V$gBQ?V&FC@wOpv#c&8p{%~F@+qV-dLyW*<Ef^obg1^NR4g2-A1Ym_)u)i8xhYsFcBwO|PO)7kkT3r&OC49DL#kw`E33M$|EMOa949WVgsfpEXes3{"
    "zN$wWy{(q4kgPncnJBiWx*r*@&8j4^dZmjV_#!2ykE}2({2XbiH?BA+4kop#BB`!2=p}!uX{X4kkS5x!kE+b7Td4}GrKNu|#+d7<4y~Z2W~5rIkgMvSWF#c3"
    "2Pnp*&8Cg0s-$M9IVi3tW2|Z^&Lr)qdm_K2j;9l_K&eu!$((+uBq(Vq<1J|;E+|JM?I`Ub!>5?3?kH}o8YS_e7pFh1MX%;5p(nPZ1dwj5eWq*}VjxK@=q1dl"
    "Ng#ojwIjhB6R!p+%A}1iuoBm<>#Wip*sVA-lQ82b;H>^G8zW$?3MI@Zl^ZRpr>X)S`6w5xO(<3@Bpa12&Z1|KHm>3)k|_P5)T~9IPpj0Y0if<Gi6n5KxrJ}5"
    "K&bvNfu!fGs;<HiKPa{*i>1IM&?M<6VJYRT87CL3DyDOaWF<$ea;n@iJfMvz1f<=hL##iniYe<Sfhh#1aHD&uJ*f<>YOFY`Otb)~kfg_?C9LVHZXm<27Ohq*"
    "7pbnPtRdPhftIPHnJKTVXetjJg&eP}<)IZR$f@0^_bi$bY^+QuHLz_q<u7EQ=b&FCo2<$tl_Y#C|0lqt4ywH<d#vIhnk#E5G$v6l0HrXPo2z*#53g4+)1^!&"
    "BQf9)vnT|uX(*kclP9dG9;`Vb3amRR(xS94^Q8<W`6wc&q^jR05UdB8Qmp5wry=L9&!##bi>!&NCYx8E0vjTne5igTLn(Qu+$nx3EigYOz9Fox^`KTHd90nR"
    "Bc&v(3?bX9m!$GB$gFlHMyQ3PQKxYx6RiHMl`poYSgjE${wYqZ*r_P1Cb5{Md8kIK8=(}f_NyMRW2V_HgP3Wma;kbS-6&Ec*({eRcB*)(WvVYKT&f-&Hl-M<"
    "q^WJIVVpXvXslB(?w2DVz#kkS+p6uT&?LgFhOD=pN}>~t+^6Umo3wZ)K_Lq%Fse?hOdWlsF0ZSoohwx+WUxM~0VRPZD5%<`6($R?gp$vs2_>wk;3fzzs;x__"
    "swN<%&ZwiPYpK(yl&m7GMkTPLAD~{T(-}vktt-f^KbbBbs-|}*U?-latE{-D^)30Q5U2s0e4@80RWlK=?H|V}Bds;8ks!=1+p5W{jIEffApsJsjirFA&#yJA"
    ")TI)ukE@`occ&Anf+m<D!6-VcE2~>4&4~sF%c`iQ*sKRESR+ldU=<!HWwMN_GpxF*sj9&w7$R7x&mhRB?l6a>9IVojX)J&#Xs>&zZYXf8$0buJJ|wZPyR1<t"
    "Ev#@RPn^o4^s!Z}RVvP@mZ%k_Hm6>zA*%PUpD@6sTQFd#_^gtt->NLD4i&zxeJZA{sv=q>vx}H8)~MXAn<<2Z=P*vFSEHOGl&DcDaUra$5GSmyj;xBD;4813"
    "3#e2qp{hiu7O(!OH6!k-(lELwY^~U_ho;l1RyB35->grp%&haP5S)W82CaP^K&QJX+N8~^+AMFNVyE}7TqlPnGpng6Pa_$v1g}6OE~;3qdaTbW0I9m9ZK0N@"
    "4XiXN5Un&M6B`bw#HpkzdKEP!0i`G@&nVxlaVQX~MknMZ2COisVX8wi38|B-{Ht{)Bdm+9<Ei7TekqTbyQjMuF(~7(8?Lw`S0dl9xu@Q(bEZwCb*MnFV5s_="
    "i>j`ylcYH)Nh2PhwWwC9rl+T?0VRJW1*&AKHZLcvWD@<Sda#kGQLHzss+RyEi>k(|uBgJQt|N`4ld7Psk*p)Fys2xVbghS^SSVvCcB^}{wH$mfz$vDwJhhCd"
    "0H=$lLaa=r2(82|ud3^;#Hr$`*C>Fi03^btkgpai4Xf5EP^50G#H!z<4lO<^U##OMQL3dT<S7j(?xnXVdnPrc#i=zaEhXEkHL9*9g{YIOE~E#kpdZnlEGA;4"
    "7_y0<)gb;PJuQQ*;;bmDBr3KkccCaJg{%c9o~axtgDC5ygDIG$i7?(GC98ZXY$%$lf~uz(R<2;A^e&RD>L_9)!zddi4y~~!9H`l?`yALPxu}Vzh$K*=D72WR"
    "=&KAWZLqEyKcy#^N~z7PXry|lMkWR>SE$P#U@T{-7oGSq$E-P>fG*&Kl&V`Pk*}<=$fQ##t|TL<Ew5RvZ6&rLh$*rtb*%U@#3d3To+1XMl&0mYPbqMu)h{ik"
    "_^fKIL>yQg)Tbe>YP6Fmqo8%IyQ-BaCmkiR#izq9&a2C*87UgELL(KeH#9D*tgHSY@F*@SbD$(6_b5Fku&~mlTO@m@^R2lqAt<4vj;!6Pl&mJ7*rVLC4WP-Z"
    "pq;9qvZ7NjL#>r4At#Ni$*d2oHKUmyH?Ve`2d$Q<ATPhDza|{5WhU8`XRD2`&?49-7pm%~1}1?l6rtm*2dRmyUaZ)tTdFjoWvCUcV63sI+$2k_0wJWV=&P%&"
    "kf!r17n+i#LZ>XL!mOel0H$58ud2a{(W|(siYtwyxFz2wKCMQl#j8jNU#BgpSFWq4I;@i^)~yAqizvM+Fdd#F9V&;aUZZcJWhxD<zbTfhl&r0$mLC5s2&nQK"
    "1*C8!k|l{Iz9=uI)26kkR4U=BRIF(ux}~0>lBifHcqsm?6{hK|K_KI(;~IOQ>8KYbt*z0kPpN*X?Wi{-2c|`=v#bTNfGVS_&8bta;TD)MX{el}kE<7@kFejQ"
    "&ZILfXda~<4JZh#qbhK$X((kNwWD((t*SAuJ}o;ch^W@3?5YhTC#ZC*R;uZgsj4oiil?$JY$DI4u(GtHFRNa#cdGZMUZ`oQ2_z`3Ev&{R`>aAMfU8p^%CV}g"
    "Vj}yjhOCCH^d_eusjYIX0H-9Tha9>kX|Kv2>n<pzDk(>-*BOVHEu+bt+ph;D<0z6CZl;2)j4AgZ%_%f6F(yDLimR3~d#RqQd?rCB<)C=1ldMrGRIC^x5GgDw"
    "0kF!L+a=5>(5*G7ASz>|MV)0PN+k)Zt0a&xcpAy9X($va?-?X6sjUSlI;>x`JSi8kCMxrz2&h&j3$i(+K``c}WUA(@gr&!+SQ1mOEGh=9QK<5#Xrj9>@tGel"
    "A*_?BQ80I+c%+N0h^bSm8>^zF9j)-9E1}&e7p?god8&}DE37xH)~E%na-qwsk1X%2O{}P~{Hw>PJ*Kj&v#j&1L!zuHw546IvZhg_P9@nWXeSyd#Hf6%B_%{H"
    "Z6Z`Ajwwwgd8<$+GqLz4Js`3s!6+Z8ai+YeJsk|FgQ#;DcBtSm_MIE6zpv^QE~T-e6(#7T_Ny7K51z-S2Qob;*eIl|i7MHyIE5anC@03O!L6YlF_*}+@tq~7"
    "G9^8v=Bax#(yY*@JFLR2B^ZA$nI^QITCU-+g{Pk?88)3Nu&i9HVXNh)@EHTFCnvJ2V<T-Kv8qt3ges{hNvV=31EwP!Y^M#Z*Q}tNW+>L6g{$$dxSZmkP^z}1"
    "RjDwthNA`~axiZxb11(iz%n|qhO5i5Gb){)SFd@jAgoL$hO9`cYpHcCWvBkDF0D$c@21KnLN4y7>=Y5GCMspB1RmlfF(zNE>9Xmp1+B}h%AnDoU?smUEFaA)"
    "DIP7WK_%grZ>+ha(=FboK&c(3)2d0R!m8RQ86LEzuqceDbf8_VRxHpl;4IH5&Z*k09I2+PWU5jybtz@6h$Va}K`Njyc`)D`Pb!_OL8@FduNoJq*{`-OnlDKy"
    "#ikxHWGU<=?4Y})MXK1US*K5!^{eTq7pzU7x}zH_>a4D)i=@w~cNJAC;G#MpGOU5E^%&Eyuc%e0xG-L;i>zxT7OaA!EGt~8q#)0%^qv_lMW`yKq9{e4XtE=$"
    "DXo8`BBdCuub@?_=^zZOD<z+$`68l@UNroy(Jic{3#u}whO7y#)SSep-Z7RWR3yx!-ll>nrmVd$QXo7rA|dmk2q+q~N~wY<?=_Yj{E;sqbgcO*XR6+)^dvr{"
    "MxnzM-XU8hG_lSx2r+1>^{6hZKBQwPe5rab&!wBA>LX{Xn5U32v8?T^j|~;B<enxhR3i14a<G7~fiU14*)G7TCaHTUX(!OC{;LhF44@3H8!6JN2OrWb->~bf"
    "52{qB>nXLV#Hf#`5*ZGmh#YIJZmR;SkD&sn{xHQR2PG{s-K_B>UoAT+`X?44Wv$S!IID%K93)RA?wn<<C@6U$svlz}NvBPx&n5(|-l|t8vLyPaT{O?ABq=7U"
    "c_CP-`W<(rNGUC+rLgj<9H{@QoUPxWNg^~b;H+G!79v)qRU`qhjid&rQKl5E0jvU~9GZWq9j$k)KA@E$46_p{XDYuaA}Gc(r!v~01*r5U<((O=Ql2;-*&Spl"
    "t*Bb9Gp9#0_X8TJOd<y@CL+urHmQQE=&W|C1}pg~yD$);SsMKxx}bQh*rX?}UaU2!YN&y$o2<F8h^@dbHLYbSA}zurFQDlhX{kpgaikKjcBwa|LMF_mJR6}T"
    "2%>7F;Uk}*!zYxbnXEV^1Txg3RI6^VbR~nRSuRtfjH09`tfz~pgPm)zbtoyVJtX8O9h>!}#xA@f3$7d|p`{NcDUKqa=&RGL@vfO9POO|K1RK5~yePIHeXB9C"
    "IGyq*>#A*}fvCWw11Q-Y@f;wm+N@5V%bo<Pq$Q@KHZjPlIH`jqxSCB9S1psJv#iCXz@(rjxTydn5~!`Lo2)FN5T*SwTdf4FW~mb`#w6q@1*jFMO|S#1Ah5it"
    "8Z_9arl=|)-<`}UrzIb(Kdae}+a*7(x*pT9d$dlf+9`CbOt7se0i+$M9HSf|gQdBzcb63{GbvT2%P)GYK&)OYStR+WUoW|*)2Oqk9;_iP1*to*#i~20kD(2&"
    "Tcvv^>8g{gjjT|j45@-2?5UEe>LpR2fGRnt@S>hATBdZPL8fw~i=x^j<E+dYZ>cFILMQ<#o2il~Z=b!hps3g<za0=TD<;&bSuX6QjjH{kL?nSEqou4UQ>l-r"
    "8Lep{)ufyyp`ZpZ)2%|LXC_K0K^zgKTc5%#t|!!~$Ep>jXDS0O#4|3bJgm1c@u5^GLMB%vCb4rZvM3Lm<uGWcE2*TTQXvej$0$s#R;i{9cc{;(N37+i)T_#*"
    "D4%Yq+pZg`wy25{sVIM@uapX<nwm1Mrl+2%JuY*suq6U9<)ziB!lUn~5Um2OGPGGP?xYc_?I>xaD5-(46DEJGn<ap#X{RbCx2o47F(LRQ{h<pa_AE54;30D<"
    "qACBYTp^yN3my|BQ?!hw0j)<Q+^3tU7N$p^RviDNlc_x+Sfg$#im8ev_$_m&^r^(EJE;REP@%7;60LO{5*3uJ!WTxO`>?Go$11O=!l?_a*sT_-2CXb4uAfsV"
    "(5l|3MI`B>`n6D}e;RZxmaGLRMk%Zqu^H&CaiK=6L9Cdm03359$Ru^BucW`KHYgJxOr{X3Ii-fN^RUG!zA0EKPpvQ|rmQur2qs>YDy$Kt#-6sC2N{T~iz3Oa"
    ")hJY;{;Y(at*17m8lb7HMX3;_iJKWPU!|9s-l^KAg{T^+BCKAk%_*5K4yi&VcCM)?z$Y0bMlDCIJf|3)8X9Y>L8|d6fFz$FrZKsu=Ba|HuPDK+6PPL-r6q5$"
    "WF{x4Nu<H0x1|}X<*i1VSgJT2<|xw`G9llrNF|A?R;m}R!6e|QUMtS8$g4S|@vJtfP_6$ZJFE4kyeWIE^BQO+TdSt7(Xq>^ORW7cCzf)p`KGZX(yZkwG%k0n"
    "D6(#-MJYF}lAFz=93-Z&{}_Iyi=6QoLa90`urSmp5+x!i(y&*gha{mS9<5!d_#w=x600S#P#Z|3E-w_P4;*eRTPY7E-zA`=MkbReT`hwm^Ch$}kfbdf4lX#a"
    "ca)2)1E~t4$fE);ys0Iv(WKy)<g6?w*)2IBq$fNm#;GEtAS&3b5v-o3!>snIEFcA}=qM1XG^wu~8y8kDF03RN!XEr5#H*mGCas91wy1I_BCWrt-K&MGv?#G8"
    "ZmWT;xh9^L{v<Cb%c`xW=BM(kORRsWl^uwu4y?$lxhVdsp^#0S%CEZ~1e80nW~Txnf~>=<)~@ZC*rc!|#j!-LT&M~l#HyaD<D~+seV?i%lB{*4Zz5DE>L}N+"
    "=P3!OF0p+oV5}l3WUPFuDkpQS;3C|#)*`bip(+<9C8)nJiz#p_b*?WH53GwHL$HgmZ6IT+^Pl9aF0VMS-6aL91gtKdqA4mYr>xVe%dDv-v8h$5dK&kp?XJlh"
    "XCh{*>Z+NcajBi5m9VF){V05@2be&ukgHgz9H>^PTPh2n45L0N<g8JsTQG(xN~}bw!>l<U4XZt>EGHuzIkY9MgsAnSx3D&@y(zgV;VB#`P9(7>{i8swL8$?v"
    "wkb&{TOshL@2uG<_N5^yU?gECAEdIV53f-&H!dh4pCh!Oi6Dog7NnM_(5F%)uPCLhnIpifVkso8IIRAsps0?fgCQ@ex1qJ8uOJ|;6|Lc}dXu0e>>&3hZXCCz"
    "BB*Yhc`1e|)2ZO8P$v5#2Q6PAL#r4cTBp^Z-L2oBy{a4|=d2(j#3t@A>zgvI5v9GNE+-5q5-L{^B`#B`lB!jhl`8t7vZ75T@3aRSi>z9!I<2Q6^r`ippD6vT"
    "%qCN)uB#fcXsbLVx+@Ey6{$+91gR*fW~@J{<)tJiOQc7wrXt*v8Wlk^VW-oqQ5cb|pRNEU8>q0bnI=yfwkV6O8>f~q0IsZ_f1qnEj4EudJ|=~#`>zPG_ofA<"
    "wJ(ya_#BI=$f+hOvMMjIU7=m8h$$khKCC%1{*Onb{Hd&|6s|@oq$Mk$OQlgEE+aj#_p0TlA0X4D45`VVW+3LQ<|NlBY^)k7!>n?u>n`yssUz^RDJuOaKd&IL"
    "XQ#I%`l?YWzogBrUndN$KCX8tsU(o8il;v%P_ee0$EDXOZ79Vj<f{IueW;(F5gxxJJ*gb3My#AHq^sPp91#pGIH*;sqpY7N0;_SPDy(0pQz@jVS*YNbIH}{R"
    "=P3{*`JTk7-Z9s&Uay9#ouPIogsms4Tp@I@i>zBA*PUvMlOaJRf~#?=za~zsjj5Y2xuI9AEw4JVf1vuRK{oTNbf=!Hej_lbP#o2$X(`F6`l}PCjHs8eN2?zw"
    "vZ-*7J*pfd@hBv$btq&gc&0U~G94T;j;ll@+_6)xWhw`?P$>Yc6DrP<geHZl{xBn`jU`a5?3UE2`LWNgaI3(cA}YJAmMF2N$E&ibZLGzk$tDb$^eCFBUo01+"
    "5v`3ScqlL+Agp5^1h6%$zn4L$NvSQT*&Wy@^Qdqv?I?jHoU9ltCMa>L7%nm-tERW6(X4%(#Hos?ajD^|o+vS_{j0O6a4iNaEUPQ5->MO;n3~ckR;acr&8cM|"
    "p(p#RPpmSnkT9{Rt*mh|cc6+Q<gBKtTCdG9gfKTKLozKXuAclAfvSwAwkrE4{3<dcTp?c_MyG?W3^Iu?<E+sg^d!Y7ZL5E(Hz$LrN1phqRT{W5_N7xD6)L5t"
    "m7Ff5N2@lKwIZdan5<+ZWi;I{MkpsP0w`dgEG=i8N+TqxP$(B7TBsN@N~Oe=xv1BhkE$V?CNNp7S``MYeW({4B&Z*%N}XmNr?yM1d8_Rs2&TxY8>p_Txv4-h"
    "ud6#F-XztmGpFVxBqu_uA}MU3nX6}<&m`5Um?g}t+9`&lIH?Y(C@A_d9ILFH3MQAOdal%@M=3-w&m-!q1)@wDm8mK(sV`%xk|L}vK`2A4G@g^CeXB7rWiYIx"
    "GB5ZoAQ_{m?<n~w$*cpgWUJb&v8+O)#jN=(KC;)PXr-ekx2wORizxrA60F)K5~z5mDX0I4x2ZX*@uf_mkEpycI<2)SksP9{Tdd8i5D>61k)AXwMXEBW8ZA1m"
    "=Oh%XS0!Sk7bh|_3L+9Hqpd-x5h(T~zOx}DLonK_vZu!?XsnE<H6{S9H?sW~N2n&PajI&lMkyby1FWL0r5V$n6031CKqwBZhcR*@SEk9J*(iIgQlh7*XeS;i"
    "3oa3@ou&Dx)Ux9><0sgq)+qa{5vfh2gsd~Ho2ZGYza!TwK_-<ePO6Wjk*O`SHK>%QGOEO-Tp^FKi8I|MAFw#8{wTzw#UMhd<DDa_4=J1_H>6yl&a7}OJgz{k"
    "$)DmQ111M3jjACktE@{XESRdP&!DlfQ7PCVg|OAD&ZHA5)vK=~q_X7(eX1EGT(F!qk|-CeA*{hD@-e%jZLD*s8LN_|&Z06hdMF&7QI4;xYNscn*R!Q5_np11"
    "ET$zOR4A^j)vO+>I53<f?W@|EORC%{nyL;hwWp}8;HjUh+N>O|=ATT3e6Zgp1dRY7rYF&<!>Kf?{-YzSFrR=YOs$Ws-!3;GO{jJ#h^#23$*h&7+aSTUIjRpR"
    "R;#V287fRLiLx!H-lkZw_@pc|NFs}+Sgm_2x~G<_x3HI~pQ(SSLak7xK&XVQM<@oYpsBj59;*8=AuRJQ9wqA}M;Q^KPph({aGxZgrzEhb&?&i;y{HHzt}eK&"
    "1S9_>hAL_&Ml#x@D-9l{pRf8bcN^@k2&glyVKM%%0ICuRH>$FzL#_HUiXlR+g{(fP87XF^{jrg%e<=j3o|6Nm9IPLuN2nsJBQ$U+xU0jg=c%@qEGSJbL#!z<"
    "YbJTDNGFJ{y{jc6H6XQ|9jD5u38ZSMr<He=E-Ahs{;&|E2p8HN3aCUeVWoy8qpY^57@2ybnx$8?X{5O+87hDpV<5quJS_erAFAmv_Ng@?2Pt@~wy=zxel9>L"
    "8LdU8-6t5Pys3jL>?jYeJEOp<b*urZ8K_q+XRL7{d8ZYotEK9pmY&TZJ{aU6A*nH_d!@ZC*CV8(bQl4u$tj|#eXI>CoU3rA;;dvP#}^u{qo+WdxEr9JJ*bVX"
    "WvuNZU93K>iX1{S=&7$Lt*Yy*H6r?_hp@M+s4ecIlpcJm`KzR)@2o+rWHYC#ktols<EQ4SU8#61b*DBb0;ho|@T>`_Q>%g|nK1vU?yM)N!mLuF!=^B;gC>zF"
    "k11RTR;e#2y_|J0@+NwsXe#(8A+G7F)g~P;vMA%8&m-}uE2>AS=q_EPqp05-K$pFjRwk*XwyvzP_N$+yW-J&h@1?b=1*bcxX(g7ZH6qL<&LZBX+bH6xt}zs_"
    "RU4YCP#q<v8L0%NE~uKK#jNYA<Ed?~xEu&3h@wTVd@4Ga)~8LV&!xbuW+LXQ$*9$^Os&>1=c-#7t+A4;=qc(SVxW^KW}#H4Kd2TdRjL84PbL(pJ*(uY@~L4i"
    ")}bjAs-xd06qxfTx+HX|SSc2(_N+=M@vH<ZIH*D}@F>8kSd=3sT^K~CKPXC?%&1~1tSI*>qNcK@V<V|3S*<=OHmMJ(9IV<a6{Z%MHLd=pBp|UJ(yV1L1fYki"
    "d82o$G$WF)Uojl58X-h2psCBKJFJ?KL9Uvg=c+`gjWDP#o*r7Q@~B6s7nBUHLaN#*jwXsAX&6GVkFY1GTp_k4<RJkbh^x9JJSIIQxu?OLua?ZOA|W^<DV~ZT"
    "(JE=NgepiS$}P$u1g&AI(JiknrKl_}tEobw{3)rgD6N1b-KEnf+pF?3Fseo=BcSA{RjJt}RirMOb{Z3{P$hM%*{e1vbRa6JzAE&oB^`~W*{egV_aIF(H>{~C"
    "Wvf0LyD4cbqpUBeM6s))RjBDDIV1k6LnLk~wyb0)5ie|=2OaRJ3^6RDXs_ca*rYlrMXZ7)L73n%yQX|29;wHy|Eb3?E}F@yb|lg$ajXg^9~4g~6|fbw5H9_s"
    "GqFFYiL6GS7^Ms-ekXmd=%yo{!kzA{;3ylfV<-tM44guvZ!lac1Q(Vlohhaxi6$JZd!5;(^ciNUJTSwo0IOmgUMfQ-ey;|g?WHcPVXLOC7#rOyTOn5^PBK`o"
    "l^J;;!6@jfQYAVm465*~0<6EQ^ru25y&@@*iL9a~|Ejd3iWq~el&s09sW3_*%cte6XP_9Jx2d8maV2%Bx2f_dLL&k!)TrC5ma1o;L>#6hk0=VNBcidUyeP(@"
    "MXkW40;ff%LoY}k$R<f6o+iSn=cM(h@u%e{*sKz)<eJSR-K*E6moLkzKdcfjeyk-eYou!>d#H*pr6=L5)v&iRGA4Maud1@FR;mmaX{qn1Qy<YFeykEF;I45r"
    "qm~@2WUTQhA1I)!ex~*&|ExW%rKWYN%cR+x;VXwF#*QhiLLa}P0izox@Tiz1zb%8BEF=*v!zv3XVJ$DOMW_~sS}3fjMXXaWQ>@df&ZM=XpeQIFzBO(jjxMw&"
    "mmSTkF)7d}P#o&4?kwr7<*DPS&n7UeZL7g8`l+feHYx0@$*iuh2p#z&0WhVi`=&js91+VZ4VYl2X&4%-WiF$u6(=$%9w@yq#Uwu=S}9s1lqK}6NU4J^AgIf#"
    "qooa|->UVn4kw}vXq#U&5Ft>psh5+iOs`C*JTKv<fv;{cizrvA3nw+LHmAX)nW`)$VXCPluc~#i{jw}7U8%;O#3dc7mL&$O$s0&1e<#(gYbkg#IH&+5Mkv{>"
    "JD&w7j4GR|N0Xtdtf$+jRi<O5l&g6y)hT_f46tz`5vgUR3nrr<@2mzf6{PB^qpX*u$0_isjxg0JnJe$Eg(X+16Q(z<eW=$cTC}RH69*iqH7LQPPO3{PD3nsM"
    "IH`0cRjK1Gwj30!oGjd?k(q`k60Eq5+9yt@(W||zL8-i|B%qY6|D}{M;W4VJ2c_*Lx2?6CznBIv)FnM1KC3tvN2F=4=$?@%ccV!x4XEp_;;D$Mn4_eqZYFx5"
    "`k;oW|C`z*?jeV&gC%&STBKd4E+;vyo}o!FwjrA<tR!+O->?j+MH{iF0<BJ|^rTUcBB|0Jg(|x!J0LfqUl`CYyqbR;M=$p!nX3?~`78Lbex(j6Rw~@7KCY*v"
    "=B%C-Fr;pxTc((%T_WQsf~X=QjwE-VwyHI&ZKnyaQm446u&3sqVy4)pDYOx%+^hhs<s>7lW~%A3)g?!)m7sqo#3VT%a2+C`l&}7s#~}(Ta;(p&ohHR1Nt79?"
    "E2QzN;ij`7l%pQ7X{a)+SEB{0nIm->lcR2^60Ghh{i=kl>l@K2;wrc&IVWH(ETkN*Kdd__kFUh8L@TwcJ*p)xN~Er;9j4QuGOEY0m#oJkDy*X*Y^=U7TdWB&"
    "7_FzIT&K?^ha_j8i>CS*EUH<Y?WtL)?HX*WR3}8Nte>PPq9+q6$Ei^$x+x;9EG%XtF(`v3+ofNra4=7&4I~z-Qz*otWS;~xETbAJP_CM#)1D-$s;1Q@Vln=l"
    "Dy9dV#;Fn?)T>P>y02`h(yLG?o~_a(=cV)~LZlh6vW3eg*sPK)im1M#IUc~PcPRL%f2_Ema;rcoLZk?xc`U#fr6`G~ny&*gqof=ryrmze7AlFX9IQ~Mk}1(A"
    "FsUZ2Or3S9$t?7qkfVXA4JQ|^v#F*g5viaqF0kY!8X~wXT$cl=-Kk+Hz#H(W<D{k&9;i8>(IHeTCa8=c<Df~b_^r&S&nOJ0WUK%mKcKFuE2}E4ktnFFF)2c="
    "I;aS*38n*{D>O-zOew%9GbG?AO04H8@Ty;_xE*b;m#MChn5*s~e<)0$wWyh*(W^-(KBo*GwyR?)wJ_Bv&>a*Rs38s^I;BA<?k!d(4I}NTi>L#qvLHP!i6v4l"
    "ogqT1>>+S4J*q^l7cHbChM~!<r7B{nov1#oZL4r28LIatLaEaxy(g)pq_Fd<j;hBg;v@>J)*DSM`Jja<oCtBOb}34(6)_I1!zrDxf}}4k-l3u-U#RW3pRKMa"
    "5vY7HhpaNKN~~V2)gW81_$S1s(x}-Vs-$VL%`w<7UnGhqU!q8;d8r8`aVT7@OCz<YF(|LDPaxH(4YbOsmmmMF<0FC{U9dSQL#<IM>nN14cOL>UB_I2&4zv%d"
    "UaVKF!YGWXl&Y>N@+f{NC9ZR+0;jDbq%5bYX`x{#sjVBMJd;HxUL^ae*)0#LX(r*UhN{q@!5LyEvZ$ytj2=R)C8o%z<{efc2rgPD)SSd0f}P)<%&KjyZzwdY"
    "N3FCYGAZ1wo-cl_cd4GM9;{iX9H-^0MJ32I)+mgqE31X8P^1|%@v$qWuPC7_ekrn`d?kgdPpy-#*Ds|cBd16h#;p3O1gmGNA*>3n^{Iy_T&duyGp!OYeX>8V"
    "_$6p4KryZqnJ0H7J{YB}+N`3kk|}Z~S1RqGRxlJMktx(Gda4nfNT=+q>8AFoPBBigSD-Mg^Qp)s05gTJu&R-)ODFuR)~YkH7Ofbc&8;<{ovi&RD=p-!oUC4-"
    "cPUz_%_w`RJ*q0Co-mD|*`?=|Iv7{0b|jrBj-ef`lOM#X*Q~&?g`Ops>9pXTVJgk3xgl|>iy$VP#H&@S{VrOpz@wm@fi68U7BK#)_Z);A0;|rbi6A={W}qRe"
    "QzcrbGAbuA^D8Z)pRBvEAE4hejI6LIimKJNTCg0dEi|1XlP4V})2byYQ>vz}Qm6SH_9)3EF0IY4C@i5d)FJe$(J)b}=odQ}4<rJpt*m>lg{(ccUL69g#;+}`"
    "Mv@V*3MwKf#i!9GSgcv6#jI<rQK9=Yk1AiR<+Svs-z3$jX{^w!(4PIJ(kR`i*(8uB3Z=d#k}j|*{;%<(6(xeKuB^T%ji_TIj4qL@MymX*D=BU%(j~nxX(B49"
    "siotn!>kw}nyI&-MK7Bl{3=o*Q>xvZn5kQ=+Nen=;xR-W$0uJS0;+hbdK}oQEGC~N<*kw>rlmbBwXAn1XR6_+VXK}fhcQ>B#3-CK@T}LbvLqv|0k9~k5-#?t"
    "9yZ}E>8#PDc_|_&kgLL~D4c~Tl_(FZ<Dv5_#Hk{sz@~GoIVg{-|0YSSim93*L9IfopQwW}VW>~1nJAs6ULoQ#!mK(aqOXpqrL6F%UoHV8SR##|;tMIKbuHek"
    "L#scmt0ROVTPY7J-l;quNv>NaFD2WohcQwrzNLVv{HwVj*&m*yiK=cXO|<YRxFLR{fFyb;Bb2P5CMQR;hoR4`$EzeOm?Pq>MJNy;DW_$qk0~RW^r`G95Uiu1"
    "r!c=G?IzW!iK##`Rxq2Wo2%8V3#xCSXDL!F4<tM&FD5x8fT^`G=qd^$C86~$ktY`!5h`e`R<6`7xhFZS2`*+VYN!Gtj-;R-g{+XJSg4{X#3bUWz8YnyQ7DEp"
    "RVSINa~1L^60Ml3At4MXG$qZa)v1IrrkGW%SuWVD6el>c+^k8bi4R~O6{%;d1TdPY(IXtPRIHz@JS-BhCat8UZ=rP}S}D3HKB~g1<ezq_aj2fF6)|F-NHAn1"
    "FR7I((yI8SY^ejM1g&N$-6eah3M8#28>BKN0Ib&~g(&x>1*&*30H{c+t{{UZSF3?3IUtlOET{P;yCWc~ekHo9YN<0Lyr_mT@G2K6ohgo&<E*w6YN#YH0jwk_"
    "TcVt*8=EdK>7c_PS*63S`K+cbU92ghdaawUR4sq1>?A5CZL91j`l_R>UZ~x!E{%Pn`>3TEFQrH^yQMOy{jAv{2C<8*ES#?;H6C!OK&`&5ODj{XudC9lpD9Bj"
    "g`sXR6(wVvw5<;))+Gh34KPD2hN>N{mZJk5+cWsCZYM=5-Jz<d)TbG<r>&M9rmPSsvZC4<`LKSfLM{lYxT`ZLT_*IYNhv?6|FO0hFs)%3<*O>KWUTzLQ<}=H"
    "=&Z`9`>1cN>nY5pf~&43ttlR;NGC@ow<HxL^sCt^+baMlSE%W%r>ILbpDmuNLYp_HAFe;Fshn7{YM1`3S)&mt3McER&MR1{<Ej!R6(M~thpS8?Cb7%07%=7~"
    ";W4@~3#~?-(xrAJt{@z+I;<C~>Z%i{x~RIQYNSoC&ZiZr_MV)okENKX1ge;+oh6X0c&qNLiY7uI5U`acU8q>H#i66AP%HzV_pGL-C8>U}z96cwpsG?S@U4ok"
    "MXU`ZTBeq&x1|U%o~-{Nza#gl7N9gJ&!{n}_%V~MZ>!6yE~hcA1SsJt*{p9N`KRX|xF<uc(j|AMLn-Gg`X>^ikfE9@e5Y|86*5PtN1y7TDI^(?)~xTW@u-ND"
    "iLhp@5vEBgBdnb*GB2|z(uqW=n5X0<)u|mat)%=Z2%cZ5fF5`%)U)QP`>KqwMWz|Bxt0U1e6K3ARxA%Ax2#pH@~K27GNq-Zh9Wqp4I%oeBB<mh2PTOr-m&1Z"
    "OsVFqP%<neoTMSEmZ!U{JtgC;OCe|~bE{?{hbG;skSeaF+!<q=zNSQ^Rw<z(BC_-_Dy`irPa{yN*skKKr>lFO`>VXD_NQg9Tozj?Bdil7gsgU~2OHn4<Fibl"
    "0i-Xi{3&y(WvLD&YA~;?{j9j7W~`U1cdR`wy&<!&5RPdmWUBM7!>Qn*POUtjR47@daH<+9m8=9LQ74kA(XnqH?joeC<}Z_`J}E9J<fxIX&ZrnC+N@+KaIDoK"
    "x}#sM-6{Z~m#t=_QXJ5y#jKPqx2iXwe6CHXpRnDi$1w=4)}(KrHJDMXjwZgT%qoGX4yl5sL8D_Vf1Ee0$R&iNR4J6DC9I~VjwEO$xSTPoE~s3r*(EWa`XeJI"
    "=c!|;0jhDVX04_o_9(!sSE#eI<saa!P^s9d8m=y{W*$bV4kaS2swvZ{+pIOMC#;yPXQT$JV61|ru&I71{G~yxEU50Lc`EX%o29I)|D`youdE9r7Ntt3u&OUD"
    "VXWw?607d9pQf!JFRhlS-ktxc%P6QS9VgJGuBGsxyskzfd#K8+e4_xfo~o`S_9WJyH>yjhYN!UVSRnByZzSm`1FF#+nX>w$A*r`2m8l{n<Cw>!*s9B{D5oc+"
    "gepoYgRBN5ks2r{?wbg&p_=5WX`fuIXR4O2Y$s(Z7b)+lE+^(BV5ZL~R+vJnJt?f6X{_un%pfKxzAq}IRw_v&7^vnSq_XfSmLT~lA1hF<&Z0;#yrc@IVK8W~"
    "|C@cOz?lQ9BcMm64z1ItNTaT(0IWA2_$}G0;G}CQyC?pty{u@Yh9M0gPcS&7Dkuu8Zy6FKt)m1eHXw~HO{Y4kC?+ti`>CO(nH*-RFC4`n`KVs0ZJsD0kfy?{"
    "hpqst2&hykpDOhz4y80IHl@WVEv{82sH<cxHmbHL38mYsIx1nOI3!D@Rv-qj1SWc;o2<B|>Zw{Y7pw@Th@avdUaStS$tCWqzpAJyDJ!+4j3kw;nkWJ>+^zbg"
    "PN*WN)Gm*u0;rc9L#2xyf~V=MP^bZ@>#Xdi9je5tPNhUGR3}p=a3<QTzbEddo3ODdd#B@~!6?D0vn_e3;H-V2yR6SC8KZG1=!MLtV6C<&;iXNgZmRAma4fo{"
    ")+Ldu_@ry7)*qy-^{ghO>8x(6b0)zV(I`5vcqT`%IjpIyyrSr>=p)~#cNx*F(4Y4wV<Z}@x2OiH3abUGFBd;2T%;eG!y?NrZm316m8u%6ZLOA}38yratR>i}"
    "#Hd-FSRi{Xvb1Hb+ok)k;Hg-v)TCXkm#SB<U8ne>lrD3yiL75HU8<#@nydq?E3CmN`ze5<Z>WPQimWlPL!9oYcBy5e)~M2`=A?ukE~N&qF(8d9ZK!9Mz$a6z"
    "x+gp?1u0dmJFc%Oqo4Gv0VWW!(<T_T4XkdbFRoy);-#Ia;;OT(l9ppFQ<|Y5Lak|<51$Mtzp3Y>_pPZahbUMoWhxz~>#La&U9+hm0IYT-4IxpizpJXBpr6*S"
    "z9+n&?yUZx^`Sql+@YhViK=p}3Zf9AXRQ&eNFiS-v9Cj@)TfUe{~Sjx8!N4;-Kegj_@+N8#v=EvN~n@4`kzLpfF9v8e=J3<nWq-5c&c|UqA543{H?XHuP^DW"
    "P%gGAhov8!52$6N#wjqYE2(HC-6veE@2Ji*Hy*1ntEO_O<STNfRVZ;O{j05|pdihrBCEotw5A^@#VaTq4W7cMs}vU-p)6mW6C?GilPR{OgdiBPFDGIh0x7qy"
    "!Y4DPXQt37O00V&Ii{{C1+GD<q$oqGf}?LC1uiij6QbRwD5{L5W2dDUW0cn)0H=7Xu&rAqbEteLccgTw-K=k{#H6IFY9<<{=P|~p3?<y5ysBxaFsO|v0i@<1"
    "L#WRu5GjAEzN;oRmni(IRjmH3W~@A>3L@t!;;NdcwyL<E5~KmAjH`?&J0`p!QW>tPZzzqUHn1|Xf~>PBH?g4^rl<*{tgN*t^bhT&cc=EBNURYlG^VMb2&Z?h"
    "j;IN%z_1V=x~#aR@umkU{Hq_I`>61<Zm41@5F;0<37V*(qnFgB@-M9<)Fb#Q#IMmXRH(u)0Vs#6IUW3`TB^CM^{byDZ>G&KTqV<^q#Vg3OcRkM_OE3oXe?JE"
    "EUc_0nS{lwnJG%CTPtg%f)~!FbRoE`uOtX6KB?X%$fba+%q5VnN~}(&!>wv6d8#%i^d@N{2qcuMd8*y228>*m#3{)kFQT6s{HmWIkgRGZsvu{m(WUdPVyq;o"
    "haq4dpsTd3<*;Ze%d6$Gnjj!AkeP9p1hLh->oe=9RjpMhC@l4<La7`j*(lx}eJZ6QW+}2P-lq|?Jt|KvsU)MOtS-45BBN6&(V=K6j3`hkoTxi7Z5~^n{j+VX"
    "g(#jZo2wwHycS)g)2tMyt*!tvkf?DmN}|=MeKZ8E&?bQ-tEJ5tajdm0RIE9lCnfSJ46G_4ldTOPe2j9CdZ>dXQK*!s?kCcz*e%W@&neL=0IDjj=ODr`m#6y~"
    "wJ6$=2B$AAAsCJxFsV@})TQ|lUL?ONl&T%9tf*uk@-lLx#Hj|YeK0aK(lZ9Au&KBV1t2~sL8-qiR;unOOP~U+S0*g9U#<?VmZ(}R1|wgrF(cI_(j>z$z9rtP"
    "l_}0JDy^6y!K_QDkgV}26Rhd0uB=lfv8B+kl`v(fA(_sqfH7L7y&Qrnt|_ah)u}bG8LJMh$EoD3U?&o;qNwn!q9-IIn6W^o1D5k7f-cpuHzg7*o+)Ik%A?+^"
    "j-0BT8!6)_oP_`}>ZRSOTBxn5Gp(zrb|jJ=B%LOyR4EZ8xu^=QCnXOhXEcANR3M0}C!z4Ei4N(c+^l-8QyV3$3adIR?kPW}k1zr%B_u+vZletnqN%j1vZLXt"
    "2`ag(l_^=Rv@@Q!e=U-sR4NZ8V6A<r2q#vtwJ94TS0qs@xF3nCdYxFTxF<O@9jke#?I|Cr_NkjMZYxHh;k9Eg!K^|j2&V5U#i^~O!=>91WuHl`(W$Mk8Zn|T"
    "?5V@087l}V>zK!@s-4xPh^!^9GbJo5tte2R=rR<pD6B>_=A^NqE~KlbGo{d>ET2g<S0XJlnyPdt7&U0E4k=Hk(kLUNsV0ao#;jr|=pd)56(&2ZWUw`+Nh`*$"
    "rmVlL${${(*{MUMA}n4d7$!Wa+NyOVyCpO+G$@Fzm8^m!2_CYsRjg*H+cYa3|0o-#oUFE_E~{9o$f=pDW3pYUKPgY1a4jJ+6C4+;(xeQhMiy!)4W~6MZYnA$"
    "wx(mJASg++z_KN%XeB)_RH!+$3#`p6KP}5OT(KP@^{f&v#;B>RL#s3?6Qk0gMXbChbDt}yJS!9{p|4f1w4C0m;HiSDE+m|$cOBX$cO18{K`bAqKc=B26D$rQ"
    "WtcKANS$-3%q&NzA+4n-#H$UlhN<8&bgVg^2ehWA(I{q^;i@g9BA^~IP#&uqYOCZX`l;e1qpq8!O|Uz$b}39N*{BXEou-Ja#isYG;3(;;MXSK82`Kv{7lbA*"
    "2%(y*cpa9sHXJ>yoVMJlE-K3-W*^ZbZK!dq)SyDFn5j1(ZL8p_5-=^gKrAjQ<PvD6N}oWf4y-yY*(L%am!rldjwPKjd8}WmIw{*O3nAVtwI($t=q@fWTP^S$"
    "OeBviM=3!n45>vTIw`8CPagLq-lmWzvZL^&6e@f%*DTDSp{?VnG^OGw94D=$!l}Kco~S@F;36}d>o#bx%dD&}0jV4$(yolG87R-EX)$M|@Q&;*S*V;Ga4n50"
    "DW$WgnJ9Ot$EY?go+Z;K0+=WyaiMao3o^>A7cMR?Q6P*cFRT%(mLu*dEHIEJMJ2c;W2t;4B`F6o=8~7F)hY8N-6gN6bf`Y76DyUgqLRNIPbfR7`JjBMWvQen"
    "EHr(r9-(ijjx3KS$|zEy?k2^j5FDzep{usBIjp1=)v4gCoU4|wXq|PfIVd$PK_0I!&>+#PN~`xTLM~*fX|GfzG${%xfhpH3C#-g<5vxw7eW>@Gz$CJ%{w=tm"
    "{i_rx`m#iz<t4bR=`7={rYP&2D6KxQlBvV2D=A2>{Hn$>QYcd$5U1HE=BW4@)vR7JzN~aKmngv`r7vcykQgPb%&Oig2`HYmD5L@;53J!R>Y@{?IjA$Llr!Th"
    "TCC5k3@ZL2<{lOxKDKWu@v8r+0-<9gCMg)PwW+o<#UyViEvpAAj;Vqs6|~5vMkM*H^Pi?AJt>K+peT?f-LL|hX{_p=U@P^tV54QG;HfsF9IOkdB&|Uz(iOuf"
    "U#ajN7Ao)|7Akm}Nvpk?^dJfk=Byg52q>|zO0M#qQZOs6xu$j+GATi+iK(g~B&_)+38|Z+awfj0b*nzGHK)j^;H`lrDkF_3JRdkF5T|LexGWJYDXOfgI;$O`"
    "6D#qoZYaU3do5NZr=U?GfT+{9`zPeAk*S6$=CsqV5v%{CNvc<*G@uSHdXbW&3M_FatflU(8?d6J(59y=RHfvq0j%w*{iu?vWu<bXNu~EE5FV@|G^9fy<{JVq"
    "51!tW3l-6;60Df2NG%qvbSO`z{+=VKAgG9`8zz9Ob|pO`>8x_BF(|vWYp~2H+p8@f1f*rCB&>WaFsdLaRiz9g!=*eg6{PU1v?a+bgsH<MX(5XymawF?dNpUO"
    "sj<_jf2gsknV`O^<*Sse;i>(s&n4icVJ7S?KQOW^sjRf6u`RKvRI3Xq*s0H|ye2EAHl`1x9x3Um@2m5u(V8DOI;{StLNFAqb*dt$0yE(+?WtF);U2arbUKc%"
    "!>fg@+n(vGkgVLZ{U`^itf$YcGpPqE^)JpT9IAh?FRb_^Ev2riTB^Axaw&NwEGEn(Y^esVF)CY}Wu=6$2dug!SF6UX8>N)1RxCy;->ML+x~SHwlB|>+$f>)m"
    ">@%;a4<|CF+_8E)8a9F|gRDR&L#Hw*@TTLeAti1k<RnFzj;gaV?l6&*lb|Rq_o?kGz@GdZt0~Jc)Ubc6;jV-;WuaN7rXy3N-X$2QA*hZa^s3UT)vE|FgfmSy"
    "Td3Nlysg%ttE@dLPpI0VZ>VS@T$v9nm#kT>@iR@UEvS946QKaAj58x7=OqoR-YqaOOsw6pv#VVw@G1MN&?QKz`zN@psI1g3JE=V@m#76OcBN*cdoqWmHZlh&"
    "q$$;<jVkLMjI2hiXssHn{-=woVyYvjl%}Pu+^pWRL?_UzJ}I9wRF)1T6*CwqdaPEdPbj#gyqoE!@S;ke^EJh%L8#@M3@cx-te4!Z=By*F;;KNc|Eq&6Jt~={"
    "(5SttFe=%wLa!sN04TUHJtYOLg{+>Q2_*a^f-`5TleFs}4W#<44<;L}i=5}BqA2sIOO<Dt`y>CNi!ha?ekrD?nJsv%HLFsnz@>wsL90-tI3(IBa-%e?g{d!`"
    "6f1$Hs-!up1GEvWB%_$8R4}!v5+_b4vY1V(dog&cKdZMO@T(7`V<D<7IIT>p0wgq>V3-T29j;Fz04&<1`=W%a7^H5kO{_Yfn>6*KvaE8I2O&1CPAC+tS}9?o"
    "3n@LNQ>;~}q$shf6Dy%5k|+?Pr>v|hu&n5)x|gV{P_~Dpg{sUPEwrJn#3`Vma;AVNq^2~f_YN+xu_TD7f+%~e7^Swf78`D+$)|=fw32S9zNrDJ4zC$5GN!4j"
    "ORv!@6Qc>Onxn}qrKqT>trKgllOO^m9v>^R@+;b^1}BlLT&0pEsH!_DL7_Y+AgEHQDXozz)u|69k+D~(r=MFT0IT^aGpSXnW~n)*&>U)?hpI^>;3#q}t}v*f"
    "L?WrH5TUQ73n(fy5+Q3OuBx`A|0kp!NG(zxk(Ruz3!N4iwjwMf38_-6(J@J=%amoMU8*Oj#U{6_+^ke6Ybp>dlcKq<Y^#(gi>S*g(kRg=)*5`N+#{AKIh1`K"
    "W}rE%B&Z^)<|;5Up)HB5As#B4l&iv_eVPI)=A3#Xcc_u6A)SD&4KH!2IwkI^;3bfhzMz33RInzo9x8hxwx)e6_^J7)TAfxXS}4=6uB>1pwJ3xgejyjHt1WCW"
    "53PP0+9%Q`>8n*5L#e``{H6;diz($Y{-^}2tTPY^$|xQ!;;I3qg)Iyz|EUS9d^8s(nkZMXcqp7GsRjY8Dja<rr71KW2`MK8Dyf;Cs2?dM;U>N*4=TH?2CkK@"
    "6{%sYODW$dSS7}+b}@9LD5yV}UaUVQFR1dZQY65+s43p08z!Bt5+sBmISX8=8!2!l6Rd`-EUTNVd8sn2VYI&<FQ`PV!LX01_A2(P)u~RU{j5@|_N+IjNu|}S"
    "6{k#|)0myGS}=8}iKo`AnWi$K@1C=$0IUkNT`eiB+plM*%cVD;rlszyd#kyiIV#PlWubwnx~d#3POLdI&a8^0aWWjNrxk-KS0(MBh#vK*(57W6C#2Y@5VSWX"
    "E|mSSkEz0<Vla)Rc$a*v&@jR%4kU&u)+4^G);52v&7x&3?kU0~xS15JMkq6+_Mi={{i$XmUbKxVf3W->>nSuTI-y{Yo2fG;c`>V~Q<!wB38oaMNTxNg{U~>+"
    "swy2M(<&)3xFd6_Bs6X*UnB>sq@dC#f~={duB($5I5e81ud5d&X*3ix)+EH5K^;`A_AHH_>ZrCg9;wBq$S9Dfrm0{sm9liIMI@H9ovSl5LLUdJAuT_+cC>P("
    "q${JSzMU{AbF8+kn50A<8KDWOjVTQy?V-M*C@Ijb(W5D#k1iXm3#>3BH6#L@Ql8DO)2W>;;U1)=?60+|rzvwYcO?a-WG|d1_Na>;fUhI9m8&&1T&OarxG;CD"
    "(JEgLwIy67wyP(uAgM7a<|kCBVIxZ@$F(*gqp(^skfrG;>7<gTy&nT8LoGlkwJ9kiWGBoiQ>?o&MXMmRIh<3hEv$*NqO5<atg=?CgeGqz;U5vDXQv^j(5$>5"
    "E-yN(W*!hE@-PRrRkCa&6RPp3DxH=mm?cs#<EddOqNjhK`X~IUxv%-G>Zv9-I3``Rrzq+s%B{Gus<AkzdaP<CIV*}HOekY3AE}uqRw4DO+^j>YYN<=GQ!+fJ"
    "PNr?Al&`FyKdjB5PZYVS4XTo?$r!9H`=U#z{H}8)PbqjXZK%Mf6{v(F%^*mi`5hG>2c!|P*(UC+*)aRB4<&c37Z!gI$g4LqJ*&Yc3@PO!mLS5bls2cQ(4|eO"
    "ZzydgRiz=TVyo1w%rteWjV$h<JEt5evXcTX)1P&-gsP|*n5@03XsR$IvAJ|6fG9PpG#dn|tRbl<53O*ffi(}TBq1)J;H`<ZG^zutZL89(wWXXW1g#pZ0;-Cs"
    "6eUuioE{gpYcRnlWFarG`76<_Gbj<KB&;hcQl*I_pDx2HVx~HrFRY)V-lj6Jx~Sx-jj9T#L#eu`93>zyEGP`C)h}o%zNpZwT%ZcAR;-Dn6DCQtjiT-*%rD2M"
    "Nu&j_+Nxu$OfbBlqO3@(L9I-k4JdjrdntvdIWW<mL#=zMsi8|KK%y`#+oqqVW1?NDv?Ud*10<5GhpdyXR1tnA+adp|Xrr~OnlC3G;iMv%r=S_AV5OicU7*x2"
    "ZY4#ifU9n|94UPu3oyu@*(X(<ZJg031E`6h;HN>B{k8ocsGM9QL@#u&t1!VJg(*j<Sgd2H7ObJHyCW!}F{MzWu_$~e<|k061SU461t`d~j3E9bw5|`crmKde"
    ")2<aX*rz+K!KmS@9G)DIbg8wdQ>=_A^&hvSQ6pF|i>Pd<bFJwj#jJO#0IH%WH?2(~xGX@d<SFE>(xh~(1FYPvtfzXU(kJSydaIqN%_i0>YplU9N30I5V5y`f"
    "8meQcN2W0(F(q9k5~}B*=cO_v_M1#5)G|1%5ipxBVWY3AH>5)-s;UR7Wh{Ip3np2pNGRl>$0F!1BdBn*fT*Y))~wR8)Q!$5&MF2eQ7KWZ0W3x&4X5y|O{ih2"
    "gEI@PDX2uKAg17_1t-oP<(}vqNF`LOSts%`ttn@z3MP=K{-$g$6R;<%O(<?J*{Ja_<esakho$N))+*Sm+pjN~T_UrQj;!V(G@|yNSF5V6tfP3K9jDx_$*T3H"
    "^d~DNbg#K6=c-02wHtS=&?(g=NGgM}3zxj6b1*WR2r3e$p{(Dibg-!>u%LCN@v?s`y`)n#m6|B4N~JWdJFUy6rz(IcCa6^~ysCn!*QMzll_{qo-85dQ#2bby"
    "PbANvK`QbdgQ<nAFtvLrHJ$w`1Sj$(ekXJ-PM#(%JfyCwF(=WqeXJ6sWH{&~?x~=kc&u9`1gnuDKCDcv87aUhd#jD8->iT%8Y)C6E+}TK=qEp{Jf4X$Eu?BF"
    "4xizvldBD};3n`WUaG9LV5xYhb*0y**QFaURk8vpUo7l09VP{+Dyz7iqAG5nEUWAt_Nvh#sUiBXU@<)`?W*-BJug74Pp8Nt^C(!XoSd&FEGP3QRwq%UHL?t?"
    "u&e{O>Z|%9_%Um#ysG;m7AvD9wWc_;kg0{M?y#t=uc%0@jwDDW0UbOvc_wY74XiAk)hhp_E~X}_wlGnogQZ?3wV;n6@FXUqbvB(SEva6sm!bBgm?%@Gk*RC0"
    "%q4W6KBHE!ajZ}xJ+bJkDk`?Af~e0cF{%%&+9#tKnKpGO*{S;}7&ND^q^l1iM5-GlRH;m?9G{M^KPoY-<*BZnOqi~-vol7bLaPTVW2rc>#VD?-7O+&R2rO}|"
    "ezK*liYI5M0V=;HZmf~4=&5s@XeM2%-6<t9+%hXI$|7s12dxVzrlkI;m?vqe$)x(CR3>F8u&90<oG?SAzND}&PpUYj7$h95=NSngQYT-v(5$U8m?VQO3pC-U"
    "$f(w+XD8bwNF^_{kEqBiBdwtzY$RkS!LNv>Mkhk1*P+)QhpgDE9vn<8cCntSDytwTpD4qo(x)r2z!&wh@FD)GldSxvu&O&H=`l8})SO%?6sqy7eysi-1*rq5"
    "0<aYuMU=`WF(S*UYO;|g{2(ML!>MYjKq<;6pB*He9IFF{6sJ_K>8`D)J|QTylPW8!+n${nEG>Sqmnf>IGAz)rdZ?->5T<sZov1FR<0inEqp7_jsT8Lz_N~RV"
    "&!n3r7%@63+zP5HG$&dn+b5B&W~l429j2J5NukE6=%l=_BPx`vVxoAcnyZ{CFR7-go0?}F1*O%g&@GRt>8Uy$Xr>e;;~*fi@~E^Z60Di5$eFgR7p{0GkFr;("
    "`KdN3PAS|XsVOTH`!JuStSOGHGNS}2ODHQgK_{UvXQ_1}YN#=@aHgcF5HTsF9igbJ*eVFA2_Ql!F(`DG53FRJj;b>$^f05ekF!9X60K4r5U1iM`=$A)Dye{~"
    "E+#4?+@SEU$fU!XR;!z#qA4JtH>=E_>Z+PH9I=+H1F@<tcAU8+*BB<M5~O~lAE)9dI-ta=j43EHdNimsfU1J3vn&^^dnlx<W}<AV$D9JJYoM1dL9Cpnu&%AG"
    "S}I(z9;|7qW3Ztp`lw`~DKZ%}G$>`a$ftazh%cqCV=1PrPAXxnNT?k!fUNJKdY*PDBdc^IY_@c(M6f!rORD!C(iYRJ3>!wOEjYm^`>a;1;;2)s%&0xJ!6o&y"
    "%c>f!4xCLX!>fj=?W_T)+9AWKpChp-8LQkX&M0T3s5lI&^d^_6V6g15H?i`pCatI<A*E8Sqbb6&AShm}A{a8IHms7X8Zg(U#;WMA_^8~l&#8PGRjFwj>n^;d"
    "LM)%7aH$@m{g@%ElBlz+zN;dsCn?1#t||nqxG&MH#iM1Ubfjq+$)+(VS}BMp-=8KeL7wET(W%(00krh1d90A94JCoAf+iHG{2#{{M<|4)_a&_~qpD*pRx>!E"
    "&LwoKtEK&_@2BuDt*Tlam8kosIHXXlJ+9HJ!lkRL&#3vUoFJ7ZvY<1mbttkMS10Ku4VT@ifTe;l<fo4?OQ|xPfhdQmTdW|hW2T!W-lvWw9jVu=|EKb*Z>&?S"
    "95E@XqN(gBCnc#hATu4Q5~+<S@G8I(cB#=U4XnSZkEZn`z9lxY7&K6xubz6F<fAjRlC4y%XD4H-Zzl#E#Hq@svnWm|Hz;kOTq=klshA6_>a3Kg(X7+0+%o7b"
    "(Wii{#i?Ybma4`o|EKXBWvfcBj;Rc<Rj3-K39<W=rJ?<%JEf(fxTqK*^dmW}YcpG^-yWSZZmXxA+%OXl;HsS<Stfj`tgG*%X|2DjfUORuKphRMQmg`~YqFoL"
    "oUK`_r=2z?@F<j^;WWY|jj1dolB~<8rl}q+a3zbeLlPA#jTk#7=qG!p%B)qWO{Vy$-6)!;3$4T?(yBnC#xQ9ls;M-hCNM0lW~Fna(kO1JS0RV0ZzJn1aG2z*"
    "v!+(6M61ItTQMOh=qO>ZJt|$PS*yUTf2;N`KP|f_%(B-kLMi5~mYm!q&?Wz@VW$?XdLnYCBq&uK7cE~f0;-gyrZ9dg5UYczyd<G1A*{+6<s5M^H4I81G&R_$"
    "<{nL@Cnm5axh}k*F{tezE;PwBKBN{b0-6(}ovRrq7O5kq8LS(UMWjP6EhZ1DVXKg;->3AUwXKn=P%_r5_a(<D6DVP=k*j>Ggf_Atswq{WYn{s}B`Mo4*dhq5"
    "u&j_I{j2G)Wf}h;Eh!`?_o=Om^P@*4BPp+?n5!Blgty(Pkqo%3a4Na1l`vbZo}wnK=B=Nmf2fGBFRCsmNU5BsVy1aCO)xbTzpG5Q6DD%5?I=wsovoH2Ql~kr"
    "=P>Iq;jGH64y4&4$0#PSv#J!RW32NVX{<1+^Qqx7WURs+JTkzk&#Mz2ma1H-vaDLA;-c0pgQx4L>$2~hn<j&@6{%k%E~po(O&q|fpQR+Xr>TA+7$H2V)2sn3"
    "{v^|<!XYE8zpPlSF{cKtw5(L5S*r^t{-Xz=nJqo32q#1)9IJP&HYUNWL^jf_kgE75d>qTH+MyCIAFV#HW2~>L-mD(6Oq)ZfAFVc|d!MT*KCK{~TcjVDysY1&"
    "g*KC{*sMqlfisM*GoyN|imWy%RI4|wJ*pHa!X#TIcB?v}ETm~B_$lTkSEdCq$E$oWAFLFt7Aq&InYLT3Xfw{E4Irf;2dY+_#whHp(J0-h93(C*uBleBowNwH"
    "m88xlF|m@Y9w)XZYOJy$n59Ok=coXzaICPUX0$)1tSUdSoTT-idZ}5RT&#a5k+5nqP@n;>z@NY;F)>u8Hy*E|9;_Ur1SfbirK|-dMI)@D!KfZ3S1{?QWGgx("
    "Z>ftLho&{GB%>UpRI@WAWg?@WP$q4wAf{2ItEgowucUIN37oeuvZ|%3rZE2<)ul45mmvNWDj*1{1+7)7%djx4n<;ax>9SWd0WfB(;Hkf>POLzxBpy?#)}TKi"
    "@Qq0&+o)BvZ8O&(^{etLf~fqpji-+#93q1`5U}?vy0`r?7AhMh|DEb3yra~oK&)$tqo*w>Tb_)byrn8Hc`08Yqp1_Dw<+(Y*r_L(V5U2<IiplEd8i4hZnWa8"
    "6sirWN~kv{X|{MM>ZkIMogn)%kELX^uPINg)G^Ah4k^nf3#)~gxtqc|2`53Tf~0Y$0<G?&Znq_=eyvulT`6r4rL5Gd3#3(~b~5oOh^wX~6&3WU;i$$Wh$rx{"
    "t*qUuXQAjR4XV7QZ?diyWFM`ptg5D}<1Dcy1Si+3pfXV@$0-!8kS_Q$T`N|Qnkk5_X&eI*yPvbE@1fhNbgZu{swT6srl29JVx?Cw9II0<$E+x;KB{6d8Z=g<"
    "Vz8GQUzt4|dz*fk?kAV5(X2V8S*+Ef?WDV`NH2{nZXmrRwWcvBSe!=`dYSwvi>t{XHlH^qt|`8n!Z7No%PH9_h9_mE4Is5Bw<Rg2D=b1a-6ZrXoTWw`oiaD9"
    ";HbqPrX)iqEg*?80jLY7=_He@Rir~9qo~~}BQ3h8O{@1N#iq-hd8;w2|EgRh!J-YTb0h$%jweH}?V<dxe<3d?CoLE(vY@^qQ>?VAi7RHMMXcr`C?=OEeV%qE"
    "L^S@X0j&}!fvVv-!zMc#bSMF-P^`hLO{|qGQl_k{W1~^31gw26zp2coohVtY*Qq+L>?P8i4z1BMfU?D^&8~<pf2?sB`>S!BW~0ohH75fQZkpaEHLcUBGODd9"
    "DXb@_yE951b)c;z)Fnu%1}4y}*Qcf+A*wR0B_NEXBPmTD!mH&e^d`2W38wg{VJ`YH0<1eN)~f`c|0;N`2`8JQ=ctw@l_(E0z^M-^nkZSOYAU*_B&xQk%Q4ES"
    ";;Uz@3#~P+BctV}W;aZ!cr3IWMI^<naHH)QxT%yZ6sIJqM5r#Cb13?%Nw%t}(kKs|X`xuDf2gx1l_jODs-PCBnX3Y<iJW+}pr>u97OUs1o30zH38NM=o~wbL"
    "{3lSV{-l&Mq_Ksl609t*+ol*IMX9Ew{wAQbE3qjj8nBwM6(&io8LUvHZYb=l(IuX%#-I$T1g+~VJTPrFXsUNA$ugX*{2#}sWFXfl8m5e}o2n-%N~?sS39OQ&"
    "93Z(RtCbwAORwgj!L0Ej(KX7d*Qn7VV;nRkAURa8juN@2w5-1so2U!45~@0@im90-nyP^*=dvEG^`3O7WhdRNVk&4S`>KX1@--l*2PR0Qx*|iYFeW6i{2?>8"
    "Y@Rk0d8_}fwj~3qbFBxT*rC!SxFA)Wu_j2QjjJJ~>oS}nHY)9_0WANX+p2!4->Rx4YoXeyW2~;N1*S-*b0Zy~YO8iCyQy?3SSN<AJgToTZ7DUXY^ATU`6dD>"
    "UM%0N(4)_p(5bYn3z`8bs;4fky&pQJg{=9jx-t(Zx+X}h5uHY?0VqbQYZ>dRCLFY+Hz+(THXxm?zOpQ>U88xdV=4cq8LamuG^XGngdncAd#r`90jw#jv#^`5"
    "4Jbz>$|Aq0@uD}Zo2KEb;-C4PpQW@Uy09xIASfcSsUQ=nXskr6R3=fO7A?W304cvET&iKA=Brk%prC51TOpvVho~DdC9F;-C$y8Lv#dBE6RkU;hNreCfvIV#"
    "^)zg&ZmO0f+bz7HB(TXP9H2R(WUCb+)1k|*2PMv`D<v%;04N%=<Sy;0RV6I10w?aVK_$whIVKgg3oPKBdoi`FfT(t+)hLpsC?gQCn<;dqgeHb3P^#LnUNNqr"
    "KdF?a$}E8;&LycIDXj#o+^C+WL9Jb%1gIh;ZkrIH-6%|u=PBH!NwNm15T_mwNvcYsbS0Rv=qX?&r!vT;o+s%j>6*JAJE@<uxva4##H-OAmZj()II8ESPOH7H"
    "{h`pP6{Fy({i_zITQwvXAEs)nMj%NjUaV0tejkUgb*$weRVQDuL#uHkn=F&4e=6szt0;pgY%I~JsH`0ue59<Y<EUAc$1%4qp)nt&bgS7YFDslKk}JqA?WcB}"
    "qLXB-T&guR5EY6gNS^pDu`89WS*Q#kFe!vK2eJ96!ZLC);wez96(9nrG9w=!S*oF;45VBn=nVBO#J4!BYok-9CoIjWcPAyRku04nU8y;+9~N({$fqbFqA^IM"
    "t*Ga*qM;<LlrYVxSR6c`;j1PtZX>g>{hzEP2QxOM7@NPV+bf`>6(}RCu^(BcV<uOkZYh%~KQfc4G%vd{8K8)xr>T=5Sf$~q;VUmA*ejEw^BobN3a5)Qw<(yh"
    "&ZuOfg{;;oY^)io5;85Sq^R8}?V`@Cd8fgiF`WLKtuun6Yp9^4Dxtcs$S<TNW1UW^Or6T4ASW_3J*eWSfvSC}MI^1L8m|SZpC#F{t*Y}ZIjN+h;gk`v;IK`s"
    "UNJQ>Rwt9Hwj_EfwWxZoiK@M-*{OV-Tqc*QJugo-{i&fRCaYDe?;mHZkEn7ai>e$f(JY5AORVs#C9JQjG^Ww4e4Zd2UA3bm0;o=`n=}@<+^psx9i*PC#xz4J"
    "bEicV#F%R*1{~b1^{TzABdI*B!>ie+7%&7VSduZWl_`iM!6D_VEh^F?AvCzF4WWvtAt|z-Cn`5FNTk~>Zz6!HE}J<mVks9L!7f{z_N0oadZkpVl8clnqN~`Q"
    "EGp_J=Bli#crZaQ1+Bv=5vgpf6)4=R&a5dgIVd}*gCxtWimiFH!yyJJxFi{@nV__$@})c~_bS0P5V6>&gfbN^Y$1FkXePd?=qb0UbEYn;Q7Shj>a69pR-kXR"
    "rXdQDcCY`aYNctRR;(f=D5z4bSElZ&yQ{^ggtn}$O`fN)_9sCo6CbuG`>Um@FRU!Lf~4;<a2_KnIJ&i~Rwrbr8Jq*Fek3n6OQV&d5h{GFI3zKuwWyP*Whf}H"
    "lAv{`>Z2v6FQwg~Mk5`eJt$YC`zdrNkgN`<u%N6ok0?wkoGU)G&?85oMzc03Y9z@fRjkx0f2{ANbE#0P`m(F5y&{|?A+A}s&!e26u^K_D1tR63wyapL2Ba6Q"
    "mneE9xvY@0I<CPUb&i50FQ`5vz^J&WA+(b%fFZOb7p=9RcdYlU=b<_*E-6W)O{T1-PpPJ&hoKTLwXn}GxvM%VyR#Ol4XBl=Q6HJAf2b^|nHj??h7${{F0C!F"
    "RV5TJrzl>ToU6m0T%DAup{SU&A}5@wSt2zdA~ctz0IH5CxvKpqo23UW>n9PN^R0xNfuM7%tRJqb=B9<K+@wR2v7a=pF02PAP#)2xa~STaaIM6o4<mjsgskN("
    "At~l4Jf=IWaw&!>DlSK=J{{_+v>;t9PO6V2Rj7=qVzbmFMkXjGX|hT(z##!88k@zWx2yxKzN>O83MBg+OCjEutDwoPA*?hb%bgXo`xVii0<Cr@+^v8xc(jqK"
    ">K`YtZ6BH-qN~0m5T{HhS12v5&?pwG3n(G45HhDDrmS152B_Stge7AiH<acq(yCpisT(S@NhKSrHnniC%%~}>VyDQWIkDiSl_xNg_OJ{rYo?j5>#G(lBD5Q<"
    "uBz`PC#qg4xG6NU0VL+BWF7)2lc;SXC9v>|8Y`NqKP-}~z9mns78_Wo0JKRb$fSF!!Y2_Vf2b0%YoaeErYK6P&7nxH0IR#J0<gQMz9Z(Dt(?D>{U9JG6|6g~"
    "%`)GtJ|LDKS*Q!NA+B7kO(}>azA8PbBPH;$ydZn4peF#V#jL2UVk=IpL#uZ*RjS&mwx4P#`Knkl1FelJOR!@oVyogPuPHYp3aC9MNvxtM^(KFzVHe4$Su8;+"
    "1*}#di>Z;R>6y6<wxso_GARb6Xr1pZud1#dP^xIFBPu|oRi^|gq^E?eL8$wwVl1sJpDBhfo2mP$+$c|+FDEsvtS1I2`>AFw$tc~SOsmEzDy)L6Sg#JJy0A1W"
    "IwifRC@IFDnHwXk#v~l3_a#*&fgWm{<QM^_m?*O{Y8s%V1S8Nda*@KIV={iNkErD&m8?7{GpzKfJ0dPA10hKzC8G?j2{Egz9I<PvjiJOSx*z<cFsTS2gQ=4#"
    "My$H4_$jHjH!WnQ)2utN3Z-ta8>|7W*eYf;AuCR*%B&kE2dx&TJD({ecC19HX)2&4>8zNg^qZ8mIIeiJrmS16y(wFq$|e-7VWf8`94G~^StuZ>DyR#p8n~;M"
    "qNnew-6eFWFDD(PoDsgKfwZSB%BT)F0jRkp<hc>4MHm?w{iataIjdtaha#+?IjK*pzpAmK_bSdP8nE~*;;eruUMiES#Hm0gs<g$bPpihKTdR<&@T>o(GbCXy"
    "(x%g@VJP9MS*ckm&9IFsBPj7CbgZMJVx(xG6swRSBe5f^11OT7K`?!`im(x>imW6lFDQ$wgQzw&>!vxTdaNcV94o=B#j4jRRVPC(SEP5b2dqM@-mN*Z=rSQ5"
    ";H~wqVyb#6HK{=)V<n9n!YHGxWT-o)(5y_dZ?26r51~RHKQVC;+bC12o-7L|Ybnkr`Y2tfV;~zSVKtbon<KI@s;dO1JR?!7YM<OE+%YjUC@5|=B%z$ArZ`?8"
    "P^)tuk*YhSove8_R468*v#4LFZW-Pv!7_9xCbiP4#vJx3!l+9nS*(?*Cos1q5TP=vHm%epJ|(@WSFC)g&8np+TB+!=F{;TXEwQ1ho)H?XH=s}}ZKYBs6e#zk"
    "tSr`|&8z38Hzrvx9kGWdx~yTFQL303-=9aYEvzbu$EUodm#H8%cQ3=N)~M;P9VF%+gB^_=`=ih*1FB~#zcBbQ!6Sbs;vcpwjjL9!eX3!tfS{}?;3YYtEja8j"
    "44_}Bh$I^+S}4RSg_7Z{Mk#(O)g3LlKq_e=2rRgz>m^UHVW;sP!?Aj&`JV=tQ#O4nwWWQk*Cmjv0i&_3V<~Z{|ElyS9wn%;0;wCO{Gs2d4W*~4IJ6a}1~8+o"
    "pd5*&->5pP9<8G&Aux5RBdZmv9v73KsGCGCaUs$z+oD{n*C{@+fvK@4!>T(XE~~t%bQ-X!nkjRu+^avBTc&s^f2c_($SagE->he<RIJk|L9AOOtDw}lbS0&%"
    "#1<B*S1AFp=(UchvaBdHF(gJPPbJ!=d?<}F2r6Z$)UI2uG$^B}2doPos;prmuBcilGOW8OB&hBwf2u36r>HEcZmia<n<-eNo2Uk<RH<R8s~{96I;XrRqcEMV"
    "YbcU338t^A)~O|=7^f5>FeSgLDka=9TdC+J*07PR)}m#tHK@v~1g+k)p{)<Bs+_GVEvoOPqpks|5UR_gj;kXiL@A>oFRJvU6fwr6tSU6DOD2(}0<4#<?5Bk="
    "(V(6Uf~j+@#jH=M53J6m)hJb<&MTm)D57vBi>czM6}FY95hRnVz%KT+3Mfz<k*g)5ovMGP$SOrB2PqAwE+<o?fvI3HVkm#Dg{V!j7N{L5&aCs5&!zY*I;oVa"
    "j;@n12^6-g`lG2FcPS1fg%mp{4TIvWV;~Wr%`&(&*&tD#o3z8GkSOq^MyL%cJ|Rmj#wlO4$*k$81vGK3L9Fp97p#t}D6Z2Wouxk^OEESsqpU|ViypHgaj6rm"
    "d>*bH-lz(#!Ks?Cmyv-d*r&;>*dt?`{xX>)_A1OHEghyQ4JBtL-l1fmi8U0c1u3i|G$jrwvMHY}U8*`U@FRvI45zQRTBp$zwVr~gIjL+F6Q$3Ub0k`-izwYE"
    "Pc*ow049m5&@|dHA+#YDxFP(jilvXCVJR7>`l@auW2gYEWEoGfUNSwcn5)<{86|qME0eIRf2&eAy|O{7FEV&AbS1*7V<~MZ+#6OKE2LemJE=dZ!>cW=vZf8H"
    "B%vdqMy=wfU8ruU>lrC0ji~^w*{NPJKqxV+z^^Q+&KKsewyLG3el6`N9<7Ba^PI$_GASc3o}dURl%~%uVyX$N=P1Lg*`_fz+@n$+J*vp63@AjanX&aHJRw)C"
    "m!R4xN1QFGiL9lnyDd~ARH!Z{eIfB8EvU~hJE`z8!lvCLh$(5bW0|k4Shc7f%_yHJo20p^5G9<Y8K@Jeq%i%ZHl=x~8!z)L2c$QqY#<9M`KgeoMW=bM@F)?e"
    "sHx(iJ*$B=`?qB#*eK99fvoZ+kSC2LHmLcq&#!~0i?JvvEUjOvN*mLq<tfrB6s*Ld+No-$@*Wtp!>I|dag}B&u`>0k)~Splj44f_kttuO1Fa1&MXVkuU$kwe"
    "LnTA0v8<aXZWO7aEhRrF#50<;YNUxUUaLH<^D?}xxTqeV8mk7aZ>Co+JFM;~FrqXjIVm@&E;2W(pD|1&^Q4%fA*p+&U93f|ST7EzMyKzm-mEtp*`+@&h9(^~"
    "9jWQ2EUc9;SRFO0khD-Mogq4+_p03{cO)aGva6XJ=r3KZ*{dw9M=!^r`!Un2OCty%DJ5E{5-B3J38;;%5hur_9-|SX?5w}5;3odFd9BZ*t09r43$r=20yKlF"
    "bFi4Eb*jT9{;Wx=8>|Q_*eO1&KPcxU93?#~brd`<8YSc?mnYgFSeJVum#9jn&!}#!h$hi2v8vUmY^MbwZ73fovZ>*zKrl|7J*(%NMW|CO|0CC?swEO8$fy6V"
    "rKr2Ba;u*h9w-hmimQ#OZmI9A1Sc{dma&?dJuY0WlpF}EZLCe5PaXoR4>R%}DH(z(f34uEDy;darYR3CtE7P_a;Hx$izrGbNh%{L#UYp};i<=^4kXhmn4Iye"
    "cC<08gd={b#iTDWK{Dzk4<+L!wX1Bbx*}UGp(A{$nWRxCzN-8s2BbEm4y{zOqN^INuB+Ojo~3XUo2GiLBd&0q39B?D@hHX}6RLx#l_-U*0UH~rmaEjL4m64`"
    "KAJeBe<H@JcqaZL{wQxCIjml+(5urZ&#QW>C#vnQOeTe_?yP8>{jHU%T&&6{AuEoeLmr1HWt%=J60kKYHl>lQucZ2@Q7JXBl@rXEkD`$&>7kG#4j!o;0I)|S"
    "@g`xYq9?7XB&=W@?le-XZX_-#Eu{ygav&Ejr>Wep#wmUx`y#S1MyGzMKBgZc#Uh)jY$#+Xsh5H%K_*BktQZcgJ}3aFQ7*W#S1A&l?5VpbN+;4Ng{9S`gdX#$"
    "w4i<+r5n+-I;`@nULrEC*QIB$_^bt~`>L@tnlEdqDz#81UaBIgYnvh}OQ)zH<SBKme<~m#Q>^JC<uHIL8!A~Lk}P?sQ><{Pn5ns_V5*s<4;eWvHYC}oAhK;9"
    "A}ArTVIW+gsigg@KC9BKxU0Lcdm(--K&tC0$g^jy%B(yna;XZY<Ee-#L7ZJE6f1zIAE-L5elT?^NHjneBqUZQ#Sbf%kfNBZ2{XQ>m!-=f-l*fMZy~xiN+nAk"
    "cqmRNb*G=STquvIu`xa;q#pt!IISqG)+Y0$C8ANGH?G?uqpSs`9W>Ch$S+B#z^9Waf}w<{O|7)7&mGC4)~qZcP#l=Fe3hZB5vjhdaI6rr7p1`*Sga{EBQ1-m"
    "_po>+f~!3wgQz_${3l(kx+B!3d!}xvjHbRF?<L42(I-C`#xT6AMj<{X{3gn%v!snK6r6RfGbaHobR@s1;Hkkc9jHkv4y~B1T@Q^U)1@u5=BP?CkCHniWU@o7"
    "w;V<&II7^O)26921}TuN0j_?fZK_(W;V@mRg)rQ)gRYFJe=4P^NF79{2Bsh?kB{c5DXi3})T+NKVJ8bUQ7UvSq$&8H&8n9Ye<~cE6)5y3t(w)U0Vq?XWg%Op"
    "xGnObq^yA{SuPZ$!!b{+QY0{}wX096ekl?%cOprtSEW5E(yS0L9ip}<ASvl6c_*PK0w{E#%L5)WoH3m!X|#@=8?2_LNhsQ>(W|1X<EcC-WvH&D!Xx^tAFXsL"
    "%c?=A!z}BlfgB|#1EQg-sjO+MN2~xS6e@wLy)|Ezf+;I9hp0p)2P+7f>8F?`o~}=@LapGUIH{_nys^kCu&S1=rY6&<tE`+Z4I*1CP^^-r(x_V>U8h{Ea4~eP"
    "1uOz4GNEXv`6#8O94N%90w_PKtEwoeQz?`hqNhnP1gl#qXC7~`Y^y`9%QONeznB>)(IhRY6R85MEv0&>=CrOT?W!CoU#%uB>n#SIcp=XzH?89%8Y2+_j+UIB"
    "J0$a=UY-xD5+cu`%AQCsh$<g4?4xk0ZKy~v1+dbgP&0_Iovh6XejyB|M6A0eBC1>+rmD=S-mBZJR~$ty&M3*N<0(|3yQy<3{-Cj>U!h;A(kzNDx}W`@ow4K~"
    "p{QiF-5w&U*DH#iAglYVPO76Wb|jdt@T2Ig9jtVz+bDi0^C!BgAgiybHLMh?z#sgo(yH1Zt*L;g9VBk6M;_X%E-2xwFrrqT7ar23{HN=sk(U{uf)!M-x~!rw"
    "IH@qH7NT3NG@V1GPq7`WJ|>^5Y^fHV&>$10v8(5#gfv{EPNk2hXRpe(4YTv3{3q<HPL(hzS&{FkHmk;}3@QjH`X}TnsW2O<pQPWgR4Kt3udEm(C9cjb(=f7~"
    "kgh~2E};@B6(w{jOQ+nfiKud|3!iMPwI+U{#H}DD7p5Dmg)cO!4y&!KmnfU6jHKtMzZ})19IMzH>MgRZ*QEL_;H%24=&Cs>kR+R|P^L>THLPl}CafPNezC!("
    "`lxuRtF67PGpWz4oTYFjFssU{f1{|Vq@`J{u_Usn&aKWOE1$$CjvG6ze=?<{(k#NO0iA-Q{HLiFi>#$6#U|LHohdA<D5zc~yfd1obf{^e_^dA~pdAvSn~r{^"
    "=&u(kD5YK~J+GE3#w7BkX{=`;rz1uv#+>0HMy#2rC7?kfEGbDX0<!w3%po_e&>gWUFe*-|kfcnm9<L{;N~r@X6{^-KD<g~~x2fZ<NFfy=#3;EZ!>NQA3bJFY"
    "CZ$843=~(U+p6Fpa3`Ls)T|<{R;pO7Dk#UNP%2rhJ)_JiPN<3|a4L5tTB;YP{3iRXyB*%DSSUjzIU&cd60HIxpeD;H`=^B}x+uD+2&j@Nj3mjcqpOUi6(m<3"
    "@+g)kcAYJ)$|#ViyRK!PoFuoPUL4UGQY93x_oV|YEu1c_0vrsiU?*T9x+i_4-W>NFE3K*{nIgz2f2nb)#Vhk5&8!qD@*n@LAe*qGLn>vgo}>S%C#$M2t|$wX"
    "uO=HL>m*jM!z&0WfUFWVnI`8em8%{mW33J_jW95f?Je1`u%qKA?5g6Zl`4g*EhaoDKcy@pS)f0)o-tQ1&7sn$-7IpdekwJnwWoI{f+z!-11G|(Whm|?y|VeN"
    "S**#k<f*N!dKKED2&|tWkg`KBGbZb_g{Co(Vzn`_p{C#@>!m`ixF)MI@|XUY$SBFF-JYZ;QM2?RGBaW%GOS*vX&t(#$r{(CDl`(QA1rSvzpF>A+ojAb8J<|G"
    "a;bYJSE%T;Ntc=>MKbt~3LRpo3#-+uQ>wSD4kVEx_%IBW_N$g0YcpOhHL>Nal%8QF%%^y#FQzN4b0PJpqnw+p8J}nyv7F>352=@@%%Q-iRUQwmH?N?nd@H*q"
    "L7&2*Xs7C_AFS3U$0ZP}#G@D`lBlSqDWK=CRxH#kyR7Ib9V@L95T-e&6Rm?L)~K?u_^1A&IUYwSc`NoL<S9h4bg3w+DW-a;wj#+WD=gQgI;qVbYbuu?0j*cA"
    "-6q|irKWDGA*lYahZr!d#THbgZ6!e{u&Ms39w#rPi>DJS+$cE{l_^c33N8X6E}tPM7OdQ->=<E++^MmoUn;;Q;3*=c0jvrrMJ08rJ*i`uMx@=WjHHPq?Hvs&"
    "S}QY{IjSQlMV)6TtgKz8M6B4Qq^$v|X`}<E5TlG94Xh8XRw#2Y<D^6;7byuVw5nS$pQ>S|o~qfWII_Z>h%t9BKBNMrSSO377pny(Ijnvt#3oBAe<pq>Zy%<p"
    "Z6;x<p{@BLQ>u5Xh^m3AN+}(z>Zvg-kR2o{`>qnKjI77BDJ9t|Br(Y+xT)H#yD)zrBq{nbA}LI(O0GAnEGbN?kF4dX;EpY>-II)@Od@BTJ*|7H<F5WGX)OY$"
    "j-|IJ2Pk~3z@@8{zb_c5@Te-N+of=(l_v=<Af@msXC$yACad)^X&r<oZLV_^RVLLY1t{<&5TRD7l&EB&GpVhq`W3q<qzJLJp|Zy!p{lkfpDV_vf*ZjyNf-sI"
    "d8GO!!zB_a5G;%+Dk*}e0~v5LM+c>;|EaMqN-$idh_vn>;;cBSk);?dBdPc+-Kq(!LZWu3cdF{Hzc2SSQ6|G2O0AEoS0q^;fTe+_#ie{E>nek+<*S(<AE`&H"
    "P#^cP6e30*0xW{8x2sqw9IkOKa;ms3aje6YVK9oX6`fcp-zf8}a;zS)BPAQC{i$~;OQ{Vfx-3s5dZ7R>WUHQ`GAb6OTq>$5{5GAQ2CM9+hav?i;;beyIH@Ev"
    "zNs}Lo+8t->7ER!3N?PCdnnnTt|ogYVv|0o5}auj&MUPj5UTkp`KM~LDX8$HJS9gd%&qvW)1qrIji;8T*Qh=sVX6_bdoC8GmZr<HK_$T<BB%HuvZN@iPAah("
    "8Zi>Ah^)q(Y$(DFd7}=f<ETHYVV$oh@vJei@idDm=qa|T(WWt}f~)<j$f$v;0w#j4VH&5dk){HlJg>4TI;p%a7OG>U)hLvt%BaGnB`*1}OReOzE3GFEPBFZ&"
    "d!H1YLyj@4U#VNRxu%>bL8^Hwd>?fv&!pKVM6sH#Wuzshx)ZV}zN%HH8aBZx6e%Jg8yjn>t0;0OUMLK-lci{@bg8hSKqLexPO%6k>L(njG?arVmZ8`vB`EG4"
    "kT5nTW~Yaqf~TFP05Ja;e;U82>YyT|+oLP7<*Y&}Q>KI@fTL6`m8kHdW+<$#WrYo>Q>EssDXjCYRxu7M04$uW->e2CPa`IxqpC_EZ>wA(A1Yj@QK3vE7%C;H"
    "p`Cv!BQB_=)2u<N2B@PV-zlH2G9N}5ZYp>n@v8%;!6X<h8L0HDovQF2R;nDR&@Fzhf~*27JSG_@qA)|POex8xTdL?GWuXTs_N(x#4y-OEHmO6P(4^d|43DU="
    "u%RoS-X-Fl!zUmq5G{Zy5U0|p93bZ;6Dg9KL8P-HA}J%K|C{X;d#p;RQ>??BN-Dgp-l=G;!6^ry)2ZjI;}9OH*(qF^^D4!ymLt@kiKgs>;i&j1ZKsB+P$!P5"
    "U8$X?qO9JjKr?`(QLL{t0jL)zbEYjQtgtLB{4FJ{|Ddv?^CqI9AFV%`)T_iRN+sB=;VI&(oFt<%ku1P6j;MDdP^S2)Unk3>fg*{k`m0N=@2IpZ9F4H4qOrNI"
    "R39%at*LgWXe$P-Xrw%--Y%RhPN_7hdZ-SpOf$owDI5==Xs0Tm)~LiNf~jF7(59ZI%Bysw{IJI)JE|oj)gU{ndK~H`@14#lPc$#6B%@R*1gYbrzo1L3bEv7Z"
    "2oWG9!4>KyX{RrweJ}PY&8xqxof#~vbE>r{$euhZ>NTPsVX1<vHmrNFu_z&+Kqp?O*sR8*1S6m(KC3jWcPJt#Oq?w+SgSay8>}!b%cLtT+9)-c(y0tK3$rgP"
    "Iyj#!Iiy0VZzOFf8!8p7Hl3-dC@S-z@2PUF)2w_O-lpg!bte6&oT5S_Q>dt_t|G!JOQd=$#;ifBd9~mwm!>7QKc&HxrKx@>-KmBqU#w)R7M44-EhxLJbGGmr"
    "8mdOBAgnGZ7%71?04F}I!l}b2Po#^g1+Y9PxvEd0P?sR3<S4wXF{G*?sxMQj9jK(MC8Dk<G_2UDZzRApM<op^uBcnIVktbV2Q!PSdZ-wws-P|@j;NBWVV|%a"
    "5jW2z5vrM{OR4_1QL@S@eJaiw3YZ$K;jC(^D5yHB->f7mLK&2#W33adJE*v;QLNG|W~mJ+&ari@ovhWTf-p~$sH|ZkJtL~7?yAozfUEE&Rjom-`56MR2q?+0"
    "@u>e9MyG%z-Jl31*`gmH?Iu7dSS!)3GAe$OxG>SE1gk8v2chF7>Z{zS2Bcjhg{%iLXsh@u$d8FA!?#?o@1zK<f2?sPqNXIV-=yuP1}X-ul_`cPK%Ji^;Up!h"
    "{;aR8z?Cf_D=H!*Vyw)nBCWC{?Wx?X*cHVr=%WEId?>xAt}DDQ5GXsU1Fr2I6CuN^&!}Z41+CMn)+pX4VzNXcX(T<V1TQ1AZ7x%s%_wNCCoJlW7@1owX{oZQ"
    "u&M^A0;~6<#jJBEyR7av5~oe8IH;qm0kNhv*sf?O<Srqpn5j^#9<3ps5GPfwN~%<zwV6^L=&X&K+poAO*{q?Zlck5H1}3p5hpJ?uU7@w8{vh+N<|jBEnJ{6S"
    "T_k%mB%)8Ki7F&1o}~_=>oMG_X{9PH#w7kKJE&-&udHXRcdDr$RVjlsKb{$^5}-+};3;t>)HKbjGBNF{Y?-7W6{NJKdL$kxa;YDt(j`b2Q6x+y*Cog<5v$!X"
    "S*%f{5Ge;W=B$(_9W%3<lBG8#yq%Pw(Itwj9ju|K1uPLLg{l9mHm0O7QZZ&Jou_)653ErkgR254Qz=}if2iA)*c{$5Y#s<GMJYupkf<!KWvjBPjHvrC-m~2("
    "s51jB%B0Y&ETh3J!lwzaRjY%k5Gik*5hGSD&ntH>Kpa7+aWEbvb*03tbE-`h@vNJue;hzBEGUR5#wRhQfh2Gt7N(G;#H@m*z9yBdA}pAsc%`+jY$%JQudSFV"
    "44(e0S1X^Xa3L}?B`NVH>X}BP7bR^ZlbwJb7Ba#ou%%R*)f||lXqsrOr?JwYTB_?R-6b2TBdlT}`62TlS`}s{$EyuB>#Wi!b1}`T$fs12QlpxzPOWyVRH<>S"
    "iZV?o5UV$=S1y_(v8ZYtzO2V3VVuXKhAMzG#i*w!87P;cl_>2kDVh<aA*Rl>`6?qBZmMaaE2ti={4$K7%Cq({gR8)(YOMUI?yGgHC94AwswpZW-Xn@J(X56r"
    "lb|%IBQ{8)8l{q{7#j1Y%c$_I3Ms)i9VP>uG&TaK)vPNtK&1?n&Mefbwk58mgQyuLe<z%-fg|i6N-Zv^7agjca;X5V(;qRhy{Mw3b)ah^%B!j=Z#RgY$txwW"
    "C8yJ?P@_Mpji?>0I4w&Z4y-Vx`J^1HSSnetva6>x-V=JI*Q>RwsHI{eWHPj#&mLV8<0ZQ*=Liq1{Gu+Z^EX$loDu1&A)^_x1vUK}Vx~T<T&?9N6eL8np_m=0"
    "<fbRANURkylCj6BA*vayWhmY(1gD3nf-vN;X)Oby1TZBsNh{Q+2qS$W{-~?379_x`ima9@{;bj|3oU`DwWwUIWiXPVSEfOfVkLzsJ(iEIO((#b=p+fI&NN=E"
    "T&6o78l2s%3n~F5PO5aQST1s~1gy`jKPnljsILyLC#$C<>8hcg?5uk%${$4_tgHtq7oD7@th6woxSy6MUaU~1N2t1{2`Ri06)n)HrlcJoTc7x=#hr>LRGz0M"
    "jwyW+53E79Ju1Gc_%zxo;VF@<#UD~6Ijr<3@~g`kTr^`Rh^3gFc&GfJYA>CtO&)fsoUQPz-Kx>8b)Nw#9U}4~T&#1k6R902D;}S+6da?f{i_J6#;Wl#NwI_|"
    "qN@WX1}7J&G9=xsHmUWeUa5DhdML;!JgAc!z%qR-2dhe^yqJ5df+F*(I3~WQNUV~tbRDgm%qgd-_O4^Bd8kjaxuim<q$xA2%N{tb4zn*UL7@Ag!KLjWrL@Yd"
    "$|x+Ld8Em#P$On8D6RM>5T=frT$vuF2sGj;dZq}m$*o-;ZK<^+IiYc=J~Wslo+&M&k|>O&(Wgr?;UZ})5+SFhl$?g9Eu-+L<E>OFJ{+eUvL*bey&?6f1gx8?"
    "DKK8DLae>00V&n9ZYxV6Nun^OGAC0hLM{0r?kKe<n<N7uqp9Mozn^`oR;H7xwy0aL=ctP)kE<InFRfUp`X#5RL7F5WnirLp^r}>&cC5sni>b7$4IyBtGcVh$"
    "4ye_r)uH5_yr|)+*sAs@At|<$QmLjSX(EFv;;?nEg`u;qTBvHQWv-&D(X5ai$gsAoPAK6db18GAO|&_!ekqcWzN8<mFs#NhRwtdL4z3Wa@0TMe{VXe^sHn%V"
    "b|{Cc#-TAIR}UwuDKl=Qbfk`}ORU|Qv8wAU{i(q&JSb<aUMBLfNGf8gd$p6P7^wT9vl{cJys8GRf2`Q0VXZ->F)6OBAD@D<g|S^FF{<wpccxUWVyQW+zbb_y"
    "Iw?9Tj~Yz0J0(%3112D`yeb8utfv$u6s!xdpE8^qS+@PIVW)-_$|X}NovK?X*PbY=;;9I&uOZK{4K)oeM-v7r^(<s6KcVcX&#CI68ml#^l%zzkAg$9WF0<&W"
    "m8dW@a2T1WN-0OEVXRZA5i&iod8o;%Xsq2Tsxi;5@}709&M4=mt0|kd39Ke4aIEI18K@s9ld_PhE2dnWV5;*Zq$u00zodw)5j5Q!bezqpd!{j}8?BbGqaw~Q"
    "gQ|xmP^wlWSga(V2r^))LMOPZcco9Bt0WJs*r_d~BCc|(Qm6W-6E0J+a5Wz(J0kp@Z=G}~d?=T)!6P^%3#Y0n@2qH}A+x=y`z3+1yQ{diimTtGRG<s7z%nx{"
    "iL=cz&?MxX+^U)+8={J@)1TlZWvW-A<`m^BBd#i^<R?EW?KEsEG^?2<2ck_Wk*TPqx|m3-2&yeC3o-tyYpmcll_s;PRU=_0?5ho}`7~~|4W_3ujI1>#oitRi"
    "#jM$<v8<%3nI{4?<ss6lNvvC^x~yxMEHntK3$f`SLnmRY&neR<;;6TiETJnZV5S-=Jflvie5<lCttJR9zNeF&awnNAD62HAW~~3IQLH7bimX>EtgN3KN*{8l"
    "7Q4)-MJcAMr!q4vf;MX)IIJ!xH=%Z_5-bxmTBeE~w3MBt*QL6mU9Qfn$*bg*6_mfMNs9p~*{m9{UoC*9gecdj8=AwLB&8@Lbg8haajQ5Q|EbBTAFQG$@uZ@r"
    "zaS>7lc;hid8%6^u&ZCIP9dtT6({GaRv-$T^Dspu3L>~F!W~&9)~9|Q)2W55G%sSNBq->iJFB0iy)S;E2d!wWFDZU01FBmbSR1^lS*)WeubK~}?x}yPWF*)m"
    "NGXY*0Vt9vMXKE=@*sYpoSMd{g{S?cA}GVGs-^EL+Nt9zU#m$g=pz}N+^AwJ>?h3{PppTeLMR0!_9PXoXt7=&0<1Eq%qWAhMyk}Sry%jE=%h&?k|;bdWF<eW"
    "eyQlA<|xE52@IL6XBAJb9w^Z#<DR;!=&B*Cnyh@Nge$EhEu$``hN$POw<!iFT_8Fk38tzfktkNMN2r9e<tMYB_9@J#Q>;L!UnF8B46O;KJt!$IM6B1QCoBc2"
    "m?dzpL95-WQ;v!#6s@r-04iy(F(#HWt|jECilCFPfgzWy2(3`4Jf1zLL#t4!5v@6?Nt>akOe}4vkt9B#za=lFjVAq}Ehh1vrY4c01}BFlbf#yi_^2x+q^h+r"
    "cC4eJ_$Kl$z8=-BYp&s^A0)z{eyR~A7pY{VHz?O8Dz5Y<(WddMWUgwhbS_pWF(lZlVkTuMx0}1B2_fqys-zGo?5iBG4;>~c(x%(ENg_WSua?TFk)@w94YoBY"
    "G%!3WU7_Qi`zQA)v8-*OBM>Mhj-%Hoz^tn+QZ7WVXec49KBzvSNhYDGOQ+7LcqPZBaUZ`V;H%=QSG4mYJ||DI)2C^y>!z%z7AuD-KD1IYA|gkuVXT29cD6{S"
    "8LUz$Osp9wlNiyl<tP2C^`=LniK0)XVlf~n=c?YTq^2gT1gT7<=a}CiOeN^2Z7kavWvOkYOR7^QMx}2jQ6QwKiY8F2y{la(FSPh6(;$4S86XrR?yTS`;jFG7"
    "o-H=3ml+AAEhkX4NwV@O%capF>#0AXQmnWmWvo=GVXPahx~DRyeyn;Zf+PyA$E(<=$tk5FC9ncCou~*Y>?zVF)vQ#kGAH7xS*87{fs8h!jj4yBKqT;?3$ysL"
    "PpZWvUn1Zs@h969<|%+A<)kUBbgN7r?5mBex2n9NcqxRfo~$jU@~YUQo+$gPZ?jOc9IcD6&?M}r$F;$)!Wd{K>L{)!ovcqbIH$5DCa!a!B_=l{Vyn&~zAh)P"
    "!lyl@h@t!-w3sm|Mj<pPl%z<a@1@`;Z>0(_HmnmXH>h`=Hm#nJ*_@=OFtp7kQ=_D%8mV@vOsS@*RUTO?1uQ)oxguz+^(~~O(5n$AaTwjEtgW%7pdah8AEbz^"
    "FRVl;T&4i4sViq7bE{J=Pn-yrUaK4-6s8j~j4wzk7qlg@)t1_;EU6YIEhsvz&m~T(8Yh${u&Qpaoik!Dr=*xDQmcKYb|Q%&;Ut5s>!1o3Pbriv-Ky)VA0i@^"
    "j3*o|!zlfz-Y}x5T&!-YtuUsrFsJ?{p(NKR|1k2X+MIcyL?K_3lATI2P9S-#e<emLyr@Vf2r(%mJgz;gAu2$rX)2_xE}`Y4R4;X`;;gVJTp-n~b|~VZoTVVB"
    "i=_gqW~}J2JSl6Zt}<e$O`YnXMko}maj1bQK`Oi`2B|e9HYl2@(xicum8sUF5vz(H>YVr}KOVHHjws_Okr+uP<|eDLg{{V^MWYfgHLGYdN~px7LZ`^F{w_+b"
    "+c9de$s7cuqpWbK{HkrMx2O@Vx2lw^c&J*l@G32=k*Im9JE~X|gc-Og`l2o*ysT)XL9KJD;2|fdcd?Hm(W)b~xvMOy;4bYc>#Xl3imZyL5UndH3as*={iQ{%"
    "(X0F)f2y3P=A@0VNhW8Yp{3%b4XIA1%q(*t7A~u;3@7EKk0slbWvSn)2rQ<lgeeuJA1QRIq^v$DfU2G=@}e3kdLSJyW)!F+)grqqjw!Jt!=oN3L>2}tRHz`K"
    "9U`JA^Q&|!#4eLAO0CGA6|9b^T&Rp7z^Mc&BdnRMC#(*r|EK9LaWsFalN{hHNh+%`^{Ahz+o(yV<2IKkDY!kboh70uHKm0t1gAf*g{*+7LMel!>Zu>JupCsh"
    "0IQ&@8yhj7#i@NLU#PLDwXFTCKrIz4xF_W(g*2QYk19bh{;K|`9wb7c$f#te%%^OvXQ}}+=d0YPfhZs(K&*``q^f8r{hOb(tEio$6P<1*)vPzG{;7YS_AI5V"
    "1SU?LJgfRArKA-l^{g(NsjJbXt0gKI@uvGIE32xju&7cg7^){RZK?sQg*CXIU!6&+u&e#46etLvT_?z@wz&Evho>i}DyUR5S~f{4tEqM-%A?2}2BVa+464DT"
    "h9n%R@+he^;VK>^Nvu&WBdc#S5v(U69jTJFtujU+^f62>2P>MSE-36JC#>D9cqa?3ovd`M4=FIL1~DEj5*{n2lPpgsN*>*(lqp22Dy$l;+o;g5eyW_T6*HP3"
    "KdW6HV<BT9t|-f_Bq*$<UNd$rd#N}hf2hJF1~W__Ll}K1@uzUAnk726Q>k94Lmn3;W|fklQyw#^q%im^;V4?A46BN%*{Vt*D=-u$cdE7}up4-)1*Om~jH>CZ"
    "5~a$dYb632e;)Fyax(0!R;rY&KB-Y9`jzymwX9Ybwk#_pHLK*Sex`0N+8s72U#3c`o~q2K9HR%Xu&M^FmL`2C9;q)eVYJmI)|QjETPbWbHmUO~Ijps{-7;&d"
    "S2J+1r!2K74yYX|;jB2K<tecv5+GctysRKFM4^1A86q7iurk4^pd3Y{tf+aZM6J~<o2M~2xT=1q4jNb}jVaqTZYIa9YZjZI-j9^1f2?D$sTSxk`l&Z9fH3s1"
    ")Tu2fWu#!DbF0cNhN6e3jw?u|(VictiM0+P_O$CFo250Pfhqy5(4F6&fvn`LJ}2uUn<&;K{E$j139O<pR3Wsi6|6xsQmja#95#&{CLT^3AE?48^rR-MFentH"
    "eI!+?8zvE_LoW_A(lvgpf~4=P`K`4mS*2+(Kqq;vPaEJTqa@WcBeriUAF9%|Ehq7}{G0$QP_P~<Pcq&jY&0*kEu`x!o+<99lprFcg)FO>46M^8uqKhM!m#-_"
    "R4O<oYc>?21|>8l=qL>=Pbs;i${_?dvZxOn6|eED6s?Z8@gShA!ncg8BcsPEE;tY|ODPe!0ja*A+^$cn3LH)vJ*hXOpsGJ6mZk(K#~os*KOI&o%{lO>lQgun"
    "Ya$LU45sI)$0DC67PvE}up3AwG9NZA(yAgh^Q8H+`XkS%ccwTvk0VB}W4V5$G@k9Mcd3&cFruL-SRUuBE-VMBU?i-ZMmHU|B{xT<&Z%^({;KULq^vYMVytW("
    "wkUO-;G~$eygb1qMJt9d8mLD$$0)-p>!Reji@Rr-!?Tz?f}%aGB&;H!=_zI;^c{4mAEPiLQ7h6pM>@tbzbKlLm$z)FK$QL|uAhIW45?Y4A19@_P$N_-3n2U{"
    "-l2FksEx8Aay9rRlPUhJ$|o2x;3)+*uPCr3d^oVI#wKbM<0-|c^Q-+hNUDsfdntvhL8PIo-?WJ;fF_5mG^?d0(W+x6FQ|YgVY(VA6r~L(tRWYyp&d!P3nz&;"
    "pcAyH6(-dsPbuE51-bt!$e;ooU8<9;E2wa&5hkQ5=RAxd1ERaAMYlgX#=4HAUMO{>AFNoK8>t?*+b9Dn<*Z33iYl-)`K!LEZ>l}Fsh*>_E~UMzrm(dwQ86+j"
    "eKbI{lcz(ak*hB(u%KL?3oSCFADFlx>8fBbjIv}m(<6bRZ8ztqHmyJ;$Pg$Vo11g3wJ3Zz8L4QYsjWSy5v-xOz$HW?YPi)JOemzR5H~L_)T|7)jTl6x1hBp="
    "bF34iimG-eR-}3^4i&Gbk*K$!>?sNzq&RmW&@l?Ef+Ve<mY{E=J1Ly1hqyB-z9a)GN*&g$U?~nXxh4a&f2k=ccAx<`>ytmOhqoH4lBy-AV<!?VQ>vJ&DXQ?S"
    "+N_13z@!VKj5uSo_cP3-?V1Oo9Ib;NYN#YSoU1)1(5Vg~D6Gn@JT%CvgQcP*W~(1EyC`=lhpa*`uB^Ky_p4wnz9{?}t*l9`O)55}2b=>Y3#B3)))v?{lr*O;"
    "TdD}Frm&tSz^dsg%qTi3?xC2c8Y7t`A)(l#B{cS~u^UG&%9*~Pw=^lLk|OCI7P03nxEoof2&z`B5;9V-<f((I+N_=&xTn0hh^oLQV5sD)oG5K1;H*`vwzU~C"
    "n-{*Jj3h*-$)~WasWfmTsUQj`upFiwgsa=PNvL}*%_W<oOeY4h$*Eo&fHOWRd?{b5I;udd<|;y|Xeg&DsW1zuW~v&i^Q$8*va_G7v?ZdYzO7j(v!iaZn<>nw"
    "S*&s^2&nzL{v;JDT&*}cQmBwQ!6ly@Sg#tkF0>IDPqsBWQ>L`1qpUD2HKdLwcB;*&psS1~bEy)M4mnRXoTtqxAh@%mO(pT0sjNmUQ>yu__pHCS3n{~%3N<sQ"
    "R;uGR0j(P;daj(TXR0qGOR^ugx2jDwx~kbDY&ci2IijngZ7B(()vMz!-W3|9sGPE-0Vh-?{If)?LY_o07OW#A`l=qG#3&#f-?Miq&nZBmd7-o|gDOqAU?Pn+"
    "Gbn*6>#RV$P8I>K%`rW$`lm6hCa5MXNGOD?xvV;+Y&dBr%&7jFx4a-a%dv~3bE*g_Wv-bc)*v7+XRDv9TCHj;jVfun(mXV*)Tbai?kHF})h0-+;;aa{AiTh;"
    "Q@c_<x2&`#lBu~KYOE!tQ6n&)Kc@y71g#}HQ$0es_MjpkrMAf^xTC<N3Z3O7T&z#8>?CBm;;gi);Wd4w{U|dy{id)O@jBC`MW|>iV!HgMZmcFeB&^dYAUJ2Q"
    "ry*dZOR0;gU8)~6AuJlK2r8(md>^frM!99JeYr-i(Ign22_DOu!YC~zpE$#&vMh6~O{~kScqWCplp9St%BgFph^Iiefu<L$E+`a~C9IIDt12WaZl$ZNeWGrs"
    ">N*6c&ZNvBkg(@4JG|Dc0j)rhda56)qpRw-_Z2*<ogl=c@T<-zp0YQr>m}AQK`2$QBPN!hSFqnU2Q^Eo8?gemhASYYa-iFwm95CG9;jX+fvnD~!>lwVV6FtW"
    "kSb`ZX*G(hWh05L`Kk2|b*O!-JExtmp`z6sRV2u;@u&<nCaq+w7PTa-NT-Dn8n*kjH7Mn!{h#71JuTm-E~q!AQ7QSUcq)Ii7c4oa7!^UL_b7U&^DqmY-M1Sj"
    "Nt{wCPOXk8#UnZ*uBY{^T`26Q_N8+y3alD3<*O33s3pH9J*B}Y+pNs2fwqvNvZz!j51Yd++ZlA7Xr<pE<gtOQ_b0<9ax&Df%`-==z$neE!6!v1Sge?`Z>v2h"
    "f|2H|Xqt?)E3Q$eOCWYIqN;|jFrx9STCp&x53*RQX$~&2;Gwr7aUU?ILzu*^iL6$rxT@Wya;IamtuXYic&Z>I9km-I*{D;gv8!hpnjBNE!z?1T=BV=~>ad!w"
    "WvPLsv#75nh%yB#ho{!5IJAtlf+$)sZmEi=4YJs;u&V&A^sB2Wk*nUYW337$e;_2Q2rAC3+_KfEow66Ko~Ng%ag>3jqAB<&HZ(7vpe)ax{HSoKilce3IVXlF"
    "W2p%zbR?&=cC1h)o3-XBrm8R-45hy*7AIvXz^t7itQ`5NA}RK%-K;OTDX8tDNv0I7m8j#Y^py%C=cvFZ94c5TCMUKsN4f{5yR34w)~5_3ho%%Ggr|S7WH0`u"
    "EHtjO7L(JZjVw+p60F*<Cn>C?vLf>(|EoMKfvsk#Vxak?N-Zd-ji?PDb0%CC5vYi%=q0i)ajf;Cey;7T;H<hRs-I=5o2|jA@RjJHh%PfUajQhLVkNPpEHNUm"
    "wV$jV^eVHdrz>8m8Y!8n5FaNc5uO7g(6nHuTrg&+ZYzl@9IF(ppRCCsR<Ld*8m-lgfU3oxGbB<pCMj;OS*qNp#~#KmEGpZs^|eB)UaV@WT`0gHhO03taikNd"
    "!!0%`>#Xmm*fPtauq<IAB`KaJR<4X7aw~JN*rW%pBB*OD{HBkyY&8fU$EtL*K&8Mg0V;^7JgrnL{H-3Ry0CFD2Ptf$9-+;si!4c}O{+~Dx*fo&p{Cb194t1e"
    "_a02BgS1O5e;5)hGbY?9q#|Lk?j`Lu8z=QDpdVGQBMv>NPpsl84lppNz$L({1+>+nO|2v`PXeu|@2?-M{ifTfNvvC?86*#?Q>(tD|E*0X&!onzqOw+(A2R$f"
    "6Rd@+lq29IY^>R&Bs9sNWvh0oj;f+0TBOIc2%ilw_Lokj6RQ_7^ClH0gEn-hP^20wF(~{aK_s0cfh1(9^0cw62&ylw#j*h>EVbgI*_<3F;+lx8Td2^miJNX7"
    "CajU9SS)lPuPZyOb1I3ZNUP+kPo9ja1|~eIjT$nKxh&x(SgKg4$|wUUh@)OBYN*1bVW~H&!6+}PwyDq|1S!9(@2Qh31*o4WKPrYGt|_D<At<N<DJBmjHz?Yx"
    "9;eHw#-%Z%U@3$qrKk?6AS(u>r5!*fVWMIss;By<8LYOc4y=$X#;6!8^(dMv1gN#6r>iQgyQdr{K&!i`)u~6Egc#c;yc?e>Lmn!g)~PC{yQu6ecc}|0b*ibJ"
    ">?WowkszF`pe7v-BPp0G*`g7u#3E*^U#p6%f+ck-1}urFD<T0MX(rn&C88s$pDR|P3#>{al&gg-$*ZiZimZ*N;jI9*YA%ncX{i-6n5NJ!D=9pm#jtvz+O+Kz"
    "akMxdTB;YRhO1(rW-0%o*eUL;wkVpb`6An>tT6|;*C~xAZn%3Xgej7%n<)S%-lbS6J*uF$x+zAj>7*&HI;U7I;3RS=x;MI}CaowS3bszSE+<Yiey9Z}jkO)E"
    "R;#b6iK^x)ucx=NRICN8X&NZ4vMD31c(P@zX0WQPFs5m#n<>4d%&E1eOEo(x5~!RhVyY~j1*%=No~h(ChNOWd=cg04%qJ?XYAq0}3@YZS$tusHNudWBtR&Z{"
    "mb5jF!6*|b@3khhcC?Ntt|=;?E~JX6aTW!re5~&gFrbyDf~8C;T&%dO0<9G^Jg0xMjirw%psB7gVKtAd#IHrDK%87FAEEdx?Wkm@3n~R9W28YMHm$z3swrQv"
    "jx5BimN0OvW+eZtG^*q(5GK7T^Q`439ISk*$}5JfTdM{x7p7sTrm(=Iv#fQXwkV1!%_2%MNv&I-<|K%&8!X7IN}-e|6)1YD(4;mj)S+9Y#3Az{STq!;W~8~V"
    "SuB|={Hq$L5~@Tjsx3&ZWhs`aA}Fq%KBodUE-clu+MeE{mZ?B7y(Ap58MT3~1*dH#gCl*S<)l*_6`sVUGOdp%0w~R=@h~&9x-jmeh#~r{&Zy?4^CN*QB&<8D"
    "U8_o^jjuB-@wUe)#Hw(t0;E;6!>s=$(55CgsWp716%*aJcqWZ1W~r&FIjf+aRjLlA^CTUqe;)!c#k3u;2%=Ub6E(#ss;;>x5TrsHV;}<^H>(UdFR1OT87Drl"
    "6(w*kLL!c=j<<iU8xWnT8?l<Q%O`lU-lnoCHJ`?<PozSnekm6sN-H<B(JTBa)2(+XrX;N?A}=<mB_zo(AE=)yE3j$``K93|(kC~eA}0?L!J|-}DXMuV(4tkf"
    "FCgYD_aRa>03F`3>$JnIH7ORXQK+4*;-@$!j3SAmthF{MfhSX{R5D4hEHqN9BB|@F_pC*!*a^6)39L4)VxCkh&I*0DVIw-AS0!&Mo~Cj#sjCsIAg<=L)w0JN"
    "g)0CkU#vo`aVf^8#jL!mgQ!8Pq9O~XvZTbbC@^xc^Bfqc)3}wYd#328WGIuYN33$J0h^k!hO2BQBDTS-Lo5EOhNc~?k~GvIl&g%NYO>j~jI3KQW+@V;-mE6C"
    "5~isrv#6yQ(4|!~aj4}X_8y)m;S<N7t*sfS_pn<h_?Vrn>#1BCII9yJ$0}PM38tnX%9~=SN~ANfFs+#}l&S0>u_!OKPpqz}`739t(W<4Zawkb0@F}$r6{IVy"
    ")2|{JbS4m&3bm7{Z?xa21+5Vz8LUw$H>pjmFC<T^6ev(A+$ox^+%X`l`y`(;ajeldQ7H8#GOeez>!&0qy%ps!bDX9ms-Z$5AuVRBxe7$2aw0k#4k_0+w=t`;"
    "T&s#Iv$cJseJdK6)~M#FohON{8K+__Bczn6DmS03sH2KAWuQzf4>h1CCL>5FAGAcZDk6$6O{a~Zg*1Dxajab|1RZv#?WzT}&8!S1Sg32On5e9&%(ix{QnL{+"
    "Wg*V2Jr%Dep`sS24>Cv~<E6%(hNvQ~j37$4p(Xk+z$t&Mb*$vEFRN1}5H;2)l&H5V;HY7&aHf}}qNqWvX0G+ALz;~w{j~NozPE)bU#UbH4yyy4)1scV(<gwG"
    "bSNvUgse)u&bXGRVXGb}GAms?UL+zWk*$6yI=w%vsJLi6u&HhwX%RW3Bdy@3G9{WQT&i{}{3X3R06Dz7qa!06JiJ39;v-q8pelr(RIJ%2%B%=Eain3O7dR#;"
    "u_ih>L97+5WwuPMGZ{Z3>AJSNd8ZgS&>YezV=clgd7bc}`l}Hjn=G@sMJbJ-2PVCvhax_#R=6sxhrBkY5GfQVxh6lWgsKE1g0QHld!~sVt0xL5(jrB^b|sEB"
    "sHny&e=8)nAs3>fG%2SiKB8=^n5YmW`X#ZVL8t|-2R%6_&mbbH6TR#&rn@Pm;i4xaF0S~fAtx%k<*UH0s-|=%?y1ze8axst3?>gZAFOLI@*!QT`m3I}yt&Gs"
    "t+-P@zp7-c>8y^Zo+;a?d8kXNcc|VYldKduNI2TH?4@2PYql<$nxY{ny(xSgZKe>KnkrtoDJX8LM>NExhn!M15vP5q$vW35Wfgs_z`G8*2&pPOT$U`NT`S|R"
    "T^S&v#;PZ($ESm$4yX+r9U{M<0IX4|Z@d|&puLqa<EUDYMJ5ZQZW{$4L^%?v6R9IA`l^&5=BDPnHL2S;IHdKgd?`08Hzrf62RQC2>M3d{tgM%<T%yb+MWj5e"
    "N;uZ4i6w=nS~a^g_q%7IZK=5;#i3rG2CbaD*r-pdv#JiH4y<RjO*P&odn`D(uORue#VV+$Nv}jSR2@wt8aKhLC94@J{hb-8M4=?EXQ*ha^DCVp`J?Tu)2xIz"
    "$eQ}3Ffv;ylPV-EHLZ^y)G4W;m6u>UN)y&8F}d}o9Gqge;~y%hUbfvPZ>cRL_A_oXW~~7#GpX_>?X{Pw;H;jj?jS&_t{cW6Z>+$pO01u%Fr&k)^)hN6J~tXN"
    "tg2G2$fO*kbeNZ`m$<tp{U~cGsu*UbB_JcPt0Gphw-XDbaSuN_shTOO7cLzwKB7M<iYX?n@+_Gt+NYVTy|gb5kSZswxHhJ;2C*9;r>qNx>mdZHU@6)-uPT<Q"
    "imG6qQ>nbMIk{}CCZZC!c&LK5xG27-KCg!{(I^b9e6fYKVW;dU!l^JVzN|N`$}CDK`k^Z+_8^Be7qzOe#w?Q_$uU(YU!|;=_NV470Gv&%LM6jCw;^||MW{xv"
    "^sNi2$tHBIbhfi1z9crJL9o^w(kLCbM5i>VkgPzj86X0xJ19Y^-YlrKL8>P$H<aR|i>PO(o~V*0WiF$!nJ926il(b1S*xv~B`MFHs--h1h^@dU*r-7?i6XwV"
    "7^FO%Un&<b@FPa7@VLCB)22GCQz(Edl%yXk9w(6~(zUjse5+;@%QqOeKO?583n};~6(u4nwk1$89<BbWGbi;Z1sQ#|BCi3ghpGoOjI9qgI;b$L$*o7PAh(Jn"
    "PqZaEqnZGse<n{M3#5LhAgs2l1S=n&M<*0C@HyHrU92r6gtl^-eynFHAtiYwI-AEG=O7ljT^&ZMqcZ889H<;L-zoyAS~tq1#3s-s3$rY>2`1GsZJ#nJHZ&-$"
    "oFP}N*(iRj-<;bsWT>;EJtP_^FRh}f;<v@A#-{8gYaxlNekkauGO59!3p2nUkrcP62%&@??x_B*Od=sQd!$sXMyh1De<0GSd7!W=L@9ZuO{EGaSDSvT949p-"
    "dO32e`KtS@1i6ni{kG+zud70-;jYalIH{;J-zu4)upTy^ilm4qe>u6KNSIVLOs`})ekO&h0j-C$cegPiiK^T<Um<WA0j>C~sVXwAm8t8T3@SvYny8sLkUR0G"
    "Mkxj*qp|-dtQg)b60A%qR3<g9KcPaj#vBf!t~qe2lc5MV_@#d;8#zd(m>Kx18#Fzsi>kyoy`w*s137N41FDOvL#@H5Cn=~b6RD}9i7PfLgQ?G|+noTQ(yWv%"
    "vMVL6SQpTydzwe6+_~MA5Tk3XG^~{&&Z?!j3#wi)Pc3<?#28jIL!~^eqd7^bVylWP9IB(FHzrW4i!79^UpRs$rYLx!zOs`z47f@xM5#%j<tMNu%qR`8sUor}"
    "l#gF5F|FCLRUSx~G^n_<IIws$y(gHd4XhzB;ja>&+AI|`P^cs!N1P}S?ksn!7$i9uZ6S3hXR3p$Wi#`v;3g#~4YWBWoGjj{f~OOj4XoF!gQ>eKNh%mA7PT_3"
    "X`}+J^es#%O)g$5FQX|bC9dNsE+w2Uf2h!`AgF+;NG881&8xC1NT?hqB&!T4_a;!76{bF{9JQe=YAj<eO{J|Tgd;nx9xEoQTCeV+nkgVC?<i27|EW}^p(lo^"
    "Iw`!P$|yB5+9nUJfh(gUawNB;Ev#~?hbfjK?JN+b3acNZ%qiZfO|W||2DpqY-xuO5H<zTVU8KXX=A|bt{;Y{62CQ(bzcW0n(<*tgysMWiccQ~7ldT)I0JSZs"
    "KP(Y3%c$+Fr6sH=6ROLti>8dFy{jvxNT78$T{C*LMXLW7B(xJM+NL6=0wz$b2%a6UIjLGPn=8YlNGlYoyr-(Gs+jR2!ZlqZ`yflG<hJR$lOtlP=$=NU{;ayC"
    "maE>V(It|gqpHBQIILu<0<0OVNuoBV+pyWEFtuVW!XqxMho&;80xJ2dH8z7JZ>sL9NS%x(@tdo%fUM&+-76g^RjhL|ot@Dp_cOXHX(-XE2`62w?jj(d1f*CU"
    "iL>ma?W<QKnJghF3AgDXQmJ>NccuiFk|!6h$0pAy*CP6=P^{1(Y_oPDh^v({uB}9@;;a{_&8WCCt1)@4{IIIE6Q)ifU#z+#8?4r^TqH53mKoD2hN!u*La)iX"
    "7N~M1fiis|imWE9KPajrovBl(cqXf_FCh*Xg{JecCa7aEg(a-11~6=^U7?;S6SfApm7jbtekcj3UbEbzS*M>Oy{hq>AS)5K1SGqx@u&==`>5!uaH!)Uinl|p"
    "s;R!GMWxrQ93hRUzcWRuD-tQF;vgcb9wn+X(;(a|E2Km!XsS=IL!~>ew6MUNzbNV`VJft!XQ;BM<f&JjkGLNs^r`?TGb}H)STw2@u&g8{maGS;o1|Z^jV0Tx"
    "^(M?GxS(3KlD8wJ3ZyT*Y9-gV>Z{+LpsqVOcs7`)y*NCyd#oxZm?zpS<szi3L8x@7RHjj^3lxmEytS-50;riLDm1d6^Qk%|s;VueE2}W7FDaO?(Wt<t>AFR#"
    "!KsJ2W+u9nExm)PIGA!GR5_43J*>>S%cDc85gYleDyw5DXRI73eknyfg(&!|?5uH>Qz@09`7YHaLONF@$f6@El&jk(AfeqU5xD@X>ZIbR-J&%e9VurxlB%h?"
    "aH#L3VWxIA{wbxd6}m*Mj2&dGS%VU+)~S-6mX(1i;HtGK7$~Bu^)|7yST+WvEUg46yQr0_GpCO)za$NyOrd)uYOCn9S-B9Z2&{^*Uzjhrza2ZQprkM`W3Hzp"
    "iL$4%hp8$i9xXr}-W@b4i7ck59HJPj@2NdBhqDefcq<;Np|PW^BCN+HT&PB#&#W9OrKOClFss<BXRd*&f~+*O6RcyXk+#_=9w1dLO*c}sB%wjJ!ma)$bS;^$"
    "(IV-qA*`dSGA*F2b1XzD{TR<9{wyD#IySke+%Af*>7{Rw(5iPPE2Imgl(d+tCZ}bfE~>mKZ6(I0AS(c~QK@#Qog(frT&xtWq`Vic$0uT;c%+amaHX~^7N(da"
    "9Wnl?W}-El5iKpa%r5h+04RtW8y`z1eXFoJGN}5ha~P8>*s7|wPCdG-yeDovprf-g=bWpdS0VkoL^!`C+_v{PqpO{$>n4(+&!LAPd#vgvRF#t}0W1KrsjyBg"
    "YN#D3wykg}5GpDsm!ui1P9=^c4H@sfL@w+jNjT*u>MJKW-Ys3KEH`DO7AcUPFtLfe_oYHOt1301i!cu=h^Bie;VE62(<$yH93)vK5~_S16s@PGhqN=Jbinj4"
    ">L}N$@+4m#yDdH$iaC;|iK`zVtg4%=O(~rz;;eQ!C6^DVC94s>d8xLkil_i7k18%8#}-wqb*JvEUn10$KsJjgcPl0<D7OVMr>qB{mM66**{b>(*q#r(k{{_N"
    "9;rR6B&h{06~gVJqpbG4h9#P_=BT(OY^O#(3oRS02sDAX8mw3*_$c8i1rzY81q}40mnNpG0hlPd2Dx`QF)0zL+d4EOfS-;gktuB-eW_%r#;o%^VkJQ&XShxx"
    "{;VFlZlC)n^eZT-FsA^e12uy@TqwG^2d#dnC$^a?4h|2YJggd|Kqwh8UmztZXDHz+{uOkkpgZ^=8aIii!z>J)j+_>#wW_i#q`beZQ>#5DHmo2iv>QRKOCnad"
    "N~rcJa4fArd!>%CGPI(a(<LRXM4_ZBH>h<h5Ur1?-n)P)PptK+hdg?_WHn<E7_A2!rX&KRu_HA;MxVZy@S@(R2P*V6tuKw0IjqUHM<Cp*XR4;8&Z#Om9yfWc"
    "8!3jfm!LbPAF5X=$))<NSF4?>>nUj@f2cw>kg)7EY^mI+NIB-98mzmlsjGG*+bE@=Nhx7C-zU_opEN<O8LOA2sH!<6MzGwgj3f4-Ml<Iz8>;=Ux+487sUXd$"
    "o~&6J%c~wFEv-qoZKVgQF|0<YY^;N*DmaoJ;4@$+0ISBROsuV{y{fb)^POa+FsA4oR;YulUZ-I#Um|+6QYl}h1DUZmfuLfpf*yyfV5h39!5m*D4WghZ&aBa@"
    "rY`m-jHY=XF*yDz9W>A%@~TUpW~ntN9j!?<WUHvC+N1ugIVaPw+%i!msI2KRm84L#qpF6baim-+G9g;20IxB$c`O?z5FZ?rOs#pTLa0Hf8mzpljI0kLKeM^D"
    "f-IpK{V&EEUZK3Gi6ZAEAuSuK+bLo<LaYTS3!T)foT_}VsjUDg$*^~kA}Ek7MXCv^GOTN^D<;??ZMA){-6}39@uI67nk;UxlO3)n4<|sZEiBfjaHSinKerI8"
    "y(P#gH>su~1D~TL#4v2FrzT>n!lp5#fhP|!^Qhpl*r&2Be5pjK3#>)2$e-<{nV<C?h?1|ORH(wMB$!^T_P8FT@uMZ7>nWbGU@|eIHKhV2e5@L(b|};@iJ~ef"
    "-x!%D*QheJ3chzCZy9K`f~%~hB_0NozOBKr#RqE}Qz~w@5iDG&<Sh9o=pizoWh=)f@u<KUyD18+Xs2ARUm%hwJ};f0uqVQ!ZKd@rZlhPEAghKbvaKVS?6>f+"
    "@+6(07^EAm$G8@#Zm4~zMyReL+^nOpzn0l4aHTb{iKUOJtQ764=q%|rBP@8Sc^)#VO&I?uzP6F9k*EEy<tVBw)EV@mv8z`W5(&B{t0B51b0}S)g{i(YnJ59T"
    "!6izj#HN<C5Fs6~6S-p?&>)2x@TPvE^d{1%{jAU=h_QksE3Ks`yEKQa!?LKVT&kBLoF-=|MJso)5v)h67M+qRJs#z`<v_6|psTnuTBJQXVX2EL&arnROtogH"
    "<+^Y=cB`Z%U?R(->8Q>qh9zaI^r-(R*QZT8vO5E{mMMoRiMsHl$tnjM<|#X@ekh2l)FzF#QK&a6^*W*=^(0C<%%u7yDzY3Z@T4_~l(`tW8LDuy1|?9bkvO2K"
    "@uw9k7b2!8(X55J_a%*_d#mQ8KO{IQTfGsZytKV6dLp0}H!QcMxhmx-kSO`8*p0@h>>~@Q;3avvgQyca5~@0_{2&9j7ABso4mj_p&#4il@|(@6wWg|~8Z5e}"
    ";5wzOa;p;_hP$&etGT%-xF`1}k*OA=Rw0eN4kN6k4=OFHSEo@cTCt}n*eFahEu?9+6CZS|vZw7f&MJ*1Yq7nwq$Hc9%B#jK!lZ_(Whp!y{UZV(ysVP0B%;T%"
    "Dy$Hwx-cZFXrX{8?I%B=KB$Z=imZRRK_3LB{3#5q@~HkU!ziRBGcA*;n5-(F{j~5ZI;)Z}1*-WeWwA1^C#7N}N}>d)wWKq)a;V6p<*4<jA*=|jts)Gi1GL7k"
    "LL@+;cBh@BWU7A%#xm3(<fLdOw5IGNbf~MXcdWLx_NNURBP4?-+$A`y!nEe6^{jELWhfk}+M^(>n50{#jV|6L7bi#|?l2&=6f$-xFrH<s&7xH(F(Ny$-ltir"
    "TqZCG)~LfSnYmG_#}@f3(G_sAVyBv{ai34F60E%-ZZRaax-2RsIxS71A*qzD|0=&6maH?YdLPrPF|;_GK9cMr?l8KjoSRmvt)_@81S^giA*{$OMkt*nd88Yw"
    "!>k;!XO+UIu%;@L+o$g<vMXn>?x<w3RH{&zIxL*94WO&3FDP&*StRPThAN4mc&1;hR03(MC9|p`k}qYkxvCK>I-W5YpsMJo88cNKzNtj3JtbiuX`%};N+3kD"
    "XB*WbN}^9FTqaPe*|UbKbD%7uuBh!TTc++K7NI#P{ISoht0++<sW42kZZL_S<EPM|?XBCLg(Yw>qb1?3u9sY(s1nn+wle#v;3YUOC#-BVBqidkL$CZbAhaeU"
    "J+_@N5~zx)Q>UG#o2a6uI44@I!K(@&i>it<&oR%pA11LXy|ojp?Wd$E_o<$nhNU>JF(frLji>~xJgs4?W*+G<6RI&JStFLK<R$E@dA3KihN-+SsjQtR^R;cJ"
    "rJnbqCal(}+NJC)uO_#wr>SWTFP^3o8?Umf;kmpl=OZbs%?K&2%O-)U>oM}E@~lH0->1qSry{(yogG0kBO{xZ1EDu6*qHIE@G~5%7o;7gw5U3(|EF=JLn#fY"
    "Pqwb8nkuX!X|uqpceHRH52j?MFsKQr|Dipwv#bb&E2#vhg|CP@HMfwgEGnV0r!h{vWT><zx29b>7dX!)8#;owV5P(<%cuw@_Z=-LW+qK052%=s11g2Oj<_Z~"
    "Y8*r;5Ii0vq^F#!4=e{Ihp8qpBB@6^+^UhFrMe?9;v4_FU8rEFV!9TpTdE_hPCV*2TdbV8Ev?)j{J6lU7AxT?j+nqG{Ur4`{1|7bG^%|pkQr5}?majnWIAZI"
    "XC*T#8Z0U*Hlk6e5UI{0+nSK9Ppbo~;U@AqgQt7Aek0hFD3%^Pax0@WU%jd*i?L5Axu@!}YbbRqL?W@Mu`1i3SgMaJW;|%DE;{%u?Wpml6e6D{I~)ByWvN!E"
    "*{Aa+MWeO2b)rruG9^VZCa6O*3n-VUsIj!PGO>CoTe6Wl60ISus-PIBzNk{F4I<ee>Zp4h<D7mpt2muFdaA}OMYl~25h*Ysi>5j#b*e3|i>dIqSEVp3ZX<yr"
    "i>SdVHK&HAA{aNUYbkS*5HbEPe5zJ6Dj0LBa5jylZYR~OBdHmvI;!L~yQrC{lBIGTE~9=V{<ZWVeKa{RWu{uJ=$rAW8Y};%Yr42AdZMf-6{&=(7Nl3VXREL="
    "aiJQL4k@6v9V!~C@2~Ww9;8~P|ER32Pp09cDk(;vC^|~4!6E~#`?r=ji>*8*KC2}owVFJt<e}g&L@K!~m?>DKJu3mgSv>}=H6YqOd8&;)`X)7}&#{TWpuBh<"
    "P`?R4+@(XCqA9|sH!YW?d8^+bW-Jb@6{}l47Cwx)hO9{{xV?3#MJzR-fv6U(Xsg+-Jg5x5`6^PR13XDDzpU##D=m|k^E>Dy7Ac^pO}j3)FQQgG#4fR<e><P9"
    "NGlPi{iVnh*s1S0s-SNW*QrL6At-hv*}S4CZ@V)zf}~R*ajKCfaH&YDytu%pYA6CA(=5NN04ra=)u)I)A0)FS4yi4-NGdI}v^VH1X{^|g1R{*3awexF$tqZ)"
    "J3TL^8Y6e8t-W+SOul%b?krX*y`xa5PbsgwG@zuYHLJ>?i>&x1bGGEFtgKnK5UeJxZ73e5f3aXMhP4=}R-@vrk*N`^Z>qc~i>tt_=qTo@IH|g;%&ZD9BQbZY"
    "IjoANfv;<s&?ayxJ1B0f1e44g)U1lMM<|*q#j?k!&Z*3y_9c`Zel1lD$*T^jyR&(>>LFsSO{$@)XR<D^`Jk>O1gwlGhpch6qNZ}Czo|^2CaD-CnzSOUHZ*;o"
    "n5o*Ug`!NXnj|)z?lVE6U@2anek0E$XewB>WGJgL3aHyCrmJVQ?jS0p$+0*o1S{?*N~xA97M!%JV<wv=j<e3Hm#8)+P_pv1QM8(@o+1RPtE(%l-mKlWizqv)"
    "(IdVmN2q`(=&kswdaQym<0FHrAtVndMxb*t6|N$sxU}1^TPQRv3MM|OU?AbC3MZba*&+t1r>mPXM6p1$mZ;vIVlUvML#V2$p&6YlAS2BuMi}le4XV(ou`!CQ"
    "8LIpsC#JZmTqsT=#;hhNSEXXNA1bh{KdxvjS+pgso2cKU1}6BOBo&LZmn57ZhbO40FQ<B@;4Q1E*s%z(5G+C;FtCCwVxi3`BP|#u8!W+~5vFRUN+`*x&n4co"
    "8mm>B+A5?nRHHqx%q@MeFsr7iS|+cpj3`#3=@#6e&anHay{$N@dn7d~F)?nd2CNCD8l~|h&8qh<`>c+vycravC@0)6`=`~X$*UJF<E%8NoS_4xN~=~WnytvJ"
    "7_t<x?yRVzVy2KK<)SFByd_E`QmC{irzwIhZ=?pa$fCoM-!X_6!Xx^mexdFnH7JOo*Q@k32&Ad4Co=l3DyJ5;!y)`05~xWjM5nPRlc7Pj-=vYN5v-o36|`xo"
    "Vw=~fCZuYiE~9R>B9s}dp{wGmF)X{M&?fP$zpfsxZKfQm2&|5(@)=jG{4nS#p)Ba3POImvNF{416Dc38f2GQyLm>GztD%0a#WPu*?4bCnuPcEhi6oYuo~7!k"
    "5w>!uX07X{O)k`+Lo%GCTbvoJWTdL79j8?=0UhJ2=c^*B&YdE<L^1KGDXkASpe{W#PbhRE(XjHom$-1KeYP$+Kp{mWj}+6HT&8!ZAFyqyoT;g)Hy2Jcj5W8l"
    "s;dK;h`bc0bRLtWrYzMgwv<}2cPJ;nIIOuS?=fz%CaVTG9VWLWu{6CQ+^jsTYr6Tj5v3b7nxN*QCpJ_j>MJg!^CGgQQKfaQDJh63mlnC2rJ{Bt48ATP4!6fI"
    "z@)dJ6|fd47_ADYF}egDy(*unsiqR8gQ^I)%Ny@HIH?1y4J72e+Lk4)sJCvezOEA>2CE^h?jv!WkE|pXtvEQNsI0jnoxF=G^R%2LKdOVIqOCzGg(zdbM4{27"
    "J(2b(Fs8S($GKr5Ca4Rphpy>01gq$$gRal5t*QqoKC3#hM4$Sl0U|T42$avQl_(V<<D~qoJ*Aj6wj+%zrKtL(*{(ySo}=C?ZmNQ+DX5f<`6{0@Ri_RtYbM65"
    "mMNeyb*Eb*ptbI!<0ELLKDdA|ZmM*$X`yH(moNsUoFzc2V5DRqb0*s=BBDdBex{eJ!>1yx4YzHow={(<Dk{(*_!un}|D~8At2e+Y;G`0&=cVVYWGJ1g{wR^N"
    "Mxz9nGpp*eN33I+bhI3!o~Y3vL@3^;gQvBmf2=*HW3QI0J17h(y)cxjHMsSt1t>EnhoCzp-m2icGAo*^$foJ1W2lj-xvCqi?xrQOyCylT@2P+#=cfR#gfnca"
    "(yqj`ZxGEZu_e}~%BlvgYaco*_N*zawJ4Uiu&x8R$SjqtB`uq%A*`jVODHEIS0LjiaVf*8Ypf&}Mz$BLGNKd|rlaH^(Iv7Y7oC8guC&-8mL-TT%dEsC)Uyw&"
    "fu``O5~={G03i?_V<PD(nxfw+#3~pkoT!AXp0Me$GAlWtS*?Mj>ZJUsd#zilL?V}*uB#lQSgS}kQz*5pMXR4BY^dWcg(xJh6}PFZ9Uq&dA|o0o|EIhs#jSIs"
    "GPrswG@`qrmNW^pi7!c-HmMD!nXM$Pfh4G;^(6J0zbFo>ldAQz$~pEZwxC)&myOmq?<O3myR9d-6t^@kYPhvG5uy94!>TzX;SztJ;IkN@s2WWr#3g<;+BZ|U"
    "V5C8;hPDr@8?5RP9w?EVQ7Kt4EUQenT`0b*Y&!(5jjok8=B_EN1v&YwW+M)uLb7nXMk#bSy|64Od^HiLq^WEtHY7us8mbSxFDbOBZ-YE2(IG9Yw6h^9MZ71m"
    "8YYb!O(%CFs;HJFRyuquft)HSNug6GDwz(rMX8B51fYE@d#hi!8mGdnML0vQTBIAOS(=5kjwb7x11-lZ#Wg*s1t_E{bhrDe0ktV5|C=iz8!X`}7^`@*_$O*3"
    "Zm6ECzpIG3dO6sr&Z1AMgr93Uqaj)<;;b4nHn=ma1G!%~2`zD}JS2!K4JHhz0Hjc=RjOI57b(0ka5$W{kgE)=ce|pcmnns&Sf*DjqN={Guq5NQOQ@xucQGEX"
    ";v_FN?x{<w<tRld!KCM@!?@?TcdIb4rin%&GB3ogYAFb<a3*!3>ZPZtAE`ztkC;%boGDqSqrJqc(zRNv$tk9!Zm^rEwIzR<GP{tRyQ-}x1FUx`VV5H=UY;H~"
    "D5)kY3N7cmH7UQZ{U?Z}<0Ad5h9<BnIGQG?>=2Ho892<W&>`fkN4Rq^{J7|)lNlQx%%Xj&TdG#SSf>)Hb}6tKGOhf*WIhO?8K*$Dcc;v*Kd8wn4YLZj<F`R9"
    "ufGmDDj_|s!6nG1HK8LYoTox3>LwnnrYTc8C^YK2)*>4#kGJe8ET`_Oh$~F27cCI3FDtOTUYxO}N;K0h(5ZMhM-)!1?K;}53Z|1Oti3F=nyOSf&nw|43biz?"
    "mMY7Yvni@31{g%RO(^Rl77^g3FRh%XR=2Mt6uVb0E~F!)DXHG9+bQs@bfG(`lqC`<(IYRc`<hF(o~ipfMk!k)O(~7JoFV_PUZmg~vaMPZ4XUf96D(Ds2pS2j"
    "Od?vAl&B%8d^5_rJ-CLbGZ|B*hp0}dEhbL75hV~OG%Dw%HmZFfIx?QCMJ(AZ>ZBAgC7WrhR;>i4P9+Q=?68L~G^{G9HL5HoS}WA7a})!uU8zhL^Cc8Caxd_$"
    "FspqcdaxQL{V6%9h#aw|qouZ}YN5L%Qzj@aTr+2|<0VTmFek(&|1sYu>8g4p5U{nWi>Xc<>7*^FsHxAdGANUpmK`3TDylBHc&T5f6RQm={HuAGA}!Y`y0v>S"
    "PMmYBUa7hxAT2kgPce!stSN{nfh5`?r71?VpR9@~h9Jo%FdoFLgDq~TA2492q$VIJO(Y&8m@7@BqNqur0VV$?Ml7?Ox2SNaX|R7G;HIFcfULKy#UXmJq$~w2"
    "`l$J<_M-=>&o#xJoUA`JfvQX}yC_PirmoGiiL}ouNUU2j9jei+87UQ>qpPW`H5Co2NSXz$@FS2jw=%*kY^npSQnWpsNvpS}Bdo+AN}b89)}>6PUL|&#ZZ>$W"
    "XB@9FFQi{2q%uvbFOqMYORl)Ef2oHt;HkHuZ!l1;45-4EL#kq{;wUP&6qz_E@FWK)EhsH1MWy>8NVgL#P^bW`0;<a+eJBGc`84k+5~6M-h@^`igQa-2q$O@K"
    "Iv|RmGO0tgETPV$9x-sM5hRbR5T-9C%_9P=IH)ouf;8W&swi5iVzjU%60d5kR;bvi7ah!}q@hf-bgOx(Pn<FzFRdB0bu+Uk7ZY|Yny3vfcdXx};;>>XKD4(e"
    "&aUG%RVg45fUL<W$Eg{wfEik>pC~e&xgn7=MmB4)3a5T38@LrIJgI7@#VAp$QYlQS=pvo83ahH7TCK>i)h44YbEyHTi8l8sl^$iN>a{<y<Eb_<nJ29!bFS5^"
    "rzer1cC7WLVjg$2o~c19;GVZB(JWA{Rj|LTAh;SYY@x=a_ol?G!Kb>VSvOj&U?|h6%$lF1NF`vmT$v0uMy3+0@gyp>R3;Iu>nM38m!zU4!=#cRC#p!Nx1!l5"
    "bfTK9`>ar{rm|VJfwvf@|Ep-6HLNoxYo#Q&!K~A%6sa&IcPp>FjK8f3L#Zz~u_oX>M;=$Ij;x}*h`!0Jtgn+l;3?h-S{yPhs3*m!{wX3KfT>odH6UR=H9i5n"
    "yCKD_&%w1Qu_5f5dZ@!B0jZd(ijmO4-KAr#`a4}H0HcmN<0q@Ai?$1!U7|iEpSfbbVI*WSSDlC)B|XC-aVX}dq9=+OFQuxm{HfHe^duE2m!s{h$iQZ*CcIG_"
    "&??O%x+m?a=Bc%(D7_9P8LKEHR2}Ikmnr|fG_6B91g)Vf-5vA7pQse8b2+@Kyeki;0jdC~RV6qfxvH0}(LiIPBPAB9n8Q6krM=`SDXL8*3MLdL-zbB`c%?iX"
    "Mkmgx<*MqopEsf;jVDyQx+kNzE-8AU9xocVL^%zxS3LK)rKt2JVJpBU8k)1JM=W(Lo}xM_3?quV{I=aZkEL*;G(7Jo->p}x9Gj*p)GN~;W2xpl-4~>(8N48-"
    "vL@lWV;YpGlf0QAIi-uFE<K7ox~GM>QK=~@HY}4Vj4D|v4Ik93{-)bI%Pg%cm8Kvg-Yg>|o;U}s5ip1s?kp&%9H*J7!zG`mgSNjI7pF9+MyW9^wIFUecBy}{"
    "-J_0+%OR^gT&PH<ez+m4MyjMB04zKu^{CCL!mFSh-MIRsW~dOPggkV)Ejg5?^_tfthNX-aIHD;&m#qRNVIsn#^PgrjjIl+hgR8ME{gy7W^{J4kuC9EPs3syG"
    "uQ3m<%ci>}L@8G+QLO^4ilq0brmbG7!Ki7d?XXNKHmDOQx-JJNlO%qi^C2%MYbfNUF0G5PNvLck7c?8GXr>LS@2k$L4Y1*fZK>U;ATnsN46JFdWhm7uS24G("
    "?kn%Ah$%;^hM#k`eUcR?4y}Tme;?4F(yUme&@WZ7QY$;0*{uw#=_r;Yx-t|gB`j>D@2Jr%s;RjyAgaT!z^o@O>!=bbCn-m*$gpm$b|hvdtt#E5$DTK+U!@+b"
    "qA}4UO0C4Guq;-wwJf}y#G?tQtgDhK`5@6S2BHBbo27*#=&$!T?XeE5W+<tse<e;aGN{ukS|%Ylx-?dt?63#8a-gXkktyw^qO20IQ>qxI$Eww=$EPc?b)vel"
    "zo|{Dg*lWTSf+z0M<mlKf-K!Ah^yW*x1Eiwv^D&)Agsc$XQ&#X>o8@i%Aqc%9yAZUfukcX^sXPOqO|d?lB-WDLake<OQ=k|h^3|}!K!pAt}I)uz&4y0_NxpY"
    "o2bX5-J=jD+^E&5$2!-no~VMV#jIGV1fj_>EiD|fl_sO7m8wcMl&21@Y%toHdZ-mB&8QhDUndZy+NtCxytdmSSdUMnk2PhsQ8j<4<*S(_F|E}oK_VtL9ihvt"
    "W+~{9w<q^81R;%*QKot_o1;)Ot0y;|u&BZ>#;W=z%CjRZpr#<KU!X6nCoEO31*vW*WGptN6QOag)e}Co%c<cdV5<lu87veh$E^Pvo*WdTS1Kg8#iJu8)idm{"
    "$SjXD#up$dWi`%?)eXR?O|ibX1)l>jT`K=5k1hPKfGI|#0jaZ?L?-*Tqo!@5e4Pa;#j60ST`RPw*0UQdou!wk0I7JW&?bT>EH%j~BN`DU;Gq2(^{X<m11U74"
    "j+XYUpq_&$-XJfq6(+i?pcz3dk}1@r9W5lH#i;A5UME?tvMKkMAgw$clOt)J(kK+Fgs38`UMXI%Z!GAh52&!1z@t{W>p2uC!lQFHAg9(ho+_KDm#}NT(Y%=|"
    "(W+}aHlr4&38-HvD<zek9j8De<0-tFfv7DycQ}K%!6PRwbh#0!*(Yrv_9&2u(x@-6DJ<=`s3**)Q89-vdL!yKB&KO32Rk<@Y9RBgdbkF=xFr@ml`A?WSgL;@"
    "F)EA}f~p^yY^+-^RjAe}W+FSObF7pqSiQt53cZIj1u2-UD2=x%!Jnn9ohaok)gn!*Y9~RhqbcsW#;lz@Eh|<hMW=kaWvOYf=CCL#5U!dhNv8Rwyr}yq=9%Cr"
    "<2VE?ge?fFgfauNOuVZlN~n~ju^EC9D=1aE$Sks>tEdm6oEb-*jkyyh)Ta%b)T=SC6sVD@EUz{-!z`Vsr>nfSA}BH}GA!~enJ7`I1*zF7lZ}|EwJ5!?c(lQ|"
    "VkXika4j^X1t1oz`zVhd<EzA^*P@j*AFBhXC9_kn1gTS|%AE75VYKIzsHr<F7PL^Xp{qKrxDYKMa<qA@*CZCKLz{G_$0~rZt0kW*V<FohbSbf!+pw3ct+K|j"
    "FD1>OuAyEjET{t-XfSc82`ri@4XA3RJtCtp=&Zo6=c!98UZP~Rt|&gMNU{{Ho}RQN?4@(5svxeI3nhjs5Vm%wWF$`{?l6S0lr!rnUnnE38zlat$0h-sS*<Rt"
    "E23;C!<9Cu!n~6yDy&AkSfpsR@T<S9K(Kx_#xQ2A4K0VXPofbgY^W6|M6GF|yr_ezIw8<0Q6*_ApSJfnb1Zr&cQn8ve5E-k)F=!rCM*-J1ftEfk11HF^tDT+"
    "r6+;3<EtF1i@Ld-0H|dntu;e9E1vqgDy6}w@TF0#ASjtEBBF1CLZs$3+$mh9<RvI5-K3PN<uFyOW;ZFYFeqoL=qt{oy(ncM;;wxk#--#Y8l|2rQlk_%Atj!-"
    "#;9l|QYJ+<CKKi*vbrpzNv(|~%%q>O6eu*PR;(|qYP8UylBq1J(>95@Y&PPnfG1|GQ><hl|0!uWpDA6e;;fk%z?|2qG&GK@r<x2ll%vWu7^Bpx;H+&h@~?^~"
    "p0+(H?W!`LsVL1KmLfT=LMON=h^1Vt0w@wLO)(<4o}M+OYO%qYx~MFsI~?Ark(vJ<3M#6hl&rv_<u!V*2_wrifhg3gl{Jkht0-HkC9ylWJt)93ZKQ3gbgp`?"
    "b)kAFcqYWEDjYnw`W^JFI;f?nUYn*T*Bwc!Be?{m{3+9`#1%3pQ7ZhUgEn=n&!{;k7$<$E1R77Yo2sreQ><2~jGzjsoGJaRgf;3ZVXWIA04Cuae5nQ`Bq467"
    "_^*E_38PjKp|X}Fysu4_+pKUV{U)R)LMc12#;fcba4AhJjH?W}&^kCG#;ABSW3Z();38%st*@%K0I=;XVYjq6qa>@Sm?<5oP^!=y#jS0r?4|6hj3ya9QZnka"
    "KdkL37`XN+O(=;fm8*WN6DWZk9v$$sDWvEa6FF5O<{?BoQ>>pNWj4^I|0VgW*0cMtS}6ZEAgh_7l{k&9GpSr5?yB*s!kkE;!zNWEzbLGva3Cflu(n5}9K4-0"
    "TAvK8UZ#8`C8{KyV!G!b&nbl_J|h3DWULarzO1q}6{+8<yr${4&8zRMLNu|i-X{F0grXHAuPeqV7AfDFbu(|QIw(7&k+!Zh!?-u7b*jFnh^qjrWt(TXjH=-%"
    "q@sAIuBZ<+aIzXG45$OMN2&+7F(ua;I;WX7RXL2VCooa6HmHRw$EYqTnHYkt*C&>!oG3CO`X(N*DYbtzS0?QjfH}3S^R3IN&?gBednJ-67aSfmjH;%o)GPC-"
    "n5*KdC8!;$(YUFr4z1iQ`Y#ipkSGVUfv74fIy6DA6(W-+UXXGq@hMTXBc?^E#j35R=PdIdlQ*9!tSl_3mn{Dv8>rtZhb4X{<*vo6rKUO@u^dW@$tIyS#F#3!"
    "1tpIvswnI;{;O)NLbNrhS*(7icqR~_H>}sJnj426eWN%g;U!|N4mrrI5;#t#45pK(i>(Hx5G1fOIH`V}^(dE>JfG(@UbuuPKd61R=NWw|;Gra`I;)Z}!>Yrp"
    "p)w$~`W;#;hAg_G@TuXh6Dh}~FRDhUY9(j2F|3iVP8d0*o;b^<pRA#y^`hb{x2l(|<g1V_p&4PSVzIZasjXG7BdR;6+qFd@467L}J19M^F{NxOey!-8CbM<0"
    "iKL^dLalz8@+s-C`KhQXbgeccV5fGde<hPCPA^ii38yn9@2&QwOeyUiL$u|r3L|5vO_c#GIF~mz&#Q8@&#0*<fhrm}p(EU)9JW~<HzY5uq$WwC0<4&!=d0kA"
    "%`Tg(1Elhx@HUsJO*LAk#H(1M%&OKQ4yf=dv!EEG<fyW${H!4<O2OBv!>Ne8q#^XI|0Z4$FRnQ`q$*;pm^NFq8mfY!`6eGC1E=99)uM$A-KSS89-dUTy0dsU"
    "b0qL6GA?K-kfp|<iKYK6a3*}P@F}mk9I7`VTexJaE*XBbR-!ztCB9H60;Mgh#xzYiZ>V#<fTMSoKCqpr@GCy1qo{nTt0|2&z@}O!^Ptfvp`_T9?YYaW_c%hE"
    "Z6Gu$rKP2wgp~TI8NBZxwhY-ONu$1|v7N*)R;)9+9IZmBb)rf&t)c0$z`Dn(X|0Q(AgJ3T0w6oBR3>~Jtg$qyW2{yxVK~IO;;9~}o2t;KwW-sh&jqKmkf^Du"
    "d?%ABo2WZ2a-cP$uqDE(T$qlUm=#7S5wB^iv9154X)rG+o~VH+Cn?*iy{ToY0w!&wr73l&W2k_iT`_zscPDeKj0;d8QLOo>hMmtSvZhb4Iju9T^(Ct)kgNu#"
    "iX<!%k*q+hnXDPB`y7BA7b{J!I3Sah)*dXWK`@@I(yaZdccTI&Dx~zQ8K*9+yd=h|%p5l+5wYT<Z!CVNT_BXIp`-AtnIprgzbS=*jU~0Jimg>4>#UHcx2x-^"
    "=%!b!cA&VI0;o}}RVodp9i~Qz(HcppjV7}u9;Pa+&oGW3?5y9YgPG_oCMDmgRvE9Vw5y>YN~l+`DXcW0)2bpXST5BlW+(_IZK!jg*e%znXe!*P$}3_m$0|rD"
    "uB4JJa--@i2pdSN94XDKKOg8Saw)AQ7b+L4Bq}zd_#qgraxA+kHz^k?11yQH4lFq;n<OZx7c4#`|EX~;38?j~9<4<xT_^ypH!M`BZk%td7OvbT04rjwhbvnm"
    "ASpa3KBcQ9#4etsII9h)e=I?*@+<?Y%OQF!Tci@LOCX)0q^yf9nkDEZ0VxP9eIg($|ExHv{VKGrttHH;fhaqp(X7g%>neLIXDg?udM$P;4lFCIX02(d?IUk2"
    "Pbi!$0IKmFAgV5{?yR1we5gFEsU%q~@hM2I&@70n4XdNBzA8K_?yD^<NGVkvODtfmI-cIEQ>r2-c&3@Ed8^DP;;jj)R4qTJ60IkxU#O!jnXIRi5G-#bQ!1^M"
    "uBmIIdaDH)(3Bgan5um%hAFnJBCWA0St~THPb&H)#-oy|@+zhvd!{ceCL#^11Ew9Uo~BkN*QsPI=BV?fFr~(+T{I-H>n#YYiK(h22e&+$b+68<0GgRGD<YPs"
    "Jgwz2$`*E~%cy}hT^^;P$gB~qGOaNh`7fKEiK%s^>8ir05hNWb0IY}@9wD_VPpZHuo+zWBMXo!wEw2WhHmZHB7%sMx7cHwL#4r#hJfyIy0<i!q60KsX=An+N"
    "7Oioi!nS=WuA$Db*C~-GeJz=&eKa>HnX8_nEHb&PMXhkPC9B%0Ww$rD!YR|K^`~pBTcf5r2P>kl4zM<)XfnJYc_+U$psTtp>=orQ;jCjOuCC{_E~b()i=mzu"
    "V<aIaOtIsvb*Z(fh_QaCVyiJF*{oBu125*M)hS{q461sa)~u{6ZzDx3DXpQV!w|75DyX?F9i4Y8q@GMC1DREvai=pXOD!j^^AuGi;ii2bGp&7`w=6=c;;dM%"
    "%q&W#)uqWR2r4Nl3ZROmr>X%cYAjzR@tRF6?JSz27pzGvi77#(eX0;5Zj}`xuqo`ON~B;a!X}F;tEoeo<(jZ6nJ9jr)2J6Lg{-S644!SLk1Vn$3MwI>p{wvB"
    "BpQn@!mR}?y{U;O=pU1+o+jlbEGWjL2dRdnu&U0iWi03_aVgC#+oi^<z$C;ePnIeqjj61p>m=<eKboK`ETyI$#jIJZVJaLS9+{}BC9RvOC9cURjH#`sld4Uv"
    "hOJ1h-mdkc#IDSzizg4L|FxAVhA9xN%aKAP#Gw(bVy`zQ;ue0dS}{*IRVmsgA**+-Xt5hK1v9RsAs})n7`4TzA}k9l*sN2oKCaU>U#y;|oGCag<0=QRSgo9_"
    "N2YBk>MRed#;d!oJGL1&52-M$EU?6*FElkG{FPTM@2i|Ffh#Pn6RWGF_N){tg)A?mQYxgYBC5(ST&zy4WF%A{`ylhB6{3I~2(A4pIHQK8XCBEZJf*s<39S^X"
    "Oe91oPO3^O$f@}zW2w-q)F=xn=_r$^-zQHhr>&eT)GRrnFRbsQwI^(>%dNgDQ>}KbU#d1NUain0`76*Ym#!D73^4Pdj4>~;?yI}7Nwn3kVKZH&5w2^iQZVAK"
    ";HU^RQm-7YGpLL(VkNPzFecQdT&V>w*)F`XQ7A;Sd?C55*B$V)a<Mz4bE|W$>aEVKDXem`k+0B|Wv{5D39w4Al(HKp$f&}vk249dQ;n9WQLy})nkr|luBc?K"
    "@+yp}$|&ZmyQ@T`J}h0OC7I2q8X_qr04blS9IW%F$t=Dr0<C7P+bn#iH>`RbNvL6{%c}^g7p@4bNhq3??yE*AIxM9f9IR3#wkmicxgkoXqAg#gMJdK9XfEWU"
    "2cCl?kfk!E0<B#p)-F0O%B!BP<)=0z{U=2xp{$%Klq^ZDoFvMRB`yuCY%EcxC8GYVcqSsPJR};drY+2?PA7G(CassL0j#<tbFEyg^_oYg1r#%!J}fbxiLIa`"
    "I4m)$%d5Z`4lL*_pr|vc*r$OgDl4L?d@OFMZK^e-n=F&2rJW<KIv#teJt{D(nIV6ni>FvD!>Hh-rL2;VKN<}yu_+?0&M-EuA0DMA<Sq-X+%3tb=cR3_BPQdf"
    "DXR6G$SYN)6eB(+*&;(BpsRW)nJXDCU#M^%{-znOXRThUwj_d}94mgULngDVC!}g6JE)Vb6e}DkD5_{EFsq5EpRMRAWSog8_^CLiAS-vQE186*cB+UW_avE;"
    "z@ek1Z!46p>zl45X0J4^2e6W<4lxXw)2!++Brba?Z=$8P@T6*~)imxbc(VbjOs6lW%_%jgX0i;erZeI)U^aE4<*QsU8mUkzaHs^WGOmxS;HkVZYpANJjI2%^"
    "wWM3FXD&vq%_zC7m$)vnSC%ZU`lbA|P_<OB7p+Akmah)3jxgb^vafitk*-Clo3($f&Y`g>+OHO^9w`T`9j~RWoe^uUUo8?bZLj>V`l@KG?W}~b#;O~zqOj+)"
    "5;N1Mld1$WO|2`d`=(7Xv>?i@ZmZas;~#UiK&ZDT=cgv9dM_=lr=)hQWiTo+c&dyj|ETLU3NY><zNsg!*R5-;R44=~gsaP|GOOq;B&>QYeWwYkHl@I=tD=yk"
    "_8=RrOQ=4hW~{rf1*!8Zt|%_7)S$N_Od_Kw*{lnxgqemXmMpBS-<UzI0i$TGv#y3GKd98KIiOpaKr06=(v~!<FC+`62ctBh{w!rGqa_P1vZ>>y^Q5&Zo}hlM"
    "yP06H_$k98WHyj6XRZRSW3yJO+AYegDyhpdN+&!SV6ezBNV7qzV>BnIt*#TWsjdR4$)?{b(kjTQ4K1lLS-AR=sjUbu7ap{!;h+$*!k`kY`mCj<>#PE_4yf-Y"
    "V6XzHoH9$Y?lPvZIkJJbhM|J5y|9n3UNG1xnW<T*7a@GC)ve{Qild*c)U7Wj#i(YkgEaS_{;l>f^DYjl6|4=m9IbqsY^TbwQ!=9*fUMQ1CakMARV)V~<1HYx"
    "E3&F6Z!Sl<Y#X1cwknpWgeFobd!wH&<EW@9G$vgr$f0ha)Ua`@Xs;EhBel)5@hHU`GOi1)3o!XC{3+=eY^*<+39Y3oe3|Af9W8SvC@ggud@E<BZ7GSZIjj#W"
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
    "W2kN!@+zz%U?m!;lPrN0=^(QvwkGDO7A~2n%^ugHX|MOFW~v>jsIXu#%dE+%NGB1nrLRw_6RJEWx2<cg!>fd_7^SGLH?dbHc&Cl9WvL4(E3j26$*jk*CK;2n"
    "t~DjECM*oMM3{Z96Rz1P?yiQWm89G;^r$PeeW#TisTg>l$gvTrOfL$lVybYk9jry5?y%G;JheM6nynwLZ?HtJPq0d{MY6CpldeCQyfNY&_nmRE7bVat=_W(1"
    "La-*TW3T|Q60SI~f+yOjh^+9fO|1+nNG@TlE3!zblCe^+Kq;5FyrjddXRNX<gP>Bb(y1FV4zJKN*sPVPsI4ffud&xE&8`Tr;;?P0gRIP{dMfcUh_a0-pCqNL"
    "=%od)O)oFBIjfenWu{Q7i7<R5A~3h7KAaadJ}+k;<*I$QX|2ko>n^URXQ-<vh^>4rFtfg^)v^Gwwj=B?a5t%{gRx9Bys)h+0<G$)0VZp#KP+#UxUY0I6(D!1"
    "Ww8e-5VBmMpCI%k`m#4JNT=%~R;nE~lec*zZ>H(3Jr(M!K`Cr0!!7ErU#dea6)a9Bn4};d)u9nAx-QEsB&X9X44$2+jU>US_N?Zq45?Zz_bC=3Eh;T74l0tY"
    "ajABsou=EVJu3Do0vwzyxgukT>L_k1T&m(A3M)~hBBdQ49GG&f<g4E$og+OROe=IO3now`BP=ngQz$j5&nVX@9xgMh;jNJ(VJn@cFDS|>IV?6PJ|{7)t19EI"
    "Yb?i}dn+6uuBslT|Ef(Wf~cV;`YJV{B(6}aTd0+-v8hX<K`R|02&$Q;gP@tBX{djyl&GeyyCJBcCM&k4jw!1p0jxo*D<r8Y$)%_&G#>vRn68$n)v7M8=O?16"
    "Q5?7-el+T^pR72vC$1GMKQd~taI0gmn5-(PIk7vjldsJ#60vZr^fK-&`?Zv;Bc@56K(7n6A*=JK1RZ5A88RWJccrN^CaL+XYp9p2C9Uu%#w9_i8!WvtX(_WQ"
    "pCx0j6|PXNy{9g&7B$_pBP)X{5+x`!eX)PAda#Hn$d$jQiXam!@*oGOA0_T3d@3BN!J?ffP^`JD;U|Btw4&A@w<mC?*C!w#wybTfE-1k#<DhRPU@9>rAE{HQ"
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
    "aIyWCXEr~i4!H@jwX6ZFkgi^=>b43h2dW`77qsmyHYjv7cO}1|$1}SyPPE&yV;8ij;HxUPwYJ72Y@xd@IJnHL`LJp@HJ`64UZ6O%PpOQpsHVWM7OS%|H7l;H"
    "POda6$EngMvaB#9%eC9E3aJnveysGKzq6dIW129hWULRV=BWrG7N3|bP_62rJ)xtd6DAof2C7%A-zxAXn5XX>94uWc+#@|FH>@`#r=jnp%ATaHGAxv-i>m`1"
    "Tq_8iE+i=|o28<v*e6G#9->yQ11ayS1S}4w6e$86wyZy+B(7Zqsw7h)lPxc(kgT~R_^D~E52XVoDXhk-u&T<edMv9cJ*p?J9xQ<-JEH5Z1*|-({U(epl%I?!"
    "x)eGrsHd!|N*GtFh^!{9Fey+hyQ15tX(x^-4y-{WYM>J+|0sQ^lBR>J1fUY9T_~8W!LDj5d!_KFsjTuSJu4@m_N!{EQ7o3MPN5Q~PNga-@-0s#$sduS6eu30"
    "yRJ8{tR@7hQnb{p0Hh!%h^3M!xvZ9`2_$f?HZiWRL9x~|p{G9~9;;+A2`Ch;(<Nt|L?m`Cp)m}wz_3=dT{T%K>n~a;>Z(jDhO!MZETX2Ye6C6<N}~O=@hVU!"
    "yse9;AG3+1rKvX{s-i$HaV15ohOAjGw71eNJgQ@-)T1J-A1x;)C@XoYq^?^m=b1ewE~?O}lP9V(qoACmiz(qN6P@KHwydR`gesP-Lo3dxo~qs_6e}sJ1+7)C"
    "dMtUQPAcuEydHg^0j%7qRjp#IJFAtfeW{Bh3ZyKn<Q|D3e<lp54=m!Tsi%LceJjo@)u_KD;-nFr*(dTNIIbit9icC%zN&O7k|`XhFr?zFR4jxi5~|QFzL+&5"
    "Vk#dkkSS=bfGkg-f1W-b+nqeD60K#b=__ics3%<$n<uI)q9>)6-z#k_ZH<7chOLVvYp5TkBC01TZ7lsHxFysi=&f-p>#3=&2c>tdd#v`Y!y$g9EUQo_1*|tL"
    "yscfSKCT0?O0)<ueXv%lsj394q@}8`5U)b8AsHa5AR+cHBCXb{wXv8mQZEdyVXiB%@2#M&zAFB)kgnvjtuTqOm#s~)y{$g0j;tFlr73)>5TeH`)2aQj7_a)K"
    "1t==17Ol0Rl%$EPf+bie$EfI~Q>?Z!x*Q9wp{|ImL#?1I-lC?cQ>q9mQLUFLbuDx%5~+forKkg?gRQZy<fq50WUPd)q^N?604waOB`1BP$|*x9ODUYJS1jVI"
    "WGs{@swh?&3Zy_Rhblm+dZ}!z_^fFxk{}Nv`m9Tz<E+;#{-1`VJt`%mE++sZ0IIhjHL9f=Uaavb7!p)04=hQoyCPPkm#Ijfl&pa+nx*!qwj{4DD<^rV{UkE3"
    "wWmv<h9_vQ8z>K`E3K!je64>eSS_tA0j_YLF{yv86C$uH7c40*;jEo3*{&z0N32sS6|0!64X&*tz^qLk6RJQYAFTSR1uO@yq9q`$D6Z8dtE`nKG%5fprl)`^"
    "0x5y8_q0c`Q>;C?j;)@onx|l-IVdA5f~5elpRawbova!tL8|&G<F>UXqc3?Q*rMsDPOh{vTc<Cs%CLSTbTkOBsj9)X{i>5IP_bbzoUBT!e;voNL8>$)7$l7*"
    "XBo37o*KWbeXmoeq_DrVNF++ABCOl2{4~@oD5K-8Kq<~A04%#HZ7VA)$EC`kQzXr<Y$qoy5vR^4g(7sShN^)rp{-A>Eh_4$l&TdXhAU4bLaYa@%cgayTcN?G"
    "@Tw!3mn;<|)2&Y`#4I`_C?+c`{3#?X-z$HrCoT-9QLZu_0VOXcS}evUDlQDEO)JtH`lu-)dMtaM?Wg~(?5qDI*Qgk+$|%Q?4kEXx{VKtyup&vW%N>6iw;5il"
    "imidDpr<IQ3aX?jU??H3>>@WIcP)x5ACS(fOs74ocB1mD1FC;5zbTF`AuMVt`7CBFg(mbVmMFHS`X^$g3M}d+YOF9Quc+{?&!+pR=q;$MS*@{|I-^x34yny7"
    "O)DKND4CC|iY8<$tgEIcxhWE?n5xw#AFR!$4XT2tldU2wt1C*PGbppIznh_|xul+_c`N>_@0x)u#;Veo7o@|ht);mj0xX;^4wUCCf+@o-0<P{UUz$p%S}R(p"
    "lbiG@uP1$~K&&Sxt*F~06D}(#k02tc9V#y_@u|)u9;^+lAuzZe_c5NL!>^RFGr0e=2C(?6y(fb+45a3YU#{z|#is+W)-c<qL!^nYA1cP23#_j(>oVr8ydv%?"
    "<+uGQ46iFNX`=0+>8BYghaDoWOQnvpP_0(B!5U+$E3oCFWG|tt)u`F2)V0?qM6r9Wf2_VVMzx8pni>Hh!K}NeiZ6bz>M|LyMzNNmaV)c}0VaSc8>;FyQnynq"
    "I<T9u5UxqA%r7xD{;KMqNvY&0sjpk9rLgj+{wnb-^rm&310@AJjIC&^Ij97+nxK#=JFFG3-lJe8+O4uD+N-A!UabtGt*tODvm}ct!ygbTXs&NGaJ1<ZkgfJB"
    "yeqLR8K=6W@t4f4pA`Hl#u}EXNiAiqv81%8i5vzYaHJclXRJgcjjJ;(J1AkUS1GwHo~`IC@~p%vLMaO?wIK<cuc^MNnksE8Nu+?Sc`JLYAS_!SBpyv9(j;-L"
    "6_}wcYNgdHCMrxU)2mP`t|c)nzA5q+qNsr;@+_RBJ+A++qpY5yVzG^|II$<KMJ+@okSMFL$R-Z9pt4P{W3XGR1Fj*i(6O>G>aU)yoh#?8;HZKx4kuNqN~n~y"
    "i>;und?~-R{ih3`dy@$=Y^~WL$*hs9%B(dn4=3^*bguX#6{<b1L90=y6R(^vCapXvy|AsM6{>@)Qmjg?(5)vRjH6sE@vGn_W1~hb)ht0O;V5IMt0kVQg(<V6"
    "Agj>|mmD^w;VdyKcdS|~B_y$^KdtYqVJq=1EU0!G&MOxx0j}IEjig4Su&aZpxhjLKNt6Vr<t%2XJT6WoS|(wx_oJ4eEG!YKMyZx8EG)pO`Jvz|{i_BnT`4%6"
    "(Jf-Fpeq0><0<edB`FD`KPpBkXsQh)$|ydqp{bWAKc+yeJ*?5IIF&XU_$igHy(fb$)2TSCP$N~SAQ*=nFD`ANVW<Kt{VDGx>n&*~^rcoTpD9l(4z2H^87`+M"
    "-Ky**jiyhmovU`NJFT@XW~)Of7$a+`LoR?VxT-0lASq$3;4e;{Y^K_+bF7D|q_7>Cg(;q_;;L{dLM%nH>#AF?n5mAduoo#MUofkbjjnQ{sj-(Z-6^!NF0*YR"
    "2q*`r)+->isUC8zT%LS0hOAO711Ie)e<Cikc&L)9JCP3?JF>zmaUvJ2EU|SikEG<PT&$5e^0F;2G%U=eo2P=ThpFGAjxX1r8mWAp;3pX<zAk+%mn`h9UZTdT"
    "&#Zr~mz;DTQKHtbhAE;V3#U&k`YZD&7OT%Jx~OiZil{ZMaVa>kzaUaA+a?+x|EglE1S{1n7pya>KrQAdU?wyu>?a4Q&!?0maHRbxEvG#rC95$gBrlgKR4u3&"
    "?WMt}d?3=SpCN87sj0^+U#YJtwx?q)LMc3}5~?Sz$0ipoXqo{jw;#Nu(JNsf8Xf^DIxQNhrlq&5fh`!PwkOXl&@G}NBdqc&ub!7J2`hIhsw#LWgC{toaVT*t"
    "t}5B7ZY$89elCtE6|HG4{3tvqzN9#=nT`l3oGr#K_9jHFIih$e;;06ztQ;k&g(UZ@EF;<~P^V8IRx8S)T_7~9grVUlf2{c?Bd9E<rYt}uy(v7ZCo1zF!Yf`V"
    "ldKG=+^qg6?W8@dH6wbg`z$W2Z6sJKP_3aXEGAm1oUO_zeW?H{$|_tcKPU~Ym@C?>lpORXZYSp%W-K_YNvxSIN-AEiIjz4dX)Tc^`>g#Zq^Jd~dL^r;(ke!*"
    "_^WEF2(6<oKN&zIc`VK?Ii4=8AS@Ow{3eI3UM$C~V5iwC44X_T&ZWGb{VA2Kyep5WqAr}AX`&CQI;g`epBrqgz9xq&-YZ)rL9E%RE2LAcEgK^s$E`>x7cA?X"
    "BrZs-D5|xef~V*vte_Jr*d`DxRVl?4MJGWbV=99tfG6^t=N@t`e=I2~A**gI{;UTqpCoLn<fJMss3=*izNaKCHm)HkY$i;q#HE+5R;~CeI4p3aMJB``Kq&;Q"
    "g{Ob5rz$8XU8Ard#RoPmfvXlD?UZD!KqG6Q{;ZuRWGovlyeYk{8!MYE$*e6arLM&&i=WvjE)}7yr!B}Bm<{WziYc2bo~UmpJggZk7Nv@&FDTt8g{Vm)!l#d}"
    "aI9{sSE&dtQj~@xdMQ4v@1))<37N&NeXWe0gD1@@My7$R`J}fk%dDsz)uPuX%`8J9nI+Aw_a??7cB%QO9Vl#{rWJylSS{x&`>4XLlej&u$Ser1pRN8c6E0S<"
    "?WifVW3I)i*)d@+3a`7WtflL%fv@Q%AF!S#>@IV#x3hDvwy}t>PpxCF1fxAIZLU$Sjjo`uR<Jy*=A$haC8}ttfUIM$jF3vKS-2K7V6V!o0IY(r)HPhHE2liK"
    "HyHdVJ}R;(;;Y;#)+mssl&nXqBrJBS(5liY11)JMb)Xro0V#JQHXZLJ-l3@}wJ1}nXeHk)T_Hu2*Qu^6@+fmH8!XJLEUKn0!YU9b=P8ycdn|&XsHtZrIvh8x"
    "1T5$#94N=8ZmU8n@2zi|w;zZpQmzS@v#LlY1R=zxkR^nyD4fcwbFPLic`Yj-zAEY~aHiy_Oe|-t(yiO91u1YS2PSE#bt2}hB`$%e{i?zcl`RD&D4^*qrX&I`"
    "+owh;zO7O&<SG-Px1(UHp{aSS{-tB6qO2OHM<j-y2dy5VC9PyEBct0a|EgH5JFX8a!K&e`-z9&mvZ^4fimJyfw~@7~W~e_bgRRdet}Ia}ZmkumnWWt>)U89T"
    "d@Syykr?Br<(ZrwVXImzMlFmj=OIb0|0tI&SE;)!!>m-Rtt<knpQMc~%_?E4_^8XM!mMYkkt!uBoFBL=h%H<z`Kw1Q3a3G;Yp9$ol9+>|1gP&X&Zzk*yR1Pi"
    "#jEk5=$HthpP-hk<t2P6=qPutI;I1!38?+2n5juCD6GsTWUNr7u_^wpF|0eQfvt@y3#qfIS*XRWt0c}L^`#7=_^h9(aHct~<tMl-6Q@-x@F>x&tt)0H39RfW"
    "AEB8TS1e{Ms3M4~>m22%zbRR+<ryw45+<}Ot1OzP!KdpfRx1fAc_<R4zOKEa${qr#NT^LL0Vj~DcCC3Vr7Wzbsi^Cxm?avbxhPC5jIE2M9i<Z{tt^KvQy~AP"
    "^D8c-Ya!~XuPN{>{1`MQTd3Qrnym}1zO0KWm#tSTWFcs+!<^x)i>)1~gsO!lpeOGs2CPCY$P?ir$SiUwi5Pb*cq6o>)2<sV->Q(R(kw$MUncvh;H&>EMX8Cb"
    "d##fy$SIsBCoX=jWhy}^9V(h4LoKQ$VkPJx9j$LF`K6kzF0P}iIxJ_c8mQhWcb>x{QXm%^2PvB@X(it*ASw)~?xX@H2d&bj-ly9t<*J0Jkt($*3awQaa2#4I"
    "ZLmNnQ!v}Htgt(=qOn0Ms<G0dDXFBWMXIy2mZH%msIRg$ho#RTO^Ky8#Im2VT%dxf0WK}HSfm`Sw5^J)$1uyRXECHT-Kx8$3$3jVQK(j~6e`%SoUEX%=_tFa"
    "X{vB52dt1KgRp|Ep0fBgy{?R=Q7w|R!l<yVHl{_a6r#$l!kxV-x1mBCTBLL+D59#ao-2#15w3YFD5ylIX)PwItsFP32Bp!g<|p+l2cs3Ju&HyaFs{xglBR&9"
    "Vk<Z!t0;gdJ*Vp!%`HZ%_^5uZ+Nysgsjb^6aVb(AyC8ooIIRvS=BG?5&M0K0f+S29PbnH8a;##ll`MOwO0Zz6q%Q-pD7C_}Yp@@&547H&RV}isHmIaA`L(5|"
    "v#+bPTdf|XbTnBo8Z3OML#-E{J+a8IEV$Pp^)k6Ai8BDMkF7hjGpGD1!6W>y->gusbShJ_iL8mN3a}3<5U}2?_aym<6E3eOcBdSyI;<-weXOysU$Gyi6R<$3"
    "QLF|nWiYiUXRd%QeWi9S3#!|#o3DnXEF2}ZSF2Z_2`SO0ax82rGba8m_n^tBl`M!X5+?qw;Ue2C*(su^buSkgv8<mdG$kLbR;@;^qb%$s1g6HS=c0}%LZ(kE"
    "G%PYKn=9cgqODsinI9LcrL9yME13hRE3NmfRITSEQXqjQq^@nOYN*ku79K33Q!H4mi6^in<tq0djwz6&5v`^y$EjN-DXAPCD5B`B87K;?o~e_p-l<loRw0=f"
    "a4hqyVyp$839Z~Ed7T)nkEy_{psvX%ot|y1Q>}ik_!>5(4JFzwudEFuVl1vIGAt&o{vnbi60az!D=o1smMNT?=PWKFr7iiWiY)`D#v~Rg^P=;nysXkC`YooZ"
    "h%E~r;;2L{Z<VE}bEIacN~K|{4=ght-KONJE}=gyYbPtH9WAG=GAm##5UG`^(W(C_NTvB7m8pH6ld88Ylc+u@O01VCVyvt#s;nC<c9@T@Af_rPN*wR4L@i;f"
    "^QTKHAsRoYr>q_+0xIUH<)vXK9;}+I_pQ{fqbD9IH>QN7Qz<X3`l@8C9<Ix&kEk)DSfhER<|~3MMy4JtC@r}vdL;iM_bk&KZK|!OuB}%e)~b4_;-<x_!mGm="
    "`=N3qB_s+Z|EiRwKcM`tCaoK+5~OLSbf%>urL2dnl%{Vb>!^<_@2oJTr>tYA)~zKd)~hWiQl~SjbE#vjeJuB?Po$?SKCC4vA}H>x1|+<vjiXYk`YZ;lR4R#_"
    "T_-{v_Zcp!>#Rd85GZgRwyYVev#MDk)TwwZVyt1P04402My#o<M4NZ0O|FKiRIQ4wArnw3q$(CJtgTcW`7BDQT&Yf}o*DnF4W-(qO(<R{btVF-=c`sFz${EC"
    "7^!M3yDU1X>8FpV^QNjNN-4^ywJN?VZ72vU-K-8DEu<wWQlJo>+^nOl`zl(dYbrb}0<7OBaVG#PF)Z>W4yc=}ZK_PJ6s<;~`YTc^IwTgPek_kDH>Vz`ksu(c"
    ";3R)7TPpRf+^M@OuO=j_11WW=2&{FkOsX_3qo|Coxh9hv(<;y^zaqn;SFZJ?6{<9)fUQBR2`v>QX`y*4s3eIk7A#|~8?AR4eyHClj4QDvAg!<;d8-_&mZ=x6"
    "M=9l~`YD1b`>PWl#HbFgyr~wcttv(-FDy$fK%sgrAFCIrH>=&OMzJQc(z3#-el+>7Z>=|_8LefwR<Pl)O{WhrP@h7rldrL{9wQK~h^hXgz_6(+RxTT=FtKN>"
    "vZ*wxO(>e4qpV`1bgo7x!=$*WcdjtBgeaml<e{ydnj_aB#;9$u^Q6<Gj5O;mzN^=+9;R=sh^3IEU9MawA1bA%F{hENvnWd}k1V?^yBrFqr72n{c&tS#0;o%z"
    "FRi(%*Q`gMs}lgK|0un#GNK5s{wy${pd{reFsuM9Ck<L8)~RqV%_%$>^CNGj1FeB6V<i+I{;HuW$SBw<6Df8k;jFl#t1RE8N-49Ryex#Qy((a-Mk2{7ZmdkI"
    "+O0sVBP&lW(4|MN<{ccX{vh!y(Iu%U1Sm48x-6Tl7OgZUI-~I=vnmp&J*Uhl-!0iCWF5_+PbQNhNTPtMKP;vz^r=y;xu#4cBN}onVXfe(_N`K`g(@Q@J|sM>"
    "sH$qIc`2%*2`#v!w=3){v@4%1e5@}i<&=FY>#GDU#VDe!%d7Y*eyRto?4)fi!YFzwAtYEWAtY-bEvR0s#V7tJxheG^;icpt1)Q6#k)Zh{L8(xzd?gaCODr0x"
    "K%fgOj4fa-A*~do^rm8{8mR56ZKyFSUo4*_8XUT+W3BL{wkEt5BBFq+fS}|aP%P%Ex~rL@LMCo3wJJ)B5heO8W~5uJNg#hK$15?Dn66W<v#A{^z@=s+(<Xzb"
    "_be)=F(|Deu&f87kr+!Tc`W!W<fVHi4W4_gIGy(=S*ZgoA*?#4SFUcBTdiQMB&ryv=AD!&LMiMay{Nma|DXvj#;FdcTdMS==%}A5pr5^`tf`ExmnSwYYN${w"
    ";;quDKOj>fv?-OU!<pKuL##|D<)w%yD=o1nwW=8_O`>M2k0N!gwW|@VKdoD+G%ofiQmcij395o8=c}A5iXgNgjU=V2keG}aMy_EdNvQ3U1S~@<1uBTBQ!H1l"
    "u&X($xUPsS4=76~S1co}%B15fZYxNjT%o_F1TA12&!Z(Kgf3R7VXbAX-zYVq?xF9fWGQ&3ey55mJg$f=^elNSIw_H>XDV7LORZ-o(IzFFO|4TL&6umK?y5;4"
    "3mllLiYqdzhN{x7ji*hm_o)gh4k$mavng~e6fL1C=B%A6xhwH2!mSXcy&|Kg_pJV=>zKP9$Ss#3jHL%EIIyv-p(e|(`Z7PKm#_`8ST3`z`>mm^XQdFZd@FjV"
    "?yeX$hqEXi*f86zQ?L4`AFa%>#IQ`W%BbwHk*%61=d%K-_OnqhV<Mlk)T=43!>=<VFRrt)o3PR{xv$8v+OjjTkS7c-g|JDpr5$E8_@kSwNUR+wk23184zkOy"
    "ovlnQNGO~uEG=%R5-5u+kt(?=1TF`x8mJ_wVku>;lB+?W>ZL2BGOYG0C?Sg}qozQta~+%}ur5j{<tRQWVJz&bPbmGY*s1NN;3dHx7OmK-2`ODF1S;X7qooS2"
    "94bOCT_*}I1Sim^ETLGWY@vZEQY$T~7OUy1MI}-$(;>1S94tR4ZZ){By{vJprZPAv{4`jk|Ec-1!7f{@4WJt_O0H(AH7yA*o-)KDPN-$AZ4o{(>aoJDy(>Pj"
    "<g#b10j%q+wXf2dupuz7BB}(fEvqB1s+1BjV5qLFC8pc1CNSNm#x1g{B`DS|k)>;{ysRy>5HU?4#3x0qH!AR}-zu!C+N3*|52%bQgPtv^XsINqX`@T4qnt>t"
    "FRZgI_926)1S~kLZJRSG^r$D3Dy?Cuj4T5#E-S^VTrF&=HY)TjFD+xOKdYcDs;$kWl%%kx*(qKr>@CbEyCFa<E}w#|C97H~*()cg%cG(!X(V!{xT>5eFf4p2"
    "Y#+NQVWXTY^CT`D&!xF6(<%L}9;&}5C!;H<IjWYf`KItDS1fs~F`xY<(XE1(&n>x|(k7=Z2&1K{j;j8w5TFPrJgknRgsjA>N1_ugC94r7Aga756{6}YO(vi!"
    "3Z{@KsI5dQjieeWAg;!%crB%$QKGD=XRWoU`=;J4?=6X}-5pjett~F1W+d;X%C6igPOOP3@T@#7)~ocCGp(VnR<32PS19bP=B+6w*($lM?IaK-&ZSzF9HcfO"
    "Wh`*1#h{KUP$FKawIs?TxS4mX(~Zz67OF-q=PG}${U*SndZ`GW*CU~<>noF~fGXE17^SNat*pYROC)Qk9HsatOfw>;B)Mm)(5WJ=YPB6I-?M(JdaalwQn9zK"
    "XQ}iqj;Y)$Q7&LK8nY=YNT34}&aD5q)wQsu%P%#npDK7LwXEYg-L1Z;{v}Vd&7%M%MI|M%7%jN2q7rH>Z5ue16fTOan5=muFS72h(XE}Nd8RJ0`Xl+F-Wu+z"
    "jF4QWfTEYGnyNRbwX9{SP%bT{*{YDN@TF6!Vl1a7bE&Z?p)JcNg`+Vk_N{lVODf}^)TG}lDl4|AmMASGh%G9duquoy@2AfznJuKGlPgA`6Qzx-lcm(D4=mIs"
    "I3&)cpee<xWgG1bs4Si-GNNOqW33}B#GGfNY%JcNaHYZ_2dKEL6{okQD5x?hnkbH~^Q3+h6Q<rE0;nIW-z68TjIE2L<SQev0<LtYhb;IfV5}A|Xek{h))o4!"
    "^C-2cprke}a4fefkFC6?C#KP<sVAnckR0o%D5|0-2php8#-+O~^(NY^Ijdr^f+`HD4lFXOhpoD*nklBM-KgZQj4Si5RIWy|EwLc5Ca~tLV>1`63n-m2NH$KU"
    "J*xzvnIrP9gfcd;>!`gcP^-EiFt5xlATnd35wET+r86O`gDz~dhOlX<gsm_zIh|uB4X01G;it~ADXy$6o2mh>k~0sl(y6<w%{3FM0jxl);HzXS0kN~MWUTod"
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
    "1g$78oi2T^v@+Hud90P8N2=qZsw@|w#VBSt<g>-B46-)1bt%WJ>Mxe4NG!3WjvxfBC$3gC-4qC{{wQFxinQsb$tUHs$*7wrOs)a0dahQjmZDLt;vVL*^Q8D3"
    "A*7wF$SfQo#xEC~|FlxA=cS`0$f<cXak6cy!>rmUWh~s6S0n_jnka`UKdvVs%_#(vT&LBfGA3WGC?Q}e(i+#QlB@qJWv1jCIISrxrz$Ee0IXlFb)5gLU#K4)"
    "o2!4P6fFm<-X61}#3#)ry{_Y^LMddVQK@mJWh5ji%Pi54^(iMTAS9EjV<gb1jjQ1$lP)KlJ0zT^q^tg_!zuqE#h_y;@T4QA&?=lQUoKoG$|`xQS1VbfE2xj7"
    "9I7!P%%;C6jVd*+t1FJIVX9EBJgVEN2c^BGI4d`)QL6T*0<2bzA}lK`H=)I>sjY4#%$!9lQ?83DDj_?cwygdt4WpPWQKLMnJEXTGmns9USE~ILYpbj)+==fh"
    "ttaNH*(^M)MI=cp2AS-sJSd~ASg1TL8LL{V`zOvP<DsLU0j;d8w4eekU@Km!t1K}qF)XX6h9b!z6Rnq~jjLWNL8Kn5qbPN)Zzpmkx~69=d8uQkkE%+Y2`)h^"
    "0WF3siYH&IX(i|+mo2g>h9#LJ?<;aE46386-yNK%uB=9@&oC;or7{MzIjNDbU@$SM6|<hOZmhnSZn7$`e=O;$e6TVoKcLDmA+QFiqnG=v?5b9_y0Vh6uBSY("
    "12nO)X|rZ92&^@&Sg~WXdnwqh)1@%BYON?TE3x$`7@>r!9<b}G;IA#8@U8Bu9V{-cYp)fs!>*vL38oaR`m4dIl`y=gp)SC%gsuXtU$uy?mMyWT6{315f--Ki"
    "=&-;oy{ZMJ@Gd#5>L*XJuplg`KC2fk=b@Ic%&+IR&6@wO{i?~P%by}1qNw{WMy;N%+Ng{uS}Q)bDXn*+a;#9RMko%ioF}iSX{u}};;jv-l$J>`bTgbQg&{R7"
    "D=4q5DWveO5UO{ydZhlU;3Z+O;i817uO}n0oUcK$hp22YGAAl1R;&ZGz^&M+)GN6pc&C%HVX%;|_pKB#aki<cQK}*|m?S~0fv}<}SgWk4E2xwmsi483w5}7a"
    "oG9t3b}f>wDkKps-7t?Wrj-Ass43?%(5eowldhkxM6B^CNhq)?maKLtaE|Jw+ATn%xv4fNGc3m|4<lM6-77n!-7Lzj(j)e)DXdnf#-|l3|0-fBwjK;85UEV4"
    "5-a4TC@AzT>ZJxH)Tbe$Y^<XtO0J(QB_@e1`>0Q*-yHF)WhX=^7%V`Wm#d1bhNR%8@ghQ|C>?H^k02i;w<@)$8!9&^;vpZYqo!`5tB}SnS)qcd-mLK~BrJ9;"
    "LnS9D11xGPM62{D8Y&hnNvI$lB&=K}@U2@VvZ;iu;HW{WiY#a@(k{rXb0l1%<SFKyfG$y>hN-Zlwx8sf94KO{SSSY}2`mY#AEpK-YOR5%!z=wON2&uO9W3Xl"
    "iJHxu*DCxY0<2ssPARx6A0`7Sw5{-_04wY)`JWA=@}zzxVyXloCo82U!W{6ckt%1W8m(-tY^N3{FsC}EZL19#KBbE)*Q>&oXsog*11g-Qa;#t}AgTTw6Q$!R"
    "11u0MJ12Xm0j|NMODMG{M5|6K2&}#=<0`N$X`+c3eXUTYXrMf+3a-?p>n4~g6sTsa<|Rg~LnT%ydn8IK9jU(}TPc042PfhxI;Nqhkf(jDpeqm;A*w|uMI4YV"
    "P^{!E3$3s$3#^JChbi-}?HwyDHzuGgogz`Jtf)C8+p4jtCM{+wwi=M3W2_h~H7UKQxGW?o`mTMdv!Dhd{wVb+cr5-Wtt`2uKc>4SI4Nqbw<QrIlqgpzPc6)="
    "UM;63fTi=N?X1C|XQ+58bRtqM?jkRwR4Ey*Pb6<DMIr$#HmWZx6RivvJ}WLJh$keh+pHj|CMeLURI2kQp{vasV<?574lR$U;VHT;V4U5n4kLb~v!WHLMk|x3"
    "?i*9BODx%)!>%l=BApZ>aUff(|E&3{*D2_#MXn_+z#H7Dyc%|@L95iB=BO~M_$y^9#w>}ZW~v4&W-X{I(yL>p->giktEugrEiRm{GA${qH65#|Cng%M<1BKW"
    "J}RUv%qfQ_Ocr*eVk4$5BP`jZaVg#_`zGHUwWgD$l&CSUe=^#xu_;Wjx~$Eq?yx?r=P19Qcpb1TnXF7E39sd~{H?PjlQDE8WU@l5#we|<<0_f6tFfCS!K*^D"
    "IkdT@Os*U`8>{duLn=|Syr-<FoTIC(r6^!A?xHU%#i(^F>98&+kFUI`G_JuYP@f&7)Glf<wm7pQz^o#kr7Xs*5U5osPNi@vl_DLc=_?c^{wh->GNmJ|iL6_#"
    "&m~VN+^zhn>X<GawxNV5pDdfHnym?`zo=}ifRWg$7b=D%wJE_YrLD54WfUAN6|2H2|Esi*vZUIo(WwtB;;dV&S*<FruPVH&I4*gpup&yX2(DiyHYpV>=&rD%"
    "XR5=k5~r>w8>!4Dc&HZ}zbAhv5-6ChcqUz@1|vl#rks2yk1P@>3#-$ix0}W!)+U>+r>lIfu_HAk3al2cfUGAZ<)Y*%ov3{$xvJo%V65`2^q`HYYbwU8=BR_6"
    "c$QtMmmvhD4Xw8*+@pypnIz(?XCntF5GEuigP)-+fv2jh?<s?@buSSxz^Fu~RHv=2;xU@A;jT%lL@g?+^r&VkhOTn2i7`j1#UlBu&aIZKKd<j6x+(vx12Cl|"
    "NVS}>@GJ_ob*{FmcdHI9Hy65~U@Imtx2mEn^CZNo>!@O>dY`Z*!!Mg2wz6iWLakV>eXtWTNiHjj<E|s3q_3MQhp|$pye)_@Mw!8<P^Y~mgfT%bwk1QY5ic68"
    "A+cesH6hHWAhOV|{<9J%7AgEJ*&SFl<1uxpcog-rPOPx0b}-7gxS7~39-$vE=A-^CwXXCsmn}6ZFs3T5J}vSqf3t!vSgg3L`JlV2oF}}hmLR&MvLwK$79hJP"
    "6{US7NT<lE#~FaAbE+9EETkMQLMU3U%Nd}m{;Ex@#G0S1lqWK-L#}(GZzBV$(4P*Xkg1U-#He*8bS!5oP%Tp)J*-|X=$L7!m$1$!3nct5q%3KzsVW69=A;ZG"
    "Ca5PWSS}tco~ynvD5G&I8Y^Zdu`j(Scd9`yI4tidnJs3pKPiqhH!Hj|hO7f4RxG0;c`zKW@HDib|Ez7GG_E-y4KWtCY_GVf;xQ1b@379XQLnA15;7|^YO=d5"
    "3N%l&Gp4>K4<*MiFDkUA-z$=`VJ}Cc)UC8H_$raD{j9qztE*BpGOX*d-LFC@ZX#1L`Xg2>V6DciEU71>I<C?=8m#59ud)N8&NbtwlQlQ1Q#mOyEjSl4@wKg@"
    "BB`b@cP!$q>a0vOGBgmYZZSTxAuVC53AW=l#H=qeu`@Qa3MzZGO0o2{*f3Nnk}+2-WHC3T1GZhVD=^+23@THx{IsF8tEv8?*sc68<gN!c4=)udx3@O4R4E;>"
    "Hn$`j4k)>(>oFQB1}hY$XDsZg1}^Nb11OuZbSyg}AfC9Uvnw1jbtd?w(5+`Dcpy3`tSMJ4#4m#^%po``5iqqauq7lK2PHKxKAmqd#3R<NqpGZ{;Vjgpajd+X"
    "VJea?l$|Lk4J4=`nyP9l4J`hknkEUYWgfJr^C>s0nkxsdcqIn9Xs}wi=_$P`ud|slv9dO}B_!y&n>O95538vy*tk+Tyrgxl<s;~-xH!J0MmH^_T{rluHZg}e"
    "sVM#}B`P4E?krU-8!q)NVXQHzQzqIY52y>V!l$68P^_gbps<=PODXp${G=x-@h;@51u8}wZy`G%<0n-xn5};}h%0%oYB4G>qAmR>xiPyiZ8JeJu{eP&*0<`V"
    "cdOYh=c$&dBd#wktT-XBnJV0{N3}<-%%KS}u{m!rWiCFbG$NUoxh+o|FRd;vge<Eo2r6T&5~h5uDkoqm_AH1i>Zl5?wI?Jf)F>dP+o|{}D=57s>a2Sw^ru~-"
    "d@9*5)Tj3=D5sGoVyp?TyQK3f-kxVDd#xoZ%_uS~<|Y-ZQKML>K#sR4p|1a|Vk$_f(JUORSS4$zP%HVbt0EOJ1gR&rIJlfQ1UN1=`ZsjBIyT9+m@3t<Qy#yn"
    "!lw#0dos7Rr>fpI)+Nj*g|m6PeYKF5IkFl!JTbF5J2;oIFDY{{(=mcJL9xcL2d$wjyQVHLW-@5CeYgg&2BxkuDyhD;fvi2NgER@67B!bG*D#o%F*Uv(Cpi<S"
    "WH7rf^D6VMiKrtlhpQ(sZ6$xPl`0e{38(|9Y^h--ZY*#uNhlC1m!w{&`znvA`6nhUYA)lcb}OeLULstrH?7btN~-9ld9213F(|XHqOLhB?Ix};GcDFBFe6Z="
    "z?=aq0wrS@5vEQneJPwFJ`&>`-5JOp#i&NB6D}GiktYJV3a9)z(KcNetT-2{w!GamgEW1&rYTObcd<gQB&XOm<}y(<*sT9EO0l#bJuv?@k1`sdbtu-fWv{q0"
    "bueEiAgNxW!KmLXWU7&;9jQOACZ#+lT`fo~C@pXtXeZ65RVbz|6eNGEc%7b{r>MxQQ=|{5F(z=We~Pavl_$rjk|yn@cO4a}>nuwrqpY&5{ifd_$g5<nji_#+"
    "vM4PmjjRJKDXMHNCn~8Oq%2k+<|mJ)LnolCk1zl#94Xo_|E2q^I5F=ndM++6wKmY2?KOollq)JPmaU(t;1wSzbS;0f?WPhfA2}Tsy|{BQwX(}4_o8$)^surn"
    "05X;^cd6Jl&7uP}SSUcZj;Il|cd1t^86;LQb-2Z=T&(9V7pqCQxvmMV+_U<zNW1^9cCqWBk|<`RDzWplSgmX>_N-tkKb@f~k1G)?(X4ASB%P-$ov3jvIxNK^"
    "3M>Mys;RK1$t7PU9U|r>bFqai$Ss1TRV+v`YZWH2ezPg5ekxF<&nyk3MlR>2rY>xzB_vL;D40Mh@~e`n$ft#}qcE_otSw2ZG$dcF0~<6TO`rCq;;9}U#jJL$"
    "a4N=|4y<%0aHOa#u&9wCH>GkUH!UF|JS$HnHLW|QNE{@rDk{&c?;#c?@FM9cq^Vr0YAZLW1FSl$7OQR`f2^)3KrGm$%`BcPVWj6MT_tNQrl{5_fTz?gAfB`="
    "Ev!MRHW@~jjU*o|@h>hZlObcLSrG9lYO0N?7$P>V(kWplpCbP(VJK6xwk|NP_OX{Kx*lAtG$_s=0j~WZwW50$#4Y<O9V{U<k)fxoC##gGpRHRgMJ>#%Ii}LD"
    "#h^7gjjSK9D6g_G<R5Oao-Dv5qcCEx&Nd1#8?!d5$E9GeAtu4B{U)d{7&X!)+$n3dM7ZIpr>xR32sD*2ZLAKhE~?cx|1XF%R<a<hp|f2e9WmsqBdu+)8ng1D"
    "Nvv5a(=S-9SR?YEbFr$dku2%3qOE(IWG?%)6E!#~b1>g9FDxCfh_3P~l_{DnxgyXk>7e?mnIZ-#si;e$jjKhl)*~b`AtU1?<f03#MX+xuwk;;DkE{qRHl=Q_"
    "Mkj|YP$*`zy&>!{!!YhMa5P6GCoxv6ZY%XLs<Ixe;hqUK0kH2cP^b|yovULfT`y;^Y%u(#gtP53U!4{l^QwWW>nrar95$scu{9Yim8BpwIWdARBrc<>UMt!p"
    "Q74Zv#IM~n+n`J~xh%pU8nF{N*fI;PL$hNl+A~Y0;kKx@xFNNyajcZN*Q@rhCo|l!zcrXOh_u<Zjx?nz6rVw~4YS)UcB1ViQ=a&*_BT{G#3RS7F*+!>ST`KH"
    "!>*mIpAvwcJD_qWl_)eEX)IqPO00z+Dl5Y&8=-Tn;3|KjF|6V%POCqlm?V2BL#&~yM<{VDNvutv#wm}er7Sxx(krGdxG-a`2`u#|%qY9C_%ZyfS*g1z2(9m^"
    "1E;^KzcMd14<as^OqkZ9QLwMDJSxH|I<XocIWNL60I2+|0jsO3akRiKR4hWa)UISRlrG&Y$hJW)EVmP+kfC|5s<G^~;i${7<Tn7TWI3O*ohd~nLoD;P(K72S"
    "b+vUW+bxeO7O5mE+pI7zGavvSVx<AD6s$fY@u$To2c7sPm8`6reWSB2_pA6T8!CP+s;ILkttbi`+83@QimL7`-={UD8>q!2DXga~2&OG46s3Kx_aq!Cmn8ov"
    "DXk~3m8J@sOso<o4K1uGcqfje<*cu%kglXGR4hoX3ah~_Y^igr<QAc<o+zf9-78cmi77%YcP)i2sVzUO@+n&xxG>HnF(A(pT{20k?5xizG$~lFC#jpOq%9ey"
    "`ltG_hM*rbL#E3j^|mjym9>?zf3#vP<E`Sci?h|I=&c5>pdGBUIIoqiF|;VL#v$D&M70Pea5N3H5;aM(z9osLWGV`*hpB!eI3UO`V<e-bPpOV9GArY(o2I5I"
    "-ljS-nW1E=h9d8+rX`oE0xHca%B<b2hN~ngc_f1{L#nE$rYET@OeG+!(xCjRnk@~cRjThOJuGUaR;H7tBCXn{e5jQtUZ=AwQlGjjSs^Db11o<mG%39*37#9P"
    "At*7R9Vm*X`zY5aR40ljr!1Hgy)BlabSf~d9jw->A1i$<L9KeLdM#F{*`hrhe=H2Ex+>hAtt_CaOD(vfil7Cp!zE0vaIto>8LUe)I5e&<hBtDv&M=5H4zMw$"
    "*sZ`Y#iJLo5v&6#*D(bv0x#(+Ei?k9EVUdoV5AR}la^a6I-V)2yeIJ>;jX77?<uLK7OrtH_AE6iNu~@WORMB6C#CW%xvMg%{UG_QNT@$11+ae-MW*AefFn35"
    "eX1L=ydl`Q%&07}^|2JJ(J|OH)U^7Z&NS$@Q#ZjVF0KQ(3#~*s{UnSptu#a^7&cQglR2s^XEm}e1TwKZhp;*gajQbA4Wap{t{+UQZ!S})Ei2D06)SkGb0yuZ"
    "Z5@#&b|QhW{w#5-K&=EFuB1mRR+K8C{jBAX&Z?iSUnb2ZM6Hn`c`ouSbg9B47A)v0k|D+z2__vdzm2G<j;a<bJ0UcwoT`JVQzE7+pe{Eg_o2qCtR^a~+@~I?"
    "cO(d`)~p|r94PKA`mSXo-7!HfODt!oFRpj5jF}~<m#v~Go3WN7jIOsR>l;}nnkOwR)ug<ud#yI8L>{rMATSlE<*C#tF{xQA!>ReHE0?4eWhZeZ$S9j2Gpwbc"
    "7pcapfu+_j|E<6)O`h2+AFhKbs~b3_F&&#H<fj|1tgPUy8Yp$JTr2FbLM%t45Uy=7$*Ev7>$7XKcCgPWC93u;53n*dx2>8WQ?0`<0W=;gPA^9&I<<(T(kxFd"
    "S*$LvLa24IYcs;E1~kVq>@M9f$Sshw=&mZPe5=eTTPn7()3kM}h9j;nj4<+?POT&}fGXQ6N-I#HQz@S-A2M4orLC!+ST{Q`$TZ!qu`%;B@GCg46EL!-@~sad"
    "rmcq_i7wSF8?D7J_9Z_nmM&2&L?j<5<*uogsxBU;Lo#iu5w6Li;u%CN=Bk+`=&EckJ(3Hn5-H3m(W=!U3@w!!q^wRSj;67#K&F?e0V?Sw|ET9EhN17Kai=pV"
    "*sL$N3YhvgEigVVV>FpGcDnDTOf>hlZmkuz(=<<}K(2K(=QQjnPOQr{(J%U}f;0d$>n{MSYBA}wF12zso-`e^+NgaoIWYRNgtdvV@w3#dORyR=JGeTSg)FG9"
    "Hm$F!c`=qPWvPd(>MuC2rM2`mm9q4x%`|y6i>+X;)UkagdLlO>)-B;IC9HQWL9O|s-7zd5<}6e(C#qGgORa3JyDkMFo~cx-I4pjo-7G0CXRLuM_^QGvMx;ij"
    "9WceK#VgI84z6XYA1uhK-Kf7LuPenbeWdrI`zbRl*{dipZzFdr)~TE;T`k!u*sJoYFRLY%C#6;@l&Wc|GaSqnwx~I)_bRNX4k;)tbe;981t<?C0wQA^3#vY#"
    "C83k1Yq8oS1f}$vvMk~z(4b<Dp(-CHNgN3v{v7NmX{DL8b|RP@sJNxBxwGf72)6#S%c#k(gS5u9WiDu|F{<#bdNu;J->-45NU?gW?yl3f;IrJW+b~_RM6o_E"
    "i#X}2FspjGKs@uYRIpz-iL?u}5;Jx(IWZGCi7soXKdqOva;03QP9@_gn>BH)__4-0a<pQu-zZeFq%*&&Ah&ZV=bDR|Ei#U$94At(+BDuSzcCsq?W#qs6sa4j"
    "RIU6apsVQ_1+8c&)*<GsX(QJmBra<xYAG5n(xxn@0<bBr&>#1%BrWGA|0bKFjvqUsU8<Rx;VT}jXeG9+z$h6gBPmoTOQ<KOxvCegRjhBHk{a46|0_ePSu43F"
    "Uaz|+CMb}tu#oDhM=AX#maO%t)g!<f{3O{abe>J4iYY!Q9Hb{M#jXA&#I1y=kS5xTE~(!k{HtXjg{iYD4JZ*90<D=SEv@z}VxychFR?PM0kT!E_@(14RJKB>"
    "N2|3o87?ZeM<9|lDlZ4GBPxY2mJP+N4YXOUb*$(raWXe6Y^=AYx3nNMrm!qHBs2i2N3DFN;xp$l*r}r|Gbw2k1hQ$fO{0S|imU^yPcd?}=&i4)^R9=l%q$GC"
    "s5AH_v#qwMt1CsWcC3&t6s}vXy|3ve&af}ArL{__d#DAkNV$=%jVpbui?e*Kb1-nQTBMe(5;58^6Sv7Ua<nG6s;Xu$P`2nZ3A;o%B)tr@0=sKE9kgdL*R-6g"
    "Jgdex>%3;UZ6fry)~Wraw74I+XuQWJRJ>ceCO4lq=DaPhz@*Y5Jut_s1TSoyL@@s{m$PuPdaX4vhAx(=>LB_y2rq>)a;6$KaWGV^3#|*Yr85mF%B=OSk}BXQ"
    "k*o_QAgY73NGmZOvNCh3F)gaDX)ZD_pt9qrv^7<yx*#Jnhq8>6WUFYfMyX}3AGFJ=rzs$z{I1b2DWq1b$uCAQHLd=uXfTtkiL%eDbTt?>!z^<&fi4@SwJ?OL"
    "Y^6r84>gId*PM;Hk1g)378`xA5;1VDa4uIdbR`EcyR^rz5+pCMpRPDEWwTQ?Yq0GyySD_c12!ZuBrKMyBA*sCEw?VXRjB<qo-{0{ZW{%nue0E#`7G@xzN8T`"
    "oHK2x38<5?t1VnD+cGM##wa4JwXVw{@2+bjek<~*@~pNnLbnwmDyiu)ytFQ#ej(wc$S54BFRM-~WUvz}<e(2R%&4C(88Nsd|Fw58JTzRhPo5T}5wpxGmoPP{"
    "kfjAR$})VlA|+Wgcr!C5|E#exEHxmlEH*(eDJFn2MlOFWJ1DuYF0ckJMy~j+r7totaH%w{{G&K9I5u;wUaCp6GObW8C7z14)U~uHcP?nIH8nr2t*y_oFQiMb"
    "Pq31-8lzq^!=?4F;-@Dk@3o&V1F~2zfwHl&=rB5~m#JSfu(*YyJFSSdgf5b(0V@wEPAzaKhcSvSa<A|*6`Kb%n5zD;8zU;IWU`hkhcM_X8!j%Wq%Ui&4x{WY"
    "c&uR|5j8WhIj3)`1*_SjUa9e}=rfI~95NLxmaTy^s;efsT&>|TO1GFWslAgm7P;=V8@o3-i?pDqhd3@KF(k;dh`8#wbR^-mFQASr;Vg=_q$H0cc)Dx58#&rH"
    "yRSH<@F}z{Dk&K>8nF5$)UZ)CLa;BWV5|Eu$)qkV&#h&*y0TC-N~}~VE;Y<38oI_Z1~uoYRj+NZ_AT8khN(v!j~(Z-MJ&%S0x&-=D<^y?Sh3G6A+Q&)yRobq"
    "=N%5B1GiJKrzKq~79db73#g_t$h00Lc(SLgRH;F)2Q3;Sld4Isd@&rd=`!T4QY{RuJFEz*2(2!th_N*)j3aNf$*40hQ6>Sk{jC(Mjj=7SYb{Q$Eww?h6tK=3"
    "46juvT&trXGO&277pldu6D=sLI;_R0x-cTB&@a>=$fU}#E4mjeLKjG=ZLxi)ekvTP`I9oN7&4GDFR)jnK(92h`>X`Dv9XahCnymzr!5e+r>-0{+pKjp5-A>}"
    "uABKBxw^KvwyfneNTW2YH#PjAiL#LvC!htbOfnBCfh3PEeJIi~@i7Usktt;^6sPtuIjI;Z&8zmRxvl=KlBtU%>#hW=EhqY}kDW)FYqC5uIVn0Otu7EVs3O0x"
    "e5ztI#4TE`YcFK6;WYKMNGTF8h9M|4Y_9vXq$t^_MyRT>2sG|711oPK*{%hx{j&uXx-N7WXtHZ0B&=w(@v=X(r>0LSR<3R!53Y1I^RUFYY@t~;882}yyt4G5"
    "Ypgn?EHU~n?kSbF`>}hhsI@zx^)+m+<}Bi>*)a$pt*Hkx{;8<4S*hSLXey2-r!Z<DL917&N3YeafiM6iCa=#je;$gmC#o<pud+k09WX>D108@VJ1z__z_4N*"
    "7p*HPSEWR>f+am4kFbuZ;H}7|xhIINIIq1cOgHqcSSBziTrkuz?XJirIxOv~^D)Y-L@OAowJlaKN3w3UbTRBRu`7ZzNvs1c2Q@aWL^O@Ch^;9!?<#+;yQ~i?"
    "c&86FKsjeJJEWjAO|{sp1-GiOHYx;|)~t~xL91G`Nwmf%#T<+(!n0B=HnsINceN$32qYjZx-XVDKen=~+pVdnw6}1${V2RM8ZJyIU$qgj>p5bqt}qR#mn_Dx"
    "FS5U~#GUM*m8s@3n6aZZ9<+_B9<VU2^R4qSudT5kODFCsdbqnCtt7%N_%$e})UqchQYrzi!7VK>WHOI2+cj1&nkW1;NHOBC(=8IHdm|#NLomUpRj#YBm@c%f"
    "U#q09P_^bH*rE!$+o;s7cqwc#!?1U&ZY;_zR;L}Z3^8!Dpri{k&8ToMR5o9)dZ&Z9d$o--%Cl~#sVvm1FeOtsgtmq)ccD=o&9qh_&!|wjnlnzQSGfnaJ~zTM"
    "Ik*}q2&#ZAC^Sl}!mseQ;-2s-?X^rQsIhFWhb$>9-6?mpzq)xX_N1`21+Wt(q_+nz6}LJh2Qs5E4lp_<QMIiqnW>&FFEOvNqbE%%fiN7b39v<-+pd`@7A)bc"
    "b*8tp+_nich#*)D^{>Mqt~P`%7BAr%;-nKS<+KSa+N@lwfhtohfGVXW!Yqa_LaGn5IwhqolQW*LoiBf?$}4oWm@sNDt){ZM2eSDbhO*$SD6E~RXRr^UdnXdJ"
    "A-74Wa3h~I60o|n12ot$x;2bAb}&%0<uyz!)wv=qDWn`R&9XwS6R9Axt1?I|im_HOLoy&FkuQ-nI<MfkDYWmmo+%})ilNJ`c(u;20V*B0pDop};<6Gf=dDby"
    "%c$wGLb!P_l&vqbYp`vqVJ{mr6)hgBFE5ayP_mq@zq5NNNvq5=@-RiK47s*1<*}oyD=bgAz9En;HnLhSJt_1s)-r-FU6**MnkSj6!!1Inm#`wO!!(PU0WV85"
    "+cHeD`=er@g*2Wpue2O7)VcBjDYO=<FDzU&+cmhWgC*i40ko(z(5$(rK{hF*={eam0<(}Sj4MR0xiZr+yEL(=%B@SaYcwUQp_odyJS+#cuQ7wHfi&y3qO@?P"
    "3$Qw*!?obCh_1}JEVsZSma`Wv)v<D<7BRRqX|Q6pV;@^LoF@vkGN}zST(!QVHz=C0y{#Ow7N`I;V>LUg_9{{>EH>{miKl`$-?BuinYgd22{?zWDlx3BxibW-"
    ")wHv=9;F1VMza>M0=98CgRmqt4Z8F$hPPBKo49YSyeT|35-^cBRjni|>L=E#G%zEyG%DGvCo;gYBC->-TPrrUAtbdn{;YJhm@Oo<Ml>Wii816fvaijtur=kF"
    "w48ppg0rYGIIMKF3@wErN3LWv3NVE%YOQoL1FT%OJFcOp$f{+wWj4Mr!LaJI<Sn_j+p#e-LM584I4J9>eXF6gxh#~jJ*eHWL@9BPSF>w2**DCqU$Y^!y|F2+"
    "#V*7ldaUfOF)f%ff-wfTWVHXfUaauAgsRuD9xbaUZl(RRGBACy7c4F;m$4@tpRaH+%Cs%4ov<viLb6;l6fFq0JF1m5E~-~F1-23`mbd1#GqHs>ueK^SFgBf~"
    "qNlv3(5@XXNv?V^KrjES3aX~Fs<N-8U#Xq42{@{)__#^1=OZC0*)f+b(K3~?5H6oHO)Y^a_cZyYbgjavO)46(XtYnNwJN!->9lI9WiVeVr?gM3v7yH^+cuXZ"
    "BDD60s;+Z3zppMIM=S&}@34z3V6<N{SG6Q7GqJO&oUS=76|*C?Z7aR8GBLKR9ysExC7rV*S*?Gog{-wNv9e{cS|$Uz0JAi)*0jMZ0XTRvH?g~{;H{dohOx__"
    "0juUJ#;|-eG%Rx}axj0bXtTn$YBTdHMXwYs*DxQt1g(p%6{z_m#4qzHfSzn6RxwO1A1TVVBd-jyiLsKZ4JH$<TDdQvVi<F&U$!8vvN+o>8??hK$gYL28m~sJ"
    "-Y$Z+iKITdcDLa(v9Rp4DKG@ORjx-Zo38~lJFEw+qMSUmp|usXsUx$qZZH2S`LKpCMX`aM$0-Cebu{d@_Oy05x}-?9V6Q#23NH>dXgKC7Y%LbJgQ=IX(Y1yu"
    ">nTw-uC95hpC$AwF}hMDVzCymB(_hjU#C+s(z)m!)~?()x2;CFVzA;c*)wG+o-)$0urGqFSujpCakeL`HKE%rQM4sCw5dd@Pc9>@&94QuP%j0l7_coN_^lhX"
    "y)wM8;hgz0oU?H;+%0r8L$z$2h^whFU$X}=leqY*Oq|Op$ScdVB#_pxAS4zmR=P5?8L=s<>b7pDTQa;ZP_0O@0Id_So0Xukz%h`pw51X$_c4q#%rfG&UnIM("
    "pP>pVQnA)CO06cQrnSE%pD5w2#k9sO+Asz&<gX;Pys|;EZl+zZsxpx&nXYQ8ldj9GM6Wh7g0hjZMXm>-tEix-psb25oUClE+%6Z4Ew^_t0;E>0rX?0A^ela|"
    "X*Bn(6{f8$a<zvsYP32k%decMTC3rtbul6}!!w#78Z5Ied9q$8;3XcljxkWJ1G5(@tTbLIXS5Nr3N%2hDzt*H#V9d1N2%i<nln-_fu=__@GGmZ-?5=F&ba(6"
    "d#u~DST(sPe<hkRYpWxynl#s{cr<OT-LNOEP%N&rLAV+<My#Z-qcK0Nf-%XYSu$m~ZZQnB#4IT^hqGKMgQa~m-LWRHjV4jFT)HA6skU4uqO}LEuqA#jv9Ve&"
    "SRse8bFJOAPcfOVxG;ORrZbbdEHRR^CN;dV|EPhfv#kFy1g~APf~~i+uBzs)o3URsYO|LpLoP2eZ#WegPOLtrn5>MfnyK2d&@id7RWq))eK0bi8Z;QT-Ku4%"
    "U98<Q{WeUvi=A1mt+tUROtvhsNw_Gkax4Kc8?-YiFDFJey{QVhgR}fIS|y7y53n+=cC;v+4YZZH5wugRbgNl2(y?)>o~lK;(6Aw`kGRCJ3$*GgZZLPScc=F("
    "crwc;#;nP@COJ^1fV3Ypq%Neh*0njZP^u9zs4cIoq^Xdy%PKfFlBR{WVlinbT{;0UJ*Y0M(=e~FCoHtFswq385T)a$MX`S_88|vNuP~A{QMB<kQ?@ZQ%{7y("
    "J+Hqp;I%e2G^2+$n=d=AQzFQ-qcUW!!?;_s&!@w*TDncRw5>fgA+Q@Tbhx-MIkp+F(Xm6etD(IzKe<n>QmJMw<)<JoE+{-8K{K<c_qV1h8>wF>Q?GEYxHC4m"
    "9;-JiMX8mw;Ik#9I5K{)1~knxPA&?p*)cgUktcjA*CDp3o3hHY*B=P6V7L9H0yWYwAh!W1(k{*}^s()<^0Q*IYoIMSE~IZUa4=^u$+_q*iLb{s53sK@6t{Y="
    "*Cuu~CM;{O*r=H?<1FK<ZMWkw`?W_Stf)5-EjC3lLZwHrrl=CMD7SJjD>3h>8ZJ{bp`{}=qptogFEpC0Uah;P>9O;!Kc^}rlC<fq{51u&!!qZr>af|W+_R~-"
    "p}O&`?5VCMOgI@e9Ij_G2(nZ$D7hM`{jcFQM>80wNhxnQNh}sL{GLcSJ}!%@9yjteUnrF-ORdtj-mnxkJ~l2kM681==diaYqAm=yKP@-4J}^Nq(5?Zv+OQa`"
    "=cXj8;<4GVg{XnJceIfpJh#sz$E^je4==4SoiZva4<TH!*`nDs*rfHZD6u0i(YZCOl(cpNA+qMJ%eV$4pQ>mvl(Dw2(Wp&|=_~=Nr?ycoinKGCU$D6>ZL9_`"
    "x-#3W<g9!xb}c2Yml##K_N&S+br_y8N3{*O7&2R~C@GP&zOC;wkff9+GbouZpR%T<`7rCNSt%wa%PTduV=&D%cB`(o-m;`IhBW&)K`0P3Be6_2UnZ|L!KB!z"
    "m?Aee<*`yHL9Od0^Dq9a*D@cq0x?n~Nvub&xu`EQN4JbCKP>CApQF<%d9>m$hpil~9k4|-XEXaMf-e>-av)Kx9kt*vovZJ$Lb7ZnpfE(GE;k09-z|r%7p&K}"
    "2BeQO86<bM|Fb7HAS;zLx3k(VMz1lqLap7gy|Uh}yeWGulQCqpHLSuoOD#++(YQphDY5&kBQTRFH7g~sl{0`V)|#~}IIdl>Z7KPmtT2tImn=g#!>v5AU@=>y"
    "v8^YyE3=BQAE)27SuA0e+Az|s6|}D;Z7F6ig|(5n5Ui50aG$iSda^~J<}UEGtt|n#K`Ep!ZI&FUZYXo8;HsRSL#Dm4zO7ca+_eKHd#~5BtS^e1hc0z2Vkcg;"
    "j<hQ=7%Af<`mlzu#<f<V#~6#Pzc73?x3TrAmaBLyRvt33mN+Feq9m@dbgWn<F}P5)7BPG%JT|{CGcHFjh_rz=T&-NQK&_Z8NimPLmo&F9!ZNfm9W;!!__dHA"
    "ODp0o0I`@UI;y;!akIg!)~e&Qb})9Rmb2(Ab1J2+bRaMzNUl0Ic&QPmXs{P6@v(2UuOS~ZhqG9*C!_={psIN&*sy^&5hiK7!>}=?)UP!#?lcrAwKA=$(J;Oa"
    "ODv(ae<u|rO0%CT$ta$(bE`+TKPBz7f~g5FCosFLzAOi~b}kLH%bxwULbQ-2s4Y0Cdbo9@ET&ef-n4VI)1{HKE2Nb*Z!<h7{xe%6`LznC2B!}=3OL}XlA=^7"
    "l_tu#uCz5RqOE{1_%f}ald>Hz!>gRFQ?CUm>$3qcZnM6rsIBa^(5V6{8895Q@g_>VzAE^%3N~7@*e>D}Fsw9{vMcbn5UUk4bh)>wQ>{v&^0@t>0<9J@+O>L^"
    "<}f#!0<G?~&nVii8!Y89Zl+477q4-wWUD+a7_ddJIVWJTS1R5yWU5!PJuD}rB(N+fF0>`2da?B|^{V}^K`dV?ri$b(S2T6B8Z*wc@+?^x`m4;ndopV^2e=5K"
    "i!Z{sDz}xe9WJ0WN4J!#2ddGmi7~Y)gEiVL?zI0i)VBSx)T^DEOfb_hOR<7A>Z>cPqO8%Zs<cQcQn9h9mZ(Q1m$*8wRH^iwYchT&k*<C<@Ufb#i>&J|#40Q_"
    "AUGtvY^aYqf4!4CXTVcFeZRIby}tiI0=T9<y110Ao2jKdA+d@z|EJ!pMLK1opTNtxL@}luD8a$L$1!X>u|exSEhB}mK`MT^)jHC#7dcS0kT-U`Fg4;f;5meu"
    "X{F#VZMeL;jHwd0^R6T*3OJUvvA1(7KsOFJU9hk=o~To{-K@_zV>N`ZZ@V=zV>2%{7%R&#+%OZf53nz!=>`Wh)Ht-gBdpr805!9&94*c@<TDqo-Z*hI-LI=R"
    "<2AuNmaAYYiM6V-JvOp6;52Y9VXE)4E+-E=RWb6W1RYo_FSu;Di6ySM->;9P?k!HcVzv(>k1bU!KDFpHL9<~we32!-rMAQ@fi#7<+&MS2Rxa8$h&8CPxj2@s"
    "5u|9gf4LgG!JDSHVY}_E);Pnj1HF?YI+!Ci1iGlW8YlrTM4~RFP_ZGjIyg10P&AUT{x1-=a<uNYYdN_jOr)B(wKU(jOsCc^OS1{7Kd=V0)3$7^8JScg`n43c"
    "*)?!A_^cJMkub5cSU2u2PcnU^ZZKQ2tTL=O{4Kd8v85=yRWEfeHz+}|7BMyzS+%+>6|%>skhD)PxT03I;TN>9fF=sGI4UTz11`2R^{F$dtg#s=d?AW0S+Mf0"
    "v8$}J^eNOa?Vy{pFCiPQ1hGpm^01n%OtR%4EwWp#ZZ6X`X)#kc$uyR-Z#2TRM>hYqg)#58X*BJ$Wj6OH6fozumN+Z8QXrnVrnTX&F*e{du(_@*NixqZ*R^1@"
    "F}Co<";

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

    // 2. 1v1 certified winning partition check (concrete survival path > opponent's exact Block-Cut bound!)
    if (s.N == 2) {
        int sec = g_iso.check_secure_partition(s, s.me, margin);
        if (sec >= 0) return sec;
    }

    g_iso.reset_memory();
    const int sim_cap = (s.turn == 0) ? 8000 : 6000;
    auto sr = g_mcts.search(s, s.me, g_weights, sim_cap, margin, false, nullptr, true); return sr.best_dir;
}

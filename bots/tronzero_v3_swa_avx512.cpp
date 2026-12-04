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
    "J3PO%B(XX$1*)Dm!#UEu?X>&6H87SnwY0>yHo2rWOTP55kvVHT^E3c5_O;G9Q7E=NST&kDF*b^{;HwTbaXh!I$h%IYnYa_G?6&GFO0xsKO}MkXe!Vonp|_1N"
    "SfMy9TDML%aJ6l@im*gA>?<8TLb4jZcAc0p*ssDnfwFU`95@QI%rrhUgf|+n!MtxdS+D6ZzPu1TfwW7wDkiiwH8CwV^tFP&AT)Bgv%DQXg|nhOy({T4KDl-{"
    "88VJP@4AYyRlWBu`nQof<2YKe(6|}9S-hn_(=f`mhp9(0U%Bx#L9{Tqr6nf1FSimsrm}mzq$lJtOfz>o{4YE@#+^m7=Q%mHj<_GRC_d9VUbMWrJV22^6};K7"
    "3$WHS@kUiYdOjk*A-KT0y_`-wpRKs8_^NR;XFO^<-#3~t8M#lanYE&~^f!IKWxMaV7&P%BWv^|l-L4ZoYq>SIK)^`C{lAJabT_!UE-&mn^}8%R61Hu;XgW-~"
    "QaJ>{ET<7AWHxuV!@{ySdozZ>Ks+-xP{CQd4?dqfSiO@yemjpswZ4)ur#S$*i?~)nTS3J-Dzl<M-Z)4nM?VF=DmTHmT)XM2us$oe6~L4}OgVHr5WVp&<vLoY"
    "*g(XvDnnsEUqxuXZLs0Bg24^EX+c9dFt}bj?7T8WI6;W42suo+#57T{SwSnvNHL(kbv>ClZ^S~k2))ZP+PfOJL`d8*8$rIlxjNu65U@e57r`vPEx05!kg*Z8"
    "Q@#&BNjmbjF13p*2tNEcAh(}2nXmxBZ9I~@B(<Qif<I9`i?|Fk6uO_iaXFi>9k;GN>^Y~jNU=dSCO88-AVAt8VzalmqB!lhmp8{e^stvC9JV1nqCkT|bG=wD"
    "c)2gS_`cb?Qo$a*XE@HdhC5Ze*0egZQntjpr#djYnzIWuJ++A-B{nO#(zi`GbiQCX&aMx%UcO#Dq`d(#M>$wEl)M8qbhVy83$%E+^Souf9KHT2h_yI6Qm4wW"
    "f;g+WzB4nmCA~N+Iz&Y|r@jk5*0j&KOhBhV`oBQ7w5{%{E<If}61e-jR<>p{FSM7xSS;eZQn<@DzORNgurh?ZHZ?n_F0H9HjzNGh0={v(E4Si4{x<VIX05lR"
    "K(>&vQ$Pl=dAFakCbmerk|4)DIWeL$XS)qCF*Q0ozrH#-7p5UNQZ|V&t-2IG)jjJyow*D)ygq<DiZn>PraC>mX1><HVz5>|Ik=@Ykvy!yJ-yPmf;ct0UbvRN"
    "Ej3a+Xt;jBl{vRCJ+yVUn>v)W486K6@VLaX{wmQnN-WZ^CM{yFb-XUD6}*ZwPAyQiFf&23rzWwg5WZ?QOsK3qAF|Is)-z)`Uo`|f(<ctMF0>4}<DYG_ku*HE"
    "v$>GCY_P^RpEYqa@u|!#W;qC{#5I$o0XViNFSpO8CpB3-E49181UmUE+qI6hb~;(N_PpOMxVYQ1N-g=m`z^e$>m+-vNW4oURy#8>s4Hcv7&Pg#?lJc=z`cpH"
    "@Tc@W%C4qAj5Q`XsWjI*m#t8@fVIrHIw(%GDm6Ja%ru+1BCr-V&^4koh^v8^pfdru1g}LZ6*(`sL%W)%6fV|1k3AW~U9@pLHM<QyUATj}Q$&YADZErMaXLId"
    "`Lq_gk1p#ro;!m$7B5jf)+ib}<FaGATe>W@=s*y(sHNpS(k6C4Wi+HX_B66O^`20+3$>}Z;35pP2{nv0X*5*10JeZNwlx<qQZeH$A2M*TQm^$aiZm-U&%0i>"
    "J~eYZrM11lY&iiei?m0z`Z{8^?!3J&$GA$fz%ALnd!R<K$|upVK)iY(7(8_}A|Vzn4>Z)Y)iR^B7QP5IE|sD^Wht{iGczkVuQld60IZs}zqG%&_N0Kc1vGfK"
    "%C*I}gtj_2d^IsMo-iOWMYOM~^)x&(%Q`8r-M1YpJ2gB!_PAug<2g<=y0p5sbvll=61})Dx41d74=r3c6)97)95CQ7db|}Wkh~)@;V(zH;4@OSB`VmV3BG-_"
    "1-Tl(5;%N3(7aT=Y^yN3bi46AdN#bSr91jO6uki|Jt)IJ(>YSLJTq^(D7bRG0=uLz2D?Q$)4QZBl02BQ;k6L5yshAxZm(^xMknR7oTL`EH7~O?tFW##L@Wxf"
    "x35&EB($fm9I^T(;5Za7g{lo9I<nBQb2IxbC9aH?Z>!d`M6iJ{c`za`BCm3@DY&7!BrJ!mGprA=s<9QJBd_VNv#?DqFq^_P=`g#hO|ZW+mNCS!J2B}UZmb+M"
    "2e4lyY%qDMPcmY#tS(b3Jg_pc&@fjwDlwcc+%sjSfh`v@y);8HgCqknvNS)hWvCUcgQ>DC?j*1>gfVz7Su!R!)ve<#j4F?~a4H0~skdG;Z>H?A7qo?`fs`V("
    "R-|PfA1<&kt(uWC6tWE=8#D?iRkJ5GS}q1Qb~LT4Ah-gZDz4KsE-<?;s4xex*R%+?UN5II&o33MJ2s%SEG&nxytOa0OseQGk024TJ*pBgA+Gl}&=&r$G`Kr5"
    "6fwdqVYdFNU$TF((zNriNw2geRJI;A1hVfn)-pRaMJ!db0Wdu<T&?3TcNV%er>VLznkiB;AF`=1L#6{QfVTRumo>#H&nI@Wz%Wd&4KaPK!z@~uCbkQ*#V#kZ"
    "`mN+H*(rjptB<-W&M7oBrmvnT#jdR{)G=Kj`!PAAQK)vR%%(INCasPw0<cA}Ix_4qbu|q&!ZcJLPBeh9-m1bZPr5`WFDdafiLy~Ep)9yLvNCEi>>Y8hq%ZR-"
    "6Qz!;DK57um^b&Rj4*<?h^gqc>m_TkZ!j`2q_ga_a-2Y@sH20by0IE6QZ4bV5G_El`Yv?1t|cC=2)NZK4KEF@o-h)lJuybH1svP2NHG~QY$YNy54HR-EjOq%"
    "ShN}|#W(w`oG|6M<}_3!>oPX6+^&}~TQiz7hczE34KE3|P$KWNA*)C@-Y+n<`!eA$MYUTj4KaHy(KxFwLaa+NhcP)Rbgg{1?k}b>GpJFcZM6TUud=%}f;RQ1"
    ";5QGrVXCtwyrQr(e=s^O95CCpMX$9j2(*PXys=xXzODwf+puq_<g~}DLamE3WwfF*0JE4V?wPJJGb%u^?<{IB;3#UWdbs?liK~{Yv^WH_fw3hhOS2@hJvI6@"
    "60MIRq_!!pGci>tsi{S;XE2emDKY1^qa$*#%(ECKQLzU(kgX}PpS4gccPUM#z%nK-FSR5yK{5p}j501T8!{&zXsC}X0W|Wm)F=?Q12YD$VJ*Kl<~6z<syL0V"
    "@~*xz88T2d1*>8(Y_Qa^gDfk!BD7*MyD}~|h_z!ejjju=rm@vA$*BM}ur)%o2DDT!AT{?ab1|5*kT5i;6SK9iXfms^vaq!@)+UEF-ZJAY%%&DEFEU@S9;)E1"
    "c&o;y6D-CoW~%wHjI@C-vY_p(0xsgRpD}7PDlWvU{x@<Zlc9;KDjiUyfvst=3$S^x#HH@4maZDO2{V7GjIyA(8Y+x4R2d?z8Z=%rE-(KuS1|stmoaCc$E=B^"
    "dp349S+mPK8Y)vNOQL)(B`<%j*Dw?|XtYo}Cp2ZWiKITU0WCPR#i{NxaWif+FfYC<`LwaLD?9!!%CJi|u(JEC&^Nv)Q?BtbbTo`Ew6H9sv#bg=;4{uOSucFE"
    "E2=1_nykmDf~o$pIIrlj<R_h|U9c55%rp!n?Jq1Ymp5cAP%r7ZCbC*J2DV$Or!s;pEV8w@7b&x}C?p{*Ca-xe<|@my=d9zHjW%*B9H^G9M<!)9N4MWCAFMd7"
    "A1Se|0WSS7qN%W}xTTY+@F+VZ1vP}LB`IDt5V&eJt2OU23^33ud?v-ZrZsP~Z!l4|?6hGqp*33=R5OPyxHSx|1T{yrP&13Gg|NP|`mEP4$E_5zJG0m|2QKKW"
    "yfE>n_ppyFFDzHEO|ft=el69sGO?~NNvqp1E3=O<7PQl|R5OsW5vCM2{HCciv9@F^rz6d-Xfc(s#H-V=^sF5x3Zv;RhOHg2ptBvNv87v}Y%Kn@9I3u9YObQ9"
    "m$Wn}Gb|IT>a+wl<f>68jj-!ANT^aYvZUuQ<uQ&e@-!v15wu$@0WKV|STKh#^fY6qp|JKfv8dWL2{PU-fh{tzpRTpA9Wh$4kgWr=LNJ9h6s~PC!!C@q5v-`H"
    "5is|#&9UI9Ml2?<Cmjqb_%g_##<71U(=k)9Vxvi|A)z-Vv@m_NM>2&p?kQq2j<PT?g{n_54k1D|N-)KrrYPwyIxV`WeIg1n5+~}a<EZ<rhAveoJ2km7iZU6j"
    "Za4HXSELfTbg@9O2QIBOT(1bOEVg4ONUBb@UbV3>`m8-JB`mG9D<UqY>oFBFfitWd!7LK7LbdUvj2-wAlefMv9yGfbqPV0o$29UV*RF}L%c=A-uq@Cp@v+P("
    "mMYLCk}h5(BdoD4F0FjAsWlX^ZLSThr?kB>`!RhnPqk1jgfECQ5VYZ-!W{a#yD04@L@oC-Pb)k%xU7$;1vK_1tS%d*<EMf#g)teV1gCv0q^@|TE~^coJ*NmF"
    "r>IZ17O`%)N}PKr!KmrBNirBL?JtF|sVw@jf2)Zs_9u9*K(4E?!l5%PxU;9TzbvVzB&UHd8M2$Ka4j~bhbT)ZgR}0l1RK#a2((Z%f;17Q1+sgx3nk3CrZ~^G"
    "LoS^&qbyu6RHX2v#V?mIcc`H%Ni}M-8#M+q7bz{WUNfz;4JvD?%qHnAMy%#E05E+iKq7>&zA6{Bfw9^zrZ8Zo3@;Kc1f?1$yRYV?-7c0Pt0RW3Y_;5^yfU_}"
    "?z)$`<G6FIj5*`GyRQ{GgSEyoI62I{h&i&o7QLD_khWy8rM7l8CbH5xyuH4*6S?3dM={;D^}Rj6?7Ew~V6$yE0=O|TuCqw7N;ZhMmp8_xf3=c0&mHR+6*mGj"
    "1Fs{hd#=f~TDTz{<E`>9*|o8=5;VoJRW$`T=P$au$F!g|%(ApKsIVBby|y>49<h8rf3+#OzBPcPN2P|aGr34O!?+o^F1?U6dMGM83^=>Boi$B1Y^Vu3c(v>~"
    "y0RZPJg@j7{IHa-bT;&~=(Jy@3bS4~F(ncxo;O)C)GAl360T^sbhqm)VWhV(!L$>!F*BR2mpB7Bl{9a=E-<V%_bpB<%d}&vN4Mi7t+ZG^8@3d-*)<!n^{oE1"
    "=C)Y7p15&1VZ9zSU7JWd;Wm%7_cduO^&`bO0j_U4a;)I49VvXgk1rEGez_31b|%iZSg<!ZiK%U^8@edFf;Rv(p|bZo8a$J$;kY@!QaR5zguVx@`?dYEc{$Cy"
    "!LsT$hN~4fHMM8A1h=@XNVSAMrmtnSsWri{x1_<dH@R`UgSdD%R=t)q=CrdqRW%*8nKml2xUv{J-?b4s9y6>qO0x7Uv8-RMI5v;8<+Plow6iWY^&Pr0k~e)b"
    "J+6bbwXFlUUAJE?h_H_^#<1$MhcgB#5I8J2x3zA&b}j8Sj4V(#HnmT<RJP6_qqS!~&$G9*-8F8n(4Gylw6>c%g}Cvze7zJjKP6;3#xr5HCpHwc2e1n|i!mrV"
    "%(NLcuq>4<cdtJ&f;Q*1t~gbubhT`xcqHjIm^S?~5U$j<YOOD~L%4S*LafCzys%KTpfg@HPB;WOQn-k_lB*=T%QPk*BRlu3Yc*#&1+HtnL_5N%Be(&z;<jEo"
    "Dm{TRAwSimS3hFB8#Xt*__#SeWVu|lcDgOOvnF#p%Blpjb)@DqG9afdEG@gW|0h@>ryz<j+p5Dbd9ubPfS@a^Zzfr^B`}^avn9%~el?CV&9J?$<f{L%HY+Bn"
    "4=6*fYp*IdLbiReY&G+)m^5#(mnnZS{4-)BP%zD}vM>}kr?7J_1F#h^JS=gsVYZSgl(F_DfGWx_l(TF!hoSJa+Oc#bn6whH4z2I3_8>7W!z<gU(<WjsRiGm+"
    ")-F&pg(PjP>?NWpYOyS@1}$AL#;Bq$wzM!Ydoiw;{VT4t9<Fn?E44-@cCERs0V#l?gD~E>x+OcXgedwj7%ihMCn%;dj4k3aJF;Xg-7r6@Q!f87%(JT~X)B+c"
    "Pq6i<R5l1SEHE@S=`ArfBdlgMQ?qxlT_w0E_9mCJgO-dfswC&3lrdekbE&ScyEL9KKCmjRjxj2*x2cz}{4HWINg`^od^EwTd9b4}^DOhG$)<)RL@0KfE}JT("
    "^RZpBx1hDNE1dMRHZ<j?@H3>ZOfb4Dp|<xmD>10H)iSfNml0ww@U)>aH#K^&Dl*ix^s7;-X|P7GMY8s?bSyotv@}Apva8@TPprhRrZm(tWiK)^?6CE%2DD<Z"
    "7po&JBDY{La46fcudiP;B`@HvfU7sIdMjM3LbKnn2Qg_esS#VShp)IX5wQ9!RIz_DZ?R@HY%h<oyscR=TQLr!DkyifQn2)?YACC+uqxyx4kYBXJ|xGeRx)6&"
    "GB2YqA2W-v_bjk6La_NWB^{rvZY;Mh52p#NM4o@G#46;dh%XYZH>`y=3AC~@gff{TKeZ<=%C0}QQ7<{SOtQT&W-NIn4m9Vu4X{rz)HKsCwJnpgQ7+~+iYykn"
    "!>m}cXD^l}cezS3ODyRp2Q&gSJ1|)@G^<%St*{iN46o=koTNk?k^vC4hq9utP_=F~D=^J2eJAfQDydQ;MKpabu(x2b53rD?;jtqyI2=c`YqDxBy{uTUNvdNq"
    "c&ezZjv=8O1fylJZze1*8ZPLqwke7-T(>W^pR=>4;Ivz(&o=C{b|~O4U$7A@4yhe1=dai?+_BQ6_AnbEZLL<S;V&CF$S{>M<Ee<SS0x!R5h;T;<Fhn06D+Q<"
    "mN1<!;<i1pPOPb@DY92DCZQy<YO$Rvjj3v|W2nb6HKkdts+?jj->AN=E)iWZNhy4-Ybszcs<zd%xUtZpH>bd+NiM>)@U{f3udJM~x3OKVFRq{{3M}8RT{E3E"
    "7ql%QsUC+gMKG5lWvp(k^01yDoH30r_$*<xN-$rm;<O+m$FPVpzO5^+fSE`(ajjIcS1e&LNvT9Er!ge0CohL3VJT>?fu=X75;0aZkFYSS1hfh-rLFj}X11d)"
    "zOUynATTT~CoZit(K8vlxGWH?S}muhLa|mbRxgFGb)bo^3b87%m$Xu^O)Rf4d^I7cYp^9S9y3xdAhQ#!?lPG%ZX^`7fgo_OQmG&|udr~GIJiYIVXL;au_wGU"
    "AFv=bMl7E<;VxYlRV>pl-mtqF<uGow*RU}#%_~Z+13Ka=#j?~eU^HPHCpQ}@YOLxplP~eJtSenPHa4QP5jH3;?JQt7A2o|P88m<_gfi_sfHc3bJ2inJ37e=i"
    "eKpQA)hwm9KrZzl_^4Ahwx-*pK)7u#=BpRAD5<A3B(e83@GJr`Gb&{(x-Y>h`>tadHZUx*)Uhirh%SDsE;LUzFtHdth&f_4A*&0s+ARSxb1YS{cCL6e4=@xm"
    "+_XofO|`Ty;V(5SQ#32BhBbgSe5eC8{xu&nq_~*0$Szf|HZi=j^03q_1F<l-b*X{0E~LM+86x7ZUnJJ4s3?-K-m$~B5VFpw2{qF+>8|Igz_2(nqA+?gD6Wt("
    "OD=^epeN8c%qv|iM68Lil(RfE9yCFyqAV;lOfJZ*t)GOid#V{SK(hO=HYDUIY%cCJiLK|L=QH}RB`WkT;W3q~PN=msVKnur(lZCO`!8B6vow~lHYOM}N3(=2"
    "G%!E6X|DpbU9R=8+%RyhZLo+lyRr^8^E6hmvaZ=Q8Zlt2a5jWE1uKZJ_!>4h2sUUjlo%E-Dkgw1DKC^PlCi@$GBbiT7&rbj1}KFuR4~mk#WEHzTB^n|HYh8u"
    "+$~HgZM5gAD6>zuzoJw$tT3`Lf1%j1Ag)m~Ca;#WB`$3`lq|h3S*-J_E3p!$DKVa~7O^X`STrOz(kVhA1~6MI?l1|teJG@yy)sR;FE1UjG`PO3%dCE|7PP}K"
    "1}QhVudiGy7c*3~hpuWVW~zM_k1uQ}!nNSHhqNNDB&WY8)hRHnt*n2ibFtvFXR#q9WH4^6l%gH47O#J<yDpTe`5pMN-zY9Jh%Ljf?yO*?FQl|DysV8YNh3z7"
    "8m;51Otn+60kd5+CMIksZYhc`R5V8{izzCxN~SEYGAwSeZLm$H6&q$HFfd>-Z#Ka*WwIYMM6UNTk+mH({G{(VAUBk`Gp}nkDzu8UC9~?Xps<Ur;j|*GSF*A-"
    "7%k;76eHNQG_-Ro-7NGdU9#mYSTLY8d9}N<-l3VavMlzoJf<Wz01Y}EBqTJqGOQS^<}l5wZ!O?7QK>(v5-2vabuMbNfh^3hEwSUSLNS%8kEPil&@Ejt1u*ih"
    "mNA;MmaGspkg=RLNVW2|Uai8op^Hi}YNJOoK($99S~3SOIj(~+7BeHX@2%e+$S<cbOC^~#y|QYrVK9}lo4#GSOt<d7W;JrX?z)FKvAHfObURNnf;lO@!Lao%"
    "ZoBroaHhSwjJmL^&$a5f9lkuk<+R|wS+aV&wK}sjNV6ufIyK?6Cb4`s9I(Hx6|lCpO|i7JgRTuMx-=Cr^DniuTQ4T6`?aqujx0qiSgk-NR4XK)*)S6=I<VTW"
    "M>55=%`&Dlfu=RAl{o?|sIR9kmb99zVYQ|$Eim0N@i^VG;V<_v$*+7bTeP6C9JL=boiRJF$s^pXbT;L)sIxRE(KKweBC%vQgRg9`XtLC{udt=GKd*Exlr(8E"
    "A212E>@K4&+_jo3#4WJ3IjY|ur7GH~xG?IsPOv|&moj}aNHb(J=ca3=i8&-HB(GF17q$GY%C&VZ954Vf-8hx9dN1~>O|B3y9kY|NZ?%0hF*2U8EF*_8d^Vu7"
    "SU6fRKesx#NVNhu<-8ubZ?t1Me6-NBCAuj!2{ZI9^fz*}GC2{er?{viqc{tnHLn9Wcr&xH%QP#r4L41=b29R^iZiD&YO7qRb~&jj@vJ5)xwK5JzO`m9Y%r-Y"
    "<T!}3?JhYn(Xik!2(=rsCbbeYATbrM@0jGYb~gF4d$TgQ$}~E)lCY#VeXy;s8L{xT%CKLwJFhw|i8LiKF)+Eb{Vv9}6t-<E{w+c;^Qr_VZz{T+YA|RoV6eKb"
    "l`^Cu@iJjEudFqyra7J}zprU9Y_#dD%e4nCATjVU?Kt7GW-ni^S+8+0KD4Z@CAHi$<S_TF;T)_mzBbXcHnZEN?=<eT4Y8Xy8?bP&hp_Ut^{~yfcCMEzwKNzp"
    "0WgfT8!!5&O18}@<}Hn|POW|=sx3yWPBEh`@UOhDT(5^DBe&~1mpziS)1vk}qB+?$vOxtppFnWDki6Bk{kz3Ke7K&S06pirNjaP|&OBGVro6X01-*Q+_Pi84"
    "(yL^yj<K6AL@C@Ve<)xpo310UGP3h6m9nj|Wi&9c^sKS0C$;~uh_L0fdp1fWz^dRao2XH=O{lXSt15pjWFQMI=BYz0`J_Lt%O1%pMzjhd`l-n&Jv3pOj;gb$"
    "LNaYE-Yl;$?<cXbgtED+rlB+`TQR7w=_qq5v9Bg9=A;m+bsZhB<)xCXF)jnNQ?c@;(W!W|Q7}<045vdYl&s4vU8kNZ)}+BM0IcaQM=4;d7bG99JgurOy`@qu"
    "bhq;?U@uA{iL#@oL#WKITCgFV86<YGqc2mYNvE4Bu_kLQFR(|fTQU%_?khO3J2fsWzO4bTRJ3F-aIZ(KskC3ShM9G*&M{ChE{uUKb1--)N2V7pZ#CPU_$m0a"
    "m$b1g`808-k1|cQ=OhuhL@;tQcC2l#V5}geWU8wu7br|IS|rA;l_(IcNi>ZpiY)6PNvvtF4J{C==daMLHLet^kFKw#3@iDlJ+U_*uP3Rpj-$w|;wCOIRH^E)"
    "ud+KWU@0pwL8M%=YOpl0=dzfwP&3%D7qL7qB&rrMgf2j_rnIvqqbOf4lC$3=7^oC2^(`}?T`-xY$E8=X2BfVlkSx+3KQK}-ZmzVdtD%&voUyYkaWv^PJ+tSm"
    "3$GwBfidqZ$0t)UxHQx<C$5dIASl%_ZYfx>j4w_u$SjjE`XP2NZm3(U6t&PPu`pIJwXK=6M6VXDezO5Gb|R52K(M?limVs1cPoo8-YONPjVqn5_^6w*A1&>#"
    "W4DK^VlGpw5UdU{HLK*X4lUKC)StDOCM;jEnyJ1Z3oKPEzO{2OBDE+gx}o$j+#^@7Z7)Kto+?NtWwA~qrmPdF8zD!uuca?05iee+Suk0g*R9AXBC`{(O|Nn*"
    "RJE<I7BAs5bT6?i6s|k8Z!P033nnu$q@h4DX0G3^yE5c1DX^Tb53eq(Rvv33d^Gl`sH{^lv9bKHBdTSsEvBTe3akXHE~h0XqpfN!O0R`3gE7~rI;n27E-BX^"
    "NigIhU@%!Eb+Cdo!Ld{_ma2O&wl2UYurJsx#;{4MH=#KrdomOlUZ`X+U9%#krw}c$K8-IdyrK)C*{oeGt1nKo2^hhr?5y9XARPNCQmIHL4lYwL53NM3?J!KA"
    "ldR7quOv1wC^9sx?6Q5fxG~=?*e=gA_o=+F4~!2maWmj8hN$o>J}o9NZZSl%!mRSLnkBL@=&|oC8z%uMgshq+U@g!n<}BZ!0;U$C@i9^;OR`%r7BF6@jwx}l"
    "<+E%sH7qov(==PGgD?E0(Jvq|_^<w~6E1i$fUgKFb1zh^-ZaCpfG~G4sITc6r!st~eY1tK5;UV2GqtX-(Xt?|cdF(q#HmxUp{A&=4>fnPiZGS5<1E)SL$$am"
    "wlHrmO(S5lU#JGG7A{LFZ7evbO)zk>Uodts*|T0T0V=p8R4bCGE3I2Grm*X={jlaScCYm$NHDLgiLeVVfUwD|1||Tm4=rjU3#eBtb*A#HuQOe;>!rsuyr4v<"
    "EVR|Jtgb&RH>!%Xwy|IsXSE2f0<|45Pp%&@WwD|kqB+hl8M4E%`?9jI`nGH`!Y)`J39#O<tuIlr4=y~fHXc;1g)qycCa|tFeXQ^t4I$ntVx~(jWSLYgQm*Z;"
    "AhfnFQ=yqGPP1(<4<4Pgn3fx{H!p6n5Vf1Fe6)<QD5#mUEH5UrUZo)~qcm$W7OJ|S8ZBbBW3qq~#GP5PETaOkC$ICYj;=l`Ock^+xE(JlNv#zp7%iN&vnXk&"
    "IHn|<A}Yf#S1@2OJS@d8Dx=z>2)5&>D6AYTiYJk<*sMabbfJ~13a6hm4mBLI=Q&`i2rL+_$)%etR513ihb=cTE+-N&&lt?JYc6ReEUWmaeXKSu4y{fx=&!IR"
    "*Btq<cd+xdIW0#o@~j{-N-T1$53j8(1g(51UoFit-z-Tn{j$NY0yX=vp)emWN3?|}_bHMuS|=>B11YVrZL(aeWi+0$vo!uRCaoW^-zz*ZG%klU7cdhr$FX#<"
    "J2kK}uBq^@WU=0^@S8q446nngo-EcYO|Sy9j5CO)gR$PSezL<ci>z_02QuQeiM2DV2dr1I^&$AH7ba`4b*5#hb|K`j!YykquC4m9EU#%VKdm(|!7V4RRi(MD"
    "j5Q##La*2}9k3-fiMCfTX*K>TAgzosA+WwGk+rO}ldiL=&a1;L_^xLiG%$-R44ks6^(=2G&9Tp{)+FdM0W5;3Zz=sGzbKipjVc>8YqLcxaV6O-%Oa_)zcfcI"
    "g0he=PcOYR7omMI5wMlB;VN6Jtu1gfsWONvD>1GveK7qnIk3?oXtejX5wkcj(6gViRV(MT=%}}>?=HzIyrX|F{xO=Z6{@s0%%~VFPN7jUqLrUC{;pCmxUjIX"
    "qZ%lq;V+7()vuG9<1bdL%rDp~?6AqLtt|{NpD4gB^DOJAp)by<$Qz3;v@Iqt?ywgmd#*(<C?ZiQ;w_LQJ}1H~=q@&=R4IHguOPOjt|0NHd9Wm?Q!fK4ASb=7"
    ">MDw`wkJ+AmMJkX4zgY}x-|o+xFgXm+a291<|`m9jx}O1U$eZSWU`zzD==d?o->M}AT4OEqMYut87$Z-mZ?~?wW#JJX_yQlEGo&O{i^Y%Qlk|pA+>O<_^^p9"
    "x~MTOS}Ytj^sk>RuPH#ZgD%>zQ8g1G+$}#T&@$hmtF5;(TCq{7-7s9W@3eEatuJ(`r!DNTV6SYb=AwtJud94439vdH7AZ+5+o<^|ovh9=W3m-3ge)~QFq;sh"
    "`7Mzx2&B`s$1N!@V=Qwus<DkP<fY&*TP?t-EV1${2Cmy6lP|6*v8XaNDljLn!Yuk9cPw(HMlQjumne-Yn=c<IMX&m;3$L^k>MV39j4OkrJT5-5@v>8<{x2&r"
    "ex?K*MkvoD$|MynudSsfd#Hpo=`L5Sogwuxxh@hgx+`=mVXab}qAF&u4JooGajsM<3Y<?RTdSj_*Q6aRC#}pX<SGlRB`9jFw<rfGH7k@b?ktO_TP;Q~Ke2+Y"
    "zbu<Ch9-_PIy9-Tb1RB9y)juU3oSdW>ZL8F9;ElOg|XN&L#Y(5BQSQbnzB_R)-N(82&nwB*08ImOstzPZX`{z5v%$tdNo`x8Z0}SL9ALU6EK&r2Qn5osH|-z"
    "Vk+pQ6DsAV#ji>=P%|<u8L(cm-Z4hB?6sAzg)-2$pQvxJB`^D}eX{H`f3$Bje>CKz@-QJb7`OVbc(ie@7%4KTwy<@tn6F*0MJ_WaU#|nLzqApss4AbMv?Nfi"
    "0kV=V`YoEU%BqPdP_zFoH?qj92ez}WQ?MVieK5SVd$oMC&@mIM9WXvJSgj7V+p!$3@UnF+s;?)n&#y<U(k%I_B(009O{HJ2JFWV%cqrzrSg_`=+A#Yo7#>ly"
    "i!7L}T%0MkOQu1pCa)kgtF725p03s{+?byi*Q_rw60+Hyaj6J0)1rv0*|Ds$@Fd$Mu&tJ)jw(qca3A*@<tk1tf}$NL95A~vn=Ue=(=1-F$uvl%^sFhdYbaPN"
    "LALCyj;pyP<gjutIVfc<fGF9r+cGMzOR!TZMxYL@4X$IbwhJe)I<R7~y0HPWvX#G%Dlo&V3NSsYBdC+G=%@B4UaYe$v8rgJ2d*Tkg()#BD720(e=KP<W2_@C"
    "Kd&z<r6ugD+^v+VO*2fi*)XH9)T{Zd%r0{wG^}JVK`peg*e40ECaNAN87{l2{Va~8TC7Yj!XS;Dmn{7y2rRp*wx`sl=PkM}P^cQMimf)RjG>3CCZ;N;`=Na("
    "*Dg;n=`YW)10;m5D7Z_mU9}RLy)}0#rK~|OYcGv5WGdd7PBY&z4ll1ZqO_PV0hS4)o2ue11~b~IE3u6&r>tYKmn=H7a*($!6R<HXS1d9yuQa_S53$fNfi9w|"
    "RyD7y2%N^WkS<NH<1*+p7O0@EuC#+PL^P@*hb_Ibx2q~OZzE-~sj>5`*)a|;yr%cC=&;o-eW^2;hb88s*{^FXnJfn;qON|V2OeuLn5fPu-7fX0xu-)M%B{30"
    "0XVO;Shu#a(XcnW$~#58vM^&d1t~nXQZj$JQ!G9+qr4loGcg%4nJt;L2sHk)P_{=n#HD68Y&EtzuRB^bXEzu*&$K=_mbGEGQ!N3u#H?Jfoi7WmSG*m)uQ3Ze"
    "cQ>UjN4UzZikz}G#VL+4hBXMa;J2tJ?>h`cy0xjbpgG(<{5fejf4meo__=gAvY`gQxHj`FD>{?CDL4nfRJohEptW4Q<iCZmUA$T}V?2>K+&Hl}>^g`ry1$n="
    "H99st)Hq!-o3>N3J~h#{_B7VK__$U%CORBKH@d~Sf;$4N06=I$gSw5e8o4hw(JZaJUpUh|D6pHkb25#%T)w2b+PoGx{4Mh#;XKp6nKiVwajokz8#@L&g}kje"
    "csCU+gSdAzIv!56eyq7N1~~L461SlWBRobz?zP;t)H$L(%{f^(pS&cxRJo%#0V^}VNI3Q@vpNmF{Wm7SPPv=8Vz`pJRKLJAHM~MJ8$1Cy_po(0raI6roWFQD"
    "O*&6J4>`ZHL^r{<VL00{F*hJOxwtktkU3vI-nt38mpfspqCZ7K1G+IXy16?yyDM3|6*=5Ix~%=UF*0MgGQLi_7C1^d5-@wTs5-*FHZ+~Gt0n9x89Q1#H@u!W"
    "PB+rPAwY+>YBM>zx46)-mo?$B5w6HKax~7rOg>$;-MlBf>$zdQ(?A5i;5sb3BCv8iBR(5EUBB8x`z&O!WTk60g1DnYs6q9!t3h8oUA%n2ZaL7ePP;fV2SH`Q"
    "Wjbm+Bsk+KsWiK^^|q%iH8tuvPPi61u{nQ2g1c9_k2|NVv_Ee`+qw5Np}9RbA}{K^I5)98q_g<A9x`3H=DuyZhq&oC5t?5&9XzPMqcw@R=Pu;2!#Z(0yS%_S"
    "%{HDbH@FC~JT9d+uqUItel}<-2)F|&9X$L%d$S9+@;SymUOG`Zr@R2X7`c)-a=0qL!#0o|G&(rGZ#YrFzPM$%Z#oaWq`y?OB)cXwM?4BT4mJ|DyE?orEWpJ$"
    "RXRaDvpAG6S+_*DY_Wj3g*F7bLb<Fs{5ft!Q@c93$U8o*kw1Du?72!fAi3K%=d;edayb7yIjt$VqA{|!X1)=+7(O>SQ6?F)r#h~_%{3&s60k3`0z2+HH@uHH"
    "ZZ|P6qqj;h8ZkXKma>+(DK>&JZ@BD`3p|lQd9pyZ6FJ^Jayf%Hm%QR84Z3_dLMHgWN;u^t-#T8ttvFV|VY$e;L^L0~VZVYhD!f!QL_EnlOt&t%raB}ox4)`5"
    "2(oCnrnHH#1h5IHdbNA4WxU|Bx;%un;jZwrk2!!o8mz1!7OnNTi#`dVr8>DQ;H)k{WV>Rwb+4K<d%1%>T|Y8C1FDR*>pU#1+qWM)=eOiG1iH(v7ByC_y*yzs"
    "@UTXXfvXg!8YmvHiZ72Oh_6AdSFM~X$tT&U>a|U$*Cq|6Mk>`Z*({bSxG;n+jVQx1Be$Hc!>n;B?5rF%vnC{}yD8MNGN&dbFfWrZ^sas*XE9T$dZrt)p(F;d"
    "bgsxSJuViW2P_*fb}*f_aIW<(@+gw0`Y04DlCO~{Ke0J1o-8)8P^$l}(6C;qv!>mh4J@&;LMv}E=$P@Zm8Es4Uz0#9Rx1dsO{#_{%B_nghB5rDajGaSKeEFp"
    "jHnAK4k)!R1tf1S8ltzf3ayo}7pw%Wyr@U2<gl)-ysE`AVyZN;MxZIDqp)o!p|tO;a;@2?8m>qsrl_m5AEIC{<tmk`gRr)(ohoOpjW3-fU9P01OtGM)<*G`p"
    "t*COK$*5?k`l<b<yB>!h8mxY-%&Wv6w5p6EzbrAY9v&<)AgEd?4J@&or!G_>0;kw8w=+H-s-zDlbE%vx*(^ISJg=)QG_xioryTwjy0A5@a;ibA9<42zrzh?v"
    "WT`qVa**7sjj2(sh$(6)lAhcxIJC)`K(0lrp)cy4VyhG+Zlxa=!K%Edaj+j7K{17|S(_rJz^JS!ORiz8+pO)RO{V*-K`9X}Gp<c8L@b9R8?pJTeyI>86|bn6"
    "-mWz$WUX;5Zl-Le4z50=_o_E4WT`qSXeINbkSH*%ksX6H6{iNPATO0EdNBJRkS$d(7d6Hzn6b1dLn#O{RWOq)w5bg#ez7~L>nic2eksWw0j(9PL9j0$?<Nba"
    "CaZ#=ETk~3jwcMRNFD$&p((1YcB(@upD3LjL@@WHa3~J1QxmfnEhSi|+9zA6YbcAcv9Oe>L?q;{{HUC(FDKBax+zSo?4#c><fdREd!k#YM6Td06R6v*8!Ex7"
    "YNs);<|@o3KCr2)NThWk>ZOk)*Q&9l(TPzefTG5totKv&AgJxEF{s_Fizpbd{xP&LC#)l)9jrwwRv<jBOewu9{wss6k+0Y;tE<{6FDnAA(y~G(k*L9@fg&v+"
    "wk1}r;INaVk1d6ooG<XQ%CVp^D=;xA`LVeuaij~cfHIIKrLy)a&ZK}S+aGYVQ!fWJf3Kw}2C{}Q#hu?N9jl};4zAIr-yn^Y!Ym4`q_mkC;;DinW+>sQ=BXMo"
    "8lp<7FDDo+=_+5T5HMq=DKX0@GO^zwdmnTsXR4Jdni}<^;UqGxtD(Cp{V7=}-J(~sQ7L#HS}Cz3Qy|=|1Fo1P2rEr6!!LEP%`Bd-J1p!hqpkcc(y11%xgXM{"
    "E-y~8uB>9H#VAfIxuhnsDyT0a&?~zoG_jf_3ags46tT6azNi_ht}8hx2eb(=o3K|blqy&&r?m{TQlx$_2eWsx9xCQ2eyyA?T&EeTB(Jii(<v~nXRA>#FRYa$"
    "4lUiNR<Ok^a4ga&IIfwq+$R;RStt*jU9hyP&MaQBQz?9+(XoFl;i?s&*(>9&6R5=`BB@&_YN_k6Mlfoy*sn&i{jE7A-?9>@BP|rO-zo$nsx#9mF{N8DyQqaL"
    "39J~OGOGlkyd}`EldMmzr!+?->aF6KRIW;`lqwOj0;Xy#Becr0HL!)OBQVIUc&zFlQ6{@9Q7a*^sxVrs<FGrpxvVa*I3si%XD!k!$+LwV&KNQ+(I}lQkg<*~"
    "h_X?Yw=wQ2+%DiTNHGa9RU)`4yD#1>ov@v)sx3FD<fgbIN~&im#IC+0EwTG0uC7Zo6Rd!&S1sG6AFn91?5%5{03~a!5-Ck4&MK2H*Cm^%l(e;})~+5hco2WB"
    "NFIx=lC3eTwylvZpt1rmaI70C?WSxfNvaSfZ!H!v!>k@K!=yK`&a4fvq_D%RN}Mh!Q>dpZT_;7Po1}d+aItB!!mhBe#GXhn0WY2{>?{GEfUab*g{!i#h8|=l"
    "HZ24q%q@tfWUv=7Um)%+Yp@NjBQxQx>#ngZowJOn4Wx50vn<4>fgtKD{V*4-g)$W~TCIPoCbAMS__dlf%(IR(t*ACGMztd&60hepeX>)m;;%fi_a&yKXfmv="
    "C7&doKCrp0mM+FIX(lr(0j--DM<oj^5w&fek*_wZYb&=hPMTY$9<5HVr>Z(MUa+635g~6U+cBT4CoZ9{ttd#c*{s$uhqVi<6)*xLb1^I}Zz}>XBd0?zz@gtU"
    "`>p+|ys;0gD=mpFqb~(4dorITG9_Lvx3T}QjVUCpP_KkA53qMFLa~u5VltGRj4ckY0jiCnbFo7zzbE@MpQg+)SFO~svMB)=2rpi>k}&Hm&@m4#I4OcErKk<A"
    "EwQ?zIxo#HMl5b0D6E{a-z^<4nj|T*)+qg@g|x{dP_bCHcO_S^sVa~p45@1*#IR>DGOAsk5w!%IXDkh<F}5zR(JkmPP%DzNAFOpPV5q35G&D6G6QeDwrL<MC"
    "(5A+&Gbm@ReI?W|WF|MS9v%s?J1kPG_NXE&5V6rKoT};^!7Jb`i=fM{CoxbPR-?bO`>a2t*`0N-o3QDze<_c%SFQG+oU}<V@Gp`n&M+mf&oq;)9V!B|o-leP"
    "Un7Jkx-5&BMX$iH?4KnkzNJF2(j;84Sg}m4CbK~rL9Ti%QJk==5UwvMFf5TS)~~mza-6g<M6qQtx-^lQVm7*@46@WJ-7AN$SU1kF0V<lDt1wcqqN=VZ`l@26"
    "aW3g9UXibxh$mPnw=DN8+NpxCqA1g?Y^k)Q|1Lf-j3jol$EB6B$12(<Brz$h4=q(JA+awXXRysE@1~kBl&m493ZUsMeWkrCu95aDyRrnPMkr{p8!T8ZI<U_m"
    "Yb>X)0;gy#Tcq@)Lb0hTQ!%)m$EaE<C9!HOL^JxOt|l0<Sg2d5?=YIPzADP7!=afjoG*H#oU$UW8L<PXC8)9+>no_Mv>+I%cPhX!oTn_Pqc0|{E~Tigx-<1D"
    "BQ%Gok1?jGHK1!L=_)TUs<Cve6fA2f0JEAL-Y}}MRG<W&g0W>V#inevH#2B7x~M8ON3Q9xsxI@fZ7Zd;i<UnsHLO&p0Ii-Z>82j5AFwqm*RN<RdbBVn87OHi"
    "h9Fg)ZmCbH!Y$k=Bdw~WIwqL3MJ*$$U#fX5FRe$b7#;;Lg`!QYtR}doBdZyy*DI$mj~$$_S|=+hOs^cT3?!>An5dT`X`1+~g)I-QS*+(F{I2mPbF2lhy{YY}"
    "4>Aua$15?U6Rbk5!6~*UxhqI5OtW6E_ozmldn_`fT(3X18=x_)La0NnhbJ|)rm%!1E+kf<+OUwRJ+LLS8nkz&9jhU%Triw2OQj~N;<HGaeKbKPB`u38PAUqe"
    "9H{THWTY4^grz^L{-sr;NUt9)S1LZQ#<d|Z-7(p+&@2BiZL@f+O0B%D+nzYI1tt8hd9R)zp0P|UJ($}rLa#!x2`k8~Q>ltAC>Qyk)T}V7{jlt=@vu~`B&A$0"
    "(YLOvqM{QHJ+Y9f->?m-DlJE(QmpEv7pVLxzOlWsFR&mflq*v)gsaIgZY`>>`l(YaAT2JZD6@^6qNv_76e^*zeXHQG-LLH|W+=|AHm^XbEU*_Qc_rK)c&se6"
    "K&qXkgDVHESTJoZQ?1vn!=&#l&$Ux5mZ)<olcegKIj4)PHK~TMbt~Ag2e?qMGOS`T<gGFx?lftsPMonO^s7U%;wBv;t}&Xe%du^s0<2`9KD3~#sH$GB-X9mA"
    "@-MBe4I~SkE~~vRZ6?jK?I#YT)}xlM(Xm;oCM*iE9<1#wQ>i*8=`dTfrkN})bTIj(;jU3DG^8-58a1CXTD1EwyswQf^shCpsVGaNVywQY?Jbb0<111q?5_ST"
    "Ml!_}R<fe6g{$W*^{wAB#<OTKAfR0=&MlK2JhYOj#w$sziX>_*1h2s?dNN0_8?(f!f~<Hhw5mEQhcXH>3N9Ngy0X!vV6h`6!6MzOEvgx(RxI}@3NiYq#Vlek"
    "2PiG212JK(v9Xn{`YT(mO|qXTuqTA2aVS75$EcMip(z2RVWnTJI;zPk5-g*r(;!4PYcM6MH?BY|a3wOec`!*cOfJl`m94fd$t<cV#;#hTSF?*OV<&8`Ewo>="
    "O|0ju@2mi<q_1_aGchBy5-=q*%B)_oO(ylR&MjFiqq34S^b`cLYOtU)UaN^9RIsbGS~HQazNB=oVKGB18Lqys?Vo_K3aG9qI4lXU@wB9%c`#cYo-N%XeXsJV"
    "maA1UF)TGRLLOkL%P6=O%qdN!gQx+q?y)|uSuUh1O{(@TG9HUE4y+U})g?+a6fk=<WHQpRv#UEQ>MhbL=doBWD6ko+VyyQri!kphTCy4{|EtEV7cBoV=&#o?"
    "C86)9H>1F>T`(dnovt#fGok3He=Uh6k)b>&ys$5xpC(@`JS)E~jjGixUZ<xjUnoQ=o~{BR^q|@(wXDw|Z7R?uv>_d=dM#ElX(lnWqAX1&1uy(FUnn)EsVXik"
    "SgAM}11W7Nb*lL<Xet6H?XttM4Kf2FQ>(8o0ItU=>!OFSC!4LR!=eteC$M6$tF0ogB&-i9m?W_=g|E$@z^ss}c_|Z>(kkAu5h|H5v98Y=akzx8RWLTM^ed3E"
    "F0L=7VKLh;Q7tz!h^@gT_$~RT^D%a=PO+}8@-z6MV5F?FHmorz%BfDVUor!+BClF2+%VTJ%dFun2(YKNDX?2Daw?WDKrmjfVl%+5Q>6l_hNAl;aVP>Z*(gA>"
    "1f&h0{-g)6Loli?TB?7ly_`C+I4|%Zf18LUO0p}RSSJW3pDo}mRHE@Oj;Y-&11xSXc(8jej2|5=_#`tbq$u#Ev!HvYa;eQP7${(&Aur`9XD_ETq$>R$G%Fz{"
    "h_SgWq%f7F_@C%6LM}EhSs_idaI6<A0<6O=bg(8QwW)n9J*<4NW30L(QKu#vZ!jM$tFHzjMKGGK0IveEYplqxswu0Nh^(P8`=qiVwlMFgq$jnT$FGYe-Yt_R"
    "N2~~|1S@+k8?&n_1+M(CWHB?Xd?`F7J}bAP&$RV1a<NUa5ia^OHYiFlR<h`=f-v*68Z*_Ytuf)T2`F4Kr7ae*L91FVEUt5?qbU8Q(JpzZkS^_zunrY2-KY?&"
    "q@z@?HL&xkNiXcMQLK<LIxPJxva&$1btx{cp`2l_f+N~5E-NLkU#=szp0)-u`lGP3lAx?8XeX(u)hckaIINwg)Gs=)Vl6kZlCb`)!ywx!gs(XqYA-J<V4~cq"
    "B&zzWt0zFMgDOxi46dIk?JQa>1f&iyZ?QF+q_$_MWvZktQZ5fJ94y_a;jG3j)tD$PQ7vGrZZ4A}b2IHLbgX_XT_sU1nV!M1EvfymGA&i7ZmT^i{Gt1%Ya*~E"
    "R<L*_6(uVii!6h!gpyw_+9?Ytuc)mlr>r#~Ij(1>-6_T~BP!Y`sH!9@VYG#y?jNV7;;1gF04{1SR<V1qnXN{sdN8)CwJZ0m1uF8V`lxTF8nEFg4yWj%$1C-!"
    "o1h1)W~rO6<SDx?FR}-wv7{Qen=fJ^Nu^pTt+HREaT;Tj=qr0JG9qs*NU7WwK%4s|)v-aS?WPm1I4IaFm8Qlh-K2mf-?3n+oh3G`Jt*g@yeeHUD=99T+>x;w"
    "x*<Ncsj42VoGC_<fUNeW^Rm*JY%ZgiAu%DQc9}IBx*^LjzbECc=B&~&WGoCZHKM*OA){Bc6|BOl(<$pH?zCU5T`oecIjZchYp&d}AS-w$L$#|a3^VnqS0RWl"
    "sv`cf39>k}?J&f#p|g6g5-eP<T(qt#0<6}sRVcZqov#fqY%GN>PMXi07pZTo3Z>|selR1iKci8xGAvD!N3%Au*eNi!fGQTTT(LE!YB3`#5Tsu$P%XMI@~@*X"
    "Wu^kC>n($@Fs;t0xGD0mwJX-HI51zYAu!*qVk3z#8!RWa6EJ_WW3UG@)0}pznzTG75i&6>oHqHYtTH_*v9eMiDK1E%OfZnKq^}~Z|1^RdCaNhceJw4WqO5DM"
    ";3WMl9;qOx8Jjk*O|#*zKQSC7%rNsbu&gd7ax1o|7%wET{-p{qye_aYE3m_@hp$N}8z)yT#3=7DP_QX0YAy#XKCLe=gr^rQIUheSl_hx|G_ldC8nThGsVoU9"
    "ovoufR<wmMek&ojQ!_X<N;E#MAGrfI+C4Kkwl`ooHaHWo?>IO$Au@!q*s%Ps7C8&N1-2rk9yl^0<hZl7G(D&=DJ<wZgft5-1iW7*2Q{*-!Y<D*wYre6*)$$7"
    "VYfIo)Vhu`{kLzkZ?s>$T)2|2E-}|E>NW|z2dwG2$}>kbr!c&<DLS~Wh&6RMf-v~FW4D33QZ|P)k~ny}_cnbqbG7t1<}Ql1k2N#2NFhbF<20}}uRVn{(Xz-j"
    "!?IsG2)gSs1Gq9Ug0(uUQ?awSYc;;Q=P~G+Qn})@$Thw)dp8fdJ~_8GuQ6CMN4fVfOtt~LpfzDD6(Pwb+cX+2w7M=e>oA|R7d#C%mpXwqH8J%z<)$Yz2|2_w"
    "1-A?~MY^;zLAT?v5VTUfO}J6G0W+E^2scW-cdZn<Gc=7gCoXri4Lbd<H8r3(sWBzFPPkXND>lP1;5QSxZ8vv06t=54^)D7P*EJ-wQ=zCX5H+BgqCJK*-m@Mx"
    "gR|8+bGpSd!nYMNzASU9xUttZ$Tj`Cmom+(jJYnfWHrMwFgNG95IHqAgE0d%61mW=7_KKgqBc1y8L0p*l{7Cg9J}8&KPeZq8ax*@uR1HZ`Y{tW`Wg^4I5})I"
    "V7NFm`m=sC*)>Z+qpZX{_O)s_uQZ~z?5ohVi7@xGVL8LD#4m?9c`_9_gtA<{zch}rx-w$9hbd;RN-Y$u5iCBl#W!56@1lUEA2bL%e<_Bw4>#ek;lQx8=sCS6"
    "BeO(0E4sojE4U9Z^C)nmg|KHVD>VJOqB2pcOSyis0X11MB{%uGK{-`6kTLQyE4hKRLa)+0fi}6b04Fpcuryy8_qqx-<tdr04Lo2pu{shwb}{|6A(*@~4LS%l"
    "Nw?)SX}bS0x3{XZ{4Qy{bGXs4J2HnXvNkup#;dHkyELISnlRP0#5o(THZ@f^Su&Wp+%ibIP&OeUAvo^2h&OIIv9yXfY$jMT#x*pvbC|BQ8#Rj*qCIsr!m%_p"
    "=d*7*b-MI0V7J;aOE+VwZ?P#j*fa^d3NwGOX1TYsH8p24kv9XnXE`f2RWdI#B)Mjt4=_nQ^);xkx}CNup)_4A5xX8W1+cBC6FdMj**dx~D>1OPS*Ut56FI;%"
    "(Y78oS-Jo<qPDKGf+=XcT(}>wQZ%0^lQtr~O|U+?%rx^g&M=R(4?2;oRW+YDb1^cx9yO%9J2r#6AvoB%Y&TvtO10cL=c4~JrZttZ^B?Fd8a02jojor#nz9l#"
    "raViyTt51`a6a+5@U?_AWIr*b#<;6IJi6;WJv`4ohq{%z4!8<GIjl3f>$*m*k33m94Y!xAL$s@@FS(jLFT9wwx;)>#QMe?dvA!6yO}gH({kILY6|fPyBE8MN"
    "O0o;1MKl^PF{^E|0x>?bZYjR8^{Kk5`K~Q4qqOd<L9xQHcB!7Q0i~TS;vk)~AFEZg1ua7~V6uiZuCysI|F49wn;;Y~eXzB$3b1)GSFUa>w<E@^fh+{FL$RDM"
    "SFJp$b+LppDlB_2yDZGHvZ<;pWiGw3pspRTb1N>bt}YlBDkS@%hcLA)0hJUmK(RZw+Yu%#94C+~gR@^L`Yf<DNUhE=RjeW{u`MvH{3{MFvb313J&<^>hpe5l"
    "2CgKoKC`B`K`=z4^Cc{(gR_&cfU%x01FFZarlGsA>mP+M$Eu5}z_9=>B(Z9;!mQA-P%SdBez5E{t)}Lw0<W2@kEk0kH8FlED6j;zAfik)!?b6wD6d1WaWF<C"
    "sH$lsfhi#*p(KH_^Rr?k1299kIW1JBdMUpxnJj}Wek13y+AI64+NYQrqp(ab87$AG@STGxc{JOtf)p#P#<R(ubgULH!>=8*;4q&wTq>0-?J4sq>ma}-POqye"
    "X)k1^7cyrh|FM2B@Tkf#;IO8vcCa@slrVQKhp6bTAhH{^YAmv_MX&xY;WE&+g(HG7cC<vTov#!)OEC~Hdal*3@w7`Gk0>yzNwsDs^RuQY3aF%^C9J|TmY58&"
    "ZM8Y6vYlbFE3ZB)*RQ;=l_u1$A1x0sr>PUPtEFZtc(OyYU@2y<OS5~bSF>xiq^;(YK(Dv9V=kX5$f^}0NUKY%R;P5cGNxB5X|JR&L$&Fv{xG(*iLFnp@Ulv)"
    "_9O5uG%h+Nr5yq)ek9E^v7{L<6Pr(=?kGbkwJsg4nV;)1GO3*)(hjmEP$MEPh_6^I#-!h=*|6TMG9+=M1TwNK+??8~wJcFH7%TuL7cS?n&LKr4i79O*o-D&8"
    "KdLLRyRaR#Pp=NG*RcPtJuLvSd91gvXRury5TQq*aIA@_YAUxQD<vwaKq^70^`?@ocdfFTFt_F?l{Orp!Ybgk4X`+^b17J!l^|%bf-#}9L98;bDK5P&b|C&K"
    "-!VU*c(v-Ytgu@)b}a9qTrJtNbF2*@aW1zsW300;x+MLuyEDkGjjijYv#fhD(k)dqaH_5<rZoGfhnKG~?k-ERM5HDn9k%c>=rhYS$So?fcCxiC$Tu*of~w*m"
    "9<Dm7V4fMB&Mdz!q%Vx8$|s>L<|h*_ktph>sj0grfhig%nIw;=gQb3~x+%;g2OB}K$|w%6XfgAxim?MME+p2iZ=<cKaw-9-FR4<k4K44j5+xI?yRjY{5G_2d"
    "&oGswdN5P0YOX)Fmy{YbZ7}FC*QAayC@>4P>n=pDxtNVF0Wfl{lB<9rH8W?kr?4ThWiOzm-mO$9@T`|8cqF_rA1C6l=rG@+-5Yo<uCkS<2(Uvej+%9x)GceE"
    "Ev?V20x?oCxvl#p<*L}MMj*v6yD7A&(61@5hOz*#2`VWueKLWdBQJ+6b1cXzT^}1IMl6}Lin4YzM=;1RY_-gxbfb|nZLn;##<*TMUndkUUbKXvq_*Fz9JOp9"
    "7%g|Pk*o|K)vsMHY%qPSxu|5ggD9S{5-q+hf3~$QPObm7-ZQf%oGtON!88J}tf@^Yfh9YwO|D3qjIhZxI;%-6!lXJbJgicx*r;AK*sb*}P%%pxmaeO)fGcJv"
    "l(Mxm*Qv#=ajy%qG^uekMJo@qk}`y|F0FF3f-H_N03f-tr?M)g54D0Y$Ty2CNUp=L+pbBnAu0wf3$a2hRwtRK)gc}v=d+JABBt7<N3+DO6{a4n46|ygXPaRu"
    "ow5xuAuJ0p&aQ1MsW0`bN39McQ!ykobEz0Hrl1C|V6)Y+(W~DoOCts`rLKCbaj8bJE-v%0pRxurF*Jj#kfQ^#kfN0?&#ulado&WVN;Fh4Y%g!EI5d4I6fr@p"
    "JgQDH1+{@KYM`Go%CuLchBCf3Br7K}|E>hI8l*uj+pHkCQ>wPE1FZKl?kp#-g&O~yNUi!L*|fc@u{M_<=CGx)K`{uj6}9-TmaK>`S+ZKJmnQ@%+c8Hc{U_5M"
    "+N+_o6(f4HyC(`MD<H!qyDnC(7BIjt52a76qAC6*0IV=6c`V|n<RvYl!>xU=NFrS@R<1)XJ~A?*?={e^Yp%1e*qwT+MJa0)%d%H0v@+Z?douGh(zTSOAEof2"
    "EU=d^sw<?csW3aQ7_%5O_^)oP5uR2wQ?h)l6SA`~!Z6&kf2a{Ei?a_b*|I+{Mlv!n7OZWsgR%v%tendxSg;f%DKxsPS27Z<MzFLj7_tnm*Qg+?_^nbdCa&5i"
    "8mw9_%q__-(51XFjwz0`zOMqbUaPaN_#*}`o2b7cPO@gMg)OfqG$@fVYpe|^sH;&j9;ZpN3M>ONNi3u>$+McZ|1Tsl2eZv4&#*u)cQpViuq=tB8!|Vn_@YZK"
    "doN+DMltOop0U|65)dsgJ2OVGy(tQ)Bd=hrj4Zk>+cCv2^(;TGb}R}oO)<Z*;;%?AqAw#hJ+wwBM=<^@DYL{kJ1}7&S1YosQ8cnOWUWN3{EcKVLAA~pk+6yq"
    "M=cLAY_$@x+^8n76fGSsGb-IQ6|7q_Ijf(ppRuvA-=#mZ03$i8-m3B|NwC7S$+3C2UZJtM(kj3(oGT@rt|;ZD#Hc+ne=$U$Shi-Y1~nM5kF*!E7PZ_eI56L?"
    "AFXB}-mXL?{UiCDN-Vv#`kGO(yRurby)D-+Vlt;NucBX~Jt;q&mZ;pQnyvV)La^{DQY(x$t}6>Lx3=V*bR&|o=c^i;O|vgCI;=k-1u#IIOswFkfH9P!wY90I"
    ")Ed(tN-e@L2C7vwM=<}iTBJKL11l7-pev=VOsnNGk*r6qtut=039-N^jHhj?btVa@)2#Tejx8*$p|t%hJ}`l=nzA#ZZL}$}K%_e?VXcKImoa{?6E6m)(yS3K"
    "AFM(uov>9a3M-p3b1+u0ud%(dMk{DB5~e_|QM9_Lfilc29;q8AIkVre=rEr)_$=}#L@3v#-7E#PWi?GQ`!3zH9-$vFVW_SvwXXLw&K$2UPc73Y`KT?d;4dL9"
    "7o{Dtb+czA;H!AG5Hbd_8Yo64zpI)dz${Ivwye~r_bm{#O`<U^QnInJjwmU%hO7&u&8QAC2O@PX%QD<CXN<qF;HsS{c()ZWE3s5EVXm|>k*-Cq6d*;VJgm7P"
    "(jtJM#jFc0zOS>fyD-Kj4J$n}ik)684J)WHwWl>N4I;^|EUfq^bgzA?zOpl{YALEPu%?tW>!9VRF(rK}L8&M-TPDycma|i_JE2H1_cQ7;X)o6(*Q#)@M64_%"
    "^em;We=q*7_o?48mabBu1Sy2DL!a-e3N0NVH<cG5&a9*|T`1kGCMM}Aw4dCt`LN)u1EmkKhA;!J8nnWxU@Y3KWi3OW+^RmNFE4>Gj3zC#>L^O3nlMtNUM)cz"
    "Z6&U!->nQSk}lCPi!AIcG$6LJ6soc*aj3hZvMS!5ZlmTTDKA#6Vz7HEU?^5E$gu>bN~t9;>oKUB$g0DtgD7#Jy{#-O<gK=&W~{O&V=1pO{w_JD5wHxX$+2vz"
    "5H41+qqUZ>rm6KW4Ksx>0k1x^cCx}C#;&e2v?&%Z|1XU)1*;k)-J#F5qbfYGXe}VIJ}wxmd$c7kRw|~U-6#hzYp4+=e6B&R^fc8ge6V`3IkgEf4Ji+>=CoKN"
    "qpe!80kPPjh%7`f)S4%)lOe|~#V$ZFA1v0T9jWRqI4_PeeJSuKS1QOc`6wc=lpK01V5?TC3MjfPmM?m$%Pd>1S}L`$hbvPr3^47T*sD}74VgYLPbq(>KP`eR"
    "pt0O4-Kn4{BrG4Xt0dW*u(L0)jG;XxUag+3U$WvXsV+RR_^e7Ple2ZJo3Yp@-7e2A|D`0hBd{5;-7&%_MlTbsv98!E?6Uy1HMD@Kv9M++>9iNN6|jmaKd?tI"
    "WhvsZ?=)d0w5>|42qHT$A1$V~DXqJ)vZ`FG0x*Ct+@hnf<S!$sU7-c2B(Oa&9Ihd<<S#R;ceFmYDY2R<KBAEk`>F3QHMNl?4JX7cA}Uz0R4@g!-?NFaQ?DGX"
    "3^d^^eXHBFGqCQk1*McSQ!ux#)GWj(ODDP}Kr4ANYo$mfV>6ts53u|!{x2ye5+D|^hp){oaX9HQZ#3Ak4l*IEFD@UhzOZXBX)U+1Y&7&PI4E^AB`x(WsVHWc"
    "7%5S#{Ulqf&nYo3y)Sn$l`eWK^(rAN>@R_;g{)5|wlFy{sVH+M2CQ_aK`Q~RYA8c7xTTb+w6a<*-L9IZ&9AU9oh)yyp)=&IPp(`Z*_w5)zOvdb0wB&Vp)8Ij"
    "wkwh>(JE=Gb+NrI|1lb@<QiPELNNlh)u@IsupUq}k+M0ob}|C8ow7hKx~EMqdaf2Ej3lBoRIE!gs3`xexhc9ZdMFC0O0sh>D>2q9nW-)_c`tpgbues&9<KAQ"
    "NwTo9M>26EmM=-NT(T}Ky|QbzO)&*8p|OIdcBu3&g0dnh8Zk|<X|sc`<gi1u%(LFE{Um)TPOyY5FETeWud1gjShCnM45p&Aj-~7y)1$s0I5EYt7&6(csips}"
    "geh7tXR48~HmUBk)g8~B(J756?ki`e94IKQ=_vUcw--pOOR)8s)F8(sd#L`d5w1e6d#Q*n9wa9#4z(7m^`z-3948%>nIRvpB%$CaT`cXcOCT|<4XipUxGESZ"
    "O|TNEvoRGdlB$z6ZKxWr=%ziXsi}c00Hp^k{jX^-&8YyfcrE5AM=)inSgI8)=P2MPX{z%rE2pzA7cfUJHW2!%KC4`nEu<c&f2ez`Jh08KW-`{H8!*ABLN1pm"
    "GA@Up*|Ms$(Wzz@zpR|BKP*DCWi9rtgD$JB{jPpA#I6@HSSmWHle4HS&M+LYajj3d53mU+dm;$3g)YCf$1=*W-Y5I5hp*Ewf2>rgT_rd(C@*HQ$E;l|3MdP%"
    "WF+ez880&~&Y+_yt*vS^|F94={j9evz^cBlN~j93&9Oa~Ei3@Bj4X7Rr7Quadnur$8m4I~xw0-RiX#lI^C}6lQ>Qws@vw2VZK5NtJ}wwEzb+6gv9pAn2AZj="
    "$SdltFE0_O875h?eXL%#G_ejT?XoPfkQu@*kt}#3ZYL<U7pp>?@hcLtEU;*?vm{Hb{34&JC8SWX;InwCpebFjbTt01xUw6vdm@P};;gu%^QyV54Xm-XV6<f?"
    "HYWb8G%s){&@Is{@UN1TWhFfv^(GZ5%OQ_1GNo56JgW>aq6ri#Vl99mgspomtS%xczo@M%Z!8b8>9NSH#VmszqAj_vP%!B)6tE8_hb?@m$(nXCMKWrvKqz@A"
    "ezT@A@URrDwknP>x1z<W_b8&Vwk6KBW39@p7AS}?wXe`D{jT;RRjksj47NhC%o!jvZ6dO;&7r!rH?)eaBr5nXqpzQ->aEb7sxsiJoFSO9hOUCNnlOE=2QZ?k"
    ")FZd7nk?w3urZe~GOtanC?u>UKqz1$dLfE1nX9)h@u~qXtu84n5G_F}TdqJYDK5$)kgTmN-YkZ&4zb6oRV_!RrY$S5doN=$8In{a$t{bidoOb|xH4m}2`D8c"
    "-55!=RI&B4#if-pvMNq6ueRK^iL++1k*F)E9<~#u@1s<$M54Z^9I73$x-GAylc<d_#w&QM)UabEF|_rlX{}GF>M^V_@hJ2xGceICiL^~FW2n(8N3}$zcrL^("
    "h^KQY?5$<2Sugap^{@J`d94ShxUmp1HK>CsMX+ZrhpJMwa;iwA{3xcdW3-*Gc`&W9Wvz8D^07)Sey#kj_^u79JTR!Bjwso-y|DbOMKDOQ1F&7I?=5$%tFA<("
    "t17B60VvO~3N1si0jA!plCrHcaVy{~Q7`<h0-%boa<9OscQ8}2qBI;WMlhQ*wkRmBu`n67?I;c?uDB~IyRfUXNTy#c|0<ayA+;5+voK^QD6qXIBqxWe(k!N="
    "4<bJ)jIYeB#3s+F?XhDd5HN=<C?fkX4>FvwHLi{<?W^FV)v30vZ!V#vM5&dphBBHq6RZ~?+OtWrE-Trxy)8N_tsV@pF{;(ElOm<A|1PgE8?_xV!7ofF&?%Z9"
    "VlrzmpfglDqc^X(<gw$nLnaJ8F|<&%$S||3wl~eZCOS$zalDT;TRdsCbg)M~%PHh5?XYAugg8mP{JS)|V>S3R9kyV)6+XTyA2vw7WVo}u&^RYJ=`B?_a6168"
    "wlpa$vN8>(iMS9pq_4HIcO62g)2vLe^fJ&e7_8SPOt@?@JTdf|k1UEd`lu+Tzq2MX<TaKtZZgO;$SaPm@wNG|%&B{<EH~#Y`Y|B1A2S9sGQfkNDX8x<AH3f-"
    "U93bSk+YSvburnkIyQ_Y3o!&Gtuin$<|<$?cCIb6S1BO80UT^AgEZ5)*q?->?Jym!fh}OM%Bq(w<+7_S4mWPC?y2>&Xf=nqF0t^dUa><lez8t2S0;tBytaO>"
    "8#i(*r7c3Zthg*RE4?W(AFlVcax`)=b+j+EHnj%59jZMuM6BaCmaoDy{J4Fic&@LlGPK9DD6UU0`mr21AhnAyW4Zq;J~;WhM>D&sB&}hyo~m##@g*`V+BhdK"
    "dbOXWcs0GaeKha5`Zv=aq^0^YfV9G|b+=@?ueP;0RkGE!Ke<CQOtz0U9JyMnPOliY2RS%46(3k8j5cMtXfS55pQZ#jd#y*hD!J||dbCTg6f#9CYO}?(le45U"
    "&N6zi=QjK;;<8RPDKZPMxivT@5-l^a@HHVZkF~F?z`JoR7BGP{Xs^60h_FO1JuC<|5H6&t>^UnmXE4<<aJL*WDl^2aoi(7Ze6TXMpOS(z{k2)4Y&31OG`PVo"
    "<)v1&9)yg&dpImHBB2+tOEhVznK#3;&M|&6$2EvG2s0?Psx+FY8y}^u(6q6&k{fR`zo$gAysj^?-m!x)>@^p+Ha9}D!Z8UoHmxtPi@X;yTr{$>J+yQ&Kqo@5"
    "yEePI_N{rfaW29wzbrf|2d(!nj5Y2kthj74v#k_0|1L;0!l>6ZtFrtg0<addW+P0wWHLLlV5YOEhN}E9z%HmLEUU<^qOEN&*{xErm@e9?SF)v@VXq3Oo+msk"
    "0HY8qQXh$|N-b9^H>u<>uPwnW#wZ@CpeCg&)+&K8jV&duelJF_q$y`IKc6$R-X|*}z%Y|7lQ5$pJfTN0954o|39f<`VXfFKIIQ(C5vc_--z|(J+AAL`UZ@c("
    "y0rniS+P@~V6{%TR59x?Bd?P#P^lX&<{%(4Pc8Q_0yL|pcrW3J*SDs#?XS)+QaSdr+P4U|^Rfr1ax?NRBehg5TQC_j9=1QY$h!eDQmXheLamH2?=)XF{IAxy"
    "`XOhnbS%}SG%*}1z%;@#&9UG$jJ9tz@U6fwbgu!kxvbZ@p|LM5*|+_(OEL#7>?>=fJgt^3V<K-XJTaIuHMPjK2s1V+{kSi-&@dmSV>qF>pR^CS?6?@TVl+xD"
    "RJs?aSD`U8Be-a|NV_<)jWRtfO)Z(Q3o!;PX19#BqAX)Ef~lIg4KN=m&n%gscD8~uj<(w{?I4`56D(=5i8PL`(yU^vKP=TWIWf~H#Ib2IDz93uWHY6$KdyT+"
    "F)<Z6EVgbYMlmZdqOYsAJ1k2u(KOyU1~lWQfHYDyS~y%X0JIP@0y*tCd9;1B(=bb~JvD<UfwfqlUa(0vBs0V->9aE_u{m)v&@^Hwq#-Z0CNE1aT`_?yP_Eau"
    "Dlg<KoT+fEg0Sl@^d!Ks0W_*AJ*Iu7W3Pv%4ILye9-OQkk)yRPAui-3zNKNOTqqSS2cEhh6rdTZZKsGW_bm&t4luK;Q7YFl{HR4H+pwvpZ!tf!(J?wDE~aKM"
    "1S=w{k0t;e&8qDzy{P;x%Ba0DHY{%}+9#zdm#QtIqp`s!4yYZpR<=|%t1zW5)H0K+xvl3cv@sAh`m3z7EUxJ;+>+0z*)07nezMB67c{mkwz3YdCo)W>y)PU%"
    "Aujec_$yH?)h4ko1}s`EJ1Kps?X!WdQ8j<BE3kMkl(UqwC8&Kh5HgT3RWO#S)1uThZ?Frk+_Q)=mn`<EK(*N*Hn0pd6Eg(3<Tvjzs4KOx*PwVZDKTa>4Y5%y"
    "h_@TKZnwIr<g;zCs;7{k=r~`v0k&ARg}GWXfh}vVF0}nKCMWK#GO*3Hq@waN`!N_Epe|=MjinAUW3_g-*)tF@ud(^C9=roF=r}wwiMfq5%C%%R`nAh4@Grl)"
    "WGN{&X)HM{A2xV07ApU+8ZJR7qO49YRjwv3|1WVf%)8954Y@wC=aV}up07x(3o)6qKrxCkz_ueaZmf5;CAI=A9iD`!CNwXv4mC3^nz88x(lZ~bX(g>R-7mo~"
    "l%-BF3a8Pv94|+zmozgh#j?k#qO`{~hBC*nvo0UBy)G*<A0%cpX)_I|Td#q%BP1lOJ+P9dfwKRsl`Y~k{J0Uc`nBDz%CrJ8i?UCymNDkF+b_Z_9<VPc<FMWv"
    "F}EwHD=~1URVv%4&6ajAbulq5qc?poE48pNrn6eJq%jdQ#4V?^@3)nxlQo1UD6~^3B(yp;3N_@V<)|{TAGt^|bh@WD8LbtpzBC{=fUV0hX(_TcAhv-o7BN{g"
    "JGrsBg1T#{oGVu_-!J4UH#pzB>A0z~;kl@=^{L3SRImvy7_8znKDd9kP&5-WpCtFL<|!sO*|9=7d$bz17C5Fgm@&bhj=TM+lr&Q~sJNUgxViN><ExIea<de>"
    "S2Eu#%PyWSYB=sR2(X_q53*S}SFxTnjj-yq2{5QJFgX7;FF4JnDKc9zL^XLdy0WFEt1?bAT_kfaw67|+wX++vC$h9N9W!7y<TN=WG_@@+hCBJKEwyVjY%a?*"
    "wK6j|g*BBjF}BgP_oP*?L^YwbGL9iNaW=rTWU%WrQ80=zATfG0hBwNXVzjC+O|?!j5V8C+T&`%b2Q|N@bFJF4b~g&B_%UlVnJH*6Ot{J|j4@;`#UMW<>9wh`"
    "-?<jIOSN+}6*4b0K{MesPqdA-J~=EcEw<P-kEI1PIy0~`O*ix@e6jemkT7kkUoup<GOIo`&ox-G=d}klHn%D>DYmdPy|9V4K`~%BHnr=opsBVrbg?G0sWcfg"
    "aH(*+BD#sSvane)qoZdm#WvQqX0%_j9kZdW5wjAwKel!?UM#OHFef;;nY2GOjIe>Q5va&345Fhr%PI!CQ8vppi#55i@3>ws95=2wptT;e>A2iAkg^f4*sz_s"
    "mo+{&BsF=m@+871lqY;A%Pn2A`={NocQ3iC=dwzsma}&$(zjHu$SgE17o8WcY$+WqC^mjJ*en1s!>?+zcCxW7S~OX+rZzaTKPTQT<T0VDXRdFvj;miY(WYCp"
    "b0S+U<+Hr51vnow4LHg$53%d5|1x+lv@cOJi!?~BR3@;rkEpe>jkw#n2|1ZF<t~-D#Ias1TQyBJq_Ls4A+hYcQnwN{9JK(qHn*a)6FXV8j4}td2eia6hA}9r"
    "TdlP?>oGdD-8FE!_qPKuYBp##TBxD2N;Z-%pfMu6l(S5<aJ0vYwzVNOggdM;4!i|5`?QHJQn|1*FgKOCptWPT{wD@C#V{4Hr8cm)1gpt9vn}Pa&amq_{k7jU"
    "$*w0iF+WW;w7I3YlQBLh_cUK7K({42!?l4tGCI;S4KZJ|zbpGV{<3hfIXktou{EeTOEmK_d?BZ{(6k{tk1}AZjJ0a8`L!f0I5iru=qvO((=Ai4T{^NfN3QX*"
    "o2YiQ&@x>#4<SRgn>M>7iz~9R$|RsDQYj`mKCDGFf3<|TiZ&~;Gq`}bxhVfNxU+CGGPPd0IVdAKWU6&G@vet0AGe4z4l-%B!ZEj_mMJK-ATP!^+_V6-rm+30"
    "u{5Ny4>gY|kf1*_uCjlz@vsT7`n7ztRWmy>Hnj)1{j(o9ey&cja5L?hoHzfl`z*Do|0=|@S~RaPDzHW@^(bUBIWHTli?Vz%G_BaR4k8&bLbc;CDwp{%g|S7i"
    "=b2h90kvqap{w09r#thn$*y0q^QlKOX)<0XP_*B%oUi*b<f7p)UabA9iLfs%bTjL+BDA_KKsnwapfWhI!l@Oo?yX_6sxy`>x-BfIS}DLJouzju;j1ky{2&3Q"
    "hBYFx3^byan>YzH^)M?g2Bwg>#iz5gR5|6Y1F?E3F*S)U>M;_X%dw?35j65LzA}3<!!%Q$86B~*yfmD)@Uj%MQmqxZ{JJl!12khT%`Y0QL93szk*v3_WiVDY"
    ")}3s!#4KPk0yl-PJg}oBjj^3Cp{sT?BCYDN@}fAaxwOzZtg;)c<u<b^y)*eXq%tD70xsk^8NTl<BD6jnCOaCbaJ2KV`=y#N{J2LlN3#{J4?6X-04{O3M?4#<"
    "zcF00UNKy@Q!F1YP&D!|PBjxCbF?b6CL|@O0kN~W7Bk5>%$#E^IJ7V`X*8WEB&(0HAgLv<gD5~QBCR2=8MTNwoHU@VBrKCO;IB6>EHn?Y$+bE;$|xzNJuzFd"
    "-LjZ9eY0&Wxv)<#@HzS;Fry?Uo~}i+7bP|=*s#<u8Za8EIxi!#m$3`4+%Qfnr8s}9tFp-<f-ZV92rDqRO{BH1W-@mv3^bu9KrUgf&?1Yi@u)(y->+Y$xv}%I"
    "6{jY!o2!s1&nUy0pCJmXf3#z-3^B#AhP3;uv#)Wj>Z;-`i><4uEGXD8Po~+a)-mR=;wikc4zfrtNv#wyrzp!T-zE8^St@fet0o_+rm(85&#f=8GO!yfawssd"
    "x}u#exiGpUNU|fGN+nP@1*-lo8L{p#axOw5PBj4`;-KoVurZJ#j<9z&Q!)vqak6kS>nt;<SF91SN;K^<Z7(n%KQ2--JuWFQ)u@E8Caa<@N2)O|(=<FRRxj$U"
    "Y%lgPkSV04{;1isO0{;gt*9fg=c<t>e=a<+IV9|{7M>2a%d$ec3oIr$NwK>n%{+`Unk!5($S)`=-l!nFmM)htfHAv3&a#cQhB<n?YAhKu7_>aFq%FrWKQJ%B"
    "^C&g0hp_)Jf3(mvT`LSc54J^}R48b|XgMse&#){p<TPR$K0Cpx&9aQQjWC-gvLp+$F|lDV^t0Wk$1g4`J+{#`(6$UUS1^}4OSLRF4YzeRGAHpj*tIIPuQn+*"
    "B(|<ILbs5z+BEw%6f_<+#HbOez_RNpA+sg7@vtPa6}Qf^)3t9n2Do+|d^Kn@xvWgK5wHa@{jm!<*R&Tnurqfy5jZ!sM73VCv9yUbsWw8f<E)xDNH}G<Ah>L_"
    "W;hnL`!|HROEO=#A~pc8D=*%(z%Gcj5HqwlZL}h|q%s({yf#}mwy)c`f3=;pTsJT=Cp9Osh_SLbC^(HUEikVyku_?xg*av+x3zY&%QFHr#xy*!mojR%&oR2S"
    "<h8`K6}6Z)-LG0TWjXb<$GCVlTrqsM_PCQczBPBMRI!1p7_aCc5;32&39id7Unv|Z7_vIBNwTCck*a>O^el6?A2fz1Z>=RK3^SrI6D9sM$SiKOEhLz!E~X7P"
    "e68)QuPrAum!`EfCA2d)MzCD3WGKM0TCg^y)vCWQ{wwC8qL^kPZLILINS*k!kTe)DU$Idjr8F(C)-36zW-e{71g<bJSTJWJ#;*b>fiAJH6t5?+(JX|pjWI5w"
    "Br{v23N*>C$S$I$m@?t4W3#q3%bpXa%&_Mz{HjH%fi%mif2_-^XRwzmrmBG`J*vnqaIAbXwzS?Mjxb6u=c@WJu&+NiEUjrNFRe7OAE~Uc3^p1m#;-3bp)e0O"
    "JfKIQ+oZ3m8>>^MMkv-SL9JylmZwyyy{<m1S*|anq%D#!E~$#F87JziODadI%PI+~2_{9XSD(VPT`uG<j3lHSe5fKC&#b>G*p|eoc&Ie1Q5f$rI}qloRk2^I"
    "1tt8lmnm;42rP9bNhhhP$fepcCMU`=5}leRcBLbz(ICjGxvWpDC8UElYpsl@QlFlvcciE!B^#}(Br$+103NugKcar5A*y~Kq@Q*KU?g*?4JQ*RJSgX+*(lQ`"
    "1gv<gp{%nrz#&De!!W$8WS#S*WgTy&IwMo5EGW$*&Zr6~LZx&mr7ZC?X{akGsVM=hD5*st_7eax;-%81Ss9n72`R|1Z>cn;f~?b~wxHy#sH)(m9<8>l>!8o6"
    "0x-d&l&PW=k)q(Ls;V=l{T)@S)u#n0O&nh`l_7yII;nOl+9KeiK&U(%HKSFcQy)LDhp1&I<E&ex*QoWaFR2zIJ1W+xX)E8O>8q%rCM*vsUL~9<f~#|+L8*(Z"
    "qa^bj?kH6mhpf*u{G6<;vZI|TB&#H&v9#Q({V-RoN+C+BL@59yX{lTxou`VajU>9PdL;F$Ua7&Y5T#u!AsVrz8mNmcEh-?Z5-uI8nW~zr^QjW2eyOS_S*uzm"
    "t}HgFW2%**7_M`waIK*wC!+AHAf1q)t{AScP%5;fBq;KzmaHf-K^$DGN~%ROU7q2k7pP(vjI3N2mo&7iR<!%BKds27KBRsiF|1FmDk)m6bgTWSJ10UYL!vV%"
    "&?t<oj3kgLL?Iukzo+S^m!&bR?X0Jz1}aghHZ_8&JR}q|5-B<!ov;wB(WFMHg)ww3%o!asVkz92zBi$thNL^JAgbOerJ(VxiYSkw9jz}aY9bS%A+%Gh@T?H8"
    "(W+9Wd7y5l;wb>6n=3sbwI^LCU#x~F!zO|(vZOV$-Y5K{yr|){{itN8u(GeI)ul-pQIwY-y{1~J7Ab`!xid#6KAjLD1tv2zAgN=fji}G3$D)`h3L<l~QLI>}"
    "4=RhOk*d8huPN=R@+2acx~G6ArX67@p{`9XlP?je*DXb<;V2j=*o0~+B&1fYo~v4|K$~8vpr+0+!>9wRwWE}&*fO)ItF4G8oTxLb2C4|J;-9%I6sUtLPc%rZ"
    "{+(YeQ79j$h%R5L2AMmpD>P0nh$7>xu_VT%O*I9k?5v%v%&0u3#jK>V^dy_7I;*Ft)1OMHzpp2y4YTN_ttRpw=OfJ`qbN=#{-6Dze5jwTu9GIG3ZP~w7b7<v"
    "Ag6sGNUSKa2rAgBW3oXh86`6)_#`GE&?phDF(^}@@HNXIEGY62Eim$>^`hY#M5)-T!zTP8`lm6qsil;taH69n@2vc>ShN?aohSyl+$$upC#*{$VJIiDkFFoB"
    "&Z-NvH70H;8m)aLge7~c2%+I1<E(6}$Eh$SIU@8e4i;ams-}#pJE@5zEGL<(F{wPRX{lMVXeM|jg|1Yu+^qkuO(lJ)ceFgI?W7j0;H<Z@O|4zAh#M@W?6Ih-"
    "FeYjxF)1aWr>q>Vw52?)S*mBBb*kVg+_QkI)-SJ!#H^&JR3gcx@~p|LzcBBlE3DF~_^I%!oFp<Y2&nwD>ZtshL#I741g+8wDzb#BAtA)8<E&Pw%&F6>3!WFO"
    "MKRZ?K&y)<a4bNyT`P1T?k7H~+o&QXfhU`-;Ue}Suco~zrzzek)v_$887Iv&VkE7yqpWW!!mSW5JvD+TGO}f_R42`>`z3p*nyieiTPyUYGOQ7rM5!pT=&+S6"
    "O{x>1j3}3^%Bi9vCMg@KsHm~5%BSlxIVkujnJxGhH6}hZ+^ou>RwI_F@F5K*l__Yl=d2bhE+9y(=`$FwjI6jRjjS4{0x7{Vwjs}{53cSUfhpUko-~TAOeB4)"
    "u&CrHqN6n*G9^o<PqE%7=_DQ~JtrwBS}A&{pQrAz8>nWah^E7>@u{?_n<-N&v>mP*ASs`$1|XBD=Bbz=D4zx<BC1lMcQAvj2QUArrG&z)FRl3{Xq=!Y&8&tZ"
    "z$gJ8-=wW9{VFG{@TbnCyd{?_3#KU?`lw(mYp(mMd@MLEnyMqKlBzbVxF=1ar>s4vqzzZBbf^I?$uJrp7p35;C#aT&>n3k1d?{+Dd#OXQOD1clPbpTc@u(Z7"
    "KCC#fxhZBSXeKnO`K&*lo+K`?zN?2YE39gz#WFCiil{d!<f~Dn9IQjDC!L8QG$Mnn>;XNhBCtOyz%4)~z^JsSA}T|wr>N_wqBR>QVJL&4o~q#~xT?@CJ|QKj"
    "&LIk{9Tl&s?<eS|6s6j#J)TjaysR!Lo2QzrM5I-w<}ocNIH-HAPNG_}pR8P+7^=#t_@-H`fT*ajiK<Vh8>n(7ZYm(LO`Y>22(0uji6lNOVVVsjv9Agy`K}Hp"
    "e=J=u)~hd|-l-|3U!Y#CMXaBwd@0Q+)vTMYPpmXCz^ovtgeA<YZ>IDp<EmS#0U>{`<ffq_?xn}47N}vLk|d_HQK+V@L7N1vcO-Esj4yICTqrvYD5z(w_a&vK"
    "C#?~s=^ekPMy$Xv>ZPEp{i{MFkDYWVlriO~gE055Z>(yl5vpFK60Gqf1FTh`NUUp`cBs23Tqw0KU#uIZ@S$j|qp7+tBpuT!CaMOkw;DmE>7`(#EGQ|fTdE<R"
    "a;!?84;#ZIcCZkr&MuxPcPZZ~IG|>&?yD;?(4-h6xhP{Ekg5MJ11|riUMA$Uf2wS*_9h3Ko2uL&<gzU(X*3fnQ7PW1jHPs{-<tv(V32~Xo2rH<dnoHM1u|YV"
    "*QqWl7$E?qSEK_XfGC=%a43|f@hE?=PN5X6LZ@e~H>sYmoUBW!j4SP$yr`%sCp8Wy11W;BL@1mm#GG)ZAf}F`d!%!eBazUqIVByb46OVeS0W;)KeI}v;4rEr"
    "Zzqnb`==?UIwaz&B(yNBqO2;bv7BEC@R&KMf2+Z&<f-u-(W)*qpe8&hX|u7aH7G8rG^&cK;U0&qlB|*@w>3~F1+7gd0jGhjYZP#-v#O(=NtimR$tViAL978L"
    "A1UOdz^2A7cdPp*_NjIrCzO6N=qQ*dYOz4DP^r$PbTkGlW2-E!JghGyWhZs4CLx!owIxZcDk0@Acr8Mzl&Es3*Q$*wq9@g?*eFP>RjZh;W~fo4L?zZKfh4M_"
    "OsQxgW~!Db3Me+KZJscuPBfmb<tWy&pQqlcWw61nd8iMj)T?0`ji>J%^C%6X*s2kjfT^A$sj+pPAf%$L7^w}Z_7c6Ue3`EyNw&tUUaNGhO|9jkP^V<8{UE!f"
    "j3dFOB&NtNovWm(M=-T2oT#F#CagxM$rwAT-mAK-<tgH<W+ob`nyhIw$EV#VTON5S$)J3#LMK_V7^%Od5F3@NA1HvUMl=VkswbBh@gOxXKCD3~+pSkHi>VPR"
    "oUfZMzpU}Am8-a{RV8;Pg&}6G4y*30E2&7U`Ya1Ef~=q<QzcfZQlBm)ha&^5jHTeK-lmJN*Q+2V0x{&RJ|?K4L#*qmvZIu&1gQ8VAuxC?B&m-qu_&RVdM=2m"
    "K%<<j|Ez2&rW~y>EUJjCrIAOdK_y(O$1gUdbS*%yb|ai9Tb>mu|EJrju{N5jEvvhxD57ksXRC)NRw#j~eykl6Q74=oo2mV)ur<r5r>GhzR+<Ex2`Htgji~3W"
    "gegcT7^5$o603|a*)Pth?WWeMPbJK&3@PU=HmjAUMyw;C@T}jh2@MjQ#-n#KF02SE)S{;)0<q4i60U0{N31C&tgJ4pWhm0D|D&C)Y^FFLtEi8ZEhzV|r?H$Y"
    "prjQiEUl#}O{xDS0H$IkpduiwqA2?<aikTjaFq9{I-?~ima8TZv#(Yh*sKbt;;?S9S*@wB5Ui@DIIknBYn`qjbgV%pT_}V!N~pl0f~c}64Xu5oxiHw3Oe?Xk"
    "BCV+^WT^fmf+~k69--f?6DHXwwje>FW1u}RZm5p2z^VtVud3&$+@`ymxh_<y?k3!;1EiI#Xr+E5d7qY|H?yKCY@tl8JhCD$Br)+R;-u3NkRY=l#H>Xy#-wp5"
    "kSLL<u&j(RhpUaL^&vee@hHA5!mE|6bEz_=@S`xR<1rN}A`=IsKc{%Bp{)F-@+l&!Z7MRW1Ry%K5v>d;`Xfy!AT8b|GbBr@>8rx1ZX@}mP^@Syq9cE+g0Os@"
    "PpkH^Vx){As;1hkogarIyC@SZm8?Y||0ujDZmoKy_@J(<k*KF4H=+eFucR=coS5jVTqbm<i!$6Je=y!Gnya&`m?r-oz^ZAbgD&kU_^eVSoTyEp^&;0YB&_x&"
    "2&sdpq9_+I>nX{s;4q^e8LY=Cq^dTl-l$I{z$as)(kKa`8>@mGO(xPUd@*dI?<PL1K&$5_Ua0geAFLsy6eP(U(5iB!?XVdlxtVP$U#eU*GN3G`hpXqSGqkWK"
    "?-53-3a3XN0Un!)v?-G&Bq<20LmND;Z6JxUf-F5O9jgi{xvizDBdM__#;EA1?w}j13Mk|)7^B=Ilq%603L<!|03-{bEHAH?O{7z-*|AwDGbV(j?<(D_urSK0"
    "9HwHYBq)Nc)U4_-#Edm0avcsLT`All<*?|e9WawEudA^lOsxK_ZzhDG&o%g<SR6bfU#%~x2Pus!)~2woS0M$cKPjt__N;%ah%A07Q>=5S0;%RGv#gP<H>F=B"
    "oGLl2M5|Vzyr2Lmud}V8uczY}Bdz?VI;Pi@#Hp?*ZW0u$U!b}yQY9^_(xn_KrKK+`KCJ(!BCh1Do2BR-doj!|Xsc}`1)XIb5U4`0ldO4}JE_4X5GCF!@+8|W"
    "jHTfwq8FbfJt@X25Uqry2dmSq0;=3FR;$#h>k(V6$f+5u@2di!pegvI8Kx7d2q|wi_M1H}8LS~G0xA`)IIK0Q<*Tx*6QtfQo)oPmB&blJHYiuCgt82&ZYeXT"
    "k*u61G%ABA1t+r}y{bK|3!wQZp{-Y{X&p(Y?5JEX*(Tc_5vt8G6dwVrzbQ<t1*>-;2^E^A`zTYV+ohtRs4_;X!>hlj;;pu*f*iFeNS84wo~TBdMJc(iy{tbf"
    "jgcs(psahXSh44-XsN|0kE|gtrmUQ%;-1QuAF^2|F|oF#k0=@_&M8(D7OID=JFIf7o2gx>@t>ctTASi72`E;duPW@QNT@F${3KtV#;QiFLaQvS{+dP~Xff`n"
    "d#sHwf~;Gs$1T4k6DZ}QnxQQ#&M3vAkth=+i!v~&TA4|$W2_&mgq?sgPOSGNxg-Lu|ERO9b*Xx#UMefB9j0)pTOFz>yQwoA=`fe36RdV0ldNj1jU^_V1*n*`"
    "ilsX$gQ!`fhbN${6elwxUmxiq;USbL<|TQmRH=lfexn+!Kd37slp0;BYN8P(+oY(fv8qn04JtP<daL!U?IX0Pcbv$lCNx^4HmB&Z-mH3}n4xMX`LBtqfv*&-"
    "DX1!`>#8rSBdU-nYaw*6fhkX{VSv1x<fW6PU@_1!EUQo{SFW}tdnqg^ye5*X=&XpX60CZ&P^O5i0;T(`TPX%DKqVoj@2=7)z$g-*xvIh~vXoh@MIh{}KdlxY"
    "N+|9n->9^w$tP&20;we=KpBgop{a1KL#@KBfG{MZBO__7)TA?~z$Nw}%%zqcxU3ALB&{MBmaLa7qa=2(Ypma?r>q?;nIumpDk`0)l8y(aCaGJgBB<vdFDMbC"
    "IWBuA{U{Zp5wdWhC@6m@eJIKzIVWSRyr#3L0IY+k=_O08St+X~6}6D72B>?pU?!EVTql{UsjYD<Ik2%O#ipvVucOT-fU3Hf2Po^Tf2hf;o+hcG&?gJ4VK2Tc"
    "MHfvf0j_bXOQ^6WjUN;uEUmz+87XkI<|YHI)+{QTC#)%!UKrt~>#-Rm-KqE-g|X7E9IDr?4J0C^HmK;W38@$$swS?ZPN_+-*rHygiyZK&Ypf@%J|-lp#;^k?"
    "CaggoC@Slx!KtGq?=I@604EQsI~<cCvaCQVF{*sFVyyj`9-cleK_&qyE3C|@4jLn>Yb9f)-mKiLJfi(44zMyNajPyUXRWof3Ze=mTByjSOst9<|0#Z?t*I@n"
    "Ppdbr`lS=G<gLpkRjg_<7_4?M;jDD3W27J|#Skl+F&(%rZ6bxMo+*E+5t&k_jUN}OT_|v?VHwx2G%lPdvZrmUO_1{&pd<99B(0tyc&tUPi>nzeXseW{0VQM}"
    "45_j!#TTQbi!Dj4gs4O*8=kMKYONG9x2V%8b}!$qWhhaeHLQUsI;{0Dizq@UcPO5!P^EdMu$Cbs888?p-l<lstf-DBaj99Tf-Rn=sH<0`TB#PCD4`v!d?cnV"
    "*do}a^`s#Yz@+-4J}n}ueW|yqsH<?Q#wn$&gsexbW-P50k0@3tXs_Qgs<1SlXen2$lcyG}D<*HN5TnVQFs#KW*`+b1WwIcq>mF+(F)F*UpR8-C*|21_O`K&R"
    "=qu#3JRk<G#H-dHK&q0i-6STgPoY<;Zzkw5E3jEI(<si2hpojWNhxrw7aYqXKC1VwcPU)3M4*SPcBntDkE)EMUaG;RW3zyz$EejPcN}}LD5*KKPA4-ZFsvA;"
    "6s$R-BO_a^2&JT{H>edRC84*d+a7A7v9MRAbf)trPAGLA&aCFF`X{HU(ke@;(5oURZK?hyqpTw@oUC28ho5{LJgn9&^^*6Pt+aw7eJYtLb*w8U%_q_pj;!+@"
    "Z>ZZMf1;tPLouAN2(AvLrlyG==%sP2_^O1iy(yC@wj`LPKCFT;tsyZZw;@KZsv!C)sGfDAi>y|tp)LukO*K2TgeX(0F|A>ud#w1c`5(8f{Hcr_q$HND(4n8M"
    ";idH_WH4|jk*VCMi>e*0-JOZ97OX%lXr+fI%&o$#=qN_7ts`ouiJ}c76RhE@N-Z3yr5v%U?;Oveny8|!PATjtpQM75daHA;t*v^j?j(yP1+3yIlcY_nj3`nk"
    "Dk;_}MXR?cKPd|wzOYRx1flyJ#U!Vw45r>MJ)B-HUaKA=3@ECcHKXaQ3M`WyMV_Oq8Y-@<(yZpGuPKtMJg*9@HzKSfB`pf9Nv-83ccm+;jv!m8k*J3zEvB3!"
    "O{pQR6s9DpZZI>c5v`3gZ7NBy8!EY~L#xy<oiLUsax9=PF{eo%ai<9>KqTO(=%_*)cqGZJ%d2FqaxA+ouqZ~WwJEx&A*e4V<*8pOV<@Pv!6>9MF{93_eJl~I"
    "e54sML8`&3O(!|5-mJu?C^mVr`J!AbC9D-Go~fQ2IjFiJ-<>O_uBnMEb{TRgMjW-8qa?>6BQPYZgRl&(jHqFpWGFeQJgYOUH?|Fm@T_MjZKC3-R;y&Gh^!N%"
    "609?%tEmO0F{*>9&Zq?`*d)~{W~{@Xdys^y<Cq90do1531g2N0XBu!QrmerIO0D0i@Tfy5uqLo0l%O-Hj;v`Ee4IBiD>B}w*Qr)29;zFzE~pNi$E;u|5Hzl&"
    "h%nGAS|h-r#w2yA#vyB@Wvb#JUaZ@uS*TF3I4UD5>!<@FD=~g1(W=<1WUPuL;i$r`#H>-5<te79)G7Y1A*{<Tb}At#PN@2<`l<e;hA(<9?y5I3=_!C9?k_;F"
    "gDKXcgR91%7bZY4Q>>XM)2siewWY_ZzNs&%@+~bL+pJM20jl__Mk>LY?I24jc%_^wh^zxA#3MkSjHJA*<0-MKAFQ1$(I&jC^fJ?`rzFRy3n#p*<E6NvsVOs}"
    "AuU=H2BSrqpsS@cKs9P1ouUe?h@(!clcSz7+^kg|04Xh`NueIKH85PQF04nf5v&%p<SCb|>ZNS5khG~Lps-=I0jB({pdoRq4kw$W9IUIV38V|AA1I46<1JLP"
    "POK0oVX<f^!z8^au_!VRB`L<J@2t=pn4z_-7_rK(Qzy<bfgN)kMXa@~{HiG)8MQ4ncBVcn@}DIs|0+);zpN}Izarn6G@&pr*(V~U`lnT)r>7jK9=W<HUa?E4"
    "ha=!8@gT6J$*eRX&@M!yU8rRyrK0VdF|3TN6R421$g3HwQUNS4<gB?T+L<XH(J2BaBq_D02qf{S|D>d>m$jm(-y)c*ZL!j^TC^W0q9F1kyrXlb!mQu2V;~_Y"
    "D69u4tf*$Re6Bj2>7&#wKPiGK-6>M4?6AHsTeHrjYp@C}ilKp=&#S(twkkib>m<mm#jM?`iKo(~b0v2%-lO87>acsKYN>*aK_uZMFeIL=u`H)4yrZWnoT+N8"
    "vM6q^j;o&@OE46y6{p9m6tE*S->YS)tENRK&$4c)0<EVhDI9npohXwwJ|PP!2COxuUa2dU>@Z0t&9S>Gy&%9QqNh5Z?;=AepD_C+NU6rF7aI7ZC8~fYl&4)Q"
    "^`_4%)hDwt&!qyT|1K>dXCyJKJQ`Q07N*`H9~ep^53)b4OQ+c-Os`5Mx}4{!I;$?JGpVnvHW{!f(WOAEt*9m`qpH@dLN&mQd8$}4!Kx}MXsLfC%dY3MlNXjG"
    "k*b0-MXOMzRjl8t=c)Uw7Nn;n5vSQH;Hku&hb$2#7ON4c2(c<CJ}6eG3@PfWx*UM6>mWh0v8;KTL@mxEs~{z<eIuD9957BI38o4m#Vvdw+n~iX9v@I2udQaV"
    "0jx8m$*I?+xT@nYil|wo%Os|mC?}yPqo}8=XRQ(-qof_E{wKMlbF9oK-7Pn)5v_}-0IMq;izi($1FY92F)BZ$s-(QKBq`jbT`PaAhpbhkNvZNBwW*XT{jATa"
    "l`y3uqMWC!V6sdk*C7xfCnrm*9HZDFDk|-o<)t+r7^~=|j;f|G5H1lVwJ1!q1*rolG#dveqpv-wASh_7POplvY$cZ_@EI_sfFQD{8>%I&eWT5++^N8=IW>VS"
    "x~jgUwkMUQAFI$PS1AY}s35<r-6dGFhpB+7kE)}pXrv1%J1QKazOZ(v7AF!K*eDvagRE;Utd&cnbFSR1bgVilL?*bV^&A7ZOQsJd%c5+etEphD*05Y7K`o&p"
    "XRNHKxTr=Xp{CEO5-$uR#jD9B#i2B-YN>-PP8Z>=4W`2=il;WL-K)l@lq<fXSF5wBgQ#((gQhpB>Z{kF#HZe*5~)=w7^W7iv@I;5I3<m%Bd)k1^&z;f9x8gJ"
    "MJaizkSO`1x-?0n4Xl4G#VMaK&L+XAIj_?&8L&dEY_L5p{F_#*tE*C{!76Afm8;dP1u3qqX{>-T_^1OaA}4?;m!mDJ{ir3ZNUAd_J*SAS3$5g;8m!W#ASjcq"
    "m8=}1XR3ZD?j>p=3Z`i#`WR6x7^st@Sgfh3ku|2RU8{ntMx;ui*Qd2I2$#>O#;hHwDyV3tj<o5kEiA1dr>k_Vrzz;HOsp)dDm4(RohNZAK&m6EW2=@GJ|{aV"
    "9Vo)9ji%2n#Hb;t8KDCzo~%Er4y@x9jHBu)sVRM<^DZ%{vLr_+v?TB_2eR(0a4Aoz#HGt8UaZI_b0pE6_oZa2$Eg9X5wk?6p{Qpvy{UpOgRIk{{;hAc(X4wO"
    "x3a=5KAzF6mn2Z3yrKmqJSSVNI1eDK3MB`wr7FBFX(<@2C#^amhNnQJe<xlcWvINQ7bIMu=byJ7H7|#$D5cFY2o%2^DK2KJ2qc`S2eDi*#GQCE<0}8EeK2yZ"
    "`yDu~yQ>wfh^#j;!W@*QJSPn&I;>KyCa!5J=OAz@L7+0KAS$1y2`P7|(KYudpQ~`5G_AiV6ewS)xU6_66emES$Egc2c%;3l0<B9ZxS$*%Ri@3VXRGfeL#w+P"
    "KP}U&c_|E^Trc1(vaM#S$ta-`&7>Nw)1osg4W!JdDyoO3Fr1OHh$_gZWhuNce5j-<DkAcv^sWFjaIozqPOx?}IHpafB&fWmg{YjWx)__FZmYp0>m<>y&?<y8"
    "k*iE1C9WAAf+pRp1SkTf6{-2IV<@Vs;--421gTjYBqoNi%BXLsFscry9<AD+122~*#;aSZW2BU*R-jd{IHc1heylGgjjLugDIztf2OWE+oU1LXATeE`ku&0}"
    "jgM<47NBUSimH;V6gR7@*dkA>1+4U`Q7RdwI;}XSzN~_&MIke)UMh&Dmoz4<6soN!Q6^uhWh84UXsWd+qbEzGRH!qod?QgYzp3V`MXXmMSFBU5JtTfHrl`mz"
    "{3r{mlBH(0^fY7}BcdiU<s}iZQ6l}Tb*Y@5bF%^&OtTO&$sZA_oT&n=)vI)_UaYC1)+4B_(yHMsz%Zb)G_5A8IIw}Nyd>cy+LiRI0<BN13ard8Tp!sez^fIl"
    "<EpbTt*aNJ`l@xNEv8>2i?*q;$EcGu?jR^4(J`!|2c~?iZ>Vo3e5Eru@2F;_{ijVEQmmvD-n1*F)G_+0o2XnQcdK@+eypUSwlCAG&?jmov#Zad5(G)KovMPb"
    "xhZWZ>a3Wp+9<`K1T8qM$*SF}wyOCR6e&6*DWjAo#H*_${HR%=qOw0Q3a~q<9IKNeFev=1pru5wWTX!y#VP+OyQnm+gQ^WFyC@zpR41RYQ=<i_@2M>(J~1F4"
    "LNIEmEv-MOfTsbiOrZ-WGog<tcA{z}C9O`c!J%NSHW{ra4lW0&!ljCuE3G!E;i!nDaj2Ry5-9|yr?Cg9#H_d^;URUbQzh^zB&RbegfC&ZdaQveC#UqQs;-lw"
    "S*Rkb1+4n3O(dZ(`>eU5;H+>UL8kYlY%T04VyLvIBPIl@LY%>@KB@a8^RS<*t)#r8kRn1Tj;KGS%BviuNUS-j!y;L%z$Ln;{<2Z32&+~kfT?d7hbfdO52acv"
    ")gI`l=d5O_*&9QuuPpT`>89``fgWG1Nv7;0E3E0I{v@WUNTMFFqb!@G#Hsl*0HlB_`mAUrX05v-C9qW|MzRewSSTo|ZYUnCk*VLTQ>J;U3ahj!-kGW|a4sV;"
    "i>w5xdb3WaUL(*aDyOci(5gzWZYEBuP#EkepD-e-uc5;*%_lOdiYpnPTo|gTuB?eLrKOWFfUM&wO*15}S0-jDl&D9gIVP?&)~E?30<3!{4Jm}I(XwWxjWD#M"
    "r7B{UGO0GIFej}f_B3X!iX$(m^C!9}nyDhPO01eJ;~};vEFqyMI3f9@Of-NhM5s@!Afnu;{w2z)(5wTg4K6yUuOnY5w5@eA$+3hc#w9<hrjeSY#;hqW5Gr1x"
    "k0>K1`zTB`tug4VQz@9OGo)Rz|E0X6H>j{MRIFmDQzlKU94IL%JFEGu3agf-YoRi%TC8v>IiotQ{<2mrlBg^e-7~N!gsh{fHLb@fsH|?R7o&wFX{$me8!KO}"
    "s1c~L*(v-f4lG}+y(YONnJJtsl$z794y+fbEHFu>M40@kzanm|o2(PE3ag7CtF1nqe5t0a6*IA{#4{={dMP}mRjd4|)*&dZJu<hf?5m3@Y^=B>Y^w@3mMF`x"
    "#G>;gf1}qci=~;Sf+Z=c3ni2!rYAe9r>i(9k0v6h>o82AW~=m^(KCRo7&98I+N5fwh^mFFOQNkLfvQuiq^toXR3zZ7(kv9McB_oID<oyC53Iu}7Nudf$Em*-"
    "La{b1up<GeO{_nyr>vH*y%W_aua#mc11Gq!yD#N3FChUZ7${z(5~Y?XNv2h&L98_^$sOXft*Ry{W3IobsHpKM^r9##6trY0eI_8O-Y1K+VXAJWhNw5J53t6h"
    "^QW~K6sD=GVH&Kpc&*;7s;n#{v#fk1bg=*?EU<EwpR5Tc+olMm$08gcRx}W-L9F$iVIm%x(VDF;T&Rtob((>z@gJqKV<~y760A|G6e?dMP^PD(gBo!r8Lf+?"
    "jH${Xnyjd)RV*K{1}*`teW3iIQ6z<(FseH)i6`Q$uB>z$8>d#NXD!$mC8;r`o~lDFX`^qf_OEI#<R^+G1vA$lUZq>DMj*8**dy<&+#}5-oT{mxs+`ZV|0@Hi"
    "vmKMA+$y-Nq$u62q$ud9-6-*;jhb04O{x2#fEwtm!>DSoJ)^3t3M??9nw=dZg)b4bGbH#cu&0%*j4WHO6s-g&YbiV@FCZbZNvr57mM8R}@g|uhMz08<`zBDX"
    "O(WW=^`*<IXeeK*TQR{XWhb2|c&fUrwxZgg!>p||v?k>#^%0x1+NcAql^~d`rmS)$K&L{Skg1g<^r;ab{4N8nK_g(SfF{o_I4p{#v#eViJ)*=Y39MkT*C|k_"
    "F(n`+5U12HxG;Puj;u|y1|-NVF{1ygv#%ww2QB-lPcc$33ay!|%ODvgN~NN(Rjfy?^r*nB2d7A`hck&b(VzaM?lUZyyr*X=5~VGzaij2}M5f-aGODAe<gOVT"
    "xvTQ9T%=5?LbGxy^dQ!#N-|5e0IY7DkSGVJH7g{r#U4ecAFXRB5votM0IWK!QmE3R`jnrm8ZlR_o-N5646D7OAsJ>UW2fn<n<Or#kR&>$c&IU^=cI2h7p$<Q"
    "r>LNyaU~<LV<p5WN-_)=?x;>EIITq@iKHQ=OeqAY%rPJ&JfTddy(bo+NHZa$kEOJr&Y~zBUZM9i)Fhm$d#7(G-Kj6Hsj)Jv^eN3Rc_q-YK&qOov8qt605FNF"
    "Q6i4BrKnV<wWsPSHza(k%NTpD2dZ$GdnJ7{`>ebpxgo<TEU94}gQ^Q8VyvL7LMY#?ai9h<j+eh3(J3FNFQp$eE+$wd2CyWgY9}(C;;_FX?;}So&xr>rd?*L4"
    "DJin6CaDW3W~tmVY_0sMjwTo?s30<|Rj!+z7cSMUYAPWd>7)>syd@T_Ofo;8-JlLBI;FRygQ}aV>Lf$8gs3PfU!b%t+N!Cl_@42o`Y6vI%&37JldD*(J|>eW"
    "?VO3GLn=L~39gc-UoBdxL?_an7bplPhZ_AXpelc)gd#N`2C2EMZzfV94<U;t{+3BBW+`H;C$2v(xU%7_;jp|ii>w(VVI>wO+a=~K{w9l*^s8hbFeVN#^R0n0"
    ")2bsX53;zJ3#yMEZ7DdZj3ufd<{md9$E+bI%OMe_Kq^YIqokOuHZWAIg(zXHWvO~85FzNXdMezj^{A?-OswOokS7zOpsGnT)2INK&XwA#jVO++!ml|f`Y=YP"
    "C#*h|P!K7rldQR@d^Rd7o~!em-Jt2H$0-%7C8F0S*s8Uo2Bpa@<f5)5M==p9e<nmKT_jbk1gSG8B@lHf#wzlx5h4MtDy$$e=CD_yu&MzWwxrV{)vHr0=c!UD"
    "(J5ad5vH0gk1QA{j;J~+#;R8+Gplc#2qDNcB{ZEVwx4dRVyau8L#W{v(X0=tU!_v3Bdgb?S0nYT;F!s>&8S`_1g-}u6)3{1v8JydG#>h_hb6VH`m0x+qA<{?"
    "c`0fxnjBxH&Mc>#OdviQJ0%4yd#RZvx+tow>#)DC%Bwq|Nhl?w|EzSgG^K7R5-6ss7OR3LFf0-#@~zjRMWN!RJf%aZ9IT_M5U)R~m#Jx~L!)!6{i-P@dZ1mg"
    "Q6`+AM6FP;o2phQh%EZ4E2g8D*csp@e5{BiKqt#66O}otFDJXKiLUf5zAW@4Y^gCHsjC#Kd#X9KQ<+Vifu{+qqbScUIx%M`m7m43A1Ht@94Fc)rLjP_$*r}d"
    "@-*!*3MhfCx~T)HZ>VpmeJLxW5T?Sc#U`n-yfM)!)Tj`mft}&3*`M60iX`)<Ypi~&%&VfYAEsZR60sSs504nK{-wCAnwEg7{i_VD-J}FB1|xnbPn#L7FR)vu"
    ">ZU;_2&<qU?kM1;<0B5FIiba>1+6%!@Uj4{aWq-2P$cyx$E+Hy$R&KLm@pKm<0#oFb*-SQU#W{I8lf*Tt0C&3dm)palqqMeNv#yA{U|Fb%cvTp{-kFi;;Y9b"
    "AFF$)IHd&?eXUKco2xe<E+D}sx2yD_CzYfw8zTFuKdQZ?2%coG5G=?f6r>)ih^Z`}2`6%_tgQaAY^9l?Fsj$Awx*4uMXc)}?kS_M{3?N`*Q3`b<E$gBYpP$Y"
    "I<57hSuU2HfDoRg`==iyO{wswq9vWLE30%V_M;k@_n=@G52>K3)3T|nJtnxS$gxN>a3*ahN2mm=j3NH4gsgxjmaKQDW~@~#{2_g)daSh?GA8~eyre^_F&D$C"
    "f~noAhn`Lyn5#V~F*5b5)+r#Xk)bvyE-I8OFs*B_mn0r5iX1hZjHv~wAE!{OYNnTx`KTGF=A)1)tto?|!n3lcUZ}1pX0DB_SSswRyQOBQK%{dS)~q}mlB;f|"
    "*eNijBCHawu(lPf;Hw%jHmVA;$SF3g<E?-&vnr{pyq5Z{(kTcgXR5EMtffS%ydlP^cqgo#hag!l5UvcV)~e5{xGg2B<*C0Vf2+kQ3Lf;W9jJILM<+z81g{pX"
    "{3(mDohKBkyRUGdKoC`_wk(#g@2R>Z3!uX$9W39f$EfqFudECl!XE)HqNz=+pC@4`;;0cQSgUy|rzI?}GNfCkS{+!cEFCVU1~4=zZLA8SvaR%_f1!F8L>s9p"
    "pCu}&uAVWNm#pq5G`Ptn%%q7DucnBo*eH%7>!I~2Kr;iWU#wy&u`H*v%_y>{ASQLGbgG0PZ>&AEima)r%&8$MN~n-2d#d{-POFeGVXLh&TOC8G->{^ukFH9r"
    "TBCm@kgAHQ+^V!89w-T?h$^QiKCFT!kt7MJ#j%_-SD@7=f3QfY5F~mitQb<O?U)lIJS7dNk|12BBr;5?$dh<5J0p&y#;u1S;U?~=2&t(sWT8l|<fz~$`KC>$"
    "I4L2lGbD8=1*zjDxSSR!K&=F=iL9%uPcx$^Un1Nmp{hizG%1uOdmhCdb1##us31Hd#wbUr;GkzKlceFV0i)L;siNJbT_-B69xVl|3?BTdc&4(aCl#NhE*cW2"
    "IjQ-o%B=gPjH`GkQK|zZN+ZCb2CZAI6|9LabDL?apQ>veP^{yxg)auB1R?-2prrjRWG8hcpRPo$FsTG7M6R1KNUGEwO_8vaN37$lG$kgSF)3`OWhJUD@-4$G"
    "_6GSQjIHsi;iMTVmY?Puj;vj$=$=5S(I`5ghN#~n52c8tFCQ7GaV|@$B^nVZ+pG>NNh#7Zv#d6li!o%b(x|nmYARkOK&?qM)0mAWDxX)WAS!;WO|S`|y(aag"
    "Zm7#7TC8RvK_(`sTP<FzSF0DJ)F`T|<0PE1q8OhsW~))B+$H<2zniWowki7^RG@LDM<MYlM<m@NMkL21ye%57c^TFwkf4Sxcd$7lF_c-V&#kDex2*ChJ}KX;"
    "yeNn#A1YR^;j_)FDJW^PgRS7Lny6AFb*w(Bqp&?Ex+34Nf2^w~l&71lAu4OG$Ew+#+9}nnr>Sc&TBpM<%Bk-tC8YhP<td07q8WCgo+$&T^Pn-YgCzE(X0Oz%"
    "7po>Mi=<qtvaVdHjEW#A$gi8NRVS9QFd)IH39u5UjHctMF02Bp%p<`vLZz&v`lEZS&8SkWAGANGk1p#c)v0u;%%~EoaVV=LkFi6hUZ<+4Sgm)daiKV=<|r1d"
    "Myxihs-q(<_bDT%=dgJu#U5}Q@Tvr=sH!a*<0v(&P^29uQ>BKeMz10*m>#R8xS$%VO|0&!K`Fqh@Fr*{Ris)e44jlH9Wi~a%c4~>Hl1EEtso4h&$GO*<0J4T"
    "wJ)bL7#(ycSSR40KqO%fKq#}U<gB?UD4Dn}11t+PE++@8X0NEMb0jIJI;FO(VknuWLnI!ofv0w>)g7RxJ}R%N?i2AOt1c|5rlKSz!7R-#_@oh~z#_&e4zC}q"
    "5h=TrPpSQ^Q=}F&Hz53}DI}kzSRhR&Au4VuEHHMg&??6zi>iU7%^Di4cP^8fo~44MyByRh=A)9Yd?j8i$*4Lg`kB@*tfh#l95)6jb|t>3%b~cepQLM}H>|HA"
    ")}Ys*9V$gBV6h=KE-o^vv#c&8p{%~F@+qS+dLyW*<Ef^obf`M6oGcuwA1W59)u+s*xhYsFcB#&&NwHlf%rE>cOC49DL#kw`E33M$|EMOa949WVgshM!vMB{H"
    "zN$wW#jTdCkgPncnJBiWx*r*@&8il$dZmjV`64BzkF2mO{2Xbi8Ll`e4kop#!>Ot==p`hoX{X4kGAG)skE+b7Td4}GrKN8&#+d7<4y~Z2W~5rIY^&;@TqNhK"
    "2Pnp*&8Cg0s-$M9o+qv+W2|Z^&Lr)qdm^)?j;F(~K&eu!$((qoBq(Vqwk>HRE+|JM?I`Ub!>5?3?kH}oHYM?)7pFh1WUsI)peMGY1dwj5eWq*}Vjx2-=q1dl"
    "Ng#ojwIgyHhpz@G%A}DmuoAki>#Wip*sWDFi7?|R0<9%48zW$?3MI@Zl^ZRpr>X)S`6w5xO(<_HHXCX!&Z1|K;;rH*k|_P5)T~9IPpj0Y0id%hi6n5Ka+PnZ"
    "K&bOCfu!fG+OEP7KPa{*qop7v&?Gx3VJYRTDkm4KDyDOaWF<$ea;gF|JfMvz1f<=hL##in=PBzaJ1I7(aHD&uJ*f<>YOFY`Q?vl6kfg_?C9LVHZXoxs7Ojyh"
    "7pbnPtRampftIPH=_#+QXetjJg&eP}<)IZR$f@0^@hqAVY^+QuL$Gc(t1o1r=b&FCo2<$tl_Xy)|0lqt4ywH<d#o@ZIxA}_G$u4I0Htf0o2z*#53gP@fTm0*"
    "CNbO%vnT|uX(*kclP9dG9;`Vb3amRR(xR^~yrmr^`6wc&TB_eB5UdB8Qmp5wry=L9&!&VRi>!&NES^`N0vmgue5igTIw^Ul+$nx3ATSjsz99#%^`KTHORSx&"
    "Bc&v(3?bX9m!umq$gFlHMyQ3PQKxYx5Ul>Jzb`(gSgjE${wYqZ*r_P1L$R2pd8kIK8=(}f_NzUwW2V6^gP3Wma;jJ_-6&Ec+ANnScB*)(WvVYKT&f-&Hl-M<"
    "m8os3VVpXvk*ql|Z=E9`z#kkS+p6uT&?FPBhOD=pN}>~t+^1e3skC?|K_OBoFsfm!OdWlsF0VDHb1PLSa<H|l0VRPZD5%<`6($R?gp$vs2_>wk;3fnvdabUj"
    "swN<%hp3~dYpK(yl&m7GMkTPLAD~F7(-}vkFe}KcKbZ+2s-|}*<0hV{tE{-DHZCWp5U3WNe4@80J~I)p?H|V}Bds;8kszBb+p5W{jIEffApsJsgr<P2-LLhj"
    ")TI)ukE@`occ&An?I)Na!6-VcE2~>4&50o&%c|w3*sKRESR-GvU=<!HW3r5@GpxF*sj9&w7$R7x&mhRB`!I*39IVojWh@;iJg<AHZYXf8$0buJJ|xqxyR1<t"
    "Ev#@RPn?sZ7_wEYRVp#6mZ<)vHm6>zA*$T3lrX@hI56O-_^gtt->NLD4i&zxeJZA{sv=q>vx|)|4yp95n<<2Z>M%~ISEHOGl&DcDaUra$5GTT|j;xBD2rRFh"
    "3#ex-p{hiuA+P?ZH6!k-)i6~jY_0pTho;l1Sv7U8->grp%&haP5S+s;2CaP^K&QJX+N8~^@+@zl7^lv!TqlPnGpng6Pa_$v{jNYHE~;3qdaTbW0I6c6ZJ}zY"
    "4XiXN5Us=?6B`bwC90$<dKEP!0i`G@&nVxlaVQX~e<tK62COisfU5d27par0{Ht{)Bdm+9<EbdDekqTbyQjMuF(}rsP_4KlS0c%;xu-F%bEZwCb*L+_5UBc_"
    "ajFxolcYH)Nh2PhwWwC9rl+T?0VRJW1*-9>I4>crWD@<Scd(JDQLHzss+RyEi>k(|uBcqAt|N`4AgZ9Ok*rCrys2xVV6BIwSSVvC{;FBCwH%o+z$vDwIJJzZ"
    "0H=$lLaa=r2(6DTud3^;#Hr$`*C>Fi5F^5+5U*+~4Xf5EP^50G#H!z<DJ?!KU##OMQL3dT<SBtD?xhDQdnPrc#i{5iEhXEke5$S`g{YIOE~E#kpdZnlEGA;4"
    "II@YK)gb;P_AGg<ldLGJBr3KkccCaJg{%xHo~axtgDC5ygDDZEsxaOnC95$iY$)ogf~uz(R<0VP?k<w7-6*Rg!zddi4y~~!9H`l?`yALPxu}Vzh$Nz;7qtJR"
    "=&KAWS+K4eKcy#^N~z7PXry|lMkb{$SE$P#rYvWu7oE&8$E-P>EiT}Ml&V`PudcnZ$fRQ_t|TL<5wBUTZ6&rLh$*rtb*%d`#3d3To+1XMl&0mY-YIaTlrKZ3"
    "_^fKIL>yQg)Tbe>VziSeqo8%IyQ-BaCmj~C#ixEP&a2C*87T^}LL(KeM>H<0tgHSY@F*@SbD$(6_b5Fkqp;GYTO@m@psp7$11O=Rj;!6Pl&mJ7*rTDc4WP-Z"
    "pq;9qvZ6mPPpy?GAtwZ^$*lRSHKUmyH?UNoLammlL@&~)za|{5WhU8`XRD2`&?49-7pm%~1}2OwDxeRn2dRmyA*|S_TdFjoWvCUcV63sI+$27&0wJWVs;jH4"
    "kfx0*7n+i#0jMmg!mOelSf)L$uc|kc(W|(s5-W|PxFz2wKCMQl#jD7cU#BgpSFWq4I;@i^$E^jbgeYDrFdd#F9V&;aUZZcJ1S$=zzbTfhl&r0$mL3@`2&kGM"
    "1*C8!k|i7@z9=uI=%%%(R4U=BRIF(ux}~0>lBifHdno>_6{hK|E*~<f=Nx;W>8KYbt*z0kPpPq~?Wi{-2c|`=v#jE<Iw_;8&8dv8;TC}~X{el}kE>#$YOvp="
    "&7|WjXda~<4JZh#qbhK$X((kNwWD((t*Sh(?kub+h^W@3->D5FC#ZC*R;uZgsj4oiil-PaY$DI4{Iay8FRNv+cdGZMmZ@o}2_z`3U94&*`>Zc3fU8p^-m$8!"
    "Vj}yjhOCCH^d>VUsjYIX0H-9Tha9>k{jSO$*DmU(Dk(>-*BOVHEu+btEU*V9<0z6CZl;2)j48Sy%_(UxF(yDLimP`rd#RqQe<ndE<)C=1ldMrGRIC^x5GgDw"
    "1F*`N+a=5>Z>=(@NGW5aMV)0PN+k)Zt0a~%cpAy9X($va?-@QWp{)fdI;>x`JSi)&CMxrz2&l0p0<t-z5-{baWUA(@gr&!+SQ1mOEGh=9QK<5#XrhrXl910X"
    "A*_?BWH5K4c%+N0h^bSm8>^zF9j%R_E1}&e=B)W1d8$>dE37xHs;C95a-qwsXDk`4O{}4@{Hw>P5T>%Lv#j&1L!zuHw552jvZhg_P9@nWXeSydQ>c8bLnJ0G"
    "Z6Z`Ajwwwgd8<$+7qR#zJs`3s!6+Z8ai)2wJsl&cgQ#;DcBs=Z_MIE64zTJKE~T-e6(#7T_Ny7K51z-S|1mu$*eIl|uqr&S#Tp)}C@03O!L6YlF_+V{@tq~7"
    "G9^8v=Ba-(+N{v0JFLB|B^YKdnI^QITCV1>hNqt@4>klUu&i9HVXNh)@EHTFCnvJ2V<T-Kv8r0Dbt-QtNvV=39Hk>1Y^M#Z*Q}tNW+>L6g{!WvxSZmkUaGdF"
    "RjDbmhNA`~YcOvqb11(ip)x43hO6(fGb){)fUkM1AgoL$hO9`cYpJL#WvBkDF0D$c@21KnYcB4mR2;UbCMspB1RmlfF(zNE%ChOK1+B}h%AnDoU?m7IEFZcn"
    "DIP7WK_&j6Z>+hanJwO@K&c(3)2d0R!m8RQ86LEzk0^|%bf8_VW-O910xi!d&Z*k09I2+PWU56lbtz@6h$Va}K`N3ki!k6DPbvVbL8?<UuNoJq*{`}SfG<fY"
    "TBr>%WGU<=?4Y})MXK1US*K5!^{eTq7p#GwM56#J>a4D)c%{#&cNJAC;G#MpGOU5E^%&`|uc%e0yD(m>i>$vS7OaA!s4HBlq#)0%L7xUKMX2<oq9{e4X0ju!"
    "DXo8`BBdCuub}6s=^zZOD<z+$`68l@W;Fb)jxE2Z3#u}whO7y#)SSep+%c9UR3yx!-ll>nrmU_nQXnTWA|dmk2q+=6N~wY<?lqPi{E;sqbgcO*XR6+)^dvr{"
    "ilM_5-XU8hP_d~o{V-^$^{6hZKBQwPe5qM4&!wBA>LX{Xn5Tj<x2)}~j}7##<euy+R3i14a<F%>oG{=VNG@fnCaHTUX(!OC{;LhF44@3H8!6JN2Osn-?6Bdi"
    "52{qBO)9mi#Hf#`5*ZGmh#YIJZmXQBkD&sn3o*qe2PHx>-K_B>X)QY``X?44k*&S2IIB{s93)RAahqkWC@6U$svlz}NvE);&n5(|-l|t8vLyPaVl>aF!6==o"
    "c_CP-`W<(rNGUC+yRh=A9H{@QoUPxWNg_Zn;H<`}79v)qRV2!<jid&r{iYPG0jvU~9GZWq9j$k)KA@E$5wjC1XDYuaTqvtDr83%}1*r5U<((O=Ql2*(*&Spl"
    "t*Bb9Gp9o{6P+5UOd`K5CL#tRHmQQE=&X*bwkr84$uN<iSsMKxx}bQh*rX?}UaU2!YN&y$o2;0yV6C7oHLYbSSS`XMFQDlhX{kpgaikKjcB!(ZLMF_m9~Yq{"
    "2%>hR;Uk}*pC^>1nXEV^_%U{(RI7KebR~nRJ}y(EjH09`tfz~pgPmfqbtoyVJtX8O9h>!}%PzbkEv_ylp`{NcDUKqa=&RGL6|b2jPOO|K1RK5~yeQNleXAL<"
    "IGyq*>#D}4fvCWw1Sr`Z@f;wm+N@5V%bo<Pq$Q@KK{3dwIH`jqo|<u%R4tRGv#iCXz@(rjxT&Zj5~!`Lo2)FN5Tz(G5UvEQW~l@%#w2Aa1*jFMO|TKFM6kT6"
    "8Z-u{rl=|)-<`}UrzIb(Kdae}+a*7(x*mzKd9>uJ+9`CbEU>L80i+$M9HSf|gQdBzcb5SzGbvT2iZ6PsK&)3RStR+WfiJnI)2Oqk2drT&1*tNy#i~20`l1c4"
    "Tcvv^>8g{gjjYF_45@-2?5UEe>LpR2+$lMzZKOvnTBdZPL8fw~i=x^j_^iwtZ>cFILMQ<#o2fA;Z=bQVps3g<za6qKD<;&bi7xD=jjH{kL?nSEqou4UQ>l-r"
    "D6MHB)ufyyCZOXl8LmR6XC_K0K^zgKTc46Ft|!!~$Ep>jXDSOWyfZGTJgnC+@u3qaLMB%vCb8ZvEhrD0(=bw}E2*TTQXvej$0$s#R;i{9cc{;(N30g8=c^K>"
    "D4%Yq39lQfwy25{sVIM@uapX<nwpudrl+2%UoLa3uq6pG<)ziB_@VEp5Um2OEVLpn?xcdL?I>xab*X`{6DEJGn<ap#X{Vzmx2o47F(LRQ{h<paG%Yl&Dj+{8"
    "qACBYTp^yN3my|BV6=>-0j)<Q+^3tU7N%CARvf{ilc_x+Sfj`)im8ev2QG7{^r^(EJE;REP@%7;60LO{-kOxG!WTxOB(bwCqA9Pa!l?_a*sT_-2CY9LuAfsV"
    "(5l|3MI=d}8n#fUe;Ow(maID`Mk%Zqu^ExA&!9%E?5ldI03359$Ru^BucW`KHYgJxOr{X3Ii+T?5wRmGzA0EK+^jGqrmQur2qs>YDy$Kt#-7HE2N{T~_#(-y"
    ")hGm`{;Y(a=%zNL8lb7H|EQ#;iJKrWU!|9sqp8}ag{T^+BCKAk%_(;-4yi&VcCM)?z$Y0beJw|<uBWJ>8X9Y>L8|d6fFz$Fmod4f=Ba|HuPDK+6PSk>r6pak"
    "WF{x4Nu)fbx1|}X6|P2_SgJT2<|xw`G9llrNF|A?mZ=x5!6e|Qlq;vNk*hhR@vJtfP_6$ZJF63?yeWIE^BQO+TdTgV-LcE5ORU*2CzhD4`KGZX(yUJ_H7<9o"
    "__2(rMJYF}lAFz=93-Z&{}_Iyi=6QoLaB)=xiB3m5+x!i-mq7sha{mS9<5!d_#w=x600w<P#Z|3CodGI4;&6GTPY7EUMHZWMkbReZ7t>@^Ch7$kfbdf{Vh1J"
    "ca)2)1E~t4$fL9_ys0Iv(WKy)<g6?wy)8K)gedeT#;GEtAS&3b5v-o3^Q`u&EFcA}=qM1XG^yVi8yCMXF03RN!XEo4#H*mGTdjzswy1I_BCWrt-K&MGv?#G8"
    "4Xc5yxh9^LStOh&;;OBt=BM(kORRsWl^xxu4y?$lxhVdsp^$fzwXeG#1e7qcW~a&^f~>=<)~@au`=qcWy0KKQT&M~l#HyaD<D~+seV?i%lB{*4Zz7#2jVa8q"
    "=P3!OKCyi&V5}l3WUPFuDkpQS;3Dp{)*`biJ1Z9^C8(n?iz#p_0<JF;53GwHA+WKqZ6NKb^Pl9a|E@T&-6aL91gtKdqA9d1r>xVe%dDv-v8h$5#TWOcqprP?"
    "XCh{*>Z+NcajBi5tFWi5{V05@2be&ukgMdV9H=v>TPh2n45Mx-<g8JsWiW;*N~}bw!>l<U4XZt>EGHuzBeW&0gsAnS%CHZvT`9RK;VB#`P9(7>{iA`cL8$?v"
    "wkb&{TOoR<MXlK=_N62#U?jgLAEdIV53fWrE-ok`R3Vk1i6Dog7NnM_(5F%)uPCLhnIpifVkteXbgUw%ps0?f9U?EOx1qJ8uOJ|;6|Lc}dXp3+>>&3h{}8vO"
    "BB)@Uc`1e|x~br)P$v5#2QB3wL#rGaTBp^Z@~z*Wy{a4|=d2(j#3nB>>zgvI5v9GNE+-5qY${g}F)jeAlB!jhl`8t7vZ75T^0WsVi>z9!I<2Q6^r@wrpC}2f"
    "%qCN)uB$|`XsbLVlPe3L6{$+91gR*fW~@J{<)tJiTck&=rXt*v0Tc)`KBv>HQ5cb|pRNEU8>p_ZnI=yfwkV6O8>gr+|E;W^f1oxkj4GF|J|=~#`>!;y5~c;E"
    "+%LPV_#BI=$f+hOvMMjIU7=m8h$$khKCD18E1c@2{Hd&|oUKMFq$Mk$OQlgEE+aj#_o{BEA0X4DoT<s5W*``?<|NlBh^!hZ!>n?uxGv}_sUsS*DJuOaORpfX"
    "XQ#I%`l?YWzofIRUndN$KCX8tsU(o8-KIY!C$Yt!$EDXOZ79Vj<f{Iu&#0fC5gxxJJ*gb3My%p2q^sMo91#pGIH<0wqpY7N$*XasDy(0pQz@jVS*YNbIH}{R"
    "h$;{y`JTk7_%RBwIIo7PouPIogsms4Tp?1hi>zBA*PUvMlOYBr46Jdgza|f?jj66LxuI9AEw5IxxS{&0KsFz&bf=!Hej_lbP#o2$X(`F6`l}PCjHs5dN~;qn"
    "vZ-*79jY87@hBv$btq&gc&0U~G95fJj;ll@%du0gWhw@>P$>Yc11ipvgeHZl_b~3KjU~9O?3UE2_OZ{daI3(cA}YJAmMGe#$E&ibZLGzk$tDb$FDaU+O)Qk8"
    "5v`3ScqlL+Agp5^8L&00zn4L$NvSQT*&XvJ^Qe3*?I?jHoUDo|CMa>LATBZ_tERW6(X4%(#Hos?ajD^|j3_az{j0O6Xf0tXW2-By->MO;n3~ckR;Z3D&8cM|"
    "p(p#RPpn?8PcX5lt*nzVcc2p^<gBKtTCcD%b}%<65i%YruAclAfvSwAwkrE4{3<dcTp?c_MyIB(4l+0|<E+sgawNqlZL5E(Hz$LrN1phqRT`Kw_N7xDrzxeU"
    "m7K+*N2@lKRwSjSn5<+ZOElCkMkwtq0w`dgE-h!AN+TqxP$(B7TBx8hN~Oe=xv1BhkE$V?O)y!k;hbEneW({4B&Z*%N}XmNu(nIAd8_Rs2&TxY8>oV+xv4!e"
    "ud6#F-Xs*QGpFVxdnH1uA}MU3nX6}<&m`5Um?g}t04j#0IH?Y(Kq$>I1FWo^3MQAOdal%@M=3Ed&m-!q1)@wDm8tSB6EI_`k|H85K`1<|G@g^CeXHp&LolqP"
    "`Ys19AQ_{m?<n~w$*cpgWUJb&v8+O)#jGMN1+rJBXr-ek3#`AQizxrA60F)K5~z5mDW`yzx2ZX*52Z|@kEoF`I<2)SDj=e(Tdd8i>m153k)CcVMXEBWO)WaE"
    "=Oh%XS0!Sk7biV53L+9Hqpd-x5h(T~#j_zKP%sp%vZu!?XsnE<H6{S9D6;(*N2n&PajI&lMk#5n1FVm&r5V$n602`AKqwBZnK5!ASEk9J*(iIgQlh7*XeS;i"
    "9WD{Aou&Dx7PI6v+9%kh)+qa{5vfh2gseoYo2ZGYza!TwK_(X~7^#n>k*O@RHK?+uGOEO-Tp^gTc{AN6BCr#x{wTzw#UMhd<DDa_4=J1_H>6yl&aBfcPp%BD"
    "$)DmQ111M3jjACktE@{XESRdP&!Eh)Q7PCVcd*r~&ZJ=|)vK=~T(ac`eX1EGd9blHk|-UkA*{hD?J>KeZLD*s8LN_|&Y~?cdMF&7QI4;xYNscn+_R-AN0sKS"
    "ET$zOR4A^j)vO+>ATXRH?W@|EORC%{nyMQuwWrRk;HjUh+N?XS=ATT3g|Ocy1dRY7rYF&<!>Kf?{-YzS*qneTOs$Ws!7d^po~U*xh^#23$*h&7+aT7pIjRpR"
    "R;#V287et2YqBk;-lkx&_@pp1NFs}+Sgq+QRj8J$(XfQ6pQ(SSLak7xK&XVQM<@oYpsBj59;z-efGp-N9wqA}Zx<1wPph({aGxZgrzEhb&?#S)y{HHz0WY|$"
    "1S4W5hAL_&STfqAD-9l{pReXHcN@O02&glycQO920ICuRH>$FzL#^X7iXlR+g{(fP87XF^6ta=3Q7Hnfo|6Nm9IPLuN2nsJGc<51xU0jg=c%@qEGR-QL#!7t"
    "YbJTDNGIs7y{jc60wJ}W9jD5u38ZSMr<He=E-Ahs?644{2p8HNX{a$VD5ZuaqpY^57@2ybnx$a0X{5O+87hDpV;~))Z7lvHAFA6h_Nlca2Pt@~wy<KI2rfV<"
    "+^h|y-6t5Pys3jL>?jYeJEOp<b*urZ8K|o*BCKg4d8ZYoBd6-2mY&TZJ{aU6A*nH_d!;Ka*CV8(c$@*M$te@6eXI>C(5i5z;;dvPxfl+uqo;zFxEr9JAgGP4"
    "WvuNZU93K>iX3V)=&7$Lt*Yy*H6r?_w6M3Ug)Qr#lpcJm`KzR)@2o+rJ~OAPktols<EQ4SU8!>{b*Gsq0;ho|@T`TWQ>%g|u`vIs?yM)N!mLuF!=^B;gC>zF"
    "*C|{GR;e#20iUZd0VH~&Xe#(8A+G7F)h3-TvMA%8&m-}uE2{UX%r0G|qo{!%K$m=&Rwk*Xwyx)~3ap=`hb*ir@1?b=1*bcxX(g7ZH6qL<&LZBX+bAWfurV&M"
    "RU4YCxF02^8L0%NE~uKK#jNYA<EcTexEu&3ub@S)d@8@1)~8LVQl`MHW+LXQ#i-4&Os&r_=c-#7ys?t2=qc(SVxW^KW}#%KKd2TdRjL84PbL(po~q=jGO8yo"
    ")}bjAs-xd06qxfTKP7ajSSc2(_N+=M@vM3)IH*=I@F>8kSd_OUT^K~CRwqiD%&1~1tSI*>qNcK@V<V|3c&$DtHmMJ(7p$@?k);-yHLd=pBp|UJ(yVqc1fYki"
    "d82o$G$T;2Dlr_b8X+((psBy8JFJ?KL9WH0Dyu}OiZI$Po*r7Q@~B6s7nBUHLaN#*jwXsAX&6kfj<8jzTp_k4b0PsAh^x9JJSIIQxu?OLua^F=A|W^<zMqO9"
    "(JFVbgepiS?k&n71g&AI7cS5(rKl4wtEobw_$jHcD6N1b-KEnf+pFj^Fseo=BcSA{RjJt}f21y&K%IWAP$hM%*{e1vbRa6JoGSFGB^`~W*{egV_aHwrH>{K?"
    "Wvf0LyD2^_qpUBeO|h$@RjBDDIV1k6LnLk~wyb0)A1`d32OaRJ3NfXlZLi}f*rYlrMXZ7)L74V2yQX|29;wHy|Ec#d6rahdb|lp(ajdu|9~4g~6|fn!EH3?|"
    "F|k^xiL6GS7^Ms-ekXmd=%yo{!kzA{;3zb&|0nP(44guvnJ`=`1Q(Vlohhaxi6$JZd!5sz^ciNUA~3_O0IRASUMfQ-rLP8{?WHcP<EoOa7#ou-TOn5^Q8HMr"
    "l^J;;!6@jfQYFDD465*~0<6EQ^ru25ZzL&^d8|Vu|Ejd3iWq~el&s09sxV3+%cte6XP_9Jx2f1HaV21>x2f_dLL-?g)TrC5cB*HeL>#6hk0=VNBcidUyeP(@"
    "O|8JC0;ff%I4>?887E02o+iSn=cM(h@uxH>*sKz)<eJSR-K!I%GB3-jKdja+eysK^You!>d#GkF5GdiR<glMIGA4Maud1@FR;mmaX{qn1Qy<YFeyp1()2?PT"
    "qm~@2Dy;D+A1I)!ex~*&|ExW%rKVM?%cR+xDl3O2#*WRbLLa}PzoQ!_@Tiz1ye&qVEF|eH!zv3XTrDrJMW_~sS}3fjMXXdXQ>@df&ZM=XpeQIF!8L9mZ!W+i"
    "mmSTkF)7d}P#o&4=q%~1<*DPS&n7UeZL0|``l*~QHYx0@$*kV62p#z&urH;m`=&js91+VZ4VYl2X&4%-doH7^6(=$%hA4<I$R$4^S}9s1lqK}6NU4`DAgIf#"
    "qooa|->USm&?KS^Xq#O$5Fs_Osh5+iOs`6&axdYgkFQ@bizrvA3nw+LHmAX)nW`)$VXCPluc~gbF0()?U8%;OS0^2+mL&$O$s0&1e<#(gYbl{JIH&+5UMShE"
    "JD=euj4GR|j+UXStf$+js-`ujl&hdE)hT_f{I78$5vgUR3nrr<@2vkY6{PB^qpX*u$0_isn=sWW3M)9Tg(X+16Q(z<eW=$cVYI5O69*iqH7LQPPO5S$D3l<v"
    "IH`0cRjF4lwj30!j4a%yk(q`k60Eq5+9yt@(W||zOsTx8B%qY6l%~Tm$uX*`2c_*Lx2?6CznFh7)FnM1KC3tvN2IZ?l%SC)ccVfq4XCEA;;D$Mn4{dO<|KNc"
    "wVtG?|C`z*?jeV&gC%&STBKd4E+;vyo}ouDTO`&htR!+O@~{l4MH{iF0<BJ|^rTUcBB@0kg(|x!5*;_8Ul^J%yqbR;RxkG@nX3?~04(gWex-0IRw~@7F|Mbi"
    "=B%C-Fr;pxTc$;&T_WQsf~X=QjwE-V<f=8Rd8GxgQm446u&3sqVy4)pF|-k<+^hhs<s>7lW~%YB)g>jYm7sqo#3b#Ca2+C`pRfL%#~}(Ta;(p&ohHR1Nt79?"
    "H>2^Y;ij`7Sfw|xqo^{hSEB{0nIm->lcUP060Ghh{i=kl>l^tgJSw;+IVW!|ETr$OKdd__kFWQx3@f#(PpV!nN~Er;9j4QuGOEY0m#oJkDy*X*Y^>oghO7WF"
    "7_FzIs;18+ha_j8i>CS*EUH<Y?Wu~W?HX*Wx+X-dte+<+q9+q6fvHg_x+x;9EiAYqF(}O@+ofNri!e{84I~z-Qz*otWS<u^ETbAJP_CM#)1D-$iKf*iTQNwW"
    "Dy9dV#;Fn?)T>P>zprem(yLG?o~_a(=cULeLZlI}vW3eg*sPE&im1M#cOAg1cPRL%f2_Ema;rcoLZk?xi7dbvr6`G~$FBu4gQXlMyrmze7AlFX9IP;?k}1(A"
    "FsUZ2Or1xmlPvU}kfX4v4JQe$v#F*g5vk8EMX=;0ZXV7oT$cl=-Kk+Hz#H(W<D{k&9;i8>(IEybji$;R<Df~b?5)hG&nOJ0WUK%mKcKFuE2~1SktnFFYAHgk"
    "I;hvK38n*{G&D(+Oew%91tb|LN~{(t@Ty;_4jyf<m#MChn5*s~e<*ySwWyh*(W^-(KBo*G?W<!cj4*E~&>a*Rs38s^I;BA<#VuAQ4I}NTi>L#qvLFsFi6v|<"
    "ogqT1>>)`oJ*q^lH!Y+ihM~!<r7B{nov1#oZL4r2NUHZHLaEax8YrBlyRh@Bj;hBg;v@>J)*A^d`Jja<oCtBOb}87c4lxd_!zr1tf}|QP-l3u-U#K3qbgix^"
    "ZKg;thpaNKN~~V2)gW81_$S1s(x}-Vs-#S@xG|J3UnGhqC!k2Ed8r8`aVT7@OCz<YF(~q_PaxH(0kq1gmmeCg<0FC{k+3-^L#<IM`Y2MccOMThB_I2&4zv%d"
    "UaVKF!YGWXl&Wtj@+f{NC9ZR+0;jDb=PakG+MtsssjVBMJd;HxUL^ae>n#tdX(r*UhN{q@!5KOyvZ%x}j2=R)C8iIm<{efcp)Fb`)SSd0f}P)<%&KjyZzwdY"
    "RjsrmGAZ1wxi2cMHmRPg9;{iX9H-^0MJ3oY)+mgqE31X8P^2|8@v$qWuPD?ieklN>d?kgdPpxCF<1eKo?Wbj&#;p3O1gmGNA*>3n^{Iy_T&duyGp!{rg0gV0"
    "_$6p4a51hFnJ0H7J{YB}+N`3kk|`S}S1RqGSTGbOktr7}da4nfqNwbw>8AFoH!)DLSD;+1^Qp)s^fHC7u&R-)ODFuR)~ZRd7Ofbc&8;<{ovi&RQ7z=FU#z!~"
    "cPUz_%_w`RJ*q0CmN1Q=*`?=|Iv7{0b|jlAj-g(ylOM#X*R1QYg`Ops?6lyWVJgk3xgl|>iy$VP#H&@S$}U>0z@wm@!7lDFOfdeb_Z);A0;|rbi6E{MW}qRe"
    "QzcrbGAbT1gDfqgpRAFvAD|R8jI6LIimK?glCT`AKs3c8lP4V})2byYQ>vz}Qm6SH_9)3EF0BQyY%F~-)FJe$!!S{*=odQ}4<rJpt*m>lg{(`qUL69gf3Gd9"
    "Mv@P(3MwKf=BCjmSgcv6psYx&QK1Gjk1AiR-?a3m-z3$jX{^w!(4IA?(kR`i*(8uB3Z=d#T`sUGAh6P;6(xeKuB^T%ji_TI`7V*GMymX*D=BU%(k0F?X(Dl@"
    "siotn!>nPPnyI&-lP{Ye{3=o*Q>xvZn5kQ=+Nen=voS;+$0uJS1gjvbv>e!~EGC~N<*kw>rls;LwXAn1XR6_+VXNFJRxwwl#3-XR@T}XfvLqv|0kHY0nJ)IK"
    "DK_*i>8#PDc_|_&kgLL~D4c~Tl_(FZ<Ds`Jf~uILz@~Go&nb_q|0YSSim93*L9IfopQwH^VW>~1o+zEBULnyk!mK(am9LJdrL6F%&n_|^SR%cm;tMIK^)244"
    "L#scmt0ROVTPfHn-l;quNv>NaFD2WourX393#J;X{HwVj*&m*yiK=cXWVG-oxFLR{fFyb;Bb29|CMSZkhoR4`$E(0Am?Pq>F(?oqDW_$qk0~RW^r`G95Uiu1"
    "(=fjy?IzW!p{a>7Triuco2%8V3#xCSXDJXY4<tM&FD5x8fT`m!Z7T{RC86&wktc8y5h`e`R<7qQIwv`-7A{&WYN!Gtj-;R-g{+XJSg4{X#3bUWz8Ze0E+~dG"
    "RVSIN7LoEO60Ml3At4MXG$qZa)v13mrkGW%h%VTy6en1++^k8by&zy86{%;d2rw?F(IYRiRIHz@2P_h>Cat8UZ=rP}S}6-CKB~g1<ezq_aj2fF9Wi2_HZb`j"
    "FR7I((yI8SY^ejM^Q>kl-6eah3M8#28>DR|0IWkMg(&x>1*&y00H{c+6&-^nSF3?3IUtlOET{P;yCWc~6(zc=YN<0Ll&FX?jw=@_ohgo&<E*w6YN#nM0jwk_"
    "TcVt*8=E>WXQ9I&S*4|}`K*R5U92ghdaaSKOD%t@r6oEgZL91j`l_R>UZ~x!E{%Pn`>3TEFQsfTxTPwn{jAv{0<nv%ES#?;H6C!OK&`&5ODhkoudC9lhABfK"
    "g`rU}6(wVv=dBMY)+Gh30WfhahN@GomZJk5tTXtoZYM=5-Jz<d)TiCDr>&M9rmPSsvZC4<@34NVlP(~sxT`ZLT_*IYNhv?68?v?-Fs)%3<*O>KWUS<|Q=09q"
    "=&Z`9`>6b_>nY5pX{)X#ttlR;NGC@ow<HxL^sCt^tt$X1SE%W%t*AjXm@S^GLYp_HAFe;Fshnc6YM1`3S)&mt3MX5s7%W(+<ErK+6(M6ThpS8?Cb9Cd^e^Tm"
    ";xV)_3#~?-(xrAJt{@z+I;<C~>Z%i{x~PJtaimPI&ZiZr|D2qvkENKX1ge;+oh6X0c&p&7iY7uI2C$VSU8rob#i66AB`gD<_pGL-x~X)qz98qYpsG?S>aB{e"
    "MXU`ZTBeq&x1}jDo~-{Nza#gl7N9gJWvDT!qA{nfZ>!6yE~hcA1SsJtyR2^^`KRX|xF<uc(k0NPLn)Xm`X>^ikfHr4e5Y|89x_L$N1y7TDI^(?)~xTW@u-ND"
    "kg#T~5vEBg6RZ#|EHASt(uqW=n5X0<)u}Bqt)%=Z2%cZ5fF4LHpR?wv`>JQLMWzX`xt0U1e6KyTBP<Ui$*ei7@~K27GNq-Zh9Wqp4I%oeBB<mh2PSwa>9NkS"
    "OsVFqHZm+EoTMSEmZ!U{JtgC;OCk0tbE{?{q9)y{kScSg+!<q=xTHj+Rw<z(8?xLmDy;=8Pa{yNtFGdyr>lFO`>VXD_NRoeTozj?Bdil7gsgU~iW}do5VSI+"
    "0i-Xi{3&y(WvLD&bTF^1{j9j7W~`U1cdQyNy&;9K5RPdmWU92T!>Qn*L9INWR47@daH<+9m8=9LQ74kAs<Ce#?joeCr7ydta49Y*<fxIX&ZrnC+N{?naIDoK"
    "x}#sM-70*bEUjjvQXC_v#jIK_x2iXwe6D+_mayHZlQAr<)}(KrHJDMXjwZgT%qoGX4yl5sL8FQ+G?*r=$R&iNZ7GzcC9I~VjwEO$xSTPoE~qH1*(EWa-z6g^"
    "=c!Jp0jhDVBdw+)_9(!sucy1S<sY}LP^s9d?5!@ZW*$bV4kaS2swo1h+pIOMC#;yPXQT$Jd#r+`7ODj({G~yxEU50Lc`EX%&ZMlX|D`youdE9r7Nx+Zu&VDY"
    "VXWw?5~~8TpQf!JBdwOG-ktxc%P6QS9VgJGuBGsxv#v%Wd#K8+6{Q2SNUE+R_9WJyH>yjhYN#r(SRnByZzSm`1FBCR@Ur@&A*m%Qm8q8^<Cw>!*s6f6m8B=7"
    "n=0)ngRBN5ks2r{?wbg&p_=5WX`fuIXR6b#118id7b)+lz9{A-V5ZL~R+vJnJt?f6X{<ai%pfKxN-rv;Rw@S~7^vnS)w1v@mLT~l6)T6X&Z0Lkyrc@IJTPdl"
    "|C@cOz?lQ9BcK|j4z1ItNTaT(0IWA2TrSzFIi)!%yC?pty{u@Yh9M0g6fiiXDkuu8Zy6FKt)oLIHXy1kO{Y4kC?+1Q`>CO(9-L;WFC4`n`KVs0ZJsD0kfy?{"
    "Sgru82&hyk94jCxI;Au!Hl@WVEv{82sH>PQHmbHL38mYsIx6a>x+6=aRv_!I1STG!o2<B|>Zw07QmhE3E1)JKUaStS$tCWqzpAJyDJ!+4j3kw;nkW=8tF2n5"
    "PN*WN>@JU`0;rc9L#2xyf~V=MP^h1%>#XdiC91@#PNfztR3}p=TqfG9zbEddhOo6Md#9bD!6?D0>MePw;H-V2yR6SC8Kd1O=!MLtV6C<&;iXNgII8X_DlD?5"
    ")+Ldu_@ry7)*qy-`K%_S>8x(6b0)zV(I{)LcqTWnIjpIyyrTZC=p)~#tsc>=(4Y4wV<Z}@x2OiH3abUG3K>5qT%;eGIUy!5BB@2Gm8u%6ZLOA}38&4PtR>i}"
    "#Hd-FSRhs{%(P{#+oc_`;Hhn^)TCXkm#Vq1fT#GPdoGT!iL75HU8<#@nydq?E3CmN`ze5<Z>Ux(lB`XzL!9oYOQ~g|)~M2`=A?ukE~N&qF(95QZK!9MY9~{y"
    "x+haE1u0dm)2**5qo4Gvdn6~Z(<T<R4Xkdb6|P{g;-#Ia;;OT(l9qohQ<|Y5Lak|<51$Mt0jlSu=B;ijhbUMoWhxz~>#La&Vza3r0IYT-4IxpizpDYCpr6LC"
    "z9+n&?yRVy^`SqlLZqXoiK=p}3Zf9AXRQ&eNFiS-r>{e()TfUe7a2z_x+<-y-Kegj_@+N8#v(bcN~n@4`kzLpfF95?q%1|PnWqD-c&ddiqA543{H@5aj4$b|"
    "FD}O_hov8!52$6N#wjqYE2(HC-6veE@2J!>;~teTtEO_O3M_J_RVZ;O{j05|pdihrBC92*w5A^@peraF4W1FGs}vU-%`9J?6C?Gi6)6v-gdi2MFDGIh6)Cr_"
    "!Y4DPXQt37N~~NaIi{{C1+GD<q$oqGPNZ)k4=!{V6QbRwD5{L5W2dDUtP|HC0H=7Xu&rAqbEv;3ccek7-K=k{#H1ChY9<<{=rP8q3?<y5ysBxaFsO|v0i@<1"
    "D5%dT5GjAE@2eLzaVY$%RjmH3W~@A>3L<wZ;;NdcwyL<E5~Pu*k*ka-J0>k2QW?pqZzzqUHn2jngsihDJh5O8rl<*{tgN*t^bhT&cc=EBNURYlG^UfBh^A+*"
    "j;IN%$gmI|x~#aR@umkU{Hq_I`>6D@Zm41@!y^}|37Vm!qnFgBCNQle)Fb#Q0<h6ARH)c50Vs#6ml^!0TB^CM^{byDZ>F;_TqV<^q#Vg3OcRkM^si+mfGn~g"
    "EUc_0nS{lwnJG%CO)G1pf)~!FbRoE`uO#CsKB?3t$fba+%q7IGN~}(&*{y0Sd8#%i^d@N{2qcuMd8*y2=9yfU#3{)kHKPF@EUTX&kgRGZsvu{m(WObQVyq;o"
    "haq4dpsT2?L9u8l%d70Nnjq^gkeP9p1hE9X12pTX>8uYYC@l4<La7`j*(lx}eJZ6QW+}2P-lr$D{wdHcsU)MO+Ag^pBBN6&(V=K6j3`hkoT&UTZ5~^n7_@Dy"
    "g(wLuo2wwH7@%FG)2tMyORoPhkf=v6N}|=MYBU6`&?bQ-tEJ5tajZ)%RIE9lCnfSJ46G_4<*W@LKNjYqdZ>dXQK*!s?kCczj4jS1&neL=0IDjj=ODZ=m#6C="
    "wJ6$=2B)knAsCJxbg5A&)TQ|lUL?ONl&T%9tf*uk-!gKe#Hj|YR4^(u)-wjEu&KBV1t2~sL8&<{R;unOOP~U+S0*vE0k00NmZ&c*1|x~AF(cI_(j*Nr7$x4T"
    "j43EFDy^6y!K_QDkgV}26Rhd0uB=lfv8Bnd$1rZFA(_sqjWJrKy&Qrnt|_ah)u}bG8LQ~5$EoD3A1D&8qNwMrq9-II!LdN61D5k7NiMmuHzjc^o+)Ik%Z%Qu"
    "j-0BT8!6)_oP{1S>ZRSOTBxn5Gp(zr(j$@`HkR3`R4EZ8xu^=QCnXOhXEcANR3M0}C!z4Ei4H)f+^h|+QyV3$3aj}l?kPW}tuO*AB_u+vZletnqN%j1vZLXt"
    "WGcC<l_^=Rr8BL!d@YipR4NZ8V6A<r2q$u}wJ94TS0qs@xE~&>7@t_IxF<9;9jnBs?I|Cr_No3avMNTP{k5hq!K^|j2&V5U#i^~O!=>91WuHl`(W!i|V=-?p"
    "?5V@0RVxT6>zK!@s-4xPh^!^9GbIfytte2RzcLiAD6AAT=A^Nqqok{*Go{d>jG-4aS0ZFHnyPdt7By(C4k=Hk(kLUNsU`|A#;jr|=pd)56(&2ZT(C8!Un@zi"
    "rmVlL${${(*{MUMw<}&H7$!Wa+NyOVyCpF(G$<#om8^m!2_E9HRjg*H=rk)G|0o-#oUFE_E~{9o$f=pDPO@F9KPgY1t}VAQ_z)MY(xeQhMiy!)4X0ZyZYnA$"
    "wx(mJAShF`-?AmBXeC@ORH#z43#`p6KP~h%ma!co)vV$!#;B>RL#s3?6Qk0gMXbChbDt}yJS)N~-LGb_w4C0m-Kc`9E+m|$cOBX$cO18{K`b7oKc=B2X(|pP"
    "WtbH(NS$-3$16vtA+4n-kgRF3hN+G*bgVg^_Oqs^(I{q^;i@g9BA{<EP#&uqYOCZX`l;e1ysn$2<gcZ$b}39N*{BXEou-Jaov8P#;3(;;MXSK82`FVK7laiq"
    "2%(y*cpZ|oHXJ>yxVGG>E-K3-W*^ZbZK!dq)SyDF2dOt7ZL8p_budl3h%7ED<PvD6N}oWf4y@BH*(L%am!rldjwOsStE*qCIw>J83nAVtwI($t=q_h4L@n?f"
    "7bK)CM=3!n45>vTIw`8CPagLq-lmWzvZD#5>nU?F*DTDSnXTifG^OGw94D=$!l}Kco~Rr$;36}d<2Gop%dEyO0jV4$ajuN487R-EEHV72@Qwv9S*V;Gpe>Cm"
    "DW$WgnJ9Ot$EXS}o+Z;K0+=WyaiMao{4vU`+%0r2Q6P*cFRT%(mLu*d9Wan4MJ2c;W2t;4B`GB`=8}}B)hY8N-6bukbf`Y7C@Ph!qLRNIPbfR7`JjBMWvQen"
    "J~Vx-9-(ijpezR{+9*<??k2^j5FDzep{v8OIjp1=)v4gCoU3`THK28^IVe*tK^}E4&>+#PN~`KGi!NlTov+g+G${%xfhpH3C#-g<5vxw7eW>@Gz$B8W{Vix2"
    "{i_rx6|+R3<t4bR=`7={rYP&2D6QqMlBvV2QYlET{HkR#QYcd$w5Qo8=BW4@jjVVwzN~6Amngv`{4Zv!kQgPb%&Oig2`F>5D5L@;53J!R>Y@{?pr$jbdo$@M"
    "TCC5k3@ZL2<{lOxN49S%@v8r+0-<9gCMnObwW)41#UyViEvvRCj;VqsAGFA(MkM*H^Pi?AJt>K+peT?f$FKsLX{_p=2`t~WAEjlc;HfsF9IOkdB(3}@(iOuf"
    "U#ajN7AkKer73utNvkZL^dPky=Byg52q?<1&#v;Fb}$C5xu$j+GATi+iK(g~B&_)+38|Z+awaOM)~ivlHK)j^l&yg!DkF_3JRdkF5T|LexGeW9DXOfgXR95e"
    "6DxhKZYaU3qAgY=r=U?G+^K7}`zJlEk*S6$_O#Ql5v%{CNvc<*G@#5adXbW&3M_FatflU(39zE1Hl|-IRHfvq0j%w*{iu?vwWM;RNu~EE5FV@|G^B_i<{LgR"
    "51!tW3l*KL60Df26D=04bSO`z{+=VKAgG9`8zz9OmLxqQ>8x_B)F{ujcCgGS+p8@f1f*rCB&?S#FsdLaRiz9g!=(x@IHT~Zv?cB>gsI6OX(5XymaxLLi8W`d"
    "0kV;(f2gsknV`O^<*Sse;i>(s&n4icVJ4m}8!&GysjRf6NG-9bRI3Xq*s0H|ye2EAHl|Ie9x3UmL#y+s(VA8_I;{St7cdm9b*dt$+%nxR?WyRg;U2ardOD7-"
    "!>fg@+n(vGkgRyK{U`^itf$YcGpPqE4=~Ot0jx=|FRb_^Ev2riTB^Ax0xEeWEGEn(Y^esVF)9J0Wu=F(2dug!SF4Jx8>N)1i7ZAc->ML+x~SHwlB|>+$f>)m"
    ">@%;a4<|CFLb85412%#xgRDR&L#Hw*@TMBAAti1k<RnFzj;e$*CNYtelc0kw_o)CZz@GdZt109#{IGwk5wD~(WuaN7rXy3N-X$2QA*hZa^s3UT)vMnx+cS7K"
    "Td3NlyRO!ttE@dLPpI0VZ>VS@T$w~Hm#kT>95hX<EvQhi6QKaA5i}zt=OqoRMJ_TiOsvYWv#VVw@+$kQ&?QKz`zN@psH|5mJE=V@m#76OcBN*c9WsZdGctE5"
    "q$$;<jVkLMjI2hidaW9({-=woVyYvjl%^A{+^pNOL?_UzJ}K5SRF)1TVKW#hdaPEdPbj#gyqoE!@S;ke>ovuvL8#@MIx0x8HKE+B=By*F;;KNc|EoeQJt~={"
    "(5SttFe(PIS+FCl04TvQJtZQog{+>Q2_(8Ei8E)a+_Xg?4W#<44<;L}i=5}BqA2sIOO<Dt`y+XrdoT&7ekrD?#4UKNHLFsnz@>wsL90-tI3&s_a-%e?JE$+5"
    "6f3@+s-!up_p=eKB%_$86EJ0{5+^?;vY1V(i!pesKdZMO@T(7`V<8<bIIT>p0wgq>V3-T2!mUpt%`C~K`=W%a7^H5kO{_Yfgf#V|vaE8I2O&1CPAJr@S}9Vb"
    "3n@LNQ>?G3q$shfEh?cUk|+?Pr>v|hu&n5)x|gV{R<?(vg{sUPIkerbNGYJ9a;AVNq^2~f_YQHfu_TD7f+%~e7^UpA<(h7$$*12jw2~jGzNrDJ4zH6g^QEb("
    "=dT7V6Qc>Onxn}qrKqT>trKgllOO^m9v?TdJS;D&1}BlLFQt+ssH!_DL7_Y+AgEHQDXm{B)u|69VzF1Kr=O!C0IT^asi;+{W~n)*Q6b))hpO`>;3#q})G(-_"
    "L?WrH5TUQ73n(-+5+Q3OuBx`A|0kp!K`l}q;h<ox3!N4iwjwMf38_-6urW!f%amoMU8*Oj#U^R2+^nxBYbp>dlcH9xY^#(gNT<sx(kRg=)*5`N+#{AKIh1`K"
    "?4dcUB&Z^)8Y}ZLiY<w(As#B4l&iv_eVT76=A3#Xcc_u6A)P<2j4yGiIwhv7;3e=EzMz33RIur=%qe>!IjI0F_^J7)TAfxXS}4=6uB>1pwJ3xgejy#N*DZlC"
    "53PP0OefMN>8n*5L#e``{H6;diz$UN{-^}2mNO6u$|&|M;;I3q5-toW|EUS9U^J;FnkW;ocqp7GdY}QUDja<rr71KW2`N|~Dyf;Cs2?dM;U>N*ekr@GIIh2~"
    "6{%sYODW$dSS7}+zcF;9D5yV}UaUVQFQ_Q4QY6Q@s43p08zxDu5+sBmoR?gw8!2!l6Rd`-EUTNVd8sn2QnbGwFQ`PV+_1-~V=DHm)u~RU{j5@|_N@J;Nu|}S"
    "6{k#|)0lj)4KQ`6iKpSMnWjD&@1C=$0IXxRKrJb(6R$m{%cVD;rlszyd#kyiIV#PlWubwnx~keMDy$zf&a8^0zcL)Grxk-KS0(MBh#vK*(57T6C#2Y@FSIu$"
    "E|gBOkEz0<D=>|vc$a*vxiGFN4kS4$)+4^G&NhFn&7x&3?kU0~xS6}FMkq6+_Mi={{i$XmTeOWS(6FAJ>nSuTI-y{Yo2fG;f-$S8Q<!wB38oaMNTw>V{U|S`"
    "swy2M(<&x0xFd6_GBj=}UnB>sq@dC#f~={duB($5I5e81ud5d&gETob3?#&wK^;`A_AHH_>ZrRl9;wBq$S9Dfrl}$^akF%)MI<4#ovV;DLLUdJAuVXQS+sJc"
    "i!3*&zMU{AbF8+kn50A<8KDWOjVTQy?V-|~t0`Nq(W5D#o-Z4$3#>3BH6#L@Ql8DO)2Sye;U1)=Kd`l`rzvbRcO?a-jxL-g_Na>;Rj)0zm8&~7T&Oarx-fUF"
    "(JEgLwIy67wyQ|4AgM7a<|kCBVIxZ@zqK|YsIav$kfrG;>7<gTy&nT8EiFJOwJ9kiWGBoiQ>@`JMXTtuIh<3hEv&G!qO5<a$+A|fgeGqz;U5vDXQv^j(5$>5"
    "OD{UBW*!hEOEK59Z?bG76RPp3DxH=mm?g<C<EddOqNjhK`X|<@iLd#r>Zw;ZI3|^}rzq+s%B=#j!Lc}~Fs&0MIV*}HOekY3AE}uqRw4DO+^j>YYN=kZdNRzT"
    "PNr?AKCrByKdjB5PZYVS4XTo?$r#Zs`=U#zH?DIfPbuFpZK%Mfr=^4<%^*mi1tgss2c)yG*(UC+DKY!64<&c37Z!gI$g2S}J*&Yc3@PO!mLS5bhBl|CHKu{4"
    "ZzydgRiz=TVyo1w$uxDTjV$h<JEt5evXgr))1R`lgsP|*n5^ZhXsR$IoVj!+fG9PpG#dn|tRbl<53O*fTQv`?Bq1)Jldf~M2CD<AZL89(wWXXW1g$o#0;-Cs"
    "6eUuioE|K;qA<ZHWFb?q`76e)Gbj<KB&=sDA*6{TfG(XYVx~HrFRY)V-lj6Jx~Sx-jj9T#L#e~2iy}=hEGP`CnlET6zNpZwT%ZcAR;-Dn6DB{jjiT-*3NXi~"
    "Nu(~Z+Nxu$@-V!hqO3@(9jzpp4JfQIdntvddoa<TL#=zMsi8|KK%x~a+oqqVW1?NDv?Ud*{T`C51+5jYR1tnA+adp|Xrr~O{x2sV;iMv%r=S_AV5LPWU7&O?"
    "ZY4#ifU8`$94UPu7%<45*(X(<ZJg031E`6h;HN>B$+i6-sGM9Q+%7k-xiG;Xg(*j<Sgd2H7OY{dyCW!}F{MzWu_)Uo7${Ju1Sb2W1t{*bj3E9bw66NH1gwUn"
    "zpe%}*rz+K!KmS@9G)DIbg8wdQ>=_A^&d^7nIT^=i>Pd<pRMU4#jJO#0IH%WH?2(~xGWf~<SFE>v!rya1FZ0@tfzXUO(^QDdaIqNB_=E^Ypek<N30I5d8wo&"
    "8meQcN2W0(F(uw45~}B*=cO_v_M1#5_A)rE7BE&WVWY3AH>5)-s;UR7ODudP3np2pNGRl>$07$WBdA2PfT*Y))~v^|)Q!$5@hJu=Q7KWZ0W3x&4X5y|O{ih2"
    "P%{gxDX2uKQl_z{oF>j5<(}vqNF`LOSts%`ttn@z3MP=K{-z@@7_cX+O(+^K*{CZq<esakhox985i8iMm#-?HT_UrQj;!V(G@|yNSF5V6tfP3K9jBMBv8!yT"
    "^d~DNYOlE{=c-02wHtS=&?(g=NGh$e3zxj6H!w1q2r3t*p{(DiY_O>(u%LCN<g#Hay`)(*m6|B4N~bifJFUy6rz(IcCa7RAysCn!*QMzll_{qo_B39pk)C=g"
    "PbANvK`QbdgQ<nAHMM&wHJ$w`1Sj$(ekZgoPM)hSJfyCwF(<IJeXJ6sRygP+?x~=kc&u9`1gnuDKCDcv#woxkd#jD8tgM1GqbfuwE+}TK=qEp{Jf5*JEu?BF"
    "4xizvldCVWz9aA`UaG6KV5v2zb*0y**QFsaJhB2Qu`K>F9VP{+Dyz7iqAG5nEUWAt_Nvh#sUhRAt1(n8?W*-B%`ZT#Pp8Nt^C(!XoSd&FEGGylRwq%Uc(M$w"
    "u&gh)>Z|%9y)kR4ysG;mkt;7IwWbEMkg0{MzObmQuc%0@jwDDW0Ud8Nc_wY74XiAk)hhp_x1}bjYA|)CgQZ?3wV;n6@FXUqN;aJ+Eva6sm!bBgm?(#*k*R5}"
    "%q4W6KBITAajZ}x`LO7#Dk`?Af~e0cF{%%&+9#tKt~PZj*{S;}G&HQQAFK}|M5-GlRH;m?9G|SNKPoY-<*BZnOqiCl4>U%iLaUJ~W2q^y#VD?-7O()TJ}hyp"
    "nz9qFiYI5M0V=;HZmf~4=&5s@XeM2%-6;_=@G{9P$|7s1jI0YNrlkI;m?vqe$)x(CR3>35u&90<t}sKSzN95DPpUYjAR!#A=NSngD=1>M(5(A1m?VQO(=*|x"
    "$f(w+XD8bwNF_S7kEqBiBdwtzY$RkS9k7U|vMHXY*P+)QhpgDE9vn<8PqCh=DytwTpD4qo(x?Bhz!%@L@FD)GldJ})u&O&H?=d#4)SO%?6sqy7eysi-1*rq5"
    "udfvwMU=`W-5_A9in5U={2(ML!>MYjKq<c`pB*He9IFF{6sHERTd%FCJ|Rl9lPXxL+n${nEG>1h8Yrr#xhvMNdZ?->5T<sZov1FR<0inEqp7_jsT8>_4X*jL"
    "&!n3rMlm`n+zP5HG$&dn+b5B&W~dml9j2J5EuqG#=%ggCBPx`vN2GYDnyZ{CeW}E#o0<m{1*O%g?JbX~>8Uy$Xr>e;;~*ol@~E^Z60Di5$eFgR7_N9HtFnHn"
    "`KdN3PAS|XsVOTHBQc+)tSOGHGNS}2ODID&K_|*DXQ_1}YN&{_aHgcF_An`=9igbJ*eVFA2_Ql!F(`DG1gvD8j;b>$3^BO0ezQQG60K4r5U1iM`=vXnDye{~"
    "E+#4?+@NK!RjR|9R;zWSqA91KH>=E_>Z+kObFr4JGO;EucAU8+*BB<M5~O~lAE)9dI-ta=j45t2jx={PfU1J3s4N$(dnlx<W}<AV$D9JJYoLHGL9Cpn7_Y6Z"
    "S}OIh9;|7qX0V|s`lw`~*f9z;G$@0&$ftaz*Ds~6V=1PrPAXxnNT}s7fUNJKdY*PDBdc^IeztV05U|*<ORD!C(iYRJ3>!wO6F9*q`>a;1;;2)s%&4uk!6hHH"
    "%c>f!4xIEU!>fj=)vN)i+9AWKpChp-8LQkX&M0T3x;PA~^d^_6XRu7N?y>T$CatI<A*E8SqbYl{AShm}A{a8IHmqH&jxX1y#;RPe_^8mZ&#8PGRjD|lhc3LO"
    "Wh_>naH$@m{g@%ElBlz+zN;dsCn?1#t}5!Pxi1W@#iM1U8K!9&$)+(VS}BMp-=8KeL7qLY(W%(06twiKd8~)04JCoAQ706r{2#{{2Pmhe_a%ZfqpD*pi8DB%"
    "&LwoKtEK&_@27$=t*Tlam8kosIHXXlb*|B>`K4{D&#3vUoFJ7ZvY<1m!6&jCS10Ku4VT@ifTaR4<foP}OQ|xPfhhf{TdW|hJf)i@-lvWw9jVu=|EKb*Z>&?S"
    "JuxY&qN(gB1|+UEsxlp^5~+<S@G8I(cBvLD4XnSZkEZn`z9nR`OEgfPubxt%<fBNmlC4y%XD7g^@g@cwYpHmsvnWm|Hz;kOTq=klshA6_>a3Kg(X5=U@G?R!"
    "(Wii{a;apdma4`o|EKXBWvfcBj;Rx`Rj3-K`mp<xrJ*#aJEf(f`>7Zq^dmW}Ff&i8-yXFxZmXxA*f0|h;HsS<Stfj`tgD`+X|2DjfUORuKphRM`l|w{h_c75"
    "oUK`_r=2z?@F<j^<21q~jj1dolB~<8rl}|`a3$xlLlPA#jTpWt=qG!p3awSBO{Vy$-6)!;3$4T?(yBnC*Dz@$s;M-hN-!;~Po;CD(kO1JS0RV0ZzBsXaG2z*"
    "v!+(6M5}==n=v6M=qSptJu1DZS*yUTf2(3H5G}hW`LcX0LMi5~mYm!q&?Wz@VW$?XdLnYCBq+ikMlDJ(0;-gyi!gpF5UYczyd<G1A*{+6<s6JKH4I81CN<co"
    "<{pQnCnm5a<Sx9RF{tez^fQ+<KBRvv0-6(}@T(ao7O5kq8LS(UMWl5uEhZ1DVXKg;->3AU;;oUYdoseS_a(<D6DVP=k*j>Goi?%`swq{WYn{s}B`FLr*dkr5"
    "u&j_I{i_VIWf}h;S12SW_o=Om^P@*4BPp+?n5!BlShwA&kqo%3fGTOMdN5n8o}wnK=B=Nmf2eM+FRCsmNU5BsVy0^}kuWtCzpG-m6DH`c?I=wsovnSGji))R"
    "Ofc;*;jGH64y4&4$0#PSv#J!RW32NVX{=hQ+o%IGWURs+1v0>?&#Mz2ma1H-vaDLA;-We%gQx4LAhYkBn<ksG6{%k%xu+MZO&q|fDX3$&r>Q?D7$H2VQmg?i"
    "{v^|<!XYE8zpN{)F{cKtw5(L5S*r^tR-^}@P%T-h2q#1)9IJP&HYUNWXg1QUkgE75d>qTH+M!7<AFaNyW2~>L-mF`(Oq)Zf!mT!>d!MT*KCK{~TcjVDysY1&"
    "d^VG;*sMqlpfi82lB9a8imWy%RI4|wJ*pxn!X#TIcB?v}ETlLmG$rOGSEk-D$EyP{AFLFt7AwN2b+%iqV>9fd4Irf;2dY+_#whHp(J0-h93(C*uBoH2wzT}U"
    "m88xl<gk*g9w)XZYOJy$n59Ok=crYxaICPUIkZ2ftSVu!oTT-iYN=VBT&#a5(y$^jP@rqBz@NY;C^1x~Hy*E|9;_Ur1Sb+RrK|-dMI)@D!KfZ3$S~=s*(uZ{"
    "Z>ftLho&{GB%>Up)w44sWg?@WP$q4wAf}n6tEf;bucUIN37mj1vZ|%3=`a5s)ul45mmvNWDj*1{1+7)7*03<Fn<;axgR*inpD<>t;Hkf>POLzxBp!RH)}TKi"
    "@Qq0&+o(dc-!s=B^{Y-Sf~YUHji-+#93p=?fUx%~_P5G07AhMh|DEb3yra~oK&)$tqo*w>Tb`1lPNcCec`08Y8LAVkw<+(Y*r_L(V5U2<Iiu<_d8i4hO|;^y"
    "6sp{%N~kv{SGIU4>ZkIM`x>({kEJoRuPINg3o^>D4k^nf3#)~gxtqW`2`53Tf~0Y$0<G?&ueT+sNv*r8T`6r4rL5Gd3#3(~xH9o5h^wX~6&3WU;izRLh$la>"
    "t*qUuXQ2)%4XV7Qin6X2WFM`ptg5D}<1Dcy1Si+3mNHQ($0-!89xewo(kfPvnkk5_X&eI*yPvPA@1fhNbgZu{swStgG^HV`Vx_7u9IK5k$E+x;KB|i`H8fVF"
    "MzFOVUzt4|dz*fk?kAV5(X2V8S*+Ef?W94iJukW}ZXmrRex)%eSe!=`dYSwvi>t{XHlI`{t|`8n(lF|&%PFKQh9_mE5hArHw<Rg2`YdEM-6WVRoTWw`k1{u`"
    ";HbqPrX)iqEg*+60jLY7=_He@Rir~9IjG$!J}eQbO{@1N#iq-hd8;w2602M!!J-YTb0h$%jwj8p?V)+De<3d?CoMEAvY@^q0j#vDi7RHMMXcr`C?=OEeV%qE"
    "G&KIH0j&}!zpCgtoF_XPbSMF-P^`hLO{^a*Ql_k{W1~^31gsn_daKN)ohX2<*Qs-^>?P8i4y}kYj<Ut7!>(H{f2?sB`>S!BW~0ohH75fQZkpaEHLZB5QL5Z2"
    "DXb@_<ughhb)c;z)Fnu%1}4y}*Qc}_A*wR0N|ubIBPkdh!mH&eG9|X738wg{CoVoR0<5<z)~f`c0W5f}2`8JQ=ctw@l_;+>z^M-^nkZSOYAU*_L8-Q=05VFd"
    ";;Uz@3#~P+BctV}G&fACcr3IWMI^<naHC6@xT#Vs6sIJqM5yPPb13?%O}472(kKs|X`xuDf2gx1l_jODNSqd_nX3Y<4V9j>ov3Z77OUs1o30zH38Nh{o~wbL"
    "{3lSV{-l&MQ?iAq608rf+opn;MX9Ew{w9O83b83CO|W;c6(&io8LUvHZYb=l(IuX%#-I$T1g+97B`{_+XsUNA&N7^={2#}sWFXfl8m5e}o2qIlN~?sSU96I%"
    "93ZhJtCbwAl&|KX!L0Eji8V^B*Qn<sV;nRkCplEFjuN@2w5-1so2Ub{5~@0@im90-nyP^*9<v^-fte$zWhdRNVk&4S`>KX1EH)sg2PR0Qx*|iYFeVeR{2`IH"
    "Y@Rk0d8=Ztwj~3q`K<?^*rC!SxFA)Wu_j2QjjJJ~3p1P{HY)9_mn-a@0;+zg->Rx4YoXeyW2`u?1*S-*b0Zy~YOBR6zo>L6SSO{fJgVI>Z7DUXY^52pjwJ#q"
    "OD&_U(4)_p(5bYn3z`8bs;4fky&pQJg{()cgEBTIx+X}hbQDIc0VqbQYZ>dRCLFY+Hz*M-HXxm?BC{;5U84!DV=4cqgsk@^G^XGnLmt<*d#vWL0jw#jp|G2;"
    "4Jbz>$|Aq0@uK0Yo2KEb;-C4PpQW@U(XcBf;wi?ksUQ=nXskr6R3=fOFfGBT04cvET&iKA=BtdXprEj+TOpvVhp6%}C9F;-C$y8Lv#dBE6RkU;hNreCfvIV#"
    "_%v**ZmO0f{Vn93#;?gG9H2R(WUCb+)1hy!2PMv`D<v%;04NW#kuUA3RVD4N0w+_lK_$whIVKLZjV$1uVKMlufT(t+)hLpsC?gQCn<;dqgeHb3P^$8<|1hPQ"
    "KdF?a(JX-_&LycIDXj#o+^C+WL9NlF1gIh;?~D+k-6%Ad=PBH!{jmnA5T_mw{-}habS1B`=qX?&u`<Y|o+s%j>6*JAJE^g=xva4##H-OAmZj()xvA%-sH<JC"
    "{h`pP6{Fy({i_zIW;G-iAEs)nMj%NjUaV#?ejg67b*$weRVPZZL#uHkjVzO>e=6szt0;pgY%I~JsH`0uEu^fe<EUAcx-o$+%`qRPbgS7YFDslKk}DW5?WcB}"
    "qLXB-T&hhp_!5dGNS+HWu`BAWS*Q#kFe$4x0<rn1l`=^(;wez96(9nrG9w=!S*oF;45VBn=nTCr3b-VzYok-9i!9BlcPAyRku04nU8y;+9~OYC$fqbFtT9NW"
    "t*ErIqM;<LcreYVSR6c`Qmor9ZX*S;{hzEPE;BZz7@NPV+bf`>6)5_vu^(BcV<uOkZYh%~h%%F@>MrRr8K8)xr>T=5Sf$~qKPoRH*ejEw^BobN3a7?0w<)8s"
    "&ZuOfg{&|sY^)io*fA}tq^R8}?V`@Cd8fgiF`WLKVl#rGYp9^4j}ri}3^1f6W1UW^Or6T4ASXLCJ*eWSfvSC}MI_*;H?IY$pCx#+t*SUIIjN+h;gn3Vg|JPm"
    "jWJ&_Rwt9Hwj_EfwWxZoiK@M-*{OV-TqdWe=r39}{i&fRS*lg5?;mHZkEn7ai>e$f(JX#2ORVs##;dQZG^Tj1e4Zd2k+q{F0;o=`dNd@s+^j+*9i*PC$}~eN"
    "bEicV#F%R*1{}_;^{TzABdI*B!>ie+KrjR-jvK?Sl_`iM!6D_VEh^F?2Q;{=4WWvtAt|z-Cn^y!NTjzdZz6!HE}PjbVks9LP%c}X_N0oadZkpVl8clnqN~`Q"
    "H7e>S=Bli#u`qZri>$*b5vgpf6)4=R&a6!^IVd}*gCxtWimi>b=^+LvxFlw*nV>AF@})c~_bSdcB(d11Y%;biY$1FkXePd?=qb0UbEYn;Q7Shj>a57MF`bCC"
    "rXdQD1+V|8YNctRR;(f=D5z4bSEh5RyQ{^gn6|8~O`fl?_9sCoDVnw?`>Um@psX*qf~3tda2_KnD!R3+Rwrbr8Jq*Fek52lOQV&d5h{GFI3zKuv8a=%Bq_tM"
    "lAv{`>Z2v6FQwg~;T#>IJt$YC`zdrNkgQmzu%MMRk0?wkoGWp(&?85oQL{EEY9z@fRjkx0f2{ANbE#0P3bU)Ly&{|?oUMkp8ls$_u^K_D1tR63wyZv`2Ba6Q"
    "mneE9xvYq@r>(&rb&gOZFQ};^z^J&WA+&=nG9<JlJFSDHcdYlU=b<_*E-6W)O{T1-PpPJ&hoR0c#IOx8xvM%Vrn45Q4XBl=Q6HJAf2b^|nHhE~h7${{p{y;i"
    "RV5TJrzl>T{Hw#BT%DAu@27aQA}7D9St2zd8#I@s0IH5CxvKpqo28^I>n9PN^R0xNfuM7%0VA%eP^Po1+@wR2v7a=pF02PAo{`a|a~STaaIM6o4<m*!gskE$"
    "At~l4Jf`-naw&!>BrZp)J{{_+v>;t9PO6V2Rj7=qVzbmFMkXjGXR=u`wj}{28k@zWx2yxKzN;@R3MBg+OCjEutDuCf*Q+!m%bf(X`xS7Y0<Cr@+^tkFWVDg0"
    "9Uw%oZ6BH-qN~0m5T{HhS12v5&?pwG3n+B2x-kPHrmS15YN*_+ge7AiH<acq(yCpisT*0dNhKSrRJCxg%&54lVyDQWB(dP7l_xNg$*`>}Yo_F_>#G(l9<&>*"
    "uBz`PC#qg4xGCqc0VL+BWF7)2lc;SX60q=#vMb7}KP-}~z9mns78_Wo2ee5i$fSF!!Y2_Vf2hB(Yob;orYK6P&7pFx0IR#JEU>$$z9Z(Dt(?D>{U9JG6|6g~"
    "-7?>-J|LDKQ>ZMoRjypDO(}>azA8PbBPBJmydZn4peF#V#jG{0^D9oQL#ui;RjRbBwx4P#`Kn?vd995qQ?MB*VyogPuPHYp3aC9MNvxtM^(KFzVHXLhdn`jL"
    "1*}#dYO0Z`>6y6<wxso_GARb6Xq_D|ud1#d$Ej$mBPz$FRi^|gCZvR{L8$wwV=T=qpDE5So2mP$izrW=FDEsvtS1I2`>87~$tc~SOsmEzDy)L6fUgdx?69ON"
    "IwifRC@IFDnHwXkL?;}k_a#*&fgWm{<QPe%m?)7lY8s%V1S1tNa*@KILo$A?kErD&m8?7{GpzKfJ0dPAoghgiC8G?jAu-0RGqG!`jiJOSx*z<cFsUUXgQ=4#"
    "My$H4_$h?8C@W;9)2y1X3Z<j48>|7W*eYl=YAjBwJFK@R2dx&TJD({ecC19HX)2&4>8zNg^qX?Eg03*LrmS16i7Q*2$|e-7VWf8`94G~^Stv}XDyR#p7`UsK"
    "qNfb3-6eFWASE58oDsgKinQY`%BTQ10jRkp#<>xxMHm?w{iataIjbr$ha#+?IjK*pzpAmKW-QJqo39!y;;eruUMiES#Hm0g*|f!~PpihKTdR<&@T=;lGbDB{"
    "(x%g@VJK{>S*ckmbFqyoBPj7CbgZMJVx(xG6swRSHnAhC11OT7t1yYS6tEGgimW6lFDQ$wgQ#gW>!vxTdaNcV94k$%ZK>BNRVOwsSEP!u2dqM@-mQGH3o{`e"
    "1FplbVyb#6HK{=)V<n9n!YHGxWT-o)(5!^ArmlH351~RHlQD4-+bC12o-7L|Ybnkr`Y6h%V;~zSTQ!)in<LsWs;dO1XB<(hYM<OE{V`WGC@6I{B%z$ArZ`?8"
    "P^)tuk*YhSoved4R468*v#4LFZW-Pvl`?cFQMCoE#vJx3!l+9nS*(?*B`~)o5TP=vHm%epJ|&8%SFC5L&8np+TB&BUF{;TX1F@m1o)H?XH=s}}ZKYBs6e#zk"
    "vMko3&8z38uO-GVzOaWTx~yTFQL303-=7PxEvzbu$EUodm#H8%k}t!o)~JxM9V8tegB^_=`=f*_6sl(`jW7r@!6Sbs;vcpwjjL9!eX3!tfS{}?;3ZcHA2<dv"
    "44_}BRwNrKS}4RSg_7Z{Mk#(O)g30eKq_e=-YdAJ>m_usVW;sPIk9@D`JV=tI5q<+wWR~9*CmjvE2FWjV<~Z{|ElyS9woD}0;wCO{Gs2d4W*~4S+o_VQ7|p8"
    "pd5*&->5pP9<8G&EHHJcBdZmv9v73KsGAlpaUs|&+oD{n*D1uXfvK@4|EfD8E~~t%bQ-X!nkjRu+^avBS)_O=f2c_(JS=rE;H+n=RIJk|L9AOOtDy9_bS0&%"
    "#1<B*S1G%&__dCxvaCBaF(eTuPbJ!=d?>&&NGfHhH?Ll<G$^B}2doPos;prmuBcilGOW8OB&Z=OIjSSDr>HEcW31M!n<-eNo2Uk<RH<R8t01l@I;XrR=rEnF"
    "Ybb&;38t^ADXAr-7^f5>WhUaPDkTmxTdC+Jvape?)}m#tHK@v~1g+k)p{)<Bs+_GVEvoOP*scMo_^Rlej;kXiL@A>oFRJvUOEJcztSU6DOD2(}0<5vE?58p?"
    "(V(6Uf~hF2#jH=M&8yC()hJb<&MTm)D57vBi>czM|FxB;5hRnV&MpkLXDCn{k*g)5ovMGP$SQLv2PqAwE+<o?fvIFLvL=76g{XqD7N~G3&aCs5&!rhHRH>A!"
    "v96&o2^6-g`lG2FcPS1fg%mp{4TIvWV<3j2#WI^T*&tD#leEL8kSOq^MyL%cJ|Rmj#wnz<$*k$8#WQiOL9D|m7p#t}4X)E5ouxk^OEJMMqpXuMiypHg$Ep*o"
    "d>*bH-lz(#!KsO`myv-d*r&;>*dt?`6*HM6A}X91EghyQ4JBtL-l1fmpfwbz1u3i|G$jrwvMHY}U8;mJ@FRvI45zTSTBp$z^`nBQIjL+F6Q$3Ub0k`-izwYE"
    "Sv0t)049m5*fi2H9JC=8xFP(jilvXCVJYOL`l@auW2gYEWEqLET{1nbn5*eD86}dkE0eIRf2(&lnzBKv88WXhbS1*7V<~MZ+#6OKE2LemJE=dZ!>d)TLZ%I>"
    "B%vdqHm%~PU8ruU>lrC0ji~^w*{M@8KqxV+%&#n|&KC!<wyLG3!Y%D69<7Ba3X)-_GAYw8o}dURGp5fiVyX$N=P1Lg*``T0+@n$+J*vp63@Ajaim~-2^A|*{"
    "m!R4xN1QFGiL9lnye(8BRH!Z{eIfB8EvVHnJE_q!!lvCLh$&^XW0|k4XSJvu%_yHJo20p^5G9<Y8K@Je>oEPLHl=x~CNBaltf4oiY#<9M`KgeoMW=qR@F)?e"
    "sHx(iJ*$W{AGl>E*eIemfvj~RkSC2LHmDP^xvzt#w6XXpEUjOvN*mLq<tfrB6s*Ld+No-$@*eTCNva{Rag}B&v@-Rn)~Splj44f_kttuO1FcUkMXVkuc(iS%"
    "LnZd8v8<aXk)5fcEhRrFVKdaVYNXIGUaLH<A2YnIxTqeV8mk7aZ>GL3JFM;~FrqXjIVm@&M>037fH7$&^Q4%fA*p+&U93f|f-erIMyKzm-mEtp*`?hrh9(X*"
    "9jWQ2EUZ>9SRFO0#k5c>ogq4+_p03{cO)aGva6XJ3ou=+*{dw9$1Yx<)iKknOCty%DJ5E{5-C2l38;;%5hur_9;4W!NUXoB;3mqmd96gGt09r43$tLf3^aqP"
    "g|KU<b*jT9{;Wx=8>|Q_*eO1&KPcxU93^5Z0F^;58YSc?{U_QWSeJVum#9jn&!}#!h$dnzv8vUm;->{6Z77i^vZ>*z6);YnJ*(%NJ*Yw~|06@FswEO83#k9D"
    "rKr2Ba;u*h9w=QgimQ#OZmI9A1Sc{dXtA1^crFR9lpF}EZLCe5PaXoR0W<O*DH(z(f34uEDy$5trYZX@tE7P_a;F_EizrGbXeuKq#UYp};i<=^4kXhmn4Iye"
    "YP2z{gd={bZlwt^Ofu>v4<+L!wX1Bbx+0z}p(A{$nWRxCzN#-JOr18Q4y}u_qN^6JuB+Ojo~5FtKBjuD{jEu%39B?D@hHX}6RLx#l_-U*0UH~rmaCAc7Bp}!"
    "KAJeB*CNKMcqaZL{wQxCIjml+(5reV&#QW>2deF_OeWr}?yP8>F0PfTT&&6{DJqJlLmuQPWt%=JLa;R|Hl>lQucZ2@Q7JsIl@rXEkD`$&>7kG#${?v79<b&e"
    "@g`xYq9?7XB&=W@^)yneZX_-#Eu{ygav&=%r>V)W#wmUx`y#?HMyGzMWTzh@#Uh)jY$#+Xsh5H%K_*BkUmOmsJ}3aFKrW)O!zmJ+?5VpbN+;4Ng{9)7gdX#$"
    "w4i<+r5m=iMXd6yULvBc*QHso_^bt~`>LrlA1`aE6SX-gUaBIgYnvh}OQ)zH<SBKme<~m#Q>@J-Q!$At8!A~LI4pUnQ><{Pn5ns_V5*s<4;f1>HYC}oG_q|T"
    "A}H;!VIW+g&!PRRKC9BK;i|>3dm+dyK&tC0^s{HJ%B(yna;XZY<EgDCL7ZJE6f1zIAE-L5C@^&@c{F|$BqUZQ#Sbf%kfNBZLo>dmm!-=f-l*fMZz0DvN+n|<"
    "cqmRNb*G}VTquvI<S{-cq#pt!IISqG)+Y0$C8ANGhpyWpqpSs`FErG%#4kyxz^9Waf}w<{O|1Z}&mGC4)~qZcP#kEq!k(e55ve<_aI8AA7p1`*Sgag1zATHW"
    "5wYVYf~!3wgQz_${3l(kx+B!3d!}xvjHdh{ZXabM(I-C`RxrG)Mj<{X{3gn%v!snK6r4=1GbaHotR%mv;Hly-9jHkve5#nNT@Q^UL#1Q0=BTAIkCHniMzTY!"
    "w;V<&II7^O)26L61}TuN0j_?fZK_(WsW4ruY%rLygRYFJe=4P^NF79{X{8`4kB{c5DXi3})T$^eVJGV}Q7UvSq$!S`&8n9YxhWi-6)5y3t(w)U0Vq?XWg%Op"
    "?Je@5q^yA{gDusd+c8h9QY0{}wX096ekt8CcOprtSEW5E(yUxCh@iG8ASucyc_%d`0w{E#%L5BDi7}lhceKTq8?2_LNhsQ>(W|1X<EcC-WvH&D!XtmHt*sL%"
    "%c?=Avn=bVfgB|#1EQg-sjO+MN36do6e@wLvo&9pf+;yNhp0p)S}O>d>8F?`h^|bqLap4OIH{_nim}Klu&S1=rY6&<tE{gs4I*1CP^^-r(x_V>H>g~!Ffr_`"
    "1uOz4GNEXv`6#8OuP4N+0w_PKtEwoeQz`QzqNian1gl#qXCBC~Y^y`9uQUQCznB>)(IhRY6R85MEv0&>?X<2a?W!CoQmuC_sVxSbcp=XzH?89%8YA7Fj+UIB"
    "J0$a=UY>ERktffg%AO=Jh$;~>?4xk0ZK!xK_^;BTa5JZ{ovh6XejyB|M6A0eBC1>+rmD=S-m3|%xgixV&M3*NfGJd=yQy<3{-Cj>U!h;A(k!Yjx}W`@PO;=5"
    "p{QQ9-5w&UEG&wiAglYVBB*69b|e(8@T2Igm8^8B+bDi0^C!BgAgdIsHLMh?z#sgo(yH1Z<fwqByAWZkM;_X%E-2xwFrrqTV<6I{{HN=sk(U{uf)!t|x~$YN"
    "IH@qH7NUWzG@V1GKd~LGJ|>^5Y^fHV&>$10v8(5#aWq_`PNk2h=da$j^|JG${3q<HPL(hzS&<#5Hmk;}3@QjH`X|gPxG)>3pQP2WR4L^judEm(C9dl&=rFRK"
    "5UznJE};@B6(w{jOQ+nfiKud|3!iMPwI;ixp{)=o7p5Dmz%Mka4y&!KmnfU6jHKtMzZ~|Y9IMzHuPw5z*Q6{h;H%24uc|pIkR+R|B&KUHHLQ%WCafPNsIkGO"
    "`lxuRtF67PGpU`doTYFjFssU{f1{|V@TFO;+9ouq&aKWOE1$$CjvG6zax$f)(k#NO0iA-Q{HHS<i>!_*#U|LHohg#4D5zc~)iau>bf{^e_^dA~pdAvSn~r{^"
    "1F#n<D5YK~U9X8MGbZw-X{=`;rz1uv#+<n#My#2rC7?kfEGfb*2D197%pppx&>hw&Fe*-|kfd6!7q2I%$f+nQ6{^-KD<g~~x2fZ<NFfy=#3;EZ!>Rlm`>|uJ"
    "CZ$844VYJ^+p6Fpa3`Ls)T|<{R;uKzDk#UNrz%;jJ)^}bPN<3|_bPWKTB;YPh9)4ayB%?=SSUjzw<5={60HIxpeD;H`=@>?x+uD+2&j@Nj3mjc*Q<=B?IU3$"
    "@+g)kcAYJ)$|#Vi!LDVVoFuoPUL4UGQYD(M_oeA8Eu1c_0vuATU?*T94k&%3-W>NFE3K*{nIgz2f2nb))GG5J&8!qD93eQa0HLs>Ln>vgo}>S%C##1qt|$wX"
    "uO=HL>m-A(vnmKFfUGYynI=svm8%{mW35RqMKCasWG=w4u%qKA?5g6Zl`4g*EhaoDKcy@pS)eSn8ZvJ$&7sn$JuGsnekwJnwWoI{f+z!-11D9hWhm|?l(PA("
    "S*-uE<f*N!6(riC2&|tWII@s0GbX{bg{Co(Yqc@3p{C#@>!m`ixF!%X@|XUY$SBFF-JYZ;<g@f4`7)&>GOS*vX&t(#$r{(CbTksFA1rSvzpF>A+od}#8J_j1"
    "a;bYJSEv-VNtc=>f-?Ay3LRpo3#-+uQ>wSD4kVEx^DqpR_N$g0Ni#+-_ORuwl%8QF%%^y#FQ&V#b0PJpqnw+p8J}+<fSlwd52=Ev%%Ll&RUQwmH?Qrf^(wn2"
    "%AjweXs7C_AFS3U$0ZP}#G@D`lBlSqDWL7IW-LrByR7Iblq;<h5T-e&6Rm?L)~K?u_@`%@IUYwSi!1gd<S8$)bg3w+%BFg#wj#+WYb(8_I;mS1Ybuu?39VPI"
    "-6q|irKWDGA*d0thZr!d#THbgZ6!e{m8t%z5GL}Zi>DJS+$cE{l_^c3J}v?wE}tPM7OdQ->==$2+^G_zUn;;Q;3*HK0jvrr10{8;J*i`uMx@=WjHHPq?Hvs&"
    "9xF4LIjSQlB$+`do~&J_M6B4Qq^$v|X{0l!5TlG94Xh8XRw%46B&I|r7b*BDw5lmEpQ>S|o~nDOO0vS8k}+a0KBNMrSSO377pny(Ijnvt#3oBAe<o`vcp(L<"
    "Z6;x<h^_e{Q>u5Xh^m3AN+}(z>Z$B3kR2o{Rj(4PjI7hNDJ9t|95Kl!xT)H#k}$X<Bq{tdA}LI(g|0WNEGbN?kF4dX;EsE)-II)@Od@BTJ*|7H=dS)KRxOUD"
    "j-|IJ2Pk~3z@@8{!7mu7@Te-N+of=(l_!lZAf*B<XC$yACaab)X&r<ow61d$RVLLY1t{<&5TRD7l&EB&*Qu?k`W3q<L?FtvtFp%;p{lkfpDV_vf*Xi3Nf-sI"
    "d8GO!!zC#xRxFGtDk(Xt0~xY2M+c>;|EbC@%r9J}SG4va;;cBSk);?dBdPc+-Kq(!LZWu3cdD1J3NR=(Q6|G23$2f;S0q^;fTe+_#ie{E>nakf<*S(<ZK+4A"
    "P#<@)6e30*2`qxFx2sqwD6UE_a;o?&aje6Yh%kz;6`fcp-zf8}a;##pBPAQC{i$~;OQ{Vf&@4|R>Z2|$WUHQ`GAb6OTq>$5-!`3|2CM9+hav?i;;iQ|IH@Ev"
    "zNs}Lo+7of>7ER!88v>RdnnnTt|ogYVv|0o5}aujhb*-y5UTkpRH#_9`={`uJS9gd%&qvW)1rVdji;8T*Qh=sVXC6CA1@ZAmZpocK_#3aBB%HuvZQ9K11qr^"
    ">M$0qh^)q(Y$(DFd7}=f<ETHYVV$oh@vK6z=rpn_=qa|TWv4Nzf~)<j$f$v;0w#j4VH)?Yk){Hl53sT+I;pfS7OG>U)hU#u%BaGn7B2FzORdzjE3GFEnJ~Pt"
    "d!H1YLyj@4U#VQSxu%>bL8^Hwd>?fv45!&9B(cw~Wuzshx)ZV}zN%HHNjAYL6e%Jg8yjn>t0-<LUMRt{lci{@bg8|aKqLexps@%h>L(njG?arVmZ8`vB`EG4"
    "axgX~W~Yaq#-@6yPB8x%e;U82>YyT|+oRmD<*Y&}Q>KI@fTKn&h^FwOW+;BHWrahiQ>EssDXa#rHZcw>b1Pu1->e2CPa`IxqpC_EZ>wA(A1Yj@QK3d9;3~YR"
    "p`Cv!axJK()2u<N2B@PV-zlH2G9Nt@ZYp>nzN!PK!6XbV8L0HD390ZNR;nDR#Vwbvf~+wtJSG_@l`uoCOex8xTdL?GWuciS_N(x#4y-OEHmO6Pfu-E4u$;`W"
    "u%RoS-X-Fl!zUmqw=IAv5U0|p93bZ;6DjSTL8Pf8A}J%K|C{6-d#p;R8LY#cN-Dgp-l=G;!6^ry)2ZjI#+n|f*(qF^a4J%++#uASiKgs>;i&j1ZKu4dP$!P5"
    "U8$X?qO5MJK{J4)QLK|R0jMP@bEYjQtgx^v;4LMrF&6)z^CqI9AFV%`)T_iRN+sB=;VI&(oFsNK$}H?Mj;MDdC8qePUnk3>fg*{k`m0N=@2C_i9F4H4n6bI8"
    "R3A($t*LgWaw`U{Xrw%-3@?H#PN^WOdZ-Sp1vA5;DI5==Xs0Tm)~Gfpf~jF7(59ZI%Bysw6tTx7wW;=*)gU{ndK~H`@14#lLo_d_B%@R*1gYbrzo7H1bEsmn"
    "2oWG9!4>5sX{RrwEim>e&8xqxof#~vbE>r{$euhZ>ouYtVX1<v>Z~KMaVa67Kqp?O*sR8*1S47|KC3jWcPJt#Oq`T2?W#Dc8?2};%cK}A+9)-c(y2Q(4YMyR"
    "Q#d9pIiy0VZzOFf8!8p7Hl3-dC@S-z@2SSE4Xvgj-lpg!QziYVoT5S_Q>dt_t|G!JOQf_b#;ifBoVDO8m!?0qKc&HxDXM-b-KmBqK&&yW7M2~fEhxLJw6^dX"
    "8mdOBAgnGZ7%71?04F}I!l}b2Po#^gfv-F#hO1McP?sR3<S4wXF{G*?nlDqT9jK(MC8Dk<G^~QCZzTIPM<op^uBa)rVktbV{4$HHdZ-wws-P|@j;NBWVV|%a"
    "^ES^V5vrM{$*B9cHL}VneJaiw3YZ$K;jC|{D5yHB->f7mLK*g?{jC$NJE(4}QLN=GW~mJ+&ap_W?5x$NI57DbsH|ZkJtL~7?yAozfUEE&Rjom-`56$fb0{#e"
    "@u>e9qNji)-Jl31*`gmH?Iu7dSSxC+GAe$O)iBYh1gjjf2chF7v#Z>w2BcjhM6KO0XsdE8$d8FAxVK!d@1zK<f2?sPqNe7s-=yuP1}X-ul_`cP#+sidNg|i4"
    "{;aR8z?Cf_D=H!*kE_h8BCWC{?Wx?X*cFB>=%eW_d?>xAt}DDQ5GXsU&aLeo6CuN^&!}Z41+CMn)+pX4bFxGtX(T<VT`z01`7KkN%_wNCCoJlW7@0>cX{oZQ"
    "u&M^A0;{E@JFRmlyR6tZ5~q@?IH;qm0kPLL;jU;Xqb?Gtn5j^#9<3ps5GPfwN~%<zwV6^L=&WxX9<W_0*{q?ZLZ^qN1}3p5hpJ?uU7@w8{vbZD<|jBEqcCBc"
    "T_l<_B%)8KQY<7Xo}~_=@iCvPX{8=6#w7kK_^4>0udHXRcdDr$RVjfqKb{$^5}-+};3;t>t2E84jWM^XY?-7W6{NJKdL$kx&8Q!y(j`b2Q6x+y*Com>5v%Jl"
    "S*%f{5Gmj^=B$(_BQvv_lBG8#yq%Pw(Itwj9ju|KkSh@=g{l9m8>j#=bTMWrou_)653ErkgR7e*Qz=}if2iA)*c^2+AsPrMMJfL(kf=PaWvjBPjHvZ6=(F7@"
    ";WKV4%B0Y&ETh3J!lwzaRjY%k5Gik*5hIo?qABk#Kpa7+bTA$yb*03tbE-`h@vNJue;jfzEGUR5BP21Ufh74G7N(G;v#f%qz9yBdR4b&Uc%}QTY$%JQ(yo{("
    "44(e0S1X^Xa3NeXB`NVH>X}BP7bR^Z;~9V+UortGu%%R*)f||lXqsrOp|R4STB_?R-6b2TBdm=k`5`$bS`}s{$E#O0>#Wi!GBM4n$fs12QlpxzPOWyVRH<>S"
    "J~B-x5UV$=OfQNeyQpd%zO2V3VVuXKhAP7}#i*w!87P;cl_*p$#S{^wA*SuL`6_-BZmMaaE2xUCJ~ND<wzCy7gR8)(YOMUI?yGgHC94AwswpZW-Xn!E@vWvX"
    "lb|%ICpJi;8l{q{7#j1Y%c$_I3MrX49VP>uLpB1Z)vPWwK&1?n9WB(Vwk58mh^Npce<u{Lfg|i6|1B=47agjca;X5V(;pGBy{Mw3b)ah^%B!j=WjBbO`zk@O"
    "C8yJ?P@_Mpji?>0W-Ut{4y-Vx`J^1HSSstUva6ys-V=JI*Q-sesHI{ei!!vH&mLV8<0ZQ*=Liq1{Gu+Z_BU6ooDu1&eWby$7d8DGVx~T<T&?9N6eKmYp_m=0"
    "<fbRANUXRrcd^H*A*zO~Whmt=1gD3nf-vi_Gc5z6F)#%(Nh{Q+2qS$W{-~?379_x`ima9@{;WYMKrEA~wWwUINidS3SEfOfVkLzsJ(iEIO(zv3=p+fI$~0cA"
    "T&CR^8l2s%Bq{+UPO5aQ^(`W>1gtKtKPnljldlf0C#$C<>8hcg?5x2o${$4_tgHtq7oD7@yR<N%BAPlUUaU~1N2t1{2`Ri0i7n8mrlcJoTc7x=#hq3uRGvvF"
    "jwyW+53EDBJu1Gc{50As;VF@<#UD~6Ijr<3@~g`kQ8Z&Gh^3gF_NF|aCNG_;O&)fsoUQPz-Ky@bb)Nw#9U}4~T&!!c52zg|D;}G&6dXmX{i_J6#;Wx(aj}Fb"
    "%d5F21}7J&G9=xsHmUWeUa5DhdML;!JgC1MH#1!<2dhe^C7ye$f+F*(I3~WQNUV~tbRFKF%qgd-a<5~od8nMSxuim<o+&e{%N{tb0<)tnL7)qw!KLjWm9)yN"
    "$|x+Ld8Em#P$P9OD6RM>5T=frT$vuF^)uord!_WS$*o-;ZK<^+IiYc=9yFLFo+&M&k|>O&(WgH$;Uf7f5+SFhl$@rhEu-+LMXgjRJ{+eUvL*bey&?6f1gx8?"
    "j4)oRLae>0btnV0?J7$lNun^OGAC0hLM@OW?kKe<n<N7uqp5<dtDk+UR;Jskwy2%2=ctP)kE`!5V69lF<|K8fL7F5WnirLp^r}>&cC5sni>b7$4IzT3buUz{"
    "4ye_ryP@Qryr|)+*sAs@At|<$QmJqyX(EFv@33{Rg`vc*TBvHQfv%#f(X5ai?yv!@PAHBfb18GAKeRcmekqcWzN8<mFs$-2RwtdL4z3Wa@0TMe2`ww5hp1(+"
    "b|{Cc#-TAIR}Uwu3o~w{bfk`}ORU|Qv8rb*{i(t(JSb<aUM6m`NGf8gd$p6P7^wT9vl{cJys8GRf2`Q0ajik6F)6OBqnNw0wXt0#F{<wpccxUWVyXG7zbb_y"
    "Iw?9Tj~YL;D<n~-118Y0yeg<0tfv$u6s#n$!ZMs2QnvW6VW)-_$|X}NovK?X*PbY=;;9I&uOS_=0ySbTM-v7rBQ0bqKcVcX&#CI68ml#^l%(shAg$9WoU`bv"
    "m8cUma2T1WF)2r=VXRZA5i(}6d8nJKXsq2TIx)|#@}709&M4=mt0`l)39Ke4aIEI18K@s9_Og(v3Zy!lV5;*Zq$u00zodw)F*My9bezqpd!{j}8?AM)qarCW"
    "gQ|xmP^#A?Sga(V4KiS<LMOPZcco9Bt0WJs*r_d~^sRELQm6W-vn@5Ti8UW7J0kp@Z=G}~d?>iG!6P^%3#Y0n@2tO}9J9Tt`z1rOyQ{0VimTtGRG`+d=Q1-Z"
    "VzZ1g&?MxX+^U)+8={J@)1TlZWvW-A<`iuziLSn)<R?EW^)zfMG^?2<2ck_Wk*TPqx|r0f2&yeC>M;JRYpmZkl_s;PTOwg5?5ho}9yN}&4W^qijI1>#hcr~M"
    "#jM$<v8<%3nJ1<*<ss6lNvvC^x~yxMPc#UthOyuxLnmRY&neR<;;6Tid7&#RV5S-=Jflvie5>U#ttQ$nzNeF&awk<SD62HAlC1x!QLH7bimX>EtgN3KN*{8l"
    "BD>6}MJcAMw=!oew>E1aIIJ!xH=%Z_5-e0STBeE~w3MBt*QFt&WUkJu$*X>p6_mlONs9p~*{mV3C@p}dA1Lyu8=AwLB&8@Lbg8haajQ5Q|EbBTAFR$NS)_TU"
    "zaS>7rl@i#d8%6^u&ZCIP9dtT6(`H8Rv-$T4KYO|3L=*(!W~&9_NIOv)2W55C@%@7Bq;BpJFB0i@h^U&2d!wWFDZU01F8cRSR1^lS*)WeubK~}`Kf=aUm`9g"
    "NGXY*0Vt9vMXKE=x*>j{oSMd{g{S?cA}Fb>s-@B@+Nt9zU#k}@=pz}NlBi-U>?h3{PppTeLMR0!_9PXoZ?Rq<0<1Eqq$sPhqpH-ary%jE=%h&?k|;7TWF<eW"
    "eyQlA<|rdF6d0MTXBCvL9w@3N<DR;!=&By9!K{3!t1ILsEu$``hN$POw<!iFT_8Fk38tzfktl1hL#Kwb<tMYBo+-?yQ>;L!UnF8B46O;KJt$``M6B1Quqy?r"
    "m?a~yL95-W3>}In6s@r-=PAmrF(!sGt|jEC8lsc0fgzWy2(3`4Jf420L#t4!5v@6?Nt>ak0W58(3MM_7za=lFjVAq}Ehh1vuP2eA1}BFlbf#yi_^4zhq^iO&"
    "cC4eJ_$Fd5z8=-BIIiKRA0)z{eyR~A7pY{VHz?O8>aFx9(WddMWv;!gJuX%!F(lZlVkTuMx0^Gl2_fqys-zGo?5kR^Z=NP8(x%n8Nh04Hua?TFk)_BoBepdu"
    "1TYUPU7_Qi`zQA)v8-*OBM>Mhj-%Hoz^uV7123PiXec49yQn^)NhYDGOQ+7LcqPZBaUX{v;H%=QaJ2IxJ|{i0)2C^y+@`Fk7AuD-S+rj=A|n5*VXT29R<=l{"
    "8LUz$Osp9wlNcqj<tP2C^`=LniK0)XQZXPXBB}waq^2gT1gT7<=a}CieIn?mZ7kavWvOkYORA?NMx~G@Q6QwKiY8{Py{la(614a!(;$4S86XrR?yTS`;jFG7"
    "<SjO<ml+AAo+p5`m$LFH%capF>#0AXQml9&Wvo=GVXPahx~FZXL9BWxf+Y5>$E*CP$tk5FC9u&mcBu#{%P9{i)vQ#kGAH7xS*87{fs8h!jj4yBKqQQw{jyK9"
    "PpZWvSR&vl@h969<|%+A<)kUBbgMxh?5mBe@~XU|cqu@wo~$jUM61}No+$gPY_mPG9Ib+|&?M}ro3+8O!Wd{K>L{)!ovdXxIH$5DCa!a!B_=l{k*m%kY%b%j"
    "!lyl@h@t!-w3sm|b{#Y*l%z<a@1@`;Z>2ymHmpA@H>h`=Hm$Uz*_@=OF0{=iQ=_D%8mV@vOsS@*RUTO?Ei645xguz+>@Aq28LSZ}aTwjEtgW%7pdT5sAEbz^"
    "FRVl;T&7X0@hfK_bF1epPn=MeUaK4-6sD^&JugTq1+-+b)t1_;EU6YIEhsvz&m~T(8Yh${u&Pn7S2Hj#r=*xDnW}xJb|Q%&;Ut5s>!1o3Pbmv6-Ky)VbRi;@"
    "j3>S<!zlfz)G(r`T&!-Yl`xU8FsDu^p(NKRp)m5O+MIcyL?K_3lAS0rP9S-#e<emLyr@Vf05K^e`mKzsAu2$rX)2_xE}`Y4pf7c-;;gVJTp-n~b|~7PoTYE5"
    "i=_gqW~_~{JSl6ZgEC^LO`YnXMko}maj1bQK`Oi`&#5&eHYl2@Vxz^NQmNLX5vz(H>YVr}KOVrRjws_Okr+uP<|fmz;;qK1MWd-NHLE2vN~px7LZ`N|%`Zx="
    "lQF2U$s7cuqpWbK{HkrMx2O@Vx2lw^c&L%H%_^X)k*Im9JE~X|gc-Og`l2o*ysT)XL9Oem;2|fd6|s*Z(W>sVxvMOy4KM8}>#Xl39jrmA5Um<13as*=ex^mO"
    "(X0F)f2y3P=A_%ONhW8Yp{3%b4XIA1VJ&kYmM!S63@7EKk0slbWvSn)KrE)IgeeuJA1QRIq^v3^fU4Xo@}e3kdLWH2W)!F+Y9PBSjw!Jt!=oN3L>2}tRHz`K"
    "Js_ee^Q&|!{Vu;PzO2Ze6|9b^T&Rp7z^OheBdnRMC#(*r|EF0mjx>L%lN<>wNh*&q^{Ahz+o;v1<2IKkD!BKroh70uHKm0t1gAf*g{*+7LMel!>Zv5Ok03&{"
    "0IQ&@Vw*9a#i@NLU#PLDwXFTCKrIq1xF_W(lQf(mk1EhF{;K|`Hzz`&$f#teHK(7fXQ~}D=d0YPxF{ebK&*``q^f8r{hO(@tEio$6P<1*)vPzGd8&V&;w&Sq"
    "1SU?LJgfRArKA-la;z?!sjJbXt0gKI@uul0E32KWu&7cg7^?X&ZK?sQoi(_gU!6&+u&e#46etLvT_?z@xw!fyho>i}OsG3EOg2d>tEqM-%A?2}2BV|0464DT"
    "h9n%R@+ieLg)1H;NvujPBdcID5v(U69jTeMpfW}v(=j?O2P>MSE-36JC#>D9cqa?3ovd`M4=GTr<S^eX5*{n2U@T83N*>*(lqp22Dy$l;+o-y)eyW_TH#3?b"
    "KdZzaV<BT9Nh!;$Bq*$<Ix`Y2d#O((f2hJF5i?95Ll}K1@uzUAnk6>2Q>k94Lmn3;W|fklr6Dt^elQd(;V4?A46BN%*{Vt*STGbOcdE7}up4-)1*P#WjH>ml"
    "5~a$dYbDwqe;)FyVlwQkR;rY&KB-Y9`jzymwX9YbT`VglHLK*S-lje->KHaDU#3c`o~q2K9HS7gu&M^FmL`2C9;v4>jI`Az)|QL6TPd_OHmUO~IjqIC1~Y4`"
    "&NE)Hr!2K74yYX|;jB2K<tecv5+GctysT(1SE8Au86q7i1T(>@pd3Y{tf+aZM6J~<o2NB6xT=1q7NS@vjVZ%5ZYIa9aG;x?-j9^1KdW@GsTPVb`l&Z9JTUaI"
    ")Tu2fWu#!DbE}UnhN6e3jw?u|(VictpS2Dl;IvX8o250Pfhqy5(4F6&5v}B`J}2uUn<&;K{E!<d39KqHR3Wsi6|90YQmja#O*V}jCLT^3AE?48^rR-MFentH"
    "h$B_18zvE_KQB}?@il&|f~4=P`K`4mS*5cuKqq;vPaEJTqa>3vEw*neAF95!Ehn_M{G0$QP_Voz%rV{~iZtG`Eu`x!o+<99lprFcg)FO>46M^8uqIrsw6F&_"
    "R4O<oK{gbj1|>8l=qL>=Pbs;i$|3nSvZxOnO0V&&6s>W$@gShAueXe=BcsPEEI8aSODPDr0ja*A+^$cn3LH)vJ*hXOpsETemZk(K#~os*KOI&ousQIkdNiA~"
    "Ya$LU45sI)$0DC6Ex0qLup3AwG9NZA(yH<`^Q7Xl`XkS%ccwTvk0VB}G`W7HG@k9Mcd3&cFruL-SRUuBZ!8C?U?i-Z1vlKb+BQd}&Z%^({;KULq^u%4VytW("
    "wkUO-;G~$eygb1qMJtCe8mLG%$0)-p>!Reji@Rr-!n2t?f}%aGB&;H!=_zI;^c{4mAEPiLQ7h6pM>@qazbKlLm$z)FK$QL|uAhIW45?Y4A19@_P$N_-7$E#9"
    "-l2CjsEx8Ab2a!SlPUhJ$|o2x;3)+*uPCr3d^oVI#wKbM<0-|c^Q-+hNUDsfdntvhL8PIo-?WJ;fF_5mG^?d0(W+x6FQ|YgVY(VA6r~L(tRWYyp&d!P3nz*<"
    "pcAyH6(-dsPbuE51-bt!$e;ooU8<9;E2wa&5hkQ5=RAxd1ERaAMYlgX#=4HAUMO{>AFNoK8>t?*+b9Dn<*Z33iYl8lMXbK5Z>lP{sh)(mE~UMzrm)*BxiB&#"
    "p)?(|lcz(ak*hB(u%KL?3oSCFADFlx>8f)uda`ym(<6bRI5+2~HmyJ;$Pg$Vo11g3wJ2~n8L4QY`>j2v5v-TEz$HW?Te#I4OemzR7&k#K)T{`$jTl6xAh5nH"
    "bF34iimG-eR;1-F4i&Gbk*K$!>?sNzi8yy5d@&xZf+Ve<mY{E=J1Ly1o47M6z9a)GN*&g$U@6x#xhDCuf2k=ccA)w<>ytmOKermHlBy-AV<!?VQ>vJ&DXQ?S"
    "eXNC`z@!VKZ8$NsZ8OZI?V1Oo9Ib;NYN!l4oU1)1(5Vg~D6DO*DKyBcgQWo_W~=@&yC`=lhpdb*o~*kiMXLubz9{?}t*l9`O)55}2b=>Y3#B3)))u@rh%`Pf"
    "TdD}Fa<HBzz^dsg%qTi3?xC2c8Y37eA)(l#2Q>Dsu^V$P%9*~PrZg$4k|OCI6|s3NxEqqE2&z`B4>D4)<f((I+N_=&xTm4Gh^oLQV5sD)oG5K1bF5XXrnTZQ"
    "n-{*Jj3h*-$)~Wal{9c9sUQj`upFiwgsZZ*NvPT^%_W<oOeZU`$*Eo&Wivi0d?{b5I;udd<|;y|Xeg&Dy)X-?W~v&ihN}lHnzNs)v?ZdYzO7j(v!htDn<>nw"
    "S*&s^2&f6X=P4B`T&*iPQmBtP!6ly@Sg$p<9kdY{LAFLZQ>L`1qpUD2HKdLwcB;*&psS1~bEyoQEjbo7oTtqx5V*6WO(pT0sjNmUQ>yu__pF+?3n{~%?=&-~"
    "R;uSV0j(P;lB}GpXR0qGak5*tx2iiex~kbDc{o?FIijngZ7B(()vJ~+-W3|9sGPE-0Vh-?GP6Xiu%In47OW#A`l=qG#3&#fyR&yG&nZBmd7-o|gDPLSU?Pe("
    "Gbn*6>#RV$P8I>Ks4+dR`lm6hCa5MXNGOD?xvV;+dpKz)%&7jF&Ab;nUa^a$bE*g_Wv-bc)*${aXRDv9TCHj;jVepJ$UHQx)TbXh?kHn9)h0-+;;j9+AiTh;"
    "PrFb(x2&`#lBu~KYOE!tQ6n&)Kc@y71g$YTPCYBQ_Mjpka<<7RxTC<N3Z3O7T&z#8>?BUQ;;gi)>@|I*{U}m6{id)O-#XK!MW|>iWV&IfZmcFeB&^dY9XMyN"
    "ry*dZOR0;gU8+1ZAuJlK2r8(md>^frKDlMBgSm{Z(Ign22_DOu!YC~zbvVPOvMh6~O{~kScqVtblp8!c%BgFph^H{Ofu<L$;V2Z8C9IIDt12WaZl$ZNeWGrs"
    ">pBFd&ZNvBU$8qdQ@qx!0j)rhda56)qpR?@_Z2*<ogl=c@T*HFfU-BN>m|`LK`2GABPN!hSFolw=`>5K{IKD*hASYYa-iFwm95CG9;jX+fvnD~!>qj~9j+9&"
    "kSb`ZO*M+FWh05L`Kk2|b*O!-JEtPBp`z6sT_nh`@u(0rCaq+wz_cW+NT-Dn6}ASpH7M<+{h#71O)cN2E~q!AQ7QSUcq)dp7c4oa7!^UL_b7U&zAy`&s<*2q"
    "Nt{wCPOXk8#UnZ*!>0ADT`26Q_N8+y3akn;<*Ny_s3pH9J*6=y+pNs2fVPmMvZz!j51Yd++ZlA7Xr<pE-m!tK_b0<9H8R1kqccaWz$neE!6!v1SgZiEZ>v2h"
    "f|2H|XquR`c&<^WOCV=3qN<~=Frx9STCt_6EV5Xt@sl>O;Gwr7aUU?ILzu*^iL6$rxT@Wya;HSHvoOD|c&Z>I6SW&8*{D;gv8!hpnjBNE!z?Vd=BV=~#ITyK"
    "WvTF{v#75nY%&EZho{!5KD36lf+#yNZmEi==CRnXu&V&A^sB2Wk*nRXW337$e;_2Q2rAC3!?M+=&9aNEo~Ng%ag>3jqAB<&G&C=tpe)ax{HSoKilc9^IVY(o"
    "W2p%zbR^BRcC1h)m9^$5rm8R-45hy*7AIvXz^t7imlgS`A}RK%u&gV%lc(*XNv0I7m8j#Y^pyf5=cvFZ94c5TCMT*gAG!yoyR3(_)~5j;ho%%Ggr}XbfiM20"
    "^E0-y7L(JZjVw+p60F*<Cn>C?vLf>(|En)7nXN^tVxak?4=pICji?PDb0%CC5vYi%=p~abajf;C_O0!#;H-Nns-I=5S*^jT@RjJH^esy?ajPP;VkNPpLNOw+"
    "wV$jV^eVHdrz_5=8Y!8n5FaNc5uO7gy|iGbMlf!uZYzl@9IF(ppRCCsQm}3%8m-lgfU3oxGbBJXCMgcDS*qNp#~wE?EGpZs_O(K*UaV@WT`0gHhO03taikNd"
    "Z7nt_>#XmmxiW5`l`LT)B`KaJR<4X7aw~?g*rW%pBB*OD{H7qYTr~(E$EuUFK&65%0V;^7JgxIAJ*^(6uCOdH2Ptf$9-+;si!4c}O{+~Dx*fo&p{C9@{VHjw"
    "_a02BShPzle;5)hGbY?9q#|Lk?j`s(8z=QDs2WwTBM$hcPpsl8|1U78z$L({6ttk6O|1kmPXeu|`>!9Y{ifTfNvvC?86-lfQ>(tD|E*0X&!onzF|t;d{4vll"
    "6Rd@+lq29IY^>R&$TP{GWvh0oj;f+0TBMt_2%niR_Lokj6RR^Z^ClH0WHxlCP^20wF(~{aK_s0cfh1(9;k2==2&ylwYqGv4J+<PZ*_<3F;+lx8Td16{iJNX7"
    "CajU9SS)lPuPZyOb1I3ZNUP+kPo9ja1|~eIjT$nKxh&x(SgKg4$|wUUh@)OBYN*1bVW~H&!6+}PwyDq|1S!9(@2Qh31*o4WKPrYGt|_D<At<N<DJBmjHz?Yx"
    "9;eHw#-%Z%U@3$qrKk?6AS(u>r5!*fVWMIss;By<8LYOc4y=$X#;6!8^(dMv1gN#6r>iQgyQdr{K&!i`)u~6Egc#c;yc?e>Lmn!g)~PC{yQu6ecc}|0b*ibJ"
    ">?WowkszF`pe7v-BPp0G*`g7u#3E*^U#p6%f+ck-1}urFD<T0MX(rn&C88s$pDR|P3#>{al&gg-$*ZiZimZ*N;jR3%r7e%BX{pCDn5OD3D=9pm#jwht*0k*v"
    "YP573TB;YRhO1(rW-0%o*eUL;wkVpb`6B(Nx-t2;*C~xATDW^Dgej7%n<)S%-lbS6J*u&{x+zAj!=x#$I;Ws4;3RS=k2kueCaowSCAL$yE+-i?ey9Z}fwdj2"
    "R;#b6iK^x)ucwK!RICN8X&NZ4vMD31G_qx^j<AcZFs5m#n<>4d%&E1eIyE~g5~!RhVyY~j1*%=No~h+DhNOWd=ciS+%qJ?XH!TpW3@YZS$tusHNudWBtR&Z{"
    "jI=e5!6*|bzO^m1cC?Ntt|=;?E~JX6aTaW*e5~&gFrbyDf~ET?TCBLM0<9o4Jf{h=jirw%ps86g95s)t;I7i8K%87FAEEdx?Wkm@3n~R9W28YMHm#?%U@Ati"
    "jx5BiATV&OW+eZtG^*q(5GK7T^Q@pJ9ISk*`YVR4TdRpJ7p7sT7O=piv#fQX7b?&y%_2TANv&I-ryz)~8!X7IN}-e|6)63x(4;mj)S+9Y#3Az{8#ENBv7@Z7"
    "SuB|={Hq$L5~@Tj+AT<}Whs`aA}Fq%KBvw#E-Z$!+MeE{mZ@Mdy(Ap5__Tqp1*dH#gCl*S<)l*_6`sVUhpmq%0w~R=STGE;R50$Nh#~r{&Zy?4^CPJ%B&<8D"
    "U8_o^jjvEF-?qmo#Hw?w0;Eo~!>s=$(5Ce^n>Bo;rw_}wcqWZ1W~r&FIjf+aRjLlA^CTUqe;*z&wX_zn2%=Ub`835Ss;;>x5TrsHV;}<^H>><NFR1OT5GX#d"
    "6(w{oLL!c=NVk8j8xWnTC9#9D%O{4i-lnoCww%VTPozSnekm6sN-ION(JTBa)2(+XrX;N?7%w)cZ6&}kAE=)yE3j$``K93|MkqI-A}0?L!J|-}DXIV`(4tzk"
    "FCgYD_aRL+03F`3@wCIOH7ORXQK+4*;-@$!j3SAmu(dWQfhSX{BQj2~95hm^BB|@F_pC*!*a>K>39L4)VxCkh&I)k0&mB6TS0zFzo~D{IsjCsIAg<=Lzp}?1"
    "?<-3uU#vo`aVf^8#jL!mgQ!8Pq9O~XvZST6S1@|8^Bfqc#<-QLd#328WGIuYN33$J0h@%ehO2BQAGX1)Lo0HuhNc~?bu`o=l&g%Nj<V{qjI1dzW+@V;`>ZCf"
    "5~isrv#6yQ(4{^zaj4}X_8y)m;S<N7bFCSt46$J*_?Vrn>#1BCII9yJ`6^o;38tnX%9~=SN~CJBFs<z|l&S0>u_#ZqPpqz}C@g2H(W<4Zawkb0@F}$r6{IVy"
    "5wIc{bS4m&^|Z~XUbNq+1+5Vz8LUw$H>vciFC<T^6ev(A+$kchuQ4F2`y_`majd#GQ7H8#GOdKQ1EwS=>JGdxbDX9ms-Z$5AuVRBxe7$2aw0k#4k^|*s4=j!"
    "T&s#Ih_!vBeJdK6)~M#FohON{8K+JyBczn65I3K!sH2)QWuQzf2{oW6CL>5FJhV==Dk73EO{a~ZfHZrsajab|1RZv#?W)+c&8!S1Sg32On5e9&q_%dfZnM`e"
    "Wg*V2Jr%Dep`sS2=rKqj<E6%(hNvQ~j376+p(SrGz$t&Mb*#CuFRN1}=rq<Sl&H5V;HY7&aHf}}qNqWvL$39yLz;~w*R;tq!?%SgU#UbH4yyy4)1scV(<gwG"
    "bSNvUgseoo(72YTVXF`+GAms?UL+zWk*$~~GQB^nvbbnGu&HhwX%RW3Bdy@3G9{WQT&i{}{3XUa4mq*Aqa!06JG?_8;v-q8pelr(RIJ%2%B<)(ain3ODmW%6"
    "u_jMBL97+5jkQdzGZ{Z3+q$c}d8bG?&>YezNiM=Hd7bc}`l}Hjn=H$^MJbJ-2PVCvhax_#WVkA<iM;8i5GfQVxh6lWgsKE1kFcnyd!~sVt0xL5(jq{<b|t7b"
    "sHny&e=9+^As3>f`YWd=KB8=^n5YmW`X#ZVL8t|-2t7F`&mbbH54}$?ue&Lv;i4xaF0S~fAtyAu<*UH0s-|=%?x~NuAv_W!3?>dYAFN6-@*!QT`m2|?xw*=p"
    "thi-9zp7-c>8y^Zo+;a?d8kXNcc|VYldJ|gXgJ2T?4@2PV74xrnxY{ny(xSgZKe>Knksd<DJX8LTQtO_hnzMw5vP5q-a6MQWfgs_th@NR2&pVQT$U`NBP`>t"
    "T^S&v#;PZ($EP`?4yX+r9U{M<0IX4|QoI?bxxFti<EUDYMJ5ZQZW{$4FF6va6R9IA`l^&5=BDGkHL2n_IHdKgd?}tPHzrf6NjUB)>M3d{tgM%<T%yb+MWj5e"
    "S2)(Hi6w=n8#M?u;Jas`ZK=5;#i3rG2Cc8W*r-pdv#JiH4y;7ATs7V%dn`M+uOQX4#VV+$Nv}mT=pRiZDmSdGC94@J{hb-8M4=?EXQ*ha^DCVp`J)G|%dCnx"
    "$eQ}3G%{N$lPV-EHLZ^y)G4W;m6uvON)y&8D7p2f9Gp<M;~y%hFSgw#Z>cRL`!j(vX02W+GpX_>@U@qz;H;jj?jS&_t{aRUZ>+$pO01u%Fr&k)4>M{WN;d#9"
    "tg2G2$fO*kbeNZ`s<^u+{U~cGsu*UbB_Kqwt0Gphw-XDbaSuv5shTOOvo0MiKB7M<iYX?n@+_Gt+NYVTwzMw}kSZswpf-H6OtBjvr>qNx>mdZHU@6r&uPT<Q"
    "imG6qQ>l=#ExBy0CZZI$c&KT%xG27-KCgH&f+!5Fys?F~VW;dU!l^JVzN|N`$}CDK`k^Z+_8^foA+?LJ#w?Q_f-zMmU!|;=_NV470Gv&%LM4|rw;^||YNkf7"
    "^sSeu$tHBIWVW*+z9crJbFio&(kKzPM5i>Vo~%Hx86X0xJ19Y^-Ykl>L8>P$H<aR|i>PO(mZ*{@?k#??nJ926il(b1S*xv~Q7F%ys--h1h^@dU*r-4>i6Y^&"
    "7^FO%Un-R^@FPa7<hZ<~)22GCQz(Edl%yXk9w(6~$F;Vhe5+;@t2gJi9UP{q3n};~6(u4nwk0z$9<BbWGbi;Z1sR040j~k9hpGxRjI9keI;b$L$*s4pAGeAm"
    "XtXFgqnZGse<n{M3#5LhAgs2l1S=n&M<*FH^*N|8U92r6Mz(U9eynFHAtiYwI-AEG=O81wT^&ZM+A`^#9H>w<-zoyAGB?Vk#3s-sC$mSj2`2b4ZJ#nJWi%+Q"
    "oFP}N*(iRj-<*ImWT>;EJtP_^FRh}f*|){1L8k^JYaxlNekkauGO59!zcRodkrcP62%&@??x>xwOd=;Wd!$sXMyjf}e<0GSKOnFwL@9ZuO{EGaSDSvT949p-"
    "eK~Th`KtS@1G$bg0Jr6$ud70-;jYalIH~qC-zu4)upTy^ilnzEc{#bENSH%4Os{4+ekO&h0j+_wj<+!({;AzKUm<WA0j>C~sVXwAm8t8T3@SvYny9ikd^;|r"
    "Mkxj*hOz%AtQg)b60A%qR3<g9KcPUh#vBf!p*e7=lc6y;_@#d;7CA_!m>Kx15H$a)i>j+Py`w*s>o{(%1FDOvL#@H5Cn^0b6RD}9i7PfLgQ?G|{GR}z5v+_Y"
    "vMVL6SQpTydzwe6^10oW5Tk3XG^~{&&Z?KV3#w``Pc3<?#27y`L!~^eojFOVVylWP9IB(FHzrW4i!79^S~!9xrYLx!sj{3nB)Cc}M5#%j<tMNu%qX(2sUor}"
    "l#gF5F|A{<bR9^TG^hu(IIx8@y(gHd4Xi;h6|WMW`z#JLP^cs!N1P}S?ksn!7$i9uZ6S3hXQ~XUPBRm&;3g#~m9se|oGjj{f~OOj4XoF!gQ+wtNh%mA3bit?"
    "X{1H1^es#%w=G^PFQX|b(XL-9E+s%Nf2h!`HK>58NG881&8xC1NT`P;B&!T4_a;!76{bF{)U=^2yev>IO{J|Tgd;nx9xEoQmap!jnkgVC?<i27|EWo*p(jwM"
    "Iw`!P$|(LZ+9nUJUn`>{awNB;Ev#~?hbfjK?JN+b#j78q%qiZf?XQzA0l17T-xuO5H<zTVU8L5p=A|bt{;Y{62CM<Br87LN(<+m)ysJknccQ~7ldbl&;j}HN"
    "$}HzF%c$+Fr6sH=6ROLti>8dFy{jvxNT6dk@G>{FMXLW7*RvBU+NL6=0wz$b2%a6UIjLJQn=8Yl#wrx5yr-_Ks+jR2gEd_v`yflG>9+W~lOv+5=$=NU+pM~!"
    "maE>V(It|gqpGa6IILu<0<0OVNuoBVg|OMD?6kxz!XqxMho&;80xJ2d-8F+GZ>sL9NS%x(@tbwBfUMg!-76g^RjfNQot@Dp0yMfSX(-XE2`62w?jj(d1f*CU"
    "P_yi$?W<QKF)eE-6u0RiQmJ>NccuiFk|zPK$0pAy*CP6=P^^C+Z?kqGh^w74uB~6J;;a{_&8ST>m@#>+4zZ=R6Q)ifU#z+#8?4r^TqH53mKoD2hNzgaJFmvN"
    "7N~M1e=>a`imWE9KPajrovBl(cqS0AFCh*XYo+tBCa66zg(a-1Auw#KU7?;S61D`mm7i@eekcj3JG0!QS*M>Oy{hq>AS({H1SGqx@u&==`>5!uBB<jbYPW2y"
    "s;R!GMWxrQ93hRU;xk36D-tQF;vgcb9wo3d(;(k0E2Km!XsX$-L!~>e&9K0mzbNV`VJft!XQ;BM<f&Jjnz$b%^r`?TAuKkvT{Nl|u&g8{maGS;o1|l|jV0Tx"
    "^(M?GxS;s7cef*@3Zy%{Y9$xA>Z{+LpsqDId^VV;xHw+4d#oxZm?zpS<szi3L8x@7RHjj^3lyKXpS7er0;riLPc*Wh^Qk%|s;VueE2}W7FDa(4(Wt<t^SVW<"
    "!Ks0{W+u9nIlY6bIGA!GS~-b2J*>{U%cDc8)}8sRDyw5DXRI73eknIRg(&!|?5uH>Qz@098!y!+MmiWJ$f6@El&jk(AfeqU6uAJa>ZIbR-J&%e9VuxzlB%q_"
    "aH#L3VWy@w{wbxdC%Qzej2&dGS%VU+)~S-6mX(1iC#$t67$~Bu^)~;rkTwRSEUg46yQr0_Gp7(Rza$NyOrd)uYO4jcLAemB2(0(8Uzjksza2ZQprjHocdn--"
    "ZL-d?hp8$i9xXr}-W@b4i7ck59HJPj@2OZcZnG0Lcq<;NkFleyBCN+HT&PB#&#W9OrKNJMFss<B1+Rgsf~+mH6RcyXueRAJ9w1dLEjMzsB%y4!!ma)$nJt;G"
    "(IV-qA*`dSGA&@Nb1XzD{TR<9{wyD#EjGERXf6}4>7{Rw(5iPPE2Imgr?i-=CZ}bfE~>mKZ6zP3AS-^eQK@#Qog%6+T&xtWqP!Qa$0uT;c%+amaHX~^7N(da"
    "YBBz)W}-El@+>a6?Jo1I04RtW8y`z1eXFrKGN}5ha~P8>*s6rKKs~yvyeC^cprgSu=bWpdS0MwuEjYg=@wV<bqpO{$>n4(+&!LAPd#vgvRF#t}0W7nzU9j*h"
    "YN#D3g{^QY5GpDsm!ui1P9=^c4H@{oL@w+jLpbFo>MJQY-Ys3KcsFIF7AcUPg|Udd_oXX1t1301MKBL4h^Bie;VE62(<x{s93)vK5~_S16s@PGOtdqjc))fq"
    ">L}N$@+4m#yDdH$e>sw-iK`zVtg4%=O)17G;;dviC6^DVC94d+d8xLkz^4Eyk18%8#}-wqb*JvEUn10$WHyT^cPl0<A-57SsH_K|mM66**{b>(*q#%-k{{_N"
    "9;rR6B&nM$6vFMIqpa_|h9%vz=BT(OY^P2>Y%LqC5Hygu8mw3*_$c8i1rzY81q}40mnNpG0hm9!8M%5mF)0zL-a0fRfS-;gktuB-eW_%r#;o={VkJQ&WVlWu"
    "{;UwXZlC)n(kdvaFsA^e;WTqRTqvfw2d#dn8@8D$4h|2YJggd|Kq&n%UmztZXDHz+{uOkkwLADACpU?v!z>J)j+_>#wW_i#t-QaiQ>#5DHmo2iv>TbMOCnOZ"
    "N~rcJa4fArd!>%COSGbz(<LRXM4_ZBH>h<h5Ur1?-MfG(PptK+d^~BpKs93#7_A2!rX&KRu_G`(MxVZy@S@(R2P*wFtuKw0Ijp$0M<9r+XR4;8&Z!<a1vh!D"
    "^(c3<m!LbPAF5X=$))<NSF4?>>nUj@f2dG4kgyguY^mI+IyvT`8mzmlsjGG*+bE@=Nhw%3-zU_ot29Ba8LPFTsH!<6oUh!gj3f4-Uo$&08>-*0x+487vmVW;"
    "o~&6J%c~wFEv+}WZKVgQF|0<YY^;N*BRG;C=rgP)0ISBROsuV{y{fb)`k!Q_FsA4oR;YulUZ-^}Um}&XQYl}h1DUipfuLfp4j_lCV5h39!5m*D4WghZ&aBa@"
    ")-LuYjHY=XA~@A5(KFB=@~TUpW~ntN9jzKQWUHvC+N1ugIVa4pxH3^CsH_Vzm83niqpF6bairTQ^&MKN0k1u@c`O?z5FZ?rOs#pTLa0Hf8mzpljI1{!Gqa1e"
    "f-IpKkuSy?UZK3Gi6ZAEAuSuK+bLT&LaYTS^_kSGoT|LAsjUDgs<3yFA}Ek7AgU#*GOUcQD<;??cC~%5-6}39@uI67nk-AOlO3)n4<|sZEiBfj?xh>5RJWa~"
    "y(P#gH>su~1D~TLxG-$3rzT>n!lp5#fhP+w^QbAZ*r&2Be5u5!3#>)2?w#$WnV<C?h?1|ORH(wMB$!^T_P8FT@uMZ7Eh&nzHZn1zHKhV2e5@L(b|_~riJ~ef"
    "-x!%D*Qg4$1HN}5Zy9{Ff~&2iB_0NozO56oh9GMjYASTL5iDG&<Sh9o=pizoWh=)f@u<KUyD2rS7N>@;Um%hw5ip&fuqVQ!ZKd@rZlhPEAgdHAvaKVS+PCnq"
    "@+5kt7^EAm*0>g^Zm4~zTBz6{+^o>Bzn0l47Ns??iKUOJtQ764=q$)KBP@8Sc^)#VO&I?uhqjTdqo(Gs<tVBw)EV@mv8z`WQyjV`t0B51b0}S)g{hS^nJBic"
    "!6izj#HMSs5Fs6~9Jym0&>)2x@TPvE^d{1%{jAU=zp;WOE3Ks`$uy#@SF)(8T&kBLoF-=|MJo%j5v)h67M+qRJsu0X>Oiq2psRW_TBJZaVX2EL&aqh~k+o*1"
    "+q#fBcB`Z%U?R(->8Q>qh9zaI^r-(R*QZ%K*gNR7mMMoRl)CVw$tnjM<|#X@ekh2l)FxoIQK&a6<~pJx^&~wy%%u7y4Y3?5@T4_~g1HR28LGar1|?9bsyLvj"
    "@uw9k7b2!8(X61k_a%*_d#mQ8KO{IQV7(Ee7PXQrdLp0}H!QcMxhmx-*(Uj_*p0@h>>~@Q;3agqgQ(;=5~@0_{2&Fl7ABso6gcmv&#4il@|(@6wWg|~8Z5e}"
    "|2n0ta;p;_rn?3+skyl*xF`1}k*OA=Rw0YL4kN6k4=OFHSEmsw*0852*eJ*|Eu?g{6CZS|vZsYMxhah$53!-Nq$Hc9%B#jK!lZ_(Whp!y{UZV(ysS&F45lEn"
    "Dy$Hwq%b6^XrX{8?I%B=KB$Z=imbZ1K_3LBgDDKG@~9Fo!ziRBxh<2an5-(F-L!WqI;)8=1*-We7O^s~C#7N}N}>d)wWKDta;V6p<*4<jA*=|jmLd$L(z9x>"
    "LL@+;cBh@BWU7A%&oa~?<fLdOw5IGNbg0R!cdVMV_NNURBP3KP+$A`y#I)w8^{jELWhfk}+M^(>n50{#hA!SE7bi#|z%cT(CNg#@FrH<s&7xH(F(Qhv-ltir"
    "TqZCG)~G!$kGWB*#}=6?(G{z*VyBv{ai3wXEUdjC-Y_|}x-2RsIxS71A*qzD|0=&6maH?YdLRC(AGC>=K9cMr7csi1oSRmvt)_@81S^giA*?|xMkt*nQlT5G"
    "!>k~&XO+UISEwqJ+o$g<s48Eu?x=LJRH{&zxGbEo4WO&3FDP&*StRAOhAN4mc&1;hR03(M2(zjp7%xY$xvCK>I-W5YpsMJoI5SlpzNtj3JtbiuX`&1<N+6xH"
    "XB*WbN}@<6TqaPe-m`|PbD%7uuBh!TTc++K7NI#P^|8;at0++<>M&`tk1&az<EPM|?XBCLg(YV&qb1?3u9sY(s1l*Kr84`e;3efQC#-WcBqidkL$B*K4YVdB"
    "IJRmq5~zx)Q>UG#o2a6uI44@I!K(@&i>jY9<}s?bA11LXueB4b?Wd$E_o<$nhNU>JF(f}Vji>~x{H$TCW**5f6RI&J@gkP1<R$E@fwp9{hN)gJsjQtR@wIKH"
    "rJnbqCal(}+NGZ?uO_#wr>SWTFP^3osIIcB*SW7O=OZbs%?K&2%O-)U-!by2@~lH0->1qSry{wvogE)CBO{xZ1EGZ~*qHIE*E1Ze7o;7gw5U3(|EF=JLn#fY"
    "Xtu7XnkuX!WwY?Aa<p(C52j?MFsKQr|Dijuv#bb&E2#vhg|B`(Mz@fxEGmeyr!hgiWT><zx29J*1USznD>`wvV5P(<%cuw@_Z=-LW+qK052%=s11f#Gf4D9@"
    "Y8*r;1w0-kq^F#!4=e{Ihp8qpBB?t&+^UhFwYnoP;u{ORU8rEFTe=piTdE_hO+3&yTdbwHEv?)j`nbTS7AxT?j+nqG{UrZ5{1|7bG^%|pkQr5}<vlneNIGb>"
    "XC*T#8Z0U*Hlk6e45`i{+nSK9Ppbo~;U?`lgQt<Wek0hFD3%>Oax0@WSiPz!i?L5Axu@!}YbbRqL?W@M<15>sSgMaJS3DK0DmwTq?Wpml6e6D{I~(&oWvN!E"
    "*{Aa+MWdp)DWFa#G9@7~Ca88Z3n-VUsIiN*DzSPgS+bBi60ISus-PIBzNk{F4I<ee>Zp4h<D648q&R>$daA}OAh%5o5h*Ysi>5j#b*e3|i>dawSEVp3c_D!!"
    "i>M<iHK&HAe<3%lYbkS*oG|Y#e5xTcDj0LBh&GL-ZYR~OBdHmvI;y=jyQrC{lBIGTE~9=VzqRxrUo_?~Wu{uJ=$rAW8Y};%bh@}JdZMf-6{&=(7Njb-XRDAg"
    "aiJQL4k?Vb9V!~C(698R9;8~P|ER32Pp09cDk(;vEjmi9!6E~#4Y-^*C9OOqKC2}owVFJt<e{!GL@K!~m?>DKJuBV6Ts;P@H6YGCd8&dv`X)7}&#{odk-T^w"
    "e7^`l+@(XCqA9|sH!YW?d8^+bW-Jb@6{~bTA3mqJhO9{{p}lpeMJzR-fv6U(Xsg+-Jg6ML`6^PR5j;sRzpU{*D=m|k3q0r~7Ac^pce^gPFQQyM#4fR<f;*qC"
    "NGlPi{iVnh*s0t&s-SNW*QrL6At-hv(7d83Z@UpRf}~R*ajKCfaH&YDp}4@OYA6CA(=5NN04rd>)u(MfA0)FS4yj4ENGdI}(KqNUX{^|g1R{*3awexF$tqZ)"
    "F+DG)8Y6e8r@eDLPri7e?krX*y`xa5PbsjxG@zuYHLJ>?i>x&!PqyT$tgL0W5UgsgZ73e5f3Z$4dbJp-?xeA;k*N`^Z>qc~i>tt_=qTo@IH|g;%&ZnL`7qq8"
    "IjoAN;;w6%&?ayxJ1B0f1e44g)U3R;M<|*qpt8rP&Z&72_9c`Zb}dy5$*T^j^RtGx>LEX^O{$@)0kSTz`Jk>O1gwlGhpbq&qNZ}Czo|^2CaD-CaI_+<D>OZ%"
    "n5o*Ug`!NXnj|)zvok@WU@2anek0E$XeuSOWGIm`3aHyCrmK9l?jS0p(6Klv1S{?*N~xA97M!%JV<wv=IkV2Hm#8)+A+pr9M6{Z$o+1RPtE(%l-mIOrizqv)"
    "(IdVmN2pUM`mOk?daRK#<0JU0AtVndMxZD%{H-FT(X=11TPQRv3MM|OU?AbC3MZba*&+t1r>o^MA+Zm%mZ;vIfiK{rL#V2$p&6YlAS2BuMi`zj4XV(oqcMuC"
    "8LD^_C#JZmz9&v1#;hhN`lV>MA1dvvKdxvjTC^pto2cKU1}6BOBo$+`mn57ZhbO40FQ<B@@hz*VtFdOU5G+C;FtCCwVxi3`;Vc*>8!W+~5vFRUN+|WH&m|hP"
    "8mm>B+A4=KRHHqxIxT&$Fsr7iS|+cpj3`#3=@#6e%&_~Yy{$N@;w4%sAu(>N2CNCD8l~|h&8o33`>c+vycravC?~WpfT-1{$*UYK<E%fXoS_4xN~<?1=&i`C"
    "G_oJD?yRVzVy2KK<)SFByd_E`QmC{irz!d^j-<M?$fCoM(lLk^!Xx^mexdFnH7JOo*Q?bv2&Ad41Ty-rDyR6g!y)`0F{nu?M5nPRc%);t-=w;$5v-o3CbVg("
    "Vw=~fCZuYiE~7ZLB9s}dp{wGmF)X{Mbtdtw(yr{SZKfQm2&|5(@)=jGz%b}3p)Ba3POImvNF~%L6Dg>yf2GQyLm>1utD%0awli6s?4bCnuPcEhi6oYuo~7!k"
    "4YqQqX07X{OfDj!_A#8KTbvoJWTdL79j7@k0UhJ2=c^*B&Ye8E5;F0qDXk4Qpe`{pPbhRE(XjQrj<|5BZ?-=<Kp{mWj}+6HT&8!ZAFyqyoT;g)Hy0>0qBZxm"
    "s;dK;al90!bRLtWrYzMgwv<}2cPJFUIIOuS;4yBoCadZ<9VWLW@ie_5+^jsTaJt~P5v46PnxN*QNH$a^>MJg!^CGgQQKfgSDJh63mlnC2rJ{Bt<h?E+4Y!If"
    "z@)dJ6|fd47_ADYExH69y(*unsiqR8gQ^+0%NqhaIH?1y4J6jQ+Lk4)n73}OzOEA>2CE^h?jv!WkE|pXx;QwasI0jnn!JB1)wG-?KdOVIqOCzGg(y(IM4{27"
    "J(2b(Fs632z`0=}Ca5j0hpxLd1gq$$gRV)fr>F-gKB|JTM4$Sl0U|T42$avQl_(V<<D~qoJ*8<i#UtP=rKtL(O07eso}=C?ZmNQ+DX5f<`6@6qRi_RtCnm<M"
    "mMLyAb*Eb*@3rou<0ELLEx1=OZmQL?X`yH(pfCodoFzc2V5DRqb0$G5BBDdBex{eJ!>1yx$hK{&#x!;<Dk{(*_!un}|D~8Ap*O%O;G`0&=cVVYWGFzY{wSfd"
    "Mxz9nGpjbUN33I+sI(lTo~Y3vL@3^;gQvBmf2=*HH?NkfJ17h(^f2tI4!HHG1t>EnhoCzp-m1F0GAo*^$foJ1W2gtJM5-IC?xrfTyC$`&@2P+#=ciY&LNjct"
    "ORki(ZxGEZu_e}~%BlvgYaco*_N*zawJ3qNg02v_$Sjqtmn@s8A*`jVODHEIS0LjiaVa~jYpf&}F18n|GNM+arlaH^Qz)_{7oC8gtF*@<mL(f5%dEsC*|QI-"
    "fu``O5~={G03lo&V<PD(nxfw+#3~pkPpO2gS+E1LGAlWtS*?Mj>ZJUsBCT7hL?V}*uB#lQSgQ~>Qz(h5MXR4BY^ahgg(xJh__nF69Uq&dA|o0o|EIhs#jSIs"
    "OSpO}G@`qrY&6HSD=$f!HmMD!nXM$Pfh3=z^(6J0zbFo>ld9^oy*c(MwxCu!myOam?<O3myR9g;8@DtrZ@8T|5uy94!>TzX;SztJ;IkN@s2WWr#3hO~;x|9I"
    "V5C8;f3^>+8?5RP9w?EVQ7Kt4EUPiMT`0b*Wjh3}jjon9=B_EN{W$roW+M)uT(Wn&Mk#7Iy|64Oa5WL9q^WEtHY7us8mbArFDbOBZ-YE2(IG9Yrn4a`NxV3*"
    "8YYb!O(%CFs;HJFQaXGqft)HSNug6GDwzbhMX6FZ1fYE@d#h)+8mGdnKsZCLTBIAOS(=5kjwb7x11-lZzBN6l1t_E{bGL@8|FkJ3|C=iz8!X`}7^{o3_$O*3"
    "Zm6ECzpHt<qB+>8&Z4fWgrAN%qaj)<;;eHqJh(Hg8o7)(2`zD}JS2!K4JHhz0Hjc=RjOI57b(p#j5yM^kgE)=al4|Wmnns&Sf*DjqN={Guq4v9OQ@xuh%p|o"
    ";v_#d?x{<wpD9Ht!KCM@;<)j+cdPHOrin%&XfMRBYAFb<a3*!3>ZNh2AE`ztkC;%boGDqSp}oYazqMVg$tk9!Zm^rEwIzR<AiI#9yQ-}x1FUx`VV6lPUY;;H"
    "D5)kY3N7=yH7UQZsVRu1<0Ad5h9<BnIGQG?>=2Ho8aT|X&>`fkI=E{v?zrfslNlQx%%Xj&TdGUHSf>)Hb}6tKGOhc)b3O>68K(@kcc;>=Kd8wn4YTjI$hSc("
    "s=pFCDj_|s!6nG1HK8LYoTox3>LwnnrYRgc2Q=Ke)*>4#aJTF!ET`_Oh$~F27cCI3FDs<HUYxO}a5U2{(5ZGfM-)!1$~xMt3Z|1OsJ#udnyPF%&nw|46SXw0"
    "mMY7Yvni@31{g%RO(^Rl77^g3FRh%XLAS3YD7#iJE~F!)DXHG9+bQs@W~4i*lqC`<(IYRc`<gYjo~aQ#Mk!k)O(|@-oFV_PJs{v4vaMPZ4XUf96D(Ds2pS2j"
    "S07rIl&B%84l|XyP`HMuGZ|B*hp0}dEhag-5hV~OG%Dw%HmW-zCNiF@MJ(Sf>ZBAgC7WrhR;`w$KqL$x(6E6oG^{G9HL5HoS}WA7a})!uU8zhL^Cb>6IxlLi"
    "Fspqccd!~I{V6%9h#aw|qouZ}YN3%PQzj@aIWuRl<0W4)Fek(&{xRPt>8g4pAh5ovi>crl>7*^F+^Ns6GANUpmK`3TDykj0c&T5f6RQm={HuAGOfA<by0ud<"
    "PMmYBUa7hxAT2kgHZh7TtSN{nfh5`?r71JCpR6+{h9Jo%Fdpx$gDq~TBQRj6q$VIJO(Y&8m@7@BqNqur0VV$?Ml7?O1*vhUfv|re;HIFcfULKy#UX{Uq$~w2"
    "`l$J<_M;f7yEVm~oUBMSfvP<)yC_PirmncNoV3p>aI8-<9jei+87UQ>qpPW`H5Co2NSXz$@FR~i!7|`1Y^npSRkS^vNvpS}Bdo+AN}b89)}<ezUL|&#V>WoL"
    "XB^WpFQi{2uQE-mFOqMYd9J3gf2p1^;HkHuU@%av45-4EL#kq{;wS*O6qz_E@FWK)EhsH1(WLt!c(;KoP^bW`0;<a+eJBGc^)&A&5~6M-h@^`igQaG*q$MCR"
    "Iv|RmGO0ebETPV$Au({P5hRbR5T-9C%_9P=IH)oug*4x*swi5iW3*NzB(G|$R;bvi7ah!}q@iE5bgOx(Pn<FzFRkpeZZoqd7ZVpOny5l9cdXx};;{HDKeV?f"
    "`>o<NRVg45fUL<W$Eg{wfEik>pC~e&xgk0;6*e!i3a5T31-KO{JgI7@#VAp$QYlQS=pt{l3ahH7Dy_({)h6vNbEyHTcQ*Gal^$iN*tG+(<Eg+enJ29!fUec6"
    "rzer1cC7WLVjga^o~c19;GVZB(JWA{9<aZx47hPFY@x=a_ol?G!Kb>VBR5*CU?|h6%$lF1NF_G6T$u$nMy3+0@gzF6R3;Iu9x8bym!zU4!=#cRC#p!Nx1!l5"
    "0iBwx`>ar{rLr!yfVUW?|Ep-6HLNoxYo+D3!K~A%6sa&IcPp;EhQF-|L#a|Yu_g*WM;=$Ij;ye}iN49K8nCrL;3?h-S{yPhs3*m!{wX3KfT>odH6U<4Qa%Q}"
    "yCKD_#KE;Fu_5f5dZ@!B0jZd(ijmO4-KAr#3OrpX0HdZl<0q@ABen~hU7|iEmAQ4kVI=r6SDlC)H9f;2aVX}dq9=+OFQv|~{HfHe^duE2m!s{h&cJ4>V7x*j"
    "&??O%x+m?a=Bc%(8@&!C8LKEHR2}Ikmnj&&G_5%~1g)Vf-5v14pQse8t~tD_yeki;0jdC~RV6qfxvH0}(LiIPBPAB9jKfktvc2RfDXL8*3MLdL-za{>c%?iX"
    "Mkmgx<*M?w-#4NpjVD{Xx+nR!E-8AU9xp4mO*sv)RXho~rKt2JVJpBU8k)1JM=W(Lo}xM_3?p^A=C<NIkEL*;KRoXz->p}x9Gj*p)GN~;W2y5y-4~>(6ucm&"
    "vL@=fV;YpGk-V88Ii-uFH9dwrx~Ge{QK=~@94wP5j4D|v4Ik93{-(q`%Pg%cm8Kvg-Yg>|f;b1Q5HPtF?kp&%9H*J7!zG`mgtosJ7pF9+MyW9^wIFIacBv4t"
    "-J_0+%OR{hT&PH<X}BS)MyjMB04zKu^{CCL!mFSh-njatW~dOPd^~iyIXRT3^_tfthNX-aIHEN^m#qRNVIsn#^PeR%g|S7agR1~8{g!pI^{J4kuC5227$zbg"
    "W-<7!%ci>}L@8G+QLO^4ilq0brmbG7!KhcL=&=1LHmDOQ@h%4^lO%qi^C2%MYbfNUF0G@nNvLckBQzVSXr`d4@2k$L3$WpdZK>U;GcqQz46GWjWhm7ur!lv!"
    "?kn%Ah$%;^hM!}$eUcR?4y}Tme;?4Fnygr*HZO9qQY$;0*{uw#=_r;Yz%mpmB`j>D@2Jr%s;T=fAgcARz^o@O>!>FuCn-m*>#%OEb|hvdtt#E5$DTK+U!@+b"
    "%`wp<O0C4G=`3!s`7FGh#G?tQtgDhK`5>$?2BHBbo27*#=&$oP0<sRQW+<wte<fZqGN{ukS|%4bqcm2W?63y7a-gXkktyw^qO20IQ>qxI$Eww=$EWwO@S<+9"
    "zo|{DggKNSSf+z0M<mlKf-K!Ah^wnIx1Eiws5ShuAgrRWXQ&#X?l5Jl%Aqc%6EqmSfus8^^sXPOsI>8|lB-WDLake<OQ=M=h^3|}!K!pAt}I)uz&4y0psU>&"
    "o2bX5-J=jD+^E&5zdF~fo~VMV#jIGV1flLREiF*8l_sO7m8vl|l&21@RWRC_dZ-mB&8QhDUndZy+NtCxx3=3NSdUMni#2JsJvD!*<*S(_F|E}oK_VPB9ihvt"
    "W+~{9w<qB-2_KD;QKn!ro1+yot0y;|u&6gL9IN^!w6i!Ypr#<KU!X6nCoEO31*vW*WGptN6QQ)N4wERg%c<cdLaGQP87veh$E^Pvo*WdTS1KB}#iJu8o-^#Q"
    "$SjOA#up$dNj1)m)eXR?PO;Uv1)t9^T`K=5a4r0=fGI|#0jaZ?L?+#~qo!@5e4Pa;#j60S>npUU;<9urou!wk0I7JW&?bT>7B$H!BN`DU;Gq2(^{e)<11aF7"
    "j+XYUpq`>8-XJfq(j&U7pcz3dk}1@r9W5lH#i;A5;3rwFvMKkMxvY|z<soUE(kK+Fgs38`UMUf<Z!GAh52&!1z@s<1@HrGH!lPL?Ag3KTo+_KDm#|;H)4Z7~"
    "m#T3*Hlr4&38-HvD<zek9j8De<0-tFfv6xlh&Xe&!6PRwV!08i*(Yrv_9&2u(x@-6DJ=cBs3**)jWLHWdL#5UB&KO36FWC4Y9RBgfVlg*xFrxgl`A?W5vqS6"
    "F)EA}f~p^yY^>-mRjAe}W+FSObF7pqRK3J19=#(o1u2-UD2=x%!Jnn9l_upa)gn!*Y9~Rhqbc&a#;l<{Eh|<hMW=?kWvOYfHLxfu5U!dhNv8Rwyr}yq=9%Cr"
    "^f&}8ge?fFhBCIXNW7~hN~n~ju^EC9D=37z$Sks>tEdm6oEdzbc)1fM)Tbhr)T=YE6sVD@EU)A=_bi>LOsvGVA}BH}GA!~enJ7`I1*zF7lZ}|EwJ5l-X0*V#"
    "VkXikRxLE71t1oz`zVhd<EzA^*P>Z9AFBhX;IdP%1gU|j%AE75S+wVrsHr<F9kgGtp{rx9xDYKMOSE~c*CZCKLz{G_$104lt0kW*V<FohbSbf!p|F>%va+qP"
    "FD1>OuAyEjET{t-uP||_2`ri@4XA3RJtB@U=&X^i=c!98UZQ}tt|&gMc(N3%o}RQN?4@(5svxeI3nhjsB(`>^WF$`{`Y@ca#WU+DUnnE38zlat$0o9#S*<Rt"
    "E23;C!<D0{!Mu|xDy%}gSfp9C@T<S9K(Jml$1rBBN-dkTPofbgY^W6|M6GF|yr_ezIw8<0Q6)$zj<(}Cb1Zr&XEeYfe5E-k)F=!rCM*-J1ftTkk11HFD7H(b"
    "r6-}Z<EtF1in_U+0H|dnrZqD-E1vGUDy6}wnx|2$ASjtEBBF1CLZs$3+$mh9<RvI5-K3PNU@%pzX*W!;FeqoL=qt{oy(ncM)UJIW#--#Y8l|2rQll3)AthV4"
    "#;9l|QYKwCCKKi*u(~XxNv(|~%%q>O6eu*PR;(|qVYJYplBq1Jz&4DzXEx%ifG1|GQ><hl|0#1gpDA6e;;fk%z?`b7A~cSxr<w;gl%vTt7^Bpx;H*|K46uqP"
    "s<y=_?W!`LsVL1KmLfT=LMON=h^1Vt0w`B5TQL&2o}M+OU$McNx~MFsI~?Ark(vJ<3MwU_l&rv_;5B-$2_w)nfhg3gk2Q@bt0-HkLa{`+Jt(a*ZKQ3gn67%R"
    "b)kAFcqYWEDjXuW`W^JFI;f?nUYn*TPasLEDY*cp{3+9`#1%3pQ7ZhUgf?}o&!{;k7$<$E1R6cGo2p(jQ><2~jG%0(oGJaRb~WlLVXWIA04Cuae5nQ`Bq467"
    "6R>|L38PjKow89Q!>>)1+pKUV{U)R)LMchG#;fcba4AhJjH~{*)H*mK#;9X7W3Z4l;38%st*^GW^{?$MO}DZ*qa>@Sm?<5oP^!=y#jS0r?4|6hj3ypENixo~"
    "KdkL34!HIyO(=;fm8*WN6DWZk9v%I(DWvEa897xU<{?r$Q>>pNi#E`u|0VgW!m|OfS}5W+Agh_7m^h8CGpSr5?yB*s!kmzy!zNWEzbLGva3Cflowi4$61;~r"
    "TAvK8UZ#8`C8{KyZ@T9o&nbl_J|h3DWULUpzO0xv6{+8<yr$i@&8zRMN;I*q-X{F0grXHAuPeqV7AfDFw=-|7Iw(7&leVrj%(yqGb*jFnh^qjrWt&;JjH=-%"
    "q@sAIuBh@fO|lv&45*f}N2>F;F(ua;I;UJVGC7Q{C@}M}HmHRw$EYqTnHYkt*C&>!oG3CO`X({35w&eJS0?QjT{*R^^R3IN&?gBednJ-67aaIAjH;%oEiCh>"
    "n5&ekC8!;$o4Bc~4z1iQUof2^kSM~kfv74fIy6DA6(W-+UXXGq@hLvEBc?^E#j35R=PdIdSvQ|4r!1bRmn{Dv8>rtZhb4X{fUd=>rKUO@u^dW@$tIRH#F#X;"
    "1tpIvswe_9{;O)NBeXTCS*(7icqR~_H>}sJnj426(V#dc;U!|N=s2^i0XR;k45pK(i>(Hx5G43AIH`V}^(dE>JfEpFM!1A1Kd3&n=NZ8%;Gra`I;&GJRIJ0R"
    "U^4Es`W;#;hAg_G@TuXh6Dh}~FRDhUY9$}FhpX?eP8d0*e>lsgpRA#y^`hb{x2l(|<g0lsp&4PSGO@R<sjWG$BdR;6f3-y+467L}k|_49F{R`xey!-81haLp"
    "iKL^dLalz8@+sZ0`KhQXbgeccV5fGd_Z^cdQZP)h38yn9@2&QwOeyUi7PRH83L|5vO_c#GIF~Or&#Ps$&#0*<fhr0(p(EU)2DVupHzY5uq$WwC0<4&!=d0kA"
    "?=73F1Elhxvo`;zGBsMJ#H(1M%&OKQ4yc|fv!EEG<fyW${H%~EOTpKw!>Nh9q#<mt|0Z4$FRn2;M=WBjNj9sr8mfY!`6eGC1E=99)uM$A-KSS89-dXU1GINH"
    "b0qL6j4x;@kfp|<iKYK6a3*}P@F`}w9I7`VI=E!3E*WvOR-!ztG`>(L0;Mgh$}~_pZ>Vg&fTMSoB(R;R@GCy1qo{nTt0_k{z@}O!^Ptfvp`_T9(z(m53^@y<"
    "Z6Gu$rKP2wgp~TI61?vqwhY-ONu$1|v7O;CR;($y9IZmBb)qXZt)c0$y}HM$X|0Q(AgJ3T0w6oBR3>~J2eLG&W2{yxcR1a-rluaKo2t;KwW-sh&jm8Gkf^Du"
    "d?%ABo2W7^8lg3!uqEKCT$q8Jm=#7S5wC-+&8`2WUN9Ueo~VH+Cn?*iy{ToY0w!&wr73l&W2j%AVlhlBcPDeKe;808QLOo>hMmtSvZhb4IjtwH^(Ct)gscXp"
    "iX>N&k*q+hnXDPB`y7BA)+$G?I3WI))*dXWMlhbN(yaZdccTI&Dx}}58K*9+yd=h|%p5l+0<q$wNGwdKT_BXIp`-AtnIprgiz$VHjU~0Jimg>4>#UEbx2w{r"
    "=%!b!cAy!Z0;o}}LMjcW9i~Qz(HcppjV7}u9;Pa+$}o-}?5y9YgPP4OJtg0%RvE9Vw5y>YN~l_}DXcW0)2bpXST5BlW+(_IZK!jg*e%znXe!*P$}3_m$0|rD"
    "uB4JJa--@i2pdSN94XDKKOg8Saw)AQ7b+L4Bq}zd_#qgraxA+kHz^k?11yQH4lFq;n<OZx7c4#`|EX~;38?j~9<4<xT_^ypH!M`BZk%td7OvbT04rjwhbvnm"
    "ASpa3KBcQ9#4etsII9h)e=I?*@+<?Y%OQF!Tci@LOCX)0q^yf9nkDEZ0VxP9eIg($|ExHv{VKGrttHH;fhaqp(X7g%>neLIXDg?udM$P;4lFCIX02(d?IUk2"
    "Pbi!$0IKmFAgV5{?yR1we5gFEsU%q~@hM2I&@70n4XdNBzA8K_?yD^<NGVkvODtfmI-cIEQ>r2-c&3@Ed8^DP;;jj)R4qTJ60IkxU#O!jnXIRi5G-#bQ!1^M"
    "uBmIIdaDH)(3Bgan5um%hAFnJBCWA0St~THPb&H)#-oy|@+zhvd!{ceCL#^11Ew9Uo~BkN*QsPI=BV?fFr~(+NHip{W-c13iK(h2`nEipk+06G0Gc#0Pb8M7"
    "JgxIG$`*E~0;*CqI47l|$gB~qGOccxBruzv3#-_qW2?fbZy_)x0IY}@9wGlKPpZHuo+xb%I<6A6Ew5LiHmZHBPc62S{Vb~`;4u9qJfyIy0<k+QPpy`y=An+N"
    "7Oioi<hFe&O{9dd*C~-GbuF2wcr-UCnXCS!fik(PMXhbMC9B%0g0~^Kf+^Ff^`~pBTcf8s_$#8XWUw}*<1)M;BPRDXpsTtp>=j5e;jCjOuCC9tE~Z;Di=ir_"
    "V<aIa2C?I;-Ke#xaj_z(VyiJF*{m_MJ}w%k)hS{q461sa)~u{6ZzDx3DXpQV!w|75DyX?F9i4Y8q@GMC1DREvai=pXOD!j^^AuGi;ii2bGp&7`w=6=c;;dM%"
    "%q&W#)uqWR2r4Nl3ZROmr>X%cYAjzR@tRF6?JSz27pzGvi77#(eX0;5Zj}`xuqo`ON~B;a!X}F;tEoeo<(jZ6nJ9jr)2J6Lg{-S644!SLk1Vn$3MwI>p{wvB"
    "BpQn@!mR}?y{U;O=pU1+o+jlbEGWjL2dRdnu&U0iWi03_aVgC#+oi^<z$C;ePnIeqjj61p>m=<eKboK`ETyI$#jIJZVJaLS9+{}BC9RvOC9cURjH#`sld4Uv"
    "hOJ1ho38bu&90E9izg4LBes<(<|z=Y%aKMXJ*5$?Vz0a=;ue0de=%n_XeinyA**+-XtDG&(=x84RTwfT54FXqb1U#E*sN2oKCZwuU#y;|oGJ1wf+_&8SgpOR"
    "N2YBkq%04sb*sCsUbZYZ52-M$EU=!WL^QY{{FPTM@2i|Ffh#Pn6RWGF_N){tg)A?mQYxgYBC5(ST&zy4WF%A{`ylhB6{3I~2(A4pIHQK8XCBEZJf*s<39S^X"
    "Oe91oPO3^O$f@}zW2w-q)F=xn=_r$^-zQHhr>&eT)GRrnFRbsQwI^(>%dNgDQ>}KbU#d1NUain0`76*Ym#!D76EO3k;xXQ@?yI}7H?-BSO*37k5w1Y1OfcfE"
    ";HVQcQm-7YiKuok%^k6>FecQdT&dD7VlKR~4kg&Kv?IB#&z%jla<Mz4bE~Ya>aEVKDXeX>Kd;OlWv`m039w4Ak+M!ES*gOWqcaDvQ;n9WQLs#(dMeDVuBc?K"
    "@+yp}$|&ZmyQ@T`J}h0OC7I2q8X_qr04blS9IW%F$t=Dr0<C7P+bn#iH>`RbNvL6{%c}^g7p@4bNhq3??yE*AIxM9f9IR3#wkmicxgkoXqAg#gMJdK9XfEWU"
    "2cCl?kfk!E0<B#p)-F0O%B!BP<)=0z{U=2xp{$%Klq^ZDoFvMRB`yuCY%EcxC8GYVcqSsPJR};drY+2?PA7G(CassL0j#<tbFEyg^_oYg1r#%!J}fbxiLIa`"
    "I4m)$%d5Z`4lL*_pr|vc*r$OgDl4L?d@OFMZK^e-n=F&2rJW<KIv#teJt{D(nIV6ni>FvD!>Hh-rL2;VKN<}yu_+?0&M-EuA0DMA<Sq-X+%3tb=cR3_BPQdf"
    "DXR6G$SYN)6eB(+*&;(BpsRW)nJXDCU#M^%{-znOXRThUwj_d}94mgULngDVC!}g6JE)Vb6e}DkD5_{EFsq5EpRMRAWSog8_^CLiAS-vQE186*cB+UW_avE;"
    "z@ek1|0$HN5}&^%X0J4^HL#MY>M#tM)2vc42rhdmZ=&V4@T6*~*))bMkg@@)Os6lW%_)kha<UAqMl;VcJ2rKq%&Y4!8mUkzaHtWjGOmxS;Hhvie5l;0jI58G"
    "wWM3F!!1UwtSGsxo4CEPSC%ZU`lVa7Mz!;=7p+Akmah)3Vld&Yz^|*Zk*-ClTeW|!E2Ob0+OO!WDk%r79k1K1oe^uU7cJE=@2&i=`l@KG?W}{a5~&-owXo{5"
    "xiZtIf~o{FO|2`d`=(kkv>?i@ZmXoELmGv(K&TBT=cgv9-7YPyf~Iz?!Z1WJc&dyj|ESG08!$Q~zNsg!*R5-;R44=~gsaP|GOOq;B&>QYeWwYkHl@I=tD=yk"
    "_8=RrOQ=4hW~{rf1*!8Zt|%_7)S$N_Od_Kw*{lnxgqemXmMpBS-<UzI0i$TGv#y3GKd98KIiOpaKr06=(v~!<FC+`62ctBh{w!rGqa_P1vZ>>y^Q5&Zo}hlM"
    "yP06He<{NvS2oQsXRZRSZ?iY5hAqmhDyg0_BPBc;V6fFONV7qzUo_sRc&-z$sjdR4$)=$y$STOG87$o~XSn*3oUJ!57ap{!;h-9_!k`kY`mEKb)~w014ya8h"
    "V6XzHoiaeOhBBtG6S8u*hM|J5y|6B?J21y6nW<T*7a@GCd#&ZLR-}!s)U7WjQ>j(1e>C@>{;d-+&n^zB6|DQU9Ibqs8mE}B0WzZ;fUMQ1Cak13UMvS8x-2BL"
    "H?pcING@Z!Y#X1cwkj>DgeFobd!xNB9I0k2G$uqR$f0hanXqxIwXYSZ9kuea@hHU`GOh)!NifMP{3+=eY^*<+39Y3oe3|Af9W8SvC@ggud@E<BZ7GSZIjj#W"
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
    "W2kN!@+zz%U?m!;lPrN0=^(QvwkGDO7A~2n%^ugHX|MOFyQv+iys$4Y%dE+%i6sxPFtAUm6RHL&m91;8!>d)W7^SGLIk8YC;-`(UWvL4(E3h;vjI778$)KFG"
    "t~DjEl`HSIM3{Z96Rx``?yiQWm85(zR;oX=eWzKMsTg>lys_q}!7d7^DynO+9jry5?y$QmShWl;nynwLZ?HtJCa_Ae4zkiUldeCQ$}zzm5u$Oi7bWW}XeUFh"
    "La=nMW3T|QG_FmsNF3Uzh^+9fO|5S#JuYFaMzR;GKe1A;<0qrIyrjddXRMqpgP>Bb(y75QL9Yii*sQOpsI4ffi?Qe`Rj&xJ^{~FFgRIP{dMXApoU*PapCqNL"
    "=%od)lP@o{eydBhWu{Q7#4vm$3NW{)KAZwI!Y*eX<*IYGX|2ko<Suupcd4r=h^>4rFtbCe*0KPxrXI;KOE;;i8?jI{ys)h+0<AHs0VZp#KP*9^xUYdV6(C5e"
    "Ww8e->#^jW`yccq_p-z-NT=%~R;m{^kGGT@Z>H(3Jr(M!K`Cr0!!7ErU#dea6)a9Bn4};d)u9nAx-QEsB&X9X44$2+jU>US_N?Zq45?Zz_bC=3Eh;T74l0tY"
    "ajABsou=EVJu3Do0vwzyxgukT>L_k1T&m(A3M)~hBBdQ49GG&f<g4E$og+OROe=IO3now`BP=ngQz$j5&nVX@9xgMh;jNJ(VJn@cFDS|>IV?6PJ|{7)t19EI"
    "Yb?i}dn+6uuBslT|Ef(Wf~cV;`YJV{B(6}aTd0+-v8hX<K`R|02&$Q;gP@tBX{djyl&GeyyCJBcCM&k4jw!1p0jxo*D<r8Y$)%_&G#>vRn68$n)v7M8=O?16"
    "Q5?7-C^YJ@&#E=FC$1GMBr<BSz^P-fn5@yKvama`ldroj60vZrMKUTYXtk8ABc@56K(FDnQmFH&1Dy3Od@&)Wj;0ARCaL+XYp5%#C9Uu%#wB&Ct}D?pX(_KL"
    "pCx0j1g}u7rKK*ePc^f&BP)X{5+(mLsj;80da#Hn$d$jQiXam!@*oGOA0_T3d@3BN!J?ffP^`JD;U|Btw4&A@w<mC?*C!w#wybTfE-1k#<DhRPU@9>rAE{HQ"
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
    "aIyWCGd4e@?zr2qwX6ZFx2|5S+_nlT2dZN<6143tHYip!cO}1|v@_H&OtjmwV;8ij;HxUPk+#MpDWu^oRk+Nor?4|PHJ`64UZ5znPpOQpsHXX_lBtL?H7f|M"
    "POda6RIJh`1FSG4xV0Iu3aJnveyql%l(XTiW129hWULRV=BWrG7N3|bP_62rJ)xtd6DAof2C7%A-zxAXn5XX>94uWc+#@|FH>@`#r=jnp%ATaHGAxv-i>m`1"
    "Tq_8iE+i=|o28<v*e6G#9->yQ11ayS1S}4w6e$86wyZy+B(7Zqsw7h)lPxc(kgT~R_^D~E52XVoDXhk-u&T<edMv9cJ*p?J9xQ<-JEH5Z1*|-({U(epl%I?!"
    "x)eGrsHd!|N*GtFh^!{9Fey+hyQ15tX(x^-4y-{WYM>J+|0sQ^lBR>J1fUY9T_~8W!LDj5d!_KFsjTuSJu4@m_N!{EQ7o3MPN5Q~PNga-@-0s#$sduS6eu30"
    "yRJ8{GbaS8LA1lH0Hh!%q@|K53ayr?2_(L)5izc>L9ydAp{G9~f~#RMKqnNf(<Nt|L?jC>wJ{8^E3rkiTQylIsxQta>Z(jDhO+uGETX2Ye6GAGeWd@i@hXrd"
    "yse9;UbC>I?Wi{(yP{MsaV15ohOA63o44sLJgQ@-)T1J-A1x;)C@XoYq^?^m=b1ewE~?O}lP9V(qoACmiz(qN6P@KHwydR`gesP-Lo3dxo~qs_6e}sJ1+7)C"
    "dMtUQPAcuEydHg^0j%7qRjp#IJFAtfeW{Bh3ZyKn<Q|D3e<lp54=m!Tsi%LceJjo@)u_KD;-nFr*(dTNIIbit9icC%zN&O7k|`XhFr?zFR4jxi5~|QFzL+&5"
    "Vk#dkkSS=bfGkg-f1W-b+nqeD60K#b=__ics3%<$n<uI)q9>)6-z#k_ZH<7chOLVvYp5TkBC01TZ7lsHxFysi=&f-p>#3=&2c>tdd#v`Y!y$g9EUQo_1*|tL"
    "yscfSWv&CUBeZ)keXv%lj;sBu#HFgR5U&ETbAceLAR(+SBCXb{&atO3i7yPUVXiB%@2#k=oGSjY+^*2Gl`x60tF4u>y{$g0j;!b{r73)>5Te2<l&VCs7_XG3"
    "1t==1#;iu7C8&w3MI^r{$EfI~Q>>OUoF5~tp{|ImL#?1I-lC?cQ>q9mQLUFLbuDx%5~+forKkg?gRQZy<fq50WUPd)q^N?604waOB`1BP$|*x9ODUYJS1jVI"
    "WGs{@swh?&3Zy_Rhblm+dZ}!z_^fFxk{}Nv`m9Tz<E+;#{-1`VJt`%mE++sZ0IIhjHL9f=Uaavb7!p)04=hQoyCPPkm#Ijfl&pa+nx*!qwj{4DD<^rV{UkE3"
    "wWmv<h9_vQ8z>K`E3K!je64>eSS_tA0j_YLF{yv86C$uH7c40*;jEo3*{&z0N32sS6|0!64X&*tz^qLk6RJQYAFTSR1uO@yq9q`$D6Z8dtE`nKG%5fprl)`^"
    "0x5y8*R)5mt*aTij;)@o7N=mO1}7scf~C)}_^*Afovg|zL8|&Gx3+aCe=m6>*rMsDPOcm>R;e$p^{@&geKZKKB&_wd{i>5IP_eHroUBT!e;o$0392k57$mzS"
    "XBo374j;d)pRQA<gs_6NNF++ABCJ%cur#48D5K-8Kq<~A04%#HZ7VA)$EC`kQzXr<Y$qoy5vR^4g(7sShN^)rp{-A>Eh_4$l&TdXhAU4bLaYa@%cgayTcN?G"
    "@Tw!3mn;<|)2&Y`#4I`_C?+c`{3#?X-z$HrCoT-9QLZu_0VOXcS}evUDlQDEO)JtH`lu-)dMtaM?Wg~(?5qDI*Qgk+$|%Q?4kEXx{VKtyup&vW%N>6iw;5il"
    "imidDpr<IQ3aX?jU??H3>>@WIcP)x5ACS(fOs74ocB1mD1FC;5zbTF`AuMVt`7CBFg(mbVmMFHS`X^$g3M}d+YOF9Quc+{?&!+pR=q;$MS*@{|I-^x34yny7"
    "O)DKND4CC|iY8<$tgEIcxhWE?n5xw#AFR!$4XT2tldU2wt1C*PGbppIznh_|xul+_c`N>_@0x)u#;Veo7o@|ht);mj0xX;^4wUCCf+@o-0<P{UUz$p%S}R(p"
    "lbiG@uP1$~K&&Sxt*F~06D}(#k02tc9V#y_@u|)u9;^+l5iqzO8!`o(!>^RFAh`dtzOVSJy(e!o^`qvBU#`!s#is+W`Y^Aj51@&#A1cP23#^7Q%`)b#m=``O"
    "3%LC$=B~dlX`=0+>8GJ7haDoWOQpQCaIHeN!5WyWE3oCFvo4{mzo^-%$h9vgM6r9Wf2^G}MYV^mni>Hh!K}Neqc4812QwM4MzNNmaV)c}*C&7}8>;#?JGWCT"
    "I<SPX5UxqAjxRJdOsndjNvY&0sjqsdov`w!!YT$WbE$Ql10^0ijIC&^IjHQknxK#=JFEk+-lHoe+O5_l+N-A!=dBE)gsd<uvm_TN!ygbTXs%{7fV3W=kgfJB"
    "yeqLR8K=6W@t4f4pA`Hl#u}EXNiAiqv81%8i5vzYaHJclXRJgcjjJ;(J1AkUS1GwHo~`IC@~p%vLMaO?wIK<cuc^MNnksE8Nu+?Sc`JLYAS_!SBpyv9(j;-L"
    "6_}wcYNgdHCMrxU)2mP`t|c)nzA5q+qNsr;@+_RBJ+A++YpkB40kQC~II$<KA1!?*ekiN3$R_Qzp0Z7_W3cL~1Fj*i*0InqB(R>Xoh#?8;HYdbr6pCV6{@1N"
    "p{<~-1St)+{ih3`dy~a6Y^~WL$*j+;N3HuV4<|YsbguX#GO0YSrmIn?2CtbfCapXvy|4qN9;sccQmjg?(5)vRjH6sE@vGn_W1~hb)ht0O;V5IMt0kVQg(<V6"
    "Agj>|mmD^w;VdyKcdS|~B_y$^KdtYqVJq=1EU0!G&MOxx0j}IEjig4Su&aZpxhjLKNt6Vr<t%2XJT6WoS|(wx_oJ4eEG!YKMyZx8EG)pO`Jvz|{i_BnT`4%6"
    "(Jf-Fpeq0><0<edB`FD`KPpBkXsQh)$|ydqp{bWAKc+yeJ*?5IIF&XU_$igHy(fb$)2TSCP$N~SAQ*=nFD`ANVW<Kt{VDGx>n&*~^rcoTpD9l(4z2H^87`+M"
    "-Ky**jiyhmovU`NJFT@XW~)Of7$a+`LoR?VxT-0lASq$32ry2a&8RS~bF7D|ps*d8q$r-O;;JJmk1Iv8>#A$7n5mAdh>@5hK`^V7jjnQ{sj+@A3M#a)db8Xh"
    "P$vhdCMp}WsUC8zT%KYxhOAO711CQ%W+7v<c&I$9JCP3?Zn45D-y|2TH?cJ?kEG<PT&$5e`m+BnG%U=eo2P=ThpFGAjxX1r8mWAp;3pX<zAk+%mn`h9UZTdT"
    "&#Zr~mz;DTQKHtbhAE;V3#U&k`YZD&7OT%Jx~OiZil{ZMaVa>kzaUaA+a?+x|EglE1S{1n7pya>KrQAdU?wyu>?a4Q&!?0maHRbxEvG#rC95$gBrlgKR4u3&"
    "?WMt}d?3=SpCN87sj0^+U#YJtwx?q)LMc3}5~?Sz$0ipoXqo{jw;#Nu(JNsf8Xf^DIxQNhrlq&5fh`!PwkOXl&@G}NBdqc&ub!7J2`hIhsw#LWgC{toaVT*t"
    "t}5B7ZY$89elCtE6|HG4{3tvqzN9#=nT`l3oGr#K_9jHFIih$e;;06ztQ;k&g(UZ@EF;<~P^V8IRx8S)T_7~9grVUlf2{c?Bd9E<rYt}uy(v7ZCo1zF!Yf`V"
    "ldKG=+^qg6?W8@dH6wbg`z$W2Z6sJKP_3aXEGAm1oUO_zeW?H{$|_tcKPU~Ym@C?>lpORXZYSp%W-K_YNvxSIN-AEiIjz4dX)Tc^`>g#Zq^Jd~dL^r;(ke!*"
    "_^WEF2(6<oKN&zIc`VK?Ii4=8AS@Ow{3eI3UM$C~V5iwC44X_T&ZWGb{VA2Kyep5WqAr}AX`&CQI;g`epBrqgz9xq&-YZ)rL9E%RE2LAcEgK^s$E`>x7cA?X"
    "BrZs-D5|xef~V*vte_Jr*d`DxRVl?4MJGWbV=99tfG6^t=N@t`e=I2~A**gI{;UTqpCoLn<fJMss3=*izNaKCHm)HkY$i;q#HE+5R;~CeI4p3aMJB``Kq&;Q"
    "g{Ob5rz$8XU8Ard#RoPmfvXlD?UZD!KqG6Q{;ZuRWGovlyeYk{8!MYE$*e6arLM&&i=WvjE)}7yr!B}Bm<{WziYc2bo~UmpJggZk7Nv@&FDTt8g{Vm)!l#d}"
    "aI9{sSE&dtQj~@xdMQ4v@1))<37N&NeXWe0gD1@@My7$R`J}fk%dDsz)uPuX%`8J9nI+Aw_a??7cB%QO9Vl#{U>$;+IxXQT`>4XLl(;>vj4TMQpRL<3%`H~3"
    "?WjJqW3I)i)-g>l4zIhatflL%fv*@SBCwt&AufEd1hjLnnz6C3PpxCF1fv!$ZLU$Sjjp1wFtDer=A-%@C8}ttB&>d~KcGsiQn>UpV6V!o0IYAY$TfqjE2liK"
    "HyHdVJ}R;(;;Y;#)+mssl&nXqBrJBS(5liY11)JMb)Xro0V#JQHXZLJ-l3@}wJ1}nXeHk)T_Hu2*Qu^6@+fmH8!XJLEUKn0!YU9b=P8ycdn|&XsHtZrIvh8x"
    "1T5$#94N=8ZmU8n@2zi|w;zZpQmzS@v#LlY1R=zxkR^nyD4fcwbFPLic`Yj-zAEY~aHiy_Oe|-t(yiO91u1YS2PSE#bt2}hB`$%e{i?zcl`RD&D4^*qrX&I`"
    "+owh;zO7O&<SG-Px1(UHp{aSS{-tB6qO2OHM<j-y2dy5VC9PyEBct0a|EgH5JFX8a!K&e`-z9&mvZ^4fimJyfw~@7~W~e_bgRRdet}Ia}ZmkumnWWt>)U89T"
    "d@Syykr?Br<(ZrwVXImzMlFmj=OIb0|0tI&SE;)!!>m-Rtt<knpQMc~%_?E4_^8XM!mMYkkt!uBoFBL=h%H<z`Kw1Q3a3G;Yp9$ol9+>|1gP&X&Zzk*yR1Pi"
    "#jEk5=$HthpP-hk<t2P6=qPutI;I1!38?+2n5juCD6GsTWUNr7u_^wpF|0eQfvt@y3#qfIS*XRWt0c}L^`#7=_^h9(aHct~<tMl-6Q@-x@F>x&tt)0H39RfW"
    "AEB8TS1e{Ms3M4~>m22%zbRR+<ryw45+<}Ot1OzP!KdpfRx1fAc_<R4zOKEa${qr#NT^LL0Vj~DcCC3Vr7Wzbsi^Cxm?avbxhPC5jIE2M9i<Z{tt^KvQy~AP"
    "^D8c-Ya!~XuPN{>{1`MQTd3Qrnym}1zO0KWm#tSTWFcs+!<^x)i>)1~gsO!lpeOGs2CPCY$P?ir$SiUwi5Pb*cq6o>)2<sV->Q(R(kw$MUncvh;H&>EMX8Cb"
    "d##fy$SIsBCoX=jWhy}^9V(h4LoKQ$VkPJx9j$LF`K6kzF0P}iIxJ_c8mQhWcb>x{QXm%^2PvB@X(it*ASw)~?xX@H2d&bj-ly9t<*J0Jkt($*3awQaa2#4I"
    "ZLmNnVldmW4X{D6qOn0Msj<?ce5ItQMXG_bh!@c%sIQqdho#RTZx)F*e6gRhT%dxf0WK1>;G`U_*sXG{wlK@AAu((<-Kx8$3$11nQK(j~6e?w~bgZwe=_nGc"
    "X{vB5vaFCL6|jP=_p;M9y{?R=Q7xFXf~Xg*Hl{_a6r#$l!kxV-x1mBCTBLL+D59#ao-2#15w3YFD5ylIX)PwItsFP32Bp!g<|p+l2cs3Ju&HyaFs{xglBR&9"
    "Vk<Z!t0;gdJ*Vp!%`HZ%_^5uZ+Nysgsjb^6aVb(AyC8ooIIRvS=BG?5&M0K0f+S29PbnH8a;##ll`MOwO0Zz6MlS=gRJFviYp@@&6|~-;uPm~wHmGJXB(|le"
    "v#;W`Tdf|XKr|aLV=R2AL#-E{J+X$b?YGw<qB5o^Ycl|@udOPyGpGD1!6UP;->gusbSkv6iL8gM3a}|E5U}2?4;lH0QZ271Z>ZI)I;<-weXNqNOtFxs6R<$3"
    "QLF|npfI&4wXS+CeWi9S398$zsIP{kEF9{zR;*W_2`QbXax82rJ0uS-m!HX~l`M!X5+=>9Q6Sqa5-516#4Z;Z0jvZnG$kLbR;_cdqb%$s1g0je=c1}8LZ&|{"
    "G%PYKmMhvUKCN3T>=b^irL9yME149iI;|P4RITSEQXqjQq^@nOYN*ku79K33Q!H4mi6^in<tq0djwz6&5v`^y$EjN-DXAPCD5B`B87K;?o~e_p-l<loRw0=f"
    "a4hqyVyp$839Z~Ed7T)nkEy_{psvX%ot|y1Q>}ik_!>5(4JFzwudEFuVl1vIGAt&o{vnbi60az!D=o1smMNT?=PWKFr7iiWiY)`D#v~Rg^P=;nysXkC`YooZ"
    "h%E~r;;2L{Z<VE}bEIacN~K|{4=ght-KONJE}=gyYbPtH9WAG=GAm##5UG`^(W(C_NTvB7m8pH6ld88Ylc+u@O01VCVyvt#s;nC<c9@T@Af_rPN*wR4L@i;f"
    "^QTKHAsRoYr>q_+0xIUH<)vXK9;}+I_pQ{fqbD9IH>QN7Qz<X3`l@8C9<Ix&kEk)DSfhER<|~3MMy4JtC@r}vdL;iM_bk&KZK|!OuB}%e)~b4_;-<x_!mGm="
    "`=N3qB_s+Z|EiRwKcM`tCaoK+5~OLSbf%>urL2dnl%{Vb>!^<_@2oJTr>tYA)~zKd)~hWiQl~SjbE#vjeJuB?Po$?SKCC4vA}H>x1|+<vjiXYk`YZ;lR4R#_"
    "T_-{v_Zcp!>#Rd85GZgRwyYVev#MDk)TwwZVyt1P04402My#o<M4NZ0O|FKiRIQ4wArnw3q$(CJtgTcW`7BDQT&Yf}o*DnF4W-(qO(<R{btVF-=c`sFz${EC"
    "7^!M3yDU1X>8FpV^QNjNN-4^ywJN?VZ72vU-K-8DEu<wWQlJo>+^nOl`zl(dYbrb}0<7OBaVG#PF)Z>W4yc=}ZK_PJ6s<;~`YTc^IwTgPek_kDH>Vz`ksu(c"
    ";3R)7TPpRf+^M@OuO=j_11WW=2&{FkOsX_3qo|Coxh9hv(<;y^zaqn;SFZJ?6{<9)fUQBR2`v>QX`y*4s3eIk7A#|~8?AR4eyHClj4QDvAg!<;d8-_&mZ=x6"
    "M=9l~`YD1b`>PWl#HbFgyr~wcttv(-FDy$fK%sgrAFCIrimKhLFR{?E(z3#-j5PMIsI51p8Le=*e6ZoLO{WquP@h7rgRj7`oP`jrh^hXgz_6Yw^er2zS+P{C"
    "-l;UIjVD8*qpV`1bgoS%!=$*Wcdl@>rYE8`<e@mAnj_aB=&4<>bEVUxkTkw7zN^=+9;Riit)^L~U9MawA1bA%F{hENvnWd}k1V?^yBrFqr72n{c&tS#0;o%z"
    "FRi(%*Q`gMs}lgK|0un#GNK5s{wy${pd{reFsuM9Ck<L8)~RqV%_%$>^CNGj1FeB6V<i+I{;HuW$SBw<6Df8k;jFl#t1RE8N-49Ryex#Qy((a-Mk2{7ZmdkI"
    "+O0sVBP&lW(4|MN<{ccX{vh!y(Iu%U1Sm48x-6Tl7OgZUI-~I=vnmp&J*Uhl-!0iCWF5_+PbQNhNTPtMKP;vz^r=y;xu#4cBN}onVXfe(_N`K`g(@Q@J|sM>"
    "sH$qIc`2%*2`#v!w=3){v@4%1e5@}i<&=FY>#GDU#VDe!%d7Y*eyRto?4)fi!YFzwAtYEWAtY-bEvR0s#V7tJxheG^;icpt1)Q6#k)Zh{L8(xzd?gaCODr0x"
    "K%fgOj4fa-A*~do^rm8{8mR56ZKyFSUo4*_8XUT+W3BL{wkEt5BBFq+fS}|aP%P%Ex~rL@LMCo3wJJ)B5heO8W~5uJNg#hK$15?Dn66W<v#A{^z@=s+(<Xzb"
    "_be)=F(|Deu&f87kr+!Tc`W!W<fVHi4W4_gIGy(=S*ZgoA*?#4SFUcBTdiQMB&ryv=AD!&LMiMay{Nma|DXvj#;FdcTdMS==%}A5pr5^`tf`ExmnSwYYN${w"
    ";;quDKOj>fv?-OU!<pKuL##|D<)w%yD=o1nwW=8_O`>M2k0N!gwW|@VKdoD+G%ofiQmcij395o8=c}A5iXgNgjU=V2keG}aMy_EdNvQ3U1S~@<1uBTBQ!H1l"
    "u&X($xUPsS4=76~S1co}%B15fZYxNjT%o_F1TA12&!Z(Kgf3R7VXbAX-zYVq?xF9fWGQ&3ey55mJg$f=^elNSIw_H>XDV7LORZ-o(IzFFO|4TL&6umK?y5;4"
    "3mllLiYqdzhN{x7ji*hm_o)gh4k$mavng~e6fL1C=B%A6xhwH2!mSXcy&|Kg_pJV=>zKP9$Ss#3jHL%EIIyv-Kqkwt9y8*mm#_`8t1hsu{jH&`XQi01rz?7="
    "?ye0rhqEXir7#|@K(G3zAFa%>#IPQ-p{VSzH?FlP2($vJ6|^=lV<Mlk)T<t@!>=<VFRsqA?y$o$xv#IW+OjjT$|e;q!mvrRIU6=K_@kSwNUR_zYBJxj4zkOy"
    "ovlnQNGO~uEG=%R5-5u+kt(?=1TF`x8mJ_wVku>;lB+?W>ZL2BGOYG0C?Sg}qozQta~+%}ur5j{<tRQWVJz&bPbmGY*s1NN;3dHx7OmK-2`ODF1S;X7qooS2"
    "94bOCT_*}I1Sim^ETLGWY@vZEQY$T~7OUy1MI}-$(;>1SBP>5BVl|4by{vJph%#3w?=)DX|EcJ*NiJKg4WJJ(O0H(AZ7m5e3o^taPN-$AZ4m=8C$hq=QYpW$"
    "^|EKIJ*@StwXf2dupw)&BB}(fEvx*ls+3|eV5pC*C8pc1sW615GcB^Js3j#Yk)>;{ysRg*Q8D3}#3x0qH!AR}-zu!C+N3*|52%bQgPtv^XsINqX`@T4qnt>t"
    "FRZgI_926)1S~kLZJRSG^r$D3Dy?Cuj4T5#E-S^VTrF&=HY)TjFD+xOKdYcDs;$kWl%%kx*(qKr>@CbEyCFa<E}w#|C97H~*()cg%cG(!X(V!{xT>5eFf4p2"
    "Y#+NQVWXTY^CT`D&!xF6(<%L}9;&}5C!;H<IjWYf`KItDS1fs~F`xY<(XE1(&n>x|(k7=Z2&1K{j;j8w5TFPrJgknRgsjA>N1_ugC94r7Aga756{6}YO(vi!"
    "3Z{@KsI5dQjieeWAg;!%crB%$QKGD=XRWoU`=;J4?=6X}-5pjett~F1W+d;X%C6igPOOP3@T@#7)~ocCGp(VnR<32PS19bP=B+6w*($lM?IaK-&ZSzF9HcfO"
    "Wh`*1#h{KUP$FKawIs?TxS4mX(~Zz67OF-q=PG}${U*SndZ`GW*CU~<>noF~fGXE17^SNat*pYROC)Qk9Hsatq%$I>{J7Vs(5WJ=b+sKT+_QeGdacMMg|WA-"
    "XQ_cMj;Y)$v@d)#!?GzWNT34}&a4Ny?6t6_wJ$QO%`A8*!>l1X-L1Z;{w2S&&7%M%MI~Rc7%f1qq7s8FZ5ue1F)fO$4Xt@3b+Qq!(XE}Nd8TEtASGp%-Wu+z"
    "jF4QWfTEYGnyNRbwX9{SP%bT{*{YDN@TF6!Vl1a7bE&Z?p)JcNg`+Vk_N{lVODf}^)TG}lDl4|AmMASGh%G9duquoy@2AfznJuKGlPgA`6Qzx-lcm(D4=mIs"
    "I3&)cpee<xWgG1bs4Si-GNNOqW33}B#GGfNY%JcNaHYZ_2dKEL6{okQD5x?hnkbH~^Q3+h6Q<rE0;nIW-z68TjIE2L<SQev0<LtYhb;IfV5}A|Xek{h))o4!"
    "^C-2cprke}a4fefkFC6?C#KP<sVAnckR0o%D5|0-2php8#-+O~^(NY^Ijdr^f+`HD4lFXOhpoD*nklBM-KgZQJ}mRD<*g#KEwLc5FR<pUJTn)q3n-*9NH$KU"
    "J*yv|nIrP9p)ww@eyhDHP^-EiFt4*M|1o2tM6ahT%QGRX2`-bfhOlX<gsl-UIh|uB4W}ixJ*d2~DXvf~o2mh>WHS%1cdEOr$2FU&0jxl);Hye2{;)-`WUTod"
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
    "1g$780xo^8-7-HYd90P8SE}Qp94!~2#VBYv)U(B`46^LCbt%WJ<1Q?!>MOCNjvxfBC$5AwlOG7I7$u0ambB@nt0hde$*7wrOs=}EdahQjmZGez;vS~5^Q3bX"
    "A*7wFX)YWg{4W=r^|b1(=cS`0$f<=jX0olS!>rmUWh~s6S0n_jnka`UKdvVs%_#(vT&LBfGA3WGC?Q}e(i+#QlB@qJWv1jCIISrxrz$Ee0IXlFb)5gLU#K4)"
    "o2!4P6fFm<-X61}#3#)ry{_Y^LMddVQK@mJWh5ji%Pi54^(iMTAS9EjV<gb1jjQ1$lP)KlJ0zT^q^tg_!zuqE#h_y;@T4QA&?=lQUoKoG$|`xQS1VbfE2xj7"
    "9I7!P%%;C6jVd*+t1FJIVX9EBJgVEN2c^BGI4d`)QL6T*0<2bzA}lK`H=)I>sjY4#%$!9lQ?83DDj_?cwygdt4WpPWQKLMnJEXTGmns9USE~ILYpbj)+==fh"
    "ttaNH*(^M)MI=cp2AS-sJSd~ASg1TL8LL{V`zOvP<DsLU0j;d8w4eekU@Km!t1K}qF)XX6h9b!z6Rnq~jjLWNL8Kn5qbPN)Zzpmkx~69=d8uQkkE%+Y2`)h^"
    "0WF3siYH&IX(i|+mo2g>h9#LJ?<;aE46386-yNK%uB=9@y)Y`WA2XV>IjNDbfiN$ryt1CKZmen;NU|!ge=I(!e6TVo=A(u%6R-xUqnG=v?5a$*aI%uHzo<5_"
    "#WS(6|FRh{2&^@&Sh01pdnwqh)1_m!-mU#HE3qsm7@>r!d$7`~>#r@J<gD4L9V{-cYp>m}0k0&i38oaR`m4dIurR!*lP)E(gsuXtYqf~3JT0-O6{1lnUNUa8"
    "=&-CUy{ZMJ{w~I=Vkl3suplg`KC2-u;-QwXJ+S?@@}U2(gRA_e%by}1qNvg?My;N%+NfYA;3`YDDXk`?a;#9Ru_pqr5+<*xLaM_k;;jv-l$J9wkTX3hg&{R7"
    "D=4q5U8V4@jjDyTdZhlU1twvzXP|_ruP0=%aj!wLhp0v{GAAl1*Q_wKEvwk6)GN6pc&DVYA+V6IV6N~ljJBz%P^t|ym?S~0fv_$rSgWk4E2!<3&!eWKw64Rf"
    "oG9t3aV(Oq`63Z4`!GK(rj-Ass42WMgR1neldhkxM6B^CNhq)?maKLtaE|Jw+ATn%xv4fNGc3m|4<lM6-77n!-7Lzj(j)e)DXdnf#-|l3|0-fBwjK;85UEV4"
    "5-a4TC@AzT>ZJxH)Tbe$Y^<XtO0J(QB_@e1`>0Q*-yHF)WhX=^7%V`Wm#d1bhNR%8@ghQ|C>?H^k02i;w<@)$8!9&^;vpZYqo!`5tB}SnS)qcd-mLK~BrJ9;"
    "LnS9D11xGPM62{D8Y&hnNvI$lB&=K}@U2@VvZ;iu;HW{WiY#a@(k{rXb0l1%<SFKyfG$y>hN-Zlwx8sf94KO{SSSY}2`mY#AEpK-YOR5%!z=wON2&uO9W3Xl"
    "iJHxu*DCxY0<2ssPARx6A0`7Sw5{-_04wY)`JWA=@}zzxVyXloCo82U!W{6ckt%1W8m(-tY^N3{FsC}EZL19#KBbE)*Q>&oXsog*11g-Qa;#t}AgTTw6Q$!R"
    "11u0MJ12Xm0j|NMODMG{M5|6K2&}#=<0`N$X`+c3eXUTYXrMf+3a-?p>n4~g6sTsa<|Rg~LnT%ydn8IK9jU(}TPc042PfhxI;Nqhkf(jDpeqm;A*w|uMI4YV"
    "P^{!E3$3s$3#^JChbi-}?HwyDHzuGgogz`Jtf)C8+p4jtCM{+wwi=M3W2_h~H7UKQxGW?o`mTMdv!Dhd{wVb+cr5-Wtt`2uKc>4SI4Nqbw<QrIlqgpzPc6)="
    "UM;63fTi=N?X1C|XQ+58bRtqM?jkRwR4Ey*Pb6<DMIr$#HmWZx6RivvJ}WLJh$keh+pHj|CMeLURI2kQp{vasV<?574lR$U;VHT;V4U5n4kLb~v!WHLMk|x3"
    "?i*9BODx%)!>%l=BApZ>aUff(|E&3{*D2_#MXn_+z#H7Dyc%|@L95iB=BO~M_$y^9#w>}ZW~v4&W-X{I(yL>p->giktEugrEiRm{GA${qH65#|Cng%M<1BKW"
    "J}RUv%qfQ_Ocr*eVk4$5BP`jZaVg#_`zGHUwWgD$l&CSU@G{!2CM;91x~$Eq4Y59~m@2=Ycpd#Ld#p?*39rYs{H?PjGBV61J+eZp#we|<<0{*;<*}P1@~ddF"
    "9<;fo*scUQ8>{duLn^Vdyr-<FoTIC(L?{|D?xM*n#i(^FKd~+-La@B45w21wP@f&7)Gk3WsyM75z^o#kr7Xs*5U5osPNi@vl_DLc=_?c^{wh->GNmJ|iL6_#"
    "&m~VN+^zhn>X<GawxNV5pDdfHnym?`zo=}ifRWg$7b=D%wJE_YrLD54WfUAN6|2H2|Esi*vZUIo(WwtB;;dV&S*<FruPVH&I4*gpup&yX2(DiyHYpV>=&rD%"
    "XR5=k5~r>w8>!4Dc&HZ}zbAhv5-6ChcqUz@1|vl#rks2yk1P@>3#-$ix0}W!)+U>+r>lIfu_HAk3al2cfUGAZ<)Y*%ov3{$xvJo%V65`2^q`HYYbwU8=BR_6"
    "c$QtMmmvhD4Xw8*+@pypnIz(?XCntF5GEuigP)-+fv2jhF)D+whA-PMz^Fu~a;KlIurZpj;jS#I1uZJ7^r%-VhOTn2gfTs-=_UEA&aIZKKd-qa&ME(_1~058"
    "S+$(7tt=b0b*{FmcdNiGHy65~U@MI;daGM3^CaP_>!@O>d!WuGGB2ARtFk4gLakV>eXtxcJT5Mq<E|s3q_3MQKe1A$<t=V7Mw!8<TBh(NXE8x8wk5W$%q|+O"
    "A+a2+H6hHW2(px}M6(hn7AgEJ*&Qe~t}%6}bs+z;QLM13$}hXPxS7~39-;g$=A-^CwXPvDDJ^d)Fs2c$J}vSq2D5xFnyk32BA~UaoF}}hmLMsl>mrk>79hJP"
    "aHV}DNT<lE#~FaAbE+9EETkMQLMU3U%Nd}m{;Ex@#G0S1lqWK-L#}(GZzBV$(4P*Xkg1U-#He*8bS!5oP%Tp)J*-|X=$L7!m$1$!3nct5q%3KzsVW69=A;ZG"
    "Ca5PWSS}tco~ynvD5G&I8Y^Zdu`j(Scd9`yI4tidnJq7{KPiJWUo7}DW2_`3>?|lEt}xK995tz$XRU3ZG_HdnEHMDLY_Ddi>oE|kEV10NWv{KLWHL@PRI*Mi"
    "9yCw1Gp4>K4<*MiFDkUA-z$=`VJ}Cc)UC8H_$raD{j9qztE*BpGOX*d-LFC@ZX#1L`Xg2>V6DciEU71>I<De58m!*2L$hF{#5K>TV>Mx^VmYQT9XKg6?zOF="
    "BB_`!qbnS)>a0jKKr|4mP%&?^cr0P66}AaCtgJdRjWZsz3M#6#k+I>m^)Lh~qA_nP6Eei4#kGC15-{E!3@Tc&F14++tEm&6&aM0}5U<%aZ7mfk_qQIiH7g9T"
    "{<b6=4k)>(>oFQB1}hY$XDsZg1}^Nb11OuZbSyg}AfC9Uvnw1jbtd?w(5+`Dcpy3`tSMJ4#4m#^%po``5iqqauq7lK2PHKxKAmqd#3R<NqpGZ{;Vjgpajd+X"
    "VJea?l$|Lk4J4=`nyP9l4J`hknkEUYWgfJr^C>s0nk#>=cqJ&hM6g1*9V#U&oU=bNrm`2f8X@1hr8eEF533O__PAF$yrdMa946?h&N#ZISvM`DD>vP%9x;JA"
    "q$vI^B`P4E>nv3)8!iGaQ>-zlQzqIY52y>V!l$68P^_gbps<}SODXp${G=x-@h<qP1u8}wOd&fU`6pE{nyqv=h%3CWY%yjq>@A@uy)m6IfHUzhpg4al*SG4W"
    "cdJ(}Y^s^4Bd+!=us9*F7b?N9XSGMIWTTics5xOUVJ<$XG$NUoxh+o|FRd;vge<Eo2r6T&5~h5uDkoqm_AH1i>Zl5?wI?Jf)F>dP+o|{}D=57s>a2Sw^ru~-"
    "d@9*5)Tj3=D5sGoVyp?TyQK3f-kxVDd#xoZ%_uS~<|Y-ZQKML>K#sR4p|1a|Vk$_f(JUORSS4$zP%HVbt0K@Z1gTTCJ-Bf<2{<Y>=Qn7%5jFz1Fe=5cC=0);"
    "!l%_WXENQjr>fC5sUgfKf3t$SjkS=LGO__U)G(nrIynBZFDYy=_c56^FtHV};;cO^Z>Fd&ax!GKdAJ6!2Bw-a!KtaWfvkP2i8KkC0X42Is4$qIBsJL?BRO8E"
    "QZTzN^D6VMiKrtlhpQ(sZ6$xPl`0e{38(|9Y^h--ZY*#uNhlC1m!w{&`znvA`6nhUYA)lcb}OeLULstrH?7btN~-9ld9213F(|XHqOLhB?Ix};GcDFBFe6Z="
    "z?=aq0wrS@5vEQneJPwFJ`&>`-5JOp#i&NB6D}GiktYSY3a9Hi*ftNLqd1MK$-L||Vl<MsT`JwMMX^GzB&WkRB{N+#*sKpU6|uA*GcfTrwK5u@11P4nI<KWN"
    "elTArAgNxW!KmLXWU7&;9jQOACZ#+lT`fo~C@pXtXeZ65RVbz|6eNGEc%7b{r>MxQQ=|{5F(z=We~Pavl_$rjk|yn@cO4a}>nuwrqpY&5{ifd_$g5<nji_#+"
    "vM4PmjjRJKDXMHNCn~8Oq%2k+<|mJ)LnolCk1zl#94Xo_|D|NDK{0kNi7pl|$2NkR3N}qK&MRRr53Zl6;1!i7<1CS~?WXW76geFh)VNtN-LlIi$(W5b8L>Yu"
    "+%b7Dcd6Pn^q>DULnscnkf;H)e5fic5GI*1ak#~+T&zJaHmX&)xvng&YP0&WO}h%PVzKL?Au0i%53%#KCanuC_N-$nAfTTsqActxk*$?7lpOymfv6lT@GHe4"
    "3M>h(gQyUs$t8Rx)+FX7AF%-})GUIek1N42RG#Lq?XoGUekxF<&nyk3MlR>2rY>xzB_vL;D40Mh@~e`n$ft#}qcE_otSw2ZG$dcF0~<6TO`rCq;;9}U#jJL$"
    "a4N=|4y<%0aHOa#u&9wCH>GkUH!UF|JS$HnHLW|QNE{@rDk{&c?;#c?@FM9cq^Vr0YAZLW1FSl$7OQR`f2^)3KrGm$%`BcPVWj6MT_tNQrl{5_fTz?gAfB`="
    "Ev!MRHW@~jjU*o|@h>hZlObcLSrG9lYO0N?7$P>V(kWplpCbP(VJK6xwk|NP_OX{Kx*lAtG$_s=0j~WZwW50$#4Y<O9V{U<k)fxoC##gGpRHRgMJ>#%Ii}LD"
    "#h@`cjjRf<jIVbvgCw-Ex-1VOsW48jl{Nq{I<q#a$ECWjP9=t{{U%T^EH%<3Kq^+XM!4ar=B#=#88oXf$g5MWE~?ZwWiM4UR<g~k=d<=8^)Rrj46P%u472i~"
    "NvzZ<gD+UESR-MaC$XxmrYyv;F|B)>i!R%>CpDcZeK6lJFDxCfh_3P~l_{DnxgyXk>7e?mnIZ-#si;e$jjKhl)*~b`AtU1?<f03#MX+xuwk;;DkE{qRHl=Q_"
    "MkhTjP$*Bc5FrII4lw95DKvN`PB8zhN-QNYrLrEZ;hvB*d9Z>nP^gJ91FT~wEHC!2H!%FAGP4FV>!h6%g{wcS>nrgt{xyd#kTriRgry-g+%TXmuPtn<UMt!p"
    "Q72z9>aWN&+n_c!H!Q*+5U~e1xH1c^L9>-A@H5D!*|y@gxFJ`pT&$Y8Z>$Qj>oQQX!ZoWkkF?RYS~R696rW18;j&LGcA^9%lb-mm`Zsbot|-T>5IXg?Pd6UA"
    "=B}NrpAvwcJD_qWl_)eEX)IqPO00z+Dl5Y&8=-Tn;3|KjF|6V%POCqlm?V2BL#&~yM<{VDNvutv#wm}er7W*4(kqB9TrexIeJiabeJJ;^^D&LA%BbThJgx7j"
    "1E-&=cQXDo4<ZPmn+?{YDzH<q-7CT=oU!R8W-n<lIH+u_0jox;u(bazBrILFgRW0AlrIP@qqg8KP`4ALkfA!RzOnMP;i#do>o)+aayi$s7$`+0SS_%%Br_r{"
    "PqlR_+bxeO7O5mE+pI7zGavvSVx<AD6s$fY@u$To2c7sPm8`6reWSB2_pA6T8!CP+s;ILkttbi`+83@QimL7`-={UD8>q!2DXga~2&OG46s3Kx_aq!Cmn8ov"
    "DXk~3m8J@sOso<o4K1uGcqfje<*cu%kglXGR4hoX3ah~_Y^igr<QAc<o+zf9-78cmi77%YcP)i2sVzUO@+n&xxG>HnF(A(pT{20k?5xizG$~lFC#jpOq%9ey"
    "`llDNhM*iYo~A1%=e9Sspta7ifwZYD46fU;cC*!|=&iP`wHwE?IInrGB(x~8Y$4YsGPMXMa5N3H2Q?J3Xe5cJWGV`*hpB!eI3UO`V<e-bPpOV9GArY(o2I5I"
    "-ljS-nW1E=h9d8+rX`oE0xHca%B<b2hN~ngc_f1{L#nE$rYET@OeG+!(xCjRnk@~cRjThOJuGUaR;H7tBCXn{e5jQtUZ=AwQlGjjSs^Db11o<mG%39*37#9P"
    "At*7R9Vm*X`zY5aR40ljr!1Hgy)BlabSf~d9jw->A1i$<L9KeLdM#F{*`hrhe=H2Ex+>hAtt_CaOD(vfil79o!zItI#IZZF9jq=hy)*hQk~e^}doYeP53n(%"
    "*saen6sNba5v=zr9x??hLN9(R3^W3zFtr6V&!w0gp`u$WI-U!v3@9=o*scU6?<uLK7OrJ5_AF#6KBf#LORE_x=A`m0xvMg%{UG_QNT_5c1+ae-_@&*gU?WH="
    "KC0fZydn3v$Eb|46tWGh+A*3n<+Q*V$27>cWH-SmF0SpjzO73+{Ur4+vNS{}PBuj|lR2s^Vl^EtQ8KAJC$KsVajQbA4Wap{t{+UQZ!S})Ei2D06)SkGb0yuZ"
    "Z5@#&b|QhW{w#5-K&=EFuB1mRR+K8C{jBAX&Z?iSUnZC)M6D_(A}%#7p{Ye2RV>6Q=OGs#S|y<`iwLNwj;fj~4kZq$oT}`p8zQDEQZAPyJEF#`QY8_rB&hqS"
    "YbOY-)~p|r94PKA`mSXo-7!HfODt!oFRpj5jF}~<m#v~Go3WN7jIOsR>l;}nnkOwR)ug<ud#yI8L>{rMATSlE<*C#tF{xQA!>ReHE0?4eWhZeZ$S9j2Gpwbc"
    "7pcapfu+_j|E<6)O`h2+AFhKbs~b3_F&&#H<fj|1tgITW8YsH3A}9^9xht!ttgeqR@TrJ1PPG2A6|m1KC935qm9Qc;x2-T9G_AugzB73$5idt5E45*xdMyMl"
    "K&?8jLa24ITr<I}1~ket^Df;mt1XbT0<S8pWUI_5TPm=z)3ltbh9j;nj4<+?POT*~Tq@ftNGms>Qz?Qg5i+bVrLE_pBsUE&qBJtE!!Qvw87lm*lrFxb;jIrM"
    "rmdHx*(}^F8?7%d+$KLO4K8ge;UXU>k*=kjfi5ekhcRuc5w6Li;u%CN=Bk+`=&EckJ(3Hn5-H3m(W=!U3@w!!q^wRSj;67#K&F?e0V?Sw|ET9EhN17Kai=pV"
    "*sOTB3Yf(=L@;bFQ#5omg1X+NEHnVOQmy^9=QK~IK(2c<3^f`mPORQF>@WJPgESX3+b;mCcrn|wQniFNn>5z4+NfPI9x%YNezk_M(z6h)HLwyiDY%oBq%5ee"
    "Hm#<qNHMc5WvMi*;4e6@pS8j@p|bR->NJ%#w5@Nh?6G|&dLlO>)-B;IC9HQWL9O|s-7zd5<}6e(C#qGgORa3JyDkMFo~cx-I4pjo-7G0CXRLuM_^QGvMx;ij"
    "9WceK#VgI84z6XYA1uhK-Kf7LuPenbeWdrI`zbRl*{dipZzFdr)~TE;T`k!u*sJoYFRLY%C#6;@l&Wc|GaSqnwx~I)_bRNX4k;)tbe;981t<?C0wQA^3#vY#"
    "C83k1Yq8oS1f}$vvMk~z(4b<Dp(-CHNgN3v{v7NmX{C|0b|SwTqqtwKh_m0Z`n3$S9H^47b+o&*BQ9vGF{+ZSfHv~9->=!Ncd>e_9Ix@W+OyoQ<}j48X0c;0"
    "gE&yBFsqxnEj)g)6R>AEVzkz?urr}DhA{y-Y%Xi4Kds5Myr=`HP9+{GxHWOCI<mVtp0r}FCMa#P0yHG53%9H#=bB2L>oLZt8!61Jxipk6^D!zXm8&zY0;(IS"
    "RIS4$2dwlU1+6$JcO>SlXC*xs$t`Or_a{6pQKto^g|8{D&>#1%BrWGA|0bKFjvqUsU8<Rx;VT}jXeG9+z$h6gBPmoTOQ<KOxvCegRjhBHk{a46|0_ePSu43F"
    "Uaz|+CMb}tu#oDhM=AX#maO%t)g!<f{3O{abe>J4iYY!Q9Hb{M#jXA&#I1y=kS5xTE~(!k{HtXjg{iYD4Ji8|0<G;RfUFcPw3?qY9<d&+n6U=0t)dDoWwt`7"
    "N2{$gi!BSbM<9hYTrUT&WGYiHISj?EDYR#<0<AwNJ~AdOY^)=xhO`<qf3O-jLo|=6;jECR@-xjb>ZzkFGbve=QL<pOO`|I_Tdf1E12Jc{KCQ2)wXP7afGjhy"
    "cQcVDv#o5YI4l3H5Uj#3-mT!QcCRER*sv0?o3%=*d#K*7M7c(;jVo}hXR~~*axfjR3Z#~;88Hqq9=GT;ZL|%zs;XHqMYh~C@VX*6C%yW!>AGe*cC&dgx3rwA"
    "JgZGN@w|AsZ6fx!GphZipSTyfZoJ1PNxW*i2{%kP@4P{;z@)__Ffekfm@j&cM=&%qJhLydWUXN_+%A@>>LC3#_%60Ga;6wI(lAu539T)&s51>ITCCBoyDQ)*"
    "`Kv%BAgW}v@hf&5HZwS?d@W?IA}{qXxw4U{+cj0Ex*$6<ezGzkWUGd-IH_f=^0P>(8!I58oUR-&&!q&be=kEYHLb0xfiQQhg0d{Ei#01W2`zXu2``wYp)iE1"
    "Y^A!d{xnOj*PM~L050yVlNeR74>54AcrKJN_a-(lx3mzj5+r4?l&*X-9kXaPe6T_@p|>2aA~tp~^(>aEBA+KTG`B^#RjBMZuQV*D3K<om!L#6{$Sg)EMW**K"
    "jWb5538<8@b1iEv%Q7sncPJFBv9G%$8?RX<i7WD`@~jClBDXh~Dyii$yR<H!Jt5Shr6(Myzp551WUzTFT%EZv%&1l`5HTktAhu;NJv8333#4bINwdx=yD&AW"
    "kfr)Gjxu4jA|*>Se={>C+^yF#CN&_fHa4y=O((fBt}VtaJ18fwJ+S31iLRopUoQeM8LCjMQl(WeIW}{xUaF+CWUbLGC7wdH)wQ%IPA+<`Ej2%_!mPWo&Y}~r"
    "n6TBf8l%)QX{GD00Ht6k9k#+Rz_EKTjIvd+{xCYLm#HT+qqqd2JFTd-k}i^{tt%QR_bhNIH8FWD(68?@cbeHVn5v?%NFg?<PO=#+U@$x^t}XJWbuT@wWTWgZ"
    "c&u?C|1@v0Ij4uJ(yG~_o2l-u;xmn^Loy~UlC85dk*gKCT&)2zTen&;sJ&@54!Nzh6uUS%KD5}VbT}?1F(gs6oVe<^bR^-mrJ#;1<1C)Gsw0mhfVy?N6*;Xp"
    "!mtFV@G00W^e8Vh7O+7m5wR^bj<B_+HLFB1i=-|s&#h3m(z5?EN~{qnKsC%LDY}9($u#GwiLbJ-JuaawW~dh<j~x@UgDlxFG%!*wK`6l|8nFc}!>>HB;jye5"
    "=N-bL{kCSXrzLwUZXi%AxTtF~;j|tkr?SSZZK-OnR4pkcld5p8d@%{K{4%<&X)QCXZLAQfGp!D&n6Wh~j3aWi?x+JWQ6}oNb*&Vutg)1@5-m=yA+<!Ya<Bg$"
    "y{>&GT&s8;Rj}Zy>8QN0O)WXAPOKcL*f0U8H89j5$fTvQD7xb+LKn5EV6lCts4B*$&KxqVDl*VAP_Uq)7q1?%`>YYQgt4zSSt;N#BQ6BCqOBD)V60*_b}1gD"
    "uA2!Wrn;uMwyfMVf1)(3B{fl?T(XfCB%)-j95VPQc_Gp+eJEuy1v1F9kSgjfy`=Rp6R0~VyQ`L{zO4SOlBw4us;?5QEhmt#z8y!JT(TT9{3bdkv@Y{90wue!"
    ">#2J)#4Yx&MlTGp05#FH&L}A_upcZmx~{&oH!0buMyScL1T?)d11lgT_^k!4nzOkc9xikkSF*JwH>+c`(Xv0Zr=}1o)2+P~ysc6-AF<!KqoHRuGcOY@v9k1_"
    "Ypi{xEioc6?kVTCII?@JptXgh7B+0IMJzn4xiJAEma6bE{;68BTd4ywNh$>>j4;6<@T$+H3$FmJa4-NRCa>Bu7#@tWC#qgCtg=I|12Ewxupodb7cQ+XpRm**"
    "U94>>SEV7epC=q7Qm{Cw@~wZSm?#9T-L4%hNjLPZSSG_LX)v)d?XFECcr5Lz2r^Qv{wWx$2rf!6Q?hlnzA@S}u`8G}5v&d^AT>;_R5U8FHmxf((kn8q`>YQt"
    "c&8pUDLMNwJEU_oN440j(zb)Jaw!Cu8Lf3D_^Mm8VYIU+#T=C>uCu2sN44`cP_>q@D<ESmgD;sk-L<l-+pXcIxwlog{U~BHBrZ%SUA0oN;yGfhXfXJwYb?XC"
    "$FcCT#GRp^WvSLOTd|fk9<+$6{;yK4ysfM;9j&n+ODA_Kcesiott4eF=rt&(yt0iY1uFrr11-KTCo*&~-!*hFnkU{gWHH^Z{w+MHD<jLRAu#c$46gyPiY~OR"
    "U#kVLSG9m8*rNWqhNjf5wkSw3`LK7Zz$+0gcB4(QQ!#k7prq(BYpZ52MmFoOK&WQ8mbKV3=CdxP;w;pwFeMf^p|*D}ccD)h$h1}=GpL8ToHI_SUb!{4MK^;p"
    "LAXjJ2&xn<CNx*87q8d0SfqX{+_haR53)S27%eF*-6>qO$GW8~_N3Rfd#@8EhPU%C6t_Ag+A*s!L@-t;JGHDSnW<(i0x?jrK_}!YYA{x-?yry(!LG?Fl`G+_"
    "b*7WF__n$;h#+wf0kFd$t~Ti{T`%Dp;-q#g{In}9uB>6Ifhy80<0@4pzASSuXsT$l$s}nmnlo6hY%hPR$}66=g)r?dt){8D6|(sppt7y3TCAO@`LBnb$teA@"
    "F1M|ya3h*D8?b7#0W>=?kTr-ncrd@R=rz?W`MDx3DWo(pv9gY?6R8ig@iIs(qp?CTAu=E&4lrdjxUSf^-m}fOo+*;72B9#nbhQPrfGRb&Pb~ql;j;ZIE3Qnh"
    "%cv5vSh#2~l&uJ}Q?PBSelOTF0WBV?XD$t+DzXEv?z2fKNvrNN8ZlC<5V=q<n6YfDnJikkw;Zu8g|b>MJt;9U>@sC8U6*F5e<hi!3ogN?s<0xh^)wnDi7zoU"
    "jxq<b`=e2vpfs#7ptMslvbo+J>$6R%-z-iw<2AUegC!m%(X*U1(5#QCC^jji^*PKl2D6YW=qvKAtunnao-{|O%B@DVZZw>#{SisG-76ZlrZLy7gfs}ZiL`L0"
    "3$UT2?6u~xh_1}JDYw8PkF)A5t+8^X%P`9{5U^3Ua2j?uoF^K!qNfHkTeYgBz$gi@?XC5(8>ss;WHmdh_A1UTQ#Ls?iKl)y8M8#HkGO2C{5OZJHZdBmc{7Zw"
    "ceJIp9;HmJce8h|@wIL@Vz53m4!Y7VsJFf>h`4X9yeTO*5-?ylRjpww-zV0q+b=k@+bG$qWihz2&#@o0Dl9;@AtaPG5v^*q$t@PNK{O#abukV#7_iZ?lQrd-"
    "w48Og&$EazIILo|z%7L#3a(K!jxU8QV61I3@~UmNSguT_$f|m_PBx-2L$LX@kuJQp#<5N_s3sPy3n%NTeXF;$-Yd_tJ*a82{VH*fQ?o}l$~VlbY_s*Vhp|Pi"
    "LN4$mdaMMm`Yf|DPB9F)dbAF^TdeoEQK|m0;w-BtZlwgY*DpJ<7c8+Wn6W1ugRdGfptLQlI<OG2EwWKFxh?FqJF0LrIjd4M2ezOrfw%UwKC!4apSD9b6gHiu"
    "qNkvwKCcunNv=CFlP~|Q8mZp1yt1#Q@u!}$3pm=X@whRt=Oef&<uMp7z%om+@-3({X)WX^95sBWJgvg1O)5sQa<t*9wJJBQtF&sWZZL`}ptMh{tRKKL);4=3"
    "IkcW2s;+7_R<Lm-TPzbX2eD=?O0<?TMz!lJe6h2soUZgN(Xu<WZ7aU9L@~Cj2RPuZc9pXvh^-~8oUH9HxUyKWS|<CrLbE@y#I#K;`!{?tIkCvBAFeaAI<d>3"
    "0jrxTgs|^3G%V{WU@(8JM6-*w@-p)(y{`2v(J&^uZmrU;6{v701uzOJnw%acCNY&PD=EabEw37~d$E$L4JOmAPPt8^Vi=pKIkq6Jyg1n}LA1jw`>o%vX0Mm6"
    "l`dSiiKHyLY`1+g!LaAFNHF@jJFfmLI<NjSMyv;{qMS9fQMEa=sUxAY1Tg<8z_4*JiLrs5L@FRNSu_T>5VdDGx}+txI<Gsl>n<NPT{zt;3N0A8!>PZq&b5Xr"
    ">nU0`SgsJNpCth-GrCeFj<M3OR<=*AW~eeTyt$wtvaZ56x2-+6GqB+>)iV<+pE9el&@aWTVK8Gf!L}!>HKDRCVYE^<w5c$vtu7<1B(UeSRxbsr9kBN!)vT(s"
    "z%nVY;hd{7y0eopmo0!aDYc{<hpM?TEweW;qPX~~Oq>HN$Sbe3B#_mwQ6m;BIl5@G8L=s<y0#9e5i<2I3au8g0Ig`S;uy2B+c8YAWuuBH%Q1*F%`ybGjvl+N"
    "pP{lStg(49O0CVIiM78am?jRc$F#;Q+b|z7Xs`3M!?MY-Zl<=dvoe<`B(9mMh^@h_6|W{TXtK7k5v~WJtEkqf`m6vgoUBK!{4N)aHMe~*n59;&&m@f~vn*7z"
    "ZZr_B6{dwOeYKV`nzY3#iLbq=GprD%xG^d<Rx_F)8Z0U=bh1k+;3Yn_YB5l)=(1BOoHSl2G_*Xjk~4^_8MOAU#V9E^52%bC*fWqW0H#7UxGQ+D?y)j4*tq;G"
    "d#v%ZQZ+gye<f`(R;wedd^9wvbu?|QJ+SVquq@xSNVowtMy!0VxG^uSL@^YiD>7!dO)&?wwJZZPVzXQ+gQa;i%dzRNjV3CzM7km(cecAGkF^J`93?$2T(N2|"
    "nk0j<bFHtnbukaHsxV--Uo(Wc8ZpYVIW_UIhNyw5v#ba*9j<1wf~~K!V5#P=X0d5Ba<i8xg)T2LX*d%YdaOOCn5?6#UZ_;ExG<fu{xX8MdN5$25;Q-y(x_#q"
    "U91B$VK;NQi=7ayZ?=&oKeo=WOSmYmqb%Vt4zw94@F#ONy{Qtpj<cvUekNrxf3J9~aJ224oU^pK`m<B4bgOGK+_6}xo~l#10<j^jiMal-6}0LqtuI=zf2i9m"
    "jWXCJ#;oAF{W#U1sI)#bSS~%Y%(ecpbE<JM2`#Uzq^WVTMJq-&lBV0XwlQfaM>_j1(5Nn~x-i<X+$_Jbekw_x5TyjDL9wqc7C1RJt1yT(DzphVCAL;Hvo({f"
    "J+I3#+qF40G^3C<ST8%STq5eTYBFT5%($1c<fp^5NV+t*w5>!n9<Ty1fw-kGM7CtG^sz*?MWCEAJ-JV<QmI=lAE+cRE-3UK3^TK+5V-a!Qm9`iCaxW>hchj>"
    "@2a~hMX8Fl!n3!f<}r7$<}<)E#w`%6!!biIDkpp@*CB4G!?NJB*B=A1S-1VA1U0EJFSh|Gd@e*TE3)sj&$G_5YoH)F!=kP+Tri$6y1BG39k0?gW3Qew1Gjpv"
    "*CvNGpe<Xk*r=Z|UM=IQW4F#R@3luG$Eksu6E=4-3!^2lrl={jEVpMc{xEc^OfDic+N38njjpvW8#J1%Uaf1U`>`;tKc`|Oe6;DU_%%4SsWRuR@UU*H<+HQ5"
    "mAW&n?5SHQOE@ky?5$ceA+lgGCAl`I9<cH?m@^osNhxnQSS<ZB{GKv6P%ewA{WktJ8Yh)1XRWTbFR=176E;>hM66jW8L{0ZOfLzvsx1$-Z7@MEey$O?uCN%a"
    "=ce+h>#?k`g{Y6Xc(joqP`CRej;#f)EicJ1QZidB>>*dN*`mcYlcle(Be72}u(_A3a<uXtXtKPm#kd9}pQ?K?h_REe(WtbW!Yl!*&bIz6l(aLMb+8>RFRTkN"
    "t1?rp<gD>6+$|Tc`6OAnC#p0q9Up5kB((v!)iGPHC@I*q#H|Q4kfbXpVkem{z_Q_{@G$GEp(@ZPM=Kh(MljPgcB|mFkFv@!ZZz;Xs3-_DN3laTT_%<_JE+*G"
    "m?BO#&9S5>L9G`kBryK0uQE5ajxbUrG_9boGN*Gh9JeYfKP=|5xT78`d$h4HC9U+V5wJltbu)!3J}(w3av&_M6}7l9ovS6X;jwHba4?9bDK`e4j4jKnqN~`q"
    "&ZFfs86;x1)3f_E?<$luH?zktF|JCtz^op!<+9$cyeSMVvoSWbHLSKc$}CJQ)3{QxDzW>l<u7R|2rB2VfHQk6)|!DV->!qPtSBa#<S;X)B`rue!>vcLd@)<3"
    "v8_h6ZL>zOAE(r{ge+l}(=b7<>$9&UKPhl8pS6m)EUav>aGzhSD6&wY*DmX{zAd@8r73eSFd2TR*(Y<T;Ht=--lqStzO7ZZp0xueVXwBbY%hwM$u3bWD<@vH"
    "aI`@&7%3Jeys&q$zO`wk3K+7j05Oj>*s(mS5UhACRvsI%p*TV`q9p9G)2vt}Gq`TF{V;qeGd7nmB`)qRf3$)&T&+E`!>lANW-)iQmNbtr*fP&CDKvJq4YrUV"
    "ODi2O2C?ucI;w#cJF~&8!>hEkb})9RX0xv>z$!Ma`5^BlNUmWv!KziMdawv7BC=++#~$Z0XS4CKP^SbepsF7y+^|?T5hilG60tF+)2|CK@iY`D>oQ)dhcIcO"
    "vMY+Ue<z412ebMqu_)29I;>!}iX#QJ+NlaJKrp+kzAWFic`h!r%bxkQT(poSC@pNMcer(=a;R>r0JWO6>!-D|E2M=rh%+-O7c|2n^|dvq;-x1z3^+BZBBfL)"
    "l_u4=s<g)}qOFWDJu|JKY_j7n46B^28?Ij_$+OrmDziVUsI8~9TdB?}6fnQDydzS)fhy*-05(jrDlg&`Fs$qiYb^G+5UX!9V!5}e|Eyu5^0@t>46WNS-nCpD"
    "2r<DB0<HG74=Ho5g)H<jH>O6X`K}|Zm8&-`2(U%3IVWkcWh%xoWU5!Pqbw(+H?a67G_)n8k+JSDAFA@NS}g1-riv3TJTyPF^D>3Bo-Ab~V645pZ8DfO+_wm!"
    "i!Z6T2e&=39WJgkQn!?=fvF#>%`vqpsx?h5=(II7$+jA@)T@9JXE5L}_OO99^s6qcK&-v2q_kluF|o0zmZ+5^leizRRH+)Bb~1h@nyz^@%CVZP{;at!y(%p<"
    "Avg!TY^bR^e7$}<W58%WV!yaCsJ;O~g150f#<-NMo2isMA+d@z|EIjHO*&<wmB6gIL@}lu6T!{C3NckXr9tLBEhCVwr6_^9-8$#74LMM>kvDF<4>i{|>p6s("
    "X{E9+Yq-d|jH&&$_^u==4mf+Yyti{IUN;dqg|M$Sg`|15-K^m_Sv5+qbGtM$Uo&7fH7n3C3^6UUJFqXL=>`Qf$2hIMBdq+g7B#c33N6t!@iP~#*f@VQs;|K}"
    "_cgXWma9uFinV~UCN}0Zx-@hyJF9K7IwTZ3b20L!1RX9bE4X;Li6y1D2(XW&)h#c(ZMF|1vMuB*Mz!NKAhT*Ye32Qxced3mr8I`P<2gCB3NPX|nKiw#zBrbx"
    "5u|9gY`GY`!JD49WV`LH&Ny<f{k)SSx(z`#3%akk=p_U&M4~&S^ROATL^x=zR5XXM1~34&d9?JlYdN_jOr)N-!Zho+OsCy0aI*=ieXtd@?zU{KQJ)qh-nA~a"
    "*)_8@_^fBJlQ4v`Qa4O5Wir#EKQJ@0c{0{FHZHj&v85xtUN4U=Hz-E2aWOU(TeWX2X|l(rUbL<+`<rOBxt5l&fF=^Ocq;X=ZZ5?$*{Lz9ow2njwjhNqNwD&*"
    "v8%PS0xG>R?Vy{pG9(+W7P0d#{;-;@W3uxe__0u~hc2NtX)#GSmNZtfUNn@nJT?KhDlzG{Lp1cXZ8rBP6fnxRoj57DQXqV|jkV#f7&fgms=2N#7c!bHfwe=l"
    "^tIr{";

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

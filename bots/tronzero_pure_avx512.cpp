// Auto-generated standalone TronNet Neural Network Bot (pure, max_sims=320)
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
                tron::step(s, moves);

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
    "^E_X*#juGm-l`cmWH}<fZ?*5d>@tWpkG0^pMY)+cYQDRyTseR|`ZV`3Y_%XcG%4#mFgE5o&NfE0HL4*s7(Jh;-n;gtzPLoFR<<Q561391ZMY-7;k{nKDYpYO"
    "wWo<O^0#9*d$yIid97JC_AG=wyRp)}R+Z^92d?is(6P0gEjY-s1~p7Hqc**%SiSW)Cah*MOTDo?Z?kH+2qG&ufiE^U9k<)R4K`c2w7pk8CbPFZ=PfrhNV&^6"
    "zBBbd3cLHUZ@p10U$-tf0ysdl1-Zbxb-jE(gff-3eXK+^xVp|YLA7_e>n_>42e@xNL$X1=?3q3^YBZWVcQH^qQX34jmpM$fCb+Dwx;~yd<+EA4LO?b^TD+L8"
    "nz2|n^hTdQ1wT>0O1Rs)dZ(T|tgGp&4XjHwbUcSUa5(re#JDf4VYLdlNI9mz9lY<jeKb}hC9z(k(XNp_#JNYf55TCxT)><$mN(+LK{0GSX1tj^RJP{4X*yfF"
    "Dmk#h#hLpdn>PNpmcmy!tTRi%F+CMG*uf#ZT0fdSS-rJBpge{{P`?~7<T^vSHo5*m+d)t|+OsD?Rym_A!awD{^feN=U%M}@ygsnCD!{cqggM4LkG&=^&O4v3"
    "$3RxJ_(EDg(M5*7bh1sh`@u)Nl0oe_Zn%&;H@!|outDLdv^asdy)^!@f<aHn{V{^R7e4Gb&cr{svAst$h`S=VmPijXn?c^bjyv};x3L4XmBB;4aJWG<(y=MD"
    "MZXR}{5ev$!?d6%o<8e2!nWKs`LSle&^&s(&$nB&qd%)X?zw(4XS%Vy@;Q;P1h+Ilq&W+<y0MxzH8?aol0Xcuu(Axem^dZ47&cuzA+c+soVTJqRY8S8TfXuz"
    "o4G-{Hoo<`!NFy{<v8xRD?DMlkFvG1rnZK=^Ez0%__Q!JuC;6tAvRRFc(@NX-M(%(k+6ugcE5H!8omrPW;t#);Jm9fIkuud-?W3c5WPsgO1*3fzO?~6jv|Dx"
    "#W)(daWi_gJiQhwaYUaw3%}$&6}2U~<3Qa&cfc#S-LMg_=RAfq*SJ5t3AlYSm$Kx)WiPY4fw)CD8?)UtP&B!`o;1j)9<GcwQ$dz6WxgG}Gq<xpJUMzk*&J>w"
    "{kONRE<jnY*|;LKv$g5EaH;A&yfP>>t-E+M={0{m`@Y^dODya*XEsNfv%5Y${yl>|JGm7$aXzO!_ce;VDm;R`K)nsX*01(GR<}hla6I3^u)K=5Y&Jl->b7sb"
    "ay4c>inwsWfH@N}4Ya(pTsn=lm%KzQzPQV>JSizRm@M9|GcI$jn!L`eXS?e&v@Bh<VlpMOWg>yA;=JfJLa3!aOtRZRKr{t8-ZVNnqbb0)#<EAbCm3_H7&K9~"
    "lDR*)f3SErF*SHIZ>yRpcsUlJ7c~c|csPkB1-22SVKr(!*tDy`06GvV!nM=0WICd^YrLZ@qPQ2d7A&T|IWCZ{Hz!)FY`lCV3p+kBE-lcfdNWhBATw|>p}fno"
    "*{A|PO0Bm*FE$-I<}(*LsI6YNwzNID$|`)ct~7x)sx&9LLa@&@vNg*z<*7lVZZiY8W3G58D?0nP3%jbQ{Vg9q={yv~bhIixvAXL#Rk)<NszbU!6TFWx06OwM"
    "<h1m;g)jIv7CWgpsw~<)3MD8yim{Hm%)9!u^gnd7wWkF?pe&<6cQhY4K{O3HJS5+>Z?qA)3?eSHc{DjSiZmX%wzf|-lr;`9O)+sUL^3$A+OBCV-!wrqdb`lI"
    "YBhsBDz&u1ML9q#iL{-w<2tIgUA%cNsJI-nek_W<?w@V2lPHR>VZ1gZ#XH|LQVNPLf-@JjAT(37A-%ga-4x3{uPxF*9W<;s8Z{R=5Uhl@BeXZUY7wur7&8{P"
    "p0zBuAh+x`Mm1A2PcY&zv$SQUb2K|L4LnY-P_|(zXEjPaEV)L()j7j7v$V;yR63Hjk-T6prnm;Ogezh=t0?`kvM_HkxV#`KTfBKP-!DD5_%gG#iYe+G*t{XM"
    "sJSk{F*p-F2fa1EqpXIw0=!K=nKjw1?K(0&nY_y=9;n$ql{v_?CN#3SEx6CTKD*E@bGqv}iM%BhxjT-tZMFZgBdvs~!>*06xhev)c%px`_AL)J9k9(bax7%5"
    ">93BaU$bSfoUun7ggEjpg{nE93$lo^Br^am60R8}XRX7t7_iYW=`WHlAF$iAhq!;bbu4AAWvw%<`mr>oIIb?Rjj-1(siI&t6)@qdoUh3;k}`3!`7!?=SgcPp"
    "ysSQ#Sui`S%rRQAR50@@<FF91wlK{%NinuAJ2U*HKP@yeH8h4XBp{kF2sHVx%BcXZh^Xi*0w&HfeK4Lby)n5qMy{AFn=6pGk17wf`L`7_*{BDynX^l)$EZ-X"
    "R-()xp)DdY%NkQM0J7JP)-!e{4YbcRY%3Zzj5HUm4!HZHWv*&9&@YoME;2H&^t9o&124EUDKK)Z{WbEmKP=&}2DLe~#i_V39wK6~Cad2rTCTA+N2A@Z^0#L*"
    "xiB3qVz!X1G_yLfR<(JtSFhwHlD2s^7qW9U!ZPVK9W9@;B{29fsjYY~G9mRf{Hhr-?<&GGJF;9cN~q{9Be!F)%{A>QOeBf2Au%GY95Jh`LoIM6_q71CCN6cd"
    "ZLZZX5i5zV_!7k@jVnMje5~FmQm>FL1~MlevoT?z>ZKQ|AEY55#;jK^I<Ymd`ZDV<@ilfepESE2#WW4E&#bX6A-X{+vnZxCz_Fw(qb#X8k2B3N2qx^VH7}to"
    "8j^{s9WZ(#Z8r(5KQZ{X!>HD^eHnqV<1isGm$Zqs-y$=qh@LvE9<uK$1uRLef-K>%bT10H;whi3nYXwp2{H1lj4_s|zA;d-F`+`QqcVOmwjvla&9r1N;5Ml>"
    "Hnbis_%{cxOfikP`ZO#dIx=&yX0Jjqo-*(=I5jFKYcK=1u&0@|)T}8uGcc01D>QH~Mzwh=hA^Nk0y*<9K&+24hA_-04z5|ZYA_5klc@!(6t#D#M6<^=7dEh{"
    "^*0c>gsB-9=cYz8l`xerxiHwZfUmbKeY3DMWwENNK(0cyq_F&?3AIeBHmtBR9kl#1_Ob*kbQFLwG%J#@HY_wSbty2ef4C2*^{U#Y2RT@>ZLtF?gtPjxUo|l|"
    "5UuAVRJIzh)-huxIG(<*)h}nU|1j;gy&yucMYF0U%&_=4Hm&2abhWoEPb&AK88i7VWVOXJ#4#=};4!Z-=rQ&qDWtwCCNvJSA1Nre%`u^^VJ(X`)-~TFX*hnb"
    "5wN&2I5PD%!m5Zcn6T!tHY}mHE40Nj_%iJ^mbLaV1g}}G4YGPMovAo9YBlGy?X$BlT{RgmurLL)kuY4T9kdd#&@$SyII-C@Dkyt38#MSWV5Fum0WzYorlw1+"
    "!K)CZIxUqf_Nt_?F|;`_X`QXE9xj8jnlZF9TrQKVb~ha*ZlPDK)+DDP<gRbAu&{lwco-<FWUoZH2{e(bow7W+D=M!uE0jyD!7~6fi7%2dkT9*VVlrE#ajc@H"
    ")HZ82^0FE{7$_Yp1*FF<t}xxMXfTX6XSCKkBs7(@fSs7JT`h35TdDvvurdHNB`+x|4z<j*T|1yJwXpd%sI%j(7&u@j1h4rq5jATrwy?RTm9CC8u`@k3%P$SI"
    "zN&$x<F5ax45}})qOAk6tQ_m8d9WxqrZhk$T`qzyr#C+<o-atc39>mgZ?<2lhcYHCG_o7H3@Qk<2Pm2@WUo*!1TAT`qpYl(0yd>7xTqAZQYCXXdAF@C1*!(F"
    "(<tb!&n<^AS*!o7?319W|0ByHWHnu@BPfS8Xt>HX+BF0+QZ5oKF(oRx+B5>RK`%76c(sx-ku@hG12g_D3^t6cNj18(g)<bZOtA*EWUWFj?XShN=dxNh+%F`p"
    "_b|nu%dZ11Uo1kejIdWQTP?D*?64m&W~>M?$Fi9)JhTn8e>0!6&YVIvhNmPoueVw(8Y#K0l`(d*IjNYk<E;KB#hjln0j?Xbd$QrAP^BQIaVxO3`>5wH;;!eO"
    "jkE(P*)4>u&9qoH+pM1^JF#IkPN{q}mZKRlS~8n1K{Z9R*Rm8XH7;AQb1+9R-!y8V1F`Hi!lgwvx-m>H2`<yHlC4IvOfhY+EUrDY?l9~!R<F7-D=*Hq|E_+k"
    "gD~;1)Ugn$Q!K!*f*&9(uQE>@kg>5Sp)yIZyQR0T@1;bXL@^Py5;Ar)DJ$SInX-T`IjS@;WF0RyUNM26A}9qgJT5+{E+UsPW+&{c^{VBrXfG@zOEniW?=d>8"
    "fH&bWgQkYLeX)J8WG?wN0<kHoSGK<>eW%N|Ft)caP_3;lgeiozI3u5`h%xIi5;M*vV=bewa<yEj+$AKD-?s`dXf!;ieYgNKJvF*946akJdaQIaFfB$dg0l}S"
    "oGY~^Z!Y5?v8-AvimR5f0yW{T%&wBF=(GqjUojyvHn#IDN-zjCd9;Y9_##icIV`mor!6KlaVya^!mZq?Kr|{P_brd5LZ})tD=<N%@uvnXXs#ottg9oM;Hi=#"
    "=BP!seX%ULZk+Te%Bi}yi8BK%k}!g=L@bT66RU<SM<~j!0<P<^Eu<1H>9VP_cP+!ABd3us2eK-xpDebgJS2uFAha{I^Q7@JP_#-kJvAbygtD`;o1o#j?l^+C"
    "jxJj?!z(;6R;9J13obh`jHd1>hczU!3N_9$|0f%>sxoo2mMbi*Dkx7c_N~w~EHJ7nZz966EGm+<Q?V8>gfQo$fi9gdf2bHEJ+FhISTC_A#U$&kU$q0JC^Dz5"
    "0=tp9%DJW!zB$Re2Cox3$hMg=tT_?BbvfF-)x5AY2e<>Y5V$Qj@Uqo9jlEd58@TN*OEA{9$GvR7Sh@_n=(AEcbGUjjCbSx}={4xK2{@-5ytN5AZy(p9-Zr{4"
    "Wv&^lPOe$C2)Lf4`>eJwQ?&-N^fJ$~xiz#l-!BNf2epqiShF=YNw5pDRkrx7@UX=_`L(9GBQ<@bT^M1nhq+caYPjXMQ@!6b#VE%+pEn1!*fcda)vEb8Z?#)G"
    "AhQxT$*<fbJh5`I95!mS+_ep+rn0^`NF}!?kT)+ggD;1z3#~)90=Ez@WejIBKeXer=`nY$I61{Ocr>EB(lCfN4=*q$`Lv{>Kes+3v$V54%eH&AJT-x_SFB34"
    "xwhfDO1MKfmAz;*(;*T(j5e#YU^RR#;vSSZtgi1mBCV9L11ajf$1fs2R=J$F(4-Kzy{~vUi>KJGDY|mIb~r~ftg&A^Zal!O(75}*?>K@s4!vrwO}BQk`ZyH4"
    "PqX_rwX5nkN45O7o3?(e3$@%m!>{qR=QQuIQ=u5N_qqPMC%AAnh`kmy+q5w|=`=yK)ivs}4YV3L%(bLCq%)8<Mza7d=By8}GB(Sz7q%Fs#<N>CyBZraPd9Ni"
    "F00zLX07|S-nM8i{I6It0<dzjRx;-&lsFqVgSDu;+%5VwE-mvmF|}d1%(YY?r?tC1#j`B6NHq+wvLe>8khTXpLAYqQ#=TB7D<=>;h%#=pGBs_qW3dD|(J+HL"
    "1+_Ld04|>_@vl}fJT@t{4ms5wW3@7@7$jUbNj5<==&Vz=iL9r$lDD-d4XKqh8n8LDIx_q;&Nz8C7Pz9j|E#6CN;FL*^E&IOB{kwXFQY%a3_EwDX|}DjXt$0z"
    "Gd!m=<UQ9ZpgzgGGc}&PNV(fQsJT3}rn(Tgc`PS8U91+fXC9$6IiYVVT`dE)w<Fjgqn^qzQL1(@O|!Zt+N9d4za?O_pfDLRttgMNJ~jn3rm#V;#HFyZPAhz>"
    "4Jz=jAFzWq)wUY36*jP}5HypqMJb~(<1^@>H885Lzc8vdhp+}PZLd`?^e)k{H@7e?D6%sqr6E)<VYD|ihn{V;)3M?yb+sz7T&@1CCnr8FEh|r{C?;Dl4y8sd"
    "f-mqh8YUC0Js>(QA+t!ZtSav>Rj8UTgS2!oTrx7C87<nhpsmKXZMMTFwXRgI$0&5An=nzilP3+ZStxHXEiG3pA|?Yek}bkB-Lv2=8!;NFQ7=d_<FidCbu028"
    "Zm`9yUp9m?{xBCdU@n?AhpcNgA+xZsnIKsr$t1h8h@pxs+$I4epfR1bv8X|=<}^+*l&~nQQ!v@E+pDdx3@*Je0TBYT+cYn#Lb1p&$1Sg+a-h^97A6Ltq9C3V"
    "BC_VO;GpWWR3Ip{gf;o7H8fhWIWPe&#kLPN^f9)!XEP<SlAJ9q?X)T~W;JiIJ~0io1*~$cB(S}&%CgL|wJjO0t~BDYys4oxU#%CgR5d>|8ZW>y`>}_tv9zAB"
    "F|8#oBDcjZCMXKBO0Xa_S}zu`2(31*a4XxYJ+!T`vN6#y)EHK<#jj^ES+RyKKe8G#6S4v|YA+YEQ>{obeKF6Z10uV$*0E!&Cn+VeASk;j87Nn^Y9^JYk24#v"
    "VJ`_Vm@{Os_AIb5wXyv)7otzA%`BfT(I*zH`kGj+Z!8X~9xuSHvaEzQPqff7#WCa_O|{7`{jO`aa4=7|J+nP9H7p$`*E80*y0QB(g*E>$T`nZF8!oCg9xYF~"
    "HmrKG5-)S0U%I$4yDV%e?KA%}F))oYSFBq&Z?U|H`mR(pfS$A^Ril5kBD9{cN4A_bQ!r341*n%WtEdQ@PBgGD2e@>xYOso^IkH+W{2xQKt+FdEud2_kSFEct"
    "W~k_^s2NxzbR?j#6)6}nbuMSEizs9>UbmyQE3^logtc^~%{D=_&?@6FCb4EF+^Kmew66{_F0%Wh?=hyPsIH}~ST8|1k1^meTCLl$3@U>$a4G6FM6;zd#4U8O"
    "t1!$ka<?n7Hm)43I<l57<eby7w6Q}f_olwDJE*=gxS=+y^`r+dhNV@nP#ADB1S&nPpefHViMHpojIu$T_NCaI@-Jnz9k`>cOs(3mkFndWldPC5;42NV(lb#t"
    "{j(z}c9^L!YB8uHey&}u8?nJ9EHW=I-z`+M)G&~%z_kk=Zm^It`mX`5@26)rZ>$}&k1W10Qm9%iPBK=mxGw=K1t}@79i9yy3^77AG_Vh>Gqj5^lB^@LFt@NS"
    "pRh48tT5^<q%CSRtu#Hm1};^si7Ha0R<YwS7B32~^qVEEudqz8vb0yO;w-Q+JT+phtFVzURx_t9f3r2LDKzUb$t3x-y`y@te5p4!W3YiDYq+T~9IM2&wJ8!a"
    "Ah3Kjw=BdrnlGD^WGvk<Sh4=4|1dSSda%PVXe`F80XsD<ZnCs6cr=G7>o)=@7^>_r2{6pFWhu5f@ivUKVK$jAH!Y?&F*U9^gEjpu_%Xpfx-{3Y)im~?Hl*b="
    "RyON1_bPU_G%&&<RjO__u%@o2Q@FJ*HmhT`0;f$hOtBm`(JU}A8!L$_WH7WW;H|HnBQTb-`mq8oL@(H@d^OoN(XjkH96CHTC#uJ@!Y-*XfGX3lg|34&r7#dO"
    "$+RG(W3?DCA23WSp*2*lNHx+m0H|y=`8Db?L%Eo==q~ZDL^3C{=(0#HwXw&yGOD(;%%+gDN+HLtb0?Inh$pD9<FNy`Ua|qCEH;ca_OBqRS+MsqUNP}9^sVzS"
    "$S!s)Jt_h@H7Ua_d90DLqOuG$4>V1v;3~T`7cgS1IHE?cF{zm{xU#6Ql_vWrbS-2xkFA-U`!hMQ^DEIVUNT3iny4c+pEOXaEi^K<t1s><vNSNU!zMs9!Lx%c"
    "$uG3GIj<YEj;}+o(=i{eda>6u;jvvd3N>%B1h9NGhcQj5jy6;{!YjqDT@y_=!8K4Z!JZN?7$%f3ye@bwRk86nX)~WS8#h)ph$>4k_AszA!ZI5$>8!{xU@BR!"
    "{4J&=KeR8e8MGO<!lDi|p)fHp=BR+O`K=%{o3M4W+%D-l>nwRM1Fqbw#<D-CFfjnKbg?F~H8g%Va4guGDKL^MmoQAZQ!Fheq%!-oYAq+RNVuY`6|Bp!YqVi7"
    "geW(-gRp=s*E5~9A+YNy<)r&4BrnD)Nwy=n?X)MYJ(>$B87uLt60E_X53=&JYq3)$C@@y71(v|C2(YTIW-o%O|0Alhmni%)J})G(y{xLFY@N<8{;m2cuArQx"
    "y{+h~)U=bZG_=PvLnufn%qnLtbu>II_bOGfL#O+$)GUFp<FM7G&LAf#%`hS|O*ZB<hqCxI%dJf_OSUmI#j5i-$~UCB#joWwRJ293{j#yLBC%Gj;Iwb853}<%"
    "*(_u-L?G0(Pqf(}oG(5r?y>|dbTFYbO|=@cEu-qR!!M7q9H|#I5TvJ_9VMQ(OshDo^)Q&K-z?KKZK&?0Jt$_gYcG4V#w=g40JDFvl`+Vz+@f<DuPpL0m@q!B"
    "PBIa+6s)l{kFtI?Ftwhx*RA2Wi6r(ho}tY#(Y2HyT{37dqOHC#;WC=Ecd(x%PA|_eawRV|0keRwr7^{`Y`==RVz}<T3OGo;OS_Xe%eg`^?mGc8!Z{ti%CKH9"
    ">bsh}Vyu6=<hm!T^tZ0L+`ZAjUA0}m9<F}7EIZvbO0;;e(KKzfma!l>39u@zW3D~6SF#ed9j~A)IyILthc8F8wl0OL47T?yJuLDp@vX!rDk?{yU@?m<EU>As"
    "K{9Z)uQJs$_@zp&Avz!{|E^{*FSV(xAGKC4K`>4+9yx%rkuRVyF|Z0Sm$Xu`A+=O91~DM7bRk)+PBweAgtUSvPc*}|zOfZJgs)1l^08L7b+OsB#jkiSD>VW!"
    "3ox9tAug*fnzjEcvn=|yS*oKR>M2pGXE77EO0dYTk1~id4Ks%`-la*Y{W&fyTdsUBxwV<DWVNC#1~6nX4>?}4r!Ok3U9M~}<g?zhnYC3i#W9Akq9aQ&7dB_K"
    "l{j-R4Yw1xfwf{dWxX}Iue2CB>$D@Z`?<I^S2N%(y*KK#;5eJBUAS@~!Z?8+rmto;|1xp0L^V>gX*LhJz%r7xXEWb2p{tau**P67T&&k9IJI7_ueI|opfL6@"
    "961xR&@SyTd9Xz>kF^l9MYS0-w=gEIPn}k@EH=fnRkZrIYc#F3;IJDwK(L6fny_-Vb+M1MRj>9fCpFP9>@P{QDK5sf|Fse<l`TpzWUD+UxhaO8{xEeeM6evM"
    "urjC~4l{c*>#QQJ5jwFezpfZD@U;A_p|yf8b1_~q6*)Ju=Pu~38L!zeinMI5Cbh&eWH3Lhrx;Q&P&Qe$JG7aoc{E0~p0P|gGq7{8#jk+2y|MnZFs~6TJvFs3"
    "xGxg4A1()|Dz@1vdo8@NX05U&A}x)q2{Je>m9IIl5Ug&f)3qZzzCCKOBdx1D!8u$tFhV9ebwK#M=DgvuIJ*u%bhg!{v^<Kt=Qy-98a*MqD7;QOlf68$>AZM6"
    ";;b*P*|BgfK`Iq2kSM$?hpbJoS+avJKe8aOlQW;NS*&5KXSMsVLb1oR-ZoSu_N)IcRH+-ZMy9|aS1a``z#iKyfT^4+#ikUlhaNd9f3&0}fT}4e4m3ufH>&HU"
    "zcPg^N-a|`C@Fxl@3LL0T%B_(<S|*V6e$QQ#jZ3gex*;P6(q#3nW(9*Yc2k>ezAk6TdGR5W-uBq(xQwk)2wkU!KRlfQKk<r!mOn(%qY^Ta3$}p+O1|UA*cu~"
    ")VIGZa4*OpC$dtdM5#QmyRRmo_$6<#;V&wmjHZYw`X^W{*ssy6iZdjzW-OktP&JV(nyt>RF|;i(O0K!9p|mrz5g44V|1qjB?;po4MKMSy;iS(kX*E=%>@0q>"
    "eYE^68a3mni89o+`W&jai7y2-e5^#S9jtt%@T#>c6e2D$GbAmoD<xB`jx@9;4J@`Fi>#rqr7bb6*sg!9ey%*L6|RY*A1Y>~+p%|<9x8^hR}+V<aV3T?A*L;{"
    "=(4#j?<vVIy`Yn`NwBK0CbC+x-!s&(0I|9)qN(OEwk^A`%(TZO6)0sb*|WYT&Z&1TI4*mjx-ZG4f}^gngri_Asw`F@T`=D;cCSjR^PqF9Qn9iub2Q>LKeQ~Z"
    "8?H4l$T1TvdM5EPt2E&<iLQ{ZlPK~rcqsL+t}bRR2rXbRq8zp_4XPQdGPSxaLNSvt60LExuCJS{>$2N2IU_$U@2@&7g{^$C*DG`|4J*>5?khg7aj6cpH7*UX"
    "gST9(?=JbNUaY$@$g0k-5-s_sSfI@lzAT@x&#5*bkt~5K2)3s%Cbl{%C#Ik>Mx?2)Coqhx=_)=a0<m@+w5!6Xz#lNQuBhN8_Ai2^4KYNaqOGDQN3*-IMz0kr"
    ")U^Vz!!F-45HQXwH?I1#FDxD}Q6+6Lx}lOVx~+k&^D^}<oUj_N>#vln&?kB(Gc{$Y+N?1#*Rf%-Myf)t*rvO$;;L4wh^8YZ&#vbzJg;OeJ~2S3=BNm@L@BT#"
    "O)yU;Q80Qakg(G<*s=36fvU_fFfVv1RWB$lp|5hQah_-*qB43IL#VMZX0tD;5eTrbG@*bjTcqWqQLGj%1~BWgTbr$<FRhxXMkCQHnyJ1epe=PU4Xu}~Z!zy3"
    "x~yp^pB?!wqA_)?^0HmF)i7->5ijI3s;Moo6C83dG&5K(mZ=>oP%pABwJ|ZW@~Z2z2qvO1!m&FoHYHIhZ>_>4!YxTA#4b`C_NUgSqcYGW<FSY_W-!61g(*X@"
    "DzvdMdo01Dt2EuLsxQc^EiREUC9u1!<}Cp*;I3~gZZCSP9yMLDqcC1EsITQ6P%=%alCx*CPc#}Io3sqDy|TBg`>BR39;-O95T|voo;6OfnlM<j&MSU3&$aF+"
    "TQD&&D<XWe&!+^f*ezNt04s^8&M!r>_b+NLgR%%Qs4L1SJ}8^28?coyqp&ftkFY2*8n1k#t}kS*2C&^Ot+2?fT_*Ca#w{-<*r;hO-l*@ZUo)$*bEB~}(w*I>"
    "_p=qU>aO-EV5h#c9kN^_v9zqMgthT6Uasda;IK_6s5wk7!LrV=BD9mRFt?L3cQ8yM53sngGcTX9`YhY8TNp{MlrW2^%CMd^f~|lb(I=rPtDk5sev~&aT(7gO"
    "j<nS-L!g~3#<C1B$sxwG1RW2ta4(Iqy0jjw#k0k*o~Ayt6)?xMg&Ni^oHU~{iKtr^11;mW`?1ZHK&0HVp`<Lak*_SRS+4Xcz?RD}H7HgoT&-a!h%VN(e<>iQ"
    "Wu`_M8!KxrH!!d;mMZTrQk-^!khVvsnye!#7bU{5S*jhf1fjyKAgE(BJvDK%1Ujy&H7p*j&Ztl<xi9dsUo8qT{wB;XLm*$Xh%cxq`>al>imX2^8LgKwz_9ow"
    "dmc`)7qPgtR4v~w@T@j54lJRqg|C<_Lap2<axBg=5iN}{O0xy9?=?uU5;27@eze{w(I>MoR46>MG$|;t6|#n_Ni=J+CpE`3c&(VQ)hvfF+bw=H1Tc><F0#w6"
    "g*72F4yu=~J+bw#%M$50C$874S}mL_4X_ijw=%1#39+}bO0u;vrmhI6xiJg3#kKORIINbimLmeI$0+TvQl`hKZy`Uh4lai-Q?Avr<gXJhxvfVq&Mix@5~onD"
    "r8SPSw6DH1Ot5@5khYF6$}~4DFs(*0v9Gu(%d}~<8LwWcH>~X}#jbK77%*NeZy;l<=PZvY_^{%vm?OC}HY}Z{i76{2XezU@1}tke7_|Q?yd=XcyCkowDm4Kt"
    "nzDf}!Y)`e&XIUA0kD>`LMs@o7A;aUwKAe9@-WXX9x$XZ>aSXvRkgde$+E039JKASWGV@@ZmH$0pe`mWR-q*?xG~|ZnyR)oMXJ&(B$X2}n4o$zkFPH=U$Ggn"
    "LKiWlEifme6R`RW1~7H1FE2zaVzF$lLoJRj8zyHie=HfO7%&>COdTvOG%Rl~2(e@(j;<arWq?m9DlO0?cO~;IJ}(id=qWld93Zi#3L$@`S+L=!ZZ8TbIwxqX"
    "XexHFC?#?-8!GHC+OY&Q=rrA@Fd<zo44SVhQY#ECe>Dd%LA1W1MzeS{)-a$rW;6n#(Jbn&5FQ4!$|`6o->FNpRj4Z=8zNO7=qm81D5)c*gP}qw<+MGlg0bN$"
    "a;pX}M=jVijjxm}`6zy}NG(dS*EM+}oGsoci7`8)jI9YWim?@{&M||v8MT16+AjmEt1V=){I3(LY^Q9k)~iV@=C8&eTPf)#OsSeGB&@42AF>=R?k$@&O{1)("
    "FD}O|rKS3{zAdaTtS#p>l(FG3<fA$-fh<C)HLxNr=&Y(FJugZs3#sumYcQ&>$t}YhQ7jj#iY<MtgDAi$WiJ>h>8=Q_Ij=S%S1q|G*DF(`?=JMP3A5g(ZZNVi"
    "g{XlY`X_oL5htxIwyn=3)u#+KWiBqN0U~xVZ!Q`ziz-ShRIW>vODoo{<SD)%53q|WlcIekfvYs7WTc!d{;ex2GAnhfMJaWyoGHI2>MI{G7cHcwM=fzN-LYn_"
    "MJy>W2PP*o?=v~Dsw+q}DKV@nYAj)>rlfGD+@aL6C$TLu_^A}G<}jD9HnRjIt1f>gYpGbXtFSq!L#lN!>Lo(5d8&CU8aCf9d@W-H(5z1@r7i%j*)g*?e64mT"
    "-zt-#D=HJF9k7-)eluq*eXkI+-!UGv&$Ym<kTI9Ho~F95!7eJUN3<O@I<>zvLo_?5`7rM`Hn)_pD73P#;V3Gom9T-Yp|Gm1fG^J}G_d!pt+em1AuJN7Zz7Vd"
    "F0!jGNiMFi^Qx~TjkCQh2(qoKg|=O;C9nswOE2}bxV7!FRWhKfQZV*1EU!JaAhTbuTC;^OSg-!B53c~NTr5_sNv#2@^`<MZ-L3hv7bqpHYOo})A2IPOLmn`+"
    "zbuNaTAu>8U!}ySd#({QW2~7f!mc+ih8xS3m8xAazp)t|%Bv$XX`D{1@37&rxhCi*e67Z*7AgfJ*&;ER5GueeX`<dG?=Y${D=*WaA1$)4#WZ22nybRG0x23R"
    ")wac~kE-V-nXm#dyeHHy2qxIF`ZBh!{IB*XccaCuCayWJLL8*95wP^J^s&FOKqNn-WH5EC-Y*@jQ>pN<E2#e@H>^r5iKzRbN3V;ihbti|I<yQf1uo+?=B+d>"
    "=B^Se&L$kIXs(K?AT%_zRxnht&aA(!T`qzp5Ugn~KQ6bicPM$TTd0U8kS~a*>n&8In5?ib(UsL5ZY-!KWGqan(Wn!oFD}C_2&p2iu&w~BRHf9b1*wpz8lwRx"
    "zApSRS}@zNz9dhu4!At9-?SB>CN}je;jC^f+%94=I4ZWBl`|<a0WhLAHnnswZ>B1xBCOCZ5;GI1xUlanC#{pQjx5TuEukDPl&}XZ8!Uw|o;2hne6Xi6PcJB|"
    "*fr{^x0}$kc`gC4D>KP7cBrbZD7C3F7&Pu1bS=cOXsYrwrJuU7#j?<>voicHpQu2wsj)yTh^X}!wk9B>Bd`}OS1dIqkgwI7G!Z2*;H6V0&Mva4sHxGTC9bL_"
    "6gWM#p0)<C5VFI%g*)-PvM~lW>@L@~zc6gMQY<wwth@}iC^8~4Jug+YNi%G;Ik%xWmL}OZur#td+d2t0oHi&q<+SHDOtyHoQZ9S7B(h$w|1asUdc4)WmNTR~"
    "4>)oxh_^bf0jF*_i!AIhlQmkk+qd>6V>}f|`L&0&nmJQGjyP^Op}U7RW4ebpGNEw3<Tq_8|2ee12ssYG`?~eH3bu#5iofEp7rX;CggbaQqB#0DJ38(zufOg%"
    "bUHpfQa1`Rx3+q-yEUG+`!rs>+PEY+fjWOip}7jWCOkE*SU$l)>bWYg%(y}~Vl64W_c&}iO0c=PpfhB+pT7XRIlZtrel5KsS3H8hLp6@Km#hUdg*sC@q`aOu"
    "4LBbs)3@m}_@sul39b4vS~znl>$dNreLT-a;<c%@6*~SsmpJh^54<J0mbue7$1GUB-Z&E|wK@a7#5e-L{<@^Ow75OGxV~XFoV#)~C_5lH6R{pR0XlRn_rK{l"
    "mpW@aGB}E}JvT$R*f<(9!#A-xmbl|M%{hHQ3A#$U_&fTo|2?ijQ@Ot}Y`H);!YpFD-8rB-l&bo;Tr*?1eZR@NPB;!aoG_`h(K$N5Lo;Eq7??07gF0e5NW8E("
    "i8nsM{yqe^PBUD*__!aiN;P1xHmoH!0W=@NPCeJPD7~k=wz+-0NkHqo^*a*0r?5~w_dX*zDZdp&k}RaL*f1(K?zm}0L_uw|2SH6d@49BddO4o2ZMv>9$3R=c"
    "mO7F=X*P-~gEWw}9k)X-I5pWhJGk>W@;UuQ&AP0)_&eyY6F#az6}gZ!VYys4TQE7i$Tws<xU(m@cr!w{8o;x<Fu8y@;+_FGPdgvKb2VDHNG_$ZH9Cko+Pu{`"
    "cQ-dE_O=wUP%S+;V=7v^I5+Jm*0+l!T|8Mtda@d}K{_Em+&JPmO}vM?R=LGE=eTpen>V=`FFH%UML9sgE4r+?$vPRl7r)K4lDe=oOFPavv^Dy+_BjG7Ex<=P"
    "gF00_l{Y9bVz;%pC9ycU?KW4r47q+dh&s4Pz`9|%K0Jr8={>SRa=H08*tiQfVzgPj`8fVM?X42I$1$R}q`xJ)&ptCcT_7>E<vAO_O*O!{<gbXcg*pd1FT9yJ"
    "A2{$V{<Q!wQ!qq0=CW+Ka5j)INVxN+aXdOj9<kW93OQRoSvdAK0=#Z1xVn!x(kM#4zc}L|=sF<2XgNv1xw`7P9yCF`)4qB#$GhA#Lp$d>QMZk`?Ku@F0>BhG"
    "M6zkOaI__`-LHct#kKLQX1rpv!aPy6ilwHqT{%uZ2dIcH#G>H1M?H(NcRE`z%BgEV0lfLMAFO>e`MS(KwLi^08>*$YB|M?39=C!#jkTXP-np%<EH}y}T0P%1"
    "{jg}ATC7H=L?;ih`7b>nHn8QaYOM_`OegE8K(!>O<0zb@h$<{IJ}vAkJTTEMYbGKy#I`oB=d9`}5vwOQ<tT!vlPM{)wWgvdY%uLGHLevTA2E=q;HG!7_a5Z0"
    "m##E1b}ow~h%0n3D=?L{2d*wI7by;<&L^=eyRYde7_n<BBrRF7?5RVnO0kElL#8_*AS)uXCMvQq*B3pnk)-ja@||8R0xY?#H>{E?v#zlw#4_EjAE`zxm$C~d"
    "Y^nArcqaldt0ZeK-=f{LR;;J5bF8bZL8zgt2(YoOld7&VMXRc@p`fg$8L_@3j<hkY6|OU;l&noB+N74WaHP*JGb>!FO0i9@yeoyTaW8`<X|Ca;@360>j;kcC"
    "$EQW3V5cdjaH_keBAAdNRIDbgNUVJ!TdPeZ&nkqjP#bMAS*Qys`6{Ls>@I;L%%>VLCo|?EH>B_<iKy!<oGj)qVzBisnzP^}V-eRQ$*>Bnda01BNv-9XUMO=W"
    "EvX?b0ilnqGpatVASoj$_nze~HngZ6a;~(iXD*H%q^g`G6{s+q=cyg4iLl=yHZd}<Q=@jJZ>6Fq@vKm-@2ZiR$ftO$<teBwZLXRxC@l3NU9pX;qNouiBCs<b"
    "#jdI+>a4sh(WPvmlCCJE_NyN%>Z;)>Wh2L%nJ5{pj3EFuLa30dwl26RelW%*U@oFC@-!?fDzRE9L@N<8e=rUzvaA0n9kOz%uPX(l<tjxW4z4Arp|F-AQz(e6"
    "mZ}e<1)-FzOegWKN{+-Zrz&x*52^?$Ix0OGlP^7`LMYX*=oAJYj3%9@c__81LMX<u^{|nt4JPQWRj4Gak|vR)?kcUV;-qIW?5D6JwV#=&e6H3kTBql&4=RPI"
    "N~xx=(<&4uez4H1QKZ@<hNy@lv#KwqG#`{ESf*s8`<L#aVW`%vTc@k6jV4>LATsnYEUf&Xr>k-+?iaJIH7g%0t}BeK`L78u$E?*VbSV(6{<5MZf~kb4A|IU@"
    "YatG<->`?J(JjuP|1Q<C^s&(}RWM~Iow7D5PodhbI5LkUE3?)shNP7xBP0p5v@UToo370%RIy$#U!rv?i>%Kt;jV<G^&}RZsV%0hSF~vsx2tO*ohRI?y{dFE"
    "A*A!EU?s>bc`4$kzAsy+oiQ~fPq7Cf8X>JHEUFSKsT56!u_ZCCMxO{N!YS=2W~L{zY$qon1}S|dAtS7;0<V1}=qvp&6EMH9@+}ImTP%w#rmgWUoT+QAD<Yhv"
    "(Jzd#Y^@cltto;ko}Ur1fvBk?uq(VKWwGlbW2qXm1hGP@ZmJTig)HhPOteWbDX=RmZ7bj@#k6FzNuszfMYA!p;49E4b*z^z3aM49wyjR4-Y6ZeTdJHeF{@1>"
    "6fGdB$**E8x-70H^{rU5W++#y1}OOwz_8h?CoS}_$SL)t{;{nr&8lM<A1vyxOsKdeb*OSDny4nRH826Odawktf38a;6|;h;CoTB1&L~|Whcg5!#->;>>8LC!"
    "A*^Vj<E#0b>L&!T8?0oknKbkzg05~9L9ZLFRw=KsyrsJ<akSR5ysu%anlNImh^+@21SQrhjw(p7MKDpVDX|l{bFDM5vLFze+bsbw|FVM?>Yhz4dnm0e-?6zZ"
    "II=GcRxuANEiVo-I5E>Oz9MrfCol&seXy0Tmn@X0;if|ui>W*+daWrTWU(eFBd)YFxvJi*%`8u*$E_Q*>#M1oq$Fppt|@gU!YcPLa3asBuCyhpJFaXoX&S+-"
    "vYpeedaf|6g{}E4@v%lPkF2{Wy{h9V8meO-aV{t^kgS6+W2DcoDy)mI$FPH}eHara{-+5n6euRAx1<v@3$iq_ysuxe*_FO9C@?WC&Mq#XF0lNt%c@GS@SZUz"
    "XDy{38!lI+y0A7d2pQZhW3VBvXfr9U>96N2XtG_Yh@{^zC@t=&eG0TI5;6I!Au`o5Kdl9-j<GK>VYMVSU9>hd?x#g9ptY(aov)8IZL(9Wov$6TASZL6RWih^"
    "4Vnjn3b602@-9v>5hx2Qx~x+haU-WIL$&gqnXOc*QY-&5{uwT(?W_i_39NK9<*!YtJS1Ku1Tp)pJ}w2YA}DLJrK}e*!nMV!Mlcd7DKXkCU@JZ@kfzNqKcPS|"
    "YONfqkFnXR8!huJBQU=#g)$H%!X{HL)3G$M!6}EVbgv{Z8nBoxps-vl)iMI0sVzdU^r)ky$*|KY-zEn%y`(uYJgzpfI4W2h4ln?=6);>ZA~KsT{wTgEx~N31"
    "9I@e}p)P|k4lLmy*sI*KGcDdNfG2UXBr0E}7PMd_{jjOFA17$Ah${Rf7^$ouhOuBUeX8dddbB$w*(=7Uh_<q>lrG0Ig(={(P^=s;e5pC8VKfCG8lu;#bG31?"
    "7O1VSDJplZt0B=aLnjrl(iwNKkSr9e45{NPldyOyxvJ9}oGh*_nwoL0TQQ{>Nv7VjUaeE7Zk-IU0<dASyeS2<BCnL42DJ$=U@)UAU@#A_7B!u$1u5vVaWOa|"
    "`x>(*hbwQT^{s@kr<|K6TBR?rmLgHGGqNDAV6j3SMy|On&Wq%!&8<`@U@ej_*RPtY>Yl_fe6ap7J2bzc(Kf-QEwU3R(JW1{I5_383@HbeO)w9zm#XU~d97=u"
    ">n#v0q8(tHQ6=Cgjw@p=!>J6f!YSgdlc}tv8!jO*NF+tG6Qw4z{3^aCoiR173@uG7RIzm)_OBKy`ljzMLakk;I-++j0i{wbq?wp30<yHF<tR$AN-X{@<*+ZB"
    "gDr-zjiz=kLZalQv#{<e7cpa?BB>xNQ?h9+Z8GSm9w(%*>!%^8dNBF2&Mbu&ubwR~(Jv34DYEaa53tXvFR4bEBrS5Rw4@QLMl4=46R91h7BIuC{imv}2{d;s"
    "HZ*6Z;4qn|ho0dkA}S;>*0G_iRxFAsGP777Au#-~rl0ktv#}#EL#DyB5i^rCv8li`-mPP?7B2I#Ln^bhXq=@e-K<NdtgPWJ5vbOz5wKS((ytFIe6;>1r73<Z"
    "iX*U^I;di)^(`+ce67l*cqd%6t}P;}wyI_<=&Vnxo*Bb02BZqD!6js+p{s?d{VBRIy#&p$EhgY8BCfx$xE|{+GN~t=DVfNvCoUzfYOGlztFJ93o2(SDi>bh-"
    "v@u916)KIUm#g@!+A8ZQ#4Oe<y|a6-Z>c4q-7M0fk*|rhRh+S`;iT)Vav^NB|FCH$ej;a~kFVIO9<GS9?X>EsQ>yZ<Co#q@U8<$4hO$SVM>O6gFfAl1*eZyn"
    "v#5@;uAwL`SfH({e5O+q&aSL1iYfuGm$uF?Loo%jCoF_9+p{#RTdnY|o}^~9JRgUzUazH)0<j$`(x3z|WU%G13oO;Gtfwq40T|?`EUiSU+OTV{?yzF6!>G3|"
    "0=TQIv7l#|2D0?4m$1F5{46)7rmL8wz^G0s%do?;5U^b=6D(peXRNv~wJqncHmvY0c`V+aDYCd40I5AQxGVFqQmmD+MzQNHC@L$iBd{{5j<9Ve2`DBWp{~8N"
    "u&cJB-YUeby)f4;->ieKQlzLX(6zxVp{h$OETrO@CaFuV=&78rz$`1UM!3eX#j98`Q>^tM6g0-E<(!Z#hpY3k-z3&3vN4*ig|cm>bgcZLKD4x|&#AhvwIVQ~"
    "A21-U1S6dwK&((Nq$T;Xlquh(p{CKV|FJ%*4=io4RIETQ=%^GVJ~0imB%#hNB{1ZXR<1@WR~sXy*)&Nr2ep?km#<VWOR&hU+$aSY0jgrD0WS-whbzA*;I9@g"
    "6Ee6U_OUgvv#M_^Zmr!ibh8ODoS`Bt_%8h+=dwVkP%BTZwI#7Eo~|M*&oVr*h_bP(!mO4pAFBB(i!qHdqAu<#rn9-CA+cj6H5_-YX{j!#%`0Un88KL>mMv2*"
    "Dk$usCNbizz_G@xhbx7y2eKh4<tI_6swxU9BB=T%X)5WY5vQ!Hkg6ysMk%|dpddyzwJ_AHO0JSBEhcic<1n5w)GuAMz^|q+eJrpj+pZ3xtFn?TR49k8$+XL|"
    "zpKHkhppPH2e7)Y2{A3Sl`!uzN3CJ8-zGz{^DKibe6r0m`J9Ea4Y21ja;umlL$GAD7&9BN*_RZsHZg%Kv#y-35}abN0;yUla4hw&inN@dIxs{c#w`jY2(aa;"
    "JFDn1fGM9dNg5of=O|~KN-40YKB*0{^s>XPU@h`0zNs%Tj}l`t{HypbT_>9~i!e7dBr@KyXsXdFGA$x2OtO+KsIXk9;;d9K9Wi$-AhIYbhO9)a*edWb$ge^%"
    "&JPZ#%AzN*v@qH$O|HbMn45E`u`Nd@VV^xIOR%${yeD8RLo4ttB&(Y(oTl+AASpm80IrW68=pTZGORnC`YY-r+9b%V+AZ%f_a=<AC@qI3>n;T}z9*`vJ}d|<"
    "^Qao294W&k;;2n994jOzDzoLVJ~GH6_No9b4y_L>&!&H{TMxae0GRl)+OGky5Urf9jH&=A5ga=)m#%%Bg00r7BP_$B5G-!8mMc#&?X9OBgSa%VH!vx$`YV00"
    "Bd@ckt1wD1QY}+6Sgo5P!7Uf5-7&MS6|%jrkTY(f#iY)%kgNYIg{aH0+%hDw@2)^B!!U&}t*rShJg;H5v9LNVLM$gQbueVGPc#y+M5QySa;V}Z&neb1tR?KR"
    "P@ue>?x7U0bubezlc}+)2ORpa3@}|J#hU9Tk+H>=>L%JK2rkDhETn2LS*bNGoh+>_EwFtq4J0Ql;U-ZjMJZjT#-MGd$*Wy3#we_zRWGe5?JlM?vMbMs$}Hq0"
    "QL&CJH82vT(3(~-a4ym>4H_e~1FTdlc&tt>udlWs<EPUtTCAe5u&e4Jk*W=yH88F%Kd;y!PcId(ldh?-^sIcZ7%B~-a;hjY{-Giye=r)T=_(7Gp|6A`)-B{E"
    "VXQBzy({J}VY7xS0Ij>Qk}>qFVk&_pdMx^*R<!LgO0i_J%Pt}`$SAuoQ?d}Qp)ky}k1_?T)G&*(C@63-?k;SwTC9C8!mi4vTPS&?qAm-mY%X^k6d@umE~lca"
    "H=xe16R<(1q%I+`e5;=^v?^#U!?J*|5-Y{6k)#c;N+pvo7%S4Q8LnTo5w|%qJfym_=$!B<?j?Pt_bH^aVyif$Nifr|*Dc+#FtHA;q9Gb8@UAKw_AcWouatkP"
    "3#v)0=qWa>a4GRFJ*|N%{47l@kEAm&g0b?N>b0Y#f2)}-6fY7j<|{C$+N(7!vZVkm0xV;!s4bu)HZo5vB&;7SmL~lzl%qki$*8ojD=mkntfq1(uc3>nFCA4M"
    ">#y=A5FL!03oUM~G?siWuqjC?rKxZ#?yP8*Ijx$eLn<aR)G0S9l&D@Qd9<4zZ6qhDrl_T=lP$<C$*`%gzpVVGL@`~dJS;-3dn+WU+NAiUR<Lg<_oPszyena;"
    "j}=s_=BW3t>?s5;>#?w>4WPTW8!$U08m1{K2eMD0X_tT;EG(!l5+jBz-KeIS2cV}QQLzlFMWvvwktdfdx27s6P^Sne?6T;nR3^}@Hzu*FcPT<It|?KZkRSLK"
    "Qzf3ZJ*j4_1SWH!6|DcI|FTY$VJ<qH+A-~*#HBhR^d&ekQ7AXBKdq55N-QTaI-U$I|D$=d>8rG=u_<>c4z*CLn=d`BL8=q5bFX5u-zq~WQni~Z?J|C;pCw%_"
    "fhBvhkFi0tlrX)q0JHwDN-SZmgtS2_->ki`Js>2eSFd$1Y%H@a+nZJrda3NI&YldS#V~NME}eR@Oe|oaK(oxS^(j!cQz*Kzi?Z~cBQYf_JfyQMWi5R#yss}X"
    "ex+umM=tuX)vO(=hbgqMJ1mf`XE0o^$S_f^kRygLtt)A@cQBK(Qm{)gsGV%9&$Q(vm@(rjyERX&NHXy%9<!Yz%`dB>U@+LR`mj2!yEK#;sHzVv$}MXhn5-hO"
    "@F4muOsE^C8=3{M1+(a{7ctu*_b}-+#;ivuP${;kQZIn9<)dLR=q+S1bFjUxBd=&9geEF4j3{R@EwIfe$uEyAzOGm>XQ;<4V;({<)+7cTCbEX9?y<A65G`yd"
    "7qBEdhqDAP+AQj}&o4VQpEO9XS-H(M_&r=WZ#7FeKsOSv-8d#SnJhT8^sub1)Hr*)-L^t2cs64w%D5`FUOl2GmmB6f2{p_sG`wXXC^U+#12RP}xw?I%J~p{9"
    "M7a1h<G9x{(znvHEVYchN4RdUA~C}*IXB<EqpTRZ5Ht)mU@&;JFFUcUvNb+9moYxLj<><Ni8k&us5phXt2a9|$FxQ{(J!{PKQ@K5HkClO<1_#^V?FINyR+;y"
    "N3$b3LAW0?_qXjZNVWr}(y)`cMK$KS2Qu3&bh_NLHa2Q912=5ClsOzVrZK@WFS>a!ceY-+R5kT0#3qa;X*HcLj=E$uxiPo2dOTY;GdgrP*f4rG*rygV2stq`"
    "A-LQ%hqxj%1h)*b#I%aMP`L8AuQIMJS~nxU1+G-Osx&|~hAqOh;yTK#G&M{(g))7(aJX`|KsFLGnm0GP9ypjf!L|7~jxYr?u{PSWETmX2=`{16T|JRAGPLtF"
    "Pqc|SfVgingtx*nqAvxUg0aFkwl(v*r83AYq`D2XzcrsSoi-`D!#TM$k}=9N47#bUY_2CeiZ&lC7N}e;CN<$Q#Jcb`9w|$-XFL@(MLN~EiZOmRHKFb@NjX?F"
    "Z@D%!O|YgjaW%(5KCR6?inYBsKr|b-QmT@&@-T6<V>v0VWH87$?J|Qmg|ZO6X*RpDKr^+s^B^9tv@Hp(GA)y{bvGfcoTU(@lruIvFCz)I-ZtT|#lYaRJvx#o"
    "I<(h0fVhV*C%AhsB`oeKzOa-lsWS<?wK7C3Sh^arfHl@Igf>{ZxH-c#%Q06n1-i1dIk2HRayA{bAt@&rF*VR6-n!m2s3}3Mb3B+dZaSJg3NdQ7d!2wXAv)kR"
    "Ex5Hcs<{6#8n;WdH!+mFSh&uxb21k%1UCh~9If8D95qTcJ1_&aw>l`S1vM2oax>w$uQMLGo;Lp@4LA$BDL6(ty0h~*QYTO{WHz?56{m%@>NG)}L_Nebg0fRJ"
    "Y_tSAsJOZ??6#*ezBpPPeX;U5zBD(xku!R$xVjj$p*0IK`8Hy@7CMqNQZjrp7P`}>t1ucn2R19P*BUu12{qF#JiA*p(XgwjX*^Ohb2`~D%`hRi0jo_i139=f"
    "%(uEViMU8LHnya*bS#v-YPc}4TQqbm-!}5SLa|D^EH%_MS1^RM5j%0JWHo&_i86n<bu|IHd^QBUBRIgh8#v}Q(zHT3-K9}9jW$iOnWA(o*fbinS3QU{j<X{*"
    "pFGjGW<CMCZ#|B=UbcWTyFP`am$+y=?74S7Mm(QBM7k%s<F^Yx7$?xUO}p9*#XPh)H@AeZP_z&b>bST(UAzOgQ9K^LD7ZDCioV;keYxGRMz<lf^{xoHGriru"
    "sj*L>NHq8_d8=))L@+zEz$quPi>XVjk*}aF$+Y&Z$*}FPFRR0_ZKqu>10^Q2;;P8AXDnAVw6dc#ue6OX3$Wg>^dBQHq_AwUF|Z*ruCMnjwkL0^1}&Acy|FPc"
    "3ataE?6Gq)bS%0s_9`f{ZmM`KF)y{TGOq@(0WD~(tS$_jLnMErpfF)AE1+aBim@uU?4i0Wj3fswth2Tz{Vhi|sjfjWQLCyeS}x0~I4&$Nb+tvT|0N!<dacN^"
    "UabMID75gma4_7WC?8d-R<n|>0kW4bRI1Xh(;#xO5+r{y>Z{zTrLwawSg~%g#H$LjAuYzR$gnRqf~P&K@vc9tsivzhgfUVksj%v`x*<?Cl(p`zjjy$^N-+f`"
    "*r_lY`zVPf|0YYaptJ5L?=PIUku74O@hDa<p(#f#mmlr3A}i9YSE=6}uCPKbvn$i6hN7n{zBD|pf*CEW8ni8=)T;$BK&}n6I50Lf0Vk|1XDR0?svg7~!moTO"
    "5iZ`KJThA*O|tJW*QkClfv_5_;;^VJd@vg<%Bi-lQL>1&n=I0>Y_PyD<T75i8Y5~kTeP#RHLy-N&N1sR2CuBIPqiH%xhX8H_q6dS8MLe_QmHi(uc?$Y5Tc#2"
    "0kycP`J&CSR<B4Yv92SrNG6=G)-4|}9;z3#%BkQhL9zw3w<uGtl(PY>PP8$#zOB5NZm)W_OD|3<S*sZ(kE$lC>87l+f~65EY_7gAinW)kLNT(l7On!VSF^IK"
    "tR*xrB``E0v>i|>Gb1rH5vWiuLyhF4QYy?SO)n6xlcDV~aH>)w#+;BOz9ow-P_J+-_@%n4Qn8b)Tqt9sX)<doE1(an%q&|o7%Z|TJuq>v93fnovnvHCUoD*_"
    "9H_alo3JRgCa{RCOR(&&n=Fd3bFKfd`LA~z<_KG!Cam$3V=LJs;vku+bu7K9k*SET->rEZX15wD@-{;tvMSZJps-D?^eD}u%p`BJJ~HjI@vL&Lt1m7unjMBJ"
    "12H9)AGV>h$gp@eV=Mru!!0Yc>#SxYG%uqx2d(}vE+ka35H!ZEP^}E6`>#teH7+JJr>Q_G*EDvj>6(!-z%GcgpCJmMdbNczIyC<@AubiO3bPR|%QsZ4RI9(B"
    "hOV8f-lgRhsVs;uNH5l<6(~3@jwTi@NGWHgsHq<(s3-v^*dzL<RUFQ(aVcIH51g5=Hz@<KDKYP@lCc^r5+U)dr=-xQrYnG`2&_)7?kwo7Atg7gcCnxXdn}Hv"
    "XD}z9+c5U4Q?4_%+oMG^wlL){Bd0_$1u#9eg)LvNN}d)k@h?rSJFNL66f_;Pld$@*$}T3Ql&y~@1*}pk*dx|4hbbMg@i6SBmZ23d#<JR`F0d9XWuRoCWGxY&"
    "wydnJvN1d{U#+<)kE$rF(;)&bG%4Y!Ik0Z9C$n|1Fe_UzpfVDf2QauR<17*>;Tw}CeJroDc(Y41qA(9J)3vXq<)Z#FDX~1Xw79M~N}bX!ezfQxleYP+oVAuB"
    "-z;si?5z7C2Cs`QNiV9bT&YvIvnlDZi7fRlg0?F!Y^=?-DKrx&OfQSEVKpVMld0b-p(GrutFB|F<gg7jD6Bv$prh9=->OloD64fe7q7G}&oUk$oUKQwuPnhO"
    "FtT7YAgV5|F|cg1-K1_bG%S;|O*5#ozO0$FmMp_B3z<B#9kXYoShYAYPB=R#5U<FubgnD2GAhR`R<V>UWhUnwAe~Dk;<E`g%cS9`_OqX^>85F{ld@^6=bgqU"
    "T(Uqg;w;uLysl*{j4#Zrb*)_)|1oJZhNvwuk(?T@^|FPsnyWZ0KqOQ#39tpKz^S#ca4w&(;IgJNkTiFz_!!KwE2SqdcCT42H#97=TQop12`)seFf<V<yf96y"
    "EU9lXWVQV)_n><+gS397$uhk*Fe;%j`K}4H2cHlw+^kZ#m#PY{)2zlbSS?eq+af$0YpvoXEwyf`MK@d_=&&oY@iDQo+q7h^xvY6G8neu-^&qt?(J<;H*d;X="
    "q^mWxy&N~QjVMYe*^gBpN-syQTQH?C38b#9Q7L03POHNtyDTZFOC^k?l&;LKH6+(Bjjm8Gk1}GR{WY_#wy#*Po+jj~yDCVY)Ut6a<}wI0ax*tH+_gBT(x>gC"
    "*RSI+=PVzpRWM$zC9-WabFUh#g&-X?&aq0Y4YDIKYcTG!C#W$i2eczD7qjj!7c$W><ElKcma;;y1EY*3X|SIubToFXwK0CGpRa5!ow8T1(5GsvZmv)-IIh_y"
    "4XYzB;x3jiGNj!x&nRfL46i1%@vBR)93iVNq^No(zp?18Pc9!Q=_uzhz^pnZ?5m41g{Nz=MJiD<bu9QX`LpY_Q!vOeBeP{FnXsKMK{bUc$t}vGDKqh_O`-KH"
    "@-8o{ATh`wqp=z?e+oq~V>58D5GzrpF|X{bZ!69&kTHWV%Pjb<cP;%dR56gT*{`fFn=jNgQnb||G%#u{d9wyMg)prc@+*j{Ff=JPGp_8aP#1VE54BAs2e1<y"
    "AuX^m`L(XEH>h>54lKtl^(nkGB&+Q)m#e3(x3Lwn9idvYpCoy#6{<-rudraWwXyNGHKS*_v?|UpV=G;yWGFSMOQ@1DFEKKsPqxvm^fUmmgtQK^-n5D=voJfa"
    "rmdPG?XDds&>~WuwJh_s5+c{JOS50G4=vR#Z!%*sUZmBi6DvBI=c_TPGOk9iWU&7#r7Gq&vnuj1*S0$(c_P)aJgun|4YX}B2CTm&J}+gUm8|cl9Wsxg*tH9("
    "C>=r}^)9+Fzo`c_KQCsr38j=U(knHucPo*t0jZKRHmqE)-7}l8i?K8)8>q#q3nbL3>Z~WN6E2gil(dU2$1r}cUb8ln(zEih?4lbiyR6tIoH3ED_%1}K<*XDg"
    "GpraatFWCaohrvN4=@n0Z?U_vu`CEN^P)bjTeLH)JTiVQCa6v*X0sBpN-+dBx-3N~peSFSA1zX}Ej7Y2jV?U13#C^u7N!U-Agxq1lcf7C0xuIK>8Dz)VKCt="
    "6r>rm%Cl7@v8tT4(J}0>nI}ao>8yk#6D_c*QL8?wRxS~=I+{W*x3Z10(<ybeaIB7}VW?6uj3%lqPBZN>x*XN8h^%%h7q?U}AF;YJ?yc=HSFfS01`~*+3akPj"
    "LnR9&0jz#2<F6gDVlZwd4J-pRc9**<YbyXS7N|`xdK}%aFs(Z%7O;h@5VL5kStzS6VWr|Tq>37=TA?l|g{fOKW+!|pb+c5l?xHj?Dl`l;)-VAdNT`Ib_NuNR"
    "$1GE?1u(9!u&OIE46bsZUMae;ZlFx7Pc7jgf}gM>7OgWg<0d4ng($Wu6P4SrQ?b0P<fOc?A~4ggR<xg~?kqj5-YqtoW~iB;G%kHG1}0Us(kU*dPcbT_-7Tw~"
    "`x$Gg!>^z%DK79aDJ*p@?IbU=yQl#r38>Jdt|_)62c>)(Q!uxzaj||ZNGRzo6tY{NVyPW4f-;sNJFFe4{41`Vp{;!?i>_cG2&!x<cPeEuH!bU@9<bS|&#}>}"
    "&@7L!AGTbub*V`(s50O%5U*sk#<ChBd9Lg;IV)~2$uG4tJgTK6$&~)JvntuHbuBTmsxI!S9<-=0QYgHoMJRYMRH=z1=dH!A`84<}$FJ0|khN1U>L_Zk4Ye^O"
    "dac#5I<a%5uPk~nf1Mnz92P(?RWB_tH7w+&I;O5J^Dfykx+$?Ipei{s7b+pJ+X|K{w5x@v8z&qs8ZaxWQZ2--c`Nd;qbqYSiZ2kQv8$3Ua+TLEJ|`ckcrDf}"
    "|F8focBVut)+@}h)g_;qS+mZraia7jD6G@1BC=L3B`z$nBdioEDzqr8z_A@Aa4yF!v!yDwRj>`OwK2&k2QL$>p06A%#IxwM3$%2q!LSD<O0_AqbFd{UdayY#"
    "Tqzu~uQlEt)vbK2{UI|jYc006zpZ7l$f&ig1u&#9(xf1<kS`Xfl$^t;ys#uN1FpoeRWDhrU9{e}a<Nq_2B8-sV65XW@3coJNhz8wy(yxwPBAsJowEzFR<3re"
    "VKW9UBdn0LWw1f9`J}=!(J-E_+$@JEHYgAz5GhYHa;8cp&oeo$>#!CsRWRi!a21xYq^~b6rZ_?}e>CN>PBO==I4_K@AFwGfi!HFT>@?UeVkw_9Wi7Za`6!o~"
    "wJ27rLL(on$0&&|moCdO&n{^xWh)vhGB81{F0G3wkT9?@2q@DiTCJ|8<t%NgekuepNT#)^8?!+zp08MdFRyMeZ!L$do--t_YppAx(<D}~A+wh)EhZW;3N2wL"
    "dMc(XLM%C~xv`5aUomT~@FYyKe=*Lq4XGh95R9fYXtIK|donz-*Rwk>FR7m{;H{z}3MO7O1Fe-aS}JF)+9{1Nd@4VwMX~)bwlJP7#izeB?=Cj0MK3U>U9WPl"
    "=&>%cnKIrWn=g>Ej<HEB$FkYBMKWS7WU<z$@T;*eow5=rkulY<inK4VGqG;7TeAkPOD1$F0kGLEi7_`bIjXEGp|Y1VoT06>^`8PJh@iOz;xXf~&N8d5qNXda"
    "JSy2QNvdzKLaHsbKOdGL^C-G28!W@7L?}b8+9g{Z2ZBkeim+0fgCfr)I;gj<t*%h5;i%~@^(E>mOSSB)A*BT?L?$;NLL73g!lWK4CN1Eu6C~@ZpsNroU@S!_"
    "Kd(=!lQIo1XRFUOr=<L@5~#YU6{>|R|D;kaf3UPLW~wu>oGsrd4={eI_o#6yk|`G{f~wFf$E6c5sxa^_iWFt4bgc88pr`<((5UsSt*}F`YBL6;VleWlKrT!u"
    "i!QCDNwdqdqp8Q9XRI=<zbp*2-z{OT@+~E<f3MIqIj&7HqA8)MNwlgh;4zM{rL7IPDX`QgG9l@)!!IAU`7$uE)hLs#;jV}<YOI!~=^+#|J1@7d5w7nk3ntsG"
    "1S2>hIWEgC6rA)Y8m^EtQL(x+Vy($6d8@^*@2V@Xf3Xjxw<<uf+${N=FD&b*^C=vqHKax?zOuS3cN^ZVHY;?p+NBh%>ab(AEvUAwZZ2mu$}a~j0JM>$Mxqd`"
    "r7M!H7BF(C$|WhY1glTB@37}6LbHakgB!grR4n8k^CmX6D6F)ix-Cz#kg(;ju_Q9AmnSHvfuKyWKeYL(nkfUZ1~nJ2O0p5MdK~R6(yV)=V5#P;r>Q!&GPL?9"
    "u_h_40x)zZJT6o#b+2I^11Iz&A}9zdJtTuK6s0^YL8@{vmWX#Ma4ljVw5<g$EH4Eq7pZ?M)h(B@6tbkPJ1hhvnl4SS+Aq;B>aTz$KP}a&tDTN8HZt|BbtncY"
    "iL%x*J+UFIcq?}?oSVg~d?_HYTP2mXS*>ua1}X<JRIf!V+pmoz`m7eNUbft@xEy&h=N`wg2%`hGDYRR!|0yjnjj*?;U9L46lQMR!rX?t|Xs?U2)-N@!i!Xwy"
    "`XmOf!z^5>@G&GX2(MbKc_nlxl_+c|#UbG^+^Z=sFsi^VuP=ry04?S#{H+`=LoeARm#kYXye-nO`mph<_bjQV?JhO27B9InJDKbuwk?>dCNQKkkuqhlFe>yW"
    "_aF$iU9qyVB&XUkhbgi!sJ05WP_*)~H>D+{T(-iaU89h!7^5AjOR9mfS}w7lDyeudh$^n9HnGtoMYIv8hOT3!Co{w`3@DZ^r!OchqO{sBF`(oq@U$$a>Mr>$"
    "d#2MXovqxe9WMs9(5{-UF0G%ZQ?l1EAEvh|Z?GgSBB}DUVXN7pBPw~YfwXe3YcL?Oq^ycB<gxKBUabYN0j~q7?=M261tsCOO|f;YGcZ@NCa^H8Y%R&GT(2>u"
    "&M9OuGANp`2rbsJ8>rf>-?7OuRxJ4}qA${~38y5m*srsyTQIq?`!p;rz%V>A$tkU^TQCo{aVk+Lrnu58>#)4DVx!b84J&~oMYXxFyfB$2wXiEEHYek(5-sbd"
    "NF2T@`LCC(XD2$VN3kO%ATT{FG9Mc;9x`&VJg(X-IIPB{wy5x}a4$ZjW2%X--ZC~eYO9kX*|YVrAu7kRSS`>i{U8LeuBk$@0wLzDDKEY-!nGqX1}|+TkSabM"
    "fiX8Pz%+n5F*gypAh7(l=dKDpUbF_Z<SiH}7B>;S>^V+7bG%J8(>xislCZ5je<g}1$gvhQO*opp9=r{@=rzDJ#I|+1a6S2~Gc`rNE4b;rJUOT}<Dv*TVmlG8"
    "sWd4pt}>IRdbs^H?ynEC%^v`$)2xoLmNL~afvh$sOt|bZ&oN-31uU92w5a!{MYKmU@HLt-@G`12hAKm?@wIiZgsQ)+F*lnmHZmNv@-l)lFu+=(M5?|rAH4ZC"
    "*Q~-KoU@g)Suskk1~#f8E-_{$D>B9}KPx^kysq}K`6eK|7nuAhKQzF&bRO@asxSzzfh|R_<Q#Y`D6;1*$2QomLac+csWr#B6R~Wn;jjxbQL)G@(;%U;jkX@J"
    "a5p9^|13nf(72H_Grc-6n5@UORy6%E4zvujYqSTwIjLwf>#D#v&9C`0*|_K>M6Q9Y%d%;+GO#5up0IT{@U)sRW4Wa-Q#jhXxiZbFoUISCo~pYrgdspH&p3oI"
    "bhLe@i#3(FI5gO}vo{eXE}$DSU9@hl0=Fr;Tegcid9y0E-?+9j>a`R$?YJtdO0Q|P<~Rp7(jhz;f;P*z=rA0wAEp5~jji^%D!KA1>9m`!wKC@{v$8C-i?hoz"
    "yE1IB=r##16SF%t2r{g%z%>^p5-mfq@HG}OptZNG?7QMEk1%~SGq4;ip0F7%?JE&Bh%OPT{W%&mVlcxouD5nEN;B-Nr8OY1IIumocneT7IJRh`V>E!YF}N}>"
    "U8iQX5}BdBbvQOLjHE}gOEj6Nt2gwsvoVq~+%>B;;xZw%r!<tPK^$7G*0k5P?T?@{zo%fc?5{kr&#{m&c{R|sfH!}#w=pR-KdTq8q`XHmaWpEk0kktQ!z975"
    "GdF>`-mhV`J}xvab}TO_ajp0+Ry7$Vz_>^<9IPufh%QJpZ>ZKa{<38mqOggx(;iH@$T4rSSfy~OyQ(cQpf1lSHmeP;psj5$EUrSZ%`OtESF!?-iLV%_)F>D%"
    "Wuk*C3MTff`7B#0!ll|UtS#FrdnUuGSR@xJ$|@!>yDsCb2{1XZ*(r1~0-<)Y&?QtL)-e1mgD_(tbfJ<k$1eb??X9ewP_6VV&aCG#T&J5d{4Fgbx+;1qU8k8S"
    "%eDQvWU=*{R<&5TC^4fjO0S_VP^m60wIBd8GA#=+vNL3)B`}+r`nQL(_pj?OO*!$h$F~%>r?RG~YcpRhEVb<|Suh?m7q(Bhw!6nMBdW<Vw5>oe<uqV6RIkXm"
    "#vxm+m@M<A5;5T^pft%cy|M8%gSK%s0<Od`DX%ZH_N>&oud!P#u(uMl0W$h4`YLXuJgs>xt{)66IWfR8Dz%NZXfv=W61g9??J(G-L^z+gh_nm1(zr0RL^J^_"
    "9=b-RLZKZqAh>6^IlF7Jdop}0t}FqupfIB=F}HEGqby!A;;4GK7ci43CoH?7Z?<wXjJC%x6d|Xt5-cyVqBL}_IjlRZnkd{fbTJ1g@v$E=Dz6`|-ZMU}oUTJM"
    "v@zj0__Y}){4kF%1+clc+$@JM4>iO&t~0!($TVU#VK|mDVYAsX967EyhP17;?l9G^k~ESfHnsJoF|a>2zB2176tu1=&pA#q-!um*gdF0u{VygiFEME?v8=nc"
    "hc5doFRF;E8nJXPCnhJd-7~2vJ*MEL{;sg4E}CjD`lRe8e4qd?b1ohz)~I!%mnkPMs2!jr2%Q(H@TA)<;VtQ~S1;GAjVd8A45sH8O|XBcM=|iSJ2K5Ch$L$;"
    "H7o9^(IuIkpsdp@F{wr_D5<3}+$*pw6)1@-4619T$gvqHOQ;L99JVAiOE9x7wKB1*xvkJF$1(9VAgrCUu&w(pg&{bpGAsu!#<Iw?@H4<Hpt7W{CNfK=cP|q-"
    "H7)fumMqsR6eu$<?kq?w`zZ6N(zD90Dm8Ym6R!j?m$Qws(5F;2IWnU#ATTnju$<5}1F$Qt0<@Je(JUybOSQZqJ+S{XK{FY+);9t&5G=>B*Pw7RVlihmHL)rz"
    "^S2$iNw=!0MYNExi>X+n=r~lk^|eE_cDXPzpe+WkVzfFmWGE7@Ag~X%DVF*&FEY-YEH8sK{G|~xIkhUc#WM>qm$AdIAH3`^+&E4$cDbB1wY5(+3AVd3k}t8j"
    "3n(x)3oJJ+95xg(94f}JYA%i_qO5%{Bd$3v=P!OUfV)(%_qZytPp17VC9rd>Au++T>M)5i#kLGIcdTi(bG8gEfT1I(88kJpA~lsQPO*}q%`+ybIwid{gfM3@"
    "4W(K!zNS^RL@pq!cr;}!nX=ue=d{B$5i;elPA+n^E-pDTMj>Q0k~3VXg|A?=StT&6J+RfKTCxVMb}i^L4!Ie$*|qDg6}9a!_OgnusxjiVkT3l#u&<FO>adC+"
    "Xt(L0D={*rC@NE{SRm0asxf3N(Kiz?Ew#=tO|!GIsxcrl4=y3J47eGobv67a47AKBE3`5-@H7jj(Wx=97r9q4XS#wmxvWL4%QOo&>8y@1X(^31>9q$it}r$<"
    "Zn?X;V7l_AJ1GAzlP*>%Jvh|6-nfyn*tv_a<)~}3=dcYg$Ev_IF1XOQfHd|pk0&m#r7B4`yRkJnLA1`b1vrN_bTM`)nY*H>nKVi`p143QuDRVfv#fQrWwQyp"
    "H!=+@tS-qec{tZJ5U^u02eMB%SFw{cfw1_sr7yQJ)i)wGJ2>s9)-i7}EHzy;6|)PZ&oVAEvnUlW53oYFWV3*?WwMtuC^JVk|1`56A+>QXggZs9MYVA>1TW(>"
    "wK73BlQqLLKepGj(WW)8Mm43hn3@zdb2ienRj?8@C@`2Y7cqx4r8j7xd$jW|R<%+w5V7SloUWO%^)wfzSgnGxqBoPMwlR1#^C?s?ak!5zq%k-y>L&Fd2e$07"
    "$+_pYZnbbU7&0p~bTh{_O0>PTJ2}!US+?UflbkFxJ~P)cRW~3lfw32~Ixw-Si!xNW609>c$~A|w;k67kHMcl3Besh(L9oHL`Y=g2D7DV7ps9*9W3d&phBWXp"
    "N2!9l^0|w(HnA@<Nu?kxnKrbxN3;mC6|)Vl{;~tOPPTD1_$+BGWhg(mShOxRhp^kQWuy%($)%V$6DjDqIX1*Kcr^^M>bOBK1UH*FSGD}I+_<qdzp~@5^{}0}"
    "bu~pd3pIkWq9>yy3MddL6)sh?`=|A=t1l+23$vQ0`m)<5k+*HGuq*g1zNBQY-6=LI6E=%BuPn(hv#(OLuCm=NP&8Pxsy4;4St;=?B{CeWIIS166Rc!2L8lzF"
    "hazn)@Uu#-%Qq1-0XV}j?XZijz%oTI&MsCnbu>t>H6*FDjH#cpZ@B2W@HmV!!7hrp#IZmuOf@t$sIi!~1hEIaA-C@|RJHrILbsl?`#My$k22Y{3baKqQ8Bft"
    "zOA!31~NCb)-{2;zqbJ}RyGzkVWoYt3O2(oE-@0kg|joXXtXgV!?g@GYdf+r_`CHq`LtdxSh<Na3OAm)nzduNSt%_wJ1{A*4>x<afv9^rvn_J6Xs-i01Gc_3"
    "Ah0$!3O}(m%DJ?-WiX#12Q>{TKerk>)U>2LEIO+)r!W1o?<&GL60@hVKs!FO4K|=S6f~zYIVg^{!L%kjz%uEqRkf_J1Gd&Jc{O*haw*$7b}mM*PCCvs@vQ)|"
    "WvOqp8#BT*sv&8%Xf}!<D=9Ux$|UnDY$*6Rud0$XWVLI!3O3lVD7b^TODhC6JhZ_xTD4!fB`ZTZ6RhwxFtF7uZ@0@cwlNR3#xZ!Pm?}-QB`?xA3$?SfpRmEF"
    "9W`IEGBtuIzM<zc8MC#qgs`WuDz+@NpEJZUPPP8G9<(DkRIWp@K{H|^gg4r-S1pUF|0)!-Pc&XIO0UW+WGF>5{wyo0E3}_6ma8JR4<CIoU$xXQ046;#<*`?<"
    "KdV44@w8j7r>qh*wL5381g?~^+NnG<ZZha8JhXnXI<Mz45u$xC9;{%h<*@lIz%%u-Gqg%BO*tSQKr&*nC#nXptF6DX=rh7BNiJTf>ngRPou!>8WvT!yQJ=V|"
    "`!pxAqcayFb2!X1S}-sy9;JA=<DwX}gE>F0cCpMV2{n>1d@?_%ld-flG&I37>oT}8w>0RbH6`M*4mDG@U$b?yqOCHxRlC=y;xj8PZ!h_*L?%$N2&@jSN-=Xb"
    "EvH?wC@Y>aR5!b>-mtYN&#@>kp{w*W=dH)GJ`iQ8U9{slQL|{Q!ZznB^)uTx4>CQt?=0Rq48BDyptOjc5<BIk!n6;ubEwfU>bN;Fu(MsSGdkR}Of5#ZZ#+n*"
    ">@oeZn=xayADfOY$}<8nSv3Hkm9!1B4<&}FBC$rg&oa$8{h@p-LA0$iDKw@iJgTj+AgL^`YA19pC9MLk3bl1OK{TJOu^^>1=dSoH#WT*a?X@yFiYu<At1v*a"
    "v$DxGc(ZmZDY1Vr{yC{9!kV8VwXS5dARq%S!>}|k+Akxh*Dmm}C9&kLqcD#uwm3Vi>#{ZqSuXc7Rw`Myr=^*$Rx&Iq95hHMJ1*v~AS8{g@u)bo;I9m)-m%8A"
    "+^D6m|Ek3)HzMvHJ0&ZtfV3p9LNPh9UbKX)&94Hk7ppBU1FiU|&nJ*DjFDxlzA;F#r6?e?_^~Z6JFT`ciYVqRcP3$`cqxZ53?x;mZ?HbC6|Ow68n7%Y5-Ad~"
    ")1|j9c`ywqtFly}t{F!-eXCn98L>Dqsx8l+el;v5D5a#a;4!3`NU)YR-!eO)$+GP-EiFH-(yOMi4>X@L!Y*GRdo6h~n=QvK8m%F(P^{@K7OeO#vou>Q0x;jL"
    "wl69&tt+0S;H3<;o3#eB;HpEgnW!Bo6)(84W+Ifam<$iLld|c#aw{)5fU!>_p**BAnkzCgzb@z~J*WY^Vl4zPHZie4-mxgPR5>ZUAu6~t?y?=PD=nWgQ7|vT"
    "EGKxdS+OB9ceF+{kt(1&5Vm%tS|&-tR5>KC9I%%#;WS|w*E$NVPqGlW3o!F3KqDly1F_aH+_Ds?i!M|wIkwp~yS4{4i!gmUOSS7Z0k>#2GAGqH%C#J|j5ZxM"
    "EVk`4^R{uanl$e={4)zRJE>@?kg`ZA+p-zA;IKThEw_BK$F*cQ@wZN!qBS2gZLCnXJFwd@53>I_i?k^?iZfm|2sq)iY_&qOzqD>Olr{yi{;YjBGB{MY2e^W?"
    "OgIm<&^K_nIWkzc{Wb2c<Sx&&z%FIA-ZF_dRJ0MegfbPk&NenTFR;nDdbNwSPB$en88uR}J+YQJ6*y8b)-Nb9dNp9Qb~u!pqqT9ft}~P~n>0_cTry0z2{M?q"
    ")3v3v_Oy~VGq6cDNIBB9&A4qgLNRW(`?!TTy)_N1Zm~<NL$8}4Juw=!uB|ODp(k}H7_v^V__56}U#obshAeisV>G}f_O4hUG&1uqHYmk3rYv2wCZW8jJ*6u*"
    "Pq2lo$}S%?P@;u3g0v7fvafZoKPpqRXRsEhgsQkO=PReA@S#~A7p?iR1)bis%rvbq4Y9@|q%=yd?=0)8A}&y`8LnC|Z7}{I53s`}S}von6t5ky%Pgd@elhN#"
    "(lRQbKQ!~MKQ61KlQP7tc(b`RB$&&lfv}h@8LMilcr==+gRHo#Sg@5Ui>Wdv4ytJ`;;b+-z_b@4;xN1~^r`?cjjt^?aIG#WvaKz#;i!zT6*ea+*snk;#xVFc"
    "JfKIQ+oU$C_N`N<Mks$QL9Nj+mZwyyy{`SJcdjp_1}z;hE~$#F87JziODadI%PI+~2_{9XSD($aGcI~Bj3lHS!lWV^&#b>G*p|eoc&Ie1Q5f$rI}qlotg&CK"
    "1tl}Hmnm;4-70k^NhhhP7o+7eCMV)D5}leR0;D6T(ICjGxvWpDC8Vr3Ypsl@QlFlvcciE!g&nP`J~53Z03NugKcar5A*y~KgrRl>U?g*?4JQ*RJSdu`*(lW~"
    "1gv<gp{$KFz#&De6fwN4WS#S*WgTy&IwMo5EGW$*8K?><LZx&mYAx+EJE|)vsVM=hD5*st_7mwa;-%81Ss9n72`QJbU8pprf~?o0wxBJpsH)(m9<7zDYM9Td"
    "CNQ_2l&PW=k)q(Ls;V=l{T)@S)u#n0O&sbmB_gsfI;nOlFDT%nK&U(%HKSFcQy)LDhp6!><E&exO{n#)FR7*<J1W+x)+*nl>8q%ri7T8cUM1)yf~#|+?WK#X"
    "qa^bj?kH6mhph87{G6<;vZI|TB&#H&QMBBuqA}I1N+C+BL@59yX{lTxmZ*xUjU>9PdL;F$Ua1bP5T%hTAsVrz8mJ;IEh-?Z)h!*WnW~zr^QjW2eyOS_S*uzm"
    "<SaI*W2%**RIM_q)~ul=C!+AHAf1q)t{6tJP%5;fBq;KzmaO<N`JY^?N~#(&U7oY37pP(vjI1yqOf<BsceJstKds27KBRsiF|1FmDk)m6bgTWSJ15U3aHUQt"
    "&?t<o1`3cVL?Iukzo+S^m!&bR?W~EY1}agh>okI?JS0Xl5-B<!R<IDP(WFMHqcOiM%o&C=Vkz92fj6O_hNL^JAgbOerJ&KRiYSkw9jz}aY9bS%a<o&dqpbO^"
    "(W+9Wd7y5l;wb>6J1jjRwI^LCU#x~F!zQgPvZO1s-Y5K{yr?I&{itN8@3OC{)ul-pQIwY-y{1~J7Ab`!12jh`KAjLDfh1WozNcfRji}G3$D)`h3L=%XQLI>}"
    "4=RhOk*e7-C@Afz@+5H`x~J<RrX67@p|0gFTrUx+$t;(t;V2j=*o0~+B&1fYo~v4|K$~8vpr%<cO01`=wWE}&tTMBxtF4G8oTxLb2C4|J;-8c&6sUtLNi;~T"
    "{+-z^Q79j$-Y#FM2AMmp4m7teh$7*vu_VT%H8lmM?5v%v%&0u3#jFpq^dy_7I;*Ft)1OMHcCRO;rn17IttRpw=OfJ`qbN=#ES>$Je5jwTu9GIG3ZP0W7b7*4"
    "Ag6sGNUYki2rAgB_Od}K86`6)_#`GE&?phDF(^}@?={OHEGY62Trl9OZ=B&8M5)-T!zTP8`lmOwsil;taH69n@2n8Ayt5aoohZh)+$(IcC#*{$VJO<LL#`jK"
    "@Td>8H70H;8m)aLge7~c2%+I1<E(6}$EkTJV<u-U4i;ameWi@5JE@5zEGL<(F{wPRX{iLVXeM|j)~!^p+^it4O(lJ)VzfM|?W7j0(5$PnO|1yAh#M@WW3i~J"
    "FeYjxF)1aWr>rrqw52?)S*mBBb*kVg543=*W-y|X#H^&JR3gcx@~p|LqA>5IE3DF~_^I%!oFr2&2&lod>ZtshL#G=t1g+8wK(d6XAtA)8<E&Pw%&F6>3!WFO"
    "+A!CsK&y)<_A3UoDJyg!?k7H~+o&QXfhUNq;Ue}Suco~zrzvkL%(5(~87Ij!VkE4xqpWW!!mURy05yUrA+m|CR42`>`z3p*nyieiTPyUYGOQ7rM5(5+(y(tW"
    "O{x>1#wwSr%Bi9vCMg@KsHm~5%BQe0IVkuj(=7NFH70^H+^ou>0w9*D@F5K*qbrND=d9-_E+9y(sxug`jI6jRjjS4{0x7pLwjs}{53cSUfhpUk+%$@;tR*3>"
    "u&CrHqN6n*G9^o<II-R*=_DQ~JtrwBS}A*^pQpO98>nWah^FzY@u{?_k|<Luv>mP*ASs`$1|XBD=Bbz=As_}OBC1lMj4%_dr7!=frG&z)FRl3{Xq@3I&8&tZ"
    "z$gJ8-=rTc`zR-@@TbC_yd^g*3#KU?`l!?^f3EwgnJn2YnyMqKlBzbVxF=1ar>s4vqzzZBbf~p0iZB<U7p35;nWUD6>n3k1d?{+Dd#OXQOD4RePbpTcwx%1V"
    "KCCLRxhZBSizYOx`K&*l87CRAzN@4#E39gz#4<3hil{d!<f~Dn9IQ*LC!L8QG$Mnn>;XNh>90R3vn>-Mz^JsSA}T|wr>N_wq%|8SVJL&4o~q#~xT*~<J|RG*"
    "&LIk{9TiTj?<eS|>ZaPNJ)TjaysR!Lo2QzrM5I-wG%_tGIH-HAJ)>T-h^$<l7^=#t_@-H`fT-uNiK<Vh8>n(7ZYndeJE`*{2&|(mi6p!#VVVsjv9IeZSgsBy"
    "<}AuC)~hd|-l-|3U!Y#CMXaBwd@0Q+)vQyl0<FR^z^ovth$+mgZ>IDp<EmS#0U>{`<fi*2?xn}4bE;vVk|e&fQK+V@1gHe9cO-Es_Ai1nTqx<CD5z(wd?lr("
    "C#?~s=^ekPMyz!)>ZPEp{i{MFkDYWV*fHg((l9r$Z>(yl5vpFK60GqfvaMC1NUUp`cBs23Tqx`=U##Y)@S$j|qp9{TBpuT!1E~hAw;DmE>7`(#EGQ|fTdE<R"
    "yQ@l`4;#ZIm#^Nb-YuRecPZZ~IG|>&?yDd%(4-h6xhP{Ekg2>c5H0_uUMA19f2tI)_9h3Ko2t4e6tXQTLNpdBQ7PW1jHPs{-<tv(V32~Xo2rH<dnh6?nlWB9"
    "*QqWl!zTcxSEK_XfGC=%a43|f@hG{kPN5X6Ql@9EH>nM<oUBW!1}g2Eyr`%sDK!)*11aaRL@1mmjGl0&Af}F`d!%!eBau?BIVByb46OVeS0W;)V6sZ4G%*<?"
    "Zzqnb`==?UIwaz&UbHZ*qO2;bv7BEC@R%s2f2$;`<f-u-(W)CXpe8&h545qWH7G8rG^&cK;U0&qlB|*@w>3~F1+7gdx0ijc{v>d$v#O(=NtimR$tdZ!L978L"
    "A1UOdz^3Xh{i*vV_NlohCzL%h=qQ*dYO%bpc&E;#BQ*UfW2-E!JghGyWhZs4CLx!owIxZcDj~HkuPj8Xl&Es3@2QO{q9@g?*eFP>RjZh;W~g!`L?zZK1t+Sh"
    "OsTRYW~!DbyeBrRZJscu`7=|k<tQh!pQqlcS+K#bd8iMj)T?0`ji+!Y^C%6X*s2kjfT^A$`LK1JWSc^+7^w}Z_7c6Ue3`Ey0=CAiUaNGhO|9jkP^T-Y{UGn7"
    "j3dFOB&L5YovWm(gfF!!oT#F#CagxM$rwAT-mAK-VJYIQW+ob`3albDV5i+DTON5S$)J3#LMI}z7^%Od5F3@NA1LRn2Q&w)swXNP@gSluKCD3~+pXa+J*p8Z"
    "Z?J+czpU}Am8-a{RV8;Pg&}6G4y*30E2%`Rmn(uXf~=q<5g}HoQlBm)ha&^5jHTeK-lmbT*Q+2V$1vorJ|>5sL#*qmiky_J1gQ8V2r$SkB&n_}u_&RV4=#wQ"
    "K%<<j|Ez2&rW^t>EUJjCrIAOdK_y(Oy)QPT>nw7wb|ai9Tb>mu|EJrjo;I4QEvvhxD57ksXR8S%RwzWNeykl6Q74Zdo2mV)$TiETr>GhzR+<Ex2`Htgji~3W"
    "87fF87^5$ojjOFL`7h3>?WWeMPbJK&3@Pg^HmjAUMyw;C@T@4Wt&|d+#-njEF08dH)S{;)0<kZpMy_imb**qEtgJ4pWhm0D|D&C)Y^FFLtEi8ZEhuNNwy|I>"
    "prjQiYptazO{xDS0H$IkpduiwqA33@aikTjf0XyBI-^}Fma8TZIImV5*sKbtYq2x2S*?4o5Ui@DNv|WSYn`qjbgV%pT_~b7N~pl0f~c}64Xu5okTBSle=2vc"
    "BCV+^WT^fmf+~k6+@asB6DHXwwje>FW1xF3Zm4Ckz^VtVud36h+@`ym1us;p?k3!;1EiI#Xr+E5d7qY|B(tI^Y@tl8KC(bB$T0CK;-u3NkRY=l#H>9q#-wp5"
    "kSLL<u&kXiovn?j^&#~o@hDp@!mE|6bEyHR38gTro-qX~A`=IsKc{%Bp{)F-@+l&!Z7MRW1R(vim#rEn`Xfy!<t^SOGbBr@>8rx1ZX@}mP^=9tq9cE+Z?Jrw"
    "Pphu6Vx){A-ly8EogarIvnM?)m8|O^|0ujD;;ee5_@J(<k*KF4H=<22ucR=coS5jVTqbm<uQJ>tL@-Y)nya&`m?r-oz^ZAbi7xFa_^eVSoTyEp^&-GBB&;?j"
    "2&sdpq9{%->nX{s<uIcj8LY=Cq^dTl-l$I{z$as)-zo{A8>@mG=_iUU?l5ek?<PL1K&$5_UZ@Q$AFLsy6eP(U(5ilr4YC;`xtSp<U#gKbGN3G`hpU&XQ?#%q"
    "Js^Il3a3XN0Un!)v?-G&Bq<20LmND;Z6MjO+AQEJ9jgi{v#h16BdM__#;EA1?w}j13Mi>97^B=I*(lK(3L<E&03-{bC@-&;O{7z-Be7K|GbXE`?<(D_(lE-Y"
    "9HwHYBq)Nc)U4Yu#Edm0avcsLT`AlliLvOYJ225IudA^lOsxK_ZzhDGwKe#lSR6bfU#%~x2PsV|)}|D$S0M$cKPg6{_N;%am@IxNQ>=5S0;%RGv#gP<H>F=B"
    "4=g#XM5|VzxR}i*479DGuczY}Bdz?VI;J9`#Hp?*ZW0u$U!XrM86+*L(xt*HrKJ-rKCJ(!BCgY^y{G6MIWg@oXsc}`1)XIb5U4`0ldO4}JE_4X5G7P9+az!<"
    "jHTfw51OAPJt@X25Uqry2dmSq0;)?fR;$#h3?N&r$f-%J@2di!+bj5_8Kx7d!YO+;_M7xB8LS~Gwkj2^IIK0Q<*Tx*6Qo8jo)oPmB&blJHYiuCd$J6vf+vTl"
    "k*u61G%ABA1t+r}o~%8r3!wQZp{-Y{X&o7??5GAX*(Tc_5vn^e6dwVrUMx(k1*>-;2^E^A`zTYV+ohtRL^4LI!>hlj7_NJ!0jISoNS84wo~TBdMJesCy{tbf"
    "jgcs(psa7L>#^smXsOjGkE~=brmUQ%;+~!(HL_VJbFitSk0=@_&M8(D7OID=JFIf7o2gx>@t^pwJ|NgG2`E;dyDaReNT@F${3KtV#;QiFLaWrP{+dP~eKGE+"
    "d#pe&f~;GsYA(Md6DZ}Qg^)ig&M0-Bkth=+(K0ZpTA4|$W2_&mgq=h(POSGNxg-Lu|ERO9)v9`>fhy3f9j0)pTOFz>yQwoA$1s<s6RdV0ldNj1jV0Qo1*kl<"
    "ilsX$gQ)zRhbN${<Rmj9Umxiq;USbL<|TQmRH=lf3K1HtKd37s;t7_gDxMJ~+oY(fv8qn04Jv3bdaL!U?IX0Pcbr(LIW$_NHm7{C-mF}pn4xMX`LDyOZm$%q"
    "rK1C=>#8rSBdU-nYaw*6fhkX{VSv1x<fVF`p)uJpEUQo{4z9K(dnqg^ye5*X=&XpX60EMXP^O5iPoev)TPam6KqVoj0<O|1z$g-*;Hgk9vXnHeMIh{}kE|9S"
    "N+|9n->9^w$tR_#0;we=KpBgop{a1KS*^mXsxa`RBO__7)TA?~z$Nw}=BSn(xU3ALB&{MBmaM}nqa@<3Ypma?r>rF`nIumpZz`Rql8y(aCaGJgBB<vdFDMbC"
    "<t=+B{U{ZpE3!c%IwpT8eJIKzIVWSRyrzb!0IY+k=_O08St+F_(X^1O2B;~sU?w@PTql{UsjVR_La(tWucLUfucOT-fU3Hf2Po^Tf2hf;o+hcG&?lLx^e>Gp"
    "MHfvfhplm{OQ^6WjUN;uEUmz+87Y0V<|YHIi!CaeC#)WzUKrt~c(EBI-KqE-$FS6{9I7a-4J0C^%BAS738@$$swS?ZPN`V1*rHygiyZK&Ypf@%W+f!58?dV*"
    "CaggoC@Slx!KtGqaV_en04EQsI~<cCvaEF_F{)LzVyyj`9-eV6K_&qyO03MN4jLn>Yb9f)-mKiLJfi(40I)J9ajPyU&aE!9P@xJWTByjSOst9<|0yw~t*I@n"
    "Ppdbr`lS!C&#%iRRjea27_2}r;jDD3W27%D`<yG9{hs+QZ6bxMo+*E+5t&k_jUN}OT_|v?VHs<$J}r4FvZrmUF&pz6pd<99B(0tyc&tUPi>vP}XseW{a~@<K"
    "45<Yy#TTQbIW0-7gs4O*v6-@}YONPCx2V%8kT2h^WhhaeHLQUsI;?Inizq@UcPO5!P^EdM?-L;-K`=-p-l<lstf-DBaj99T5-pylsH<0`TB#PCD4`Opd?ZRO"
    "*do}a^`u^+z@+-48!aNLeW|yqsH<?Q#wn$&gsexbEiJ7Tk0@3t-L4=q2eCAtXen2$lcyG}D<=4>5TnVQFs#KW*`-;iU$G#j>mCayF)Eg^pR8-C*|2T3ULa*5"
    "sV$haJRk<G#H-dHK&q0i-6STgPoY<;Zzi8HIj}M^(<si2jI6~aNhxrw7aYqXKC1VwcPXi_M4*SPOsPMvkE%1LUaG;RX|sT($EejPm>saND5;dQPA4-ZFsvA;"
    "6s$R-BO_a^2&F-&H>edRC84*d+a7A7zOYxNR3POgPAGLA&aCFF`X{HU^C(NI(5oURZK?hyqpaXAoU8@5ho5{LJgizQ^^*6P&$NOfeJYtLb*w8U%_q_pj;!+@"
    "e5KnWf1;tP1u-YEKdug?rlyG==%sP2_^ME?y(yC@wj`LPKCH<wSfVi_w;|fCsvyBBsGfDAi>#fdzAg!>Dm72EgeX(0F|A>ud#w1c`5(8f{Hcr_q$HZHHKzct"
    ";idH_-!O0}k*VCMi>e*0-JOZ97OYe*Xr+fIcdf##=qL=Xts`oulcfzK6RhE@s4SbLr5tvv?;Ove9jKzMPATjtpQM75daGrvt*v^j?j(yP1+3yIEuKxQ^eF))"
    "Dk;_}MXR?cKPd|wh_Fp51flyJ#U!Vw45nN#J)C(iUaKA=3@A3KHKXaQe=3t5MV_Oq8Y-@<(yZpGuPKtM1Fs6KHzKSf?=1wa6t3kaccm+;jv!m8k*FjjEvB3!"
    "O{pQR6sBaUurD*I5v@}*Z7Pzm8!EY~L#x&>pD>muODhI2F{eo%ai<9>KqTO(=%_*)cqGZJ%d2p$W-Bf(uqZ~W$0@p~A*e4V<*8pOV<@Pv!6>3KF{93_wJQ;<"
    "e5745L8`&3C@49s-mJu?2sT}^`Jx0YC9D-Gv8bLKIjFiJ-<>O_uBn19b{TRgMjW-8qa?>6hcG0oBC!0djHqFpWGFeQJgYOUTeb~~@T_MjZKC3-R;!Gth^&96"
    "609?%tEnBOF{*>9iK+!D*d)~{W~{@Xdys^y<Cq90TP@!v1g2N086-v{U#`EXO0D0i@Tfy5uqJaMl%O-Hj;v`Ee4O_%!!h2d*Qs?Y9;#)nE~pNi$E+nN3^cB!"
    "95B2rS|h-r#w2yA#vyB@Wvb#JUaZ@uS*Z4~%P80?>!<@FYcYN%(W=<1WUPuL;i$r`#H@3j<te797%Kj*A*>fJb}At#1*rP0`l<e;X)mZQ?yCGT=_!C9VK6|j"
    "gDKXcgR91%7bd?kQ>>XM)2siewWY_Zd8RL^ge`>-+pJM20jl__Mk>LY5gtn^c%_^wh^zxA#3R$7jHE)W<0-MKAFN9)(I&jCEi==qrzFRy3n#p*<E6NvsVOs}"
    "lr35l2BSrqM61a(M>T38ouUe?h@(!clcVr4+^kg|04Xh`Nufox#4uc~F02)?5v;zm<SCb|>ZP}_iL|LEmaiMM0jB({pdoRq4kw$W9IUIV38V|AA1L!PNG{8="
    "POK0o->_&X!z8^au_!VRB`L<J@2nyun4z_-;;_oDQztMnfgN)k+N!mz{HiG)KeaeDcBWb>@}DIsax70IzpN}Izarn6G@&&w*(V~U`lnT)r>7jK7P-19xUi+C"
    "ha=!8@gT6J$*eRXp)EwCU8rRyrK0VdF|2{D6R1G6$g3HwQUOvg<gB?T1S2UP(J2BaBq_D02qf{S|D>d>j<uqw-y)c*O0ny(inJdmq9F1kyrXlb!mQ-7V;~_Y"
    "D69u4tf*zQfv!57>7yGiKPe3--6>M4?66`m0JF}dPOx|^ilKp=&#S(twkkib>m<mm#jM?`iKkMdU?nXw-lO87jIevBYN>*aK_uZMFeIL=u`En1yrZWnW2kDZ"
    "vM7SCj;o&@$S)ME6{p9mHm?md->asmtENRKd9rS(0<EVhDI9npohX<#J|PP!2COxuUa2dU2Qf(|MX^vPy&%9QqNh5Z?;=AeA29nRNU6rF7aI7ZC8{?il&AG6"
    "^`_4%)hC28&!qyTxGpUrXCyJKJQ`Q07N*`H9~ep^jIlqhOQ+c-8L!qPtefYlI;$?JGpVnvHW>sg(WOAEt*9m`qpHfS{4~Ifd8(B$!K%+GXsLfC%dVNT=$Muy"
    "h^oXhMXOMzRjl8t=c)Uw7Nn;n5vSQH;HkD9xhsn&7ON4cKCvn&J}6eG3@PfWx*UM6>mV<)v8;KTV=K-ht00A~eIuD9hcHee38o4mk1X{j+n|^<9v@I2gRW+<"
    "0jx8m$*I?+xT-%fil|wo%Os|mC?}yPe5j|Z=d8*kqof_E{wKMlbF9oK<t#U>5v_}-0IMq;izl`)1FXR&F)BZ$s-&&5Bq`jbFDZYlhpbhkNvZNBwW*XT{jATa"
    "=rE-sqMWC!e6a{7@|h4ICnrm*9HZDFDk@W><)t+r7^~=|j;hNrg)I>!wJ0341*t|RG#dveqpw@2Hz{bVY_FuSY$cZ_@EI_sfFQD{8>%I&eWT5++^K7=6g5vO"
    "x~jgUJt>u@AFI$PS1AY}s35<r-6b=!hpB+7cBrGOXrv1%J1QKa=CF3C7AF!K|0qnegRG1#td&cn=dRqWbgVilL?*bV^&INAOQsJd%c5+etEphDUa(vvnk>B}"
    "XRNHKxTr=Xp{CEO*)9wt#jD9B#i2B-YN>rJP8Wr(4W`2=il@1(-K)l@;3>YMSF5wBgQ#((gQhpB>Z{kFSEb&h5~)=wGNZ+-i7hOlI3<m%Bd)k1^&udy9x8gJ"
    "MJaizkSKVemNZGD4Xl<d#VLO<&L+XAIj{CGZLmVD(6F;E{F_#*tE*C{!76Afm8;dP1u3qqX{=5$C#d=<A}4?;M5isP{ir3ZNUAd_J*SAS3$3fH8m!W#(<YOx"
    "m8>nBXR3ZD_b6&13Z`i#RwPR-7^p88Sgfh3k2R*PU8{ntMx;ui*QcN|2$#>O#;hHwDyV3t^|a}$D=dPZr>k_Vrzz;HOsp)d9yJiFohNZAK&m6EW2*_FJ||Bp"
    "9Vo)9ji#n8#Hb;tccB9+o~%Er4y@x9jHBu)sVRM<IWIA&vLr_+IwXlO8nW)Ja4Aoz#HGt8UaajQb0pE6_oZa2$EioH&$C3Qp{UL>y{Q5)gRIk{{;fo`7p;39"
    "va(<=KAzF6mn2Z3yrKmqJSSVNI1eDK3MF!`wkrWHX(<@2@vAx^hNnQJe<xlcWvINQ7bGpD=byJ7Brk`lD5Zok2o%2^*DYqM2qc`SS+F@U#GTnQ<0}8E3Ndo6"
    "`yDu~yQ>wfh^&Dz!W@*QJSPn&I;>KyX0B-}ry1QML7+0KAS$1y2`P7|$u;*VpQ~`5G_AiV6ex?TxU3u}6emES$EgZ1c%;3l`Kn7OxS$*%Ri@3VXRGfeL#w+P"
    "<1N#yc_|E^8ZW3Vt*&OO$ta-`&7>Nw)1ure4W!JdDyoO3Fr1{avM9)>Whuxoe5ko8DkAcv^se$Vps?*Fy0D=$IHpafB&fWmg{YjWx)__FZmYp0>m;VH)hMeo"
    "k*iE1tgaayf+pRp1SkTf6{-2IV<^q5;--42(WzM*Bqj^6%BXLsAE^$g9<AD+ST8gv#;cF1W2BU*B#l+CIHc1heylGgjjOITDIztf2OWE+oU1LX;4odGxigfl"
    "jgM<47NBUSimH;V`ZlYp*dkA>1+4U`Q7XEoI<01>zN~_&MIqj*UMh&DhcqUv6soN!Q6^uhWh84UXsWd+WhqOfRH!qo5h9Q<R;uQzMXXmMSFBU5JtRdjrl`mz"
    "{3r{mlBJHeJv3w+Bce4j<t3-EQ6l}Tb*Xxso3jEL`LY!<$sZA_oT&n=)vI)_UaYC1)+4B_(yA6MfG|k1G_5A8d#{14yd>cy+LiRI0<BN13am3OTp!semaG-6"
    "<Enlzt*aNJs;PCREv8>2#kSY6$EYhb?jR^4@G-2S2c~?iZ>Vo3e5EEh@2F;_{ijVEQmmvDzqBi*!ZFOMo2XnQcdK@+eypUSBQMjd&?jmov#Zad5(F%?ovP!m"
    "xhZWZ>a38f+9<`KJS{k^$*SF}wyOCR6e&6*DWjAo*{iE0{HR%=Q?k}D39vh;9IKNeFev=1pr!k+WTX!y#VP+OyQm?pTB{8yyC^F$R41mfQ=<i_@2RyT0WlyS"
    "ZZL+YEv-MOfTsbiOrZ-WGog<tcA{z}C9TS@-lZz8HW{raB`yc4!ljCuE3G!E;i!nDaj2g%5-9|y1+oXI#H?*3;URUb*(C5OB&RbelP_PmdaTnaC#UqQJ+70Y"
    "S*Rkb1+4n3O(Y~S`>eU5;H+>UL8kYlsV(d%J)tnABPIl@LY%>@KB@a8+OVIit)#r8kRn1Tj;Iii%B#PlNUS-j!y=cjz$Ln;VY5-H2&+~kfT?d7hbfdO52acv"
    "<R$2*=d5O_6B-Px=`8gr>89``fgWG1Nv1p_E3E0I{v@WUNTMvTW-FVd#Hlee0Hjka`mAUrX028vQm|DgJF;aoSSTo|ZYUnCk*VLTQ>J;U3ahj!-kCZtqb^P{"
    "i>w5x8?#QQUL(*aDyOci(5gzWZYIX7P#EkeTreW4uc1&d%_lOdYb+U`To|gT0IYa0rKNN*fUM&w(K95jS0-jDl&D9gIVQa{)~E?30<3!{4Jm}I>#}C0fG`fK"
    "r7B{UGO0GIFej}f>ojJpiX$(m^C!9}nyFs0O00n_;~};vEFtJ9I3f9@gEW9DM5s@!Afnu;{w2z)(5wTgXf8UauOnY5$gSWq?y-a>#w9<hrjeSY#;iFm5Gr1x"
    "k0>K1`zUfX5;5qkQz;3pGo;6||E0X6H>lh&5UgUU${BsE94IL%JFEGu3agf-YoRi%TC8v>Iiu;U;j%3)lBg^e$uqDggsh{fHLb@fsH|?R7o&9_X{$me8Z2L}"
    "s1fP0*(v-f<1AmSy(YONR4eB!l$uGf4y+fbKrl(AM40@kzanm|o2+ZH3ag7CtF1nqe5t0arZTat$TMOtdMP}mRjd4|)*&dZ1Twd*?5m3@Y^=B>Y^&xqmMGV-"
    "#G>;gf1|=Gi=~;S)*>mY3ni2!rYAe9r>i(9k0v6h-7rj{W~=m^>obt8P%|2=+N5fwh^mFFOQNh7fvQuiq^toXR3whAaV-?BcB^f;D<s#f53Iu}7Nw%LD5<{|"
    "ys(2Sup<GeO{_nyr>vH*y%W_aua#mc11Gz$2QXwZFChUZfGA$15~Y?XNv2h&L98_^$sOjit*Ry{>8-!0sHh+)^r9##U$kT>eI_8OD=E{oVXCd5hNw5J^RC9E"
    "^QW~K6sD=GVH%OOc&*;7s;n#{v#fk1lCc0Lps(m0pR5Tc+olMm$08gcIW!QgL9F$iVIm%x(V9*!T&PH#b((>z@gFa<V<~y7Ev!+h6e?dMP^PD(gBo!r8Lf+?"
    "{;0|znyjd)r7S0}Z!H0=eW3iIQ6z<(FscPEi6`Q$uB>z$8>ix^wJg{eC8?aDo~kD;X`^qf_OF^Q>mrIIkTM7(UZq>DMj*8**dy<&+#}5-oT{mxs+{Sv+bPDV"
    "vmKMAv?;i(q$u62q$ud9-6-*;jhY!PO{x2#_891_!>HY_J)^3tuPiX4nw=dZK`#!pGbD&Cu&0%*CM;X76s-g&YbiV@FCYoBNvr57mM8R}@g|uh1F#67$|V@C"
    "O(WW=^`*<IXeeK*rZK@NWhb2|c&fUrwxXAt!>q+Lv?k>#^$|3*+NcAqL?D=~rmS)$K&L{Skg1g<^r;ab^)3UgK_g(Si6xRP8Z3&Xv#eViJ)*=Y39QPo*C|k_"
    "F(n`+5T}|ir7?Ucj;uzq1|-QWF{1ygv#-jqDJ}b{2r()!3ay!|%ODvgN~NN(Rjfy?^r*nB2dC1mS2O!H(VzaMnlmhzyr*X=5~VGzaij2}M5flQGODAe{jC`r"
    "xvRObT%=5?!Lo8G^dQ!#dNRti0IbCzkSGVJYAGbJ#U4ecAFXRB5vmup0IWK!QmE3R`jnrm_%K(jQ7uQG46D7OAsJ>UW2fn<2PiJ4kR&>$c&IU^=cIuz7pwxH"
    "r>LNyaV1Z&V<p5WBQgvZ?x;>EIITq@iKHQ=OeqAY5HTPmJfTdd5F-$sH!~rlkEOJr&Y~zBUZKV`)Fhm$d#7(G-KmMM*s(IJ^eOBwc_k^bK&qOov8vv#@-K<1"
    "hA5h{rKnV<wWsPSHza(k%NTpD2dZ$GdnH*jmaN7kxgo<Tr=(#VgQ^Q8VyvL7LMY#?aiGF5j+eh3B`6=KFQuF_E+$wdPp%}SY9}(Cv9PHi?<2b_&xr>r5h@3*"
    "DJin6CaDW3W~sL_Y_0sMjwTo?s30<|Q?8qxdoH`KYAPWd>7)>syd@T_bumAm-JlLBI;FRygQ{Gt>LgdSgs3PfU!eFc+N!Cl2p#dL`Y6vI%&37JldD*(J|>eW"
    "D4>a^Ln=L~Bd)EP>nvKSL?_an7bplPhZ_GZpelc)gd#N`2C4q50w+=-4<XDb{+7EeW+`H;C$0i6sj}g$60smNi>w(VVI>wO+a=~K{w9l*^s8hbFeW1~fUGSt"
    ")2bsX_OZB_3#yMEZ7DdZj3ufd<{rWg$E+bI!X^=>Kq?ZlqokOuS20wqg(zXH^`$N<5FtacdMezj8K|nLOswOokS7zOpsLj})2INK&XwA#jVO++Rj@fIx-e0y"
    "C#*h|P!K7rldQR@f;K8Do~!em-Jt2H$0?PpC8DV**s8Uo2BiQl<f5)5GBFV<e<nmKT_jbk1gSG8B@lHf_$l(N5h4MtEv%+7sIXU}u&MzWwxrV{)vE(4=c!UD"
    "(J5ad5vKkvUn&?Vj;OsU#;TMcGplc#2qEw^A2gjPPM)Q#Vyau8L#W{v(X0=tU!_v3Bdgb?S0kjXL8Sz;&8S`_wyg&#6)3{1v8JydG#>h_hb5-1`m0x+i7?Qp"
    "c`1D^njBxH`75WKOdviQZ723Ad#Uv#x+towgt5P`%Bwq|Nhl?w|EzhlG^K7R5-6ss7OR3L*entzT&-N8MWN!RJf%aZ9IT_MgReiTm#Jx~L!)!6{i<jvdZ1si"
    "Q6`+AM6Hamo2phQ@GJVME2g8D*csp@e5{BiKqt#6DHb`ZFDJXK46eg0ZY}gAY^gCHsjC#Kd#VGpQ<+Vifu{+qqbN8ouP|pQm7jpJA1GZg94Fc)rLi!#%B{7e"
    ">@?9Z3MhfCx~T)HZ>VpmeJLxW5T?Sc#U^~Qaxt1J)Tj`mG9lrt*`M60iX`)<Ypi~&%&W_=AEsZRY_S=x504VE{-wCAm!yEI{i_VDFs2eP1|v=<Pn#L7{;yl7"
    ">ZU;_2&<qU?kFdq<0B5FIiba>1+6%!(Xs%ovowLNP$cyx$E+Hy$R&KL$uJbC<0#oFb*-SQU#b2o8lfLDt0C&3dm${TlqqMermYmI{U|Fb%cvTp{-kFi;;Y9b"
    "z^Z$wIHd&?rL07*%d9sbE+D}sx2yD_CzV+)8zTFuKdQZ?2%bu?bu7pv6r`)Fh^asz2`6%_tgPCxgQ%IHysA;Fwx*4uMXc)}?kS_M{3?N`*Q3`b<E+Q5^Q-Qw"
    "I<57h7%rBbfDoRg`==iyO{wswq9sAFE30%V#HSjV_n<(Y52>K3^RcO`JtnxSUb09ta3+l-N2mm=1|t5fgsgxjmaKQDW~{6%{2_g)daSh?GA8~egQP>MTBK2|"
    "f~noAhn`Lyn5#V~Lo)TN)+r#Xk)bvyE-GazFs+8Kmn0r5iX15=jHv~wgr!icYNnTx`KTGF=A)1)tto?|__MO7UZ}1pg02Xxtt#xRyQOBQK%{dS)~p&MlB;f|"
    "*eNijBCHLrg|-!};Hx<?Hma7g$SF3g<E^?d*D9&2j|cay(kTcgXR5EMtffS%ydlP^cqgo#ham1Oj;*hz)~e5{(k&&b<*C0Vf2+kQ3Lf;W9jH_+M<+z8i>?-|"
    "{3(90ohKBkZLe^kKoC`_04~n3@2M*y3!uX$w=3VO$EfqFudECl!XND{qNz=+pC@4`;;0cQA*^{SCMfr=GNfCkS{+!cEFCVU7BDm@ZLA8SvaR%_f1!XPL>qZ3"
    "pCu}&uAU$om#pq5Nw~=+%%q7DucnBo*eH%7>!I~2$TI_}U#wy&Q!MAR$Sks`ASQLGbgG0PZ>;3Aima)r%&8$MN~mfnIjs97POF$OVXM6|TOC8G->^Ka{;f)^"
    "IHC$CkgAHQ+^V!89w-T?h$^QiKCFT!kt8yxtFc)#SD@7=G_Xji5F~mitQb<O?U)lIJSBywk|12B?=eiN$dgGhJ0p&y#;u1S;U?~=@TI#jWTCXJ<fz~$sHaV*"
    "I4L2lGbD8=1*uslxSSR!K&=F=iL9%u6EmYIQzB&|p{hizG%1uOdmhCdPA-$Is31Hd#wbUr;GpU#lcf5t0i)L;siMB6T_-B6A}s~13?BTdc&4(aCl#NhE*cW2"
    "%BcCO%B=gPT&t!k*{TC1N+ZCb2CZAI6|9{ubDL?apQ>veP^`hP{VoQj1R}~XprkM_WG8hcpRNI|O{xSbz^;)oNUGEwO_8vaN37$lG$kgSF)3`OWhF%|p)J2G"
    "_6GSQJFW4m;iMTVmY?Puj;vj$=$@>s(I`5gBdgyc52X#MFCQ7Gv@T1kB^nVZo~$-2Nh!=Tv#d6l$uVTE(x|nmYARkOK&^)~)0mAWDxX)WAS!;WIj{+!rzTmd"
    "Zm7#7TC8RvK_(`sHZ5MOSF0DJ)F`T|<0QVZq8P6+W~))B+$EK+zniWoohthsRG@LDM<MYlM<m@NMkL21p)MM&c^TFw>Jq^&*|0eyF_c-V&#kDex2yvyJ}KX;"
    "yeNn#A1XJlF0{?7DJVg+gRT9ony6AFb*y8lYp^{hCL_GBf2^w~l&71lAu4OG$Ew+#+9}nnr>TZ81gP#V%Bk-tub=&<<td07q8WCgo+$&T^PumrgCzE(POsFf"
    "7po*Ki=<qt%C20fjEW#A2e6r~RVUi9Fd)IH<gOB@jHctMF02Bp%p=w^LZz&v`lEZS&8SkW+p|BX1TQrw)v0u;%%~EoaVV=L^07mvUZ<+4Sgm)daiLJE<|vb_"
    "Myxihs-q1p_bDT%*RXje#U5}Q@Tvr=sH!a*<0v(&NSYlcQ>BKeIIr+6^Bb$BxS$%VO|0&!K`EN5@Fr*{Ris)e44jH6S}}dC%c7AoHl2+ztso4h&$HUDF(dFL"
    "5-<ES7#(ycSSR40KqO%fKq#}U<gB?UD4FCfC@Ty!E++@8Ew8Aob0jIJI;FO(VknuWLnO(nfv0w>`X8XDJ}T;|?i2AO-7YMtrlKSzRV*Mc_@tqxz#_&ekggxB"
    "5h=TrPpSQ^Q=~yOHz53}DI}kzSRhR&1uJeT(J$Do&??6zi>iU7%^Di4p)Qk}o~44MyByRh=A*N(d?m~*$*4Lg`k8Jotfh#lJ2wU?b|t>3%b~cepQLM}H>|HA"
    "(45zx9V$gBXt6RjG%hl#v#c&8p{%~F@+rVEdLyW*<Ef^obg0s<gDo7YA1WlM)u+#<xhYsFcBx*YGqGJJBQWPJOC49DL#kw`E33M$|EMOa949WVgsihEjVc8&"
    "zN$wW5U!T2kgPncnJBiWx*r*@&8nxcdZmjV&?F_MkE|jq{2XbiS*<uI4kop#nW_;p=p{C)X{X4kwI|xFkE+b7Td4}GrKMvs#+d7<4y~Z2W~5rIimU3M{UkoD"
    "2Pnp*&8Cg0s-$M9LnW>!W2|Z^&Lr)qdm?tIj;Ft_K&eu!$(+lmBq(Vqn=NT0E+|JM?I`Ub!>5?3?kH}oi6QZ!7pFh1bgzOeHYc{D1dwj5eWq*}VjxE>=q1dl"
    "Ng#ojwIj$Jj<5zO%A}_+uoCO7>#Wip*sbU@c`)NBtgXf`8zW$?3MI@Zl^ZRpr>X)S`6w5xO(-cWmYQuX&Z1|K2(98Lk|_P5)T~9IPpj0Y0idKTi6n5KADeHh"
    "K&ap^fu!fG^RB`WKPa{*tEN^Z&?J>8VJYRTCMXxHDyDOaWF<$ea;jM~JfMvz1f<=hL##in$13Y5v?$lAaHD&uJ*f<>YOFY`ShN7Bkfg_?C9LVHZXh7A7OfgA"
    "7pbnPtRdYjftIPH*D9~9XetjJg&eP}<)IZR$f@0^O)Z)cY^+Qu6|jXi|1M;p=b&FCo2<$tl_Uo%|0lqt4ywH<d#t4&WGibaG$zn40Hyezo2z*#53lSn#HLIq"
    "M=`S;vnT|uX(*kclP9dG9;`Vb3amRR(xUk;(4?Rv`6wc&U8&zD5UdB8Qmp5wry=L9&!%K0i>!&NhoD!V0vqL{e5igTj464i+$nx3J}~7bz9Fiw^`KTHva6k}"
    "Bc&v(3?bX9m!yp{$gFlHMyQ3PQKxYxp{xF^QZVqRSgjE${wYqZ*r_P1s<D`*d8kIK8=(}f_N#-hW2PW3gP3Wma;n%a-6&Ec@+_AqcB*)(WvVYKT&f-&Hl-M<"
    "9I0)qVVpXvYOEqKB%vc9z#kkS+p6uT&?J+shOD=pN}>~t+^5GR<Ft4tK_N*fFsh!cOdWlsF0XW_H!4*q+OQ6*0VRPZD5%<`6($R?gp$vs2_>wk;3l3eyR9dz"
    "swN<%YO15CYpK(yl&m7GMkTPLAD~vM(-}vk2P(*{Kbb@$s-|}*&?%m%tE{-D)-JB45U5WQe4@80z%miA?H|V}Bds;8ksv88+p5W{jIEffApsJs1*(9nn6Hbf"
    ")TI)ukE@`occ&AnD=L^F!6-VcE2~>4&58IT%c>Bl*sKRESR=x-U=<!H!?KL3GpxF*sj9&w7$R7x&mhRBI5CH$9IVojmn%aa#jbm)ZYXf8$0buJJ|tkUyR1<t"
    "Ev#@RPn-y#ow8M|RVt~emZ-3)Hm6>zA*%JR+c3bTg)dpE_^gtt->NLD4i&zxeJZA{sv=q>vy1UBF059qn<<2Z3^7iqSEHOGl&DcDaUra$5GR+dj;xBDOf0XQ"
    "3#bV#p{hiuRj>Z2H6!k-^)NFiY^_7Gho;l1UNv>D->grp%&haP5S%+M2CaP^K&QJX+N8~^)h%zJDy4C+TqlPnGpng6Pa_$vJ+D9{E~;3qdaTbW0I5KpZJ}VP"
    "4XiXN5UuK<6B`bwaIB;%dKEP!0i`G@&nVxlaVQX~J|^TQ2COissi{9PoTrnk{Ht{)Bdm+9<Eap=ekqTbyQjMuF(}!vWvjR&S0ah7xu=k>bEZwCb*SdAC8qkD"
    "(5Y#ylcYH)Nh2PhwWwC9rl+T?0VRJW1*+YtcQ4(nWD@<SQLvGyQLHzss+RyEi>k(|uBZ^Jt|N`49I2qJk*rUxys2xV8m)(<SSVvC`l$i4wH(nfz$vDwGPR7T"
    "0H=$lLaa=r2(5=Lud3^;#Hr$`*C>FiE*rw7(ybdQ4Xf5EP^50G#H!z<aV<V7U##OMQL3dT<SD`^?xn;kdnPrc#i<P`EhXEkm8z~Kg{YIOE~E#kpdZnlEGA;4"
    "&a#Q0)gb;PDJ-0;8muU)Br3KkccCaJg{+M!o~axtgDC5ygDL5x2r=FwC941|Y$(R7f~uz(R<78f$1akrc_@!1!zddi4y~~!9H`l?`yALPxu}Vzh$Nb*%Ck13"
    "=&KAWBe1R-Kcy#^N~z7PXry|lMkZD-SE$P#4J~J=7oAHn$E-P>050H!l&V`PF0IP3$fS2Et|TL<6t7vWZ6&rLh$*rtb*$Ag#3d3To+1XMl&0mY>MC%gFE72Q"
    "_^fKIL>yQg)Tbe>MzoVCqo8%IyQ-BaCmqkQ#i!FP&a2C*87aiDLL(KeKr}9^tgHSY@F*@SbD$(6_b5FkRIt*eTO@m@Td(Oa-6)}>j;!6Pl&mJ7*rUs_4WP-Z"
    "pq;9qvZ8h`>#db2At%<V$*fzeHKUmyH?U=(DXo^MB`@cvza|{5WhU8`XRD2`&?49-7pm%~1|}mcJ*D5Q2dRmyDy!J2TdFjoWvCUcV63sI+$6`W0wJWVeyXdi"
    "kfvNL7n+i#0jMmg!mOel(xrW_ud0oZ(W|(s>ne?-xFz2wKCMQl#jDC4U#BgpSFWq4I;@i^e60nlTqqeSFdd#F9V&;aUZZcJXDJP=zbTfhl&r0$mL6Cw2&m{K"
    "1*C8!k|jW!z9=uId8oChR4U=BRIF(ux}~0>lBifHUn%~q6{hK|$sYl!xg2|->8KYbt*z0kPpPV^?Wi{-2c|`=v#fWpo+G2H&8dv9;T9w?X{el}kE;(Q_pjfi"
    "qM+U@Xda~<4JZh#qbhK$X((kNwWD((t*TM3>nlkrh^W@3aia|*C#ZC*R;uZgsj4oiil=rkY$DI4nX|N`FRQ??cdGZMFRf{*2_z`3!mIoz`>c8?fU8p^{jsX8"
    "Vj}yjhOCCH^d{LUsjYIX0H-9Tha9>k->u3XbT9F$Dk(>-*BOVHEu+bt53vU&<0z6CZl;2)j48$<%_(m%F(yDLimMGWd#RqQ;3YvP<)C=1ldMrGRIC^x5GgDw"
    "c(2Ns+a=5>i>s5Uk0@iLMV)0PN+k)Zt0coPcpAy9X($va?-`~p>a7JRI;<$PJSlatCMxrz2&l*?t+6?zE-yKzWUA(@gr&!+SQ1mOEGh=9QK<5#XrjF?evtev"
    "A*_?B&oFnQc%+N0h^bSm8>^zF9j*J9E1}&eORV`Gd8&%6E37xHDX0aka-qwsdMqETO{{pa{Hw>P0j095v#j&1L!zuHw51%cvZhg_P9@nWXeSyd?4*3Gc_KS3"
    "Z6Z`Ajwwwgd8<$+9<lf)Js`3s!6+Z8ai(ObJss_*gQ#;DcBq~(_MIE6Y_RGTE~T-e6(#7T_Ny7K51z-SDl$DM*eIl|5G;PLBOxBDC@03O!L6YlF_+u4@tq~7"
    "G9^8v=BczZIjzvAJFFzEB^X97nI^QITCRn#lBJ(2>@`#=u&i9HVXNh)@EHTFCnvJ2V<T-Kv8sxz87VC&NvV=3`Jf{lY^M#Z*Q}tNW+>L6g{vm5xSZmk@~O6@"
    "RjK*0hNA`~e=u(;b11(ij56G?hO02LGb){)pRakWAgoL$hO9`cYpK62WvBkDF0D$c@21Kn6EE(k8X~=_CMspB1RmlfF(zNErn2d*1+B}h%AnDoU?sXQEFWPj"
    "DIP7WK_wBWZ>+hav@G7IK&c(3)2d0R!m8RQ86LEztSF49bf8_V@hm4X=`7DE&Z*k09I2+PWU3o5btz@6h$Va}K`L@ENig6WPby8QL8?(SuNoJq*{@?Re=kWX"
    "nX3dbWGU<=?4Y})MXK1US*K5!^{eTq7p#(>a;5Dm>a4D)ZKuzvcNJAC;G#MpGOU5E^%$40uc%e0;V@pSi>!Vp7OaA!zbss-q#)0%=$}3<MX0!zq9{e4O|m1b"
    "DXo8`BBdCuub^wD=^zZOD<z+$`68l@cr^U1wJa2>3#u}whO7y#)SSep+cB0TR3yx!-ll>nrmS`^QXud!A|dmk2q-1AN~wY<;Wd^V{E;sqbgcO*XR6+)^dvr{"
    "lb*vB-XU8hXt8E7!!T&6^{6hZKBQwPe5u7Q&!wBA>LX{Xn5RfFC#~(Qj}0`f<en%jR3i14a<CS#-Z0=CgDfShCaHTUX(!OC{;LhF44@3H8!6JN2OoVcDzWUW"
    "52{qB?JBjY#Hf#`5*ZGmh#YIJZmWf;kD&snRWZdT2PLmE-K_B>4K6z=`X?44^sP9rII9n-93)RA#Fk~PC@6U$svlz}NvA}l&n5(|-l|t8vLyPaV>HjG<|YuV"
    "c_CP-`W<(rNGUC+-mvnj9H{@QoUPxWNg^pQ;H<8y79v)qRV0_Mjid&rAgC0q0jvU~9GZWq9j$k)KA@E$7_$>8XDYua-zbVQU^3dE1*r5U<((O=Ql4d<*&Spl"
    "t*Bb9GpB7cMy495Od_W&CL#zWHmQQE=&aqV#VYwJ&@d;ESsMKxx}bQh*rX?}UaU2!YN&y$o2+oK@vTfQHLYbS;w{1>FQDlhX{kpgaikKjcBzD<LMF_m{2ZYq"
    "2%=S^;Uk}*&nJ|nnXEV^7%~x`RI7@xbR~nRUM^FkjH09`tfz~pgPkU@btoyVJtX8O9h>!}=q|h>GOm7^p`{NcDUKqa=&RGLfv=e)POO|K1RK5~yeNAgeXH!S"
    "IGyq*>#De_fvCWwv?tje@f;wm+N@5V%bo<Pq$Q@Kk1@!pIH`jqm5;`b#w?Siv#iCXz@(rjxTy*l5~!`Lo2)FN5T%_m{jUV9W~mk}#w7151*jFMO|TNFm9V_2"
    "A2cVVrl=|)-<`}UrzIb(Kdae}+a*7(x*q$mleA{5+9`Cbg0HP80i+$M9HSf|gQdBzcb8`^GbvT2HZOXtK&+@NStR+WBrv(B)2Oqkm8rrl1*s*l#i~20Bccti"
    "Tcvv^>8g{gjjTbW45@-2?5UEe>LpR2)+ITp=A;oTTBdZPL8fw~i=x^jUaia;Z>cFILMQ<#o2lm`Z=avDps3g<za5<}D<;&bmM-k2jjH{kL?nSEqou4UQ>l-r"
    "y{u^=)ufyy^PZJ2<*q`eXC_K0K^zgKTc2Sot|!!~$Ep>jXDVART{AAJJgi<Z@uA}=LMB%vCb35^iYE`7qcF#%E2*TTQXvej$0$s#R;i{9cc{;(N35!-W~@V{"
    "D4%Yq_pTeNwy25{sVIM@uapX<nwlD`rl+2%%r0}Ruq7ig<)ziBAQ<nc5Um2O5VYPc?xd2a?I>xao~ePb6DEJGn<ap#X{QP(x2o47F(LRQ{h<pawk<TQ_Yh$x"
    "qACBYTp^yN3my|BjI@lU0j)<Q+^3tU7N%&XRvbE&lc_x+Sfh6<im8evQ!aC;^r^(EJE;REP@%7;60LO{1ErL#!WTxORIxcOb0)8-!l?_a*sT_-2Cb-quAfsV"
    "(5l|3MI?Y0VYX1Ge;RHrmaOU}Mk%Zqu^EM|^qxkn2C5UO03359$Ru^BucW`KHYgJxOr{X3Ii*ywFtO1pzA0EK(yA~ermQur2qs>YDy$Kt#-2GH2N{T~&LhdJ"
    ")hL;z{;Y(aqop>a8lb7H5vTd3iJRjuU!|9s^{CpWg{T^+BCKAk%_%r84yi&VcCM)?z$Y0b)GbG>3#F;18X9Y>L8|d6fFz$FP%*it=Ba|HuPDK+6PVbXr6s(t"
    "WF{x4Nu*w%x1|}XhptANSgJT2<|xw`G9llrNF|A?tEU&O!6e|QEiBoteyTa7@vJtfP_6$ZJFB{-yeWIE^BQO+TdVM{*0IZ}ORNGhCzi#n`KGZX(yVVRpDuT-"
    "hOr5#MJYF}lAFz=93-Z&{}_Iyi=6QoLaB%=zc4f@5+x!i&#+gdha{mS9<5!d_#w=x602abP#Z|36E75}4;<|(TPY7Ex+$QfMkbRe)GebT^Cej@kfbdf1THwQ"
    "ca)2)1E~t4$fKSvys0Iv(WKy)<g6?wQ!P0lS}MIH#;GEtAS&3b5v-o3?ydH!EFcA}=qM1XG^vT48y8P7F03RN!X5}H#H*mG)vbu6wy1I_BCWrt-K&MGv?#G8"
    "5vzf$xh9^LHY0B;!K<yN=BM(kORRsWl^qVK4y?$lxhVdsp^&>EN3Xjc1eB<;W~YK8f~>=<)~?+nS)#BcyRosYT&M~l#HyaD<D~+seV?i%lB{*4Zz3Bhp(^^Y"
    "=P3!OB(Z%eV5}l3WUPFuDkpQS;35XK)*`bidMp<vC8(V+iz#p_@2oEq53GwHQLpB(Z6L;|^Pl9aUamN>-6aL91gtKdqA5r#r>xVe%dDv-v8h$5shRht0j`^%"
    "XCh{*>Z+NcajBi5?y#q;{V05@2be&ukgM3L9H>*LTPh2n45Qj8<g8JsfG~zBN~}bw!>l<U4XZt>EGHuz8MGy>gsAnS@30B2j3~J&;VB#`P9(7>{iE`&L8$?v"
    "wkb&{TOkLfsIJ*4_N9&~U?eIiAEdIV53hbQAucE(kD#{_i6Dog7NnM_(5F%)uPCLhnIpifVkzaV*sVLKps0?fh$1hkx1qJ8uOJ|;6|Lc}dXust>>&3htem%{"
    "BB)WEc`1e|a;V^`P$v5#CM}mBL#vK}TBp^Z7_Q%+y{a4|=d2(j#3ryY>zgvI5v9GNE+-5qCo5MFA1*trlB!jhl`8t7vZ75T=ClVJi>z9!I<2Q6^r<5mpD4nt"
    "%qCN)uB*baXsbLVgDMN46{$+91gR*fW~@J{<)tJiR-s3&rXt*vDH@eBQK-|bQ5cb|pRNEU8>q^#nI=yfwkV6O8>h`M+N`Xef1q71j4Fe!J|=~#`>#r|p`Qh%"
    "WH2nO_#BI=$f+hOvMMjIU7=m8h$$khKCHkok)mp+{Hd&|hpa{^q$Mk$OQlgEE+aj#_o}0%A0X4DqN>TCW+1Mu<|NlB0IeD+!>n?uH7_nJsUv8!DJuOaL9ZaN"
    "XQ#I%`l?YWzoen8UndN$KCX8tsU(o8=A%C)ys+(~$EDXOZ79Vj<f{Iu^QoVn5gxxJJ*gb3My!)9q^pmx91#pGIH*CaqpY7N$gFXsDy(0pQz@jVS*YNbIH}{R"
    "Ml28{`JTk7DKg8i+OCGGouPIogsms4Tp^6Fi>zBA*PUvMlOb#-d987(zb5mkjj7KsxuI9AEw2l*>!A9oKQ>FObf=!Hej_lbP#o2$X(`F6`l}PCjHtD+k*p~x"
    "vZ-*7E~y+N@hBv$btq&gc&0U~G94K+j;ll@jImR$Wh&{kP$>YcSt-tvgeHZlGBN0-jU`pB?3UE2>9NnQaI3(cA}YJAmMC4F$E&ibZLGzk$tDb$JSv)~y)00t"
    "5v`3ScqlL+Agp5^Q?NCwzn4L$NvSQT*&TZ+^Qgrv?I?jHoUB41CMa>L-YqgDtERW6(X4%(#Hos?ajD^|swpw7{j0O6)-7Erc&sa|->MO;n3~ckR;Uju&8cM|"
    "p(p#RPplBFX)m#;t*r7fcc4)p<gBKtTCX88voJR(kug#!uAclAfvSwAwkrE4{3<dcTp?c_MyDjNgE43?<E+sgPbI}DZL5E(Hz$LrN1phqRT{4{_N7xD4k@Ll"
    "m7Lp{N2@lKJ0_*3n5<+ZA2b{=Mktgm0w`dgF)e4DN+TqxP$(B7TBy=9N~Oe=xv1BhkE$V??l4)bVxEwxeW({4B&Z*%N}XmN^|ni_d8_Rs2&TxY8>n)rxv4NR"
    "ud6#F-Xz1VGpFVxT%1CxA}MU3nX6}<&m`5Um?g}t;VXuuIH?Y(@F`(2_pGd(3MQAOdal%@M=AO*&m-!q1)@wDm8p6zzA$5{k|Js^K`5=OG@g^CeXC3_G%&2A"
    "1TLK}AQ_{m?<n~w$*cpgWUJb&v8+O)#jGbSp0Qu1Xr-ekJFLH=izxrA60F)K5~z5mDW{sDx2ZX**q%(GkEmWTI<2)SG$x{}Tdd8i4<iOKk)Bg5MXEBWH7+`?"
    "=Oh%XS0!Sk7bjUX3L+9Hqpd-x5h(T~yt5%BP%zxAvZu!?XsnE<H6{S9^|AdIN2n&PajI&lMk(X11FR{nr5V$n604^&KqwBZ#W8XsSEk9J*(iIgQlh7*XeS;i"
    "c`gyHou&DxTC?*t`X|_>)+qa{5vfh2gsf_;o2ZGYza!TwK_+)9->8qIk*VFXHK^95GOEO-Tp?Alg)`kICa~M6{wTzw#UMhd<DDa_4=J1_H>6yl&aB}rgRaG_"
    "$)DmQ#wZ6UjjACktE@{XESRdP&!D=oQ7PCVA+Xh}&ZIpj)vK=~v9aX_eX1EG&#>b)k|>p{A*{hDAu_w7ZLD*s8LN_|&Z0LmdMF&7QI4;xYNscn%Cn^@f*HfD"
    "ET$zOR4A^j)vO+>mM@$n?W@|EORC%{nyP~=wWp%2;HjUh+N^`F=ATT3R<PeD1dRY7rYF&<!>Kf?{-YzSrksE$Os$Ws%q}k`sj7A;h^#23$*h&7+aL(GIjRpR"
    "R;#V287dbrYqBk;-lqPr_@pp1NFs}+Sgm|2iKv#VKe3^xpQ(SSLak7xK&XVQM<@oYpsBj59;%u#hb(X}9wqA}i5d~2Pph({aGxZgrzEhb&?!+Ly{HHzKrpzh"
    "1S6&?hAL_&hceovD-9l{0k5hscN+$-2&gly?=k+b0ICuRH>$FzL#??oiXlR+g{(fP87XF^HnNebA}K?yo|6Nm9IPLuN2nsJH8gN3xU0jg=c%@qEGUUBL#)3q"
    "YbJTDNGHp$y{jc6*dVo>9jD5u38ZSMr<He=E-AhsrmzsB2p8HN*QgIM=cR@vqpY^57@2ybnx$&AX{5O+87hDpV<79Ly)6DCAF8}C_NlNY2Pt@~wy^LZo-IHq"
    "tgLFG-6t5Pys3jL>?jYeJEOp<b*urZ8K@R6m8*>!d8ZYoKB(%UmY&TZJ{aU6A*nH_d!^_r*CV8(^`rr+$th8)eXI>C1*&kS;;dvP|By?pqo+R-xEr9JpQw$k"
    "WvuNZU93K>iX4_R=&7$Lt*Yy*H6r?_@36P4Q!P82lpcJm`KzR)@2o+r&oZZ~ktols<EQ4SU8&M6b*Jnq0;ho|@T|<HQ>%g|&M^O}?yM)N!mLuF!=^B;gC>zF"
    "ZYx{}R;e#2@RJ!a0G4{9Xe#(8A+G7F)h3xOvMA%8&m-}uE2?3r2QFQtqo_zGK$oPJRwk*XwyqYkIjf(fp)BYs@1?b=1*bcxX(g7ZH6qL<&LZBX+bAQeZZVm#"
    "RU4YCB_t)L8L0%NE~uKK#jNYA<Ei$nxEu&3hZIGwd@A}C)~8LV?We%3W+LXQ&8HHvOs&f>=c-#7sIii(=qc(SVxW^KW}#cAKd2TdRjL84PbL(p?x^IciK@RX"
    ")}bjAs-xd06qxfTRV8$(SSc2(_N+=M@vIFjIH++j@F>8kSd_XVT^K~Ch9gRv%&1~1tSI*>qNcK@V<V|36RkcdHmMJ(hpR9wnxz(*HLd=pBp|UJ(yW#+1fYki"
    "d82o$G$UlL^)MW*8X<8lps8)DJFJ?KL9TuooT@~qelR>Qo*r7Q@~B6s7nBUHLaN#*jwXsAX&B|O^RSYpTp_k4xg-G|h^x9JJSIIQxu?OLua+3FA|W^<YM_cB"
    "(JG~}gepiS1un`U1g&AISuZ^<rKmbBtEobw%qgj_D6N1b-KEnf+pEblFseo=BcSA{RjJt}n4>P5S)r+}P$hM%*{e1vbRa6JI4Sh0B^`~W*{egV_aH(uH>?pU"
    "Wvf0LyD73OqpUBeo3X2+RjBDDIV1k6LnLk~wyb0)voCC&2OaRJEit^LlCI+@*rYlrMXZ7)L70j%yQX|29;wHy|EYd4)u+j+b|juDajcCf9~4g~6|exbhA#c2"
    "U9pFziL6GS7^Ms-ekXmd=%yo{!kzA{;3$!=MJ3fM44guv95Gxf1Q(Vlohhaxi6$JZd!28k^ciNUCNRUS0IP8vUMfQ-p05U=?WHcPN~v$H7#mY7TOn5^urgS#"
    "l^J;;!6@jfQY8~B465*~0<6EQ^ru25<t8bSCafu>|Ejd3iWq~el&s09pfE}y%cte6XP_9Jx2f(daU~e4x2f_dLL+P{)TrC58>(lYL>#6hk0=VNBcidUyeP(@"
    "2d%)R0;ff%T`$5PrzJ@vo+iSn=cM(h@uw;%*sKz)<eJSR-K$HYg)YmgKdjp>eymk2You!>d#KPa@hIV|FtMyMGA4Maud1@FR;mmaX{qn1Qy<YFeyq4AQm=3{"
    "qm~@2jjQn}A1I)!ex~*&|ExW%rKWwU%cR+xRw{=j#*W&nLLa}PtD_qx@Tiz1EiNAxEF{=0!zv3XhAl6zMW_~sS}3fjMXaMRQ>@df&ZM=XpeQIF$Te;txGoN)"
    "mmSTkF)7d}P#o&4q%7&I<*DPS&n7UeZL5SX`l)X&HYx0@$*fkf2p#z&$}Xj<`=&js91+VZ4VYl2X&4%-F)yR56(=$%94RI+6(~O;S}9s1lqK}6NU85GAgIf#"
    "qooa|->ML?%8;TAXq$yJ5Fxm*sh5+iOs`C&%rD`l0<S?aizrvA3nw+LHmAX)nW`)$VXCPlud0Euh_g;AU8%;OcqtvKmL&$O$s0&1e<#(gYbkg#IH&+5h9}vr"
    "JD+4Gj4GR|qM4zptf$+jdZs(4l&dK%)hT_f1+Z}<5vgUR3nrr<@2u=F6{PB^qpX*u$0_isuQ1gqkSeOLg(X+16Q(z<eW=$cjkKz)69*iqH7LQPPO7UaD3oci"
    "IH`0cRjDd3wj30!tSsE7k(q`k60Eq5+9yt@(W||zbg8_mB%qY6UZ-F(&@rm22c_*Lx2?6CznF6`)FnM1KC3tvN2J!S9HEgYccVis4X9zQ;;D$Mn4?vy4Ip};"
    "$s84?|C`z*?jeV&gC%&STBKd4E+;vyo}tPwPbE$%tR!+O4Y3TVMH{iF0<BJ|^rTUcBB@Oug(|x!)0j7*Ul{N%yqbR;jW72lnX3?~&n&;Oex>~;Rw~@7MXsl$"
    "=B%C-Fr;pxTc$ymT_WQsf~X=QjwE-V->NmMZIdprQm446u&3sqVy4)pYqSxk+^hhs<s>7lW~%VA)g>CMm7sqo#3b^ka2+C`@2~!y#~}(Ta;(p&ohHR1Nt79?"
    "uN(2I;ij`7oTnYIKdCaTSEB{0nIm->lcVgY60Ghh{i=kl>l?!<0x7sBIVUtOETr43Kdd__kFP<mUn;e$n5vsEN~Er;9j4QuGOEY0m#oJkDy*X*Y^;zkudLKC"
    "7_FzIa;48Dha_j8i>CS*EUH<Y?Wu37?HX*W5hX;dte;vXq9+q6`KD1Qx+x;98!Yu9F(|Gl+ofNr<S<XC4I~z-Qz*otWS?O(ETbAJP_CM#)1D-$FsIcfZ82)5"
    "Dy9dV#;Fn?)T>P>Zm(>q(yLG?o~_a(=cPm^LZrE`vW3eg*sQZGim1M#6d}N?cPRL%f2_Ema;rcoLZk?x&@8|hr6`G~2(VN#bEh08yrmze7AlFX9IRHUk}1(A"
    "FsUZ2Or6fBdn@#wkfQ~u4JVbYv#F*g5vimv0I=jGHlVC5T$cl=-Kk+Hz#H(W<D{k&9;i8>(IHAKpQbn-<Df~bKdsED&nOJ0WUK%mKcKFuE34hCktnFFgepR<"
    "I;hXB38n*{LNrN~Oew%9rY5;4N~}XF@Ty;_lpt-dm#MChn5*s~e<*LGwWyh*(W^-(KBo*G4Xk4+lrW_x&>a*Rs38s^I;BA<=qy$y4I}NTi>L#qvLKf&i6v$("
    "ogqT1>><=IJ*q^l+$^LchM~!<r7B{nov1#oZL4r2!KwEqLaEaxY$?#Ewy^W6j;hBg;v@>J)*BHk`Jja<oCtBOb}9I*2{8_=!zoIzf~0&c-l3u-U#Lj9C9SR~"
    "kf0hchpaNKN~~V2)gW81_$S1s(x}-Vs-)Jip)vR^UnGhqD;!9ud8r8`aVT7@OCz<YF)073PaxH((zD8`mmk2b<0FC{B(XUtL#<IMzA4PGcON@2B_I2&?XwT6"
    "UaVKF!YGWXl&W?q@+f{NC9ZR+0;jDb87-%&KB2TGsjVBMJd;HxUL^ae@huOjX(r*UhN{q@!5JnfvZw|$j2=R)C8oTq<{efcBrRGe)SSd0f}P)<%&KjyZzwdY"
    "L#?zUGAZ1w|1SruzNwz89;{iX9H-^0MJ4Gp)+mgqE31X8P^6bLFtRJAuP9|Jekp3Dd?kgdPpu@b-Y=yjk*Ob{#;p3O1gmGNA*>3n^{Iy_T&duyGp)2P5VNGO"
    "_$6p4ele~TnJ0H7J{YB}+N`3kk|_@;S1RqGfG`v$ktrrEda4nf%c$(E>8AFoIWa)7SD;6%^Qp)s$TEemu&R-)ODFuR)~bE67Ofbc&8;<{ovi&RNiF27CaZxR"
    "cPUz_%_w`RJ*q0C#4wGZ*`?=|Iv7{0b|i%>j-g<!lOM#X*Q|oFg`Ops61Cu+VJgk3xgl|>iy$VP#H&@Su`XJyz@wm@121$i$}s+^_Z);A0;|rbi6GIPW}qRe"
    "QzcrbGAa!*oGmS)pRA{^AE0+MjI6LIimLFo+OQm|do&v-lP4V})2byYQ>vz}Qm6SH_9)3EF0HVzek|lL)FJe$r!Y~f=odQ}4<rJpt*m>lg{&U7UL69g0Iw~q"
    "Mv?=t3MwKfucOf>Sgcv6XRC**QK1(!k1AiR*0l7d-z3$jX{^w!(4Io5(kR`i*(8uB3Z=d#!Y!~Vqp(G%6(xeKuB^T%ji_TI_AimEMymX*D=BU%(k1vXX(H1g"
    "siotn!>mZDnyI&-^e>wq{3=o*Q>xvZn5kQ=+Nen=Ix$2Y$0uJSqO9Dg;2qeiEGC~N<*kw>rlor;wXAn1XR6_+VXMn4+%Q+A#3<r5@T_mIvLqv|0kD><>@W7J"
    "Q#P9}>8#PDc_|_&kgLL~D4c~Tl_(FZ<Dr2n`Kwl=z@~Goi!6_;|0YSSim93*L9IfopQti2VW>~1*eIQ*ULm0}!mK(a_^ytqrL6F%5irD{SRyf~;tMIKOfTN7"
    "L#scmt0ROVTPaW}-l;quNv>NaFD2Wo0Wwl5k)%_r{HwVj*&m*yiK=cXmbCCFxFLR{fFyb;Ba{l8CMUtOhoR4`$E!6gm?Pq>)+Z1kDW_$qk0~RW^r`G95Uiu1"
    "t}wqN?IzW!{;6g&s4$zTo2%8V3#xCSXDKc$4<tM&FD5x8fT?dWi!2HwC85GEktcMV5h`e`R<1=ZZzwse^DSX4YN!Gtj-;R-g{+XJSg4{X#3bUWz8Y_-P$!Qw"
    "RVSINdm8d660Ml3At4MXG$qZa)u|gXrkGW%Y%kcX6em}*+^k8b^e12+6{%;d7%;e{(IZ>3RIHz@LM#%nCat8UZ=rP}S}A-cKB~g1<ezq_aj2fFH!)(K7ch4j"
    "FR7I((yI8SY^ejMOs!@p-6eah3M8#28>Dz80IVh`g(&x>1*&&20H{c+d7FbKSF3?3IUtlOET{P;yCWc~RwTNrYN<0Lm8Z%vSS%MQohgo&<E*w6YN!$~0jwk_"
    "TcVt*8=JB(m8HWVS*1^|`K;M2U92ghdabjrMJ<1-z$J|&ZL91j`l_R>UZ~x!E{%Pn`>3TEFQs@fo~U4^{jAv{BC(6CES#?;H6C!OK&`&5ODjmKudC9lsVPGt"
    "g`rF^6(wVv`mGNr)+Gh39x%r&hN@4kmZJk5Q#1IkZYM=5-Jz<d)Tf2Ar>&M9rmPSsvZC4<>#%;R5-;YcxT`ZLT_*IYNhv?6V6wItFs)%3<*O>KWUSP&Q<@{L"
    "=&Z`9`>5@&>nY5p<EySFttlR;NGC@ow<HxL^sCt^WGnzESE%W%ji@m+J1w58LYp_HAFe;Fshp6qYM1`3S)&mt3MXl)*eY15<En!y6(LV9hpS8?Cb9jo#xLe2"
    "*)i8K3#~?-(xrAJt{@z+I;<C~>Z%i{x~T4^Bd6A`&ZiZru^F7IkENKX1ge;+oh6X0c&iGmiY7uIrLUDGU8qO0#i66AQY!<W_pGL-ps7T#z99OrpsG?SG_8uS"
    "MXU`ZTBeq&x229To~-{Nza#gl7N9gJ6sIw%B{8P0Z>!6yE~hcA1SsJtXRL1_`KRX|xF<uc(k0cSLn+fM`X>^ikfGuve5Y|812RXbN1y7TDI^(?)~xTW@u-ND"
    "Sg>ZS5vEBgDyvv5eJ-;o(uqW=n5X0<)u|sct)%=Z2%cZ5fF3I;TeIe=`>OA-MW*Ynxt0U1e6L2cuqqED&a6PH@~K27GNq-Zh9Wqp4I%oeBB<mh2PP^h4zi@N"
    "OsVFq8Zs;-oTMSEmZ!U{JtgC;OChKzbE{?{WhLFJkSgh?+!<q=%pOFfRw<z(AF}2!Dy``%Pa{yNJ+9)Zr>lFO`>VXD_NQd8Tozj?Bdil7gsgU~&KuvXb+lWl"
    "0i-Xi{3&y(WvLD&b}+B3{j9j7W~`U1cdTYDy&<Kp5RPdmWU4f-!>Qn*_^dpiR47@daH<+9m8=9LQ74kAV6kr=?joeCPcN>er712b<fxIX&ZrnC+N>=naIDoK"
    "x}#sM-6|@bO{`|4QXD&@#jNZsx2iXwe6Ay?jIiCPPBG4`)}(KrHJDMXjwZgT%qoGX4yl5sL8D1485_o{$R&iNK`E4_C9I~VjwEO$xSTPoE~ve$*(EWa&?qA&"
    "=cz5I0jhDVFRZ2__9(!sFr(?S<sZVWP^s9d(5)`7W*$bV4kaS2swv*8+pIOMC#;yPXQT$J?yQ2PCaMi3{G~yxEU50Lc`EX%xuLA9|D`youdE9r7NvEju&Q4z"
    "VXWw?600S$pQf!JIIWhb-ktxc%P6QS9VgJGuBGsx_N_)Dd#K8+L8#5L0;sMe_9WJyH>yjhYN$o9SRnByZzSm`1FBRXj<fosA*pLBm8mBd<Cw>!*sA2IiJT{-"
    "Wh&h$gRBN5ks2r{?wbg&p_=5WX`fuIXR0f&oFQ%~7b)+l7Axi?V5ZL~R+vJnJt?f6X{_ll%pfKxy)G)GRw|$%7^vnS4zutnmLT~l3oNm&&Z6lryrc@I5-@15"
    "|C@cOz?lQ9BcME-4z1ItNTaT(0IWA2_%7M17p0dcyC?pty{u@Yh9M0gw=OuODkuu8Zy6FKt)ogPHXxrZO{Y4kC?+1Q`>CO(@T6v`FC4`n`KVs0ZJsD0kfy?{"
    "B(4Cf2&hykO)L{CcBM2bHl@WVEv{82sH;;hHmbHL38mYsIw}~ZWgknWRv@vj1SbC-o2<B|>ZxBd&a4QgexZ3NUaStS$tCWqzpAJyDJ!+4j3kw;nke!xa;-n8"
    "PN*WN1uu`K0;rc9L#2xyf~V=MP^g@$>#Xdi7OTXnPNl&tR3}p=ohRC>zbEddKd|&Ed#6{O!6?D0Z!USL;H-V2yR6SC8Kd?o=!MLtV6C<&;iXNgBC75vsw)tx"
    ")+Ldu_@ry7)*qy-C9Ni;>8x(6b0)zV(I~*LcqSaMIjpIyyrO@u=p)~#vm?>0(4Y4wV<Z}@x2OiH3abUGcp^V1T%;eGL?Y=gV5&u_m8u%6ZLOA}38#CXtR>i}"
    "#Hd-FSRg+w9kpex+oj8};HjCa)TCXkm#WII9H;oAzAkmJiL75HU8<#@nydq?E3CmN`ze5<Z>Rw*1Ff~NL!9oYNT_9^)~M2`=A?ukE~N&qF(B?MZK!9M9w$?*"
    "x+kbE1u0dm*sQN9qo4Gv4j~q?(<Upm4Xkdbm91c~;-#Ia;;OT(l9m%LQ<|Y5Lak|<51$MtU#jP%w5^{hhbUMoWhxz~>#La&*R!c00IYT-4IxpizpF)|pr4?x"
    "z9+n&?yQri^`SqlsimW*iK=p}3Zf9AXRQ&eNFiS-E3ZSS)TfUepBC^flqs#L-Kegj_@+N8#v=W$N~n@4`kzLpfF7qZ<}5|6nWreMc&Y*~qA543{H?pNelO{)"
    "!z~Ofhov8!52$6N#wjqYE2(HC-6veE@2HJ45*}wTtEO_O6)bY5RVZ;O{j05|pdihrBCD*Yw5A^@*()d;4W2Kks}vU-f-PU26C?Giq$vKMgdqH|FDGIh!YQ||"
    "!Y4DPXQt37O02smIi{{C1+GD<q$oqGPNi=lA1>^m6QbRwD5{L5W2dDUz982h0H=7Xu&rAqbEpX@ccfaV-K=k{#H6XLY9<<{=rP8q3?<y5ysBxaFsO|v0i@<1"
    "-=@ze5GjAEUaT24JShCCRjmH3W~@A>3L?lU;;NdcwyL<E5~Q%Fu&azHJ0^G}QW+GfZzzqUHn8%sIjplNOR>lmrl<*{tgN*t^bhT&cc=EBNURYlG^Py~q^82I"
    "j;IN%*RT*Cx~#aR@umkU{Hq_I`>3t6Zm41@vL+X)37RpZqnFgBx-hLI)Fb#Q*{?G(RHz0p0Vs#64G{dNTB^CM^{byDZ>E(nTqV<^q#Vg3OcRkM5wK+@sVw&#"
    "EUc_0nS{lwnJG%Cohoajf)~!FbRoE`uO#{?KB>+o$fba+%q48EN~}(&&aG-Hd8#%i^d@N{2qcuMd8*y2a-m$7#3{)kZ=@|H1+1SSkgRGZsvu{m(WMlxVyq;o"
    "haq4dpsS~=XtHQ2%d4NWnjoYukeP9p1hFK%I5g|1SFATBC@l4<La7`j*(lx}eJZ6QW+}2P-lsCO!6?x$sU)MO>@T?+BBN6&(V=K6j3`hkoT$|>Z5~^nJhW}B"
    "g(&bSo2wwHSEya2)2tMyf2=bykf@n2N}|=MhBO4N&?bQ-tEJ5tajX<BRIE9lCnfSJ46G_4z^n}*7%3pCdZ>dXQK*!s?kCczIxNm3&neL=0IDjj=OCmom!~Bh"
    "wJ6$=2B$bIAsCJxtEo{a)TQ|lUL?ONl&T%9tf*uk8#8jF#Hj|Y4=@Nc$ukD1u&KBV1t2~sL8*r=R;unOOP~U+S0+`o5U>udmZ(lF1|#*XF(cI_(j?b0K_lL)"
    "Zz}~dDy^6y!K_QDkgV}26Rhd0uB=lfv85QXOfkZvA(_sq|1nyny&Qrnt|_ah)u}bG8LOkL$EoD38z>U4qNpmZq9-IIQ?fv(1D5k71}-+SHzo8ao+)Ik&n4cg"
    "j-0BT8!6)_oP}>O>ZRSOTBxn5Gp(zrKqitMDI?RXR4EZ8xu^=QCnXOhN;H3_R3M0}C!z4Ei4Iz*+^nRpQyV3$3acL}?kPW}IWYn%B_u+vZletnqN%j1vZLXt"
    "lPkHal_^=Rz%!V)2QHGKR4NZ8V6A<r2q#0awJ94TS0qs@xF1rgxTILDxF<z49jlwG?I|Cr_Ngy0jwwc<MYicL!K^|j2&V5U#i^~O!=>91WuHl`(Ww=%wJ{Da"
    "?5V@0{3-}2>zK!@s-4xPh^!^9GbI)+tte2Rg)$VbD6F<K=A^Nq`=hI-Go{d>ex@TcS0d^&nyPdt^)zU$4k=Hk(kLUNsV4s~#;jr|=pd)56(&2Zd9XF6{VKhf"
    "rmVlL${${(*{MUM2rXVE7$!Wa+NyOVyCr}zG$_EXm8^m!2_8<eRjg*H&onC?|0o-#oUFE_E~{9o$f=pDqp@A8KPgY12`=|Aq$C%t(xeQhMiy!)4W||@ZYnA$"
    "wx(mJASj8nM6)HRXeGQZRH&)63#`p6KP?tE{;?e*y{wNe#;B>RL#s3?6Qk0gMXbChbDt}yJS!t8gRz6Lw4C0meW`+~E+m|$cOBX$cO18{K`albKc=B2cq9%Y"
    "Wted>NS$-3fGS6)A+4n-nXUA&hN-79bgVg^#j~cT(I{q^;i@g9BA{t9P#&uqYOCZX`l;e1wy&F|fUYU8b}39N*{BXEou-Ja&Z+mS;3(;;MXSK82`IEH7leB*"
    "2%(y*cpX`^HXJ>yUboz-E-K3-W*^ZbZK!dq)SyDFBd9kYZL8p_!7#46w=FIz<PvD6N}oWf4y?Z}*(L%am!rldjwMYo5U5|OIw@!_3n9rZwI($t=q`>hA}#P7"
    "D<#Y<M=3!n45>vTIw`8CPagLq-lmWzvZJq~?kZm~*DTDSqOIeoG^OGw94D=$!l}Kco~S%A;36}d_cmy-%d9&u0jV4$U960(87R-E5-}92@Qx-gS*V;Ggf5LL"
    "DW$WgnJ9Ot$Ecqzo+Z;K0+=WyaiMaou`$Z5NiC%=Q6P*cFRT%(mLu*d0WgpzMJ2c;W2t;4B`F*-=8|p{)hY8N-6g4}bf`Y7j473?qLRNIPbfR7`JjBMWvQen"
    "C^UVn9-(ij$17SXgeg*??k2^j5FDzep{uO1Ijp1=)v4gCoU1diT&Q)eIVcq^K_0Cx&>+#PN~?`9F)w7PiLVSMG${%xfhpH3C#-g<5vxw7eW>@Gz$5^uYb`7("
    "{i_rx+p<KU<t4bR=`7={rYP&2D6QeGlBvV2hbKs`{Hnq+QYcd$XsX#K=BW4@BdriKzN|qsmngv`4lrh`kQgPb%&Oig2`C%2D5L@;53J!R>Y@{?c%Cz=JTsao"
    "TCC5k3@ZL2<{lOxqqc7;@v8r+0-<9gCMn{twW%sI#UyViEvo^gj;VqsLbS-HMkM*H^Pi?AJt>K+peT?fIIsemX{_p=p)GW^7pY~Y;HfsF9IOkdB(0h%(iOuf"
    "U#ajN7AjXKu_bt#NvmiV^dJ=^=Byg52q>_yaj){7XE0T)xu$j+GATi+iK(g~B&_)+38|Z+aweFjF0Bu-HK)j^&a8nYDkF_3JRdkF5T|LexGYyMDXOfgGOHb;"
    "6DxMDZYaU3c`jBYr=U?G1gzk-`zHvkk*S6$>$KCa5v%{CNvc<*G@y$udXbW&3M_FatflU(C$OTV&ZSu?RHfvq0j%w*{iu?vVx4lMNu~EE5FV@|G^C~-<{RiR"
    "51!tW3l;CJ60Df2ODq<xbSO`z{+=VKAgG9`8zz9Oq9#2e>8x_B?<w513$e^7+p8@f1f*rCB&?+>FsdLaRiz9g!=-gEBBJoCv?XpYgsBmzX(5Xymayiv*)?aY"
    "MzS}lf2gsknV`O^<*Sse;i>(s&n4icVJ5UHM=r}PsjRf6(JZm3RI3Xq*s0H|ye2EAHl`A+9x3Umaj5gC(V9XxI;{St?kyCpb*dt$xige4?Wvlp;U2art2&OZ"
    "!>fg@+n(vGkgOoH{U`^itf$YcGpPqE0Wi)f!K}TmFRb_^Ev2riTB^Axl__~8EGEn(Y^esVF)DbdWu*wQ2dug!SF0+n8>N)1D=kJU->ML+x~SHwlB|>+$f>)m"
    "Dm1UD4<|CFcC(Q?`!#|pgRDR&L#Hw*@TPUFAti1k<RnFzj;cX2hB1+plb|Io_o=ulz@GdZt0_J)5V3!&udX6AWuaN7rXy3N-X$2QA*hZa^s3UT)vLBHRWt=S"
    "Td3Nl1F+VhtE@dLPpI0VZ>VS@T$v0lm#kT>Z8S}*EvOx^6QKaAR5T+b=OqoRtuGHTOsr$Fv#VVw#4P)(&?QKz`zN@psH`<DJE=V@m#76OcBN*cb1{ddAu<do"
    "q$$;<jVkLMjI2hiNv;~J{-=woVyYvjl%{R2+^q1jL?_UzJ}C(_RF)1TGBg+|daPEdPbj#gyqoE!@S;ke<u%2pL8#@M1u5&U|DfEg=By*F;;KNc|Eu9FJt~={"
    "(5SttFe+2A|FI*i04S(1JtbnTg{+>Q2_!=-t21Y+iM2-~4W#<44<;L}i=5}BqA2sIOO<Dt`y<^Y$1V=2ekrD?i7t4oHLFsnz@>wsL90-tI3$)Ra-%e?Kc+97"
    "6f3+Xs-!up{Ie0PB%_$8zAeTf5+_cOvY1V(i!pesKdZMO@T(7`V<CnxIIT>p0wgq>V3-T2Fsx4^)h>9c`=W%a7^H5kO{_YfKs5EEvaE8I2O&1CPAGe=S}AI#"
    "3n@LNQ>>+}q$shfi6)^Xk|+?Pr>v|hu&n5)x|gV{6}E?@g{sUPp|d%$lOv#^a;AVNq^2~f_YO$1u_TD7f+%~e7^R)HgQRYz$)`aww34-|zNrDJ4zIW`PpPS@"
    "g|OT#6Qc>Onxn}qrKqT>trKgllOO^m9v`!^Yc2Ps1}BlL&Zv?ksH!_DL7_Y+AgEHQDXnfO)u|697O_{Tr=Mx20IT^ai=tJjW~n)*2qZz0hpMwC;3#q}$1td&"
    "L?WrH5TUQ73n<?+5+Q3OuBx`A|0kp!=qyqmnWzS=3!N4iwjwMf38_-6$uUW&%amoMU8*Oj#U@#<+^m-<Ybp>dlcL<MY^#(g^PtNr(kRg=)*5`N+#{AKIh1`K"
    "8J;<-B&Z^)T`G(*lP!s?As#B4l&iv_eVXAZ=A3#Xcc_u6A)UsrW-xK7Iwkh2;3d2rzMz33RIt~t$0>UvL8~z<_^J7)TAfxXS}4=6uB>1pwJ3xgej$CY=PkZ4"
    "53PP0GAPm}>8n*5L#e``{H6;dizzWO{-^}2u`>_}$|y=K;;I3qFD?uz|EUS9H#GJsnkeY7cqp7Gcc=lZDja<rr71KW2`P>xDyf;Cs2?dM;U>N*bSk^7YOeFG"
    "6{%sYODW$dSS7}+@-cLyD5yV}UaUVQFR0$FQY7ZNs43p08zyM15+sBmwwGL~8!2!l6Rd`-EUTNVd8sn2BDB9AFQ`PV*0AZS9xC>$)u~RU{j5@|_N-<cNu|}S"
    "6{k#|)0joD-!65iiKiN{nWncW@1C=$0Ic7&N-Qa?e62Se%cVD;rlszyd#kyiIV#PlWubwnx~c^#x~gn4&a8^0<T4zrrxk-KS0(MBh#vK*(5BQZC#2Y@m$Ww}"
    "E|hDskEz0<@-L00c$a*v_ArSn4kY|3)+4^Gvo?RM&7x&3?kU0~xS3k1Mkq6+_Mi={{i$XmoV1N8Lb0@{>nSuTI-y{Yo2fG;xiPD#Q<!wB38oaMNTzGB{U{A0"
    "swy2M(<<#SxFd6_f;4U^UnB>sq@dC#f~={duB($5g*2L^ud5d&jx@wHW01s}K^;`A_AHH_>ZqeN9;wBq$S9Dfrm2ZCs<d>fMI_6#ovR8oLLUdJAuX%8Otf;P"
    "fi32xzMU{AbF8+kn50A<8KDWOjVTQy?V(F07%af9(W5D##V{MJ3#>3BH6#L@Ql8DO)2aS1;U1)=(6F_trzv<dcO?a-bu64F_Na>;M6R^8m8&Z?T&Oar1u=K5"
    "(JEgLwIy67wyQm^AgM7a<|kCBVIxZ@^tCo2vaXackfrG;>7<gTy&nT8#VkN5wJ9kiWGBoiQ>^1LMXSBDIh<3hEv(?PqO5<a%(7OigeGqz;U5vDXQv^j(5$>5"
    "2{1aVW*!hEtuc_aCbMiK6RPp3DxH=mm?hCK<EddOqNjhK`X?H!x32lD>Z!#yI3^9Xrzq+s%B>Ky{INKw;ja!TIV*}HOekY3AE}uqRw4DO+^j>YYN<G|5;Hg#"
    "PNr?A*RiaiKdjB5PZYVS4XTo?$rvOp`=U#zGOKeXPbmR1ZK%MfD<p&>%^*mizbSPW2c#db*(UC+Q8N3l4<&c37Z!gI$g5d0J*&Yc3@PO!mLS5b?KP*TEUEz{"
    "ZzydgRiz=TVyo1w{xo%|jV$h<JEt5evXi7L)1NN1gsP|*n5;#tXsR$IPPud@fG9PpG#dn|tRbl<53O*f-82uZBq1)J*{}|^N2~*?ZL89(wWXXW1g*iX0;-Cs"
    "6eUuioF0p|vM|9XWFeif`71lEGbj<KB&_!<xTc9C(=P5TVx~HrFRY)V-lj6Jx~Sx-jj9T#L#djWw<w-4EGP`Cxi4rbzNpZwT%ZcAR;-Dn6DBpZjiT-*0x-v?"
    "Nu-yt+Nxu$MKZjgqO3@(SFLrT4JhC+dntvdo-om$L#=zMsi8|KK%$r{+oqqVW1?NDv?Ud*9Hx@12(6&6R1tnA+adp|Xrr~Ol`tnC;iMv%r=S_AV5Jo(U7+(X"
    "ZY4#ifU69*94UPuIWWkc*(X(<ZJg031E`6h;HN>BV72`psGM9Q_bt4x<uJh@g(*j<Sgd2H7Oc3gyCW!}F{MzWu_z!Y;wVt31SWl+1t>1Gj3E9bw63bMiK~XB"
    "!mgw<*rz+K!KmS@9G)DIbg8wdQ>=_A^&bV9)Ep)-i>Pd<R;}qG#jJO#0IH%WH?2(~xGa3A<SFE>GNE*=1FWX3tfzXU-ze&=daIqN(<O^6Yph5xN30I5jj5z1"
    "8meQcN2W0(F(sEI5~}B*=cO_v_M1#5Q8PHKP%xb>VWY3AH>5)-s;UR75G;Hp3np2pNGRl>$0F`7Bd9I2fT*Y))~uzm)Q!$5O(zB^Q7KWZ0W3x&4X5y|O{ih2"
    "HZlvWDX2uKC8l(w%OuVo<(}vqNF`LOSts-|ttn@z3MP=K{-zHw6tE|&O(--k*{Gs1<esakho$B%g)G>s>92F5T_UrQj;!V(G@|yNSF5V6tfP3K9jAh?Dy=T6"
    "^d~DN{jRwv=c-02wHtS=&?(g=NGdC{3zxj6#4j?M2r6f#p{(DiE3m02u%LCNk+P{My`*Y1m6|B4^r$qgJFUy6rz(IcCaA+OysCn!*QMzll_{qoIyGLY6s0XC"
    "PbANvK`QbdgQ<nAJhgi%HJ$w`1Sj$(ekUs~PM+K@JfyCwF(+xXeXJ6sG&txa?x~=kc&u9`1gnuDKCDcv@F>72d#jD8UaV*|=qp4hE+}TK=qEp{Jf0>pEu?BF"
    "4xizvldHS2+Mn<!UaGaUV5w=Sb*0y**QLBLYO(?;#4LF;9VP{+Dyz7iqAG5nEUWAt_Nvh#sUhdE3Nm~x?W*-B8ZbbtPp8Nt^C(!XoSd&FEGIE3Rwq%U7_$tm"
    "u&lzj>Z|%9bTMnGysG;mMl8N2wWfcvkg0{MXRxTOuc%0@jwDDW0Ufq9c_wY74XiAk)hhp_A*Lp&<}Wm+gQZ?3wV;n6@FXUq9X6dPEva6sm!bBgm?(9rk*Vsf"
    "%q4W6KBJtlajZ}xSg`1;Dk`?Af~e0cF{%%&+9#tK`!;nb*{S;}Wi-C8;;auMM5-GlRH;m?9G|SNKPoY-<*BZnOqk`f*)&F?LaTZ#W2wZi#VD?-7O+aI6)kbB"
    "1hY-9iYI5M0V=;HZmf~4=&5s@XeM2%-6@GNA~V%0$|7s1`>6{krlkI;m?vqe$)x(CR3>LCu&90<&oD!zzN85-PpUYj#G)Lm=NSngOD9LQ(5%NZm?VQOR5RhH"
    "$f(w+XD8bwNF^_{kEqBiBdwtzY$RkShOmgH_bdjg*P+)QhpgDE9vn<8#;~5MDytwTpD4qo(x-v2z!$8t@FD)GldRUKu&O&H;4wC=)SO%?6sqy7eysi-1*rq5"
    "u&)&xMU=`WaF@fXt+J6O{2(ML!>MYjKq*owpB*He9IFF{6sKjaQn0P4J|ShalPXH4+n${nEG+`Dx+bcpUMbhGdZ?->5T<sZov1FR<0inEqp7_jsTA2Q7q6PN"
    "&!n3rvoSg<+zP5HG$&dn+b5B&W~kV)9j2J5rJ=^D=%i(>BPx`vxTScgnyZ{CL91t@o0_H|1*O%g7cP&f>8Uy$Xr>e;;~>7V@~E^Z60Di5$eFgR9<F#N<+28>"
    "`KdN3PAS|XsVOTH=rNzAtSOGHGNS}2ODKpoK__%DXQ_1}YN$@MaHgcFV=yVC9igbJ*eVFA2_Ql!F(`DG%c^9Zj;b>$OELVk^s_*n60K4r5U1iM`=!pSDye{~"
    "E+#4?+@P7Uv#rCLR;!DrqA5(8H>=E_>Z<QHud<e`Yq2pfcAU8+*BB<M5~O~lAE)9dI-ta=j497ErZiDBfU1J3_bL~xdnlx<W}<AV$D9JJYoMqtL9Cpn1hB2G"
    "S}Ogp9;|7q-LIi2`lw`~GBNx!G$@|8$ftazMKGnVV=1PrPAXxnNT_=<fUNJKdY*PDBdc^IqqcOb39wYIORD!C(iYRJ3>!wO&Nsm)`>a;1;;2)s%&3gE!6kaN"
    "%c>f!4xAw<!>fj=&8q>Z+9AWKpChp-8LQkX&M0T3<v0wg^d^_6Z?Md=qO<a>CatI<A*E8SqbZ=YAShm}A{a8IHmv!qM=jT;#;Rej_^8yd&#8PGRjELyWi7m="
    "tSlTPaH$@m{g@%ElBlz+zN;dsCn?1#t}4%_%`Qf)#iM1U?x<-Q$)+(VS}BMp-=8KeL7qmj(W%(08?^MRd8}us4JCoARVEau{2#{{swj4-_a*)_qpD*pEHpTw"
    "&LwoKtEK&_@23|rt*Tlam8kosIHXXlA+OP@;-y8Y&#3vUoFJ7ZvY<1mG9t1YS10Ku4VT@ifTesd<fpzcOQ|xPfhcFHTdW|hOPre}-lvWw9jVu=|EKb*Z>&?S"
    "$}uUbqN(gBF(Rlnd@&uV5~+<S@G8I(cB#@R4XnSZkEZn`z9rSNpfpgPubvB!<fCP@lC4y%XD3#s5GV#5o2b62vnWm|Hz;kOTq=klshA6_>a3Kg(X7I(DKlR$"
    "(Wii{Yo=tTma4`o|EKXBWvfcBj;W=tRj3-K+pznSrJ?PqJEf(f=&Tqa^dmW}D>KBb-yYR6ZmXxAKrs^!;HsS<Stfj`tgGImX|2DjfUORuKphRM=c)pz_px89"
    "oUK`_r=2z?@F<j^lQhC4jj1dolB~<8rm4~_a3yuJLlPA#jTp=-=qG!p;;dDuO{Vy$-6)!;3$4T?(yBnCYcOdfs;M-hiZE5HX{U3f(kO1JS0RV0ZzESOaG2z*"
    "v!+(6M5_lbS~4Lh=qUWKJt_jGS*yUTf2&$9Q!TqEce64oLMi5~mYm!q&?Wz@VW$?XdLnYCBq%W^k}V-H0;-gylQ4cN5UYczyd<G1A*{+6<s45jH4I81CpFlp"
    "<{nv^Cnm5azAn6=F{tez6EiwAKBPG<0-6(}3al9?7O5kq8LS(UMWp{OEhZ1DVXKg;->3AU%B_*A>@upU_a(<D6DVP=k*j>Gv^KIIswq{WYn{s}B`H5J*dng2"
    "u&j_I{i}7cWf}h;aU&!r_o=Om^P@*4BPp+?n5!Bly0+b^kqo%3O)N949xz+1o}wnK=B=Nmf2bv|FRCsmNU5BsVy1I6doVQ>zpFvF6DD1+?I=wsovmA>Zl*b`"
    "uq|CM;jGH64y4&4$0#PSv#J!RW32NVX{-gO0jKaXWURs+^D)4w&#Mz2ma1H-vaDLA;-Wt*gQx4LezWhKn<h)L6{%k%n5Y-3O&q|f0IYJir>SQv7$H2VsH*`i"
    "{v^|<!XYE8zpMzXF{cKtw5(L5S*r^t@}vi#N-oBz2q#1)9IJP&HYUNWuQt-GkgE75d>qTH+M$>)AFUj+W2~>L-mIpvOq)ZfrLQ)md!MT*KCK{~TcjVDysY1&"
    "QZ|#U*sMqlDm3=4yrO!mimWy%RI4|wJ*v4S!X#TIcB?v}ETpw4fTrdpSEg4m$E!*#AFLFt7AvNq6}DTfyfO@?4Irf;2dY+_#whHp(J0-h93(C*uBi*I{j^`U"
    "m88xl-LI0Y9w)XZYOJy$n59Ok=cpYZaICPU6SF_2tSSSroTT-i(5P9RT&#a5*|5SfP@u4`z@NY;3NcisHy*E|9;_Ur1SbhHrK|-dMI)@D!KfZ3_A%+G(IbQ="
    "Z>ftLho&{GB%>UpC$uvpWg?@WP$q4wAf~6NtEiGHucUIN37j`DvZ|%3YApX9)ul45mmvNWDj*1{1+7)7cd#(5n<;axeX+zdv@vF@;Hkf>POLzxBpy_w)}TKi"
    "@Qq0&+o&wGg*4Y7^{cZjf~fGeji-+#93o>mkg@kGH@I9e7AhMh|DEb3yra~oK&)$tqo*w>Tb_=o2p!Wcc`08YF|8A<w<+(Y*r_L(V5U2<Iis&Ld8i4h|Fhz("
    "6siFqN~kv{FSd9n>ZkIMF90<%kEPVJuPINgi89Ks4k^nf3#)~gxtqv32`53Tf~0Y$0<G?&Ft{bD*sBYuT`6r4rL5Gd3#3(~UNiA1h^wX~6&3WU;iy0+h$l<3"
    "t*qUuXQ3`B4XV7Qv9hifWFM`ptg5D}<1Dcy1Si+3c`{Kc$0-!8O)LX6KPy&{nkk5_X&eI*yPv75@1fhNbgZu{swSbaov9(JVx@;M9IJRQ$E+x;KB{gqb~IL`"
    "C9t6+Uzt4|dz*fk?kAV5(X2V8S*+Ef?W7W}2ry(VZXmrRG@vmkSe!=`dYSwvi>t{XHlJN4t|`8n7%}Rp%PE^Hh9_mE%OkZYw<Rg2$u6HY-6W?ioTWw`h%z^<"
    ";HbqPrX)iqEg*O?0jLY7=_He@Rir~9xTf7H+$oo<O{@1N#iq-hd8;w2O{-ia!J-YTb0h$%jwi6N?V(t$e<3d?CoP36vY@^q7^<|Yi7RHMMXcr`C?=OEeV%qE"
    "=`;SR0j&}!iK_8AcPTp>bSMF-P^`hLO{}#nQl_k{W1~^31gz^T=&j7AohTo!*QxTZ>?P8i4y}AM60^ms`>yLQf2?sB`>S!BW~0ohH75fQZkpaEHLca8!K_Iv"
    "DXb@_^)pHxb)c;z)Fnu%1}4y}*QdLjA*wR02&RmrBPl(Y!mH&ePb9XZ38wg{a4i)x0<26d)~f`cZY_AN2`8JQ=ctw@l_;4sz^M-^nkZSOYAU*_TBx?DEHhB6"
    ";;Uz@3#~P+BctV}x;9Lycr3IWMI^<naHGeixT$<A6sIJqM5quOb13?%Otz}1(kKs|X`xuDf2gx1l_jODP$L$pnX3Y<ydfjCqO5JG7OUs1o30zH38Szvo~wbL"
    "{3lSV{-nn<#j}N|60Ekc+ooo!MX9Ew{w5=|?64^(y|AmW6(&io8LUvHZYb=l(IuX%#-I$T1g$493@~0bXsUNA=`x(G{2#}sWFXfl8m5e}o2nozN~?sSsjQNu"
    "93b8$tCbwAys+k=!L0Ej@-)7#*QjP9V;nRkE;&@MjuN@2w5-1so2dM=5~@0@im90-nyP^*O|u@X8zHW#WhdRNVk&4S`>KX1gEk<i2PR0Qx*|iYFec2f{2^$!"
    "Y@Rk0d8<CKwj~3qEwBfl*rC!SxFA)Wu_j2QjjJJ~`7)d#HY)9_D=ep>)24o@->Rx4YoXeyW2}Cz1*S-*b0Zy~YO5zKCZ=>LSSP)%JgWaOZ7DUXY^6}L-XsDk"
    "xh{aK(4)_p(5bYn3z`8bs;4fky&pQJg{)1jJ~4_Rx+X}hd?QAz0VqbQYZ>dRCLFY+Hz<@VHXxm?IJ7LSU85MTV=4cqjIH-2G^XGn<{1UId#ul~0jw#j1hAX0"
    "4Jbz>$|Aq0@uEelo2KEb;-C4PpQW@UqOdC_SS#AFsUQ=nXskr6R3=fOSuMe+04cvET&iKA=Bpj3pr9S5TOpvVhp0d>C9F;-U9^*>v#dBE6RkU;hNreCfvIV#"
    "Gc|0hZmO0faxVxXr>@B*9H2R(WUCb+)1eft2PMv`D<v%;04OT5oiFXFRV56r0w-9rK_$whIVS(KU@hRCJTd94fT(t+)hLpsC?gQCn<;dqgeHb3P^$f~t}yr{"
    "KdF?aJ}rSI&LycIDXj#o+^C+WL9Ilo1gIh;QkW2--6+<f=PBH!Z?Oic5T_mw`l7d?bS2xd=qX?&-ZIFgo+s%j>6*JAJE@ejxva4##H-OAmZj()kE!RTMXG<W"
    "{h`pP6{Fy({i_zIQ8gqNAEs)nMj%NjUaUJXejlN*b*$weRVT2pL#uHkVJwrVe=6szt0;pgY%I~JsH`0u$fT^P<EUAcmod>U1u`F{bgS7YFDslKk}LKv?WcB}"
    "qLXB-T&j6A6sL+MNS+igu`775S*Q#kFe%M8%dq*VpfS8L;wez96(9nrG9w=!S*oF;45VBn=nP;kgt#QDYok-9>@3ZxcPAyRku04nU8y;+9~QZ&$fqbFEHX%>"
    "t*EE4qM;<LQZdb_SR6c`*R5GFZX->x{hzEPv@<rP7@NPV+bf`>6)66!u^(BcV<uOkZYh%~!ZMSo{w=^V8K8)xr>T=5Sf$~q!6z>x*ejEw^BobN3a8{Uw<#jB"
    "&ZuOfg{*fcY^)io8!;`aq^R8}?V`@Cd8fgiF`WLKa593TYp9^4`z6k>BQT^TW1UW^Or6T4ASd}VJ*eWSfvSC}MI_s)l&%G-pCwnct*TWhIjN+h;gt8VEwD|j"
    ">M`CiRwt9Hwj_EfwWxZoiK@M-*{OV-Tqa8yn=nW={i&fRDymhh?;mHZkEn7ai>e$f(JVVMORVs#WU8;LG^TQ{e4Zd2-?gJ80;o=`n>0_j+^i%h9i*PCyfi~9"
    "bEicV#F%R*1{_<f^{TzABdI*B!>ie+EieQqh9*m{l_`iM!6D_VEh^F?p)<Iv4WWvtAt|z-Cn{htNTi%CZz6!HE}J(iVks9Lqb*yU_N0oadZkpVl8clnqN~`Q"
    "?kwsj=Bli#9Wf6v_N>Dx5vgpf6)4=R&a9R&IVd}*gCxtWiml4D5Sj)kxFmwBnV=%7@})c~_bSpgkg?dO5i)KpY$1FkXePd?=qb0UbEYn;Q7Shj>a3`>!KK2q"
    "rXdQDd9VMdYNctRR;(f=D5z4bSEd4}yQ{^g&$g_sO`d76_9sCo4IQ>8`>Um@p{?|`f}|@ma2_Kn6S}plRwrbr8Jq*Fek8FpOQV&d5h{GFI3zKuX{(c{!z*^J"
    "lAv{`>Z2v6FQwg~<Q^TNJt$YC`zdrNkgWZtu%MhYk0?wkoGS&j&?85o+p{((Y9z@fRjkx0f2{ANbE#0PEVHYty&{|?J+1b){-m6su^K_D1tR63wyYJe2Ba6Q"
    "mneE9xvYb;IIO`Qb&h``FR1$@z^J&WA+*6RZ78%PMXrLTcdYlU=b<_*E-6W)O{T1-PpPJ&hoRXnEU{-WxvM%VoU<0G4XBl=Q6HJAf2b^|nHg3rh7${{i>NKI"
    "RV6Slrzl>THLJs(T%DAuuB8>UA}1cKSt2zdKs1-60IH5CxvKpqo25o9>n9PN^R0xNfuM7%XeO?z)uM5$+@wR2v7a=pF02PAC8g1&a~STaaIM6o4<k%4gsdkm"
    "At~l4Jf`8Uaw&!>OD;#MJ{{_+v>;t9PO6V2Rj7=qOtaJ^MkXjGX|j?s_ay-(8k@zWx2yxKzN@G#3MBg+OCjEutDyL;s;e|3%boqQ`xRZ90<Cr@+^sJ#f3%UR"
    "mnU?uZ6BH-qN~0m5T{HhS12v5&?pwG3n)RbZZV)CrmS15;-%cHge7AiH<acq(yCpisT<3)NhKSrt+jBk%&0-EVyDQWO0nRjl_xNgm#{S}Yo^Dn>#G(lCA1r?"
    "uBz`PC#qg4xG6QU0VL+BWF7)2lc;SXL$L6RyDZ18KP-}~z9mns78_Wo6SPSu$fSF!!Y2_Vf2hT<YoZkxrYK6P&7tY80IR#J8nC;kz9Z(Dt(?D>{U9JG6|6g~"
    "5i;MbJ|LDK#-&TNWUpMTO(}>azA8PbBPB_)ydZn4peF#V#jFyn@GDNNL#t~vRjOF6wx4P#`Ko9#B(9ArfUs#MVyogPuPHYp3aC9MNvxtM^(KFzVHfbJ>n(>W"
    "1*}#ds;ZHx>6y6<wxso_GARb6Xr0h7ud1#d9;j%mBPw2@Ri^|g78iu9L8$wwS}db1pDA}Qo2mP$Hz-e>FDEsvtS1I2`>7=@$tc~SOsmEzDy)L67qAYeD6yd@"
    "IwifRC@IFDnHwXkU@07?_a#*&fgWm{<QNvCm?$nXY8s%V1S4xOa*@KI12TTCkErD&m8?7{GpzKfJ0dPAsUArsC8G?jP%*fy=df$4jiJOSx*z<cFsW4}gQ=4#"
    "My$H4_$e5+O%7zH)2#il3Z*5o8>|7W*eZ}TEiO)~C9L!z2dx&TJD({ecC19HX)2&4>8zNg^qX9@@UTm<rmS16fh}8{$|e-7VWf8`94G~^Stxv=DyR#p7r3jJ"
    "qNgmY-6eFW<{cfSoDsgKjkFIh%BZO~0jRkp$+;1!MHm?w{iataIjhVtha#+?IjK*pzpAmKYA?<xqOQFv;;eruUMiES#Hm0gGquI4PpihKTdR<&@T;nzGbBAP"
    "(x%g@VJJ1KS*ckmWV4MbBPj7CbgZMJVx(xG6swRSPO&4a11OT72{OyJ39S*SimW6lFDQ$wgQz_=>!vxTdaNcV94jQNvZU82RVT+TSES3a2dqM@-mNIJl`|n8"
    "x~>YZVyb#6HK{=)V<n9n!YHGxWT-o)(5#uWF0V*551~RH2QqOH+bC12o-7L|Ybnkr`Y6MyV;~zS8a0@$n<Er5s;dO1A)ryKYM<OEJu;OvC@8=-B%z$AqBve4"
    "P^)tuk*YhSovh0?R468*v#4LFZW-Pv&oOi;LA7A5#vJx3!l+9nS*(?*Z7{bb5TP=vHm%epJ|%*oSFE(B&8np+TB$0uF{;TX46&iAo)H?XH=s}}ZKYBs6e#zk"
    "<t)~s&8z38z8*a-53h$Nx~yTFQL303-=9gZEvzbu$EUodm#GUioG!zx)~Lv_9VDnEgB^_=`=i+`_p4_rWiSvj!6Sbs;vcpwjjL9!eX3!tfS{}?;3ZTe7dYK8"
    "44_}BAtxItS}4RSg_7Z{Mk#(O)g2wVKq_e=!78|=>m~ZIVW;sP0<e0g`JV=t3O2ziwWTzv*CmjvZ>F)VV<~Z{|ElyS9wlS30;wCO{Gs2d4W*~4x3m?e{xHa{"
    "pd5*&->5pP9<8G&S}=8~BdZmv9v73KsGI98aUu08+oD{n*C~{*fvK@4FRMEuE~~t%bQ-X!nkjRu+^avB5vF)4f2c_(V=eVB_pE2CRIJk|L9AOOtDq9ObS0&%"
    "#1<B*S1C8JI<}6evaDw`F(iZ_PbJ!=d?-aT_9|tloUg~OG$^B}2doPos;prmuBcilGOW8OB&cU5t*P>_r>HEckE_<Kn<-eNo2Uk<RH<R8s~`_7I;XrRE-{_0"
    "YbaAP38t^AC8{N)7^f5>q9zlpDkTatTdC+Jxv-I})}m#tHK@v~1g-M3p{)<Bs+_GVEvoOPs;&X47OXEGj;kXiL@A>oFRJvU*D=PVtSU6DOD2(}0<8F~?5EZ*"
    "(V(6Uf~nE0#jH=M@2k$G)hJb<&MTm)D57vBi>czMgte8Y5hRnVEiV$bEi6zRk*g)5ovMGP$SN8u2PqAwE+<o?fvIgUKO%pvg{a}N7O2iD&aCs5&!vVf<fxRZ"
    "`mVMx2^6-g`lG2FcPS1fg%mp{4TIvWV<0}Iz%pet*&tD#c(lW&kSOq^MyL%cJ|Rmj#wj|r$*k$8ku!0vL9Dna7p#t}ORm!(ouxk^wlT~tqpa~ViypHgR;&}O"
    "d>*bH-lz(#!KrVsmyv-d*r&;>*dt?`C^MNPBPp7vEghyQ4JBtL-l1fmuQe2?1u3i|G$jrwvMFLMU8-v_@FRvI45y#BTBp$zaHoQ(IjL+F6Q$3Ub0k`-izwYE"
    "PBgfv049m5^)!$%6tp20xFP(jilvXCVJR7%`l@auW2gYEWElpszcM|on5(}u86``zE0eIRf2*T6G_pae+%ZrwbS1*7V<~MZ+#6OKE2LemJE=dZ!>j$Q1f`v("
    "B%vdq8?EA}U8ruU>lrC0ji~^w*{RJiKqxV+$*(M_&KH-lwyLG3!!7M79<7Ba@gHEQGAZyao}dURN2Sj#VyX$N=P1Lg*`^#e+@n$+J*vp63@AjaTCw#do*>$+"
    "m!R4xN1QFGiL9ln;4M@lRH!Z{eIfB8EvV8kJE=A@!lvCLh$%R<W0|k4q_wCW%_yHJo20p^5G9<Y8K@Je&@ug`Hl=x~WiPHQEFm|hY#<9M`KgeoMW@!T@F)?e"
    "sHx(iJ*&nwWw>P~*eG5%fvkxhkSC2LHmHiQ{;z|lXt7!=EUjOvN*mLq<tfrB6s*Ld+No-$@*ZTfhN>E{ag}B&yE65u)~Splj44f_kttuO1Fa)1MXVkugS2g?"
    "LnT_Mv8<aXz@@38EhRrFy)s(1YNYBgUaLH<)-$}VxTqeV8mk7aZ>9(@JFM;~FrqXjIVm@&!7?|id@<=L^Q4%fA*p+&U93f|m@f{eMyKzm-mEtp*`*jQh9>tk"
    "9jWQ2EUaQKSRFO07qw6;ogq4+_p03{cO)aGva6XJfiPXI*{dw9o-RV3>oL=-OCty%DJ5E{5-D)C38;;%5hur_9-}#>Evvt);3j{wd96#Ht09r43$t{z6f}dX"
    "YOrFZb*jT9{;Wx=8>|Q_*eO1&KPcxU93{9WwW4M&8YSc?TPWHfSeJVum#9jn&!}#!h$f{gv8vUm3aJGlZ73ohvZ>*zBri^#J*(%N#HYY4|0B(+swEO8<E8(u"
    "rKr2Ba;u*h9w;a>imQ#OZmI9A1Sc{dC9#^BkT15clpF}EZLCe5PaXoR*fR1SDH(z(f34uEDy*-lrYR&XtE7P_a;FC@izrGb?<*rI#UYp};i<=^4kXhmn4Iye"
    "9<(v5gd={bL8T}$1v2U-4<+L!wX1Bbx*`@Xp(A{$nWRxCzN&U3-6S@o4y}2zqN{kVuB+Ojo~7rix1@TliLJe*39B?D@hHX}6RLx#l_-U*0UH~rmaFWiDKvL2"
    "KAJeBr6b0wcqaZL{wQxCIjml+(5qD`&#QW>>8S0mOeXQH?yP8>Y_656T&&6{V<|bRLmnY1Wt%=Jd$2VsHl>lQucZ2@Q7JmGl@rXEkD`$&>7kG#A|$CDN3aH%"
    "@g`xYq9?7XB&=W@{WMamZX_-#Eu{ygav(!4r>VcM#wmUx`y#S1MyGzMj;J3Z#Uh)jY$#+Xsh5H%K_*Bk{2>mkJ}3aFWG+mxBq|b|?5VpbN+;4Ng{2gsgdX#$"
    "w4i<+r5kj#Fst&cULxbG*QJKA_^bt~`>L=sUoLB@+qCW}UaBIgYnvh}OQ)zH<SBKme<~m#Q>@q{$})f{8!A~LBq@2QQ><{Pn5ns_V5*s<4;ct8HYC}ol(KCe"
    "A}EcpVIW+g#vc8vKC9BKH>a<#dm(x*K&tC0FSKW^%B(yna;XZY<Ef{mL7ZJE6f1zIAE-L5ATM<)vNS9kBqUZQ#Sbf%kfNBZ@H4)pm!-=f-l*fMZz1+JN+on9"
    "cqmRNb*HklTquvICNe%Jq#pt!IISqG)+Y0$C8ANGbFbSWqpSs`Yc!d&=q^d9z^9Waf}w<{O|7A=&mGC4)~qZcP#h1m7N()B5vdHXaIBuP7p1`*SgcJoo-2!~"
    "e6Witf~!3wgQz_${3l(kx+B!3d!}xvjHUr0DW<of(I-C`J}|tiMj<{X{3gn%v!snK6r5qMGbaHopCZ4g;He!j9jHkvB$}A4T@Q^UuB6_x=BVQ`kCHniw6a62"
    "w;V<&II7^O)25*_1}TuN0j_?fZK_(WxiDR;5HOyxgRYFJe=4P^NF79{q@*A!kB{c5DXi3})T%rzVJECKQ7UvSq$%ql&8n9YohTfg6)5y3t(w)U0Vq?XWg%Op"
    "VJ-5Zq^yA{dMx@NVlq#xQY0{}wX096ekrvvcOprtSEW5E(yXa4C!)3}ASqlac_;dy0w{E#%L5oQG%=khb+j%X8?2_LNhsQ>(W|1X<EcC-WvH&D!Xuchc&-AQ"
    "%c?=Ab}Z|tfgB|#1EQg-sjO+MN369h6e@wLk~LqIf+<Ndhp0p)zbpuu>8F?`xUOTcLan!(IH{_nsIkZ@u&S1=rY6&<tE{dr4I*1CP^^-r(x_V>o2gu^NiZO-"
    "1uOz4GNEXv`6#8Oawx>A0w_PKtEwoeQz;-QqNk!T1gl#qXC5W7Y^y`9b2I`bznB>)(IhRY6R85MEv0&>1huXx?W!Coa;=gsrY#1Ycp=XzH?89%8Y2s(j+UIB"
    "J0$a=UY^daA1lwH%APARh$=EN?4xk0ZK$^}yRXur6*Gshovh6XejyB|M6A0eBC1>+rmD=S-m77)zb64O&M3*Np(s?LyQy<3{-Cj>U!h;A(kyo_x}W`@h_K`!"
    "p{U!m-5w&U-YbfpAglYV@}W~Kb|iJI@T2IggsgO_+bDi0^C!BgAgiRTHLMh?z#sgo(yH1Zv7~^f6{pjxM;_X%E-2xwFrrqT{wLC<{HN=sk(U{uf)zlpx~yw4"
    "IH@qH7NTXZG@V1G5V0MsJ|>^5Y^fHV&>$10v8(5#STtOtPNk2hLa^tyyR!46{3q<HPL(hzS&?d)Hmk;}3@QjH`X^l~>@XXtpQI76R4EWCudEm(C9a(=+c2`7"
    "gRKrJE};@B6(w{jOQ+nfiKud|3!iMPwI(U0ZLQuZ7p5DmIWIJ-4y&!KmnfU6jHKtMzZ^TK9IMzHoh`Dh*Q7fv;H%24x~DlQkR+R|Iiy4}HLPc`CafPNz_G!m"
    "`lxuRtF67PGpXLHoTYFjFssU{f1{|Vs;F75(<$_-&aKWOE1$$CjvG6zBr>I>(k#NO0iA-Q{HM_si>!Do#U|LHohkLHD5zc~DKwg=bf{^e_^dA~pdAvSn~r{^"
    "=B^hhD5YK~p|4~tKP2*{X{=`;rz1uv#+*1GMy#2rC7?kfEGhpjO0xQ>%pm}+&>iR{Fe*-|kfdU+AFn5<j;lT@6{^-KD<g~~x2fZ<NFfy=#3;EZ!>J{pcd^~8"
    "CZ$84V4zo~+p6Fpa3`Ls)T|<{R;nJXDk#UNUn^OxJ)>zVPN<3|d@Oe*TB;YPuO@P;yB!j#SSUjzVj{<{60HIxpeD;H`={n9x+uD+2&j@Nj3mjcimZ&KqalDK"
    "@+g)kcAYJ)$|#Vi$*pCcoFuoPUL4UGQYCDy_ocuqEu1c_0vzb9U?*T9rY3!)-W>NFE3K*{nIgz2f2nb)*(viN&8!qD(;1SkftRqOLn>vgo}>S%C#zB~t|$wX"
    "uO=HL>m*38DkTUhfUNyAnI=;$m8%{mW33P{ZZ0s8wJm3`u%qKA?5g6Zl`4g*EhaoDKcy@pS)kao`!YH&&7sn$@F{YtekwJnwWoI{f+z!-11FxQWhm|?C$jmh"
    "S*+Z!<f*N!bSm1S2&|tW__0wiGbVtvg{Co(#I-T7p{C#@>!m`ixF%{Z@|XUY$SBFF-JYZ;ShVyZpE1HIGOS*vX&t(#$r{(CSTz!<A1rSvzpF>A+od8f8J^gi"
    "a;bYJSEw7cNtc=>12g!J3LRpo3#-+uQ>wSD4kVExxiAcs_N$g0zcbh{f3M}Nl%8QF%%^y#FQzfBb0PJpqnw+p8J}Jy$DHIP52;V6%%NPWRUQwmH?NJVLMyu_"
    "bfom6Xs7C_AFS3U$0ZP}#G@D`lBlSqDWEE_2rS?#yR7IbCM>NJ5T-e&6Rm?L)~K?u_@}fbIUYwSh%ELb<SDkWbg3w+TBdrawj#+WCMq<jI;oYOYbuu?t*lqB"
    "-6q|irKWDGA*fujhZr!d#THbgZ6!e{CaM0ZEFoa0i>DJS+$cE{l_^c3*e(JgE}tPM7OdQ->=*+c+^NW-Un;;Q;3<cv0jvrrBO`UHJ*i`uMx@=WjHHPq?Hvs&"
    "d@D1UIjSQlLzZJGtgBt7M6B4Qq^$v|X{4p55TlG94Xh8XRwxKDS*b)O7b$Hgw5oS6pQ>S|o~lu)M6$x2XfebtKBNMrSSO377pny(Ijnvt#3oBAe<qkHTO>!S"
    "Z6;x<9Ig2wQ>u5Xh^m3AN+}(z>Zx@ukR2o{f3Fg(jI7zTDJ9t|)iB8?xT)H#A}}=}Bq_TxA}LI((5^SDEGbN?kF4dX;EpG--II)@Od@BTJ*|7HX0HAz94+RW"
    "j-|IJ2Pk~3z@@8{TQC@?@Te-N+of=(l_wT3Af+ZPXC$yACacXbX&r<ozOQo>RVLLY1t{<&5TRD7l&EB&7pbkO`W3q<9w!F1EwaZVp{lkfpDV_vf*ThyNf-sI"
    "d8GO!!zIQkE-j2GDk*KO0~rT2M+c>;|EXdxnJ!$V%Cp`k;;cBSk);?dBdPc+-Kq(!LZWu3cd9+ETrin7Q6|G2)~t`JS0q^;fTe+_#ie{E>nd5J<*S(<1gl4@"
    "P#?y#6e30*ax8+Zx2sqwl&!uma;g$5aje6Yi7|?=6`fcp-zf8}a;#~wBPAQC{i$~;OQ{Vflq^pqkd+cGWUHQ`GAb6OTq>$5aW<Wv2CM9+hav?i;;aTRIH`Iw"
    "zNs}Lo+1;n>7ER!JvDx#dnnnTt|ogYVv|0o5}aujFE6zy5UTkpRH*~Af~fGLJS9gd%&qvW)1tmGji;8T*Qh=sVXAYpLN6AjmZtr&K_wa|BB%HuvZSx6H!QIk"
    "BrqVah^)q(Y$(DFd7}=f<ETHYVV$oh@vLaE+%!ro=qa|Tu&6Pqf~)<j$f$v;0w#j4VH#$zk){HlZm_Z`I;q(%7OG>UXeyMX%BaGniY}e7ORc1|E3GFE8!x=D"
    "d!H1YLyj@4U#T^=xu%>bL8^Hwd>?fvEU4Kg$*?T0Wuzshx)ZV}zN%HHjW)q46e%Jg8yjn>t0;vjUMRS;lci{@bg4&|KqLexYqAI?>L(njG?arVmZ8`vB`EG4"
    "u`o6!W~Yaq8KkVN!!Z9Ce;U82>YyT|+oP?o<*Y&}Q>KI@fTQm$5uxy+W++~*WrdojQ>EssDXdbi1ThXPNGXJ>->e2CPa`IxqpC_EZ>wA(A1Yj@QK2X#rz|e0"
    "p`Cv!AuOn+)2u<N2B@PV-zlH2G9M(JZYp>ncBliV!6aWT8L0HD2Bh#FR;nDR(k@f4f~=A)JSG_@doV+-Oex8xTdL?GWuf9E_N(x#4y-OEHmO6P_ov*dN258h"
    "u%RoS-X-Fl!zUmqV=sUy5U0|p93bZ;6Dg6RL8QJVA}J%K|C=Wsd#p;RC9K1oN-Dgp-l=G;!6^ry)2ZjI4;db**(qF^4JMMV7$Vf4iKgs>;i&j1ZKtZMP$!P5"
    "U8$X?qO2^b7&CyRQLIfg0jSI@bEYjQtgxvpeJ&-es3iI!^CqI9AFV%`)T_iRN+sB=;VI&(oFp1Dk}Qfdj;MDdbfx&IUnk3>fg*{k`m0N=@2EH@9F4H4GqJg@"
    "R3Gyxt*LgWCMyQ5Xrw%-GB9&2PN}7=dZ-Spc{9VIDI5==Xs0Tm)~He^f~jF7(59ZI%ByswL9xdq(4woM)gU{ndK~H`@14#llQS=<B%@R*1gYbrzo1gCbEvVg"
    "2oWG9!4;YpX{RrwA~E(U&8xqxof#~vbE>r{$euhZIX0pmVX1<v!L8n{k0~LbKqp?O*sR8*1S7~KKC3jWcPJt#Oq|*+0IN8v8?3}F%cQ3)+9)-c(y4$pm$NS`"
    "ZaB>=Iiy0VZzOFf8!8p7Hl3-dC@S-z@2TLfmaG*e-lpg!2^IaQoT5S_Q>dt_t|G!JOQbj|#;ifB+_m5;m!=%HKc&HxJ*$2w-KmBqv#STL7M7Q@EhxLJ`?l~J"
    "8mdOBAgnGZ7%5gX04F}I!l}b2Po#^g-mW|+46FheP?sR3<S4wXF{G*?>n~HP9jK(MC8Dk<G^{nLZzNAOM<op^uBfE5VktbVS~H8QdZ-wws-P|@j;NBWVV|%a"
    ")Hcs05vrM{ou~o0N3zN(eJaiw3YZ$K;jI3mD5yHB->f7mLK!}&zONIlJE#_`QLJYyW~mJ+&aqmnNUhbUdM^kfsH|ZkJtL~7?yAozfUEE&Rjom-`5B_HbtA8_"
    "@u>e9$)<oL-Jl31*`gmH?Iu7dSSt#wGAe$OJ2BCy1goU62chF746NL!2BcjhG_E5sXsZ-0$d8FAt+!mS@1zK<f2?sPqNX#k-=yuP1}X-ul_`cPP$QovRHrzs"
    "{;aR8z?Cf_D=H!*?x@VFBCWC{?Wx?X*cEmx=%c<ad?>xAt}FB|5GXsU_^s_76CuN^&!}Z41+CMn)+pX4@UcW9X(T<VTQKUgJuXw6%_wNCCoJlW7?~O_X{oZQ"
    "u&M^A0;>Y3d8~6NyR5Z05~l~HIH;qm0kL#8#I9&4D=%x9n5j^#9<3ps5GPfwN~%<zwV6^L=&TndpRi>o*{q?ZTd9Yo1}3p5hpJ?uU7@w8{vcki<|jBE5HVq!"
    "T_n9TB%)8Ku`eVko}~_=NHYJaX{91C#w7kKrmJY6udHXRcdDr$RVjNkKb{$^5}-+};3;t>hcwNr4>DG)Y?-7W6{NJKdL$kxx}_hc(j`b2Q6x+y*Chxp5vxNp"
    "S*%f{5Gl$u=B$(_s57&glBG8#yq%Pw(Itwj9ju|KmL?G>g{l9meW@@qnlWZ6ou_)653ErkgR90JQz=}if2iA)*c<{dnjZ)#MJZw_kf<T9WvjBPjHvoB1hm~K"
    "EHrB<%B0Y&ETh3J!lwzaRjY%k5Gik*5hL&@r5#@|Kpa7+8!#Rub*03tbE-`h@vNJue;kW1EGUR5)}b+_fg}(f7N(G;B&~v`z9yBduPS~Oc%^HrY$%JQSg@EW"
    "44(e0S1X^Xa3O&+B`NVH>X}BP7bR^ZXC;6hcQc|Wu%%R*)f||lXqsrO^s&;QTB_?R-6b2TBdm}r`5{;;S`}s{$Ey-H>#Wi!6fw=J$fs12QlpxzPOWyVRH<>S"
    "zA;TG5UV$=pD;rpgsEyBzO2V3VVuXKhALMz#i*w!87P;cl_<(Cc^(m@A*M66`6^AKZmMaaE2zn=sxyqBF|%qigR8)(YOMUI?yGgHC94AwswpZW-Xmi%Q?I}<"
    "lb|%Ij5bK38l{q{7#j1Y%c$_I3Mpnc9VP>uE;a(E)vP!)K&1?nS1r`4wk58m@}qeoe<v2Ofg|i6&n_;g7agjca;X5V(;xA$y{Mw3b)ah^%B!j=SvQEC{wo5o"
    "C8yJ?P@_Mpji?>0*DXsO4y-Vx`J^1HSSl^8va5<U-V=JI*Q-FRsHI{eBQms}&mLV8<0ZQ*=Liq1{Gu+ZwKrF+oDu1&Z=+SQQ8oP=Vx~T<T&?9N6eQWRp_m=0"
    "<fbRANUU!&RI$gYA*%GOWhj0u1gD3nf-pF-wJZaoe=y83Nh{Q+2qS$W{-~?379_x`ima9@{;a|!DJ#ILwWwUI%P*3lSEfOfVkLzsJ(iEIO()?h=p+fI&NN=E"
    "T&86j8l2s%^eO=)PO5aQTrC)|1gvDPKPnljldlf0C#$C<>8hcg?5qhb${$4_tgHtq7oD7@=(I4PVxATtUaU~1N2t1{2`Ri01uoF2rlcJoTc7x=#hqy@RGvO5"
    "jwyW+53EDBJu1Gc6E)f@;VF@<#UD~6Ijr<3@~g`kSTtiNh^3gFUZ?&I*Dsx_O&)fsoUQPz-Kqtyb)Nw#9U}4~T&!iW8>Ag5D;{F96dWF`{i_J6#;Ra4y|IKS"
    "->WJq1}7J&G9=xsHmUWeUa5DhdML;!Jg7*JiZgvI2dhe^(V}~+f+F*(I3~WQNUV~tbRB4+%qgd-U9e-Ud8ll&xuim<oGCM_%N{tb{j!)YL7;b}!KLjWfwao3"
    "$|x+Ld8Em#P$RoAD6RM>5T=frT$vuF?=#{l&!jrA$*o-;ZK<^+IiYc=1T>f=o+&M&k|>O&(Wi_u;UX9;5+SFhl$-#oEu-+L9;{R;J{+eUvL*bey&?6f1gx8?"
    "kTG7WLae>0Dkv_rA1X^BNun^OGAC0hLM>w(?kKe<n<N7uqp54FK%{-DR;Gliwx~+5=ctP)kE_owaIILVnH!6!L7F5WnirLp^r}>&cC5sni>b7$4Ivn(!Y&o9"
    "4ye_r+o0r~yr|)+*sAs@At|<$QmF|jX(EFv^RRWVg`uaeTBvHQjjp1r(X5ai7_lC!PAK9db18GAEwnkUekqcWzN8<mFsvanRwtdL4z3Wa@0TMeCM_$YXQ-;L"
    "b|{Cc#-TAIR}Uwu95ZgDbfk`}ORU|Qv8s|S{i)n8JSb<aUM7>XNGf8gqqUQ%7^wT9vl{cJys8GRf2`Q046Q+>F)6OB2p&4K|FK;qF{<wpccxUWVyXD7zbb_y"
    "Iw?9Tj~f58wwO_-119&cyed{Itfv$u6s)7L5;L3|N4C$dVW)-_$|X}NovK?X*PbY=;;9I&uOT_HmoyzOM-v7r;w)q;KcVcX&#CI68ml#^l%(#mAg$9W47BK~"
    "m8jP<a2T1W&nic#VXRZAC^Dh2d8pB>Xsq2T$S}{Y@}709&M4=mt0}^@39Ke4aIEI18K@s9t+SA+LLhvWV5;*Zq$u00zodw)9W>n=bezqpd!{j}8?8IAqaxig"
    "gQ|xmP^tkXSga(V3Nm1+LMOPZcco9Bt0WJs*r_d~%B*s#Qm6W-pDcy2Z#5q&J0kp@Z=G}~d?*96!6P^%3#Y0n@2tHZR<pgS`y~{!yQ}84imTtGRG<W~-!U^Q"
    "1+(}v&?MxX+^U)+8={J@)1TlZWvW-A<`i2iC9NYM<R?EWtu$;ZG^?2<2ck_Wk*TPqx|sE?2&yeC5HbF%Ypnb>l_s;Pyd_~K?5ho}h&83P4W`60jI1>#z%*2_"
    "#jM$<v8<%3nJ2I^<ss6lNvvC^x~yxMDl`bI{;?n^LnmRY&neR<;;6TinWif$V5S-=Jflvie5*?_ttPiFzNeF&awlUhD62HABdY(YQLH7bimX>EtgN3KN*{8l"
    "{<_SlMJcAMk23WvsWxjMIIJ!xH=%Z_5-gQ8TBeE~w3MBt*QMX2B(Kh^$*ZLx6_k3cNs9p~*{m9{&@6zaBqeXC8=AwLB&8@Lbg8haajQ5Q|EbBTAFSLZZ=_(R"
    "zaS>7aHw)9d8%6^u&ZCIP9dtT6(@_TRv-$TR53*)3L@Pr!W~&9fTMmL)2W55OfM6rBq$G{JFB0i7BGII2d!wWFDZU01FF)WSR1^lS*)WeubK~}7^;7(pp~;D"
    "NGXY*0Vt9vMXKE=)+K(SoSMd{g{S?cA}Cp`s-=A@+Nt9zU#m|l=pz}NfT&_C>?h3{PppTeLMR0!_9PXoLa|;S0<1EqLn!02ma5dNry%jE=%h&?k|+=`WF<eW"
    "eyQlA<|xE6NE?}~XBEV*9w?k8<DR;!=&HA?O{{#VSSoHNEu$``hN$POw<!iFT_8Fk38tzfktqGJ0H!{(<tMYBuPMx@Q>;L!UnF8B46O;KJtzS$M6B1Qs4E4j"
    "m?eg=L95-WjUtLD6s@r-S1GftF(zX&t|jECcBPZAfgzWy2(3`4Jf3){L#t4!5v@6?Nt>ak_bY9vvL>7pza=lFjVAq}Ehh1vg)5Pv1}BFlbf#yi_^4Paq^b%r"
    "cC4eJ_$Eayz8=-Bd9LB7A0)z{eyR~A7pY{VHz?O8rL6QO(WddMXRc7LWG_}HF(lZlVkTuMx0~On2_fqys-zGo?5iBHY^WwF(x%k7Ng~r4ua?TFk)>oacD6Ms"
    "x-Xh6U7_Qi`zQA)v8-*OBM>Mhj-%Hoz^raAMlTPqXec49U#dQ#NhYDGOQ+7LcqPZBaUW-$;H%=QoV4>IJ|{7<)2C^yrlhQ>7AuD-Y_!)hA|lVKVXT29C$>nY"
    "8LUz$Osp9wlNflg<tP2C^`=LniK0)XT`?dib*Tuaq^2gT1gT7<=a}CiDi-LcZ7kavWvOkYOR8BPMx`z#Q6QwKiY9Zey{la(-?R8B(;$4S86XrR?yTS`;jFG7"
    "E-yB#ml+AAbtvn!PqXqV%capF>#0AXQmkc`Wvo=GVXPahx~B%F`m1^<f+Vi3$E&)j$tk5FC9usiUaJTxCo0w{)vQ#kGAH7xS*87{fs8h!jj4yBKqPvb9<u?o"
    "PpZWv&>-L`@h969<|%+A<)kUBbgLUA?5mBe6s)|Wcq#I%o~$jUY^vC!o+$gPdb3or9Ibe;&?M}rUbVrm!Wd{K>L{)!ovg1mIH$5DCa!a!B_=l{jI7Qg)-4;a"
    "!lyl@h@t!-w3sm|6O}Y5l%z<a@1@`;Z>5AVHmol!H>h`=Hm&Nb*_@=OBecyXQ=_D%8mV@vOsS@*RUTO?mn=OQxguz+{Vg`2HLVdRaTwjEtgW%7pdZJwAEbz^"
    "FRVl;T&8fXzba=SbF0EEPn=vIUaK4-6sDyzYA#4Bj<cV!)t1_;EU6YIEhsvz&m~T(8Yh${u&N=hi8IG8r=*xDd8mD+b|Q%&;Ut5s>!1o3Pbm*A-Ky)VS(zf0"
    "j3@Fe!zlfzt1zOdT&!-YQ819OFsD~6p(NKRMKAKG+MIcyL?K_3lASp+P9S-#e<emLyr@Vf7BML!9<IfzAu2$rX)2_xE}`Y47ch0K;;gVJTp-n~b|@>OoTZ_h"
    "i=_gqW~|(=JSl6Z1~Ou&O`YnXMko}maj1bQK`Oi`l&du)HYl2@>!PlwU8vTh5vz(H>YVr}KOSQqjws_Okr+uP<|b^iV6VohMWbafHLLA1N~px7LZ?izcQ8t="
    "d@!r9$s7cuqpWbK{HkrMx2O@Vx2lw^c&Prf87qOQk*Im9*s53*gc-Og`l2o*ysT)XL9G+4;2|fdBe0Jm(W;-axvMOyOE2vy>#Xl3iK(Ef5Un{Z3as*=1*Ju;"
    "(X0F)f2y3P=A^8#NhW8Yp{3%b4XIA1crJ4wu`KSd3@7EKk0slbWvSn)aV(~(geeuJA1QRIq^#v8fU24)@}e3kdLZsEW)!F+wVAssjw!Jt!=oN3L>2}tRHz`K"
    "s3M{$^Q&|!Q!f)O>#N9~6|9b^T&Rp7z^NK6BdnRMC#(*r|EKIPu{3|FlN?|yNh+!_^{Ahz+o-#y?lzYvJ-F|#oh70uHKm0t1gAf*g{*+7LMel!>Zww+T_z2*"
    "0IQ&@@t`rE#i@NLU#PLDwXFTCKrNdrxF_W(*fg9Wk1CTd{;K|`A}T_m$f#te9HzFbXR0tW=d0YP)F>b%K&*``q^f8r{hJlFtEio$6P<1*)vPzG1gn3Z6)PjH"
    "1SU?LJgfRArKA-lJ*Y05sjJbXt0gKI@uuu4E328Ru&7cg7^<HzZK?sQ*EP7FU!6&+u&e#46etLvT_?z@o4EQUho>i}J*ZAIbT&yUtEqM-%A?2}2BXHZ464DT"
    "h9n%R@+i_YH7p(^NvtL>BdcdK5v(U69jUgpO)^FxX)(Jl2P>MSE-36JC#>D9cqa?3ovd`M4=D|;)G&`M5*{n2O)F0)N*>*(lqp22Dy$l;+o-p%eyW_TX)~H2"
    "KdWCLV<BT92rSF2Bq*$<i8C84d#Sf3f2hJFKr>7qLl}K1@uzUAnk6>2Q>k94Lmn3;W|fklu^uz2FEITm;V4?A46BN%*{Vt*urL%RcdE7}up4-)1*L^9jH=G8"
    "5~a$dYb60Be;)FyJ~HgAR;rY&KB-Y9`jzymwX9Yb6)P(xHLK*S{i%m8?g}<3U#3c`o~q2K9HY;#u&M^FmL`2C9;r(+E49@o)|St=TPe&nHmUO~IjqLD(=uzT"
    "Vl>vTr!2K74yYX|;jB2K<tecv5+GctysREAT%oq086q7iIWxhjpd3Y{tf+aZM6J~<o2MB#xT=1qVyRdtjVZb{ZYIa98m60{-j9^1Jg6_QsTLtG`l&Z9sxS1g"
    ")Tu2fWu#!DbF0TKhN6e3jw?u|(VictGqw&PTeKJ?o250Pfhqy5(4F6&m#*ZjJ}2uUn<&;K{E+=939QU9R3Wsi6|6`zQmja#+cu3HCLT^3AE?48^rR-MFentH"
    "nJ87N8zvE_Q7#HK@HKv{f~4=P`K`4mS*39>Kqq;vPaEJTqa?yIQnqg@AF5lmEhh@M{G0$QP_R`js4(6l2Q|U5Eu`x!o+<99lprFcg)FO>46M^8uqL9d)37W!"
    "R4O<o-!&AW1|>8l=qL>=Pbs;i$|3JIvZxOnBe3zS6s<+K@gShAnYWCqBcsPEOgI8CODX8L0ja*A2Ch%53LH)vJ*hXOpsIQ+mZk(K#~os*KOI&oSUK>hD>OB<"
    "Ya$LU45sI)$0DC6bGS36up3AwG9NZA(yCN7^Q57(`XkS%ccwQuk0VB}&bWT0G@k9Mcd3&cFruL-SRUuB?=1(ZU?i-ZUp5W4E;dJ{&Z%^({;KULq^$HhVytW("
    "wkUO-;G~$eygb1qMJtOi8mLM($0)-p>!Reji@Rr-z_Xe>f}%aGB&;H!=_zI;^c{4mAEPiLQ7h3oNIJwazbKlLm$z)FK$QL|uAhIW45?Y4A19@_P$N_-KOp=m"
    "-l26hsEx8Abv5`UlPUhJ$|o2x;3)_;uPCr3eK@eJ#wKbM<0-|c^Q-+hNUDsfdntvhL8PIo-?WJ;fF_5mG^?d0(W+x6FQ|YgVY(VA6r~L(tRWYyp&d!P3nz;="
    "pcAyH6(-dsPbuE51iAkz$e;ooU8<9;E2wa&5hkQ5=sb)e1ERaAMYljY#=4HAUMO{>AFNoK8>t?*+b9Dn<*Z33iYj0<QmwwJZ>rL^sh%&mE~UMzrm%7@j4m=G"
    "EHx^#lcz(ak*hB(u%KL?3oSCFADFlx>8d?2xU#x8(<6bRur}wXHmyJ;$Pg$Vo11g3wJ2FQ8L4QY)~-FL5v+^2z$HW?I=IyuOemzRZ8sDy)U55bjTl6x9<aVF"
    "bF34iimG-eR-^$i4i&Gbk*K$!>?sNzIXHJAtuSt^f+Ve<mY{E=J1Ly1(6}=xz9a)GN*&g$U@6!#xhC4Pf2k=ccA)Gx>ytmOpSBvRlBy-AV<!?VQ>vJ&DXQ?S"
    "nW=@Kz@!VK7dS$*;4#dk?V1Oo9Ib;NYN*&boU1)1(5Vg~D6B`U?K8-#gQbutW~&1-yC`=lhpaX*i>$jPOQ}{Zz9{?}t*l9`O)55}2b=>Y3#B3)))rhgWi&%C"
    "TdD}FA+Vk%z^dsg%qTi3?xC2c8Y4(7A)(l#$ust@u^Txr%9*~Pr!*<5k|OCIuCOgExEqbA2&z`Ba57S`<f((I+N_=&xTkiwh^oLQV5sD)oG5K1$EsDUo3+?5"
    "n-{*Jj3h*-$)~WalQeK7sUQj`upFiwgsXqINvPW^%_W<oOedeQ$*Eo&J2O5hd?{b5I;udd<|;y|Xeg&D<uD7VW~v&ivZ`1u|FfT~v?ZdYzO7j(v!gJwn<>nw"
    "S*&s^2&e<RZY&ilT&*HGQmAw}!6ly@Sg(z?>$4FVQnp??Q>L`1qpUD2HKdLwcB;*&psS1~bE&YSaXF<loTtqx;kUD+O(pT0sjNmUQ>yu__pD&I3n{~%(=;=u"
    "R;m{_0j(P;&ZC^HXR0qGk+NC0x2g;^x~kbDqBvKuIijngZ7B(()vNR^-W3|9sGPE-0Vh-?Rk1{@pPrL17OW#A`l=qG#3&#f&$D+a&nZBmd7-o|gDPgZU?N~P"
    "Gbn*6>#R<^P8I>KoH0GF`lm6hCa5MXNGOD?xvV;+pEzkJ%&7jF&AcBvQm~7pbE*g_Wv-bc)*uHkXRDv9TCHj;jVc<tv^+Gd)Tbgk?kIgZ)h0-+;;hZMC%nL_"
    "Cc8;Jx2&`#lBu~KYOE!tQ6n&)Kc@y71g%s$MLpWL_Mjpk_qE9=xTC<N3Z3O7T&z#8>?9Pr;;gi)6gGXO{V1(C{id)O*gDgtMW|>iNV-0#Zmc9cB&^dY7&vFI"
    "ry*dZOR0;gU8-L+AuJlK2r8(md>^frJGo`8g1G~((Ign22_DOu!YC~z7C6JEvMh6~O{~kScqVzdlp7K{%BgFph^PIwfu<L$MJg1OC9IIDt12WaZl$ZNeWGrs"
    "?K%Xf&ZNvBQn0`=g}m0R0j)rhda56)qpSG0_Z2*<ogl=c@T+Dhj<Pqb>m}?mK`5oLBPN!hSFm0-!8A*%wXmwShASYYa-iFwm95CG9;jX+fvnD~!>lYQ8?IWn"
    "kSb`ZE;Wj*Wh05L`Kk2|b*O!-JE!Qdp`z6sZ6wIB@u*2PCaq+w%(En{NT-Dn4z|CwH7IPT{h#71ye;3SE~q!AQ7QSUcq)*z7c4oa7!^UL_b7U&tS}3mFt^|("
    "Nt{wCPOXk8#UnZ*52f|2T`26Q_N8+y3ak(^<*UQ9s3pH9J*5d6+pNs2i?)!XvZz!j51Yd++ZlA7Xr<pE*0F)C_b0<9^)dafS2IVfz$neE!6!v1Sgek-Z>v2h"
    "f|2H|XqvgS8n02OOCXjoqN;VSFrx9STCupOAhKAh;hg-i;Gwr7aUU?ILzu*^iL6$rxT@Wya;G%1u`qS6c&Z>I<Fp$j*{D;gv8!hpnjBNE!z==|=BV=~YOtEF"
    "WvR2Mv#75nH8KS%ho{!5CbV?5f+!s^ZmEi=Yq8j`u&V&A^sB2Wk*l$=W337$e;_2Q2rAC3hO*VD9ka2mo~Ng%ag>3jqAB<&D>N^kpe)ax{HSoKilbn#IVT_~"
    "W2p%zbR-0|cC1h)nYHF9rm8R-45hy*7AIvXz^t7i&ldTqA}RK%>8ljDai;B}Nv0I7m8j#Y^pzeY=cvFZ94c5TCMSn7y}1XbyR2}u)~Cdzho%%Ggr~`{XE6Sy"
    "yfW0Y7L(JZjVw+p60F*<Cn>C?vLf>(|Eq~BmaR^#Vxak?&@3pYji?PDb0%CC5vYi%=q24Qajf;Cx2)}~;H(fSs-I=5C9J`z@RjJHwJbq2ajP=3VkNPpfiWVm"
    "wV$jV^eVHdrz^Xo8Y!8n5FaNc5uO7gezahxcQDeZZYzl@9IF(ppRCCsK(KBl8m-lgfU3oxGbBhfCMiX(S*qNp#~w&9EGpZsE4D(bUaV@WT`0gHhO03taikNd"
    "EG;%E>#Xmm5HlYi2`ynEB`KaJR<4X7ax0Cn*rW%pBB*OD{H9Q{5j6-O$Eq;1K&3M-0V;^7JgrhL5Ud`jl(3sG2Ptf$9-+;si!4c}O{+~Dx*fo&p{A!cdnb^k"
    "_a02B9<)m=e;5)hGbY?9q#|Lk?j;sC8z=QDc@|Z#BMxT|Ppsl8RWLB9z$L({1GMNRO|8W+PXeu|aIYV%{ifTfNvvC?86>WzQ>(tD|E*0X&!onzO|e#&yD^_I"
    "6Rd@+lq29IY^>R&;xfsfWvh0oj;f+0TBKvN2%mv2_Lokj6RSiq^ClH07&dgLP^20wF(~{aK_s0cfh1(9m$b302&ylw#j%?yZMEW}*_<3F;+lx8Tc{4OiJNX7"
    "CajU9SS)lPuPZyOb1I3ZNUP+kPo9ja1|~eIjT$nKxh&x(SgKg4$|wUUh@)OBYN*1bVW~H&!6+}PwyDq|1S!9(@2Qh31*o4WKPrYGt|_D<At<N<DJBmjHz?Yx"
    "9;eHw#-%Z%U@3$qrKk?6AS(u>r5!*fVWMIss;By<8LYOc4y=$X#;6!8^(dMv1gN#6r>iQgyQdr{K&!i`)u~6Egc#c;yc?e>Lmn!g)~PC{yQu6ecc}|0b*ibJ"
    ">?WowkszF`pe7v-BPp0G*`g7u#3E*^U#p6%f+ck-1}urFD<T0MX(rn&C88s$pDR|P3#>{al&gg-$*ZiZimZ*N;jIL<?kta}X{l~9n5Ka*D=9pm#jtH1x3ujQ"
    "Y_!uMTB;YRhO1(rW-0%o*eUL;wkVpb`67O$i7~jh*C~xAD!6+ogej7%n<)S%-lbS6J*ud;x+zAj!J#RxI;R>d;3RS=IybteCaowS8Mbb>E+^bFey9Z}G_@VA"
    "R;#b6iK^x)ucte*RICN8X&NZ4vMD31z_Del2eCk|Fs5m#n<>4d%&E1e4mCR}5~!RhVyY~j1*(0to~i0IhNOWd=cn|x%qJ?X<}47a3@YZS$tusHNudWBtR&Z{"
    "a<ny$!6*|bUbQZ?d$f)yt|=;?E~JX6aTevHe5~&gFrbyDf~7Ahv#hwQ0<BIoJf~@~jirw%ps5%!p)`-H?5sSIK%87FAEEdx?Wkm@3n~R9W28YMHm!}dsVW<="
    "jx5Bi_AYR&W+eZtG^*q(5GK7T^Q?a;9ISk*dn<;lTdM&r7p7sT$gRMnv#fQXX)XIK%_7b)Nv&I-&Y*~{8!X7IN}-e|6)0(|(4;mj)S+9Y#3Az{b2AjDw3rvL"
    "SuB|={Hq$L5~@TjWGzUoWhs`aA}Fq%KBrMNE-bRK+MeE{mZ`!qy(Ap5&$NNA1*dH#gCl*S<)l*_6`sVUFRqU#0w~R=NG^x61~2ZTh#~r{&Zy?4^CN;OB&<8D"
    "U8_o^jjuy3>bA!z#H#440;F`b!>s=$(5AgMl{I{&kDRWzcqWZ1W~r&FIjf+aRjLlA^CTUqe;*n!y0lra2%=Ub$27$#s;;>x5TrsHV;}<^H>=S%FR1OTV<|qc"
    "6(uJxLL!c=p|*dm8xWnTe6gsp%O~lw-lnoC%oxV4PozSnekm6sN-H(9(JTBa)2(+XrX;N?3@|pRHYm_AAE=)yE3j$``K93|jVU*wA}0?L!J|-}DXQ`((4tVa"
    "FCgYD_aXf>03F`35w*juH7ORXQK+4*;-@$!j3SAm%e6KrfhSX{1TrbG;WJXJBB|@F_pC*!*a=0g39L4)VxCkh&I(bs3!XZlS0y$io~9WysjCsIAg;W$aI(i7"
    "y(<qWU#vo`aVf^8#jL!mgQ!8Pq9O~XvZR2sKrlP7^BfqcpSYE(d#328WGIuYN33$J0h`aThO2BQ1h&DfLn}9~hNc~?B{b9_l&g%Nq_W$xjI5k5W+@V;NUbKX"
    "5~isrv#6yQ(52uqaj4}X_8y)m;S<N7Ev*@+e6bZK_?Vrn>#1BCII9yJp(<M*38tnX%9~=SN~Hg>Fs;)vl&S0>u_$Y`Ppqz}{w!yz(W<4Zawkb0@F}$r6{IVy"
    "cd#NDbS4m&#I%g49JJr41+5Vz8LUw$H>vEZFC<T^6ev(A+$p@O>M$Uy`y`?>ajbkdQ7H8#GOZZ3DxM@KIuL&_bDX9ms-Z$5AuVRBxe7$2aw0k#4k^etC^6f!"
    "T&s#IE46*3eJdK6)~M#FohON{8K>_rBczn6>o%XPsG|!sWuQzf8#SOOCL>5FV6-;1Dk4WOO{a~Zf;4-uajab|1RZv#?W%>e&8!S1Sg32On5e9&A+~m`Vzb&V"
    "Wg*V2Jr%Dep`sS2k}*gi<E6%(hNvQ~j35NJp(V*Kz$t&Mb*z!GFRN1}i!|0Kl&H5V;HY7&aHf}}qNqWv*sb-cLz;~wXS9_w?YD&~U#UbH4yyy4)1s5K(<gwG"
    "bSNvUgsddIkhqqoVXNUQGAm3xUL+zWk*$0k{=7e|+qhReu&HhwX%RW3Bdy@3G9{WQT&i{}{3Y2tMmcM{qa!06CcHx;;v-q8pelr(RIJ%2%B;CKain3OT{tEv"
    "u_mB7L97+5MYBw;GZ{Z3hPr&ad8f5F&>Yez3NgYgd7bc}`l}Hjn=H(_MJbJ-2PVCvhax_#jJPVSe7p{&5GfQVxh6lWgsKE1kg%wzd!~sVt0xL5(jpqZb|o)2"
    "sHny&e=9q;As3>fk}szxKB8=^n5YmW`X#ZVL8t|-7Ckv9&mbbH`MjYqsk<qp;i4xaF0S~fAtyq+<*UH0s-|=%?y35@9y}5x3?>FQAFNU`@*!QT`m2+;skzFZ"
    "uDEtSzp7-c>8y^Zo+;a?d8kXNcc|VYldQftbT~k@?4@2PeYP%|nxY{ny(xSgZKe>KnkuuoDJX8Lbu`4Khny!h5vP5q>pIsdWfgs_cDu;A2&of1T$U`Nuq@-Q"
    "T^S&v#;PZ($ER1M4yX+r9U{M<0IX4|8oU{&&Ao&!<EUDYMJ5ZQZW{$4^*9o#6R9IA`l^&5=BCTMHL378IHdKgd?`OHHzrf6&^YcX>M3d{tgM%<T%yb+MWj5e"
    "W;oWWi6w=nkTlLUvb$%YZK=5;#i3rG2Cc!o*r-pdv#JiH4y?_zIyK%Vdn_-wuOQg7#VV+$Nv~BjH62YON;iD0C94@J{hb-8M4=?EXQ*ha^DCVp`J=|IwymK!"
    "$eQ}32{KzLlPV-EHLZ^y)G4W;m6t#}N)y&82)Xs99Gw2P;~y%hoVDF1Z>cRL2{aHiX07lgGpX_>*0q<Z;H;jj?jS&_t{c&xZ>+$pO01u%Fr&k)ZZm2gUpMwK"
    "tg2G2$fO*kbeNZ`$+){G{U~cGsu*UbB_MFHt0GCUw-XDbaSu&8shTOO8896!KB7M<iYX?n@+_Gt+NYVTl(a7nkSZswYc}Pvys;Y~r>qNx>mdZHU@6WxuPT<Q"
    "imG6qQ>lxw`?zeZCZgN7c&H|}xG27-KCgE%e<=*DK(cqWVW;dU!l^JVzN|N`$}CDK`k^Z+_8@{ZFtsGG#w?Q_Au&}aU!|;=_NV470Gv&%LM2@`w;^||*qlbM"
    "^sQW@$tHBIDYmmBz9crJFR+Uv(kL0XM5i>V53E4186X0xJ19Y^-YgBZL8>P$H<aR|i>PO(w5XCMCM_JXnJ926il(b1S*xv~RVB}zs--h1h^@dU*r+Nri6T$6"
    "7^FO%Un+et@FPa7=(xP3)22GCQz(Edl%yXk9w(6~q_wu8e5+;@Yd3ken4qSq3n};~6(u4nwj~oW9<BbWGbi;Z1sU45Nw5K|hpG@XjIH`LI;b$L$*m2pHn)l-"
    ")3hc!qnZGse<n{M3#5LhAgs2l1S=n&M<*^c2RbS+U92r6g0*s)eynFHAtiYwI-AEG=O84xT^&ZM?KA0}9H{d&-zoyAxHih9#3s-skh8zF2_`QxZJ#nJ<TNO)"
    "oFP}N*(iRj-<&rxWT>;EJtP_^FRh}f<hRACP^tu`YaxlNekkauGO59!g)+b&krcP62%&@??x;|(Od|6%d!$sXMyf`*e<0GSWht;KL@9ZuO{EGaSDSvT949p-"
    "ggJ7o`KtS@61h<{WVYp^ud70-;jYalIH~Y6-zu4)upTy^iljX#W;wZ`NSGZpOs`-$ekO&h0j)W-vbQlIB&XImUm<WA0j>C~sVXwAm8t8T3@SvYnyBJ9EIU>t"
    "Mkxj*7_t8+tQg)b60A%qR3<g9KcP9a#vBf!fH`oflcAS4_@#d;8#zd(m>Kx1B{bWti>hijy`w*s!#HlP1FDOvL#@H5Cn?4)6RD}9i7PfLgQ?G|FQ5RRYp8lI"
    "vMVL6SQpTydzwe6GrHZC5Tk3XG^~{&&Z>;K3#y4QPc3<?#2BPAL!~^eiaANCVylWP9IB(FHzrW4i!79^RycwtrYLx!q_V3xWVlK!M5#%j<tMNu%qU*2sUor}"
    "l#gF5F|CxaZ5>FMG^jMRIIxd2y(gHd4Xl7L@U0S_IxGw{P^cs!N1P}S?ksn!7$i9uZ6S3hXR3OsfHJbI;3g#~p0YV5oGjj{f~OOj4XoF!gQ@)}Nh%mAxwJB`"
    "X{6w+^es#%qb*)5FQX|budhWaE+sQ9f2h!`G^T*5NG881&8xC1NT?kYB&!T4_a;!76{bF{L$skRlq|X~O{J|Tgd;nx9xEoQv9Io;nkgVC?<i27|EWZ(p(o)R"
    "Iw`!P$|y52+9nUJoGhawawNB;Ev#~?hbfjK?JN+b-K-y@%qiZfL$7l$n7529-xuO5H<zTVU8JI_=A|bt{;Y{62CVL?Rx>=T(<*$jysI`WccQ~7ldY|^)wC_B"
    "WG?J5%c$+Fr6sH=6ROLti>8dFy{jvxNT3-vk1-IlMXLW7I<pfh+NL6=0wz$b2%a6UIjIIQn=8YlohlTnyr;RVs+jR2A~jtj`yflG!L}&7lOy}A=$=NUX{)-W"
    "maE>V(It|gqpG5{IILu<0<0OVNuoBV?629Ub+lJ3!XqxMho&;80xJ2dO*MlgZ>sL9NS%x(@tY;GfUMs&-76g^Rje;Dot@DpGc>v@X(-XE2`62w?jj(d1f*CU"
    "xw7n}?W<QK#4T7UTes;UQmJ>NccuiFk|)or$0pAy*CP6=P^_sQhqHDeh^q!OuC3gx;;a{_&8XHfx-ogJO|gl!6Q)ifU#z+#8?4r^TqH53mKoD2hNytCp|8ri"
    "7N~M1moj}JimWE9KPajrovBl(cqU=6FCh*XfuZxTCa4`Tg(a-1b}($KU7?;S2DS;fm7hB>ekcj3%(C30S*M>Oy{hq>AS?T}1SGqx@u&==`>5!uyrttI9=D6F"
    "s;R!GMWxrQ93hRU4m3roD-tQF;vgcb9wovv(;zu5E2Km!XsXk&L!~>e7O}vazbNV`VJft!XQ;BM<f&JjvbY~4^r`?TO)M<6U^J>0u&g8{maGS;o1~wvjV0Tx"
    "^(M?GxS%4m^|vFX3Zz=RY9(yA>Z{+Lpspi0d^VV;ggB_Qd#oxZm?zpS<szi3L8x@7RHjj^3lxdBOtq6c0;riLbu_Y{^Qk%|s;VueE2}W7FDdJ+(Wt<t0=q@3"
    "!KqTYW+u9nGrfbVIGA!GL^+H)J*>{U%cDc8Ij8xoDyw5DXRI73ekl<=g(&!|?5uH>Qz@09?k?3POFHi-$f6@El&jk(AfeqU7`Xte>ZIbR-J&%e9Vu8ilB%4#"
    "aH#L3VWvzs{wbxdWV%GGj2&dGS%VU+)~S-6mX(1iORKdg7$~Bu-Zq)EEjI?FEUg46yQr0_GpCL)za$NyOrd)uYO8OxQMnMR2&~7kUziZMza2ZQprptzS+1uf"
    "CbFcmhp8$i9xXr}-W@b4i7ck59HJPj@2PS$7qcBTcq<;NRI#J1BCN+HT&PB#&#W9OrKQ%cFss<BEU<y9f~*X*6RcyX5x3bW9w1dL2RGfcB%zhI!ma)$w=S8l"
    "(IV-qA*`dSGA&!Gb1XzD{TR<9{wyD##x=R9@+^X`>7{Rw(5iPPE2Img@U)n!CZ}bfE~>mKZ6z0{AS+R{QK@#Qogy$XT&xtWoV*vU$0uT;c%+amaHX~^7N(da"
    "L^A%VW}-Eldn_2Z>MrxF04RtW8y`z1eXE-}GN}5ha~P8>*s4Ib4L!Q6yeB<8prfQR=bWpdS0N9)@i)IECb!f$qpO{$>n4(+&!LAPd#vgvRF#t}0W4#&jjy9E"
    "YN#D39j$OF5GpDsm!ui1P9=^c4H+1|L@w+jH8|xa>MK_`-Ys3KA2?;C7AcUPQ?iJ>_oekWt1301;Vus<h^Bie;VE62(<yr+93)vK5~_S16s@PG)3Y<9Y{2#{"
    ">L}N$@+4m#yDdH$fjN?<iK`zVtg4%=O(|y~;;bw<C6^DVC94L$d8xLkyQlyuk18%8#}-wqb*JvEUn10$q&ABvcPl0<4!6-TrmP2`mM66**{b>(*q$!Dk{{_N"
    "9;rR6B&oD66T<DHqpaAxh9!x#=BT(OY^Pp68ZaBIB{coG8mw3*_$c8i1rzY81q}40mnNpG0hnXDT)DwGF)0zL06R1zfS-;gktuB-eW_%r#;g=QVkJQ&LAXvL"
    "{;b%!ZlC)nASEcNFsA^e3pG|eTqtX~2d#dn-L;u24h|2YJggd|Kq&t(UmztZXDHz+{uOkk-aGgp-#3Y-!z>J)j+_>#wW_i#<GjDDQ>#5DHmo2iv>TbEOCnad"
    "N~rcJa4f4pd!>%Cc(kIL(<LRXM4_ZBH>h<h5Ur1?&AWgpPptK+iab=iI5lGt7_A2!rX&KRu_G%!MxVZy@S@(R2P#4~{4R}^IjnBBM<5QYXR4;8&Z!nS>Na_-"
    "|0sR4m!LbPAF5X=$))<NSF4?>>nUj@f2c+_^RQbsY^mI+89C;l8mzmlsjGG*+bE@=Nhv=#-zU_o>@-2G8LQ|dsH!<6J+0iUj3f4-uQN?E8>*(Sx+487!yV12"
    "o~&6J%c~wFEv+QDZKVgQF|0<YY^;N*DL9fI4m6}D0ISBROsuV{y{fb)#SdhqFsA4oR;YulUZ=J#Un0h|QYl}h1DS|7fuLfpT@i<?V5h39!5m*D4WghZ&aBa@"
    "3NQ91jHY=X0yr8f%rej)@~TUpW~ntN9j&=EWUHvC+N1ugIVYg7{4r4_sH}W4m81r=qpF6baim2l)fQT*Jgz;oc`O?z5FZ?rOs#pTLa0Hf8mzpljI0A8V6zFe"
    "f-IpK+AhW#UZK3Gi6ZAEAuSuK+bMuILaYTScAM0zoT_87sjUDgkg#`=A}Ek7f2a|uGORnVD<;??oV9(h-6}39@uI67nk=NRlO3)n4<|sZEiBfj`=uMIY`2T1"
    "y(P#gH>su~1D~TLPB3h(rzT>n!lp5#fhYAa^QfP)*r&2Be5rS(3#>)2>YeSSnV<C?h?1|ORH(wMB$!^T=eQoE@uMZ7N+?{h!7(wTHKhV2e5@L(b|{1{iJ~ef"
    "-x!%D*Ql|y?Y(y)ZyB4kf~#z$B_0NozOB5nHzsQvCn<uq5iDG&<Sh9o=pizoWh=)f@u<KUyD9msRH($RUm%hws4$(MuqVQ!ZKd@rZlhPEAgg&SvaKVSskiX3"
    "@+8oy7^EAm<hT~7Zm4~z?y0aN+^kKpzn0l4J*G9ViKUOJtQ764=qzwHBP@8Sc^)#VO&I?u2ey%{xuiU=<tVBw)EV@mv8z`W_anL{t0B51b0}S)g{fvVnJBcV"
    "!6izj#HRSO5Fs6~6}e*^&>)2x@TPvE^d{1%{jAU=da{BfE3Ks`{WM{$FR`eqT&kBLoF-=|MJrXX5v)h67M+qRJsx$s>_D+4psPtTTBKV#VX2EL&anU}qPAwJ"
    "lez^ucB`Z%U?R(->8Q>qh9zaI^r-(R*QaDV8a$-5mMMoRz`F3H$tnjM<|#X@ekh2l)F#}uQK&a6mO7#$^(5yx%%u7y53U?4@T4_~Sh?r88LG0g1|?9bwK$-u"
    "@uw9k7b2!8(X8IN_a%*_d#mQ8KO{IQbG;Fxr?s;fdLp0}H!QcMxhmx-avAxm*p0@h>>~@Q;3a^$gQ$l&5~@0_{2&dt7ABsoG&t|4&#4il@|(@6wWg|~8Z5e}"
    "YCEN@a;p;_$h+|}wYj+{xF`1}k*OA=Rw0<Y4kN6k4=OFHSEnH;i?F9C*eE|VEu^`%6CZS|vZvuS)hLZ6DzI?0q$Hc9%B#jK!lZ_(Whp!y{UZV(ysTodc&QY$"
    "Dy$Hw#V{nQXrX{8?I%B=KB$Z=imVH|K_3LB#wHA`@~CGo!ziRBRW6gMn5-(FhO|;AI;$Em1*-WeMX)ljC#7N}N}>d)wWJ8Pa;V6p<*4<jA*=|j*&__4SF#zf"
    "LL@+;cBh@BWU7A%gEG`0<fLdOw5IGNbf`_LcdU7}_NNURBP1*)+$A`y^R(ut^{jELWhfk}+M^(>n50{#CNJJ47bi#|yD)sTATo9-FrH<s&7xH(F(PQL-ltir"
    "TqZCG)~LlSr@2w8#}>ON(G|zCVyBv{ai0*bV5_|#3@=Kxx-2RsIxS71A*qzD|0=&6maH?YdLJgL;j>;7K9cMrmod7ioSRmvt)_@81S^giA*>=SMkt*nR~{Ry"
    "!>ll|XO+UIE~_e&+o$g<$0#GQ?x=FHRH{&z7cQKz4WO&3FDP&*StO^lhAN4mc&1;hR03(M1hc9la4sUTxvCK>I-W5YpsMJoi8EClzNtj3JtbiuX`&x7N+2(^"
    "XB*WbN}}8#TqaPe5wwP?bD%7uuBh!TTc++K7NI#PeX-B1t0++<-7$W$$uNnY<EPM|?XBCLg(VCyqb1?3u9sY(s1hi*VKV!v;3bqUC#;AxBqidkL$CEU#j_?O"
    "Ew(%`5~zx)Q>UG#o2a6uI44@I!K(@&i>i?`tT9BlA11LXg|!o`?Wd$E_o<$nhNU>JF(iOBji>~xC9GkqW**Nl6RI&JCL)%r<R$E@e6}^ThN&1XsjQtR?X_*D"
    "rJnbqCal(}+NBCCuO_#wr>SWTFP^3oL#?u_-??Wk=OZbs%?K&2%O-)Up)vBP@~lH0->1qSry{?#ogEP}BO{xZ1EGp5*qHIE+%p`j7o;7gw5U3(|EF=JLn#fY"
    "v9_+LnkuX!O|v?xWwdY~52j?MFsKQr|Dh(Zv#bb&E2#vhg|BluS+|g^EGk2?r!gA5WT><zx29A&-8auAXF3<RV5P(<%cuw@_Z=-LW+qK052%=s11f^LWw=5-"
    "Y8*r;<U1ZDq^F#!4=e{Ihp8qpBB?k#+^UhF=(-~?;u|TvU8rEFUb+^lTdE_hTRf~cTdc6SEv?)j>A1kB7AxT?j+nqG{Uj?n{1|7bG^%|pkQr5}&OJCH0y-qM"
    "XC*T#8Z0U*Hlk6eHLK1d+nSK9Ppbo~;U?NSgQv#0ek0hFD3&5Tax0@WOTDTni?L5Axu@!}YbbRqL?W@MvMt-7SgMaJIXw5N4m$WO?Wpml6e6D{I~&_QWvN!E"
    "*{Aa+MWa`^f}u_)G9^keCa7C83n-VUsIfq_Z?SqQld_dM60ISus-PIBzNk{F4I<ee>Zp4h<D6tOlQ<?gdaA}OskTiG5h*Ysi>5j#b*e3|i>WEOSEVp3vK@gU"
    "i>M7OHK&HAw<b5NYbkS*3op(qe5$E3Dj0LByf%%cZYR~OBdHmvI;w3oyQrC{lBIGTE~9=VNwxGK!883WWu{uJ=$rAW8Y};%d%CzQdZMf-6{&=(7NkqIXR8J="
    "aiJQL4k_fe9V!~C`mXe)9;8~P|ER32Pp09cDk(;vH#$nJ!6E~#J-Ev_M5#O_KC2}owVFJt<e@AuL@K!~m?>DKJu9QXT|EY^H6W}#d8%?f`X)7}&#|Jvd%Soa"
    "+Q0oj+@(XCqA9|sH!YW?d8^+bW-Jb@6|1N{8a@}fhO9{{W4(2#MJzR-fv6U(Xsg+-Jg7vz`6^PREj&ptzpMy7D=m|kNId8y7Ac^p*SjvaFQQ^S#4fR<cRQc1"
    "NGlPi{iVnh*r|ays-SNW*QrL6At-hvw!ES!Z@VQlf}~R*ajKCfaH&YDO1QwMYA6CA(=5NN04rX<)u%*0A0)FS4yjkSNGdI});H)ZX{^|g1R{*3awexF$tqZ)"
    "6g@Ad8Y6e8fxTTkOul%b?krX*y`xa5Pbs~;G@zuYHLJ>?i>#C;{k7z(tgIQf5UeS#Z73e5f3X8EHMJP25vj<mk*N`^Z>qc~i>tt_=qTo@IH|g;%&bH(o-paG"
    "IjoANMy+d^&?ayxJ1B0f1e44g)U0r|M<|*q<gv%7&Z(Oz_9c`Ztu9pz$*T^jDYVPC>LHP=O{$@)c(5+8`Jk>O1gwlGhpZg6qNZ}Czo|^2CaD-C@3SJTcr#C_"
    "n5o*Ug`!NXnj|)zY%@WkU@2anek0E$Xez<9WGDzS3aHyCrmNSr?jS0p?Xfs11S{?*N~xA97M!%JV<wv=L$c1Qm#8)+i?MRG4YZo9o+1RPtE(%l-mD0=izqv)"
    "(IdVmN2s7E&93;WdaRx?<0Am9AtVndMxgdFF|8t{?X-okTPQRv3MM|OU?AbC3MZba*&+t1r>iY9FtIMPmZ;vI;V<B$L#V2$p&6YlAS2BuMi@ab4XV(omNAN~"
    "8LAAWC#JZmQzT9z#;hhNQKmn)A1aTnKdxvjc(f(0o2cKU1}6BOBo*Vbmn57ZhbO40FQ<B@buO!^-msXh5G+C;FtCCwVxi3`uPYcO8!W+~5vFRUN+>_3&n0HG"
    "8mm>B+A1M3RHHqx%PW1bFsr7iS|+cpj3`#3=@#6erLg;`y{$N@c_^bM;4p5h2CNCD8l~|h&8o>Q`>c+vycravC?|<8%&OI=$*a&U<E%QQoS_4xN~<X<Hm=C5"
    "FtP}-?yRVzVy2KK<)SFByd_E`QmC{irzvMHlBmqG$fCoMvN4Dk!Xx^mexdFnH7JOo*Q=m42&Ad4z%lx+DyN&Y!y)`0!>CCqM5nPR8>FVT-=wmu5v-o3C$wp)"
    "Vw=~fCZuYiE~BrsB9s}dp{wGmF)X{MgC+5-Hm_!^ZKfQm2&|5(@)=jG$1mt9p)Ba3POImvNF~@P6DiZJf2GQyLm<^PtD%0aWHVWv?4bCnuPcEhi6oYuo~7!k"
    "*|l=0X07X{2`(6-Eis&=TbvoJWTdL79jD7L0UhJ2=c^*B&YfJkqcZWRDXlg(pf2MwPbhRE(Xjozez<U`eYRmaKp{mWj}+6HT&8!ZAFyqyoT;g)Hy3*|<u!@6"
    "s;dK;KD-pBbRLtWrYzMgwv<}2cPQt+IIOuS0Wxl}Cab<T9VWLWr8T`F+^jsTd%B6Y5v4penxN*Qkv3E&>MJg!^CGgQQKhS`DJh63mlnC2rJ{BtioGr%2Did4"
    "z@)dJ6|fd47_ADY8@dD?y(*unsiqR8gQ^&~%Nrp(IH?1y4J5+6+Lk4)QMYcczOEA>2CE^h?jv!WkE|pX;W#*>sI0jnU%Xc=XSAFpKdOVIqOCzGg(wxiM4{27"
    "J(2b(Fs6XBt+`<$CaAKmhptjJ1gq$$gRTIqa*PKkKB-BvM4$Sl0U|T42$avQl_(V<<D~qoJ*5yeB_v=hrKtL()u=<Io}=C?ZmNQ+DX5f<`6{b6Ri_RtTPDV="
    "mMI%Cb*Eb*Ww!34<0ELL2e_&*ZmP?(X`yH($uI_`oFzc2V5DRqb0$zIBBDdBex{eJ!>1yx%C&8(B{kPADk{(*_!un}|D~8AjW@t4;G`0&=cVVYWGEh}{wRU7"
    "Mxz9nGph!&N33I+6SW+po~Y3vL@3^;gQvBmf2=*H0I!y-J17h(pfMh-d$;wd1t>EnhoCzp-l}Z7GAo*^$foJ1W2lv?OQ{>I?xr`gyCyrS@2P+#=cll-6f<n9"
    "@2xbnZxGEZu_e}~%BlvgYaco*_N*zawJ2$~F0UfE$SjqtAuOAyA*`jVODHEIS0LjiaVaUUYpf&}2DTTgGNP%drlaH^vn#SA7oC8gj<lm6mL+d2%dEsCoU;$A"
    "fu``O5~={G03pbnV<PD(nxfw+#3~pkR;q-od9Mz#GAlWtS*?Mj>ZJUs@~m5`L?V}*uB#lQSgWZvQz-Y9MXR4BY^X#ng(xJhySAyU9Uq&dA|o0o|EIhs#jSIs"
    "dboNjG@`qrCN%uAJ}*g{HmMD!nXM$Pfh2;M^(6J0zbFo>ld8D0ojLX>wxCx#myOjp?<O3myRGrH0=G0SWw?$v5uy94!>TzX;SztJ;IkN@s2WWr#3hS0(l-*g"
    "V5C8;U$zgc8?5RP9w?EVQ7Kt4EUUe?T`0b*RXYT(jjpFQ=B_EN;W+uMW+M)uL9&CpMk!i2y|64ORy7f)q^WEtHY7us8mi#CFDbOBZ-YE2(IG9Yf3qPfRlK^e"
    "8YYb!O(%CFs;HJFH#&SPft)HSNug6GDw*@QMXBR91fYE@d#h%*8mGdnFE~T4TBIAOS(=5kjwb7x11-lZ#Wg*s1t_E{X}2w`A+;$b|C=iz8!X`}7^~N__$O*3"
    "Zm6ECzpHGy2s+rP&Z2FsgrBlGqaj)<;;b1kVz@J`P`R}@2`zD}JS2!K4JHhz0Hjc=RjOI57b%l5gE%d>kgE)=N4uh>mnns&Sf*DjqN={Guq24KOQ@xu<uM+w"
    ";v`x&?x{<w8Y)F8!KCM@D7gl?cdHk$rin%&KQF|tYAFb<a3*!3>ZK#BAE`ztkC;%boGDqSq`kzdQ?=Bs$tk9!Zm^rEwIzR<8oQ93yQ-}x1FUx`VV4dlUY=1o"
    "D5)kY3M~%2H7UQZnktB;<0Ad5h9<BnIGQG?>=2Ho3^>fJ&>`fkKe+QRpSb9ylNlQx%%Xj&TdGIDSf>)Hb}6tKGOggfUp@$-8K-=;cc(F_Kd8wn4YTaFlea-E"
    "o4*k{Dj_|s!6nG1HK8LYoTox3>LwnnrYW^KOEbK>)*>4#Znx|yET`_Oh$~F27cCI3FDtCPUYxO}{WQ}q(5Z|#M-)!1y*k>g3Z|1OioJfanyQLA&nw|4`Lr~x"
    "mMY7Yvni@31{iy|O(^Rl77^g3FRh%XD7UX9WxFdcE~F!)DXHG9+bQs@XQ(@=lqC`<(IYRc`<fuOo~bE2Mk!k)O)3AloFV_Pvn${mvaMPZ4XUf96D(Ds2pS2j"
    "1({lwl&B%8BQheoYPg1|GZ|B*hp0}dEhZ4U5hV~OG%Dw%HmXn~<uRVCMJ%H(>ZC6*C7WrhR;_}dq8<z&T(B81G^{G9HL5HoS}WA7a})!uU8zhL^Chw~WG<zw"
    "FspqcZ?GCA{V6%9h#aw|qouZ}YN5g@Qzj@a5Hn}6<0Zi{Fek(&Ju=@X>8g4p^{>mPi>Y*u>7*^FhpEr6GANUpmK`3TDysOmc&T5f6RQm={HuAG$t~9@^R-(r"
    "PMmYBUa7hxAT2kgGBJuPtSN{nfh5`?r70n_pRC#>h9Jo%FdmkzgDq~TK`>yaq$VIJO(Y&8m@7@BqNqurT_pb|Ml7?OtEpzE`>=l@;HIFcfULKy#UYQeq$~w2"
    "`l$J<_M@$+WHrT|oUD^IfvQR{yC_Pirmh>aqO{K{KCEam9jei+87UQ>qpPW`H5Co2NSXz$@FQI_%rby1Y^npSO|(6nNvpS}Bdo+AN}b89)}`PkUL|&#R5p06"
    "XB<^BFQi{2-!e_BFOqMYY_4Rmf2rj$;HkHuO)yZc45-4EL#kq{;wW>r6qz_E@FWK)EhsH1^Pu}7r?;XiP^bW`0;<a+eJBGc-Zbwh5~6M-h@^`igQY^Xq$QFt"
    "Iv|RmGN~iAETPV$)-Z6Z5hRbR5T-9C%_9P=IH)ouur%MRswi5iMYIeh6|icoR;bvi7ah!}q@jnjbgOx(Pn<FzFRfj(X*07Y7ZW%vny8;HcdXx};;=g{OtiNs"
    "ma7UjRVg45fUL<W$Eg{wfEik>pC~e&xgn4;$TeQD3a5T3mA4fsJgI7@#VAp$QYlQS=py^G3ahH7Nvz1Q)g~b?bEyHTiZ=Htl^$iNWwmaw<Ebz%nJ29!Tdmcr"
    "rzer1cC7WLVjh09o~c19;GVZB(JWA{ldr$5x3>f>Y@x=a_ol?G!Kb>Vz&2W}U?|h6%$lF1NF@ljT$%4RMy3+0@g#1wR3;Iucr1A(m!zU4!=#cRC#p!Nx1!l5"
    "Wh9!c`>ar{bF!_ph_@J~|Ep-6HLNoxYo$-N!K~A%6sa&IcPp#BfxoQ@L#d@Wu_jhNM;=$Ij;zhRfxgMCe6j97;3?h-S{yPhs3*m!{wX3KfT>odH6VvRls+B2"
    "yCKD_p~1B%u_5f5dZ@!B0jZd(ijmL3-KAr#Dm+~%0HX*y<0q@AFSQGsU7|iEnYpRHVI-$CSDlC)Pd&pSaVX}dq9=+OFQpQ({HfHe^duE2m!s{h-oR$6&%BH$"
    "&??O%x+m?a=Bc%(^1Kcu8LKEHR2}Ikmnk;BG_5>21g)Vf-5uV-pQse84LZE4yeki;0jdC~RV6qfxvH0}%0OeIBPAB9Y{PXw!oB1vDXL8*3MLdL-zaayc%?iX"
    "Mkmgx<*LQD#5bZOjVExsx+hJzE-8AU9xrmYbU6*MMLaaQrKt2JVJpBU8k)1JM=W(Lo}xM_3?ojuzqb86kEL*;Vm$9B->p}x9Gj*p)GN~;W2pl?-4~>(47?zw"
    "vL^nzV;YpGoV=MJIi-uFKRtmwx~HkQQK=~@04$R!j4D|v4Ik93{-%aI%Pg%cm8Kvg-Yg>|LO2JlsW7RT?kp&%9H*J7!zG`mn6|$d7pF9+MyW9^wIEA5cBzf8"
    "-J_0+%OS-)T&PH<H@G3IMyjMB04zKu^{CCL!mFSh-MIRsW~dOPb3Ampa5<Ew^_tfthNX-aIHFNLm#qRNVIsn#^PiwHQL#m*gR9do{g&yn^{J4kuC5EAHz*<>"
    "$1r!T%ci>}L@8G+QLO^4ilq0brmbG7!Kg*4a<C31HmDOQNiPQ{lO%qi^C2%MYbfNUF0Hn)NvLckJ2V@qXr{lY@2k$LiLc>_ZK>U;aWZDH46GHdWhm7ubuzcD"
    "?kn%Ah$%;^hMy0%eUcR?4y}Tme;?4FQ><8}BQGSfQY$;0*{uw#=_r;Y12YsUB`j>D@2Jr%s;SN|AgUU$z^o@O>!{e5Cn-m*v9WHgb|hvdtt#E5$DTK+U!@+b"
    "e=^Y{O0C4G7cOhD2Q9pv#G?tQtgDhK`5-Vb2BHBbo27*#=&$oPJF*U}W+-!}e<gP@GN{ukS|%Deku+AExUlWFa-gXkktyw^qO20IQ>qxI$Eww=$EV1!!lvi2"
    "zo|{Dh&hxWSf+z0M<mlKf-K!Ah^t*Px1Eiwk~RFYAgmCuXQ&#X{V-*!%Aqc%D>Ns(fuqzd^sXPOn6&Y&lB-WDLake<OQ<Wnh^3|}!K!pAt}I)u$2Oc7bgMp^"
    "o2bX5-J=jD+^E&5qdM2Do~VMV#jIGV1fdBsEiJaPl_sO7m8#P<l&21@`Y+m<dZ-mB&8QhDUndZy+NtCxpSIf~SdUMnc{OUb_cVW~<*S(_F|E}oK_dJ$9ihvt"
    "W+~{9w<o<Zg%pjFQKlR+o1;uJt0y;|u&4tsnX39GZ?j)4pr#<KU!X6nCoEO31*vW*WGptN6QL)pA)^en%c<cdw5A9o87veh$E^Pvo*WdTS1Js*#iJu85;N?u"
    "$SmJ8#up$d9W~C4)eXR?(6Ax71)m!)T`K=5-!1&FfGI|#0jaZ?L?*blqo!@5e4Pa;#j60SS}e4uaj@nnou!wk0I7JW&?bT>$~4I-BN`DU;Gq2(^{bz-11Sfm"
    "j+XYUpq?+J-XJfq1fROApcz3dk}1@r9W5lH#i;A5+9_GBvMKkM<EyKsQ4?vM(kK+Fgs38`UMX#_Z!GAh52&!1z@x&s+&L5|!lP0*Ag6UWo+_KDm#|2_*}R!5"
    "*r{<mHlr4&38-HvD<zek9j8De<0-tFfv5;Np*Tgj!6PRwBDoQ%*(Yrv_9&2u(x@-6DJ&(ps3**)n=*$ldLuD6B&KO3GdnjaY9RBghPVN{xFrNUl`A?WKd65o"
    "F)EA}f~p^yY^>`nRjAe}W+FSObF7pqIK9LwLA_-%1u2-UD2=x%!Jnn9ZzSa{)gn!*Y9~RhqbbC>#;lz@Eh|<hMW?>HWvOYfC$1<e5U!dhNv8Rwyr}yq=9%Cr"
    "961Cmge?fFk}~A5L%gdcN~n~ju^EC9D=5mk$Sks>tEdm6oEb$FUbzz{)Tdt{)T?8!6sVD@EU#iTE-sy@1g_1tA}BH}GA!~enJ7`I1*zF7lZ}|EwJ6=NUbMov"
    "VkXikKP@z*1t1oz`zVhd<EzA^*P<0QAFBhXJ+f1;1gZL}%AE75QncrksHr<FN3^`Kp{wVuxDYKM477Qy*CZCKLz{G_$101kt0kW*V<FohbSbf!=dYKnl(H1C"
    "FD1>OuAyEjET{t-Mlo@y2`ri@4XA3RJtCwq=&a?g=c!98UZQ-pt|&gM@3IuEo}RQN?4@(5svxeI3nhjsT()+nWF$`{iZQ;i3pDE}UnnE38zlat$0nJhS*<Rt"
    "E23;C!<DqG<h+w9Dy&YsSfmHF@T<S9K(Gomyf9|0&@7>}PofbgY^W6|M6GF|yr_ezIw8<0Q6)MjgSNjob1Zr&Bs9Pxe5E-k)F=!rCM*-J1fo&3k11HFbhb;S"
    "r6<O;<EtF1d%C%t0H|dncQq9_E1t2sDy6}wSE*5~ASjtEBBF1CLZrGi+$mh9<RvI5-K3PNu`E@rVmCRkFeqoL=qt{oy(ncMi>`ei#--#Y8l|2rQltDfAtlMS"
    "#;9l|QYN4_CKKi*qPi@jNv(|~%%q>O6eu*PR;(|qU9`}llBq1JVK$e!vo_+ZfG1|GQ><hl|0!!YpDA6e;;fk%z?|%;>obn4r<xr$l%v!&7^Bpx;H;Q1*sqEw"
    "thUi8?W!`LsVL1KmLfT=LMON=h^1Vt0w|L%HZkqDo}M+OD6zqrx~MFsI~?Ark(vJ<3MwWcl&rv_-8Fiz2_yM5fhg3gdo_(Ht0-HkII&T<Jt&tlZKQ3gv#xrs"
    "b)kAFcqYWEDjdzW`W^JFI;f?nUYn*TUL;AXLb;cs{3+9`#1%3pQ7ZhUXf}1M&!{;k7$<$E1R5)}o2u3_Q><2~jGzdroGJaRNHyvyVXWIA04Cuae5nQ`Bq467"
    "G_Zds38PjKg|hb`Bd|@C+pKUV{U)R)LMeW*#;fcba4AhJjH|}DzdAS~#;8X$W3W^;;38%st*@}Q?62)D7PqN5qa>@Sm?<5oP^!=y#jS0r?4|6hj3y^NMlz$c"
    "KdkL3)VKC2O(=;fm8*WN6DWZk9vw5aDWvEaF*#Ks<{^SRQ>>pN4L8uG|0VgWrL(@US}2w_Agh_7yEu)lGpSr5?yB*s!kinW!zNWEzbLGva3CflUbaW1@4Iz0"
    "TAvK8UZ#8`C8{Kye!Ax%&nbl_J|h3DWULOnzN~CD6{+8<yrvts&8zRMRy47$-X{F0grXHAuPeqV7AfDFBs6cVIw(7&eYV*&^0+ssb*jFnh^qjrWt%a$jH=-%"
    "q@sAIuBh2GT(TM{45)UoN2=<#F(ua;I;Z$G{y2=TQ7|vDHmHRw$EYqTnHYkt*C&>!oG3CO`X;@w^0Xr~S0?Qj6FIf4^R3IN&?gBednJ-67aUtNjH;%ok1X@3"
    "n5&GbC8!;$8@Q>f4z1iQCNVcEkSJ@ifv74fD>Ol`6(W-+UXXGq@hJ|pBc?^E#j35R=PdId05_j0vMsf$mn{Dv8>rtZhb4X{Qmw_SrKUO@u^dW@$tIXJ#F#F&"
    "1tpIvswf&X{;O)N9<(*7S*(7icqR~_H>}sJnj426IUP7A;U!|Nq&RD=sW(oh45pK(i>(Hx5F}$UIH`V}^(dE>JfBE3F}Q>%Kd7~|=NZr^;Gra`I;+Mko~*;G"
    "i!sEs`W;#;hAg_G@TuXh6Dh}~FRDhUY9*$$=Buf&P8d0*QaH<|pRA#y^`hb{x2l(|<f|zgp&4PS>ae%1sjVrlBdR;6(6mJ%467L}B`A=rF{QjKey!-8eX@11"
    "iKL^dLalz8@+m~H`KhQXbgeccV5fGdaiWtc4l+Wq38yn9@2&QwOeyUi+Oy@X3L|5vO_c#GIF~av&#OPQ&#0*<fhw#wp(EU)D7IN0HzY5uq$WwC0<4&!=d0kA"
    "S}dEZ1ElhxQ8tgI1T|Ww#H(1M%&OKQ4ybh`v!EEG<fyW${H%T}Ou^Tx!>NtDq#<dt|0Z4$FRl|gNiSloVKtw%8mfY!`6eGC1E=99)uM$A-KSS89-eBpJhYKF"
    "b0qL6crj=xkfp|<iKYK6a3*}P@F@Vf9I7`V$+u*yE*W#QR-!ztW4=%)0;Mghzcf8LZ>V0qfTMSov9Fz|@GCy1qo{nTt0|>4z@}O!^Ptfvp`_T9qPfegYB}Gh"
    "Z6Gu$rKP2wgp~TI=ezG9whY-ONu$1|v7Ll5R;(Mk9IZmBb)w}ot)c0$+PcT8X|0Q(AgJ3T0w6oBR3>~Jh_W=PW2{yx(Ks=>#V8)Ao2t;KwW-sh&joC<kf^Du"
    "d?%ABo2Wl6g`_p2uqBPDT$pN}m=#7S5w9hzx~>1DGcdX+o~VH+Cn?*iy{ToY0w!&wr73l&W2mg4E-?%%cPDeKA|Fs7QLOo>hMmtSvZhb4Ijys-^(Ct)GOPxs"
    "iX^@ok*q+hS*#hW`y7BAEh`$XI3TT>)*dXWaxk8((yaZdccTI&Dx^BA8K*9+yd=h|%p5l++pyxJG%TX2T_BXIp`-AtnIprg+9-vAjU~0Jimg>4>#Pc>x2rO#"
    "=%!b!cAzbz0;o}}>nRPU9i~Qz(HcppjV7}u9;Pa+^e~Pe?5y9YX_W3PFeTrqRvE9Vw5y>YN~mhEDXcW0)2bpXST5BlW+(_IZK!jg*e%znXe!*P$}3_m$0|rD"
    "uB4JJa--@i2pdSN94XDKKOg8Saw)AQ7b+L4Bq}zd_#qgraxA+kHz^k?11yQH4lFq;n<OZx7c4#`|EX~;38?j~9<4<xT_^ypH!M`BZk%td7OvbT04rjwhbvnm"
    "ASpa3KBcQ9#4etsII9h)e=I?*@+<?Y%OQF!Tci@LOCX)0q^yf9nkDEZ0VxP9eIg($|ExHv{VKGrttHH;fhaqp(X7g%>neLIXDg?udM$P;4lFCIX02(d?IUk2"
    "Pbi!$0IKmFAgV5{?yR1we5gFEsU%q~@hM2I&@70n4XdNBzA8K_?yD^<NGVkvODtfmI-cIEQ>r2-c&3@Ed8^DP;;jj)R4qTJ60IkxU#O!jnXIRi5G-#bQ!1^M"
    "uBmIIdaDH)(3Bgan5um%hAFnJBCWA0St~THPb&H)#-oy|@+zhvd!{ceCL#^11Ew9Uo~BkN*QsPI=BV?fFr~(+IW#1&vo7r-iK(h24!1m-*RRg10Gj77xFwdS"
    "Jgq7-$`*E~=&UF;dMl-($gB~qGOgvBW-yzcN377LHmbs?s~>n50IY}@9w96&PpZHuo+!2@xU9UiEw6~EHmZHBoGkE%QY)(^<}j)!JfyIy0<nH96|I7z=An+N"
    "7OioiGPivxz^X&A*C~-GsxFzRIy5&ZnXAgE+cLSUMXgu0C9B%0hqwN>bS%@U^`~pBTce>mq%5MZ<*+uS3^cqT&=-O>psTtp>=iRK;jCjOuCD#GE~fS|i=j!S"
    "V<aIa)UV^LJ*l;+xUtu#VyiJF*{sR3{VS-b)hS{q461sa)~u{6ZzDx3DXpQV!w|75DyX?F9i4Y8q@GMC1DREvai=pXOD!j^^AuGi;ii2bGp&7`w=6=c;;dM%"
    "%q&W#)uqWR2r4Nl3ZROmr>X%cYAjzR@tRF6?JSz27pzGvi77#(eX0;5Zj}`xuqo`ON~B;a!X}F;tEoeo<(jZ6nJ9jr)2J6Lg{-S644!SLk1Vn$3MwI>p{wvB"
    "BpQn@!mR}?y{U;O=pU1+o+jlbEGWjL2dRdnu&U0iWi03_aVgC#+oi^<z$C;ePnIeqjj61p>m=<eKboK`ETyI$#jIJZVJaLS9+{}BC9RvOC9cURjH#`sld4Uv"
    "cdbaS!LIe9bFaUeizg4Lcea%&_bU*r%aLU)<){&@Vz0p};ue0d=`mV2nI+mLA**+-Xt7l@Br>j~GNcYE=(NSDV=FH#*sN2oKCX2&U#y;|oGC3Xg)4fnSgq8n"
    "N2YBkKP(TciLAS>cD9T+52-M$EU*`-hcpKv{FPTM@2i|Ffh#Pn6RWGF_N){tg)A?mQYxgYBC5(ST&zy4WF%A{`ylhB6{3I~2(A4pIHQK8XCBEZJf*s<39S^X"
    "Oe91oPO3^O$f@}zW2w-q)F=xn=_r$^-zQHhr>&eT)GRrnFRbsQwI^(>%dNgDQ>}KbU#d1NUain0`76*YYOWWlA29QwyD~wp?yI}71+>+#HZxtN5w7W}2QcEU"
    ";HX<PQm-7Y!l`jE5~s1QFecQdT&e3WGcCNaN*yJ#|0ubwW~MW=a<Mz4bE{RZ>aEVKDXf&T<gL9YWv{BJ39w4Am9nWPK&`^Bl`|r+Q;n9WQLqD_t0_dUuBc?K"
    "@+yp}$|&ZmyQ@T`J}h0OC7I2q8X_qr04blS9IW%F$t=Dr0<C7P+bn#iH>`RbNvL6{%c}^g7p@4bNhq3??yE*AIxM9f9IR3#wkmicxgkoXqAg#gMJdK9XfEWU"
    "2cCl?kfk!E0<B#p)-F0O%B!BP<)=0z{U=2xp{$%Klq^ZDoFvMRB`yuCY%EcxC8GYVcqSsPJR};drY+2?PA7G(CassL0j#<tbFEyg^_oYg1r#%!J}fbxiLIa`"
    "I4m)$%d5Z`4lL*_pr|vc*r$OgDl4L?d@OFMZK^e-n=F&2rJW<KIv#teJt{D(nIV6ni>FvD!>Hh-rL2;VKN<}yu_+?0&M-EuA0DMA<Sq-X+%3tb=cR3_BPQdf"
    "DXR6G$SYN)6eB(+*&;(BpsRW)nJXDCU#M^%{-znOXRThUwj_d}94mgULngDVC!}g6JE)Vb6e}DkD5_{EFsq5EpRMRAWSog8_^CLiAS-vQE186*cB+UW_avE;"
    "wV<P=Nurdlg%>I$X0J4^?XZ%mE-?(5)2zfX>nwXIZ=!g&@T6*~cr*(sm#_h<Os6lW%_+00F|!P<fig5R@HKU!2dsNA8mUkzaH#gIGOmxS;Hf(>i>C6ZjI4p8"
    "wWM3FATLI(PAIvofVkVQSC%ZU`lX+?&a^qL7p+AkhOZ8;CNSZxXRu7Nk*-ClD7AmBpro-W+OGqy2q_1w9j~mdoe^uU11+*JB(D6g`l@KG?W~2cCZrp%eX!lL"
    "a5B@Uj;TX4O|2`d`=(zpv>?i@ZmZX%tRbVdK&aCw=cgv95iTvQOsaOQOfmQ|c&dyj|EPO3#xOf4zNsg!*R5-;R44=~gsaP|GOOq;B&>QYeWwYkHl@I=tD=yk"
    "_8=RrOQ=4hW~{rf1*!8Zt|%_7)S$N_Od_Kw*{lnxgqemXmMpBS-<UzI0i$TGv#y3GKd98KIiOpaKr06=(v~!<FC+`62ctBh{w!rGqa_P1vZ>>y^Q5&Zo}hlM"
    ";22=AV<^KS6*iGEXRZRSg|h6ayDZAADycOxOQSp)V6Z?kNV7qzL^Kwv!mksssjdR4$)@iry(!44f+}b-fVldS53L0+7ap{!;h;vc!k`kY`mDvIZmdGH4yZ0D"
    "V6XzH+A{XBMKPwZw6XuThM|J5y|DAGMKA>=nW<T*E+c%b@U7*rQl}HG)U7WjF{%x&f;9J^{;h>EC@v1E6|9i89Ibqst*5-ObTOkGfUMQ1CakG8M=S>+D<~qg"
    "IkKuK(k+U)Y#X1cwkiOsgeFobd!y+u0H?q#G$vyp$f0haa<E0K&#)D!548%k@hHU`GOq5dqA*k?{3+=eY^*<+39Y3oe3|Af9W8SvC@ggud@E<BZ7GSZIjj#W"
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
    "W2kN!@+zz%U?m!;lPrN0=^(QvwkGDO7A~2n%^ugHBCq$TA*vmzN3kO>%dE+%)*u3~ldw;!6RILC&a7*$!>iz~7^SGL^RQ7Rn5m7hWvL4(E3g?T8LY>#s;3^a"
    "!ZjtYnJRa-M3{Z96Rxx=?yiQWm873Bz^ZSweW$>psTg>lb+AFGUM&i#SE((q9jry5?yznwcD0%;nynwLZ?HtJ&aX<bbg|hrldeCQt1<H*zM^rl7bPeyDJes("
    "La>mpW3T|Qf31G7Z>-v=h^+9fO|9K3nl53iHL|a)C9qPjxg)-~yrjddXRHw}gP>Bb(y62|pRX`9*sLF_sI4ff8nGHIw6F-UEwKlxgRIP{dMb7^t+HUKpCqNL"
    "=%od)LNG71udKneWu{Q7$uN8*xG%S-KAaLYh%9Fw<*J3YX|2koNG}1ZHms{Ch^>4rFtf_48nXbg9;6;I=r*aU;IB|Lys)h+0<96O0VZp#KP*O-xUaA^6(F#z"
    "Ww8e-(Xlv-G92_IHM6EHNT=%~R;m#;t+$n#Z>H(3Jr(M!K`Cr0!!7ErU#dea6)a9Bn4};d)u9nAx-QEsB&X9X44$2+jU>US_N?Zq45?Zz_bC=3Eh;T74l0tY"
    "ajABsou=EVJu3Do0vwzyxgukT>L_k1T&m(A3M)~hBBdQ49GG&f<g4E$og+OROe=IO3now`BP=ngQz$j5&nVX@9xgMh;jNJ(VJn@cFDS|>IV?6PJ|{7)t19EI"
    "Yb?i}dn+6uuBslT|Ef(Wf~cV;`YJV{B(6}aTd0+-v8hX<K`R|02&$Q;gP@tBX{djyl&GeyyCJBcCM&k4jw!1p0jxo*D<r8Y$)%_&G#>vRn68$n)v7M8=O?16"
    "Q5?7-yfW&rWS=&)C$1GM7&2<G*PUaqn5?p;BCtELldsh-60vZrb})t{J+zdpBc@56K(BSQ^Puynu%!wvj4&alQmHI4CaL+XYp5uvC9Uu%#wF3KX)FOVX(>=D"
    "pCx0jA+AuZADu3)yfr_xBP)X{5+yw|4YGNxda#Hn$d$jQiXam!@*oGOA0_T3d@3BN!J?ffP^`JD;U|Btw4&A@w<mC?*C!w#wybTfE-1k#<DhRPU@9>rAE{HQ"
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
    "aIyWCi#0!_mAIL(wX6ZFB(GkqO|}Xu2dcz01+?ugHYh|icO}1|b2GUxAGF)DV;8ij;HwF@p|-{(_oloou(-^u^sV$aHJ`64UZ4`RPpOQpsHT&#PNqmQH7j|o"
    "POda6#jVmOcB?QXoV5n53aJnveyr51+_Ms{W129hWULRV=BWrG7N3|bP_62rJ)xtd6DAof2C7%A-zxAXn5XX>94uWc+#@|FH>@`#r=jnp%ATaHGAxv-i>m`1"
    "Tq_8iE+i=|o28<v*e6G#9->yQ11ayS1S}4w6e$86wyZy+B(7Zqsw7h)lPxc(kgT~R_^D~E52XVoDXhk-u&T<edMv9cJ*p?J9xQ<-JEH5Z1*|-({U(epl%I?!"
    "x)eGrsHd!|N*GtFh^!{9Fey+hyQ15tX(x^-4y-{WYM>J+|0sQ^lBR>J1fUY9T_~8W!LDj5d!_KFsjTuSJu4@m_N!{EQ7o3MPN5Q~PNga-@-0s#$sduS6eu30"
    "yRJ8{-6RC5I<(8I0Hh!%l%|p>GOd=V2_#sot1zywL9rt=p{G9~U92oIT_zN*(<Nt|L?nPL_c08xys`tdVKrGO?=RRV>Z(jDhO!VcETX2Ye6Bw#J)#D+@hWB_"
    "yse9;NV9#UDXBLg`JxIhaV15ohOBumLbtXpJgQ@-)T1J-A1x;)C@XoYq^?^m=b1ewE~?O}lP9V(qoACmiz(qN6P@KHwydR`gesP-Lo3dxo~qs_6e}sJ1+7)C"
    "dMtUQPAcuEydHg^0j%7qRjp#IJFAtfeW{Bh3ZyKn<Q|D3e<lp54=m!Tsi%LceJjo@)u_KD;-nFr*(dTNIIbit9icC%zN&O7k|`XhFr?zFR4jxi5~|QFzL+&5"
    "Vk#dkkSS=bfGkg-f1W-b+nqeD60K#b=__ics3%<$n<uI)q9>)6-z#k_ZH<7chOLVvYp5TkBC01TZ7lsHxFysi=&f-p>#3=&2c>tdd#v`Y!y$g9EUQo_1*|tL"
    "g{@twV6OwQAG9nkeXv%lFRi(%HlM1n5U&KV10o=*AR!VjBCXb{^Rc`z87~a3VXiB%@2#z_V=Df!U$B_7YA}hgoUMGZy{$g0j;!%5r73)>5Tb-BuBbb+7_Y6M"
    "1t==1c&nJ7TC0hxlq1wA$EfI~Q>-X5rzGF4p{|ImL#?1I-lC?cQ>q9mQLUFLbuDx%5~+forKkg?gRQZy<fq50WUPd)q^N?604waOB`1BP$|*x9ODUYJS1jVI"
    "WGs{@swh?&3Zy_Rhblm+dZ}!z_^fFxk{}Nv`m9Tz<E+;#{-1`VJt`%mE++sZ0IIhjHL9f=Uaavb7!p)04=hQoyCPPkm#Ijfl&pa+nx*!qwj{4DD<^rV{UkE3"
    "wWmv<h9_vQ8z>K`E3K!je64>eSS_tA0j_YLF{yv86C$uH7c40*;jEo3*{&z0N32sS6|0!64X&*tz^qLk6RJQYAFTSR1uO@yq9q`$D6Z8dtE`nKG%5fprl)`^"
    "Oeuk|(6mRf`KX_`j;)@oyQ5&F$t5Ezf~63!J+OVPovi;VL8|&Gz_t!4{w{eV*rMsDPOfn=<*P5QEwUdcwloN@xUB%T{i>5IP_fu8oUBT!e;q2YRj8RK7$hm5"
    "XBo37wI;u;2(DA7P_P)ZNF++ABCPGL+B0@4D5K-8Kq<~A04%#HZ7VA)$EC`kQzXr<Y$qoy5vR^4g(7sShN^)rp{-A>Eh_4$l&TdXhAU4bLaYa@%cgayTcN?G"
    "@Tw!3mn;<|)2&Y`#4I`_C?+c`{3#?X-z$HrCoT-9QLZu_0VOXcS}evUDlQDEO)JtH`lu-)dMtaM?Wg~(?5qDI*Qgk+$|%Q?4kEXx{VKtyup&vW%N>6iw;5il"
    "imidDpr<IQ3aX?jU??H3>>@WIcP)x5ACS(fOs74ocB1mD1FC;5zbTF`AuMVt`7CBFg(mbVmMFHS`X^$g3M}d+YOF9Quc+{?&!+pR=q;$MS*@{|I-^x34yny7"
    "O)DKND4CC|iY8<$tgEIcxhWE?n5xw#AFR!$4XT2tldU2wt1C*PGbppIznh_|xul+_c`N>_@0x)u#;Veo7o@|ht);mj0xX;^4wUCCf+@o-0<P{UUz$p%S}R(p"
    "lbiG@uP1$~K&&Sxt*F~06D}(#k02tc9V#y_@u|)uw5tuQZZEhVY%+x>!>^RFCb<8zv90*4y(gbDe5K}!U#=mp#is+W6ERV#?4gOUA1cP23#@uEa5Cnt5Tdav"
    "H@N*NF0ETHX`=0+>8ArJhaDoWOQqGbovbRh!5WvWE3oCFsV<?ciK*GC8@6vKM6r9Wf2?9OQ?+2Nni>Hh!K}NeGcbOyvoaa5MzNNmaV)c}#V3F%8>$mGYqwJ@"
    "I<P9S5UxqAH7_qUe5vZ6NvY&0sjuj%1+ns{mnsb|*sOJ&10_Q{jIC&^IjHlrnxK#=JFN4s-lH2R+O4W3+N-A!2CodFU8OKAvm~M;!ygbTXs$>!&9sN5kgfJB"
    "yeqLR8K=6W@t4f4pA`Hl#u}EXNiAiqv81%8i5vzYaHJclXRJgcjjJ;(J1AkUS1GwHo~`IC@~p%vLMaO?wIK<cuc^MNnksE8Nu+?Sc`JLYAS_!SBpyv9(j;-L"
    "6_}wcYNgdHCMrxU)2mP`t|c)nzA5q+qNsr;@+_RB0<QnBBCMXGe6TIDII$<K$Sevci7BhF$R^aarLs-1W3ZN}1Fj*i&#~7qim#rnoh#?8;HZl(S{_xY?X8Ej"
    "h^?TkwkWH%{ih3`dy_3OY^~WL$*dc#e65i#4=1^lbguX#f2N_W`KwW=nyx}GCapXvy|8qp8Kp0*Qmjg?(5)vRjH6sE@vGn_W1~hb)ht0O;V5IMt0kVQg(<V6"
    "Agj>|mmD^w;VdyKcdS|~B_y$^KdtYqVJq=1EU0!G&MOxx0j}IEjig4Su&aZpxhjLKNt6Vr<t%2XJT6WoS|(wx_oJ4eEG!YKMyZx8EG)pO`Jvz|{i_BnT`4%6"
    "(Jf-Fpeq0><0<edB`FD`KPpBkXsQh)$|ydqp{bWAKc+yeJ*?5IIF&XU_$igHy(fb$)2TSCP$N~SAQ*=nFD`ANVW<Kt{VDGx>n&*~^rcoTpD9l(4z2H^87`+M"
    "-Ky**jiyhmovU`NJFT@XW~)Of7$a+`LoR?VxT-0lASq$3<S$O0O09ybbF7D|;jkT<)FPg&;;I`gX(vUp>#A(7n5mAdkDy1P05GeRjjnQ{sj)XOSSz%!KeYWO"
    "%_aw^u_rLJsUC8zT%JcWhOAO711F>|@g{e(c&I<AJCP3?&ac8MYbO`1C$SMOkEG<PT&$)zaI<kQG%U=eo2P=ThpFGAjxX1r8mWAp;3pX<zAk+%mn`h9UZTdT"
    "&#Zr~mz;DTQKHtbhAE;V3#U&k`YZD&7OT%Jx~OiZil{ZMaVa>kzaUaA+a?+x|EglE1S{1n7pya>KrQAdU?wyu>?a4Q&!?0maHRbxEvG#rC95$gBrlgKR4u3&"
    "?WMt}d?3=SpCN87sj0^+U#YJtwx?q)LMc3}5~?Sz$0ipoXqo{jw;#Nu(JNsf8Xf^DIxQNhrlq&5fh`!PwkOXl&@G}NBdqc&ub!7J2`hIhsw#LWgC{toaVT*t"
    "t}5B7ZY$89elCtE6|HG4{3tvqzN9#=nT`l3oGr#K_9jHFIih$e;;06ztQ;k&g(UZ@EF;<~P^V8IRx8S)T_7~9grVUlf2{c?Bd9E<rYt}uy(v7ZCo1zF!Yf`V"
    "ldKG=+^qg6?W8@dH6wbg`z$W2Z6sJKP_3aXEGAm1oUO_zeW?H{$|_tcKPU~Ym@C?>lpORXZYSp%W-K_YNvxSIN-AEiIjz4dX)Tc^`>g#Zq^Jd~dL^r;(ke!*"
    "_^WEF2(6<oKN&zIc`VK?Ii4=8AS@Ow{3eI3UM$C~V5iwC44X_T&ZWGb{VA2Kyep5WqAr}AX`&CQI;g`epBrqgz9xq&-YZ)rL9E%RE2LAcEgK^s$E`>x7cA?X"
    "BrZs-D5|xef~V*vte_Jr*d`DxRVl?4MJGWbV=99tfG6^t=N@t`e=I2~A**gI{;UTqpCoLn<fJMss3=*izNaKCHm)HkY$i;q#HE+5R;~CeI4p3aMJB``Kq&;Q"
    "g{Ob5rz$8XU8Ard#RoPmfvXlD?UZD!KqG6Q{;ZuRWGovlyeYk{8!MYE$*e6arLM&&i=WvjE)}7yr!B}Bm<{WziYc2bo~UmpJggZk7Nv@&FDTt8g{Vm)!l#d}"
    "aI9{sSE&dtQj~@xdMQ4v@1))<37N&NeXWe0gD1@@My7$R`J}fk%dDsz)uPuX%`8J9nI+Aw_a??7cB%QOr6_ElTqA;;=qgzv`>4XLskl9^P%H?ppRJ}Z$}Co~"
    "?Wkw8W3I)iy)jKLC$GDztflL%fv;03h_Id}%qu>ydbD$|46)F!PpxCF1f$w4ZLU$SjjkE6=&x+8=A)n^C8}tt+p8h3uBS?@MYw!3V6V!o0IW%{lr`_GE2liK"
    "HyHdVJ}R;(;;Y;#)+mssl&nXqBrJBS(5liY11)JMb)Xro0V#JQHXZLJ-l3@}wJ1}nXeHk)T_Hu2*Qu^6@+fmH8!XJLEUKn0!YU9b=P8ycdn|&XsHtZrIvh8x"
    "1T5$#94N=8ZmU8n@2zi|w;zZpQmzS@v#LlY1R=zxkR^nyD4fcwbFPLic`Yj-zAEY~aHiy_Oe|-t(yiO91u1YS2PSE#bt2}hB`$%e{i?zcl`RD&D4^*qrX&I`"
    "+owh;zO7O&<SG-Px1(UHp{aSS{-tB6qO2OHM<j-y2dy5VC9PyEBct0a|EgH5JFX8a!K&e`-z9&mvZ^4fimJyfw~@7~W~e_bgRRdet}Ia}ZmkumnWWt>)U89T"
    "d@Syykr?Br<(ZrwVXImzMlFmj=OIb0|0tI&SE;)!!>m-Rtt<knpQMc~%_?E4_^8XM!mMYkkt!uBoFBL=h%H<z`Kw1Q3a3G;Yp9$ol9+>|1gP&X&Zzk*yR1Pi"
    "#jEk5=$HthpP-hk<t2P6=qPutI;I1!38?+2n5juCD6GsTWUNr7u_^wpF|0eQfvt@y3#qfIS*XRWt0c}L^`#7=_^h9(aHct~<tMl-6Q@-x@F>x&tt)0H39RfW"
    "AEB8TS1e{Ms3M4~>m22%zbRR+<ryw45+<}Ot1OzP!KdpfRx1fAc_<R4zOKEa${qr#NT^LL0Vj~DcCC3Vr7Wzbsi^Cxm?avbxhPC5jIE2M9i<Z{tt^KvQy~AP"
    "^D8c-Ya!~XuPN{>{1`MQTd3Qrnym}1zO0KWm#tSTWFcs+!<^x)i>)1~gsO!lpeOGs2CPCY$P?ir$SiUwi5Pb*cq6o>)2<sV->Q(R(kw$MUncvh;H&>EMX8Cb"
    "d##fy$SIsBCoX=jWhy}^9V(h4LoKQ$VkPJx9j$LF`K6kzF0P}iIxJ_c8mQhWcb>x{QXm%^2PvB@X(it*ASw)~?xX@H2d&bj-ly9t<*J0Jkt($*3awQaa2#4I"
    "ZLmNnjWFA>g{)PvqOn0M&9Ty=M<=AHMXGwTsU*=QsIOEtho#RT_90C+rL3Q_T%dxf0WNs63#c5eYOT4h3Ng#9*f2CT-Kx8$3$1gWQK(j~6e^psd8<UM=_pXG"
    "X{vB5pRAB2r>%ml2DExLy{?R=Q7w?Po~Kc$Hl{_a6r#$l!kxV-x1mBCTBLL+D59#ao-2#15w3YFD5ylIX)PwItsFP32Bp!g<|p+l2cs3Ju&HyaFs{xglBR&9"
    "Vk<Z!t0;gdJ*Vp!%`HZ%_^5uZ+Nysgsjb^6aVb(AyC8ooIIRvS=BG?5&M0K0f+S29PbnH8a;##ll`MOwFtA{%I4%RR^|e2;Yp@@&9<<({7%H->HmLS6*|w#p"
    "v#(;cTdf|Xb2Hp7X)JuGL#-E{J+XnWA-C5d!7)=QC^G=ALah|EGpGD1!6RX>->gusbSi$ciL5)X3b2tY5U}2?ysG(#&nd4bR;b{qI;<-weXJ<2L$Twf6R<$3"
    "QLF|ncQCamr>-0*eWi9S-KyKIYOjW*EF8hKv8-302`R6pax82rb||PU(xu6$l`M!X5+)h03?kbs4kh}hYc3ZVZmSF`G$kLbR;^;Nqb%$s1g5;M=c2YKLZ)9P"
    "G%PYKJt@vCj;&iOKcYXcrL9yME15>ATdc9HRITSEQXqjQq^@nOYN*ku79K33Q!H4mi6^in<tq0djwz6&5v`^y$EjN-DXAPCD5B`B87K;?o~e_p-l<loRw0=f"
    "a4hqyVyp$839Z~Ed7T)nkEy_{psvX%ot|y1Q>}ik_!>5(4JFzwudEFuVl1vIGAt&o{vnbi60az!D=o1smMNT?=PWKFr7iiWiY)`D#v~Rg^P=;nysXkC`YooZ"
    "h%E~r;;2L{Z<VE}bEIacN~K|{4=ght-KONJE}=gyYbPtH9WAG=GAm##5UG`^(W(C_NTvB7m8pH6ld88Ylc+u@O01VCVyvt#s;nC<c9@T@Af_rPN*wR4L@i;f"
    "^QTKHAsRoYr>q_+0xIUH<)vXK9;}+I_pQ{fqbD9IH>QN7Qz<X3`l@8C9<Ix&kEk)DSfhER<|~3MMy4JtC@r}vdL;iM_bk&KZK|!OuB}%e)~b4_;-<x_!mGm="
    "`=N3qB_s+Z|EiRwKcM`tCaoK+5~OLSbf%>urL2dnl%{Vb>!^<_@2oJTr>tYA)~zKd)~hWiQl~SjbE#vjeJuB?Po$?SKCC4vA}H>x1|+<vjiXYk`YZ;lR4R#_"
    "T_-{v_Zcp!>#Rd85GZgRwyYVev#MDk)TwwZVyt1P04402My#o<M4NZ0O|FKiRIQ4wArnw3q$(CJtgTcW`7BDQT&Yf}o*DnF4W-(qO(<R{btVF-=c`sFz${EC"
    "7^!M3yDU1X>8FpV^QNjNN-4^ywJN?VZ72vU-K-8DEu<wWQlJo>+^nOl`zl(dYbrb}0<7OBaVG#PF)Z>W4yc=}ZK_PJ6s<;~`YTc^IwTgPek_kDH>Vz`ksu(c"
    ";3R)7TPpRf+^M@OuO=j_11WW=2&{FkOsX_3qo|Coxh9hv(<;y^zaqn;SFZJ?6{<9)fUQBR2`v>QX`y*4s3eIk7A#|~8?AR4eyHClj4QDvAg!<;d8-_&mZ=x6"
    "M=9l~`YD1b`>PWl#HbFgyr~wcttv(-FDy$fK%sgrAFCIrOR3$g|FE>N(z3#-l{DI~5v@0+8Lex$_ORiwO{e8BP@h7r<gW{|kf{)@h^hXgz_8CLoh=)xv9a{3"
    "EU7fA0V$rQqpV`1bgoM#!=$*WcdqcXStzkJ<e@I3nj_aB>8c*E(5KU*qBN8)zN^=+9;TD4n5cHCU9MawA1bA%F{hENvnWd}k1V?^yBrFqr72n{c&tS#0;o%z"
    "FRi(%*Q`gMs}lgK|0un#GNK5s{wy${pd{reFsuM9Ck<L8)~RqV%_%$>^CNGj1FeB6V<i+I{;HuW$SBw<6Df8k;jFl#t1RE8N-49Ryex#Qy((a-Mk2{7ZmdkI"
    "+O0sVBP&lW(4|MN<{ccX{vh!y(Iu%U1Sm48x-6Tl7OgZUI-~I=vnmp&J*Uhl-!0iCWF5_+PbQNhNTPtMKP;vz^r=y;xu#4cBN}onVXfe(_N`K`g(@Q@J|sM>"
    "sH$qIc`2%*2`#v!w=3){v@4%1e5@}i<&=FY>#GDU#VDe!%d7Y*eyRto?4)fi!YFzwAtYEWAtY-bEvR0s#V7tJxheG^;icpt1)Q6#k)Zh{L8(xzd?gaCODr0x"
    "K%fgOj4fa-A*~do^rm8{8mR56ZKyFSUo4*_8XUT+W3BL{wkEt5BBFq+fS}|aP%P%Ex~rL@LMCo3wJJ)B5heO8W~5uJNg#hK$15?Dn66W<v#A{^z@=s+(<Xzb"
    "_be)=F(|Deu&f87kr+!Tc`W!W<fVHi4W4_gIGy(=S*ZgoA*?#4SFUcBTdiQMB&ryv=AD!&LMiMay{Nma|DXvj#;FdcTdMS==%}A5pr5^`tf`ExmnSwYYN${w"
    ";;quDKOj>fv?-OU!<pKuL##|D<)w%yD=o1nwW=8_O`>M2k0N!gwW|@VKdoD+G%ofiQmcij395o8=c}A5iXgNgjU=V2keG}aMy_EdNvQ3U1S~@<1uBTBQ!H1l"
    "u&X($xUPsS4=76~S1co}%B15fZYxNjT%o_F1TA12&!Z(Kgf3R7VXbAX-zYVq?xF9fWGQ&3ey55mJg$f=^elNSIw_H>XDV7LORZ-o(IzFFO|4TL&6umK?y5;4"
    "3mllLiYqdzhN{x7ji*hm_o)gh4k$mavng~e6fL1C=B%A6xhwH2!mSXcy&|Kg_pJV=>zKP9$Ss#3jHL%E4zRJT7%0oHn=+57m#_`8q%O0qQ?8+{XQdRfAS!yN"
    "?yli9hqEXiG%#YW*{%AgAFa%>#IV$|WvJ}1L9mD`#Ipja546iJV<Mlk)T_R&!>=<VFRlu*U9qn+xv!J4+OjjT0Vu~ViLptuBA?(h_@kSwNUV}5T{4ER4zkOy"
    "ovlnQNGO~uEG=%R5-5u+kt(?=1TF`x8mJ_wVku>;lB+?W>ZL2BGOYG0C?Sg}qozQta~+%}ur5j{<tRQWVJz&bPbmGY*s1NN;3dHx7OmK-2`ODF1S;X7qooS2"
    "94bOCT_*}I1Sim^ETLGWY@vZEQY$T~7OUy1MI}-${v)y<sVYAwVl{87y{vJpw=$q8@ibVZ|EZL+#w=T`4WMu_O0H(As4bT+r7*-IPN-$AZ4u)z=d!}Bc^ToY"
    "i?U~|J+7OqwXf2dup#xYBB}(fEvxLUs+6uVV5rxuC8pc1+cCGK6DhK){1C1$k)>;{ysQ$m6*5Pu#3x0qH!AR}-zu!C+N3*|52%bQgPtv^XsINqX`@T4qnt>t"
    "FRZgI_926)1S~kLZJRSG^r$D3Dy?Cuj4T5#E-S^VTrF&=HY)TjFD+xOKdYcDs;$kWl%%kx*(qKr>@CbEyCFa<E}w#|C97H~*()cg%cG(!X(V!{xT>5eFf4p2"
    "Y#+NQVWXTY^CT`D&!xF6(<%L}9;&}5C!;H<IjWYf`KItDS1fs~F`xY<(XE1(&n>x|(k7=Z2&1K{j;j8w5TFPrJgknRgsjA>N1_ugC94r7Aga756{6}YO(vi!"
    "3Z{@KsI5dQjieeWAg;!%crB%$QKGD=XRWoU`=;J4?=6X}-5pjett~F1W+d;X%C6igPOOP3@T@#7)~ocCGp(VnR<32PS19bP=B+6w*($lM?IaK-&ZSzF9HcfO"
    "Wh`*1#h{KUP$FKawIs?TxS4mX(~Zz67OF-q=PG}${U*SndZ`GW*CU~<>noF~fGXE17^SNat*pYROC)Qk9Hsat3p668pt#YZ(5WJ=-?beom9u`UdaVd4ezCW$"
    "XQ==!j;Y)$w=iWi;jt+zNT34}&aCXXkF~I-k}n^uq%L?Uw5+W<-L1Z;{w372&7%M%MI}+O7%g(Gq7qaqZ5ue1b}Wjl2CjJ|;<JXV(XE}Nd8T2pT`5MS-Wu+z"
    "jF4QWfTEYGnyNRbwX9{SP%bT{*{YDN@TF6!Vl1a7bE&Z?p)JcNg`+Vk_N{lVODf}^)TG}lDl4|AmMASGh%G9duquoy@2AfznJuKGlPgA`6Qzx-lcm(D4=mIs"
    "I3&)cpee<xWgG1bs4Si-GNNOqW33}B#GGfNY%JcNaHYZ_2dKEL6{okQD5x?hnkbH~^Q3+h6Q<rE0;nIW-z68TjIE2L<SQev0<LtYhb;IfV5}A|Xek{h))o4!"
    "^C-2cprke}a4fefkFC6?C#KP<sVAnckR0o%D5|0-2php8#-+O~^(NY^Ijdr^f+`HD4lFXOhpoD*nklBM-KgZQ6)p3w@vM}xEwLc5RIui(DKi(X3n-W|PBu=a"
    "J*$r#nIrP9+%o^Kyso_|P^-EiFt0`~)-hwEXRpaDL^L6*(k;-lhOlX<gsuKBIh|uB4X1{+nWqu4DXx1eo2mh>_c9N!lC8U}qcv%$0jxl);H%gx_ONiVWUTod"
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
    "^{gl^K`ec*+%m!}d90P8%&Oy}`z;rt#VB<+AhgA-46;JCbt%WJ+$`R#y(zJzjvxfBC$0oGgq#ShqM#tOt+eT;8ybDK$*7wrOs=`DdahQjmZHC`;vSc=^Q6fF"
    "A*7wF-Y*;>IWHHS@w5)F=cS`0$f>k7wX)Kw!>rmUWh~s6S0n_jnka`UKdvVs%_#(vT&LBfGA3WGC?Q}e(i+#QlB@qJWv1jCIISrxrz$Ee0IXlFb)5gLU#K4)"
    "o2!4P6fFm<-X61}#3#)ry{_Y^LMddVQK@mJWh5ji%Pi54^(iMTAS9EjV<gb1jjQ1$lP)KlJ0zT^q^tg_!zuqE#h_y;@T4QA&?=lQUoKoG$|`xQS1VbfE2xj7"
    "9I7!P%%;C6jVd*+t1FJIVX9EBJgVEN2c^BGI4d`)QL6T*0<2bzA}lK`H=)I>sjY4#%$!9lQ?83DDj_?cwygdt4WpPWQKLMnJEXTGmns9USE~ILYpbj)+==fh"
    "ttaNH*(^M)MI=cp2AS-sJSd~ASg1TL8LL{V`zOvP<DsLU0j;d8w4eekU@Km!t1K}qF)XX6h9b!z6Rnq~jjLWNL8Kn5qbPN)Zzpmkx~69=d8uQkkE%+Y2`)h^"
    "0WF3siYH&IX(i|+mo2g>h9#LJ?<;aE46386-yNK%uB=9@HZUr(E;OUEIjNDbm@p`*Lb0B(Zme-3NU|!ge=G>2e6TVo{i(<<ZmkBXqnG=v?5h2>&9RcObE*Qc"
    "?=rElRI$-72&^@&Sg{4Odnwqh)1?Qujje<+E3vH}7@>r!<gdx9&95z=xT&q89V{-cYp+eNw5~3z38oaR`m4dI+%UYS%`N1ygsuXt0k(*)>@2aT6`~9%A2M#U"
    "=&&Fzy{ZMJTQ9n*pe9eTuplg`KC9v_H=vfVc(D1ls-pj|?W(7x%by}1qNrsqMy;N%+Nd2T)hk1`DXq1oa;#9R03_$G3zV;@39Di$;;jv-l$Pu;!7~gfg&{R7"
    "D=4q5BBb!Ha;$~4dZhlU)+1rC!ybgFuP3{(F|a|hhp136GAAl1{j52(7oFIt)GN6pc&7=oU9XU@c(6Axh_<Pz$EvS0m?S~0fv{33SgWk4E2yI!ilUvUw65K$"
    "oG9t3c`1UfksuK)X)!1*rj-Ass40vxc&HGtldhkxM6B^CNhq)?maKLtaE|Jw+ATn%xv4fNGc3m|4<lM6-77n!-7Lzj(j)e)DXdnf#-|l3|0-fBwjK;85UEV4"
    "5-a4TC@AzT>ZJxH)Tbe$Y^<XtO0J(QB_@e1`>0Q*-yHF)WhX=^7%V`Wm#d1bhNR%8@ghQ|C>?H^k02i;w<@)$8!9&^;vpZYqo!`5tB}SnS)qcd-mLK~BrJ9;"
    "LnS9D11xGPM62{D8Y&hnNvI$lB&=K}@U2@VvZ;iu;HW{WiY#a@(k{rXb0l1%<SFKyfG$y>hN-Zlwx8sf94KO{SSSY}2`mY#AEpK-YOR5%!z=wON2&uO9W3Xl"
    "iJHxu*DCxY0<2ssPARx6A0`7Sw5{-_04wY)`JWA=@}zzxVyXloCo82U!W{6ckt%1W8m(-tY^N3{FsC}EZL19#KBbE)*Q>&oXsog*11g-Qa;#t}AgTTw6Q$!R"
    "11u0MJ12Xm0j|NMODMG{M5|6K2&}#=<0`N$X`+c3eXUTYXrMf+3a-?p>n4~g6sTsa<|Rg~LnT%ydn8IK9jU(}TPc042PfhxI;Nqhkf(jDpeqm;A*w|uMI4YV"
    "P^{!E3$3s$3#^JChbi-}?HwyDHzuGgogz`Jtf)C8+p4jtCM{+wwi=M3W2_h~H7UKQxGW?o`mTMdv!Dhd{wVb+cr5-Wtt`2uKc>4SI4Nqbw<QrIlqgpzPc6)="
    "UM;63fTi=N?X1C|XQ+58bRtqM?jkRwR4Ey*Pb6<DMIr$#HmWZx6RivvJ}WLJh$keh+pHj|CMeLURI2kQp{vasV<?574lR$U;VHT;V4U5n4kLb~v!WHLMk|x3"
    "?i*9BODx%)!>%l=BApZ>aUff(|E&3{*D2_#MXn_+z#H7Dyc%|@L95iB=BO~M_$y^9#w>}ZW~v4&W-X{I(yL>p->giktEugrEiRm{GA${qH65#|Cng%M<1BKW"
    "J}RUv%qfQ_Ocr*eVk4$5BP`jZaVg#_`zGHUwWgD$l&CSU+cVm(5HQBDx~$Eq<*`1je=fhDcpaZEld4Q639rPp{H?PjF*8ad;jluh#we|<<0{g#&#{{$#Hs?b"
    "2DG`Qo36Gv8>{duLn=$Nyr-<FoTIC(wkK0C?xHa)#i(^FRI)B8F0s6+9IufcP@f&7)Gh@voH&Fez^o#kr7Xs*5U5osPNi@vl_DLc=_?c^{wh->GNmJ|iL6_#"
    "&m~VN+^zhn>X<GawxNV5pDdfHnym?`zo=}ifRWg$7b=D%wJE_YrLD54WfUAN6|2H2|Esi*vZUIo(WwtB;;dV&S*<FruPVH&I4*gpup&yX2(DiyHYpV>=&rD%"
    "XR5=k5~r>w8>!4Dc&HZ}zbAhv5-6ChcqUz@1|vl#rks2yk1P@>3#-$ix0}W!)+U>+r>lIfu_HAk3al2cfUGAZ<)Y*%ov3{$xvJo%V65`2^q`HYYbwU8=BR_6"
    "c$QtMmmvhD4Xw8*+@pypnIz(?XCntF5GEuigP)-+W2UOCt15%A#4dg=z^Fu~{iuGeh%uV5;jaFvBP=Sa^r-hLhOTn2eldcn94Ps#&aIZKKd-YT@G1YS@GNI4"
    "T(z9A)GQ*kb*{FmcdJV*Hy65~U@H|cC#!!e^CY3F>!@O>o}5xBlr5Vctg^PILakV>eXvq7eJ=c=<E|s3_OF{Nv#?U91ul&*Mw!8<zNB0xIx#^mwk2+^oh}-!"
    "A+am0H6hHW(y{%m!?6-47AgEJ*&XXNX)$%ERi6a27p$<Ut}djwxS7~39-;a!=A-^CwXW$gnk=y@Fs4(hJ}vSqpRorohOD@(&!GscoF}}hmLTh%5+paN79hJP"
    "1EqZ=NT<lE#~FaANU9kuETkMQLMU3U%Nd}m{;Ex@#G0?HlqWK-L#`L3ZzBV$(4P*Xkg1U-d#H6KbS%m#P%Tp)J*-|X=$L7!m$1$!3nct5q%3KzsVW69=A;ZG"
    "Ca5PWSS}tco~ynvD5G&I8Y^Zdu`j(Scd9`yI4tidnJwwBKPjg)i!CBFYpby+doBzjaWT%WYBdfdL#}P0G_J!Rz%k{vY_E~0r7;kzjIm;|@~^F@WHZn-%&|r)"
    "Ml?^fGp4>K4<*MiFDkUA-z$=`VJ}Cc)UC8H_$raD{j9qztE*BpGOX*d-LFC@ZX#1L`Xg2>V6DciEU71>I<E9N8mz^!G_=yIjx`#rFg0nSggFf_-#3>sk+rR&"
    "BB|3X5-Y;4>a1xrI5ZHe$}x+w1}kBzIkuuV@~fFL^D+;!3MvM+-LaOnTQT1%C^E(<<TGX@MYV0R>@VIO3@U7~jJ21vtEo{Tx2*gx3$VvE=p+>>UAQi?$u04("
    "Shge^4k)>(>oFQB1}hY$XDsZg1}^Nb11OuZbSyg}AfC9Uvnw1jbtd?w(5+`Dcpy3`tSMJ4#4m#^%po``5iqqauq7lK2PHKxKAmqd#3R<NqpGZ{;Vjgpajd+X"
    "VJea?l$|Lk4J4=`nyP9l4J`hknkEUYWgfJr^C>s0nky-=cqLo9=dU2RH7FY_lC#4xlCre7oudJ}<~H4`534XQ7`bUVyrfjG9xUjp?KmZ<oi{C{Y&Nj1#4uku"
    "u_gX3B`P4E;4D=v8!jg<7OXL-QzmvJF{lf%!l$68P^_3Ops=ScODXp${G=x-@h%Rl1u8}w6(KtyA1GBYvaL)wh%5Q8@-PH3buMcq@i9^`S~CSOb2v9G<G1Ri"
    "cdJP)f2yjcBd#PZu{a^Gktx!z(6vXcG@)=Xr#ZAR{VhJIG$NUoxh+o|FRd;vge<Eo2r6T&5~h5uDkoqm_AH1i>Zl5?wI?Jf)F>dP+o|{}D=57s>a2Sw^ru~-"
    "d@9*5)Tj3=D5sGoVyp?TyQK3f-kxVDd#xoZ%_uS~<|Y-ZQKML>K#sR4p|1a|Vk$_f(JUORSS4$zP%HVbt0I~%1gWF7V7SjV5IA@>>Ni@su{EE!`zVUAY8k(("
    "!l#insWLUTr>f63wxrA_NVAZ;q_vQil(Duqn=gYoCO9FpFDY~|jWN|WBe9jS-K;t+yQq>adonDwleh-32BsV`L92VUfvhB}g)|A8<23#*5ippbHZ^)AF*!J>"
    "FEG0<^D6VMiKrtlhpQ(sZ6$xPl`0e{38(|9Y^h--ZY*#uNhlC1m!w{&`znvA`6nhUYA)lcb}OeLULstrH?7btN~-9ld9213F(|XHqOLhB?Ix};GcDFBFe6Z="
    "z?=aq0wrS@5vEQneJPwFJ`&>`-5JOp#i&NB6D}GiktYnf3a8OIwKn0Xk2oQ$`@9e}DKxsbrz)GTTd+c|B&UTo^fQq(*sNJJr?9ji3oy_%IWrodW+Xne<*gPn"
    "{V-oAAgNxW!KmLXWU7&;9jQOACZ#+lT`fo~C@pXtXeZ65RVbz|6eNGEc%7b{r>MxQQ=|{5F(z=We~Pavl_$rjk|yn@cO4a}>nuwrqpY&5{ifd_$g5<nji_#+"
    "vM4PmjjRJKDXMHNCn~8Oq%2k+<|mJ)LnolCk1zl#94U}5|D~m^P%#EBZ!Z2X^)`kZNH&u&6)P?<x~`w7;1y^j4=gsb?WS)n^*9|C?zrACJhRIs*(mxoF|lzi"
    "CNaJ*cd4&6>zpSwfhef9qp1F~2%vy0|0hE-d$`4`T&%}0ysBupxvs>lVzT<NQoCTU>#*ygQ!R!lB(N~GZ>*9b_N<^NAgGEgiY`7Xbg#HFEFdrkU#sFP?<vJ1"
    "3M|~NjiV%($t4*k^C{*f+^<Y3{w9K?1S`NUWvHjE<FP5JekxF<&nyk3MlR>2rY>xzB_vL;D40Mh@~e`n$ft#}qcE_otSw2ZG$dcF0~<6TO`rCq;;9}U#jJL$"
    "a4N=|4y<%0aHOa#u&9wCH>GkUH!UF|JS$HnHLW|QNE{@rDk{&c?;#c?@FM9cq^Vr0YAZLW1FSl$7OQR`f2^)3KrGm$%`BcPVWj6MT_tNQrl{5_fTz?gAfB`="
    "Ev!MRHW@~jjU*o|@h>hZlObcLSrG9lYO0N?7$P>V(kWplpCbP(VJK6xwk|NP_OX{Kx*lAtG$_s=0j~WZwW50$#4Y<O9V{U<k)fxoC##gGpRHRgMJ>#%Ii}LD"
    "#h?s1jjR^0?67h$Unm!{>nsGDYA_D4?lmkhrn5Gx$E9$vU?h#J{U(tvOf}LZ0xRvbOSs{w%B(RlP&7?3!m60AE~?x&t}N;^s<HvEj<nVydoazaf~|<JezNkR"
    "NvvWgEH8DeSR<&Kps=c}x-4U`9IShr4=;4Jel;H{h%nzUFDxCfh_3P~l_{DnxgyXk>7e?mnIZ-#si;e$jjKhl)*~b`AtU1?<f03#MX+xuwk;;DkE{qRHl=Q_"
    "MkjnLP$<Z<BOos^l`OI|mNQr=_AHgIr7S-(WU?Nt;huXl>#!UzP^jQAfUILDJTLmMye|BuEwXtt4ykXSuB=?G>noTp#x=t(6*ZYGXr4<ncrXnt8ZBn0UMt!p"
    "Q75)BI<TWO+n`D|z$n5X0I?)EX)+6~oU@WDEi}8O{<fXBxFLV5QLdP|o~>T7<uUoP&NcWo#I)SD<TIrz6rYQ<p0e#JcA{OLx1#v3!Z)`#N-f8%!#QrYB{wv>"
    "eXpIYpAvwcJD_qWl_)eEX)IqPO00z+Dl5Y&8=-Tn;3|KjF|6V%POCqlm?V2BL#&~yM<{VDNvutv#wm}er7Ykp(kp!|H7%{M7%DHMVIsP)w=rg^uc`GXMy&6s"
    "1E({s4l<%N4<ga2TpHG*im$b=wk^Ub&9Uhz%`TlUny1C80jn;n*|g&>fGIAv-mT~|C^7meakla=wYL+bkfDjKaj`G9;i!eM3^)L*r#bJkzM@4X6)-5Z#WU(G"
    "4YhSD+bxeO7O5mE+pI7zGavvSVx<AD6s$fY@u$To2c7sPm8`6reWSB2_pA6T8!CP+s;ILkttbi`+83@QimL7`-={UD8>q!2DXga~2&OG46s3Kx_aq!Cmn8ov"
    "DXk~3m8J@sOso<o4K1uGcqfje<*cu%kglXGR4hoX3ah~_Y^igr<QAc<o+zf9-78cmi77%YcP)i2sVzUO@+n&xxG>HnF(A(pT{20k?5xizG$~lFC#jpOq%9ey"
    "`lqF`hM*QSB&y~s+qN9F#kD!Ij<i@V(yn~5m$TKU=&hlx3Yg)uIIlRa*Rv?G10D?~>9hzYn>4qx88xS|kQs@mWGV`*hpB!eI3UO`V<e-bPpOV9GArY(o2I5I"
    "-ljS-nW1E=h9d8+rX`oE0xHca%B<b2hN~ngc_f1{L#nE$rYET@OeG+!(xCjRnk@~cRjThOJuGUaR;H7tBCXn{e5jQtUZ=AwQlGjjSs^Db11o<mG%39*37#9P"
    "At*7R9Vm*X`zY5aR40ljr!1Hgy)BlabSf~d9jw->A1i$<L9KeLdM#F{*`hrhe=H2Ex+>hAtt_CaOD(vfilA_<!zG!ofU*R!cdIQkAu?+&-Zz@E3@{2cim)-I"
    "*sWJE6swu95v)!v<1z&+mM<49c{2i~BDMH4cc_9G^r~AcI-Ulq94KHR)~+Na?<uLK7OrD3_AGHJL8c5OORFd=*rf6-xvMg%{UG_QNT_fo1+ae-;icQHVk1r|"
    "GOC`iydf#M{-+ePW3slYRWchj*0ftI%{1(`hBv_|F0O00jjmNW{UoO>1T{n`q&Dj^syV7G?KB-D3Nw*ABCk3PajQbA4Wap{t{+UQZ!S})Ei2D06)SkGb0yuZ"
    "Z5@#&b|QhW{w#5-K&=EFuB1mRR+K8C{jBAX&Z?iSUnYJcM6G-%vn;+V@v3H?XDpN`*_gv4z8JSHG9##{j;ahSH7N0@oT}QYK_sRsKP@RF->Al`5hPHpE2>ne"
    "z9|T-)~p|r94PKA`mSXo-7!HfODt!oFRpj5jF}~<m#v~Go3WN7jIOsR>l;}nnkOwR)ug<ud#yI8L>{rMATSlE<*C#tF{xQA!>ReHE0?4eWhZeZ$S9j2Gpwbc"
    "7pcapfu+_j|E<6)O`h2+AFhKbs~b3_F&&#H<fj|1tgN}J8YrZ&%c-8RH7pFPp08Fh@~E^k8MQF6#jVdNC8{?V8M5~@x2+BzPpiW(P&1Jxy)8#5WVMQ+7B9vw"
    "Ot2lVLa24IEHluo1~k?(%r4z9z%7@vo~|maYpcvCTPnk`*0j2+h9j;nj4<+?POT9$NGjVZr7PT@Qz`!{I5PMwrLD23f;I#!Su`oIuP-V!*(F1;dnuYG1*;Dt"
    "rmZomnJAwu8?D$alPW(eA1xjrU8El<M6Q9L<t=Ed3NLM{5w6Li;u%CN=Bk+`=&EckJ(3Hn5-H3m(W=!U3@w!!q^wRSj;67#K&F?e0V?Sw|ET9EhN17Kai=pV"
    "*sSii3YbbaYB1U^GBisxrMhUH`ZKP!#jO>#FEvl5K(1*tyEPRpPOK6(O)&bbnlvUfIxqmMQ8C4|cD1cFeKbb0+Nc{br!QKvbhXK^L$jN$Ag~xT3Al$Ha4e{<"
    "Hmw+^05N$jWvRxhPcS&IkF`!UT(b12P&LIhnXRm@46=PDdLlO>)-B;IC9HQWL9O|s-7zd5<}6e(C#qGgORa3JyDkMFo~cx-I4pjo-7G0CXRLuM_^QGvMx;ij"
    "9WceK#VgI84z6XYA1uhK-Kf7LuPenbeWdrI`zbRl*{dipZzFdr)~TE;T`k!u*sJoYFRLY%C#6;@l&Wc|GaSqnwx~I)_bRNX4k;)tbe;981t<?C0wQA^3#vY#"
    "C83k1Yq8oS1f}$vvMk~z(4b<Dp(-CHNgN3v{v7NmX{D94b|Tmy!MLHNAhZ6k-L(m{Fr*K!WVC6twJd0>F{<ON&^Fez->>Sd4YGQxu&)%j)3e;JOEIdkn6bDo"
    "V>lVCFst9W|2xyLWv^a1VzYs>X*9Sp6f)*G^et<sKdn)<W31AwP9<0?IW}>u0J60?`?O-Nlq5p3X*5cv$F`HG=bGlFwlGGi^ePOjPc$tpNHSs*+^s3CtE(HS"
    "RIR(7K&^Nr1+9%LrYPpD>n4~W|14`L&LvPPIH_PFHn1tK&>#1%BrWGA|0bKFjvqUsU8<Rx;VT}jXeG9+z$h6gBPmoTOQ<KOxvCegRjhBHk{a46|0_ePSu43F"
    "Uaz|+CMb}tu#oDhM=AX#maO%t)g!<f{3O{abe>J4iYY!Q9Hb{M#jXA&#I1y=kS5xTE~(!k{HtXjg{iYD4JeH#0<Fg+qpQ;`e<9{G>#&}y^RN%D=OE23pSD7%"
    "N2|az4=if6M<7`>qb>)pU@ciL<{-tbi?lYdkgk-Z+%Xz1Y^=1aNVLQ=AFu^DcQk&fCaegk4m2z=@2aCLGbtvav$AosO`|a~ajyfc5HMf0bE&VW_^nE=dnwtm"
    "-!cU#v#lhld@Fyh%B$oqORc%96R*`EC9yHEv9(I6d#JFkIJrfyjVt-9VzYd$axem~O@NlI?l6imWw$~#cC^;Fs;UApaki*4z`6oBD7{y+!@5yAFS3F$Mzox("
    "JgZAK484=NZ6f-&yQ=-AbGQJxZ@kAQF}!-axi+0P0KIFlz@!EyG%nJq<1Y#&E-$h(F0(GNWUsX`doPx$>LA`WP%cn2a;8Q$sWDWo39XN_+cOO*HmhE*{w&QZ"
    "52uG7AgXAz>MRMHrZW+#<ShZNFfjctEVEguJ~maSx*%vXN3tU-WUF_u{;6fH{IUS1jV&Od1Fps}5vfY58!sp@HLW415ipOeY_j^Rq&0dpwJne|bT9O$r7(o5"
    "Y^A}l+cfvC*PM{KV=wNk1|k%%EHQAdb}u_JeI}JK%(TX^5+sqZ_N|>Vkg}9D2eHvJdAFdhdN#x`gfEt=BA??kUbld_RjB1S!Za+WOB_U**|XrKAuaqVR;p+)"
    "JTq^q38*BpWh~DvA~HI#!zfa$H?hkjqpx-;3M}%d@~q}D5x1_XDyd5{c(g8`j3p(alo=eTZmAV2A+Sp=`6RC{%&229cQAt`thS&qv@_1JgR7gPQnU>#^)NN5"
    "kfoh8$1!cSA|*RC2sAS$g0Dd{E;S&nH8zzmJ}OHyIV?deJ1AbQ@UY}97O$qOpf0#BF07=dE~@D;IW}{xUaD)f-mU&9C7yV+m9?}dnk^r$5H&xoyr|%@<{e3|"
    "53yji8l#CbWupYJbDX><m$ox7_OKo>W3tk)+b}w-m#M8Xj=1O}JFU*OfGv`!NGuvBNG)(E{x4W7Z?H!*TavCan5wd`1(@Eb(6NUt&o6&0OD(aWdM>4_qo(XG"
    "c&sv=!ZZ-FIj4}Q6sXyv-l)&5_%n^FyD~2=;j1Y$60G02T&?agy|*+kpS>_O_PF)5_PR1TFtbjoT{tc#F(iAnzqkasbR+||AEk~g5-p6j109beY`TNH+c+;b"
    "(z0%-@F~SC_$E*^C$HcvE3rQ{&#*P7m#7LdvK=lh&#m6JKC=rmO01hIZZ*s(Ho7n}l{Dw660iZWvo57CbexJQj~xKBY%OFk9x*pASS-9GF|f2OO0I#hXR@ps"
    "=N(_9&$c+QrzI9GtC~<NmZ=XiB()wS(z5re|EapKY%NYGld3kZ(lDg4F*9<k>MhKyZmhMW=&h}z-mx_*j3ZUF4ye*DQ6_)1aH|xny0Ij%U@T6q>a^{!Z>>5b"
    "o~^BuT&s!*I<P9MtEQf?u`Ok&k*hYQzcHVvjWE<8$fSg^5xSu&LKpU{A+dd@H!NQoR3$R3N-|k9qOf<N>aNzX`>gx4MzNkYD=WA$UN7RcQLExJW~vu8_9-5u"
    "uA4|DY`SQ;wye`MyQMU&88t7ZrLvJ0I-y&s*f3lu5t7X>eJB_(A2J`aJS-P5Oq~NU1EcOHyQ_a8^r`->lBqo?oUo>^EhnR|Kqp6<c(M#Latb;oNiNAUd?}Ey"
    "3aNTC#4TR1$Sw@9P&HGu&?){d=OHLGXs;Bs{VCa~MyS@Y4K!6T11lgYAgcwfjk1s>z%6tb)v@#`BdAogC$bc@r>0FO&8>N*(X2K#HL(G?FPup>6)+Gi<+Ajk"
    "Ypl+v=P;@<?kWAZp0azafVI%2gf?uhW-D>5Au$9h$gIdQ{;9XI;How<2Ps}EM=&=fbE<J29j{=mEieEjCa>i(5+UlbC#w4~1hYf0MK8G~h$Vn24=rphbFd>P"
    "r>Vp!SEcK-=p&RVtFRxY%dXI*2`PxFU9aRUR5$dkSSGG1+%PUN?XLV6qATsHr7_B@`6w8w$t_nfTe7RQa58%|u`5wC5vtrOlQrb6)HFx3xU6_HuPxcHFRTwL"
    "c&9uy@;DJOJEZV4jkVaUhPJ1#9VP^rMy!S@%B--n(6ksR#T;dr{<BOjkhL#1*tBP{@SvM5&@SvZ^0cz6+pV!A4Y(S({V3ToPA^O-V70EX+&N;b#V)$6{47+k"
    "bFd_{#GOi{&!?&~!LVF4+p~zO#;&5RHmoW!5v#EuODFp&o4B(ntt9s>wKXWGL9*i{9xVZ`b1AJZ8Zu%r<~1xankRKMaWOiu*Dgh>04edTa4;sPU$5M;1~0U&"
    "U#qgNVYPZD*rE)&C8E@=c_#odX|Z>!gefyEIwRJy=rOLeprrLN8n5;*`!$5Gu&N8V5w>zPXSCHJ+$_|qFeO|!>b62KccH(YjI>rET&M)P;4@CBfVu6qcsC6*"
    "N4O@Q2&!N&b2M$NcCNFwAEziQzO`m5!m_TfWG^W!-6?9c*1Ae8_M`!}Os^9q9Jh=y61O@eb~0}=H!!&>b+sHNnW=FtN-@o_g(lf8XfSuGwXZ}TT(0XZxhCPP"
    "b*7!P7PpHth#*lT;jhCW_%;|YJuu-Kket3P1GRB2=d6dSfhs*Ng(({+YAow7o2vx0JR(XkDl=%V$1Z=W$}1wafiTQ0t)`K=<FWZ1&9b<vrmUT)*{u(rh%5WD"
    "Ew?<Xa3lCMP_EpvIyAyDGc|HJ8ZpJO2{schce)}iDWrQa8?vdc6RBvk0y9V~2eMN!W-=fo+b}OQWUaxt+_Pf0o+-<&fS?nvcD1XoBP?{clPqGf=CV2{sIE+}"
    "%cwN6ow!&ql&##dt*>pW2QXbTh%6qeVlAPd=dpFJ540~RNvkY0>@h;DJ-MYVS+Sz5JuaBI$DKYcc(YnAJt=W9DKlg(U6<afsGymuU@lr9iLfHAfHlY|8ZaF+"
    "T`?lD`=bn_vo!QD=(PVaiMjR_{jy%ERW2(v?KQZogC$!j$+KiM(5wll?=>l;4?4RuNwbhEuPlG8pfYhWhBT9?%B=&nT{O+A^&kYdXeorYurXh)fHYILUbJwg"
    "3$R+E`?dYCh_0r&<F>#eqO+JRy0CJjO)vsAV6QE<@tdhPoF|X9D5y&_Znc@DkSi>%1FvGSfvER0gf%;>_9|^JPd4H-iKlHhIkQBnc({VE_&0~F<1lZpeluUI"
    "6tjD_9;KhJy0dt%rnN#hPp^zL;<>9WpSO-KfVgk1yeZ-}N-!cfRjnH=DJ9mcE-yK>GA7xp+b<8Ytg$|{c`RPGAtZ-3qN;ecZ!c4{MKl9A!7*AjL$D{ZOf}`0"
    "w46-1le1khIIK#wu`Y!n8Ld_{tS^NuQKq>wRj9|dtgqRm$g1|X(ltOZ!L8b~=r7B*Yq5+oUnoqfpC{|7eXFLl1u49<J*cU&^(}Fap|TY=jW^7zxw1F2`LK4b"
    "rY-9wdaM|)8!S3A|1b-<qO?7`9IW}cRHkaNZ!D`PZlwjZcrA9Y7c9mr%dsaMj;>8HskAMu2CvJol(C^RPA-kLJF53Ho~%wZIko^SfVU5|c(L#{ueMw^+%=u0"
    "qNjrx46s2jNv>KkoG<^ZD5Sr$ud=VDGM&D%4LGo^{kR~o=OdUa*)garr!qpZb1lF#w=GL5N;QY2RIS3PO)8+VhO`f?wJM{lA+&0$Rxp(+th7(8Qz%+9*)|&}"
    "!nF1#s;-?jd9m^)B`p*&0kLB*DYREJOtrKvL$b4}oUT<W0kXTbZ7cM#SuwV&$T$72LLRdu%&bnVORUK+RI?wkS|$Ox1hfdTue1#<2sjTjY_X25JFok(W3kJi"
    "0jsAd4zRf~G%S`Vc`$#i+_E^fY%=pINw4cHAu%hut*sxg6{xu=F))uK*&&@LrZL<qxG5dCNUo}~|FDv(4JH<^FS(bZVi>fc?6n}R1vvpQq_o2;?5c{cp|8-a"
    "N-qAjiKG>}c(*+=^{}<HpD?GnHLhqZvaY%_H>?M&qMUKG#I%64sUv-}4Ke>IWUz@Z<FSFAohv^x+%p}waJ4`<x}>YM-mXBjhc1FOQaBAN3@sM8z^R?F=(UC_"
    ">nU_LCarX;pCu(MOS)1dUb4!sleSN-TdN5%r@7%JqpqPhx2-q0VX)0Gv@=R9(J~FO2QXT#G%%(#UAHHzHK8Ufg0$Q=w5c<w!7d}LZLp@a=`IDT*sfqE600Y("
    "%`(TW;hfPi6|^lf;4INJ1hx7lU#CejhqGZZ<GA>$Oq@n7bt~SqB#`5;>m(K{3A(Ja1hFZqnzlQu&@mV=BCNr%0ImG6P931J)iThoM<mH8s4;vr;xZ7n8mPOj"
    "pP_;%U9!P2O0BOWE49BRd?QA!(zM1bD>2hCYOa^G#IokFZl>U|4>HgtDXp@nI;q2~Sgyk{<FTKy53L8GtEdO60Ip>$oUBN!%`O*=A-91rZ>LtR*&MtpRW0?h"
    "oivcD6{c(~v9;wf^tAIVx~)8_P_3k=4l-&rZ!(%78Z5Ff)Ux9%;3aRhO)*fdl(Drak2GE=t+PtAyfXNvrL&@~#VA)d`JYFdJ2Yu5Sfx2NW-KkR)UgmS6S@2>"
    "d#uW{Xf+cQe<fovqpTyWkTmX}c{FXULaiaJ7A-Tibhx@SMy&0vX))icJun$2o-u^DM=>_D3@q9+B(q#8gQbi#h_Q&SjV6n;`?(?_UbfC5WVHvb4wl?3gRsLd"
    "A}Ox1bFDhHu`y(@cQE#~sxoD{B{2iEQ8h5Kcc_7>v#ee+Agpe(f~~r<|E1=xOtDck6SJ2n1}@w&LO9VJA+5Bfn5;;cy9R)<gfKI*PBIs_i!hC%7&MT!u%%_F"
    "U91E&A2`#vi=FPPdbW`zX0|f0fVe2G2Q9NOM6@O%F(kz{y{Q?w<+H>x8Y$v1=B>Y|L$sP4=ds1PAhc7gbgQ*9WU*_eo~lW?(y<|}Te#4%2DIubpeqHiVyfFL"
    "<}$H~#;h&7jX1d}Lbcj7|18R~0k*WU@2gibVk@t#q^TXU6)iJ1lBPGemojN6EIM&4v#c(xV=!#7lP>46R4hW25T$6T!Li#f$v18`GcbTOFtl7ZFt*_|do`1+"
    "J+JpLx3yC>G^2kuJ}*12mmmeSXE9{1>$pL*5vSp_F1jtaw5=O8yRh6a#<&_WhPF4cwz3Vj-lqLBI=N4+QmMBsho~(tE+{o3Ff+5LNVpLwC!}8|&8%my1vL1#"
    "BctsoMX8sy$g{wx*DzbKI5P<|G%V?=UNKlNEG2v@*CEHH!m`G**B|Y$aku@Y?ljsiZnps_mn?@Y1+ogYth0NuYoH-GUK#x{S};g4a=EuKv#c66ZLN(n7Poq?"
    "*CyIEh%g<n*r+x#D=y=zr?<N?t+huZC#*@I*EL@<d6>(url@YTZntPKC@{vVPA<(ePp4uvI<G-4do!A>Uah&Q*s+DGKc@#GUbN}0-ZiAPE;8q=3bBE#+q3hx"
    "j=FlT?5PDTOgLgSc&@%Oud?<q9=RE%(XjY6JTw@mNhw-5%PVFx{GKW};4O=)?lz4!U7(dJw5;E?f~}G?w>6wLM66pZy|Hs5sW1<;M=s5@A2Aa!0j)c@W3U*k"
    "=cbdVsIk<rg{YjkeYBAvzqiF9%d7>hgf0g$oH4vBE+iMR*`m!g6Qs4T8nI9>gSoh>zOzvu__8Cd!?*?{pQ?B<5V20M(Ws9hA}j%_47Z{!ptLiY2C!Ez^{S39"
    "GcrJ|<g79;FfL%QaVuiEN~F&$f+hDb*0jvGCox;DC@Da-@vS#BkfiD;1tpm-FSCZHSTXCX)GSIW7A(uPX)yXVcB^x@AhO#rGBnIMVJaLnw6Q`qYA0VccdXc`"
    "m?Ek+f3XxQL9NUwTQL5tbTV(Xpe<4)k*@o%Tcfoz(6$0AKP(TkzN1npb+mIXaH>44x37jXyfeNiu`d=Xav%k*54B7%ovT2yma%LloG^8$8#e}>LM~~cC9DLv"
    "9H<;L86=vvpR?sP+bY*I60!&}XsIu^4y(Vh$+O<ByeV8Sn=#q5HLQ?0>MTqw;<)Istg!p687_w@Q7O2tiZjeE)|#;_O|Lt$H!0PZW-(`?)GkOkmaR##>M>iS"
    "v8~UweX}*NAE&*wWh`Nqq%fYXw6m`y1u0oD)U}JbxUG<{aG$rTda*vFTQ148A})BhYbw1j8Y2g)NF;Np;Hp?2uBPL$zO7HTMzsSbdatRn`7Mf?elNT$t0-l)"
    "PPBzF7%6%t4zT2~RkdrXgcq8w-Z6bO`LRQ)E30@cRvtgGwm3{Qq9nPotF2fiHMnWC5HWlxY&JA7i7n7A*R*psT&?!9V5=K0!!aYZ#WaX83Ns2aRx}5-!?uth"
    "ODiuhzOVo(I;uyWCbPk;Z>(3e$uM@PFSAxGek(t$Cn2gSNUowbwyevm?6BV@nzAjmBpl;18MBnK)2sw6psM{R_OS3a5hjVdda*I4FtCv?MKu&C^D;K8Lol+V"
    "ZYra-e<$)Pl(N|=hbH#23a-Sq)u1u8cdP&})-b!QzAQDiQ!jh8%bvfrQM8aHSuNA7Xt;Hxs;dRA9<>LyvZxodE2Nq=@-uTQP&5!E*|lJ*f}LVG5jae#|Eg3d"
    "l_uY~cC;ibqOIyMtTU~k9kL`al&YMqkg0bhKeMGT;<72NsI9oPG^na9MKG1J)}>aw(<*zk@HObM6))lxFswr&-Ypuq5Uc$&T)DTY(X3ga2D$yABCQoMEw-f?"
    "5;4CR0<G}1=qFgMhb>+*x1?pKL#~~w7p(Iw7_ddJIVX6ru`7NtWUBG8sx2p^M6f9)FtjD4jj@|C&ZY#gq%4ytriy?s05qDj*fLbJy(^q4b*-VjYBCZwdAA6m"
    "i!Y0~sJ8O59WDShF1M7cTBVsBvof_QEH>&bt+azQ!?q`~)T=KY)G*30`>%gBbgD0`FR8VxX|z%&2C=cImZ-!cg1CXMRH^wFax#7<hOUS;SFxI`{H>%fsVguv"
    "9XMyZY^c~edc9~nV!)q12EV>Bf4&Jp6Smep^thC)o2g+uA+d@z|EK({Fgj(TZom+^L@}lu*ud_-VJ`SOghA*%EhD$9zaX5s2|IhT{5Vjw+c#mn`ZS9+?>U5-"
    "X{DSmVYt+~jH%nUN3bL*5;)<s?6-3&xi=a(F|ma<))CLP-K-8dI5iHibh~phFEi9O%_{{lVljEMXs|D&=>~!`oH&ZTBdi9qU^TO@^(^`|6f_sD+&H#0f3Nd5"
    "^)<0PmaBd)jJ1`rEH)xGmNbAaNvdM89UlQZTQTyc1RW76Ah?CNi6ySMH?fbTW-YwBoVE`m&@Ox{a<#uSd9#T*e3A3LGq&C<0yTZO0y-(QelX-V$u$JCx;U1t"
    "5u|puD7h58!JBorg}d#o#5l69^t_WJ(j>t)HoDfh)EKugM53ak|FGV(PB<#9W;8pn{4c__p0x0`Y&p3kOr(^z@-!Q{Os73Bj<X4=2eBNq3%6{nL!{m&fVFeB"
    "=QRX2_^g|-=PwYlQ#Y_Ml`^ZNsV~&A&oL`F$}YJiv85fn12EJmHz<j)lrlCIF|~UvF|)^}2eX_oS|qHs*qVs2fF=yIT`6a=a4#4%8L2_3La|;dtQ<iuS+Mf0"
    "v8%+hPb+mX?VvQXCny`PB(c9P_OP0*Ua~1CO0j3I(Jo9iX)#_nN;DR-cr+)pQ8q%i*f9CF4>S_B;5PRt6fml`&^TMTQXpoySheA<7dBfo%DJvA>oNE(|FmGV"
    "m9@Ub";

static tronn::TronWeights g_weights;
static bool g_ready = false;
static tronn::SMMCTS g_mcts(16384);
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
    // Quick forced-move check
    int legs[4], nl = 0;
    for (int d = 0; d < 4; ++d)
        if (tron::can_move(s, s.me, d)) legs[nl++] = d;
    if (nl == 0) return s.last_dir[s.me];
    if (nl == 1) return legs[0];

    // Pure Neural Network Policy (0-ply, < 0.1 ms/turn)
    
    
    tronn::Features feat;
    tronn::EvalOut ev;
    g_fsc.extract(s, s.me, feat);
    tronn::forward(g_weights, feat, g_nsc, ev);
    int best_d = legs[0];
    float best_p = -1.0f;
    for (int i = 0; i < nl; ++i) {
        int d = legs[i];
        if (ev.policy[d] > best_p) { best_p = ev.policy[d]; best_d = d; }
    }
    return best_d;
}

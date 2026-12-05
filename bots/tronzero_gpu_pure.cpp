// Auto-generated TronZero-GPU Bot (pure, max_sims=8000, batch_leaves=16, wall_limit=43.0ms)
// Connects to local RTX 5080 BF16 CUDA-Graph Shared-Memory Server (Local\\TronZeroGPU_v1) running TronNet-XL (2.35M params, 41x v3.1).
// Strictly enforces BOTH true end-to-end wall-clock budget (43.0ms/turn) AND official judge CPU budget!
#include "tron.hpp"

// nn_engine_gpu.hpp — TronZero-GPU Engine:
//   - Dual-Scale Full-Board 21x21x22 D4-Equivariant Features (14 local + 8 symmetric stride-2 macro global)
//   - Zero-Copy Windows Shared-Memory RTX 5080 BF16 CUDA-Graph Client (multi-process & multi-thread safe)
//   - Virtual-Loss GPU-Batched Simultaneous-Move MCTS (BatchedSMMCTS) + Strict Wall-Clock 50ms Budget
//   - Persistent Isolated Longest-Path Solver + Universal All-Mode check_secure_partition + 4x4 Root Matrix Safety

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace tronn_gpu {

inline constexpr int S_H = 21;
inline constexpr int S_W = 21;
inline constexpr int S_R = 10;          // half-width of 21x21 view (dy, dx in [-10..+10])
inline constexpr int C_IN = 22;         // 14 fine local + 8 symmetric stride-2 macro global
inline constexpr int G_DIM = 32;
inline constexpr int M_DIM = 10;
inline constexpr int SP_SIZE = S_H * S_W * C_IN; // 9,702 bytes

struct FeaturesXL {
    uint8_t spatial[SP_SIZE];   // NHWC uint8 in 0..255 (exact match for GPU channels_last)
    float global_f[G_DIM];
    float move_f[4][M_DIM];
    uint8_t legal_mask = 0;
    int connected_cnt = 0;
};

struct EvalOut {
    float policy[4];
    float value;
};

// Shared-memory IPC layout constants (must match gpu_server.py exactly!)
inline constexpr int32_t SHM_MAGIC = 0x545A4750;
inline constexpr int32_t SHM_VERSION = 1;
inline constexpr int32_t SHM_N_SLOTS = 24;
inline constexpr int32_t SHM_MAX_BATCH = 64;
inline constexpr size_t SHM_HDR_SIZE = 4096;
inline constexpr size_t SHM_SP_BYTES = size_t(SHM_MAX_BATCH) * SP_SIZE;
inline constexpr size_t SHM_GL_BYTES = size_t(SHM_MAX_BATCH) * G_DIM * sizeof(float);
inline constexpr size_t SHM_MV_BYTES = size_t(SHM_MAX_BATCH) * 4 * M_DIM * sizeof(float);
inline constexpr size_t SHM_OP_BYTES = size_t(SHM_MAX_BATCH) * 4 * sizeof(float);
inline constexpr size_t SHM_OV_BYTES = size_t(SHM_MAX_BATCH) * sizeof(float);

inline constexpr size_t SHM_OFF_STATE  = 0;
inline constexpr size_t SHM_OFF_NITEMS = 4;
inline constexpr size_t SHM_OFF_PID    = 8;
inline constexpr size_t SHM_OFF_SP     = 64;
inline constexpr size_t SHM_OFF_GL     = (SHM_OFF_SP + SHM_SP_BYTES + 63) & ~size_t(63);
inline constexpr size_t SHM_OFF_MV     = (SHM_OFF_GL + SHM_GL_BYTES + 63) & ~size_t(63);
inline constexpr size_t SHM_OFF_OP     = (SHM_OFF_MV + SHM_MV_BYTES + 63) & ~size_t(63);
inline constexpr size_t SHM_OFF_OV     = (SHM_OFF_OP + SHM_OP_BYTES + 63) & ~size_t(63);
inline constexpr size_t SHM_SLOT_SIZE  = (SHM_OFF_OV + SHM_OV_BYTES + 4095) & ~size_t(4095);
inline constexpr size_t SHM_TOTAL_SIZE = SHM_HDR_SIZE + size_t(SHM_N_SLOTS) * SHM_SLOT_SIZE;

// ============================================================================
// Dual-Scale Full-Board Feature Extractor (exact D4 equivariance!)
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


    // Helper: quantize float [0,1] -> uint8 [0,255]
    static inline uint8_t q255(float x) {
        int v = int(x * 255.0f + 0.5f);
        return uint8_t(v < 0 ? 0 : (v > 255 ? 255 : v));
    }

    // Extract 21x21x22 + 32 global + 4x10 move features from ALREADY-PREPARED board caches!
    void extract_from_prepared(const tron::State& s, int me, FeaturesXL& out, bool swap_2p = false) {
        const int W = sh_W, H = sh_H, N = sh_N, maxp = sh_maxp;
        static constexpr int DEL[4] = {-STR, 1, STR, -1};
        const int my_p = prio(me, s.turn, N);
        const int mx = s.x[me], my = s.y[me];
        const int m_root = sh_head[me];

        int alive_cnt = 0, en_cnt = 0;
        for (int k = 0; k < N; ++k) {
            if (s.alive[k]) {
                ++alive_cnt;
                if (k != me) ++en_cnt;
            }
        }

        if (swap_2p && N == 2) {
            for (int p = 0; p < maxp; ++p) std::swap(d_me[p], d_en[p]);
        } else {
            std::fill(d_me, d_me + maxp, INF16);
            int qb = 0, qe = 0;
            d_me[m_root] = 0;
            q[qe++] = int16_t(m_root);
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

            std::fill(d_en, d_en + maxp, INF16);
            qb = qe = 0;
            for (int k = 0; k < N; ++k) {
                if (k != me && s.alive[k]) {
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

        auto parity_cap = [](int c0, int c1, int hcol) -> int {
            int first = (hcol == 0) ? c1 : c0;
            int second = (hcol == 0) ? c0 : c1;
            return (first > second) ? (2 * second + 1) : (2 * first);
        };

        int total_free = 0, my_vor = 0, en_vor = 0, frontier_cnt = 0;
        int my_vor_c[2] = {0, 0}, en_vor_c[2] = {0, 0};
        int my_reach = 0, my_reach_c[2] = {0, 0};
        int min_meet = 999;

        for (int y = 0; y < H; ++y) {
            int row = (y + 1) * STR + 1;
            for (int x = 0; x < W; ++x) {
                int p = row + x;
                if (wall[p]) continue;
                ++total_free;
                int dm = d_me[p], de = d_en[p];
                int par = (x + y) & 1;
                if (dm < INF16) {
                    ++my_reach;
                    my_reach_c[par]++;
                    if (de < INF16 && dm + de < min_meet) min_meet = dm + de;
                }
                int ow = owner[p];
                if (ow == me) {
                    ++my_vor;
                    my_vor_c[par]++;
                    if (de < INF16 && std::abs(dm - de) <= 1) ++frontier_cnt;
                } else if (ow >= 0) {
                    ++en_vor;
                    en_vor_c[par]++;
                }
            }
        }

        int connected_enemies = 0;
        int nearest_en_bfs = 999;
        for (int k = 0; k < N; ++k) {
            if (k == me || !s.alive[k]) continue;
            int hk = sh_head[k];
            int bestd = INF16;
            for (int d = 0; d < 4; ++d) {
                int dd = d_me[hk + DEL[d]];
                if (dd < bestd) bestd = dd;
            }
            if (bestd < INF16) {
                ++connected_enemies;
                if (bestd + 1 < nearest_en_bfs) nearest_en_bfs = bestd + 1;
            }
        }
        out.connected_cnt = connected_enemies;

        int my_ch = sh_ch_cap[me];
        int my_vor_p = parity_cap(my_vor_c[0], my_vor_c[1], (mx + my) & 1);
        int my_reach_p = parity_cap(my_reach_c[0], my_reach_c[1], (mx + my) & 1);
        int max_en_vor = 0, sum_en_vor = 0, rank_vor = 0;
        int max_en_ch = 0, rank_ch = 0;
        for (int k = 0; k < N; ++k) {
            if (k == me || !s.alive[k]) continue;
            int vk = sh_vor_cnt[k];
            sum_en_vor += vk;
            if (vk > max_en_vor) max_en_vor = vk;
            if (vk > my_vor) ++rank_vor;
            if (sh_ch_cap[k] > max_en_ch) max_en_ch = sh_ch_cap[k];
            if (sh_ch_cap[k] > my_ch) ++rank_ch;
        }
        float avg_en_vor = en_cnt > 0 ? float(sum_en_vor) / float(en_cnt) : 0.0f;

        uint8_t any_en_head[SZ] = {};
        uint8_t hi_en_head[SZ]  = {};
        for (int k = 0; k < N; ++k) {
            if (k == me || !s.alive[k]) continue;
            int p = sh_head[k];
            any_en_head[p] = 1;
            if (prio(k, s.turn, N) < my_p) hi_en_head[p] = 1;
        }

        // ---- 1. Spatial 21x21x22 (NHWC uint8, 100% D4-equivariant!) ----
        std::memset(out.spatial, 0, sizeof(out.spatial));
        const int my_par = (mx + my) & 1;
        const float inv_dist = 1.0f / 32.0f;
        const int prev_x = (s.turn > 0) ? (mx - tron::DX[s.last_dir[me]]) : -99;
        const int prev_y = (s.turn > 0) ? (my - tron::DY[s.last_dir[me]]) : -99;

        for (int dy = -S_R; dy <= S_R; ++dy) {
            const int wy = my + dy;
            for (int dx = -S_R; dx <= S_R; ++dx) {
                const int wx = mx + dx;
                uint8_t* dst = out.spatial + ((dy + S_R) * S_W + (dx + S_R)) * C_IN;

                // ---- Channels 0..13: Exact 1-to-1 local 21x21 view ----
                if (wx < 0 || wx >= W || wy < 0 || wy >= H) {
                    dst[0] = 255;
                    dst[1] = 255;
                } else {
                    const int8_t c = s.cell[wy][wx];
                    const int p = (wy + 1) * STR + (wx + 1);
                    if (c != tron::EMPTY) {
                        dst[0] = 255;
                        if (c == tron::WALL) dst[1] = 255;
                        else if (c == me) dst[2] = 255;
                    }
                    if (any_en_head[p]) {
                        if (hi_en_head[p]) dst[3] = 255;
                        else dst[4] = 255;
                    }
                    if (((wx + wy) & 1) == my_par) dst[5] = 255;
                    if (c == tron::EMPTY) {
                        int deg = (!wall[p - STR]) + (!wall[p + 1]) + (!wall[p + STR]) + (!wall[p - 1]);
                        dst[6] = uint8_t(deg * 63 + (deg == 4 ? 3 : 0));
                        int dm = d_me[p], de = d_en[p];
                        if (dm < INF16) dst[7] = q255(std::max(0.0f, 1.0f - float(dm) * inv_dist));
                        if (de < INF16) dst[8] = q255(std::max(0.0f, 1.0f - float(de) * inv_dist));
                        int ow = owner[p];
                        if (ow == me) dst[9] = 255;
                        else if (ow >= 0) dst[10] = 255;
                        if (dm < INF16 && de < INF16 && std::abs(dm - de) <= 1) dst[11] = 255;
                        if (is_art[p]) dst[12] = 255;
                    }
                    if (wx == prev_x && wy == prev_y) dst[13] = 255;
                }

                // ---- Channels 14..21: Symmetric stride-2 5-cell cross macro global view ----
                const int gx0 = mx + 2 * dx;
                const int gy0 = my + 2 * dy;
                static constexpr int CX[5] = {0, 0, 1, 0, -1};
                static constexpr int CY[5] = {0, -1, 0, 1, 0};
                static constexpr int CW[5] = {2, 1, 1, 1, 1};
                int s_free = 0, s_wall = 0, s_myv = 0, s_env = 0, s_front = 0, s_ap = 0;
                uint8_t m_en = 0, m_hi = 0;
                for (int t = 0; t < 5; ++t) {
                    const int tx = gx0 + CX[t], ty = gy0 + CY[t], wt = CW[t];
                    if (tx < 0 || tx >= W || ty < 0 || ty >= H) {
                        s_wall += wt;
                        continue;
                    }
                    const int8_t c = s.cell[ty][tx];
                    const int p = (ty + 1) * STR + (tx + 1);
                    if (c == tron::EMPTY) {
                        s_free += wt;
                        int ow = owner[p];
                        if (ow == me) s_myv += wt;
                        else if (ow >= 0) s_env += wt;
                        if (d_me[p] < INF16 && d_en[p] < INF16 && std::abs(int(d_me[p]) - int(d_en[p])) <= 1) s_front += wt;
                        if (is_art[p]) s_ap += wt;
                    } else if (c == tron::WALL) {
                        s_wall += wt;
                    }
                    if (any_en_head[p]) m_en = 255;
                    if (hi_en_head[p])  m_hi = 255;
                }
                dst[14] = uint8_t((s_free  * 255 + 3) / 6);
                dst[15] = uint8_t((s_wall  * 255 + 3) / 6);
                dst[16] = m_en;
                dst[17] = m_hi;
                dst[18] = uint8_t((s_myv   * 255 + 3) / 6);
                dst[19] = uint8_t((s_env   * 255 + 3) / 6);
                dst[20] = uint8_t((s_front * 255 + 3) / 6);
                dst[21] = uint8_t((s_ap    * 255 + 3) / 6);
            }
        }

        // ---- 2. Global 32D D4-invariant features ----
        const float area = float(W * H);
        const float inv_area = 1.0f / area;
        const float inv_free = 1.0f / float(std::max(1, total_free));
        float* g = out.global_f;
        std::memset(g, 0, sizeof(out.global_f));
        g[0]  = (N == 2) ? 1.0f : 0.0f;
        g[1]  = (N == 3 || N == 4) ? 1.0f : 0.0f;
        g[2]  = (N > 4) ? 1.0f : 0.0f;
        g[3]  = float(alive_cnt) / float(N);
        g[4]  = float(s.turn) / float(std::max(1, s.max_turns));
        g[5]  = float(total_free) * inv_area;
        g[6]  = (N > 1) ? float(my_p) / float(N - 1) : 0.0f;
        g[7]  = (my_p == 0) ? 1.0f : 0.0f;
        g[8]  = (connected_enemies == 0) ? 1.0f : 0.0f;
        g[9]  = float(connected_enemies) / float(std::max(1, alive_cnt - 1));
        g[10] = (nearest_en_bfs < 900) ? std::max(0.0f, 1.0f - float(nearest_en_bfs) / 40.0f) : 0.0f;
        g[11] = (min_meet < 900) ? std::max(0.0f, 1.0f - float(min_meet) / 40.0f) : 0.0f;
        g[12] = float(my_reach) * inv_free;
        g[13] = float(my_reach_p) * inv_free;
        g[14] = float(my_ch) * inv_free;
        g[15] = float(my_vor) * inv_free;
        g[16] = float(my_vor_p) * inv_free;
        g[17] = float(en_vor) * inv_free;
        g[18] = float(my_vor - max_en_vor) / float(std::max(1, my_vor + max_en_vor));
        g[19] = float(my_vor - avg_en_vor) / float(std::max(1.0f, float(my_vor) + avg_en_vor));
        g[20] = float(my_ch - max_en_ch) / float(std::max(1, my_ch + max_en_ch));
        g[21] = (en_cnt > 0) ? 1.0f - float(rank_vor) / float(en_cnt) : 1.0f;
        g[22] = (en_cnt > 0) ? 1.0f - float(rank_ch) / float(en_cnt) : 1.0f;
        g[23] = float(frontier_cnt) / float(std::max(1, my_vor + 1));
        g[24] = float(std::min(mx, W - 1 - mx)) / float(W / 2);
        g[25] = float(std::min(my, H - 1 - my)) / float(H / 2);
        int my_deg = 0;
        for (int d = 0; d < 4; ++d) my_deg += (!wall[m_root + DEL[d]]);
        g[26] = float(my_deg) * 0.25f;
        g[27] = (my_deg == 1) ? 1.0f : 0.0f;
        int adj_hi = 0, adj_lo = 0;
        for (int k = 0; k < N; ++k) {
            if (k == me || !s.alive[k]) continue;
            int md = std::abs(s.x[k] - mx) + std::abs(s.y[k] - my);
            if (md <= 2) {
                if (prio(k, s.turn, N) < my_p) ++adj_hi;
                else ++adj_lo;
            }
        }
        g[28] = float(std::min(adj_hi, 3)) / 3.0f;
        g[29] = float(std::min(adj_lo, 3)) / 3.0f;
        g[30] = float(my_vor) * inv_area;
        g[31] = float(my_ch) * inv_area;

        // ---- 3. Per-direction 4x10 D4-equivariant move features ----
        out.legal_mask = 0;
        for (int d = 0; d < 4; ++d) {
            float* mf = out.move_f[d];
            std::memset(mf, 0, M_DIM * sizeof(float));
            int nx = mx + tron::DX[d], ny = my + tron::DY[d];
            if (!tron::is_free(s, nx, ny)) continue;
            out.legal_mask |= uint8_t(1u << d);
            int np = (ny + 1) * STR + (nx + 1);
            mf[0] = 1.0f;
            mf[1] = (d == s.last_dir[me]) ? 1.0f : 0.0f;
            int deg = 0, deg2 = 0, wall_adj = 0;
            for (int e = 0; e < 4; ++e) {
                int qp = np + DEL[e];
                if (!wall[qp]) {
                    ++deg;
                    for (int f = 0; f < 4; ++f) deg2 += (!wall[qp + DEL[f]]);
                } else {
                    ++wall_adj;
                }
            }
            mf[2] = float(deg) * 0.25f;
            mf[3] = (deg == 0) ? 1.0f : 0.0f;
            mf[4] = float(deg2) / 12.0f;
            bool ho_die = false, ho_kill = false;
            for (int k = 0; k < N; ++k) {
                if (k == me || !s.alive[k]) continue;
                int md = std::abs(s.x[k] - nx) + std::abs(s.y[k] - ny);
                if (md == 1) {
                    if (prio(k, s.turn, N) < my_p) ho_die = true;
                    else ho_kill = true;
                }
            }
            mf[5] = ho_die ? 1.0f : 0.0f;
            mf[6] = ho_kill ? 1.0f : 0.0f;
            mf[7] = is_art[np] ? 1.0f : 0.0f;
            mf[8] = (d_en[np] < INF16 && d_en[np] <= 2) ? 1.0f : 0.0f;
            mf[9] = float(wall_adj) * 0.25f;
        }
    }

    void extract(const tron::State& s, int me, FeaturesXL& out) {
        prepare_board(s);
        extract_from_prepared(s, me, out, false);
    }
};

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
// Zero-Copy Windows Shared-Memory GPU Inference Client (RTX 5080 BF16 Server)
// ============================================================================
struct GpuClient {
#if defined(_WIN32)
    HANDLE hMap = nullptr;
    uint8_t* base = nullptr;
    int slot = -1;
    uint32_t my_pid = 0;
    std::string shm_name = "Local\\TronZeroGPU_v1";

    static bool is_pid_alive(uint32_t pid) {
        if (pid == 0) return false;
        HANDLE hp = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, DWORD(pid));
        if (!hp) return false;
        DWORD code = 0;
        bool alive = (GetExitCodeProcess(hp, &code) && code == STILL_ACTIVE);
        CloseHandle(hp);
        return alive;
    }

    bool connect(const std::string& name = "Local\\TronZeroGPU_v1") {
        if (base && slot >= 0) return true;
        shm_name = name;
        my_pid = uint32_t(GetCurrentProcessId());
        for (int attempt = 0; attempt < 200; ++attempt) {
            hMap = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, shm_name.c_str());
            if (hMap) break;
            Sleep(5);
        }
        if (!hMap) return false;
        base = static_cast<uint8_t*>(MapViewOfFile(hMap, FILE_MAP_ALL_ACCESS, 0, 0, SHM_TOTAL_SIZE));
        if (!base) { CloseHandle(hMap); hMap = nullptr; return false; }

        auto* hdr = reinterpret_cast<std::atomic<int32_t>*>(base);
        if (hdr[0].load(std::memory_order_acquire) != SHM_MAGIC) { disconnect(); return false; }
        // Wait briefly if server is finishing startup or hot-reloading
        for (int w = 0; w < 2000 && hdr[4].load(std::memory_order_acquire) != 1; ++w) Sleep(2);
        if (hdr[4].load(std::memory_order_acquire) != 1) { disconnect(); return false; }

        // Claim a free slot (reclaiming stale slots from any exited process)
        for (int pass = 0; pass < 40 && slot < 0; ++pass) {
            for (int i = 0; i < SHM_N_SLOTS; ++i) {
                uint8_t* sb = base + SHM_HDR_SIZE + size_t(i) * SHM_SLOT_SIZE;
                auto* st = reinterpret_cast<std::atomic<int32_t>*>(sb + SHM_OFF_STATE);
                auto* pidp = reinterpret_cast<std::atomic<int32_t>*>(sb + SHM_OFF_PID);
                int32_t exp = 0;
                if (st->compare_exchange_strong(exp, 1, std::memory_order_acq_rel)) {
                    pidp->store(int32_t(my_pid), std::memory_order_release);
                    slot = i;
                    break;
                }
                // Reclaim orphaned slot if owner process is dead
                int32_t opid = pidp->load(std::memory_order_acquire);
                if (exp != 0 && opid != 0 && opid != int32_t(my_pid) && !is_pid_alive(uint32_t(opid))) {
                    if (st->compare_exchange_strong(exp, 1, std::memory_order_acq_rel)) {
                        pidp->store(int32_t(my_pid), std::memory_order_release);
                        slot = i;
                        break;
                    }
                }
            }
            if (slot < 0) Sleep(1);
        }
        return (slot >= 0);
    }

    void disconnect() {
        if (base && slot >= 0) {
            uint8_t* sb = base + SHM_HDR_SIZE + size_t(slot) * SHM_SLOT_SIZE;
            auto* st = reinterpret_cast<std::atomic<int32_t>*>(sb + SHM_OFF_STATE);
            auto* pidp = reinterpret_cast<std::atomic<int32_t>*>(sb + SHM_OFF_PID);
            pidp->store(0, std::memory_order_release);
            st->store(0, std::memory_order_release);
            slot = -1;
        }
        if (base) { UnmapViewOfFile(base); base = nullptr; }
        if (hMap) { CloseHandle(hMap); hMap = nullptr; }
    }

    ~GpuClient() { disconnect(); }

    // Submit up to SHM_MAX_BATCH FeaturesXL directly into our shared-memory slot and wait for RTX 5080 results
    bool infer_batch(const FeaturesXL* feats, EvalOut* outs, int n) {
        if (n <= 0) return true;
        if (!base || slot < 0) return false;
        int off = 0;
        while (off < n) {
            int chunk = std::min(n - off, int(SHM_MAX_BATCH));
            uint8_t* sb = base + SHM_HDR_SIZE + size_t(slot) * SHM_SLOT_SIZE;
            auto* st = reinterpret_cast<std::atomic<int32_t>*>(sb + SHM_OFF_STATE);
            auto* ni = reinterpret_cast<std::atomic<int32_t>*>(sb + SHM_OFF_NITEMS);
            uint8_t* sp_dst = sb + SHM_OFF_SP;
            float* gl_dst = reinterpret_cast<float*>(sb + SHM_OFF_GL);
            float* mv_dst = reinterpret_cast<float*>(sb + SHM_OFF_MV);
            const float* op_src = reinterpret_cast<const float*>(sb + SHM_OFF_OP);
            const float* ov_src = reinterpret_cast<const float*>(sb + SHM_OFF_OV);

            for (int i = 0; i < chunk; ++i) {
                const FeaturesXL& f = feats[off + i];
                std::memcpy(sp_dst + size_t(i) * SP_SIZE, f.spatial, SP_SIZE);
                std::memcpy(gl_dst + size_t(i) * G_DIM, f.global_f, G_DIM * sizeof(float));
                std::memcpy(mv_dst + size_t(i) * 4 * M_DIM, f.move_f, 4 * M_DIM * sizeof(float));
            }
            ni->store(int32_t(chunk), std::memory_order_release);
            st->store(2, std::memory_order_release); // REQ_READY

            // Tight low-latency spin waiting for RTX 5080 completion (~0.3 - 0.8 ms)
            int spins = 0;
            while (st->load(std::memory_order_acquire) != 3) {
                if (++spins > 2000) {
                    SwitchToThread();
                    spins = 0;
                    auto* hdr = reinterpret_cast<std::atomic<int32_t>*>(base);
                    if (hdr[4].load(std::memory_order_acquire) == 0) return false;
                }
            }

            // Unpack logits -> masked softmax policy + value
            for (int i = 0; i < chunk; ++i) {
                const uint8_t lm = feats[off + i].legal_mask;
                const float* lg = op_src + size_t(i) * 4;
                EvalOut& o = outs[off + i];
                o.value = std::clamp(ov_src[i], 0.0f, 1.0f);
                if (lm == 0) {
                    o.policy[0] = o.policy[1] = o.policy[2] = o.policy[3] = 0.0f;
                } else {
                    float mx_l = -1e30f;
                    for (int d = 0; d < 4; ++d) if ((lm & (1u << d)) && lg[d] > mx_l) mx_l = lg[d];
                    float esum = 0.0f;
                    for (int d = 0; d < 4; ++d) {
                        if (lm & (1u << d)) { o.policy[d] = std::exp(lg[d] - mx_l); esum += o.policy[d]; }
                        else o.policy[d] = 0.0f;
                    }
                    float inv = (esum > 0.0f) ? (1.0f / esum) : 1.0f;
                    for (int d = 0; d < 4; ++d) o.policy[d] *= inv;
                }
            }
            st->store(1, std::memory_order_release); // CLAIMED_IDLE
            off += chunk;
        }
        return true;
    }
#else
    bool connect(const std::string& = "") { return false; }
    void disconnect() {}
    bool infer_batch(const FeaturesXL*, EvalOut*, int) { return false; }
#endif
};

// ============================================================================
// GPU-Batched Simultaneous-Move MCTS with Virtual Loss + Strict Wall-Clock Cap
// ============================================================================
struct BatchedSMMCTS {
    static constexpr int MAX_ACT = 3;
    static constexpr int MAX_CHILDREN = 64; // 4^3
    static constexpr int MAX_LEAVES_BATCH = 20;

    struct Node {
        int visits = 0;
        int n_act = 0;
        uint8_t legal[MAX_ACT] = {};
        float prior[MAX_ACT][4] = {};
        float init_v[MAX_ACT] = {};
        int N_a[MAX_ACT][4] = {};
        float W_a[MAX_ACT][4] = {};
        int vl_a[MAX_ACT][4] = {};       // virtual loss in-flight count
        int vl_tot = 0;                    // virtual loss in-flight total at node
        int child_idx[MAX_CHILDREN];
        bool expanded = false;
        bool terminal = false;
        bool term_me_dead = false;
        float term_v[MAX_ACT] = {};

        void reset() {
            visits = 0;
            n_act = 0;
            vl_tot = 0;
            expanded = false;
            terminal = false;
            term_me_dead = false;
            std::memset(legal, 0, sizeof legal);
            std::memset(N_a, 0, sizeof N_a);
            std::memset(W_a, 0, sizeof W_a);
            std::memset(vl_a, 0, sizeof vl_a);
            for (int i = 0; i < MAX_CHILDREN; ++i) child_idx[i] = -1;
        }
    };

    std::vector<Node> pool;
    std::vector<Node> pool_tmp;
    FeatScratch fsc;
    FeaturesXL feat_buf[MAX_LEAVES_BATCH * MAX_ACT + 4];
    EvalOut eval_buf[MAX_LEAVES_BATCH * MAX_ACT + 4];

    int act_ids[MAX_ACT];
    int n_act = 1;
    int bg_root_dir[tron::MAXN];

    bool has_prev = false;
    tron::State prev_root_s;
    int prev_act_ids[MAX_ACT] = {};
    int prev_n_act = 0;
    int prev_bg_dir[tron::MAXN] = {};

    float c_puct = 1.40f;
    float fpu_red = 0.12f;

    explicit BatchedSMMCTS(size_t reserve_nodes = 32768) {
        pool.reserve(reserve_nodes);
        pool_tmp.reserve(reserve_nodes);
    }

    void compact_subtree(int child_root) {
        pool_tmp.clear();
        std::vector<int> remap(pool.size(), -1);
        std::vector<int> order;
        order.reserve(512);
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
            pool_tmp[i].vl_tot = 0;
            std::memset(pool_tmp[i].vl_a, 0, sizeof(pool_tmp[i].vl_a));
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

    void select_active_players(const tron::State& s, int me) {
        act_ids[0] = me;
        n_act = 1;
        if (s.N == 2) {
            int opp = 1 - me;
            if (s.alive[opp]) {
                fsc.extract(s, me, feat_buf[0]);
                if (feat_buf[0].connected_cnt > 0) {
                    act_ids[1] = opp;
                    n_act = 2;
                }
            }
            return;
        }
        fsc.extract(s, me, feat_buf[0]);
        if (feat_buf[0].connected_cnt == 0) return;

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
            if (nc >= 2 && (cands[1].urgent || cands[1].dist <= 10)) {
                act_ids[n_act++] = cands[1].id;
            }
        }
    }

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

    int select_action(const Node& nd, int i) const {
        uint8_t lm = nd.legal[i];
        if (lm == 0) return 0;
        if ((lm & (lm - 1)) == 0) return std::countr_zero(lm);

        const float sqrt_n = std::sqrt(float(nd.visits + nd.vl_tot + 1));
        const float fpu = std::max(0.0f, nd.init_v[i] - fpu_red);
        int best_d = -1;
        float best_sc = -1e30f;
        for (int d = 0; d < 4; ++d) {
            if (!(lm & (1u << d))) continue;
            int na = nd.N_a[i][d];
            int vl = nd.vl_a[i][d];
            int eff_n = na + vl;
            // Virtual loss counts as 0.0 value (conservative discouragement of duplicate in-flight selection)
            float q = (eff_n > 0) ? (nd.W_a[i][d] / float(eff_n)) : fpu;
            float u = c_puct * nd.prior[i][d] * sqrt_n / float(1 + eff_n);
            float sc = q + u;
            if (sc > best_sc) { best_sc = sc; best_d = d; }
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
        float root_policy[4];
        int sims;
        double wall_ms;
    };

    // Batch-expand a single node (used for root)
    void expand_single_node(int nid, const tron::State& s, GpuClient& gpu) {
        Node& nd = pool[nid];
        nd.n_act = n_act;
        nd.expanded = true;
        if (s.over || !s.alive[act_ids[0]]) {
            nd.terminal = true;
            nd.term_me_dead = !s.alive[act_ids[0]];
            for (int i = 0; i < n_act; ++i) {
                float sc = terminal_rank_score(s, act_ids[i]);
                if (!s.alive[act_ids[i]]) sc += 1e-4f * float(s.death_turn[act_ids[i]]);
                nd.term_v[i] = std::clamp(sc, 0.0f, 1.0f);
            }
            return;
        }
        fsc.prepare_board(s);
        int q_cnt = 0, q_slot[MAX_ACT];
        bool first_done = false;
        for (int i = 0; i < n_act; ++i) {
            int pid = act_ids[i];
            if (!s.alive[pid]) {
                nd.legal[i] = 0;
                nd.init_v[i] = terminal_rank_score(s, pid);
                for (int d = 0; d < 4; ++d) nd.prior[i][d] = 0.0f;
                q_slot[i] = -1;
                continue;
            }
            bool can_swap_2p = (s.N == 2 && first_done);
            fsc.extract_from_prepared(s, pid, feat_buf[q_cnt], can_swap_2p);
            first_done = true;
            nd.legal[i] = feat_buf[q_cnt].legal_mask;
            q_slot[i] = q_cnt++;
        }
        if (q_cnt > 0) gpu.infer_batch(feat_buf, eval_buf, q_cnt);
        for (int i = 0; i < n_act; ++i) {
            if (q_slot[i] >= 0) {
                const EvalOut& ev = eval_buf[q_slot[i]];
                nd.init_v[i] = ev.value;
                for (int d = 0; d < 4; ++d) nd.prior[i][d] = ev.policy[d];
            }
        }
        if (s.N == 2 && n_act == 2 && s.alive[act_ids[0]] && s.alive[act_ids[1]]) {
            float v0 = 0.5f * (nd.init_v[0] + (1.0f - nd.init_v[1]));
            nd.init_v[0] = v0;
            nd.init_v[1] = 1.0f - v0;
        }
    }

    struct PendingPath {
        int plen = 0;
        int nodes[128];
        int acts[128][MAX_ACT];
        int leaf_nid = -1;
        bool is_new = false;
        bool is_term = false;
        tron::State leaf_s;
        float leaf_v[MAX_ACT] = {};
        int q_idx[MAX_ACT] = {-1, -1, -1};
    };

    SearchResult search(const tron::State& root_s, int me, GpuClient& gpu,
                        int max_sims, int batch_leaves,
                        double wall_limit_ms, double cpu_stop_margin_ms,
                        std::chrono::steady_clock::time_point t_start,
                        bool add_noise = false, uint64_t* rng_state = nullptr,
                        bool reuse_tree = false) {
        auto wall_elapsed = [&]() -> double {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        };

        select_active_players(root_s, me);
        for (int k = 0; k < root_s.N; ++k) {
            bg_root_dir[k] = root_s.alive[k] ? fast_bg_move(root_s, k) : root_s.last_dir[k];
        }

        bool reused = false;
        if (reuse_tree && has_prev && !pool.empty() &&
            root_s.N == prev_root_s.N && root_s.turn == prev_root_s.turn + 1 &&
            n_act == prev_n_act && prev_act_ids[0] == me) {
            bool same_acts = true;
            for (int i = 0; i < n_act; ++i)
                if (act_ids[i] != prev_act_ids[i] || !root_s.alive[act_ids[i]]) same_acts = false;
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
            expand_single_node(root, root_s, gpu);
        }

        if (reuse_tree) {
            has_prev = true;
            prev_root_s = root_s;
            prev_n_act = n_act;
            for (int i = 0; i < n_act; ++i) prev_act_ids[i] = act_ids[i];
            for (int k = 0; k < root_s.N; ++k) prev_bg_dir[k] = bg_root_dir[k];
        } else {
            has_prev = false;
        }

        uint8_t my_lm = pool[root].legal[0];
        if (my_lm == 0) {
            SearchResult res{root_s.last_dir[me], pool[root].init_v[0], {0, 0, 0, 0}, 0, wall_elapsed()};
            res.root_policy[root_s.last_dir[me]] = 1.0f;
            return res;
        }
        if ((my_lm & (my_lm - 1)) == 0) {
            int only_d = std::countr_zero(my_lm);
            SearchResult res{only_d, pool[root].init_v[0], {0, 0, 0, 0}, 1, wall_elapsed()};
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
                        float u1 = std::max(1e-6f, next_u());
                        float u2 = std::max(1e-6f, next_u());
                        g[d] = -std::log(u1) * std::pow(u2, 0.25f);
                        gsum += g[d];
                    }
                }
                if (gsum > 0.0f) {
                    const float eps = 0.14f;
                    for (int d = 0; d < 4; ++d)
                        if (lm & (1u << d))
                            pool[root].prior[i][d] = (1.0f - eps) * pool[root].prior[i][d] + eps * (g[d] / gsum);
                }
            }
        }

        // Unmodeled higher-priority enemy head-on shield at root (4p/12p)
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

        PendingPath batch[MAX_LEAVES_BATCH];
        const int K = std::clamp(batch_leaves, 1, MAX_LEAVES_BATCH);
        int sims = 0;

        while (sims < max_sims) {
            if (wall_limit_ms > 0.0 && wall_elapsed() >= wall_limit_ms) break;
            if (cpu_stop_margin_ms > 0.0 && tron::budget_left() < cpu_stop_margin_ms) break;

            int b_cnt = 0;
            int q_cnt = 0;
            const int b_target = std::min(K, max_sims - sims);

            for (int b = 0; b < b_target; ++b) {
                PendingPath& pp = batch[b_cnt];
                pp.plen = 0;
                pp.leaf_nid = -1;
                pp.is_new = false;
                pp.is_term = false;
                for (int i = 0; i < MAX_ACT; ++i) pp.q_idx[i] = -1;

                int cur = root;
                tron::State s = root_s;
                bool dup_in_flight = false;

                while (true) {
                    Node& nd = pool[cur];
                    if (nd.terminal) {
                        pp.is_term = true;
                        for (int i = 0; i < n_act; ++i) pp.leaf_v[i] = nd.term_v[i];
                        break;
                    }
                    if (!nd.expanded) {
                        // Already allocated earlier in THIS batch and awaiting GPU eval -> skip duplicate
                        dup_in_flight = true;
                        break;
                    }

                    int chosen[MAX_ACT] = {};
                    bool forced_root = false;
                    if (pp.plen == 0 && !add_noise && n_act == 2 && nd.legal[0] && nd.legal[1]) {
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

                    if (pp.plen < 127) {
                        pp.nodes[pp.plen] = cur;
                        for (int i = 0; i < n_act; ++i) pp.acts[pp.plen][i] = chosen[i];
                        ++pp.plen;
                    }
                    // Apply virtual loss along path
                    nd.vl_tot += 1;
                    for (int i = 0; i < n_act; ++i) nd.vl_a[i][chosen[i]] += 1;

                    int moves[tron::MAXN];
                    for (int k = 0; k < s.N; ++k)
                        moves[k] = (pp.plen == 1) ? bg_root_dir[k] : (s.alive[k] ? fast_bg_move(s, k) : s.last_dir[k]);
                    for (int i = 0; i < n_act; ++i) {
                        int pid = act_ids[i];
                        moves[pid] = (nd.legal[i] != 0) ? chosen[i] : s.last_dir[pid];
                    }
                    bool unmodeled_ho_kill = false;
                    if (pp.plen == 1 && s.N > 2 && (unmodeled_danger_mask & (1u << chosen[0])) && unmodeled_danger_mask != my_lm) {
                        unmodeled_ho_kill = true;
                    }
                    tron::step(s, moves);
                    if (unmodeled_ho_kill && s.alive[me]) {
                        s.alive[me] = false;
                        s.death_turn[me] = s.turn - 1;
                        s.cause[me] = tron::HEAD_ON;
                    }

                    int nxt = pool[cur].child_idx[jk];
                    if (nxt < 0) {
                        nxt = alloc_node();
                        pool[cur].child_idx[jk] = nxt;
                        Node& leaf = pool[nxt];
                        leaf.n_act = n_act;
                        pp.leaf_nid = nxt;
                        pp.is_new = true;

                        if (s.over || !s.alive[act_ids[0]]) {
                            leaf.expanded = true;
                            leaf.terminal = true;
                            leaf.term_me_dead = !s.alive[act_ids[0]];
                            leaf.visits = 1;
                            pp.is_term = true;
                            for (int i = 0; i < n_act; ++i) {
                                float sc = terminal_rank_score(s, act_ids[i]);
                                if (!s.alive[act_ids[i]]) sc += 1e-4f * float(s.death_turn[act_ids[i]]);
                                leaf.term_v[i] = pp.leaf_v[i] = std::clamp(sc, 0.0f, 1.0f);
                            }
                        } else {
                            // Extract dual-scale XL features right now & enqueue for GPU batch!
                            pp.leaf_s = s;
                            fsc.prepare_board(s);
                            bool first_done = false;
                            for (int i = 0; i < n_act; ++i) {
                                int pid = act_ids[i];
                                if (!s.alive[pid]) {
                                    leaf.legal[i] = 0;
                                    leaf.init_v[i] = terminal_rank_score(s, pid);
                                    for (int d = 0; d < 4; ++d) leaf.prior[i][d] = 0.0f;
                                    continue;
                                }
                                bool can_swap_2p = (s.N == 2 && first_done);
                                fsc.extract_from_prepared(s, pid, feat_buf[q_cnt], can_swap_2p);
                                first_done = true;
                                leaf.legal[i] = feat_buf[q_cnt].legal_mask;
                                pp.q_idx[i] = q_cnt++;
                            }
                        }
                        break;
                    }
                    cur = nxt;
                }

                if (dup_in_flight) {
                    // Undo virtual loss for skipped duplicate traversal
                    for (int p = 0; p < pp.plen; ++p) {
                        Node& nd = pool[pp.nodes[p]];
                        nd.vl_tot -= 1;
                        for (int i = 0; i < n_act; ++i) nd.vl_a[i][pp.acts[p][i]] -= 1;
                    }
                    if (b_cnt > 0) break; // flush what we have!
                    continue;
                }
                ++b_cnt;
                if (q_cnt + n_act > SHM_MAX_BATCH) break;
            }

            if (b_cnt == 0) break;

            // Single RTX 5080 BF16 CUDA-Graph call for the ENTIRE batch!
            if (q_cnt > 0) {
                if (!gpu.infer_batch(feat_buf, eval_buf, q_cnt)) break;
            }

            // Unpack GPU evaluations, finish expanding new leaves, unwind virtual losses, backpropagate!
            for (int b = 0; b < b_cnt; ++b) {
                PendingPath& pp = batch[b];
                if (pp.is_new && !pp.is_term) {
                    Node& leaf = pool[pp.leaf_nid];
                    leaf.expanded = true;
                    leaf.visits = 1;
                    for (int i = 0; i < n_act; ++i) {
                        if (pp.q_idx[i] >= 0) {
                            const EvalOut& ev = eval_buf[pp.q_idx[i]];
                            leaf.init_v[i] = ev.value;
                            for (int d = 0; d < 4; ++d) leaf.prior[i][d] = ev.policy[d];
                        }
                    }
                    if (pp.leaf_s.N == 2 && n_act == 2 && pp.leaf_s.alive[act_ids[0]] && pp.leaf_s.alive[act_ids[1]]) {
                        float v0 = 0.5f * (leaf.init_v[0] + (1.0f - leaf.init_v[1]));
                        leaf.init_v[0] = v0;
                        leaf.init_v[1] = 1.0f - v0;
                    }
                    for (int i = 0; i < n_act; ++i) pp.leaf_v[i] = leaf.init_v[i];
                }
                for (int p = pp.plen - 1; p >= 0; --p) {
                    Node& nd = pool[pp.nodes[p]];
                    nd.vl_tot -= 1;
                    nd.visits += 1;
                    for (int i = 0; i < n_act; ++i) {
                        int a = pp.acts[p][i];
                        nd.vl_a[i][a] -= 1;
                        nd.N_a[i][a] += 1;
                        nd.W_a[i][a] += pp.leaf_v[i];
                    }
                }
                ++sims;
            }
        }

        // ---- Final move selection (LCB + exact 4x4 root matrix refutation safety for n_act == 2) ----
        const Node& r = pool[root];
        SearchResult res;
        res.sims = sims;
        res.wall_ms = wall_elapsed();
        int total_n = 0, max_n = 0;
        float root_w = 0.0f;
        for (int d = 0; d < 4; ++d) {
            if (!(my_lm & (1u << d))) { res.root_policy[d] = 0.0f; continue; }
            int na = r.N_a[0][d];
            total_n += na;
            if (na > max_n) max_n = na;
            root_w += r.W_a[0][d];
        }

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
            if (sc > best_score) { best_score = sc; best_d = d; }
        }

        if (total_n > 0) {
            float q_best = -1.0f;
            for (int d = 0; d < 4; ++d) {
                if ((my_lm & (1u << d)) && r.N_a[0][d] >= std::max(2, max_n / 4)) {
                    float q = r.W_a[0][d] / float(r.N_a[0][d]);
                    if (q > q_best) q_best = q;
                }
            }
            if (q_best < 0.0f && best_d >= 0 && r.N_a[0][best_d] > 0)
                q_best = r.W_a[0][best_d] / float(r.N_a[0][best_d]);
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
            float bp = -1.0f;
            for (int d = 0; d < 4; ++d)
                if ((my_lm & (1u << d)) && r.prior[0][d] > bp) { bp = r.prior[0][d]; best_d = d; }
        }
        res.best_dir = (best_d >= 0) ? best_d : root_s.last_dir[me];
        return res;
    }
};

} // namespace tronn_gpu

namespace {

static tronn_gpu::GpuClient g_gpu;
static bool g_ready = false;
static tronn_gpu::BatchedSMMCTS g_mcts(32768);
static tronn_gpu::IsolatedSolver g_iso;
static tronn_gpu::FeatScratch g_fsc;

static void ensure_init() {
    if (!g_ready) {
        g_gpu.connect("Local\\TronZeroGPU_v1");
        g_mcts.c_puct = 1.4000f;
        g_mcts.fpu_red = 0.1200f;
        g_ready = true;
    }
}

} // namespace

int decide(const tron::State& s) {
    const auto t_start = std::chrono::steady_clock::now();
    ensure_init();

    int legs[4], nl = 0;
    for (int d = 0; d < 4; ++d)
        if (tron::can_move(s, s.me, d)) legs[nl++] = d;
    if (nl == 0) return s.last_dir[s.me];
    if (nl == 1) {
        if (g_iso.saved_me == s.me && g_iso.saved_turn == s.turn - 1 && g_iso.saved_path.size() > 1) {
            const int root = (s.y[s.me] + 1) * tronn_gpu::IsolatedSolver::STR + (s.x[s.me] + 1);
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

    const double cpu_margin = (s.turn == 0) ? 250.0 : 5.5;
    const double wall_limit = (s.turn == 0) ? 1750.0 : 43.0;

    // 1. Isolated longest-path solver (Exact DFS <= 24 + Persistent Posa rotations)
    if (g_iso.is_isolated(s, s.me)) {
        return g_iso.solve_isolated(s, s.me, cpu_margin, 200000);
    }

    // 2. Universal certified winning partition check (ALL N: 1v1, 4p, 12p!)
    {
        int sec = g_iso.check_secure_partition(s, s.me, cpu_margin);
        if (sec >= 0) return sec;
    }

    g_iso.reset_memory();
    
    tronn_gpu::FeaturesXL feat;
    tronn_gpu::EvalOut ev;
    g_fsc.extract(s, s.me, feat);
    if (!g_gpu.infer_batch(&feat, &ev, 1)) return legs[0];
    int best_d = legs[0];
    float best_p = -1.0f;
    for (int i = 0; i < nl; ++i) {
        int d = legs[i];
        if (ev.policy[d] > best_p) { best_p = ev.policy[d]; best_d = d; }
    }
    return best_d;
}

// selfplay.cpp — 16-Thread C++ AlphaZero Self-Play & Head-to-Head Evaluator for TronNet
//
// Commands:
//   selfplay.exe generate <cur_w.bin> <opp_w.bin|self> <out.bin> <N> <seed0> <games> <fast_sims> <full_sims> <full_prob_pct> <threads>
//   selfplay.exe eval     <wA.bin> <wB.bin> <N> <seed0> <games> <simsA> <simsB> <threads>
//
// Notes:
//   - Uses KataGo Playout Cap Randomization during self-play:
//       With probability full_prob_pct%, runs full_sims (with Dirichlet noise) and records policy+value sample.
//       Otherwise runs fast_sims (no noise) and records value-only (has_choice=0 so policy loss ignores fast plies!).
//   - Value target blends 80% exact game rank score z + 20% MCTS root Q (reduces multiplayer variance).
//   - If opp_w != "self", half the seats (or random enemy seats) play opp_w (opponent pool / league anti-forgetting).

#include "nn_engine_v3.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

static inline uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t e = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) {
        if (e < -10) return uint16_t(s);
        m = (m | 0x800000u) >> (1 - e);
        return uint16_t(s | ((m + 0x1000u) >> 13));
    } else if (e >= 31) {
        return uint16_t(s | 0x7C00u);
    }
    return uint16_t(s | (uint32_t(e) << 10) | ((m + 0x1000u) >> 13));
}

#pragma pack(push, 1)
struct SampleRec {
    uint8_t spatial[tronn::TOTAL_SPATIAL]; // 2366 bytes
    uint16_t global[tronn::G_DIM];         // 64 bytes
    uint16_t move[tronn::TOTAL_MOVE];      // 80 bytes
    float policy[4];                       // 16 bytes
    float value;                           // 4 bytes
    uint8_t legal_mask;                    // 1 byte
    uint8_t mode_n;                        // 1 byte
    uint8_t has_choice;                    // 1 byte (1 = train policy on this sample!)
    uint8_t pad;                           // 1 byte
};
#pragma pack(pop)
static_assert(sizeof(SampleRec) == 2534, "SampleRec size mismatch");

struct PendingSample {
    SampleRec rec;
    int player;
    float root_q;
};

static inline float next_u01(uint64_t& rng) {
    uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return float((z ^ (z >> 31)) >> 40) * (1.0f / 16777216.0f);
}

static inline int sample_policy(const float pol[4], uint8_t legal_mask, float temp, uint64_t& rng) {
    if (legal_mask == 0) return -1;
    if ((legal_mask & (legal_mask - 1)) == 0) return std::countr_zero(legal_mask);
    if (temp <= 0.05f) {
        int best = -1;
        float bp = -1.0f;
        for (int d = 0; d < 4; ++d) {
            if ((legal_mask & (1u << d)) && pol[d] > bp) { bp = pol[d]; best = d; }
        }
        return best;
    }
    float w[4] = {}, sum = 0.0f;
    float inv_t = 1.0f / temp;
    for (int d = 0; d < 4; ++d) {
        if (legal_mask & (1u << d)) {
            w[d] = std::pow(std::max(1e-6f, pol[d]), inv_t);
            sum += w[d];
        }
    }
    float r = next_u01(rng) * sum;
    float acc = 0.0f;
    int last_d = 0;
    for (int d = 0; d < 4; ++d) {
        if (legal_mask & (1u << d)) {
            last_d = d;
            acc += w[d];
            if (r <= acc) return d;
        }
    }
    return last_d;
}

static inline float rank_score(const tron::State& s, int k) {
    auto key = [&](int j) { return s.alive[j] ? 1000000 : s.death_turn[j]; };
    int myk = key(k), below = 0, eq = 0;
    for (int j = 0; j < s.N; ++j) {
        if (j == k) continue;
        int kj = key(j);
        if (myk > kj) ++below;
        else if (myk == kj) ++eq;
    }
    return (float(below) + 0.5f * float(eq)) / float(std::max(1, s.N - 1));
}

static inline void pack_rec(const tronn::Features& f, int mode_n, const float pol[4], bool train_pol, SampleRec& r) {
    for (int i = 0; i < tronn::TOTAL_SPATIAL; ++i) {
        int v = int(std::lround(f.spatial[i] * 255.0f));
        r.spatial[i] = uint8_t(std::clamp(v, 0, 255));
    }
    for (int i = 0; i < tronn::G_DIM; ++i) r.global[i] = fp32_to_fp16(f.global[i]);
    for (int i = 0; i < tronn::TOTAL_MOVE; ++i) r.move[i] = fp32_to_fp16(f.move[i]);
    for (int d = 0; d < 4; ++d) r.policy[d] = pol[d];
    r.value = 0.5f;
    r.legal_mask = f.legal_mask;
    r.mode_n = uint8_t(mode_n);
    r.has_choice = (train_pol && __builtin_popcount(f.legal_mask) >= 2) ? 1 : 0;
    r.pad = 0;
}

int cmd_generate(int argc, char** argv) {
    if (argc < 12) {
        std::fprintf(stderr, "Usage: %s generate <cur_w> <opp_w|self> <out.bin> <N> <seed0> <games> <fast_sims> <full_sims> <full_prob_pct> <threads>\n", argv[0]);
        return 1;
    }
    tronn::TronWeights w_cur, w_opp;
    if (!w_cur.load_file(argv[2])) { std::fprintf(stderr, "Failed to load %s\n", argv[2]); return 2; }
    bool has_opp = (std::strcmp(argv[3], "self") != 0);
    if (has_opp && !w_opp.load_file(argv[3])) { std::fprintf(stderr, "Failed to load %s\n", argv[3]); return 2; }

    const char* out_path = argv[4];
    const int N = std::atoi(argv[5]);
    const uint64_t seed0 = std::strtoull(argv[6], nullptr, 10);
    const int num_games = std::atoi(argv[7]);
    const int fast_sims = std::atoi(argv[8]);
    const int full_sims = std::atoi(argv[9]);
    const int full_prob = std::atoi(argv[10]);
    const int threads = std::max(1, std::atoi(argv[11]));

    std::FILE* fout = std::fopen(out_path, "wb");
    if (!fout) { std::fprintf(stderr, "Failed to open %s\n", out_path); return 3; }

    std::atomic<int> next_g{0};
    std::atomic<uint64_t> total_samples{0};
    std::atomic<uint64_t> total_pol_samples{0};
    std::atomic<uint64_t> total_turns{0};
    std::mutex io_mtx;

    auto t0 = std::chrono::steady_clock::now();

    auto worker = [&](int tid) {
        tronn::SMMCTS mcts(8192);
        tronn::IsolatedSolver iso[tron::MAXN];
        tronn::FeatScratch fsc;
        tronn::Features feat;
        std::vector<PendingSample> buf;
        buf.reserve(2048);

        while (true) {
            int g = next_g.fetch_add(1);
            if (g >= num_games) break;
            uint64_t seed = seed0 + uint64_t(g);
            uint64_t rng = tron::gen::mix(seed, 0xA1FA2026ULL ^ uint64_t(tid * 1337));

            tron::State s = tron::new_game(N, seed, 0);
            if (s.N != N) continue;
            for (int k = 0; k < N; ++k) iso[k].reset_memory();

            // Decide which seats use cur vs opp (if opp pool is active)
            bool seat_is_cur[tron::MAXN];
            for (int k = 0; k < N; ++k) seat_is_cur[k] = true;
            if (has_opp) {
                for (int k = 0; k < N; ++k) seat_is_cur[k] = ((k + g) % 2 == 0);
            }

            // 15% of games start with 1-3 random legal opening moves to eliminate off-policy blind spots vs weaker/quirky opponents!
            int perturb_turns = (next_u01(rng) < 0.15f) ? (1 + int(next_u01(rng) * 3.0f)) : 0;

            buf.clear();
            while (!s.over) {
                int moves[tron::MAXN];
                int alive_now = tron::alive_count(s);

                if (s.turn < perturb_turns) {
                    for (int k = 0; k < N; ++k) {
                        if (!s.alive[k]) { moves[k] = s.last_dir[k]; continue; }
                        int legs[4], nl = 0;
                        for (int d = 0; d < 4; ++d) if (tron::can_move(s, k, d)) legs[nl++] = d;
                        moves[k] = (nl > 0) ? legs[int(next_u01(rng) * float(nl)) % nl] : s.last_dir[k];
                    }
                    tron::step(s, moves);
                    continue;
                }

                for (int k = 0; k < N; ++k) {
                    if (!s.alive[k]) {
                        moves[k] = s.last_dir[k];
                        continue;
                    }
                    const tronn::TronWeights& wk = seat_is_cur[k] ? w_cur : w_opp;
                    bool is_full = (int(next_u01(rng) * 100.0f) < full_prob);
                    int sims = is_full ? full_sims : fast_sims;
                    bool use_noise = (is_full && s.turn < 25);

                    if (iso[k].is_isolated(s, k)) {
                        moves[k] = iso[k].solve_isolated(s, k, -1.0, 3000);
                        continue;
                    }
                    // Run SM-MCTS (with mild Dirichlet noise only on early full plies!)
                    auto sr = mcts.search(s, k, wk, sims, -1.0, use_noise, &rng);

                    // Clean temperature schedule: explore openings, then play sharp MCTS!
                    float temp = 0.0f;
                    if (N == 2) {
                        temp = (s.turn < 6) ? 0.70f : (s.turn < 11) ? 0.25f : 0.0f;
                    } else if (N <= 4) {
                        temp = (s.turn < 5) ? 0.70f : (s.turn < 10) ? 0.25f : 0.0f;
                    } else {
                        temp = (s.turn < 4) ? 0.70f : (s.turn < 8) ? 0.25f : 0.0f;
                    }

                    uint8_t lm = 0;
                    for (int d = 0; d < 4; ++d)
                        if (tron::can_move(s, k, d)) lm |= uint8_t(1u << d);
                    int act = (temp <= 0.05f) ? sr.best_dir : sample_policy(sr.root_policy, lm, temp, rng);
                    if (act < 0) act = s.last_dir[k];
                    moves[k] = act;

                    // Record training data from cur's turns (and from all players when pure self-play)
                    bool record_player = seat_is_cur[k];
                    if (N == 12 && alive_now > 6 && !is_full && ((s.turn + k) & 1)) record_player = false;
                    if (record_player && (is_full || (next_u01(rng) < 0.35f))) {
                        fsc.extract(s, k, feat);
                        PendingSample ps;
                        pack_rec(feat, N, sr.root_policy, is_full, ps.rec);
                        ps.player = k;
                        ps.root_q = sr.root_q;
                        buf.push_back(ps);
                    }
                }
                tron::step(s, moves);
            }

            float scores[tron::MAXN];
            for (int k = 0; k < N; ++k) scores[k] = rank_score(s, k);
            // Blend true outcome z with MCTS root Q (85/15 in 1v1, 75/25 in multiplayer)
            const float z_w = (N == 2) ? 0.85f : 0.75f;
            uint64_t pol_cnt = 0;
            for (auto& ps : buf) {
                ps.rec.value = z_w * scores[ps.player] + (1.0f - z_w) * ps.root_q;
                pol_cnt += ps.rec.has_choice;
            }
            {
                std::lock_guard<std::mutex> lk(io_mtx);
                if (!buf.empty()) {
                    for (const auto& ps : buf) std::fwrite(&ps.rec, sizeof(SampleRec), 1, fout);
                }
            }
            total_samples.fetch_add(buf.size());
            total_pol_samples.fetch_add(pol_cnt);
            total_turns.fetch_add(s.turn);
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();
    std::fclose(fout);

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("SELFPLAY N=%d games=%d time=%.1fs avg_turns=%.1f samples=%llu (pol=%llu)\n",
                N, num_games, dt, double(total_turns.load()) / std::max(1, num_games),
                (unsigned long long)total_samples.load(), (unsigned long long)total_pol_samples.load());
    return 0;
}

int cmd_eval(int argc, char** argv) {
    if (argc < 10) {
        std::fprintf(stderr, "Usage: %s eval <wA.bin> <wB.bin> <N> <seed0> <games> <simsA> <simsB> <threads>\n", argv[0]);
        return 1;
    }
    tronn::TronWeights wA, wB;
    if (!wA.load_file(argv[2])) { std::fprintf(stderr, "Failed to load %s\n", argv[2]); return 2; }
    if (!wB.load_file(argv[3])) { std::fprintf(stderr, "Failed to load %s\n", argv[3]); return 2; }
    const int N = std::atoi(argv[4]);
    const uint64_t seed0 = std::strtoull(argv[5], nullptr, 10);
    const int num_games = std::atoi(argv[6]);
    const int simsA = std::atoi(argv[7]); // 0 = pure policy argmax (no search!)
    const int simsB = std::atoi(argv[8]);
    const int threads = std::max(1, std::atoi(argv[9]));

    std::atomic<int> next_g{0};
    std::atomic<int> winsA{0}, draws{0}, lossesA{0};
    std::mutex stat_mtx;
    double sum_scoreA = 0.0, sum_scoreB = 0.0;
    int games_done = 0;

    auto t0 = std::chrono::steady_clock::now();

    auto worker = [&]() {
        tronn::SMMCTS mcts(8192);
        tronn::IsolatedSolver iso[tron::MAXN];
        tronn::FeatScratch fsc;
        tronn::NetScratch nsc;
        tronn::Features feat;
        tronn::EvalOut ev;

        while (true) {
            int g = next_g.fetch_add(1);
            if (g >= num_games) break;
            // Paired seeds: in 1v1, swap seats on same map! In 4p/12p, rotate seat A.
            uint64_t seed = (N == 2) ? (seed0 + uint64_t(g / 2)) : (seed0 + uint64_t(g / N));
            int seatA = g % N;
            tron::State s = tron::new_game(N, seed, 0);
            if (s.N != N) continue;
            for (int k = 0; k < N; ++k) iso[k].reset_memory();

            while (!s.over) {
                int moves[tron::MAXN];
                for (int k = 0; k < N; ++k) {
                    if (!s.alive[k]) { moves[k] = s.last_dir[k]; continue; }
                    bool isA = (k == seatA);
                    const tronn::TronWeights& wk = isA ? wA : wB;
                    int sims = isA ? simsA : simsB;
                    if (sims <= 0) {
                        fsc.extract(s, k, feat);
                        tronn::forward(wk, feat, nsc, ev);
                        int bd = s.last_dir[k];
                        float bp = -1.0f;
                        for (int d = 0; d < 4; ++d) {
                            if ((feat.legal_mask & (1u << d)) && ev.policy[d] > bp) { bp = ev.policy[d]; bd = d; }
                        }
                        moves[k] = bd;
                    } else {
                        if (iso[k].is_isolated(s, k)) {
                            moves[k] = iso[k].solve_isolated(s, k, -1.0, 6000);
                        } else {
                            auto sr = mcts.search(s, k, wk, sims, -1.0, false, nullptr);
                            moves[k] = sr.best_dir;
                        }
                    }
                }
                tron::step(s, moves);
            }

            float scA = rank_score(s, seatA);
            float scB_avg = 0.0f;
            for (int k = 0; k < N; ++k) if (k != seatA) scB_avg += rank_score(s, k);
            scB_avg /= float(N - 1);

            if (N == 2) {
                if (scA > 0.75f) winsA.fetch_add(1);
                else if (scA < 0.25f) lossesA.fetch_add(1);
                else draws.fetch_add(1);
            }
            {
                std::lock_guard<std::mutex> lk(stat_mtx);
                sum_scoreA += scA;
                sum_scoreB += scB_avg;
                ++games_done;
            }
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double meanA = sum_scoreA / std::max(1, games_done);
    double meanB = sum_scoreB / std::max(1, games_done);
    if (N == 2) {
        std::printf("EVAL N=2 (%d games, %.1fs): A(sims=%d) vs B(sims=%d) -> W=%d D=%d L=%d | scoreA=%.3f (Elo diff approx %+.0f)\n",
                    games_done, dt, simsA, simsB, winsA.load(), draws.load(), lossesA.load(),
                    meanA, (meanA > 0.01 && meanA < 0.99) ? -400.0 * std::log10(1.0 / meanA - 1.0) : (meanA >= 0.99 ? 800.0 : -800.0));
    } else {
        std::printf("EVAL N=%d (%d games, %.1fs): A(sims=%d) vs %dxB(sims=%d) -> scoreA=%.3f vs B_avg=%.3f (diff %+.3f)\n",
                    N, games_done, dt, simsA, N - 1, simsB, meanA, meanB, meanA - meanB);
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <generate|eval> ...\n", argv[0]);
        return 1;
    }
    if (std::strcmp(argv[1], "generate") == 0) return cmd_generate(argc, argv);
    if (std::strcmp(argv[1], "eval") == 0) return cmd_eval(argc, argv);
    std::fprintf(stderr, "Unknown subcommand: %s\n", argv[1]);
    return 1;
}

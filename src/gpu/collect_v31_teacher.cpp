// collect_v31_teacher.cpp — Generate high-quality SampleXL (21x21x22 dual-scale full-board) distillation data
// directly from our +530.7 TronZero-v3.1 (swa_9_14) AVX-512 teacher across 2p, 4p, and 12p!
//
// Usage:
//   collect_v31_teacher.exe <v31_weights.bin> <out.bin> <N> <seed_start> <num_games> <fast_sims> <full_sims> <full_prob_pct> <threads>

#include "tron.hpp"
#include "nn_engine_v3.hpp"
#include "nn_engine_gpu.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

#pragma pack(push, 1)
struct SampleXL {
    uint8_t spatial[tronn_gpu::SP_SIZE]; // 9,702 B
    uint8_t legal_mask;                  //     1 B
    uint8_t has_choice;                  //     1 B
    float global_f[tronn_gpu::G_DIM];    //   128 B
    float move_f[4][tronn_gpu::M_DIM];   //   160 B
    float policy[4];                     //    16 B
    float value;                         //     4 B
    uint8_t mode_n;                      //     1 B
    uint8_t pad[19];                     //    19 B -> 10,032 B total
};
#pragma pack(pop)
static_assert(sizeof(SampleXL) == 10032, "SampleXL size mismatch!");

struct Rng64 {
    uint64_t s;
    explicit Rng64(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    int randint(int n) { return int(next() % uint64_t(n)); }
    float uniform() { return float(next() >> 40) * (1.0f / 16777216.0f); }
};

int main(int argc, char** argv) {
    if (argc < 10) {
        std::fprintf(stderr, "Usage: %s <v31_w.bin> <out.bin> <N> <seed0> <games> <fast_sims> <full_sims> <full_pct> <threads>\n", argv[0]);
        return 1;
    }
    tronn::TronWeights w;
    if (!w.load_file(argv[1])) {
        std::fprintf(stderr, "Failed to load teacher weights: %s\n", argv[1]);
        return 1;
    }
    std::string out_path = argv[2];
    int N = std::atoi(argv[3]);
    int seed0 = std::atoi(argv[4]);
    int num_games = std::atoi(argv[5]);
    int fast_sims = std::atoi(argv[6]);
    int full_sims = std::atoi(argv[7]);
    int full_pct = std::atoi(argv[8]);
    int n_threads = std::max(1, std::atoi(argv[9]));

    auto t0 = std::chrono::steady_clock::now();
    std::atomic<int> next_g{0};
    std::atomic<size_t> total_samples{0};
    std::mutex io_mtx;
    std::ofstream fout(out_path, std::ios::binary);
    if (!fout) { std::fprintf(stderr, "Cannot open output %s\n", out_path.c_str()); return 1; }

    auto worker = [&](int tid) {
        tronn::SMMCTS mcts(8192);
        tronn::IsolatedSolver iso[tron::MAXN];
        tronn_gpu::FeatScratch fsc_xl;
        tronn_gpu::FeaturesXL feat_xl;
        std::vector<SampleXL> local_buf;
        local_buf.reserve(4096);

        while (true) {
            int gi = next_g.fetch_add(1);
            if (gi >= num_games) break;
            int seed = seed0 + gi;
            Rng64 rng(uint64_t(seed) * 0xD1B54A32D192ED03ULL + uint64_t(N) * 997ULL + 17ULL);
            tron::State s = tron::new_game(N, uint64_t(seed), 0);
            if (s.N != N) continue;
            for (int k = 0; k < N; ++k) iso[k].reset_memory();

            // 20% games do 1-3 random safe opening moves for wider state coverage
            int rand_open = (rng.randint(100) < 20) ? (1 + rng.randint(3)) : 0;

            struct PendingRec { SampleXL smp; int player; };
            std::vector<PendingRec> recs;
            recs.reserve(size_t(N) * 45);

            int max_t = (N == 2 ? 320 : (N == 4 ? 420 : 520));
            while (!s.over && s.turn < max_t) {
                int moves[tron::MAXN];
                bool record_turn = (s.turn >= rand_open) && (rng.randint(100) < full_pct);

                // Prepare XL board caches ONCE per turn if recording!
                if (record_turn) fsc_xl.prepare_board(s);

                for (int k = 0; k < N; ++k) {
                    if (!s.alive[k]) { moves[k] = s.last_dir[k]; continue; }
                    int legs[4], nl = 0;
                    for (int d = 0; d < 4; ++d) if (tron::can_move(s, k, d)) legs[nl++] = d;
                    if (nl == 0) { moves[k] = s.last_dir[k]; continue; }
                    if (nl == 1) { moves[k] = legs[0]; continue; }

                    if (s.turn < rand_open) {
                        moves[k] = legs[rng.randint(nl)];
                        continue;
                    }
                    if (iso[k].is_isolated(s, k)) {
                        moves[k] = iso[k].solve_isolated(s, k, -1.0, 2000);
                        continue;
                    }
                    int sims = record_turn ? full_sims : fast_sims;
                    uint64_t rseed = rng.next();
                    auto sr = mcts.search(s, k, w, sims, -1.0, true, &rseed, false);

                    if (record_turn) {
                        fsc_xl.extract_from_prepared(s, k, feat_xl, false);
                        SampleXL smp;
                        std::memset(&smp, 0, sizeof(smp));
                        std::memcpy(smp.spatial, feat_xl.spatial, tronn_gpu::SP_SIZE);
                        smp.legal_mask = feat_xl.legal_mask;
                        smp.has_choice = 1;
                        std::memcpy(smp.global_f, feat_xl.global_f, sizeof(smp.global_f));
                        std::memcpy(smp.move_f, feat_xl.move_f, sizeof(smp.move_f));
                        for (int d = 0; d < 4; ++d) smp.policy[d] = sr.root_policy[d];
                        smp.mode_n = uint8_t(N);
                        recs.push_back({smp, k});
                    }

                    // Mild temperature in early turns for diversity, argmax later
                    if (s.turn < 10) {
                        float u = rng.uniform(), acc = 0.0f;
                        int pick = sr.best_dir;
                        for (int d = 0; d < 4; ++d) {
                            acc += sr.root_policy[d];
                            if (u <= acc && tron::can_move(s, k, d)) { pick = d; break; }
                        }
                        moves[k] = pick;
                    } else {
                        moves[k] = sr.best_dir;
                    }
                }
                tron::step(s, moves);
            }

            // Fill exact terminal rank scores (0..1)
            float rank_sc[tron::MAXN];
            for (int k = 0; k < N; ++k) rank_sc[k] = tronn::SMMCTS::terminal_rank_score(s, k);
            for (auto& rec : recs) {
                rec.smp.value = rank_sc[rec.player];
                local_buf.push_back(rec.smp);
            }
            if (local_buf.size() >= 2048) {
                std::lock_guard<std::mutex> lk(io_mtx);
                fout.write(reinterpret_cast<const char*>(local_buf.data()), std::streamsize(local_buf.size() * sizeof(SampleXL)));
                total_samples.fetch_add(local_buf.size());
                local_buf.clear();
            }
        }
        if (!local_buf.empty()) {
            std::lock_guard<std::mutex> lk(io_mtx);
            fout.write(reinterpret_cast<const char*>(local_buf.data()), std::streamsize(local_buf.size() * sizeof(SampleXL)));
            total_samples.fetch_add(local_buf.size());
            local_buf.clear();
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
    fout.close();

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("Teacher N=%d: %d games -> %zu SampleXL (%.1f s, %.1f MB)\n",
                N, num_games, total_samples.load(), dt, double(total_samples.load() * sizeof(SampleXL)) / (1024.0 * 1024.0));
    return 0;
}

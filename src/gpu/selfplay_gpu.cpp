// selfplay_gpu.cpp — Multi-Threaded C++ GPU-Batched AlphaZero Self-Play & Eval Engine (RTX 5080 Shared Memory).
//
// Commands:
//   generate <shm_A> <out.bin> <N> <seed0> <games> <fast_sims> <full_sims> <full_pct> <batch_leaves> <threads>
//   eval_vs_v31 <shm_A> <v31_weights.bin> <N> <seed0> <games> <gpu_sims> <v31_sims> <batch_leaves> <threads>

#include "tron.hpp"
#include "nn_engine_v3.hpp"
#include "nn_engine_gpu.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#pragma pack(push, 1)
struct SampleXL {
    uint8_t spatial[tronn_gpu::SP_SIZE];
    uint8_t legal_mask;
    uint8_t has_choice;
    float global_f[tronn_gpu::G_DIM];
    float move_f[4][tronn_gpu::M_DIM];
    float policy[4];
    float value;
    uint8_t mode_n;
    uint8_t pad[19];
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

static int cmd_generate(int argc, char** argv) {
    if (argc < 12) {
        std::fprintf(stderr, "Usage: selfplay_gpu generate <shm> <out.bin> <N> <seed0> <games> <fast_sims> <full_sims> <full_pct> <batch_leaves> <threads>\n");
        return 1;
    }
    std::string shm_name = argv[2];
    std::string out_path = argv[3];
    int N = std::atoi(argv[4]);
    int seed0 = std::atoi(argv[5]);
    int num_games = std::atoi(argv[6]);
    int fast_sims = std::atoi(argv[7]);
    int full_sims = std::atoi(argv[8]);
    int full_pct = std::atoi(argv[9]);
    int batch_leaves = std::atoi(argv[10]);
    int n_threads = std::clamp(std::atoi(argv[11]), 1, int(tronn_gpu::SHM_N_SLOTS) - 2);

    auto t0 = std::chrono::steady_clock::now();
    std::atomic<int> next_g{0};
    std::atomic<size_t> total_samples{0};
    std::mutex io_mtx;
    std::ofstream fout(out_path, std::ios::binary);
    if (!fout) { std::fprintf(stderr, "Cannot open output %s\n", out_path.c_str()); return 1; }

    auto worker = [&](int tid) {
        tronn_gpu::GpuClient gpu;
        if (!gpu.connect(shm_name)) {
            std::fprintf(stderr, "[tid %d] Failed to connect GPU shm '%s'\n", tid, shm_name.c_str());
            return;
        }
        tronn_gpu::BatchedSMMCTS mcts(8192);
        tronn_gpu::IsolatedSolver iso[tron::MAXN];
        tronn_gpu::FeatScratch fsc_xl;
        tronn_gpu::FeaturesXL feat_xl;
        std::vector<SampleXL> local_buf;
        local_buf.reserve(2048);

        while (true) {
            int gi = next_g.fetch_add(1);
            if (gi >= num_games) break;
            int seed = seed0 + gi;
            Rng64 rng(uint64_t(seed) * 0xD1B54A32D192ED03ULL + uint64_t(N) * 997ULL + 73ULL);
            tron::State s = tron::new_game(N, uint64_t(seed), 0);
            if (s.N != N) continue;
            for (int k = 0; k < N; ++k) iso[k].reset_memory();

            int rand_open = (rng.randint(100) < 20) ? (1 + rng.randint(3)) : 0;

            struct PendingRec { SampleXL smp; int player; };
            std::vector<PendingRec> recs;
            recs.reserve(size_t(N) * 45);

            int max_t = (N == 2 ? 320 : (N == 4 ? 420 : 520));
            while (!s.over && s.turn < max_t) {
                int moves[tron::MAXN];
                bool record_turn = (s.turn >= rand_open) && (rng.randint(100) < full_pct);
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
                    int bl = record_turn ? batch_leaves : std::min(batch_leaves, 8);
                    uint64_t rseed = rng.next();
                    auto sr = mcts.search(s, k, gpu, sims, bl, -1.0, -1.0,
                                          std::chrono::steady_clock::now(), true, &rseed, false);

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

            float rank_sc[tron::MAXN];
            for (int k = 0; k < N; ++k) rank_sc[k] = tronn_gpu::BatchedSMMCTS::terminal_rank_score(s, k);
            for (auto& rec : recs) {
                rec.smp.value = rank_sc[rec.player];
                local_buf.push_back(rec.smp);
            }
            if (local_buf.size() >= 1024) {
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
        gpu.disconnect();
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
    fout.close();

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("GPU-SelfPlay N=%d: %d games -> %zu SampleXL (%.1f s)\n", N, num_games, total_samples.load(), dt);
    return 0;
}

static int cmd_eval_vs_v31(int argc, char** argv) {
    if (argc < 11) {
        std::fprintf(stderr, "Usage: selfplay_gpu eval_vs_v31 <shm> <v31_w.bin> <N> <seed0> <games> <gpu_sims> <v31_sims> <batch_leaves> <threads>\n");
        return 1;
    }
    std::string shm_name = argv[2];
    tronn::TronWeights w_v31;
    if (!w_v31.load_file(argv[3])) { std::fprintf(stderr, "Failed to load v31 weights %s\n", argv[3]); return 1; }
    int N = std::atoi(argv[4]);
    int seed0 = std::atoi(argv[5]);
    int num_games = std::atoi(argv[6]);
    int gpu_sims = std::atoi(argv[7]);
    int v31_sims = std::atoi(argv[8]);
    int batch_leaves = std::atoi(argv[9]);
    int n_threads = std::clamp(std::atoi(argv[10]), 1, int(tronn_gpu::SHM_N_SLOTS) - 2);

    auto t0 = std::chrono::steady_clock::now();
    std::atomic<int> next_g{0};
    std::mutex acc_mtx;
    double sum_a = 0.0, sum_b = 0.0;
    int w_cnt = 0, d_cnt = 0, l_cnt = 0;

    auto worker = [&](int tid) {
        tronn_gpu::GpuClient gpu;
        if (!gpu.connect(shm_name)) return;
        tronn_gpu::BatchedSMMCTS mcts_gpu(16384);
        tronn::SMMCTS mcts_v31(16384);
        tronn_gpu::IsolatedSolver iso_g[tron::MAXN];
        tronn::IsolatedSolver iso_v[tron::MAXN];
        tronn_gpu::FeatScratch fsc_g;
        tronn_gpu::FeaturesXL feat_g;
        tronn_gpu::EvalOut ev_g;
        tronn::FeatScratch fsc_v;
        tronn::NetScratch nsc_v;
        tronn::Features feat_v;
        tronn::EvalOut ev_v;

        double la = 0.0, lb = 0.0;
        int lw = 0, ld = 0, ll = 0;

        while (true) {
            int gi = next_g.fetch_add(1);
            if (gi >= num_games) break;
            int seed = seed0 + (gi / 2);
            int parity = gi & 1;
            tron::State s = tron::new_game(N, uint64_t(seed), 0);
            if (s.N != N) continue;
            for (int k = 0; k < N; ++k) { iso_g[k].reset_memory(); iso_v[k].reset_memory(); }

            int max_t = (N == 2 ? 350 : (N == 4 ? 450 : 600));
            while (!s.over && s.turn < max_t) {
                int moves[tron::MAXN];
                for (int k = 0; k < N; ++k) {
                    if (!s.alive[k]) { moves[k] = s.last_dir[k]; continue; }
                    int legs[4], nl = 0;
                    for (int d = 0; d < 4; ++d) if (tron::can_move(s, k, d)) legs[nl++] = d;
                    if (nl == 0) { moves[k] = s.last_dir[k]; continue; }
                    if (nl == 1) { moves[k] = legs[0]; continue; }

                    bool is_gpu = ((k % 2) == parity);
                    if (is_gpu) {
                        if (iso_g[k].is_isolated(s, k)) {
                            moves[k] = iso_g[k].solve_isolated(s, k, -1.0, 10000);
                        } else if (gpu_sims == 0) {
                            fsc_g.extract(s, k, feat_g);
                            gpu.infer_batch(&feat_g, &ev_g, 1);
                            int bd = legs[0]; float bp = -1.0f;
                            for (int i = 0; i < nl; ++i) if (ev_g.policy[legs[i]] > bp) { bp = ev_g.policy[legs[i]]; bd = legs[i]; }
                            moves[k] = bd;
                        } else {
                            int sec = iso_g[k].check_secure_partition(s, k, -1.0);
                            if (sec >= 0) moves[k] = sec;
                            else {
                                auto sr = mcts_gpu.search(s, k, gpu, gpu_sims, batch_leaves, -1.0, -1.0,
                                                          std::chrono::steady_clock::now(), false, nullptr, false);
                                moves[k] = sr.best_dir;
                            }
                        }
                    } else {
                        if (iso_v[k].is_isolated(s, k)) {
                            moves[k] = iso_v[k].solve_isolated(s, k, -1.0, 10000);
                        } else if (v31_sims == 0) {
                            fsc_v.extract(s, k, feat_v);
                            tronn::forward(w_v31, feat_v, nsc_v, ev_v);
                            int bd = legs[0]; float bp = -1.0f;
                            for (int i = 0; i < nl; ++i) if (ev_v.policy[legs[i]] > bp) { bp = ev_v.policy[legs[i]]; bd = legs[i]; }
                            moves[k] = bd;
                        } else {
                            int sec = iso_v[k].check_secure_partition(s, k, -1.0);
                            if (sec >= 0) moves[k] = sec;
                            else {
                                auto sr = mcts_v31.search(s, k, w_v31, v31_sims, -1.0, false, nullptr, false);
                                moves[k] = sr.best_dir;
                            }
                        }
                    }
                }
                tron::step(s, moves);
            }

            double sa = 0.0, sb = 0.0;
            int ca = 0, cb = 0;
            for (int k = 0; k < N; ++k) {
                float sc = tronn_gpu::BatchedSMMCTS::terminal_rank_score(s, k);
                if ((k % 2) == parity) { sa += sc; ++ca; }
                else { sb += sc; ++cb; }
            }
            sa /= std::max(1, ca);
            sb /= std::max(1, cb);
            la += sa; lb += sb;
            if (N == 2) {
                if (sa > 0.75) ++lw;
                else if (sa < 0.25) ++ll;
                else ++ld;
            }
        }
        gpu.disconnect();
        std::lock_guard<std::mutex> lk(acc_mtx);
        sum_a += la; sum_b += lb;
        w_cnt += lw; d_cnt += ld; l_cnt += ll;
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double scA = sum_a / std::max(1, num_games);
    double scB = sum_b / std::max(1, num_games);
    double elo = 400.0 * std::log10(std::clamp(scA, 1e-4, 1.0 - 1e-4) / std::clamp(1.0 - scA, 1e-4, 1.0 - 1e-4));
    if (N == 2) {
        std::printf("Eval N=2 (%dg, gpu=%d vs v31=%d): %dW-%dD-%dL scoreA=%.4f (Elo=%+.1f) [%.1fs]\n",
                    num_games, gpu_sims, v31_sims, w_cnt, d_cnt, l_cnt, scA, elo, dt);
    } else {
        std::printf("Eval N=%d (%dg, gpu=%d vs v31=%d): scoreA=%.4f vs scoreB=%.4f (diff=%+.4f) [%.1fs]\n",
                    N, num_games, gpu_sims, v31_sims, scA, scB, scA - scB, dt);
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::string cmd = argv[1];
    if (cmd == "generate") return cmd_generate(argc, argv);
    if (cmd == "eval_vs_v31") return cmd_eval_vs_v31(argc, argv);
    std::fprintf(stderr, "Unknown cmd: %s\n", cmd.c_str());
    return 1;
}

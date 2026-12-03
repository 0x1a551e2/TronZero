// collect_sparring.cpp — Runs exact sparring_hard.cpp in-process to generate compact binary training data.
// Usage: collect_sparring.exe <out_bin> <N> <seed_start> <num_games> <perturb_pct>
// Notice: includes exact ../sparring/sparring_hard.cpp unmodified!

#include "nn_engine.hpp"
#include "sparring_hard.cpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    uint8_t spatial[tronn::TOTAL_SPATIAL]; // 2366 bytes, [0..255] -> [0.0..1.0]
    uint16_t global[tronn::G_DIM];         // 64 bytes fp16
    uint16_t move[tronn::TOTAL_MOVE];      // 80 bytes fp16
    float policy[4];                       // 16 bytes
    float value;                           // 4 bytes
    uint8_t legal_mask;                    // 1 byte
    uint8_t mode_n;                        // 1 byte (2, 4, 12)
    uint8_t has_choice;                    // 1 byte (popcount(legal_mask) >= 2)
    uint8_t pad;                           // 1 byte
};
#pragma pack(pop)
static_assert(sizeof(SampleRec) == 2534, "SampleRec size mismatch");

struct PendingSample {
    SampleRec rec;
    int player;
};

static inline void pack_features(const tronn::Features& f, int mode_n, int action, SampleRec& r) {
    for (int i = 0; i < tronn::TOTAL_SPATIAL; ++i) {
        int v = int(std::lround(f.spatial[i] * 255.0f));
        r.spatial[i] = uint8_t(std::clamp(v, 0, 255));
    }
    for (int i = 0; i < tronn::G_DIM; ++i) r.global[i] = fp32_to_fp16(f.global[i]);
    for (int i = 0; i < tronn::TOTAL_MOVE; ++i) r.move[i] = fp32_to_fp16(f.move[i]);
    for (int d = 0; d < 4; ++d) r.policy[d] = (d == action) ? 1.0f : 0.0f;
    r.value = 0.5f;
    r.legal_mask = f.legal_mask;
    r.mode_n = uint8_t(mode_n);
    r.has_choice = (__builtin_popcount(f.legal_mask) >= 2) ? 1 : 0;
    r.pad = 0;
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

} // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "Usage: %s <out_bin> <N> <seed_start> <num_games> <perturb_pct>\n", argv[0]);
        return 1;
    }
    const char* out_path = argv[1];
    const int N = std::atoi(argv[2]);
    const uint64_t seed_start = std::strtoull(argv[3], nullptr, 10);
    const int num_games = std::atoi(argv[4]);
    const int perturb_pct = std::atoi(argv[5]);

    std::FILE* fout = std::fopen(out_path, "wb");
    if (!fout) {
        std::fprintf(stderr, "Cannot open output: %s\n", out_path);
        return 2;
    }

    tronn::FeatScratch fsc;
    tronn::Features feat;
    std::vector<PendingSample> buf;
    buf.reserve(4096);

    uint64_t total_samples = 0;
    for (int g = 0; g < num_games; ++g) {
        uint64_t seed = seed_start + uint64_t(g);
        tron::State s = tron::new_game(N, seed, 0);
        if (s.N != N) continue;

        // Clear sparring_hard's transposition table between games for clean independence
        std::memset(tt, 0, sizeof tt);
        work = 0;

        tron::gen::Rng rng(tron::gen::mix(seed, 0xCAFEBABEULL));
        int perturb_turns = (rng.below(100) < perturb_pct) ? (1 + rng.below(4)) : 0;

        buf.clear();
        while (!s.over) {
            int moves[tron::MAXN];
            bool do_perturb = (s.turn < perturb_turns);

            for (int k = 0; k < N; ++k) {
                if (!s.alive[k]) {
                    moves[k] = s.last_dir[k];
                    continue;
                }
                if (do_perturb) {
                    int legs[4], nl = 0;
                    for (int d = 0; d < 4; ++d)
                        if (tron::can_move(s, k, d)) legs[nl++] = d;
                    moves[k] = (nl > 0) ? legs[rng.below(nl)] : s.last_dir[k];
                } else {
                    tron::State sk = s;
                    sk.me = k;
                    int act = decide(sk);
                    if (act < 0 || act > 3) act = s.last_dir[k];
                    moves[k] = act;

                    // Record sample for every alive player on non-perturbed turns
                    // (In 12p, subsample 50% of turns when >6 alive to keep dataset balanced & compact)
                    bool keep = true;
                    if (N == 12 && tron::alive_count(s) > 6 && ((s.turn + k) & 1)) keep = false;
                    if (keep) {
                        fsc.extract(s, k, feat);
                        // Only record if action is legal (or no legal moves exist)
                        if (feat.legal_mask == 0 || (feat.legal_mask & (1u << act))) {
                            PendingSample ps;
                            pack_features(feat, N, act, ps.rec);
                            ps.player = k;
                            buf.push_back(ps);
                        }
                    }
                }
            }
            tron::step(s, moves);
        }

        // Fill true game rank score for each player and write out
        float scores[tron::MAXN];
        for (int k = 0; k < N; ++k) scores[k] = rank_score(s, k);
        for (auto& ps : buf) {
            ps.rec.value = scores[ps.player];
            std::fwrite(&ps.rec, sizeof(SampleRec), 1, fout);
        }
        total_samples += buf.size();
    }
    std::fclose(fout);
    std::printf("DONE %s: N=%d games=%d samples=%llu\n", out_path, N, num_games, (unsigned long long)total_samples);
    return 0;
}

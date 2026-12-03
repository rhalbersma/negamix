// SPDX-License-Identifier: BSL-1.0
// S8c: measured allocated memory of the pinned materialized exact check versus the streaming check, same boundary
// state, ranges and continuation policy. Every heap allocation of this process is counted (replacement operator
// new/delete); the peak during each check (construction included) is measured from a zero baseline. The two gaps
// must agree to 1e-12. Prints one JSON object per case; `test_streaming_memory OUT.json` also writes them.
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <new>
#include <random>
#include <string>
#include <vector>

#include <negamix/negamix.hpp>
#include <negamix/search/search.hpp>
#include <negamix_ext/games/leduc_ranks.hpp>
#include <negamix_ext/search/streaming_check.hpp>
#include <negamix_ext/search/streaming_replay.hpp>

namespace {
std::size_t live = 0, peak = 0;
}

void* operator new(std::size_t n) {
    auto* p = static_cast<std::size_t*>(std::malloc(n + sizeof(std::max_align_t)));
    if (!p) throw std::bad_alloc();
    *p = n;
    live += n;
    if (live > peak) peak = live;
    return reinterpret_cast<char*>(p) + sizeof(std::max_align_t);
}
void operator delete(void* q) noexcept {
    if (!q) return;
    auto* p = reinterpret_cast<std::size_t*>(static_cast<char*>(q) - sizeof(std::max_align_t));
    live -= *p;
    std::free(p);
}
void* operator new[](std::size_t n) { return operator new(n); }
void operator delete[](void* q) noexcept { operator delete(q); }
void operator delete(void* q, std::size_t) noexcept { operator delete(q); }
void operator delete[](void* q, std::size_t) noexcept { operator delete(q); }

using namespace negamix;

template <GameRules R>
std::string run(const char* name, R rules, int depth, std::size_t which, unsigned seed, int& failures) {
    ImplicitGame<R> game(std::move(rules));
    const auto prefix = search::Forest<R>::prefix(game, search::balanced_horizon(game, depth));
    const auto& state = prefix.boundary()[which];
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0.05, 1.);
    const auto w = static_cast<std::size_t>(game.width());
    std::vector<double> p(game.rows() * w, 0.);
    for (std::size_t i = 0; i < game.rows(); ++i) {
        double s = 0.;
        for (std::int64_t a = 0; a < game.counts()[i]; ++a) s += (p[i * w + a] = u(rng));
        for (std::int64_t a = 0; a < game.counts()[i]; ++a) p[i * w + a] /= s;
    }
    std::vector<double> x[2];
    for (int s = 0; s < 2; ++s) {
        x[s].resize(static_cast<std::size_t>(state.types[s]));
        for (auto& v : x[s]) v = u(rng);
        double top = 0.;
        for (auto v : x[s]) top = std::max(top, v);
        for (auto& v : x[s]) v /= top;
    }
    // pinned materialized check: the continuation solver of the boundary state and one candidate evaluation
    double materialized_gap;
    std::size_t materialized_peak, rows;
    {
        const std::size_t base = live;
        peak = live;
        search::ContinuationSolver<R, false> solver(prefix, which);
        solver.set_oracle(false);
        const auto& global = solver.forest().global_of();
        rows = global.size();
        std::vector<double> local(rows * w);
        for (std::size_t i = 0; i < rows; ++i)
            std::copy_n(p.data() + static_cast<std::size_t>(global[i]) * w, w, local.data() + i * w);
        search::Work work;
        materialized_gap = solver.candidate(local.data(), x[0].data(), x[1].data(), work);
        materialized_peak = peak - base;
    }
    auto measure = [&](auto&& check, ext::search::StreamingResult& res) {
        const std::size_t base = live;
        peak = live;
        ext::search::Generator gen = [&](std::span<const std::int32_t> ids, double* out) {
            for (std::size_t k = 0; k < ids.size(); ++k)
                std::copy_n(p.data() + static_cast<std::size_t>(ids[k]) * w, w, out + k * w);
        };
        res = check.run(x[0].data(), x[1].data(), gen);
        return peak - base;
    };
    const auto& ctxs = prefix.boundary_contexts()[which];
    ext::search::StreamingResult r, q;
    const std::size_t streaming_peak = measure(ext::search::StreamingCheck<R>(game, state, std::span(ctxs.data(), ctxs.size())), r);
    const std::size_t replay_peak = measure(ext::search::StreamingReplay<R>(game, state, std::span(ctxs.data(), ctxs.size())), q);
    const double streaming_gap = r.gap;
    if (!(std::abs(materialized_gap - q.gap) <= 1e-12)) {
        std::fprintf(stderr, "%s: replay gap differs %.17g %.17g\n", name, materialized_gap, q.gap);
        ++failures;
    }
    if (!(std::abs(materialized_gap - streaming_gap) <= 1e-12)) {
        std::fprintf(stderr, "%s: gaps differ %.17g %.17g\n", name, materialized_gap, streaming_gap);
        ++failures;
    }
    char line[1024];
    std::snprintf(line, sizeof line,
                  "{\"game\": \"%s\", \"depth\": %d, \"observation\": %d, \"subtree_rows\": %zu, \"histories\": %zu, "
                  "\"gap\": %.17g, \"materialized_peak_bytes\": %zu, \"streaming_peak_bytes\": %zu, "
                  "\"streaming_counted_peak_bytes\": %zu, \"streaming_max_rows_live\": %zu, "
                  "\"streaming_max_histories_per_state\": %zu, \"streaming_public_states\": %llu, "
                  "\"replay_peak_bytes\": %zu, \"replay_counted_peak_bytes\": %zu, \"replay_max_rows_live\": %zu, "
                  "\"replay_histories_visited\": %llu}",
                  name, depth, state.observation, rows, state.histories(), streaming_gap, materialized_peak,
                  streaming_peak, r.peak_bytes, r.max_rows_live, r.max_histories_per_state,
                  static_cast<unsigned long long>(r.public_states), replay_peak, q.peak_bytes, q.max_rows_live,
                  static_cast<unsigned long long>(q.histories));
    return line;
}

int main(int argc, char** argv) {
    int failures = 0;
    std::vector<std::string> out;
    out.push_back(run("leduc", games::Leduc(), 2, 0, 1, failures));
    out.push_back(run("lp13", ext::games::LeducRanks<13>(), 2, 0, 2, failures));
    out.push_back(run("ld6", games::LD6(), 2, 0, 3, failures));
    out.push_back(run("ld6", games::LD6(), 4, 0, 4, failures));
    for (const auto& line : out) std::printf("%s\n", line.c_str());
    if (argc > 1) {
        std::ofstream f(argv[1]);
        f << "[\n";
        for (std::size_t k = 0; k < out.size(); ++k) f << "  " << out[k] << (k + 1 < out.size() ? ",\n" : "\n");
        f << "]\n";
    }
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}

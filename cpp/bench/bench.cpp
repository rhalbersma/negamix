// SPDX-License-Identifier: BSL-1.0
// Benchmark driver: one game and one topology per process (so peak RSS is per configuration).
//
//   negamix_bench <game> <procedural|materialized> [rounds_per_sample] [samples]
//
// Prints one JSON object: cold-start costs (discovery, materialization, public tables), steady-state
// PDCFR+ round time (median over samples), ns per history visit, successor-generation cost, best
// response, belief/value targets, storage, peak RSS and dynamic allocations inside each timed region
// (counted by the replaced global operator new below).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

#include "negamix/negamix.hpp"

static std::atomic<std::size_t> allocations{0};

void* operator new(std::size_t n) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return operator new(n); }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

using namespace negamix;
using Clock = std::chrono::steady_clock;

namespace {

double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : .5 * (v[n / 2 - 1] + v[n / 2]);
}

long peak_rss_bytes() {
#if defined(__unix__) || defined(__APPLE__)
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
#if defined(__APPLE__)
    return usage.ru_maxrss;
#else
    return usage.ru_maxrss * 1024L;
#endif
#else
    return -1;
#endif
}

struct Timed {
    double median_seconds = 0., min_seconds = 0.;
    std::size_t allocations = 0;
};

template <class F>
Timed measure(F&& f, int samples) {
    std::vector<double> t;
    t.reserve(static_cast<std::size_t>(samples));  // the timing vector itself must not count
    const std::size_t before = allocations.load();
    for (int k = 0; k < samples; ++k) {
        const auto start = Clock::now();
        f();
        t.push_back(seconds_since(start));
    }
    const std::size_t counted = allocations.load() - before;
    return {median(t), *std::min_element(t.begin(), t.end()), counted};
}

// Successor generation only: expand every node and build child contexts, no strategic arithmetic.
template <class R>
std::uint64_t generate(const ImplicitGame<R>& game, const typename ImplicitGame<R>::Ctx& ctx) {
    const int actor = R::actor(ctx.state);
    if (actor == terminal_actor) return 1;
    const std::int32_t info = actor >= 0 ? game.info(ctx) : -1;
    EdgeBuffer<R> edges;
    game.expand(ctx, edges);
    std::uint64_t visited = 1;
    for (std::size_t a = 0; a < edges.size(); ++a)
        visited += generate(game, game.child(ctx, static_cast<int>(a), edges[a], actor, info));
    return visited;
}

template <class R>
int run(const R& rules, std::string_view name, bool materialized, int rounds, int samples) {
    const auto t0 = Clock::now();
    ImplicitGame<R> game(rules);
    const double discovery = seconds_since(t0);
    const auto w = static_cast<std::size_t>(game.width());
    const auto t1 = Clock::now();
    std::optional<Materialized<R>> arrays;
    if (materialized) arrays.emplace(game);
    const double materialize_seconds = materialized ? seconds_since(t1) : 0.;
    Procedural<R> proc(game);
    auto table = StrategicTable::uniform(game.counts(), w);
    const auto view = table.view();
    const PredictiveDcfrPlus schedule{2.3, 0., 5};
    std::int64_t t = 0;
    auto advance = [&] {
        if (arrays) arrays->advance(view, schedule, t, t + rounds);
        else proc.advance(view, schedule, t, t + rounds);
        t += rounds;
    };
    // Warmup: first round (page faults in scratch arrays) measured separately as cold.
    const auto t2 = Clock::now();
    if (arrays) arrays->advance(view, schedule, 0, 1);
    else proc.advance(view, schedule, 0, 1);
    t = 1;
    const double first_round = seconds_since(t2);
    const Timed train = measure(advance, samples);
    std::vector<double> avg(game.rows() * w);
    normalize_policy(view.average, avg.data(), game.counts().data(), game.rows(), w);
    double exploit = 0.;
    const Timed best = measure([&] { exploit = arrays ? arrays->exploit(avg.data()) : proc.exploit(avg.data()); },
                               samples);
    std::uint64_t visited = 0;
    const Timed successors = measure([&] { visited = generate(game, game.root()); }, samples);
    const auto t3 = Clock::now();
    PublicBeliefs<R> beliefs(game);
    std::vector<DecisionRecord> records;
    if (arrays) records = beliefs.decision_records();
    const double beliefs_seconds = seconds_since(t3);
    std::vector<double> reach(beliefs.observations() * 2 * beliefs.channels());
    const Timed inputs = measure([&] { beliefs.inputs(avg.data(), reach.data()); }, samples);
    double checksum = 0.;
    const Timed targets = measure(
        [&] {
            const auto out = arrays ? beliefs.targets_materialized(*arrays, records, avg.data(), reach.data())
                                    : beliefs.targets_procedural(avg.data(), reach.data());
            checksum += out.value[0];
        },
        samples);
    const double histories = static_cast<double>(game.histories());
    const int passes = arrays ? Materialized<R>::passes_per_round : Procedural<R>::passes_per_round;
    const double round_seconds = train.median_seconds / rounds;
    std::printf(
        "{\"game\": \"%s\", \"topology\": \"%s\", \"histories\": %llu, \"infosets\": %zu, \"rounds_per_sample\": %d, "
        "\"samples\": %d, \"discovery_seconds\": %.6g, \"materialize_seconds\": %.6g, \"first_round_seconds\": %.6g, "
        "\"round_seconds\": %.6g, \"round_seconds_min\": %.6g, \"rounds_per_second\": %.6g, "
        "\"passes_per_round\": %d, \"ns_per_history_per_round\": %.6g, \"ns_per_history_pass\": %.6g, "
        "\"successor_seconds\": %.6g, \"successor_ns_per_history\": %.6g, \"visited\": %llu, "
        "\"best_response_seconds\": %.6g, \"exploit\": %.17g, \"public_tables_seconds\": %.6g, "
        "\"inputs_seconds\": %.6g, \"targets_seconds\": %.6g, \"topology_bytes\": %zu, "
        "\"representation_bytes\": %zu, \"public_table_bytes\": %zu, \"strategic_bytes\": %zu, \"scratch_bytes\": %zu, "
        "\"allocations_training\": %zu, \"allocations_best_response\": %zu, \"allocations_successors\": %zu, "
        "\"allocations_targets_per_call\": %.6g, \"peak_rss_bytes\": %ld, \"checksum\": %.17g}\n",
        name.data(), arrays ? "materialized" : "procedural", static_cast<unsigned long long>(game.histories()),
        game.rows(), rounds, samples, discovery, materialize_seconds, first_round, round_seconds,
        train.min_seconds / rounds, 1. / round_seconds, passes, 1e9 * round_seconds / histories,
        1e9 * round_seconds / (passes * histories), successors.median_seconds,
        1e9 * successors.median_seconds / histories, static_cast<unsigned long long>(visited), best.median_seconds,
        exploit, beliefs_seconds, inputs.median_seconds, targets.median_seconds,
        arrays ? arrays->arrays().bytes() : std::size_t{0}, game.representation_bytes(), beliefs.bytes(),
        table.bytes(), arrays ? arrays->scratch_bytes() : proc.workspace().bytes(), train.allocations,
        best.allocations, successors.allocations, static_cast<double>(targets.allocations) / samples, peak_rss_bytes(),
        checksum);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <game> <procedural|materialized> [rounds_per_sample] [samples]\n", argv[0]);
        return 2;
    }
    const std::string name = argv[1], topology = argv[2];
    const int rounds = argc > 3 ? std::atoi(argv[3]) : 4;
    const int samples = argc > 4 ? std::atoi(argv[4]) : 15;
    if (topology != "procedural" && topology != "materialized") return 2;
    return std::visit([&](const auto& rules) { return run(rules, name, topology == "materialized", rounds, samples); },
                      rules_named(name));
}

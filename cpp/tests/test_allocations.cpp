// SPDX-License-Identifier: BSL-1.0
// The recursive hot path performs no dynamic allocation: after construction, CFR rounds and
// best responses of both topologies allocate nothing (counted through a replaced operator new).
#include <atomic>
#include <cstdlib>
#include <new>

#include "check.hpp"
#include "negamix/negamix.hpp"

static std::atomic<std::size_t> allocations{0};

void* operator new(std::size_t n) {
    ++allocations;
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

template <class R>
void run(const R& rules) {
    ImplicitGame<R> game(rules);
    Procedural<R> proc(game);
    Materialized<R> arrays(game);
    const auto w = static_cast<std::size_t>(game.width());
    auto a = StrategicTable::uniform(game.counts(), w), b = StrategicTable::uniform(game.counts(), w);
    const PredictiveDcfrPlus schedule{2.3, 0., 5};
    const std::size_t before = allocations.load();
    proc.advance(a.view(), schedule, 0, 3);
    arrays.advance(b.view(), schedule, 0, 3);
    volatile double sink = proc.exploit(a.view().current) + arrays.exploit(b.view().current);
    (void)sink;
    CHECK(allocations.load() == before);
}

int main() {
    run(games::Kuhn(13));
    run(games::Leduc());
    run(games::LD6());
    std::printf("no allocations in CFR rounds or best responses\n");
    return 0;
}

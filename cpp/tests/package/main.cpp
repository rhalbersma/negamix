// SPDX-License-Identifier: BSL-1.0
#include <negamix/negamix.hpp>

int main() {
    negamix::ImplicitGame game(negamix::games::Kuhn(3));
    negamix::Procedural<negamix::games::Kuhn> cfr(game);
    auto state = negamix::StrategicTable::uniform(game.counts(), static_cast<std::size_t>(game.width()));
    cfr.advance(state.view(), negamix::PredictiveDcfrPlus{2.3, 0., 5}, 0, 64);
    return cfr.exploit(state.view().current) < 1e-2 ? 0 : 1;
}

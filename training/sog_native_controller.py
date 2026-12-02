"""C++ PUCT and active-row strategic updates under the SoG controller. SPDX-License-Identifier: BSL-1.0."""

from sog_native_frontier import NativeFrontierSoG


class CompiledSoG(NativeFrontierSoG):
    def _advance(self, seat, retain, prediction, w, q, p, regret, average, representatives):
        return self.frontier.advance(seat, retain, prediction, w, q, p, regret, average)

    def _grow(self, random, roots, entry, flags, p, prior, q, mass, visits):
        return self.frontier.grow(random.random_sample, entry, flags, p, prior, q, mass, visits,
                                  self.exploration)

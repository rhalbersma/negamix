# SPDX-License-Identifier: BSL-1.0
"""Generate the extension's search binding from the pinned one (cpp/python/search_module.cpp at 78c19ed, unchanged).

The pinned binding dispatches over a fixed list of games. The extension binding is that file with exactly these
declarative edits (each must match exactly once, or generation fails): the extension rules header, LP13 in the game
variant and in `game_named`, the Leduc `round` horizon for LP13, and the module name `negamix_search_ext`.
Extension 0.2.0 adds the native neural provider: the binding header (`python/native_neural_binding.hpp`), one virtual
`set_native_neural` on the search interface with its override (it installs a C++ `NeuralProvider` through the pinned
`NestedEquilibrium::set_neural` hook, exactly where the Python provider is installed), its `Search` method, and the
`NativeNetwork` class with `extension_version` in the module.
Everything else (Search, Local, window_correct, exact checks, deployment, the Python provider) is the pinned code,
compiled for one more game.  python patch_search_binding.py PINNED_SOURCE OUTPUT
"""

import sys

# The override installed in SearchImpl (extension 0.2.0): the boundary layout (chart observation, channel of every
# native type, continuation rows) is read once from the pinned evaluator, then every seat update's queries go to the
# native reconstructor. The Python provider (`set_neural`) is untouched.
NATIVE_OVERRIDE = r"""    void set_native_neural(std::shared_ptr<negamix::ext::search::NativeReconstructor> net) override {
        if constexpr (std::is_same_v<E, NestedEquilibrium<R, M>>) {
            auto& e = solver.evaluator();
            if (!net) {
                e.set_neural({});
                return;
            }
            auto layout = std::make_shared<std::vector<negamix::ext::search::BoundaryLayout>>();
            for (std::size_t k = 0; k < e.size(); ++k) {
                const auto& st = e.solver(k).state();
                negamix::ext::search::BoundaryLayout b;
                b.observation = st.observation;
                for (int s = 0; s < 2; ++s) b.channels[s] = st.channel_of_type[s];
                const auto& rows = e.continuation_rows(k);
                b.rows.assign(rows.begin(), rows.end());
                layout->push_back(std::move(b));
            }
            const std::size_t width = w();
            e.set_neural([net, layout, width](std::span<NeuralQuery> queries) { net->reconstruct(*layout, queries, width); });
        } else {
            throw std::logic_error("neural providers need the nested boundary");
        }
    }

"""

EDITS = [
    ('#include "negamix/search/search.hpp"\n',
     '#include "negamix/search/search.hpp"\n#include <negamix_ext/games/leduc_ranks.hpp>\n'
     '#include "native_neural_binding.hpp"\n'),
    ('std::shared_ptr<GameData<games::LD6>>, std::shared_ptr<GameData<ThreeType>>>;',
     'std::shared_ptr<GameData<games::LD6>>, std::shared_ptr<GameData<ThreeType>>,\n'
     '                             std::shared_ptr<GameData<negamix::ext::games::LeducRanks<13>>>>;'),
    ('    else if (name == "three-type")',
     '    else if (name == "lp13")\n'
     '        g = std::make_shared<GameData<negamix::ext::games::LeducRanks<13>>>(negamix::ext::games::LeducRanks<13>());\n'
     '    else if (name == "three-type")'),
    ('            if constexpr (std::is_same_v<R, games::Leduc>)\n'
     '                return predicate_horizon(game, [](const games::Leduc::State& st, int) { return st.round == 1; }, "round");\n',
     '            if constexpr (std::is_same_v<R, games::Leduc>)\n'
     '                return predicate_horizon(game, [](const games::Leduc::State& st, int) { return st.round == 1; }, "round");\n'
     '            else if constexpr (std::is_same_v<R, negamix::ext::games::LeducRanks<13>>)\n'
     '                return predicate_horizon(game, [](const R::State& st, int) { return st.round == 1; }, "round");\n'),
    ('PYBIND11_MODULE(negamix_search, m) {\n',
     'PYBIND11_MODULE(negamix_search_ext, m) {\n    negamix::ext::binding::bind_native_network(m);\n'),
    # extension 0.2.0: the native neural provider
    ('    virtual void set_neural(py::object fn) = 0;\n',
     '    virtual void set_neural(py::object fn) = 0;\n'
     '    virtual void set_native_neural(std::shared_ptr<negamix::ext::search::NativeReconstructor> net) = 0;\n'),
    ('    // S7a: observer fn(queries) with the same query dicts as set_neural; its return value is ignored.\n',
     NATIVE_OVERRIDE +
     '    // S7a: observer fn(queries) with the same query dicts as set_neural; its return value is ignored.\n'),
    ('        .def("set_neural", [](Search& s, py::object fn) { s.impl().set_neural(std::move(fn)); })\n',
     '        .def("set_neural", [](Search& s, py::object fn) { s.impl().set_neural(std::move(fn)); })\n'
     '        .def("set_native_neural", [](Search& s, const negamix::ext::binding::NativeNetwork& net) {\n'
     '            s.impl().set_native_neural(net.reconstructor()); })\n'
     '        .def("clear_native_neural", [](Search& s) { s.impl().set_native_neural(nullptr); })\n'),
]


def main(source, output):
    text = open(source, encoding='utf-8').read()
    for old, new in EDITS:
        if text.count(old) != 1:
            raise SystemExit(f'patch_search_binding: expected exactly one match for {old[:60]!r}')
        text = text.replace(old, new)
    header = ('// GENERATED by cpp-ext/cmake/patch_search_binding.py from the pinned cpp/python/search_module.cpp; do not '
              'edit.\n')
    open(output, 'w', encoding='utf-8').write(header + text)


if __name__ == '__main__':
    main(*sys.argv[1:3])

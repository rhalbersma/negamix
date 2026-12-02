// SPDX-License-Identifier: BSL-1.0
// Information-state and public-state representation over procedural rules
// (the C++ counterpart of negamix_implicit.ImplicitGame).
//
// Only rules, the public tree and policy coordinates persist: public nodes (distinct public
// sequences, a few hundred), a dense (observation, channel) -> information-set table, and per
// information set its seat, action count and unique parent sequence (perfect recall). Histories
// are regenerated on every traversal; none are stored.
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "rules.hpp"

namespace negamix {

struct Sequence {
    std::int32_t info = -1;
    std::int32_t action = -1;
    friend bool operator==(const Sequence&, const Sequence&) = default;
};

template <class State>
struct Context {
    State state;
    double chance = 1.;       // absolute chance probability of the history
    std::uint64_t path = 0;   // history identity: path * radix + slot + 1 per edge
    std::int32_t pnode = 0;   // public node (distinct public sequence)
    Sequence seq[2] = {};     // last own sequence of each seat
};

template <GameRules R>
class ImplicitGame {
public:
    using Rules = R;
    using State = typename R::State;
    using Ctx = Context<State>;

    explicit ImplicitGame(R rules) : rules_(std::move(rules)) {
        radix_ = rules_.path_radix();
        symbols_ = rules_.symbols();
        channels_ = rules_.channels();
        discover_public();
        discover_infosets();
    }

    const R& rules() const noexcept { return rules_; }
    Ctx root() const noexcept { return Ctx{rules_.root()}; }

    // Information-set row of a decision context (Python `info`).
    std::int32_t info(const Ctx& ctx) const noexcept {
        const int actor = R::actor(ctx.state);
        return info_of_[static_cast<std::size_t>(obs_base_[ctx.pnode]) +
                        static_cast<std::size_t>(R::channel(ctx.state, actor))];
    }
    std::int32_t observation(const Ctx& ctx) const noexcept { return pobs_[ctx.pnode]; }

    // Successor context of slot `a` (Python `child`); `info` is the acting row or -1.
    Ctx child(const Ctx& ctx, int a, const Edge<State>& edge, int actor, std::int32_t info) const noexcept {
        Ctx c;
        c.state = edge.state;
        c.chance = ctx.chance * edge.probability;
        c.path = ctx.path * radix_ + static_cast<std::uint64_t>(a) + 1u;
        c.pnode = edge.symbol < 0 ? ctx.pnode
                                  : pnext_[static_cast<std::size_t>(ctx.pnode) * static_cast<std::size_t>(symbols_) +
                                           static_cast<std::size_t>(edge.symbol)];
        c.seq[0] = ctx.seq[0];
        c.seq[1] = ctx.seq[1];
        if (actor >= 0) c.seq[actor] = Sequence{info, static_cast<std::int32_t>(a)};
        return c;
    }

    void expand(const Ctx& ctx, EdgeBuffer<R>& out) const noexcept {
        out.clear();
        rules_.expand(ctx.state, out, false);
    }

    // Information-set table in Python row order (depth-first first-visit order).
    std::size_t rows() const noexcept { return counts_.size(); }
    int width() const noexcept { return width_; }
    int channels() const noexcept { return channels_; }
    std::int32_t observations() const noexcept { return static_cast<std::int32_t>(paths_.size()); }
    const std::vector<std::int64_t>& counts() const noexcept { return counts_; }
    const std::vector<std::int64_t>& seats() const noexcept { return seats_; }
    const std::vector<Sequence>& parents() const noexcept { return parents_; }
    const std::vector<std::int64_t>& occurrences() const noexcept { return occurrences_; }
    const std::vector<std::array<std::int64_t, 2>>& groups() const noexcept { return groups_; }
    const std::vector<std::vector<int>>& public_paths() const noexcept { return paths_; }
    // Path identity of each row's first-visited history (negamix_implicit path encoding).
    const std::vector<std::uint64_t>& first_paths() const noexcept { return first_paths_; }
    std::size_t public_nodes() const noexcept { return pobs_.size(); }

    // Discovery statistics (one full depth-first pass at construction).
    std::uint64_t histories() const noexcept { return histories_; }
    std::uint64_t edges() const noexcept { return edges_; }
    std::uint64_t decision_histories() const noexcept { return decisions_; }
    std::uint64_t terminal_histories() const noexcept { return terminals_; }
    int max_depth() const noexcept { return max_depth_; }

    // Bytes of persistent representation (public tree, info table and per-row metadata).
    std::size_t representation_bytes() const noexcept {
        return pnext_.size() * sizeof(std::int32_t) + pobs_.size() * sizeof(std::int32_t) +
               obs_base_.size() * sizeof(std::int64_t) + info_of_.size() * sizeof(std::int32_t) +
               counts_.size() * (3 * sizeof(std::int64_t) + sizeof(Sequence) + 2 * sizeof(std::int64_t));
    }

private:
    std::int32_t pnode_of(const std::vector<int>& seq) {
        const auto [it, fresh] = pindex_.try_emplace(seq, static_cast<std::int32_t>(pobs_.size()));
        if (fresh) {
            pobs_.push_back(-1);
            pnext_.resize(pobs_.size() * static_cast<std::size_t>(symbols_), -1);
            pseq_.push_back(seq);
        }
        return it->second;
    }

    // negamix_implicit.ImplicitGame.public_visit
    void discover_public() {
        std::map<std::vector<int>, int> labels;
        std::vector<int> seq;
        pnode_of(seq);
        auto visit = [&](auto&& self, const State& state, std::int32_t pnode) -> void {
            const int actor = R::actor(state);
            if (actor >= 0) {
                int index = static_cast<int>(labels.size());
                if constexpr (LabeledRules<R>) index = rules_.observation(state, std::span<const int>(seq));
                labels.try_emplace(seq, index);
            }
            if (actor == terminal_actor) return;
            EdgeBuffer<R> out;
            rules_.expand(state, out, true);
            for (const auto& e : out) {
                std::int32_t next = pnode;
                if (e.symbol >= 0) {
                    if (e.symbol >= symbols_) throw std::logic_error("public symbol out of range");
                    seq.push_back(e.symbol);
                    next = pnode_of(seq);
                    pnext_[static_cast<std::size_t>(pnode) * static_cast<std::size_t>(symbols_) +
                           static_cast<std::size_t>(e.symbol)] = next;
                }
                self(self, e.state, next);
                if (e.symbol >= 0) seq.pop_back();
            }
        };
        visit(visit, rules_.root(), 0);
        paths_.assign(labels.size(), {});
        std::vector<bool> seen(labels.size(), false);
        for (const auto& [path, index] : labels) {
            if (index < 0 || static_cast<std::size_t>(index) >= labels.size() || seen[static_cast<std::size_t>(index)])
                throw std::logic_error("public observation labels must be unique and dense");
            seen[static_cast<std::size_t>(index)] = true;
            paths_[static_cast<std::size_t>(index)] = path;
            pobs_[static_cast<std::size_t>(pindex_.at(path))] = index;
        }
        obs_base_.resize(pobs_.size(), 0);
        for (std::size_t n = 0; n < pobs_.size(); ++n)
            obs_base_[n] = pobs_[n] < 0 ? 0 : static_cast<std::int64_t>(pobs_[n]) * channels_;
        info_of_.assign(labels.size() * static_cast<std::size_t>(channels_), -1);
    }

    // negamix_implicit.ImplicitGame.discover: rows in first-visit order, perfect-recall checks.
    void discover_infosets() {
        auto visit = [&](auto&& self, const Ctx& ctx, int depth) -> void {
            ++histories_;
            if (depth > max_depth_) max_depth_ = depth;
            const int actor = R::actor(ctx.state);
            if (actor == terminal_actor) {
                ++terminals_;
                return;
            }
            EdgeBuffer<R> out;
            expand(ctx, out);
            edges_ += out.size();
            std::int32_t row = -1;
            if (actor >= 0) {
                ++decisions_;
                if (pobs_[ctx.pnode] < 0) throw std::logic_error("decision outside the public tree");
                const int ch = R::channel(ctx.state, actor);
                if (ch < 0 || ch >= channels_) throw std::logic_error("private channel out of range");
                auto& slot = info_of_[static_cast<std::size_t>(obs_base_[ctx.pnode]) + static_cast<std::size_t>(ch)];
                const Sequence parent = ctx.seq[actor];
                if (slot < 0) {
                    slot = static_cast<std::int32_t>(counts_.size());
                    groups_.push_back({pobs_[ctx.pnode], ch});
                    parents_.push_back(parent);
                    counts_.push_back(static_cast<std::int64_t>(out.size()));
                    seats_.push_back(actor);
                    occurrences_.push_back(0);
                    first_paths_.push_back(ctx.path);
                }
                row = slot;
                const auto r = static_cast<std::size_t>(row);
                if (!(parents_[r] == parent) || counts_[r] != static_cast<std::int64_t>(out.size()) || seats_[r] != actor)
                    throw std::logic_error("inconsistent action set or perfect recall");
                ++occurrences_[r];
                if (static_cast<int>(out.size()) > width_) width_ = static_cast<int>(out.size());
            }
            for (std::size_t a = 0; a < out.size(); ++a) {
                if (a + 1 >= radix_) throw std::logic_error("path encoding allows a maximum of radix - 1 actions");
                if (ctx.path > (UINT64_C(1) << 63) / radix_)
                    throw std::logic_error("path encoding exhausted signed 64-bit identity");
                if (out[a].symbol >= 0 &&
                    pnext_[static_cast<std::size_t>(ctx.pnode) * static_cast<std::size_t>(symbols_) +
                           static_cast<std::size_t>(out[a].symbol)] < 0)
                    throw std::logic_error("history leaves the public tree");
                self(self, child(ctx, static_cast<int>(a), out[a], actor, row), depth + 1);
            }
        };
        visit(visit, root(), 0);
        if (counts_.empty()) throw std::logic_error("game without decisions");
    }

    R rules_;
    std::uint64_t radix_ = 16;
    int symbols_ = 1;
    int channels_ = 1;
    std::map<std::vector<int>, std::int32_t> pindex_;
    std::vector<std::vector<int>> pseq_;
    std::vector<std::int32_t> pnext_;   // [pnode * symbols + symbol] -> child pnode
    std::vector<std::int32_t> pobs_;    // pnode -> observation (decision public state) or -1
    std::vector<std::int64_t> obs_base_;
    std::vector<std::int32_t> info_of_;  // [observation * channels + channel] -> row
    std::vector<std::vector<int>> paths_;
    std::vector<std::array<std::int64_t, 2>> groups_;
    std::vector<Sequence> parents_;
    std::vector<std::int64_t> counts_, seats_, occurrences_;
    std::vector<std::uint64_t> first_paths_;
    int width_ = 0;
    std::uint64_t histories_ = 0, edges_ = 0, decisions_ = 0, terminals_ = 0;
    int max_depth_ = 0;
};

}  // namespace negamix

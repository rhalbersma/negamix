// SPDX-License-Identifier: BSL-1.0
// Search forests: the strategic problem of one recursive search.
//
// A forest is a list of root histories, each with private entry types for both seats, and a horizon.
// The prefix problem of a depth-limited search is the forest {game root} cut at the horizon. A
// continuation problem (fixed-profile evaluation or a nested equilibrium solve) is the forest of all
// hidden histories of one public boundary state, uncut.
//
// Discovery enumerates every compatible history once (including zero own reach) and records:
//   * the local information-set rows: rows visited above the cut, in global (Python) row order, with
//     local parents (an own parent outside the forest is the entry sequence and becomes empty);
//   * that every row's occurrences are all inside the forest (complete information sets);
//   * the public boundary states reached at the cut, their hidden histories in depth-first order with
//     absolute chance c(h), the private entry type of each seat (index of its private channel among the
//     distinct channels of that public state, first-appearance order) and each type's own entry sequence;
//   * provenance: whether a row's continuation reaches a cut for some occurrence (`changed`).
// Only rules, public tables and these per-row and per-boundary tables persist; prefix histories are not
// stored (the materialized backup stores them separately).
#pragma once

#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../implicit_game.hpp"
#include "horizon.hpp"

namespace negamix::search {

inline constexpr int boundary_actor = -3;

template <GameRules R>
struct Root {
    typename ImplicitGame<R>::Ctx ctx;
    std::int32_t type[2] = {0, 0};
};

// One public boundary state (a cut observation) with its hidden histories. Game-independent: this is
// the public part of the boundary contract that a range-conditioned evaluator receives.
struct BoundaryState {
    std::int32_t observation = -1;
    std::int32_t pnode = -1;
    std::int32_t actor = -1;  // seat to act at the boundary
    std::int32_t depth = -1;  // public decision depth
    std::int32_t types[2] = {0, 0};
    std::vector<std::int32_t> type_of_channel[2];  // private channel -> type, -1 if absent
    std::vector<std::int32_t> channel_of_type[2];
    std::vector<Sequence> sequence[2];  // own entry sequence per type (local rows of the prefix)
    std::vector<std::int32_t> root_type[2];  // private entry type, at the forest root, each type descends from
    std::vector<double> chance;         // absolute chance c(h), per history
    std::vector<std::int32_t> history_type[2];
    std::vector<std::int32_t> index;  // [t0 * T1 + t1] -> history, -1 if incompatible
    std::size_t offset = 0;           // first history in the flattened leaf arrays

    std::size_t histories() const noexcept { return chance.size(); }
    std::size_t bytes() const noexcept {
        std::size_t b = chance.size() * sizeof(double) + index.size() * sizeof(std::int32_t);
        for (int s = 0; s < 2; ++s)
            b += (type_of_channel[s].size() + channel_of_type[s].size() + history_type[s].size()) * sizeof(std::int32_t) +
                 sequence[s].size() * sizeof(Sequence);
        return b;
    }
};

template <GameRules R>
class Forest {
public:
    using Game = ImplicitGame<R>;
    using Ctx = typename Game::Ctx;

    Forest(const Game& game, std::vector<Root<R>> roots, Horizon horizon)
        : game_(&game), roots_(std::move(roots)), horizon_(std::move(horizon)) {
        if (roots_.empty()) throw std::invalid_argument("a forest needs at least one root");
        build_public();
        discover();
    }

    // The prefix forest of the whole game cut at `horizon`.
    static Forest prefix(const Game& game, Horizon horizon) {
        return Forest(game, {Root<R>{game.root(), {0, 0}}}, std::move(horizon));
    }

    const Game& game() const noexcept { return *game_; }
    const Horizon& horizon() const noexcept { return horizon_; }
    const std::vector<Root<R>>& roots() const noexcept { return roots_; }

    std::size_t rows() const noexcept { return global_of_.size(); }
    const std::vector<std::int32_t>& global_of() const noexcept { return global_of_; }
    const std::vector<std::int32_t>& local_of() const noexcept { return local_of_; }
    const std::vector<std::int64_t>& counts() const noexcept { return counts_; }
    const std::vector<std::int64_t>& seats() const noexcept { return seats_; }
    const std::vector<Sequence>& parents() const noexcept { return parents_; }
    const std::vector<std::int32_t>& entry_type() const noexcept { return entry_type_; }
    const std::vector<std::uint8_t>& changed() const noexcept { return changed_; }
    int width() const noexcept { return game_->width(); }

    const std::vector<BoundaryState>& boundary() const noexcept { return boundary_; }
    const std::vector<std::vector<Ctx>>& boundary_contexts() const noexcept { return contexts_; }
    std::size_t leaves() const noexcept { return leaves_; }
    std::int32_t boundary_of(std::int32_t pnode) const noexcept { return boundary_of_pnode_[static_cast<std::size_t>(pnode)]; }
    bool cut(std::int32_t pnode) const noexcept { return cut_pnode_[static_cast<std::size_t>(pnode)] != 0; }

    // Flattened leaf index of a boundary decision history (types from its private channels).
    std::int32_t leaf(const Ctx& ctx) const noexcept {
        const BoundaryState& b = boundary_[static_cast<std::size_t>(boundary_of(ctx.pnode))];
        const std::int32_t t0 = b.type_of_channel[0][static_cast<std::size_t>(R::channel(ctx.state, 0))];
        const std::int32_t t1 = b.type_of_channel[1][static_cast<std::size_t>(R::channel(ctx.state, 1))];
        return static_cast<std::int32_t>(b.offset) +
               b.index[static_cast<std::size_t>(t0) * static_cast<std::size_t>(b.types[1]) + static_cast<std::size_t>(t1)];
    }

    std::uint64_t histories() const noexcept { return histories_; }  // forest histories incl. boundary leaves
    std::uint64_t setup_visits() const noexcept { return histories_; }

    std::size_t bytes() const noexcept {
        std::size_t b = (global_of_.size() + entry_type_.size()) * sizeof(std::int32_t) +
                        local_of_.size() * sizeof(std::int32_t) +
                        (counts_.size() + seats_.size()) * sizeof(std::int64_t) + parents_.size() * sizeof(Sequence) +
                        changed_.size() + cut_pnode_.size() + boundary_of_pnode_.size() * sizeof(std::int32_t) +
                        roots_.size() * sizeof(Root<R>);
        for (const auto& s : boundary_) b += s.bytes();
        for (const auto& c : contexts_) b += c.size() * sizeof(Ctx);
        return b;
    }

private:
    void build_public() {
        const std::size_t n = game_->public_nodes();
        cut_pnode_.assign(n, 0);
        boundary_of_pnode_.assign(n, -1);
        Ctx probe = game_->root();
        for (std::size_t k = 0; k < n; ++k) {
            probe.pnode = static_cast<std::int32_t>(k);
            cut_pnode_[k] = horizon_.stops(game_->observation(probe)) ? 1 : 0;
        }
    }

    bool visit(const Ctx& ctx, int depth, const Root<R>& root, std::vector<std::int64_t>& count,
               std::vector<std::uint8_t>& below) {
        ++histories_;
        const int actor = R::actor(ctx.state);
        if (actor == terminal_actor) return false;
        if (actor >= 0 && cut_pnode_[static_cast<std::size_t>(ctx.pnode)]) {
            record(ctx, depth, actor, root);
            return true;
        }
        EdgeBuffer<R> edges;
        game_->expand(ctx, edges);
        const std::int32_t info = actor >= 0 ? game_->info(ctx) : -1;
        bool any = false;
        for (std::size_t a = 0; a < edges.size(); ++a)
            any |= visit(game_->child(ctx, static_cast<int>(a), edges[a], actor, info), depth + (actor >= 0), root, count,
                         below);
        if (actor >= 0) {
            const auto r = static_cast<std::size_t>(info);
            if (count[r] == 0) entry_[r] = root.type[actor];
            else if (entry_[r] != root.type[actor]) throw std::logic_error("a row is entered from two private entry types");
            ++count[r];
            below[r] |= any ? 1 : 0;
        }
        return any;
    }

    void record(const Ctx& ctx, int depth, int actor, const Root<R>& root) {
        auto& slot = boundary_of_pnode_[static_cast<std::size_t>(ctx.pnode)];
        if (slot < 0) {
            slot = static_cast<std::int32_t>(boundary_.size());
            BoundaryState b;
            b.observation = game_->observation(ctx);
            b.pnode = ctx.pnode;
            b.actor = actor;
            b.depth = depth;
            for (int s = 0; s < 2; ++s) b.type_of_channel[s].assign(static_cast<std::size_t>(game_->channels()), -1);
            boundary_.push_back(std::move(b));
            contexts_.emplace_back();
        }
        BoundaryState& b = boundary_[static_cast<std::size_t>(slot)];
        if (b.depth != depth || b.actor != actor) throw std::logic_error("boundary depth or actor differs within a public state");
        for (int s = 0; s < 2; ++s) {
            const int ch = R::channel(ctx.state, s);
            auto& t = b.type_of_channel[s][static_cast<std::size_t>(ch)];
            if (t < 0) {
                t = static_cast<std::int32_t>(b.channel_of_type[s].size());
                b.channel_of_type[s].push_back(ch);
                b.sequence[s].push_back(ctx.seq[s]);
                b.root_type[s].push_back(root.type[s]);
            } else if (!(b.sequence[s][static_cast<std::size_t>(t)] == ctx.seq[s])) {
                throw std::logic_error("own entry sequence differs within an entry type");
            } else if (b.root_type[s][static_cast<std::size_t>(t)] != root.type[s]) {
                throw std::logic_error("a boundary type descends from two root types");
            }
            b.history_type[s].push_back(t);
        }
        b.chance.push_back(ctx.chance);
        contexts_[static_cast<std::size_t>(slot)].push_back(ctx);
    }

    void discover() {
        const std::size_t n = game_->rows();
        std::vector<std::int64_t> count(n, 0);
        std::vector<std::uint8_t> below(n, 0);
        entry_.assign(n, -1);
        for (const auto& root : roots_) visit(root.ctx, 0, root, count, below);
        local_of_.assign(n, -1);
        for (std::size_t i = 0; i < n; ++i) {
            if (count[i] == 0) continue;
            if (count[i] != game_->occurrences()[i]) throw std::logic_error("horizon splits an information set");
            local_of_[i] = static_cast<std::int32_t>(global_of_.size());
            global_of_.push_back(static_cast<std::int32_t>(i));
        }
        for (const auto g : global_of_) {
            const auto i = static_cast<std::size_t>(g);
            counts_.push_back(game_->counts()[i]);
            seats_.push_back(game_->seats()[i]);
            const Sequence p = game_->parents()[i];
            parents_.push_back(p.info >= 0 && local_of_[static_cast<std::size_t>(p.info)] >= 0
                                   ? Sequence{local_of_[static_cast<std::size_t>(p.info)], p.action}
                                   : Sequence{});
            entry_type_.push_back(entry_[i]);
            changed_.push_back(below[i]);
        }
        entry_.clear();
        entry_.shrink_to_fit();
        std::size_t offset = 0;
        for (auto& b : boundary_) {
            for (int s = 0; s < 2; ++s) {
                b.types[s] = static_cast<std::int32_t>(b.channel_of_type[s].size());
                for (auto& seq : b.sequence[s]) {
                    if (seq.info < 0) continue;
                    const std::int32_t local = local_of_[static_cast<std::size_t>(seq.info)];
                    if (local < 0) throw std::logic_error("boundary entry sequence outside the forest");
                    seq.info = local;
                }
            }
            b.index.assign(static_cast<std::size_t>(b.types[0]) * static_cast<std::size_t>(b.types[1]), -1);
            for (std::size_t h = 0; h < b.histories(); ++h) {
                auto& slot = b.index[static_cast<std::size_t>(b.history_type[0][h]) * static_cast<std::size_t>(b.types[1]) +
                                     static_cast<std::size_t>(b.history_type[1][h])];
                if (slot >= 0) throw std::logic_error("boundary history not identified by its private channels");
                slot = static_cast<std::int32_t>(h);
            }
            b.offset = offset;
            offset += b.histories();
        }
        leaves_ = offset;
    }

    const Game* game_;
    std::vector<Root<R>> roots_;
    Horizon horizon_;
    std::vector<std::uint8_t> cut_pnode_;
    std::vector<std::int32_t> boundary_of_pnode_;
    std::vector<std::int32_t> global_of_, local_of_, entry_type_, entry_;
    std::vector<std::int64_t> counts_, seats_;
    std::vector<Sequence> parents_;
    std::vector<std::uint8_t> changed_;
    std::vector<BoundaryState> boundary_;
    std::vector<std::vector<Ctx>> contexts_;
    std::size_t leaves_ = 0;
    std::uint64_t histories_ = 0;
};

}  // namespace negamix::search

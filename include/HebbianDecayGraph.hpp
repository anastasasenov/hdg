#pragma once

////////////////////////////////////////////////
//
// Hebbian Decay Graph (HDG)
//
////////////////////////////////////////////////

#include <iostream>
#include <unordered_map>
#include <flat_map>
#include <concepts>
#include <cmath>
#include <utility>
#include <type_traits>
#include <shared_mutex>
#include <mutex>
#include <vector>
#include <ranges>
#include <algorithm>

// threaded polices
template<typename T>
concept LockPolicy = requires(T m) {
    m.lock(); m.unlock(); m.lock_shared(); m.unlock_shared();
};

struct NullLockPolicy {
    constexpr void lock() const noexcept {}
    constexpr void unlock() const noexcept {}
    constexpr void lock_shared() const noexcept {}
    constexpr void unlock_shared() const noexcept {}
};

struct SharedMutexPolicy {
    mutable std::shared_mutex mtx;
    void lock() const { mtx.lock(); }
    void unlock() const { mtx.unlock(); }
    void lock_shared() const { mtx.lock_shared(); }
    void unlock_shared() const { mtx.unlock_shared(); }
};

struct DiscreteDecayPolicy {};
struct LazyTimeDecayPolicy {};

template<typename T>
concept DecayPolicy = std::same_as<T, DiscreteDecayPolicy> || std::same_as<T, LazyTimeDecayPolicy>;

template<typename T>
concept GraphNode = std::regular<T> && std::totally_ordered<T> && requires(T a) {
    { std::hash<T>{}(a) } -> std::convertible_to<std::size_t>;
};

// main template class
template<
    GraphNode NodeT = int,
    DecayPolicy Policy = LazyTimeDecayPolicy,
    bool Directed = false,
    LockPolicy SyncPolicy = NullLockPolicy
>
class HebbianDecayGraph {
public:
    struct NeighborWeight {
        NodeT node;
        double weight;
    };

private:
    struct LazyEdge {
        double weight = 0.0;
        double last_updated = 0.0;
    };

    using EdgeData = std::conditional_t<std::same_as<Policy, LazyTimeDecayPolicy>, LazyEdge, double>;
    using NeighborMap = std::flat_map<NodeT, EdgeData>;

    std::unordered_map<NodeT, NeighborMap> adj;
    [[no_unique_address]] SyncPolicy sync_mtx;

    double learning_rate;
    double decay_param;
    double prune_threshold;
    double max_weight;

    [[nodiscard]] constexpr double evalWeight(const EdgeData& edge, double current_time = 0.0) const noexcept {
        if constexpr (std::same_as<Policy, LazyTimeDecayPolicy>) {
            double dt = current_time - edge.last_updated;
            return (dt <= 0.0) ? edge.weight : edge.weight * std::exp(-decay_param * dt);
        } else {
            return edge;
        }
    }

    [[nodiscard]] double getWeightImpl(const NodeT& u, const NodeT& v, double current_time) const {
        std::shared_lock lock(sync_mtx);
        if (u == v) {
            return 0.0;
        }

        auto u_it = adj.find(u);
        if (u_it == adj.end()) {
            return 0.0;
        }

        const auto& neighbors = u_it->second;
        auto v_it = neighbors.find(v);
        if (v_it == neighbors.end()) {
            return 0.0;
        }

        double w = evalWeight(v_it->second, current_time);
        return (w < prune_threshold) ? 0.0 : w;
    }

    void updateSingleEdge(const NodeT& u, const NodeT& v, double strength, double current_time) {
        auto& neighbors = adj[u];
        auto [it, inserted] = neighbors.try_emplace(v, EdgeData{});

        double current_w = inserted ? 0.0 : evalWeight(it->second, current_time);
        if (current_w < prune_threshold) {
            current_w = 0.0;
        }

        double new_w = std::min(
            max_weight,
            current_w + learning_rate * strength * (max_weight - current_w)
        );

        if constexpr (std::same_as<Policy, LazyTimeDecayPolicy>) {
            it->second = LazyEdge{new_w, current_time};
        } else {
            it->second = new_w;
        }
    }

    [[nodiscard]] std::vector<NeighborWeight> getTopNeighborsImpl(
        const NodeT& u, std::size_t k, double current_time) const
    {
        std::shared_lock lock(sync_mtx);

        auto it = adj.find(u);
        if (it == adj.end() || k == 0) {
            return {};
        }

        const auto& neighbors = it->second;

        auto valid_neighbors_view = neighbors
            | std::views::transform([this, current_time](const auto& pair) {
                return NeighborWeight{ pair.first, evalWeight(pair.second, current_time) };
            })
            | std::views::filter([this](const NeighborWeight& nw) {
                return nw.weight >= prune_threshold;
            });

        std::vector<NeighborWeight> top_k(std::min(k, neighbors.size()));

        auto [in_end, out_end] = std::ranges::partial_sort_copy(
            valid_neighbors_view,
            top_k,
            std::ranges::greater{},
            &NeighborWeight::weight,
            &NeighborWeight::weight
        );

        top_k.erase(out_end, top_k.end());
        return top_k;
    }

public:
    constexpr HebbianDecayGraph(double lr = 0.15, double decay = 0.05, double threshold = 0.01, double max_w = 1.0) noexcept
        : learning_rate(lr), decay_param(decay), prune_threshold(threshold), max_weight(max_w) {}

    [[nodiscard]] double getWeight(const NodeT& u, const NodeT& v) const
        requires std::same_as<Policy, DiscreteDecayPolicy>
    {
        return getWeightImpl(u, v, 0.0);
    }

    [[nodiscard]] double getWeight(const NodeT& u, const NodeT& v, double current_time) const
        requires std::same_as<Policy, LazyTimeDecayPolicy>
    {
        return getWeightImpl(u, v, current_time);
    }

    [[nodiscard]] std::vector<NeighborWeight> getTopNeighbors(
        const NodeT& u, std::size_t k, double current_time) const
        requires std::same_as<Policy, LazyTimeDecayPolicy>
    {
        return getTopNeighborsImpl(u, k, current_time);
    }

    [[nodiscard]] std::vector<NeighborWeight> getTopNeighbors(
        const NodeT& u, std::size_t k) const
        requires std::same_as<Policy, DiscreteDecayPolicy>
    {
        return getTopNeighborsImpl(u, k, 0.0);
    }

    void coActivate(const NodeT& u, const NodeT& v, double current_time, double strength = 1.0)
        requires std::same_as<Policy, LazyTimeDecayPolicy>
    {
        if (u == v) return;
        std::unique_lock lock(sync_mtx);
        updateSingleEdge(u, v, strength, current_time);
        if constexpr (!Directed) updateSingleEdge(v, u, strength, current_time);
    }

    void coActivate(const NodeT& u, const NodeT& v, double strength = 1.0)
        requires std::same_as<Policy, DiscreteDecayPolicy>
    {
        if (u == v) return;
        std::unique_lock lock(sync_mtx);
        updateSingleEdge(u, v, strength, 0.0);
        if constexpr (!Directed) updateSingleEdge(v, u, strength, 0.0);
    }

    void stepDecay() requires std::same_as<Policy, DiscreteDecayPolicy> {
        std::unique_lock lock(sync_mtx);
        const double factor = 1.0 - decay_param;

        for (auto node_it = adj.begin(); node_it != adj.end(); ) {
            auto& neighbors = node_it->second;
            for (auto&& [neighbor, w] : neighbors) {
                w *= factor;
            }

            for (auto edge_it = neighbors.begin(); edge_it != neighbors.end(); ) {
                if (edge_it->second < prune_threshold) {
                    edge_it = neighbors.erase(edge_it);
                } else {
                    ++edge_it;
                }
            }

            if (neighbors.empty()) {
                node_it = adj.erase(node_it);
            } else {
                ++node_it;
            }
        }
    }

    void pruneAll(double current_time) requires std::same_as<Policy, LazyTimeDecayPolicy> {
        std::unique_lock lock(sync_mtx);
        std::erase_if(adj, [&](auto& node_pair) {
            std::erase_if(node_pair.second, [&](const auto& edge_pair) {
                return evalWeight(edge_pair.second, current_time) < prune_threshold;
            });
            return node_pair.second.empty();
        });
    }
};

/* an example
int main() {
    HebbianDecayGraph<std::string, LazyTimeDecayPolicy, false, SharedMutexPolicy> brain(0.3, 0.05);

    brain.coActivate("C++", "Performance", 1.0, 1.0);
    brain.coActivate("C++", "Templates",   1.2, 0.8);
    brain.coActivate("C++", "Ranges",      1.5, 0.9);
    brain.coActivate("C++", "Memory",      2.0, 0.6);
    brain.coActivate("C++", "OldLegacy",   0.0, 0.2); // Older and weaker connection

    // Retrieve the top 3 strongest associations for "C++" at time t = 3.0s
    // Additional std::views can be composed directly on the result!
    auto top3 = brain.getTopNeighbors("C++", 3, 3.0);

    std::cout << "Top 3 associations for 'C++' at t=3.0s:\n";
    for (const auto& [neighbor, weight] : top3) {
        std::cout << "  -> " << neighbor << " (strength: " << weight << ")\n";
    }

    // Example of composition with an additional std::views on the caller side:
    std::cout << "\nNames of the top 2 neighbors only:\n";
    for (const auto& name : brain.getTopNeighbors("C++", 2, 3.0) | std::views::transform(&decltype(brain)::NeighborWeight::node)) {
        std::cout << "  * " << name << '\n';
    }

    return 0;
}
*/

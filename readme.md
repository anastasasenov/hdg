## Hebbian Decay Graph (HDG)

[![C++23](https://shields.io)](https://cppreference.com)
[![License: MIT](https://shields.io)](https://opensource.org)
[![Header-Only](https://shields.io)]()
[![AI Assisted](https://shields.io)]()

An experimental, high-performance, zero-overhead, header-only implementation of a Hebbian Decay Graph (HDG). Designed using Policy-Based Design, C++20/23 Concepts, std::flat_map for optimal CPU cache locality, and std::ranges for lazy query pipelines.


### Overview

Traditional static knowledge graphs treat relationships as permanent binary facts or fixed weights. In contrast, biological neural networks and adaptive cognitive agents require memory structures that learn from co-occurrence and forget irrelevant associations over time.

A Hebbian Decay Graph (HDG) is a dynamic, weighted graph structure G = (V, E, W, t) inspired by neurobiological synaptic plasticity. Unlike static graphs, edges in an HDG evolve autonomously over time:
* Potentiation (Strengthening): When two nodes u and v co-activate, the synaptic weight w_{uv} between them increases.
* Depression / Forgetting (Decay): In the absence of co-activation, edge weights decay exponentially toward zero over time or discrete simulation ticks.
* Structural Plasticity (Pruning): Edges whose weights fall below a critical threshold theta are automatically pruned, keeping the graph sparse and bounded in memory.


### Purposes

* Cognitive & Episodic Memory Architectures for AI agents (short-term vs. long-term associative memory).
* Real-Time Recommendation & Co-occurrence Engines where recent user interactions outweigh stale historical trends.
* Spiking Neural Networks (SNNs) and neuromorphic simulations.
* Dynamic Knowledge Graphs with temporal relevance decay.


### Architecture

Hebbian Decay Graph leverages modern C++20/23 features to achieve zero-cost abstractions:

* Cache-Friendly Adjacency: std::flat_map<NodeT, EdgeData> ; Stores neighbor keys and edge weights in contiguous std::vector arrays, eliminating pointer chasing and maximizing L1/L2 cache hits.
* Zero-Byte Lock Policy: [[no_unique_address]] + LockPolicy Concept; NullLockPolicy compiles down to zero instructions and occupies 0 bytes of object memory. SharedMutexPolicy enables concurrent Readers-Writer access via std::shared_mutex.
* Compile-Time Method Gating: requires Clauses & if constexpr; Prevents calling stepDecay() on a LazyTimeDecayPolicy graph (or pruneAll(t) on a DiscreteDecayPolicy graph) at compile time.
* Minimal Memory Footprint: std::conditional_t; DiscreteDecayPolicy stores only double (8 bytes/edge); LazyTimeDecayPolicy stores {weight, timestamp} (16 bytes/edge).
* Zero-Allocation Top-K Queries; std::views + std::ranges::partial_sort_copy; Lazily evaluates decay, filters expired edges on the fly, and extracts the top-$K$ strongest associations in $O(N \log K)$ time.


### Prerequisites

* A C++23 compliant compiler with <flat_map> support:
  - GCC 15+
  - Clang 18+ (with -stdlib=libc++)
  - MSVC 19.40+ (Visual Studio 2022 17.10)
* CMake 3.25+


### Quick Start

    #include "HebbianDecayGraph.hpp"
    #include <iostream>
    #include <string>

    int main() {
        // Configure a thread-safe, undirected, continuous-time associative graph
        HebbianDecayGraph<
            std::string,          // Node ID type
            LazyTimeDecayPolicy,  // O(1) continuous exponential decay
            false,                // Undirected graph
            SharedMutexPolicy     // Thread-safe (Readers-Writer lock)
        > memory_graph(
            0.25, // learning_rate (eta)
            0.05, // decay_constant (lambda)
            0.01, // prune_threshold (theta)
            1.0   // max_weight (W_max)
        );

        // Co-activate concepts at specific timestamps (in seconds)
        memory_graph.coActivate("C++23", "flat_map", 0.0, 1.0);
        memory_graph.coActivate("C++23", "Ranges",   1.0, 0.9);
        memory_graph.coActivate("C++23", "Concepts", 2.0, 0.8);
        memory_graph.coActivate("C++23", "C++98",    0.0, 0.2); // Weak & old

        // Query Top-2 strongest associations at t = 5.0s
        auto top_associations = memory_graph.getTopNeighbors("C++23", 2, 5.0);

        for (const auto& [concept_name, weight] : top_associations) {
            std::cout << concept_name << " -> strength: " << weight << '\n';
        }

        // Periodically garbage-collect expired edges from memory
        memory_graph.pruneAll(100.0);

        return 0;
    }


### Building

Build & Run Benchmarks (Release Mode)

    cmake -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j
    ./build/hebbian_benchmark


### Tests

    cmake -B build-tsan -DENABLE_TSAN=ON -DENABLE_BENCHMARKS=OFF
    cmake --build build-tsan -j
    ctest --test-dir build-tsan --output-on-failure


### Performance

Representative benchmarks on a modern x86_64 CPU (1,000 nodes, -O3):

    Operation                           Policy Configuration    Latency Throughput

    coActivate (Write)                  Discrete + NullLock     ~62 ns  ~16.1 Mops/s
    coActivate (Write + exp())          LazyTime + NullLock     ~76 ns  ~13.2 Mops/s
    getTopNeighbors(k=10)               LazyTime + NullLock     ~530 ns ~1.9 Mops/s
    getTopNeighbors(k=10) (8 Threads)   LazyTime + SharedMutex  ~88 ns  ~11.3 Mops/s


#include <gtest/gtest.h>
#include <cmath>
#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <random>
#include <type_traits>

#include "HebbianDecayGraph.hpp"

// floating-point comparisons
constexpr double EPSILON = 1e-6;

// ============================================================================
// 1. COMPILE-TIME TESTS (Static Asserts for Concepts & Zero-Overhead)
// ============================================================================

TEST(HebbianGraphCompileTimeTest, ZeroOverheadVerification) {
    using SingleThreadGraph = HebbianDecayGraph<int, DiscreteDecayPolicy, false, NullLockPolicy>;
    using MultiThreadGraph  = HebbianDecayGraph<int, DiscreteDecayPolicy, false, SharedMutexPolicy>;

    EXPECT_LT(sizeof(SingleThreadGraph), sizeof(MultiThreadGraph));
}

template<typename Graph>
concept HasStepDecay = requires(Graph g) { g.stepDecay(); };

template<typename Graph>
concept HasPruneAll = requires(Graph g) { g.pruneAll(1.0); };

TEST(HebbianGraphCompileTimeTest, PolicyMethodConstraints) {
    using DiscreteGraph = HebbianDecayGraph<int, DiscreteDecayPolicy>;
    using LazyGraph     = HebbianDecayGraph<int, LazyTimeDecayPolicy>;

    static_assert(HasStepDecay<DiscreteGraph>, "DiscreteGraph must have stepDecay()");
    static_assert(!HasPruneAll<DiscreteGraph>, "DiscreteGraph must NOT have pruneAll()");

    static_assert(HasPruneAll<LazyGraph>, "LazyGraph must have pruneAll()");
    static_assert(!HasStepDecay<LazyGraph>, "LazyGraph must NOT have stepDecay()");
}

TEST(HebbianGraphDiscreteTest, HebbianLearningAndSaturation) {
    // lr = 0.5, decay = 0.1, threshold = 0.01, max_w = 1.0
    HebbianDecayGraph<int, DiscreteDecayPolicy> graph(0.5, 0.1, 0.01, 1.0);

    // First activation: 0 + 0.5 * 1.0 * (1.0 - 0) = 0.5
    graph.coActivate(1, 2);
    EXPECT_NEAR(graph.getWeight(1, 2), 0.5, EPSILON);
    EXPECT_NEAR(graph.getWeight(2, 1), 0.5, EPSILON); // Undirected

    // Second activation: 0.5 + 0.5 * 1.0 * (1.0 - 0.5) = 0.75
    graph.coActivate(1, 2);
    EXPECT_NEAR(graph.getWeight(1, 2), 0.75, EPSILON);

    // Saturation check (multiple activations must not exceed max_weight = 1.0)
    for (int i = 0; i < 50; ++i) {
        graph.coActivate(1, 2);
    }
    EXPECT_LE(graph.getWeight(1, 2), 1.0);
    EXPECT_NEAR(graph.getWeight(1, 2), 1.0, EPSILON);
}

TEST(HebbianGraphDiscreteTest, StepDecayAndPruning) {
    // lr = 0.5, decay = 0.5 (halves at each step), threshold = 0.1
    HebbianDecayGraph<int, DiscreteDecayPolicy> graph(0.5, 0.5, 0.1);

    graph.coActivate(1, 2); // w = 0.5
    EXPECT_NEAR(graph.getWeight(1, 2), 0.5, EPSILON);

    graph.stepDecay(); // w = 0.5 * (1 - 0.5) = 0.25
    EXPECT_NEAR(graph.getWeight(1, 2), 0.25, EPSILON);

    graph.stepDecay(); // w = 0.25 * 0.5 = 0.125
    EXPECT_NEAR(graph.getWeight(1, 2), 0.125, EPSILON);

    graph.stepDecay(); // w = 0.125 * 0.5 = 0.0625 < threshold (0.1) -> pruned!
    EXPECT_DOUBLE_EQ(graph.getWeight(1, 2), 0.0);
}

TEST(HebbianGraphDiscreteTest, DirectedGraphBehavior) {
    HebbianDecayGraph<int, DiscreteDecayPolicy, true> directed_graph(0.4, 0.1);

    directed_graph.coActivate(10, 20);
    EXPECT_NEAR(directed_graph.getWeight(10, 20), 0.4, EPSILON);
    EXPECT_DOUBLE_EQ(directed_graph.getWeight(20, 10), 0.0); // Reverse edge does not exist
}

TEST(HebbianGraphDiscreteTest, SelfLoopsAreIgnored) {
    HebbianDecayGraph<int, DiscreteDecayPolicy> graph;
    graph.coActivate(5, 5);
    EXPECT_DOUBLE_EQ(graph.getWeight(5, 5), 0.0);
}

TEST(HebbianGraphLazyTest, ExponentialTimeDecayFormula) {
    // lr = 0.5, lambda = 0.2, threshold = 0.01
    HebbianDecayGraph<int, LazyTimeDecayPolicy> graph(0.5, 0.2, 0.01);

    graph.coActivate(1, 2, 0.0); // t = 0.0 -> w = 0.5
    EXPECT_NEAR(graph.getWeight(1, 2, 0.0), 0.5, EPSILON);

    // Check after dt = 5.0 seconds: w(5) = 0.5 * e^(-0.2 * 5.0) = 0.5 * e^(-1)
    double expected_t5 = 0.5 * std::exp(-1.0);
    EXPECT_NEAR(graph.getWeight(1, 2, 5.0), expected_t5, EPSILON);

    // New activation at t = 5.0: w_new = expected_t5 + 0.5 * (1.0 - expected_t5)
    graph.coActivate(1, 2, 5.0);
    double expected_after_reactivate = expected_t5 + 0.5 * (1.0 - expected_t5);
    EXPECT_NEAR(graph.getWeight(1, 2, 5.0), expected_after_reactivate, EPSILON);
}

TEST(HebbianGraphLazyTest, LazyExpirationAndPruneAll) {
    HebbianDecayGraph<std::string, LazyTimeDecayPolicy> graph(0.5, 1.0, 0.05);

    graph.coActivate("A", "B", 0.0); // w = 0.5
    graph.coActivate("A", "C", 5.0); // w = 0.5 at t = 5.0

    // At t = 5.0: A-B is 0.5 * e^(-5) = 0.00336 < 0.05 (expired!)
    EXPECT_DOUBLE_EQ(graph.getWeight("A", "B", 5.0), 0.0);
    // A-C is newly activated -> 0.5
    EXPECT_NEAR(graph.getWeight("A", "C", 5.0), 0.5, EPSILON);

    // Prune expired entries at t = 5.0 (A-B is physically removed, A-C remains)
    graph.pruneAll(5.0);
    EXPECT_NEAR(graph.getWeight("A", "C", 5.0), 0.5, EPSILON);
}

TEST(HebbianGraphRangesTest, TopKNeighborsOrderingAndFiltering) {
    HebbianDecayGraph<std::string, LazyTimeDecayPolicy> graph(0.5, 0.1, 0.05);

    // Activate various neighbors with different strengths at t = 0
    graph.coActivate("Center", "Weak",   0.0, 0.2); // w = 0.1
    graph.coActivate("Center", "Medium", 0.0, 0.6); // w = 0.3
    graph.coActivate("Center", "Strong", 0.0, 1.0); // w = 0.5
    graph.coActivate("Center", "Super",  0.0, 1.8); // w = 0.9

    // Request top 2 at t = 0.0
    auto top2 = graph.getTopNeighbors("Center", 2, 0.0);
    ASSERT_EQ(top2.size(), 2);
    EXPECT_EQ(top2[0].node, "Super");
    EXPECT_NEAR(top2[0].weight, 0.9, EPSILON);
    EXPECT_EQ(top2[1].node, "Strong");
    EXPECT_NEAR(top2[1].weight, 0.5, EPSILON);

    // Check when K exceeds the number of valid neighbors
    // At t = 10.0: Weak (0.1 * e^-1 = 0.0367 < 0.05) has fallen below threshold!
    // Only 3 valid neighbors should remain, even though top 10 is requested.
    auto valid_at_t10 = graph.getTopNeighbors("Center", 10, 10.0);
    ASSERT_EQ(valid_at_t10.size(), 3);
    EXPECT_EQ(valid_at_t10[0].node, "Super");
    EXPECT_EQ(valid_at_t10[1].node, "Medium");
    EXPECT_EQ(valid_at_t10[2].node, "Strong");
}

TEST(HebbianGraphRangesTest, TopKEdgeCases) {
    HebbianDecayGraph<int, DiscreteDecayPolicy> graph;
    graph.coActivate(1, 2);

    // Non-existent node
    EXPECT_TRUE(graph.getTopNeighbors(999, 5).empty());

    // K = 0
    EXPECT_TRUE(graph.getTopNeighbors(1, 0).empty());
}

TEST(HebbianGraphConcurrencyTest, ParallelReadersAndWritersDiscrete) {
    HebbianDecayGraph<int, DiscreteDecayPolicy, false, SharedMutexPolicy> graph(0.1, 0.01, 0.001, 1.0);
    
    constexpr int NUM_WRITERS = 4;
    constexpr int NUM_READERS = 4;
    constexpr int OPS_PER_THREAD = 2000;
    constexpr int NUM_NODES = 20;

    std::atomic<bool> stop_readers{false};
    std::atomic<int> total_reads{0};

    std::vector<std::jthread> threads;

    // 1. Start reader threads that continuously call getWeight and getTopNeighbors
    for (int r = 0; r < NUM_READERS; ++r) {
        threads.emplace_back([&]() {
            std::mt19937 rng(std::random_device{}());
            std::uniform_int_distribution<int> dist(0, NUM_NODES - 1);

            while (!stop_readers.load(std::memory_order_acquire)) {
                int u = dist(rng);
                int v = dist(rng);
                
                double w = graph.getWeight(u, v);
                EXPECT_GE(w, 0.0);
                EXPECT_LE(w, 1.0);

                auto top = graph.getTopNeighbors(u, 3);
                // Verify that the returned list is always correctly sorted (no torn reads)
                for (size_t i = 1; i < top.size(); ++i) {
                    EXPECT_GE(top[i - 1].weight, top[i].weight);
                }

                total_reads.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    // 2. Start writer threads that concurrently activate nodes and trigger stepDecay
    std::vector<std::jthread> writers;
    for (int w = 0; w < NUM_WRITERS; ++w) {
        writers.emplace_back([&, w]() {
            std::mt19937 rng(w + 100);
            std::uniform_int_distribution<int> dist(0, NUM_NODES - 1);

            for (int i = 0; i < OPS_PER_THREAD; ++i) {
                int u = dist(rng);
                int v = dist(rng);
                graph.coActivate(u, v, 0.5);

                // Every 50 operations, one thread triggers global decay
                if (w == 0 && i % 50 == 0) {
                    graph.stepDecay();
                }
            }
        });
    }

    // Wait for writers to finish
    writers.clear();
    
    // Stop readers
    stop_readers.store(true, std::memory_order_release);
    threads.clear();

    EXPECT_GT(total_reads.load(), 0);
}

TEST(HebbianGraphConcurrencyTest, ParallelLazyTimeUpdatesAndPruning) {
    HebbianDecayGraph<int, LazyTimeDecayPolicy, true, SharedMutexPolicy> graph(0.2, 0.05, 0.01, 1.0);
    constexpr int NUM_THREADS = 8;
    constexpr int ITERATIONS = 1500;
    
    std::vector<std::jthread> workers; // Fixed: added missing angle brackets for std::vector
    
    for (int t = 0; t < NUM_THREADS; ++t) {
        workers.emplace_back([t, &graph]() { // Fixed: corrected lambda capture syntax
            for (int i = 0; i < ITERATIONS; ++i) {
                double sim_time = static_cast<double>(i) * 0.1; // Fixed: added type argument to static_cast
                int u = (t + i) % 15;
                int v = (t * 2 + i) % 15;
                if (i % 3 == 0) {
                    graph.coActivate(u, v, sim_time);
                } else if (i % 3 == 1) {
                    auto top = graph.getTopNeighbors(u, 5, sim_time);
                    EXPECT_LE(top.size(), 5);
                } else if (t == 0 && i % 90 == 0) {
                    graph.pruneAll(sim_time);
                }
            }
        });
    }
    workers.clear();
    
    // Final check after stress test
    graph.pruneAll(1000.0);
    EXPECT_TRUE(graph.getTopNeighbors(0, 5, 1000.0).empty());
}

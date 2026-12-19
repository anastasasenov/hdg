#include <iostream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <flat_map>
#include <concepts>
#include <cmath>
#include <utility>
#include <type_traits>
#include <shared_mutex>
#include <mutex>
#include <thread>
#include <ranges>
#include <algorithm>
#include <chrono>
#include <random>

#include "HebbianDecayGraph.hpp"

// Prevents the compiler from optimizing away the result (analogous to benchmark::DoNotOptimize)
template <typename T>
inline void doNotOptimize(T const& value) {
    asm volatile("" : : "r,m"(value) : "memory");
}

struct BenchResult {
    std::string benchmark_name;
    std::string config;
    std::size_t operations;
    double total_ms;
    double ns_per_op;
    double mops_per_sec; // Million operations per second
};

class AsciiTablePrinter {
public:
    static void print(const std::string& title, const std::vector<BenchResult>& results) {
        const std::vector<int> widths = {34, 24, 12, 13, 13, 14};
        const std::vector<std::string> headers = {
            "Benchmark", "Configuration", "Operations", "Total (ms)", "Latency (ns)", "Throughput"
        };

        auto printBorder = [&](char left, char mid, char right, char fill = '-') {
            std::cout << left;
            for (size_t i = 0; i < widths.size(); ++i) {
                std::cout << std::string(widths[i] + 2, fill);
                std::cout << (i == widths.size() - 1 ? right : mid);
            }
            std::cout << '\n';
        };

        std::cout << "\n=== " << title << " ===\n";
        printBorder('+', '+', '+', '=');

        // Header
        std::cout << "|";
        for (size_t i = 0; i < headers.size(); ++i) {
            std::cout << " " << std::left << std::setw(widths[i]) << headers[i] << " |";
        }
        std::cout << '\n';
        printBorder('+', '+', '+', '=');

        // Rows
        for (const auto& r : results) {
            std::ostringstream ops_ss, ms_ss, ns_ss, thr_ss;
            ops_ss << r.operations;
            ms_ss  << std::fixed << std::setprecision(2) << r.total_ms;
            ns_ss  << std::fixed << std::setprecision(1) << r.ns_per_op << " ns";
            thr_ss << std::fixed << std::setprecision(2) << r.mops_per_sec << " Mops/s";

            std::cout << "| " << std::left  << std::setw(widths[0]) << r.benchmark_name
                      << " | " << std::left  << std::setw(widths[1]) << r.config
                      << " | " << std::right << std::setw(widths[2]) << ops_ss.str()
                      << " | " << std::right << std::setw(widths[3]) << ms_ss.str()
                      << " | " << std::right << std::setw(widths[4]) << ns_ss.str()
                      << " | " << std::right << std::setw(widths[5]) << thr_ss.str()
                      << " |\n";
        }
        printBorder('+', '+', '+', '-');
    }
};

template<typename Func>
BenchResult runBench(const std::string& name, const std::string& cfg, std::size_t ops, Func&& fn) {
    auto start = std::chrono::high_resolution_clock::now();
    fn();
    auto end = std::chrono::high_resolution_clock::now();

    double total_ns = std::chrono::duration<double, std::nano>(end - start).count();
    double total_ms = total_ns / 1e6;
    double ns_per_op = total_ns / static_cast<double>(ops);
    double mops = (static_cast<double>(ops) / (total_ns / 1e9)) / 1e6;

    return BenchResult{name, cfg, ops, total_ms, ns_per_op, mops};
}

// scenarios
int main() {
    constexpr int NUM_NODES = 1'000;
    constexpr std::size_t OPS = 200'000;
    
    // Pre-generate random pairs (u, v) to avoid measuring RNG speed
    std::vector<std::pair<int, int>> pairs(OPS);
    std::mt19937 rng(42);
    std::uniform_int_distribution dist(0, NUM_NODES - 1);
    for (auto& p : pairs) {
        p = {dist(rng), dist(rng)};
    }

    std::vector<BenchResult> single_thread_results;

    // ------------------------------------------------------------------------
    // GROUP 1: Single-threaded operations (Discrete vs Lazy + Lock Overhead)
    // ------------------------------------------------------------------------
    
    // 1. Discrete + NullLock
    {
        HebbianDecayGraph<int, DiscreteDecayPolicy, false, NullLockPolicy> g(0.1, 0.01);
        //g.reserveNodes(NUM_NODES);
        single_thread_results.push_back(runBench(
            "coActivate (Write)", "Discrete + NullLock", OPS, [&] {
                for (const auto& [u, v] : pairs) g.coActivate(u, v);
            }
        ));
        single_thread_results.push_back(runBench(
            "getTopNeighbors (k=10, Views)", "Discrete + NullLock", 50'000, [&] {
                for (std::size_t i = 0; i < 50'000; ++i) {
                    auto res = g.getTopNeighbors(pairs[i].first, 10);
                    doNotOptimize(res);
                }
            }
        ));
        single_thread_results.push_back(runBench(
            "stepDecay (Full Graph Scan)", "Discrete + flat_map", 500, [&] {
                for (int i = 0; i < 500; ++i) g.stepDecay();
            }
        ));
    }

    // 2. Lazy Time + NullLock
    {
        HebbianDecayGraph<int, LazyTimeDecayPolicy, false, NullLockPolicy> g(0.1, 0.01);
        //g.reserveNodes(NUM_NODES);
        single_thread_results.push_back(runBench(
            "coActivate (Write + exp())", "LazyTime + NullLock", OPS, [&] {
                double t = 0.0;
                for (const auto& [u, v] : pairs) {
                    g.coActivate(u, v, t);
                    t += 0.001;
                }
            }
        ));
        single_thread_results.push_back(runBench(
            "getTopNeighbors (k=10, Views)", "LazyTime + NullLock", 50'000, [&] {
                for (std::size_t i = 0; i < 50'000; ++i) {
                    auto res = g.getTopNeighbors(pairs[i].first, 10, 250.0);
                    doNotOptimize(res);
                }
            }
        ));
    }

    // 3. Lazy Time + SharedMutex (measuring uncontended mutex cost with 1 thread)
    {
        HebbianDecayGraph<int, LazyTimeDecayPolicy, false, SharedMutexPolicy> g(0.1, 0.01);
        //g.reserveNodes(NUM_NODES);
        single_thread_results.push_back(runBench(
            "coActivate (Write)", "LazyTime + SharedMutex", OPS, [&] {
                double t = 0.0;
                for (const auto& [u, v] : pairs) {
                    g.coActivate(u, v, t);
                    t += 0.001;
                }
            }
        ));
        single_thread_results.push_back(runBench(
            "getTopNeighbors (Shared Lock)", "LazyTime + SharedMutex", 50'000, [&] {
                for (std::size_t i = 0; i < 50'000; ++i) {
                    auto res = g.getTopNeighbors(pairs[i].first, 10, 250.0);
                    doNotOptimize(res);
                }
            }
        ));
    }

    AsciiTablePrinter::print("SINGLE-THREAD PERFORMANCE (1,000 Nodes, std::flat_map)", single_thread_results);

    // ------------------------------------------------------------------------
    // GROUP 2: Multi-threaded performance (8 threads: Readers vs Writers)
    // ------------------------------------------------------------------------
    std::vector<BenchResult> multithread_results;
    HebbianDecayGraph<int, LazyTimeDecayPolicy, false, SharedMutexPolicy> mt_graph(0.1, 0.01);
    //mt_graph.reserveNodes(NUM_NODES);
    
    // First, warm up the graph with initial connections
    for (std::size_t i = 0; i < 50'000; ++i) {
        mt_graph.coActivate(pairs[i].first, pairs[i].second, 1.0);
    }

    // Scenario A: 8 threads read-only in parallel (Read-Heavy / std::shared_lock scaling)
    constexpr std::size_t MT_READ_OPS = 400'000;
    multithread_results.push_back(runBench(
        "8 Threads Parallel Read (Top-10)", "100% Readers (shared)", MT_READ_OPS, [&] {
            std::vector<std::jthread> pool;
            const std::size_t per_thread = MT_READ_OPS / 8;
            for (int t = 0; t < 8; ++t) {
                pool.emplace_back([&, t] {
                    std::size_t offset = t * per_thread;
                    for (std::size_t i = 0; i < per_thread; ++i) {
                        auto res = mt_graph.getTopNeighbors(pairs[(offset + i) % OPS].first, 10, 5.0);
                        doNotOptimize(res);
                    }
                });
            }
        }
    ));

    // Scenario B: Mixed workload (6 readers + 2 writers)
    constexpr std::size_t MT_MIXED_OPS = 320'000;
    multithread_results.push_back(runBench(
        "8 Threads Mixed (75% R / 25% W)", "6 Readers + 2 Writers", MT_MIXED_OPS, [&] {
            std::vector<std::jthread> pool;
            const std::size_t per_thread = MT_MIXED_OPS / 8;
            
            // 6 Readers
            for (int t = 0; t < 6; ++t) {
                pool.emplace_back([&, t] {
                    std::size_t offset = t * per_thread;
                    for (std::size_t i = 0; i < per_thread; ++i) {
                        auto res = mt_graph.getTopNeighbors(pairs[(offset + i) % OPS].first, 10, 5.0);
                        doNotOptimize(res);
                    }
                });
            }
            
            // 2 Writers
            for (int t = 6; t < 8; ++t) {
                pool.emplace_back([&, t] {
                    std::size_t offset = t * per_thread;
                    for (std::size_t i = 0; i < per_thread; ++i) {
                        const auto& p = pairs[(offset + i) % OPS];
                        mt_graph.coActivate(p.first, p.second, 5.0 + i * 0.0001);
                    }
                });
            }
        }
    ));

    AsciiTablePrinter::print("MULTI-THREAD SCALABILITY (8 Hardware Threads)", multithread_results);

    return 0;
}


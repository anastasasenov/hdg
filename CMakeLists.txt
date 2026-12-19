cmake_minimum_required(VERSION 3.25)

project(HebbianDecayGraph
    VERSION 1.0.0
    DESCRIPTION "Hebbian Decay Graph"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(ENABLE_TESTS "Build unit tests using GoogleTest" ON)
option(ENABLE_BENCHMARKS "Build performance benchmarks" ON)
option(ENABLE_TSAN "Enable ThreadSanitizer for concurrency testing" OFF)
option(ENABLE_ASAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

add_library(hebbian_graph INTERFACE)
add_library(Hebbian::Graph ALIAS hebbian_graph)

target_include_directories(hebbian_graph INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_compile_features(hebbian_graph INTERFACE cxx_std_23)

find_package(Threads REQUIRED)
target_link_libraries(hebbian_graph INTERFACE Threads::Threads)

if(MSVC)
    target_compile_options(hebbian_graph INTERFACE /W4 /permissive-)
else()
    target_compile_options(hebbian_graph INTERFACE -Wall -Wextra -Wpedantic)
endif()

if(ENABLE_TSAN AND ENABLE_ASAN)
    message(FATAL_ERROR "ThreadSanitizer (TSAN) and AddressSanitizer (ASAN) cannot be enabled simultaneously.")
endif()

set(SANITIZER_FLAGS "")
if(ENABLE_TSAN)
    message(STATUS "ThreadSanitizer (TSan) enabled")
    list(APPEND SANITIZER_FLAGS -fsanitize=thread -g -O1)
elseif(ENABLE_ASAN)
    message(STATUS "AddressSanitizer (ASan) + UBSan enabled")
    list(APPEND SANITIZER_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer -g -O1)
endif()

if(ENABLE_TESTS)
    include(FetchContent)
    #FetchContent_Declare(
    #    googletest
    #    GIT_REPOSITORY https://github.com/google/googletest.git
    #    GIT_TAG        v1.14.0  # Or another release tag/commit hash
    #)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )

    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    enable_testing()

    add_executable(hebbian_tests tests/test_hebbian_graph.cpp)
    target_link_libraries(hebbian_tests PRIVATE
        Hebbian::Graph
        GTest::gtest_main
    )

    if(SANITIZER_FLAGS)
        target_compile_options(hebbian_tests PRIVATE ${SANITIZER_FLAGS})
        target_link_options(hebbian_tests PRIVATE ${SANITIZER_FLAGS})
    endif()

    include(GoogleTest)
    gtest_discover_tests(hebbian_tests)
endif()

if(ENABLE_BENCHMARKS)
    add_executable(hebbian_benchmark benchmarks/benchmark_hebbian.cpp)
    target_link_libraries(hebbian_benchmark PRIVATE Hebbian::Graph)

    if(NOT MSVC)
        target_compile_options(hebbian_benchmark PRIVATE -O3 -march=native)
    else()
        target_compile_options(hebbian_benchmark PRIVATE /O2 /arch:AVX2)
    endif()
endif()

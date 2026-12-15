/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Amazon.com, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils/neuron_load.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace std::chrono_literals;

TEST(NeuronLoadTest, ParseCoreListTakesRangesAndSingleCores) {
    EXPECT_EQ(parseCoreList(""), std::vector<int>{});
    EXPECT_EQ(parseCoreList("3"), std::vector<int>{3});
    EXPECT_EQ(parseCoreList("0-3,6"), (std::vector<int>{0, 1, 2, 3, 6}));
    EXPECT_EQ(parseCoreList("1,,2"), (std::vector<int>{1, 2}));
}

TEST(NeuronLoadTest, ParseCoreListRejectsMalformedEntries) {
    for (const char *bad : {"x", "0-y", "3x", "-1", "5-3", "0-99999"}) {
        EXPECT_THROW((void)parseCoreList(bad), std::invalid_argument) << bad;
    }
}

TEST(NeuronLoadTest, NeffHbmBytesPrefersTheOverrideThenTheJson) {
    const auto dir = std::filesystem::temp_directory_path() /
        ("nixlbench_neuron_load_test_" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    const std::string neff = (dir / "load.neff").string();

    EXPECT_EQ(neuronNeffHbmBytes(neff, 0), 0.0);
    EXPECT_EQ(neuronNeffHbmBytes(neff, 4096), 4096.0);
    std::ofstream(neff + ".json") << R"({"no_dce": true, "hbm_bytes": 268697600, "tile": 2048})";
    EXPECT_EQ(neuronNeffHbmBytes(neff, 0), 268697600.0);
    EXPECT_EQ(neuronNeffHbmBytes(neff, 4096), 4096.0);
    std::ofstream(neff + ".json") << R"({"mode": "read"})";
    EXPECT_EQ(neuronNeffHbmBytes(neff, 0), 0.0);

    std::filesystem::remove_all(dir);
}

TEST(ExecLoopsTest, RecordsEveryCallOfEveryThreadUntilStop) {
    std::atomic<int> calls[3] = {};
    execLoops loops;
    loops.start(3, [&calls](size_t i) {
        calls[i].fetch_add(1, std::memory_order_relaxed);
        std::this_thread::sleep_for(200us);
        return true;
    });
    std::this_thread::sleep_for(50ms);
    const auto samples = loops.stop();
    EXPECT_FALSE(loops.failed());
    ASSERT_EQ(samples.size(), 3u);
    for (size_t i = 0; i < samples.size(); ++i) {
        ASSERT_GT(samples[i].size(), 10u);
        EXPECT_EQ(samples[i].size(), static_cast<size_t>(calls[i].load()));
        for (size_t k = 1; k < samples[i].size(); ++k) {
            EXPECT_LE(samples[i][k - 1].endNs, samples[i][k].startNs);
        }
    }
    const auto us = durationsUs(samples[0], samples[0][2].startNs, samples[0][5].endNs);
    ASSERT_EQ(us.size(), 4u);
    for (const double d : us) {
        EXPECT_GE(d, 200.0);
    }
}

TEST(ExecLoopsTest, AFailedCallStopsOnlyItsThread) {
    execLoops loops;
    loops.start(2, [](size_t i) {
        std::this_thread::sleep_for(100us);
        return i == 0;
    });
    std::this_thread::sleep_for(20ms);
    EXPECT_TRUE(loops.failed());
    const auto samples = loops.stop();
    ASSERT_EQ(samples.size(), 2u);
    EXPECT_GT(samples[0].size(), 0u);
    EXPECT_EQ(samples[1].size(), 0u);
}

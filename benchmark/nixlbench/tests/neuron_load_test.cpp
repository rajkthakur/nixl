/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Amazon.com, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils/neuron_load.h"

#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

TEST(NeuronLoadTest, ParseCoreListTakesRangesAndSingleCores) {
    EXPECT_EQ(parseCoreList(""), std::vector<int>{});
    EXPECT_EQ(parseCoreList("3"), std::vector<int>{3});
    EXPECT_EQ(parseCoreList("0-3,6"), (std::vector<int>{0, 1, 2, 3, 6}));
    EXPECT_EQ(parseCoreList("0-7"), (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7}));
}

TEST(NeuronLoadTest, ParseCoreListRejectsGarbage) {
    EXPECT_THROW(parseCoreList("x"), std::invalid_argument);
    EXPECT_THROW(parseCoreList("0-y"), std::invalid_argument);
}

TEST(NeuronLoadTest, NeffHbmBytesPrefersTheOverrideThenTheJson) {
    const auto dir = std::filesystem::temp_directory_path() / "nixlbench_neuron_load_test";
    std::filesystem::create_directories(dir);
    const std::string neff = (dir / "load.neff").string();

    std::filesystem::remove(neff + ".json");
    EXPECT_EQ(neuronNeffHbmBytes(neff, 0), 0.0); // no JSON: unknown
    EXPECT_EQ(neuronNeffHbmBytes(neff, 4096), 4096.0);

    // The temporary stream closes the file at the end of the statement.
    std::ofstream(neff + ".json") << R"({"no_dce": true, "hbm_bytes": 268697600, "tile": 2048})";
    EXPECT_EQ(neuronNeffHbmBytes(neff, 0), 268697600.0);
    EXPECT_EQ(neuronNeffHbmBytes(neff, 4096), 4096.0);

    std::ofstream(neff + ".json") << R"({"mode": "read"})";
    EXPECT_EQ(neuronNeffHbmBytes(neff, 0), 0.0);

    std::filesystem::remove_all(dir);
}

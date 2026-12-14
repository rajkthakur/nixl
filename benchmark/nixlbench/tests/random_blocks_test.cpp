/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Amazon.com, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils/utils.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <random>
#include <set>
#include <utility>
#include <vector>

namespace {

bool
distinct(std::vector<size_t>::const_iterator first, std::vector<size_t>::const_iterator last) {
    return std::set<size_t>(first, last).size() == size_t(last - first);
}

} // namespace

TEST(RandomBlockIndicesTest, DrawsDistinctBlocksFromTheWholeBuffer) {
    std::mt19937_64 rng(42);
    const auto blocks = xferBenchUtils::randomBlockIndices(1024, 64, rng);
    ASSERT_EQ(blocks.size(), 64u);
    EXPECT_TRUE(distinct(blocks.begin(), blocks.end()));
    EXPECT_LT(*std::max_element(blocks.begin(), blocks.end()), 1024u);
    EXPECT_GE(*std::max_element(blocks.begin(), blocks.end()), 64u);
}

TEST(RandomBlockIndicesTest, SameSeedRepeatsTheDraw) {
    std::mt19937_64 a(7), b(7), c(8);
    const auto first = xferBenchUtils::randomBlockIndices(4096, 128, a);
    EXPECT_EQ(first, xferBenchUtils::randomBlockIndices(4096, 128, b));
    EXPECT_NE(first, xferBenchUtils::randomBlockIndices(4096, 128, c));
}

TEST(RandomBlockIndicesTest, EveryOrderedPairIsEquallyLikely) {
    std::mt19937_64 rng(11);
    std::map<std::pair<size_t, size_t>, int> seen;
    for (int trial = 0; trial < 12000; ++trial) {
        const auto blocks = xferBenchUtils::randomBlockIndices(4, 2, rng);
        ++seen[{blocks[0], blocks[1]}];
    }
    // 12 ordered pairs, 1000 draws expected for each with a standard deviation of about 30.
    ASSERT_EQ(seen.size(), 12u);
    for (const auto &[pair, n] : seen) {
        EXPECT_NE(pair.first, pair.second);
        EXPECT_GT(n, 800);
        EXPECT_LT(n, 1200);
    }
}

TEST(RandomBlockIndicesTest, DrawsAgainWhenTheBufferHoldsFewerBlocks) {
    std::mt19937_64 rng(3);
    const auto blocks = xferBenchUtils::randomBlockIndices(8, 20, rng);
    ASSERT_EQ(blocks.size(), 20u);
    EXPECT_TRUE(distinct(blocks.begin(), blocks.begin() + 8));
    EXPECT_TRUE(distinct(blocks.begin() + 8, blocks.begin() + 16));
    EXPECT_TRUE(distinct(blocks.begin() + 16, blocks.end()));
    EXPECT_LT(*std::max_element(blocks.begin(), blocks.end()), 8u);
}

TEST(RandomBlockIndicesTest, BufferSmallerThanOneBlockUsesBlockZero) {
    std::mt19937_64 rng(5);
    EXPECT_EQ(xferBenchUtils::randomBlockIndices(0, 3, rng), std::vector<size_t>(3, 0));
}

TEST(RandomBlockIndicesTest, HugeBufferCostsOnlyTheBlocksDrawn) {
    std::mt19937_64 rng(9);
    const size_t n_blocks = size_t(1) << 40;
    const auto blocks = xferBenchUtils::randomBlockIndices(n_blocks, 64, rng);
    ASSERT_EQ(blocks.size(), 64u);
    EXPECT_TRUE(distinct(blocks.begin(), blocks.end()));
    EXPECT_LT(*std::max_element(blocks.begin(), blocks.end()), n_blocks);
}

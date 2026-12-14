/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Amazon.com, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils/utils.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <set>
#include <vector>

TEST(RandomBlockOrderTest, IndicesAreDistinctAndInRange) {
    std::mt19937_64 rng(42);
    const auto order = xferBenchUtils::randomBlockOrder(1024, 64, rng);
    ASSERT_EQ(order.size(), 64u);
    EXPECT_EQ(std::set<size_t>(order.begin(), order.end()).size(), 64u);
    EXPECT_TRUE(std::all_of(order.begin(), order.end(), [](size_t i) { return i < 1024; }));
}

TEST(RandomBlockOrderTest, NotTheSequentialLayout) {
    std::mt19937_64 rng(1);
    const auto order = xferBenchUtils::randomBlockOrder(1024, 64, rng);
    std::vector<size_t> sequential(64);
    for (size_t i = 0; i < sequential.size(); ++i) {
        sequential[i] = i;
    }
    EXPECT_NE(order, sequential);
    // With 64 of 1024 blocks drawn at random, some index lands past the first 64 blocks.
    EXPECT_GE(*std::max_element(order.begin(), order.end()), 64u);
}

TEST(RandomBlockOrderTest, SameSeedSameOrder) {
    std::mt19937_64 a(7), b(7), c(8);
    const auto first = xferBenchUtils::randomBlockOrder(4096, 128, a);
    EXPECT_EQ(first, xferBenchUtils::randomBlockOrder(4096, 128, b));
    EXPECT_NE(first, xferBenchUtils::randomBlockOrder(4096, 128, c));
}

TEST(RandomBlockOrderTest, MoreBlocksThanTheBufferHoldsRepeatsEachPermutation) {
    std::mt19937_64 rng(3);
    const auto order = xferBenchUtils::randomBlockOrder(8, 20, rng);
    ASSERT_EQ(order.size(), 20u);
    // Each run of 8 is a permutation of 0..7; the last 4 are distinct.
    for (size_t start : {0u, 8u}) {
        std::set<size_t> run(order.begin() + start, order.begin() + start + 8);
        EXPECT_EQ(run.size(), 8u);
        EXPECT_EQ(*run.rbegin(), 7u);
    }
    EXPECT_EQ(std::set<size_t>(order.begin() + 16, order.end()).size(), 4u);
}

TEST(RandomBlockOrderTest, BufferSmallerThanOneBlockUsesBlockZero) {
    std::mt19937_64 rng(5);
    EXPECT_EQ(xferBenchUtils::randomBlockOrder(0, 3, rng), std::vector<size_t>(3, 0));
}

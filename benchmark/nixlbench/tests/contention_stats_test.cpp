/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Amazon.com, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils/contention_stats.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

TEST(ContentionStatsTest, SummaryInterpolatesBetweenRanks) {
    const auto s = summarizeUs({4, 1, 3, 2, 5});
    EXPECT_EQ(s.n, 5u);
    EXPECT_DOUBLE_EQ(s.p50, 3);
    EXPECT_DOUBLE_EQ(s.p90, 4.6);
    EXPECT_DOUBLE_EQ(s.max, 5);
    EXPECT_DOUBLE_EQ(s.mean, 3);
    EXPECT_DOUBLE_EQ(s.stdev, std::sqrt(2.5));
    EXPECT_EQ(summarizeUs({}).n, 0u);
}

TEST(ContentionStatsTest, MedianOfOddEvenAndEmpty) {
    EXPECT_DOUBLE_EQ(medianOf({3, 1, 2}), 2);
    EXPECT_DOUBLE_EQ(medianOf({4, 1, 3, 2}), 2.5);
    EXPECT_TRUE(std::isnan(medianOf({})));
}

TEST(ContentionStatsTest, SignFlipIsExact) {
    // All 6 differences positive: only the observed signs and their mirror reach |sum|, 2 of 64.
    const std::vector<double> same_sign = {1.4, 2.1, 3.9, 6.6, 6.5, 6.3};
    EXPECT_DOUBLE_EQ(signFlipP(same_sign), 2.0 / 64);
    // Mirrored differences sum to 0, which every assignment reaches.
    const std::vector<double> mirrored = {1, -1, 2, -2};
    EXPECT_DOUBLE_EQ(signFlipP(mirrored), 1.0);
    // {3, 1}: |sum| >= 4 for ++ and -- only.
    const std::vector<double> two = {3, 1};
    EXPECT_DOUBLE_EQ(signFlipP(two), 0.5);
}

TEST(ContentionStatsTest, SignFlipRejectsNoPairsTooManyPairsAndNonFiniteDiffs) {
    EXPECT_TRUE(std::isnan(signFlipP({})));
    const std::vector<double> too_many(maxSignFlipPairs + 1, 1.0);
    EXPECT_TRUE(std::isnan(signFlipP(too_many)));
    // A block without an execution has p50 0, so its pair's change is inf or NaN.
    const std::vector<double> infinite = {std::numeric_limits<double>::infinity(), 3, 1};
    EXPECT_TRUE(std::isnan(signFlipP(infinite)));
    const std::vector<double> not_a_number = {std::numeric_limits<double>::quiet_NaN(), 3, 1};
    EXPECT_TRUE(std::isnan(signFlipP(not_a_number)));
}

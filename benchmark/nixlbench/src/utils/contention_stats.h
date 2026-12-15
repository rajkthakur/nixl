/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Amazon.com, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_CONTENTION_STATS_H
#define NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_CONTENTION_STATS_H

#include <cstddef>
#include <span>
#include <vector>

struct itlStats {
    size_t n = 0;
    double mean = 0;
    double stdev = 0;
    double p50 = 0;
    double p90 = 0;
    double p99 = 0;
    double p999 = 0;
    double max = 0;
};

// Percentiles interpolate linearly between the two nearest ranks.
[[nodiscard]] itlStats
summarizeUs(std::vector<double> samples);

// NaN for an empty input.
[[nodiscard]] double
medianOf(std::vector<double> values);

// Exact two-sided sign-flip test on paired differences: the share of the 2^n sign assignments
// whose |sum| is at least the observed |sum|. NaN when n is 0 or above maxSignFlipPairs, or a
// difference is not finite.
constexpr size_t maxSignFlipPairs = 20;

[[nodiscard]] double
signFlipP(std::span<const double> diffs);

#endif // NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_CONTENTION_STATS_H

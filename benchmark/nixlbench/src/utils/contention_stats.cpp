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

#include "contention_stats.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>

itlStats
summarizeUs(std::vector<double> samples) {
    itlStats s;
    s.n = samples.size();
    if (samples.empty()) {
        return s;
    }
    std::sort(samples.begin(), samples.end());
    const auto pct = [&samples](double q) {
        const double idx = q * static_cast<double>(samples.size() - 1);
        const auto lo = static_cast<size_t>(std::floor(idx));
        const auto hi = static_cast<size_t>(std::ceil(idx));
        return samples[lo] + (samples[hi] - samples[lo]) * (idx - static_cast<double>(lo));
    };
    s.p50 = pct(0.50);
    s.p90 = pct(0.90);
    s.p99 = pct(0.99);
    s.p999 = pct(0.999);
    s.max = samples.back();
    const auto n = static_cast<double>(samples.size());
    s.mean = std::accumulate(samples.begin(), samples.end(), 0.0) / n;
    if (samples.size() > 1) {
        double acc = 0;
        for (const double x : samples) {
            acc += (x - s.mean) * (x - s.mean);
        }
        s.stdev = std::sqrt(acc / (n - 1));
    }
    return s;
}

double
medianOf(std::vector<double> values) {
    if (values.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + mid, values.end());
    const double upper = values[mid];
    if (values.size() % 2) {
        return upper;
    }
    return 0.5 * (*std::max_element(values.begin(), values.begin() + mid) + upper);
}

double
signFlipP(std::span<const double> diffs) {
    const size_t n = diffs.size();
    if (n == 0 || n > maxSignFlipPairs ||
        !std::all_of(diffs.begin(), diffs.end(), [](double d) { return std::isfinite(d); })) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double observed = std::fabs(std::accumulate(diffs.begin(), diffs.end(), 0.0));
    // Each assignment's sum is recomputed, so the observed assignment and its mirror compare
    // equal up to rounding; the tolerance keeps them counted.
    const double tolerance = 1e-9 * std::max(1.0, observed);
    const uint64_t total = uint64_t{1} << n;
    uint64_t hits = 0;
    for (uint64_t mask = 0; mask < total; ++mask) {
        double sum = 0;
        for (size_t i = 0; i < n; ++i) {
            sum += ((mask >> i) & 1) ? -diffs[i] : diffs[i];
        }
        if (std::fabs(sum) >= observed - tolerance) {
            ++hits;
        }
    }
    return static_cast<double>(hits) / static_cast<double>(total);
}

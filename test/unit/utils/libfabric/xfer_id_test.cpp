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

/*
 * Unit test for LibfabricUtils::getNextXferId() across wraparound.
 *
 * XFER_ID is a 16-bit field of the immediate data, and 0 is the id genNotif sends with, so the
 * generator must cycle through 1..NIXL_XFER_ID_MASK and never return 0, also when several
 * threads draw ids at once.
 */

#include "libfabric/libfabric_common.h"

#include <atomic>
#include <cstdint>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#define TEST_ASSERT(cond, msg)                                                           \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "FAIL: " << (msg) << " [" << __FILE__ << ":" << __LINE__ << "]" \
                      << std::endl;                                                      \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

namespace {

constexpr uint32_t kIdsPerCycle = NIXL_XFER_ID_MASK; // ids 1..NIXL_XFER_ID_MASK

// One thread: consecutive ids step by one and go from NIXL_XFER_ID_MASK back to 1, skipping 0.
int
testSequentialWrap() {
    uint16_t prev = LibfabricUtils::getNextXferId();
    TEST_ASSERT(prev != 0, "first id is 0");
    uint32_t wraps = 0;
    // Three full cycles, wherever the counter starts
    for (uint32_t i = 0; i < 3 * kIdsPerCycle; ++i) {
        const uint16_t id = LibfabricUtils::getNextXferId();
        TEST_ASSERT(id != 0, "id 0 returned after " + std::to_string(i + 1) + " draws");
        const uint16_t expected = (prev == NIXL_XFER_ID_MASK) ? 1 : prev + 1;
        TEST_ASSERT(id == expected,
                    "id " + std::to_string(id) + " follows " + std::to_string(prev) +
                        ", expected " + std::to_string(expected));
        if (id == 1) {
            ++wraps;
        }
        prev = id;
    }
    TEST_ASSERT(wraps == 3, "expected 3 wraps in 3 cycles, saw " + std::to_string(wraps));
    return 0;
}

// Several threads: every id of 1..NIXL_XFER_ID_MASK is drawn exactly as often as every other,
// so no two threads got the same id within a cycle and none got 0.
int
testConcurrentWrap() {
    constexpr uint32_t kThreads = 8;
    constexpr uint32_t kCycles = 4;
    constexpr uint32_t kTotal = kCycles * kIdsPerCycle;

    std::vector<std::atomic<uint32_t>> counts(NIXL_XFER_ID_MASK + 1);
    for (auto &c : counts) {
        c.store(0);
    }

    std::atomic<bool> go{false};
    std::vector<std::thread> threads;
    for (uint32_t t = 0; t < kThreads; ++t) {
        // Thread 0 also draws the remainder, so exactly kTotal ids are drawn
        const uint32_t draws = kTotal / kThreads + (t == 0 ? kTotal % kThreads : 0);
        threads.emplace_back([&counts, &go, draws]() {
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            for (uint32_t i = 0; i < draws; ++i) {
                counts[LibfabricUtils::getNextXferId()].fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    go.store(true, std::memory_order_release);
    for (auto &th : threads) {
        th.join();
    }

    TEST_ASSERT(counts[0].load() == 0,
                "id 0 drawn " + std::to_string(counts[0].load()) + " times by " +
                    std::to_string(kThreads) + " threads");
    for (uint32_t id = 1; id <= NIXL_XFER_ID_MASK; ++id) {
        TEST_ASSERT(counts[id].load() == kCycles,
                    "id " + std::to_string(id) + " drawn " + std::to_string(counts[id].load()) +
                        " times in " + std::to_string(kCycles) + " cycles");
    }
    return 0;
}

} // namespace

int
main() {
    int res;
    if ((res = testSequentialWrap()) != 0) {
        return res;
    }
    if ((res = testConcurrentWrap()) != 0) {
        return res;
    }
    std::cout << "xfer_id_test OK" << std::endl;
    return 0;
}

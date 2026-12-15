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

#ifndef NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_EFA_COUNTERS_H
#define NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_EFA_COUNTERS_H

#include <cstdint>
#include <map>
#include <string>

// libfabric's EFA provider moves an RMA with device RDMA (the rdma_* counters), or emulates it
// with send/recv packets staged through host bounce buffers (send_bytes, recv_bytes).
namespace xferBenchEfa {

// "device/port/counter" -> value, for the counters that delta sums.
using snapshot_t = std::map<std::string, uint64_t>;

// From sysfs hw_counters, or from `rdma statistic show link` when the container's sysfs has
// none. Empty when neither has EFA counters.
[[nodiscard]] snapshot_t
read();

// Increase of each counter between two snapshots, summed over every EFA device on the host.
struct delta {
    bool available = false;
    uint64_t rdmaWriteBytes = 0;
    uint64_t rdmaReadBytes = 0;
    uint64_t rdmaWriteRecvBytes = 0;
    uint64_t rdmaReadRespBytes = 0;
    uint64_t sendBytes = 0;
    uint64_t recvBytes = 0;
    uint64_t retransPkts = 0;
    uint64_t retransTimeoutEvents = 0;
    uint64_t rxDrops = 0;
};

[[nodiscard]] delta
diff(const snapshot_t &before, const snapshot_t &after);

// RDMA_DIRECT when this side's RDMA byte counters cover at least 99% of payload,
// BOUNCE_SUSPECTED when its send bytes (on the side the payload leaves: the initiator of a WRITE,
// the target of a READ) or recv bytes (on the other side) cover at least half of the rest,
// RDMA_SHORT otherwise, and UNVERIFIED_NO_COUNTERS when no counter could be read.
[[nodiscard]] std::string
verdict(const delta &d, bool is_initiator, bool is_write, uint64_t payload);

// One line: payload, RDMA bytes and their share of the payload, send or recv bytes,
// retransmits, drops and the verdict.
[[nodiscard]] std::string
describe(const delta &d, bool is_initiator, bool is_write, uint64_t payload);

} // namespace xferBenchEfa

#endif // NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_EFA_COUNTERS_H

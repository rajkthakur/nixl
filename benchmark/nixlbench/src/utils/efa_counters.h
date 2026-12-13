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

// EFA device counters, for checking that a transfer moved its payload with device RDMA.
//
// libfabric's EFA provider moves an RMA either with device RDMA (rdma_write_* / rdma_read_*
// counters) or with emulated send/recv protocols that stage the payload through host bounce
// buffers (send_* / recv_* counters). For Neuron memory a READ has no emulated fallback, a
// WRITE does. So when the RDMA byte counters cover the payload, no payload byte went through
// a host buffer. The counters are per device and count every process on the host.
namespace xferBenchEfa {

using snapshot = std::map<std::string, uint64_t>; // "dev/port/name" -> value

// Reads every EFA counter: sysfs hw_counters, or `rdma statistic show link` when the
// container's sysfs has none. Empty when neither works.
snapshot
read();

// Where read() gets its counters: "sysfs", "rdma-tool" or "none".
std::string
source();

struct delta {
    bool available = false;
    uint64_t rdma_write_bytes = 0, rdma_read_bytes = 0;
    uint64_t rdma_write_recv_bytes = 0, rdma_read_resp_bytes = 0;
    uint64_t send_bytes = 0, recv_bytes = 0;
    uint64_t retrans_pkts = 0, retrans_timeout_events = 0, rx_drops = 0;
};

delta
diff(const snapshot &before, const snapshot &after);

// RDMA bytes this side accounts for: posted (initiator) or landed/served (target).
uint64_t
rdmaBytes(const delta &d, bool is_initiator, bool is_write);

// RDMA_DIRECT when the RDMA counters cover >= 99% of payload, BOUNCE_SUSPECTED when send
// traffic covers at least half of the shortfall, RDMA_SHORT otherwise, and
// UNVERIFIED_NO_COUNTERS when no counter could be read.
std::string
verdict(const delta &d, bool is_initiator, bool is_write, uint64_t payload);

// One line: payload, RDMA bytes and coverage, send bytes, retransmits, verdict.
std::string
describe(const delta &d, bool is_initiator, bool is_write, uint64_t payload);

} // namespace xferBenchEfa

#endif // NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_EFA_COUNTERS_H

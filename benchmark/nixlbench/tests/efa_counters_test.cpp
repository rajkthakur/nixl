/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Amazon.com, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils/efa_counters.h"

#include <gtest/gtest.h>

#include <string>

namespace {

// Counters of one device after a row; "before" has the same keys at zero.
xferBenchEfa::delta
rowDelta(uint64_t rdma_write, uint64_t write_recv, uint64_t send, uint64_t recv) {
    const xferBenchEfa::snapshot before = {{"rdmap0/1/rdma_write_bytes", 0},
                                           {"rdmap0/1/rdma_write_recv_bytes", 0},
                                           {"rdmap0/1/send_bytes", 0},
                                           {"rdmap0/1/recv_bytes", 0}};
    const xferBenchEfa::snapshot after = {{"rdmap0/1/rdma_write_bytes", rdma_write},
                                          {"rdmap0/1/rdma_write_recv_bytes", write_recv},
                                          {"rdmap0/1/send_bytes", send},
                                          {"rdmap0/1/recv_bytes", recv}};
    return xferBenchEfa::diff(before, after);
}

} // namespace

TEST(EfaCountersTest, DiffSumsDevicesAndSkipsCountersThatWentBack) {
    const xferBenchEfa::snapshot before = {{"rdmap0/1/rdma_write_bytes", 100},
                                           {"rdmap1/1/rdma_write_bytes", 500},
                                           {"rdmap1/1/retrans_pkts", 7}};
    const xferBenchEfa::snapshot after = {{"rdmap0/1/rdma_write_bytes", 1100},
                                          {"rdmap1/1/rdma_write_bytes", 400}, // reset
                                          {"rdmap1/1/retrans_pkts", 9},
                                          {"rdmap2/1/rdma_write_bytes", 50}}; // new device
    const auto d = xferBenchEfa::diff(before, after);
    EXPECT_TRUE(d.available);
    EXPECT_EQ(d.rdma_write_bytes, 1050u);
    EXPECT_EQ(d.retrans_pkts, 2u);
}

TEST(EfaCountersTest, NoCountersIsUnverified) {
    const auto d = xferBenchEfa::diff({}, {});
    EXPECT_FALSE(d.available);
    EXPECT_EQ(xferBenchEfa::verdict(d, true, true, 1 << 20), "UNVERIFIED_NO_COUNTERS");
}

TEST(EfaCountersTest, VerdictPerSide) {
    const uint64_t payload = 64ull << 20;
    // Initiator WRITE: the payload left as RDMA writes, plus small notification sends.
    EXPECT_EQ(xferBenchEfa::verdict(rowDelta(payload, 0, 4096, 0), true, true, payload),
              "RDMA_DIRECT");
    // Target WRITE: the payload landed as RDMA writes.
    EXPECT_EQ(xferBenchEfa::verdict(rowDelta(0, payload, 0, 4096), false, true, payload),
              "RDMA_DIRECT");
    // The payload went out in send packets (emulated write through bounce buffers).
    EXPECT_EQ(xferBenchEfa::verdict(rowDelta(0, 0, payload, 0), true, true, payload),
              "BOUNCE_SUSPECTED");
    // Neither counter covers it.
    EXPECT_EQ(xferBenchEfa::verdict(rowDelta(payload / 2, 0, 0, 0), true, true, payload),
              "RDMA_SHORT");
    EXPECT_EQ(xferBenchEfa::verdict(rowDelta(0, 0, 0, 0), true, true, 0), "NO_PAYLOAD");
}

TEST(EfaCountersTest, DescribeNamesTheSideAndVerdict) {
    const uint64_t payload = 8ull << 20;
    const std::string line =
        xferBenchEfa::describe(rowDelta(0, payload, 0, 0), false, true, payload);
    EXPECT_NE(line.find("EFA path (target"), std::string::npos) << line;
    EXPECT_NE(line.find("(100.0%)"), std::string::npos) << line;
    EXPECT_NE(line.find("-> RDMA_DIRECT"), std::string::npos) << line;
}

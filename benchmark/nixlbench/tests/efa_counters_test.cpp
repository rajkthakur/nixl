/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Amazon.com, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils/efa_counters.h"

#include <gtest/gtest.h>

#include <string>

namespace {

xferBenchEfa::delta
rowDelta(uint64_t rdma_write, uint64_t write_recv, uint64_t send, uint64_t recv) {
    const xferBenchEfa::snapshot_t before = {{"rdmap0/1/rdma_write_bytes", 0},
                                             {"rdmap0/1/rdma_write_recv_bytes", 0},
                                             {"rdmap0/1/send_bytes", 0},
                                             {"rdmap0/1/recv_bytes", 0}};
    const xferBenchEfa::snapshot_t after = {{"rdmap0/1/rdma_write_bytes", rdma_write},
                                            {"rdmap0/1/rdma_write_recv_bytes", write_recv},
                                            {"rdmap0/1/send_bytes", send},
                                            {"rdmap0/1/recv_bytes", recv}};
    return xferBenchEfa::diff(before, after);
}

} // namespace

TEST(EfaCountersTest, DiffSumsDevicesAndSkipsCountersWithoutAnIncrease) {
    const xferBenchEfa::snapshot_t before = {{"rdmap0/1/rdma_write_bytes", 100},
                                             {"rdmap1/1/rdma_write_bytes", 500},
                                             {"rdmap1/1/retrans_pkts", 7},
                                             {"rdmap2/1/rdma_write_bytes", 10}};
    const xferBenchEfa::snapshot_t after = {{"rdmap0/1/rdma_write_bytes", 1100},
                                            {"rdmap1/1/rdma_write_bytes", 400}, // reset
                                            {"rdmap1/1/retrans_pkts", 9},
                                            {"rdmap2/1/rdma_write_bytes", 60},
                                            {"rdmap3/1/rdma_write_bytes", 5000}}; // no baseline
    const auto d = xferBenchEfa::diff(before, after);
    EXPECT_TRUE(d.available);
    EXPECT_EQ(d.rdmaWriteBytes, 1050u);
    EXPECT_EQ(d.retransPkts, 2u);
}

TEST(EfaCountersTest, NoCountersIsUnverified) {
    const auto d = xferBenchEfa::diff({}, {{"rdmap0/1/rdma_write_bytes", 1 << 20}});
    EXPECT_FALSE(d.available);
    EXPECT_EQ(xferBenchEfa::verdict(d, true, true, 1 << 20), "UNVERIFIED_NO_COUNTERS");
}

TEST(EfaCountersTest, VerdictPerSide) {
    const uint64_t payload = 64ull << 20;
    // The payload left as RDMA writes, next to small notification sends.
    EXPECT_EQ(xferBenchEfa::verdict(rowDelta(payload, 0, 4096, 0), true, true, payload),
              "RDMA_DIRECT");
    EXPECT_EQ(xferBenchEfa::verdict(rowDelta(0, payload, 0, 4096), false, true, payload),
              "RDMA_DIRECT");
    EXPECT_EQ(xferBenchEfa::verdict(rowDelta(0, 0, payload, 0), true, true, payload),
              "BOUNCE_SUSPECTED");
    EXPECT_EQ(xferBenchEfa::verdict(rowDelta(payload / 2, 0, 0, 0), true, true, payload),
              "RDMA_SHORT");
    EXPECT_EQ(xferBenchEfa::verdict(rowDelta(0, 0, 0, 0), true, true, 0), "NO_PAYLOAD");
}

TEST(EfaCountersTest, VerdictFollowsTheDataDirection) {
    const uint64_t payload = 64ull << 20;
    const xferBenchEfa::delta rdma_read_initiator{.available = true, .rdmaReadBytes = payload};
    const xferBenchEfa::delta rdma_read_target{.available = true, .rdmaReadRespBytes = payload};
    EXPECT_EQ(xferBenchEfa::verdict(rdma_read_initiator, true, false, payload), "RDMA_DIRECT");
    EXPECT_EQ(xferBenchEfa::verdict(rdma_read_target, false, false, payload), "RDMA_DIRECT");
    // An emulated READ: the target sends the payload in answer to a small request.
    const xferBenchEfa::delta emulated_read_initiator{
        .available = true, .sendBytes = 4096, .recvBytes = payload};
    const xferBenchEfa::delta emulated_read_target{
        .available = true, .sendBytes = payload, .recvBytes = 4096};
    EXPECT_EQ(xferBenchEfa::verdict(emulated_read_initiator, true, false, payload),
              "BOUNCE_SUSPECTED");
    EXPECT_EQ(xferBenchEfa::verdict(emulated_read_target, false, false, payload),
              "BOUNCE_SUSPECTED");
    // A WRITE emulated with longread: the target RDMA-reads the initiator's buffer.
    const xferBenchEfa::delta longread_initiator{
        .available = true, .rdmaReadRespBytes = payload, .sendBytes = 4096};
    const xferBenchEfa::delta longread_target{
        .available = true, .rdmaReadBytes = payload, .recvBytes = 4096};
    EXPECT_EQ(xferBenchEfa::verdict(longread_initiator, true, true, payload), "RDMA_DIRECT");
    EXPECT_EQ(xferBenchEfa::verdict(longread_target, false, true, payload), "RDMA_DIRECT");
}

TEST(EfaCountersTest, DescribeNamesTheSideAndVerdict) {
    const uint64_t payload = 8ull << 20;
    const std::string line =
        xferBenchEfa::describe(rowDelta(0, payload, 0, 0), false, true, payload);
    EXPECT_NE(line.find("EFA path (target"), std::string::npos) << line;
    EXPECT_NE(line.find("(100.0%)"), std::string::npos) << line;
    EXPECT_NE(line.find("-> RDMA_DIRECT"), std::string::npos) << line;
    const std::string read_line =
        xferBenchEfa::describe({.available = true, .recvBytes = payload}, true, false, payload);
    EXPECT_NE(read_line.find("recv 8.39 MB"), std::string::npos) << read_line;
    EXPECT_NE(read_line.find("-> BOUNCE_SUSPECTED"), std::string::npos) << read_line;
}

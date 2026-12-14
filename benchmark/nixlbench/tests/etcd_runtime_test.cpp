/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Amazon.com, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "runtime/etcd/etcd_rt.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <string>
#include <unistd.h>

namespace {

using namespace std::chrono_literals;

class etcdRuntimeTest : public ::testing::Test {
protected:
    void
    SetUp() override {
        const char *endpoints = std::getenv("NIXL_ETCD_ENDPOINTS");
        if (endpoints == nullptr || *endpoints == '\0') {
            GTEST_SKIP() << "NIXL_ETCD_ENDPOINTS is not set";
        }
        endpoints_ = endpoints;
    }

    std::string
    group() const {
        const auto *info = ::testing::UnitTest::GetInstance()->current_test_info();
        return std::string("nixlbench-etcd-rt-test/") + info->name() + "-" +
            std::to_string(getpid());
    }

    std::string endpoints_;
};

} // namespace

TEST_F(etcdRuntimeTest, RecvGivesUpAfterTheConfiguredTimeout) {
    xferBenchEtcdRT rt(group(), endpoints_, 2, nullptr, 3s, 3s);
    ASSERT_EQ(rt.setup(), 0);

    int value = 0;
    const auto start = std::chrono::steady_clock::now();
    EXPECT_EQ(rt.recvInt(&value, 1), -1);
    const auto waited = std::chrono::steady_clock::now() - start;
    EXPECT_GE(waited, 3s);
    EXPECT_LT(waited, 30s);
}

TEST_F(etcdRuntimeTest, SendGivesUpWaitingForTheAckAfterTheConfiguredTimeout) {
    xferBenchEtcdRT rt(group(), endpoints_, 2, nullptr, 3s, 3s);
    ASSERT_EQ(rt.setup(), 0);

    char data[16] = {};
    const auto start = std::chrono::steady_clock::now();
    EXPECT_EQ(rt.sendChar(data, sizeof(data), 1), -1);
    const auto waited = std::chrono::steady_clock::now() - start;
    EXPECT_GE(waited, 3s);
    EXPECT_LT(waited, 30s);
}

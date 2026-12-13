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

#include "efa_counters.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace xferBenchEfa {
namespace {

    snapshot
    readSysfs() {
        snapshot snap;
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path root = "/sys/class/infiniband";
        for (const auto &dev : fs::directory_iterator(root, ec)) {
            std::error_code pec;
            for (const auto &port : fs::directory_iterator(dev.path() / "ports", pec)) {
                std::error_code hec;
                for (const auto &ctr : fs::directory_iterator(port.path() / "hw_counters", hec)) {
                    const std::string name = ctr.path().filename().string();
                    if (name == "lifespan") {
                        continue;
                    }
                    std::ifstream f(ctr.path());
                    uint64_t v;
                    if (f >> v) {
                        snap[dev.path().filename().string() + "/" +
                             port.path().filename().string() + "/" + name] = v;
                    }
                }
            }
        }
        return snap;
    }

    // `rdma statistic show link` prints "link <dev>/<port> name value name value ...".
    snapshot
    readRdmaTool() {
        snapshot snap;
        FILE *p = popen("rdma statistic show link 2>/dev/null", "r");
        if (!p) {
            return snap;
        }
        std::string out;
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), p)) > 0) {
            out.append(buf, n);
        }
        pclose(p);
        std::istringstream is(out);
        std::string tok, devport;
        while (is >> tok) {
            if (tok == "link") {
                is >> devport;
                continue;
            }
            std::string val;
            if (devport.empty() || !(is >> val)) {
                break;
            }
            char *end = nullptr;
            const unsigned long long v = strtoull(val.c_str(), &end, 10);
            if (end && *end == '\0') {
                snap[devport + "/" + tok] = v;
            }
        }
        return snap;
    }

    enum class Source { unknown, sysfs, rdma_tool, none };
    Source g_source = Source::unknown;

    std::string
    mb(uint64_t b) {
        std::ostringstream os;
        os << std::fixed << std::setprecision(2) << double(b) / 1e6 << " MB";
        return os.str();
    }

} // namespace

snapshot
read() {
    if (g_source == Source::unknown) {
        if (!readSysfs().empty()) {
            g_source = Source::sysfs;
        } else if (!readRdmaTool().empty()) {
            g_source = Source::rdma_tool;
        } else {
            g_source = Source::none;
        }
    }
    if (g_source == Source::sysfs) {
        return readSysfs();
    }
    if (g_source == Source::rdma_tool) {
        return readRdmaTool();
    }
    return {};
}

std::string
source() {
    switch (g_source) {
    case Source::sysfs:
        return "sysfs";
    case Source::rdma_tool:
        return "rdma-tool";
    case Source::none:
        return "none";
    default:
        return "unknown";
    }
}

delta
diff(const snapshot &before, const snapshot &after) {
    delta d;
    d.available = !after.empty();
    for (const auto &[key, value] : after) {
        const auto it = before.find(key);
        const uint64_t prev = it == before.end() ? 0 : it->second;
        const uint64_t dv = value >= prev ? value - prev : 0;
        if (dv == 0) {
            continue;
        }
        const std::string name = key.substr(key.rfind('/') + 1);
        if (name == "rdma_write_bytes") {
            d.rdma_write_bytes += dv;
        } else if (name == "rdma_read_bytes") {
            d.rdma_read_bytes += dv;
        } else if (name == "rdma_write_recv_bytes") {
            d.rdma_write_recv_bytes += dv;
        } else if (name == "rdma_read_resp_bytes") {
            d.rdma_read_resp_bytes += dv;
        } else if (name == "send_bytes") {
            d.send_bytes += dv;
        } else if (name == "recv_bytes") {
            d.recv_bytes += dv;
        } else if (name == "retrans_pkts") {
            d.retrans_pkts += dv;
        } else if (name == "retrans_timeout_events") {
            d.retrans_timeout_events += dv;
        } else if (name == "rx_drops") {
            d.rx_drops += dv;
        }
    }
    return d;
}

uint64_t
rdmaBytes(const delta &d, bool is_initiator, bool is_write) {
    if (is_initiator) {
        return is_write ? d.rdma_write_bytes : d.rdma_read_bytes;
    }
    return is_write ? d.rdma_write_recv_bytes : d.rdma_read_resp_bytes;
}

std::string
verdict(const delta &d, bool is_initiator, bool is_write, uint64_t payload) {
    if (!d.available) {
        return "UNVERIFIED_NO_COUNTERS";
    }
    if (payload == 0) {
        return "NO_PAYLOAD";
    }
    const double rdma = double(rdmaBytes(d, is_initiator, is_write));
    // An emulated write moves the payload in send packets (initiator) / recv packets
    // (target). NIXL notifications and handshakes are small sends, so coverage decides.
    const double send = double(is_initiator ? d.send_bytes : d.recv_bytes);
    if (rdma >= 0.99 * double(payload)) {
        return "RDMA_DIRECT";
    }
    if (send >= 0.5 * (double(payload) - rdma)) {
        return "BOUNCE_SUSPECTED";
    }
    return "RDMA_SHORT";
}

std::string
describe(const delta &d, bool is_initiator, bool is_write, uint64_t payload) {
    std::ostringstream os;
    const uint64_t rdma = rdmaBytes(d, is_initiator, is_write);
    os << "EFA path (" << (is_initiator ? "initiator" : "target") << ", " << source()
       << "): payload " << mb(payload) << ", RDMA " << mb(rdma);
    if (payload > 0) {
        os << " (" << std::fixed << std::setprecision(1) << 100.0 * double(rdma) / double(payload)
           << "%)";
    }
    os << ", " << (is_initiator ? "send " : "recv ")
       << mb(is_initiator ? d.send_bytes : d.recv_bytes) << ", retrans_pkts " << d.retrans_pkts
       << ", retrans_timeouts " << d.retrans_timeout_events << ", rx_drops " << d.rx_drops << " -> "
       << verdict(d, is_initiator, is_write, payload);
    return os.str();
}

} // namespace xferBenchEfa

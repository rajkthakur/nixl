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

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string_view>
#include <system_error>
#include <utility>

namespace xferBenchEfa {
namespace {

    constexpr std::array<std::pair<std::string_view, uint64_t delta::*>, 9> counter_fields = {{
        {"rdma_write_bytes", &delta::rdmaWriteBytes},
        {"rdma_read_bytes", &delta::rdmaReadBytes},
        {"rdma_write_recv_bytes", &delta::rdmaWriteRecvBytes},
        {"rdma_read_resp_bytes", &delta::rdmaReadRespBytes},
        {"send_bytes", &delta::sendBytes},
        {"recv_bytes", &delta::recvBytes},
        {"retrans_pkts", &delta::retransPkts},
        {"retrans_timeout_events", &delta::retransTimeoutEvents},
        {"rx_drops", &delta::rxDrops},
    }};

    uint64_t delta::*
    fieldFor(std::string_view name) {
        const auto it = std::find_if(counter_fields.begin(),
                                     counter_fields.end(),
                                     [name](const auto &field) { return field.first == name; });
        return it == counter_fields.end() ? nullptr : it->second;
    }

    snapshot_t
    readSysfs() {
        namespace fs = std::filesystem;
        snapshot_t snap;
        try {
            std::error_code ec;
            for (const auto &dev : fs::directory_iterator("/sys/class/infiniband", ec)) {
                for (const auto &port : fs::directory_iterator(dev.path() / "ports", ec)) {
                    const std::string prefix = dev.path().filename().string() + "/" +
                        port.path().filename().string() + "/";
                    for (const auto &[name, field] : counter_fields) {
                        std::ifstream file(port.path() / "hw_counters" / name);
                        uint64_t value = 0;
                        if (file >> value) {
                            snap[prefix + std::string(name)] = value;
                        }
                    }
                }
            }
        }
        catch (const fs::filesystem_error &) {
            return {};
        }
        return snap;
    }

    struct pipeCloser {
        void
        operator()(FILE *pipe) const {
            pclose(pipe);
        }
    };

    // The tool prints "link <device>/<port> <name> <value> <name> <value> ...".
    snapshot_t
    readRdmaTool() {
        snapshot_t snap;
        const std::unique_ptr<FILE, pipeCloser> pipe(
            popen("rdma statistic show link 2>/dev/null", "r"));
        if (!pipe) {
            return snap;
        }
        std::string out;
        std::array<char, 4096> buf;
        size_t n;
        while ((n = fread(buf.data(), 1, buf.size(), pipe.get())) > 0) {
            out.append(buf.data(), n);
        }
        std::istringstream is(out);
        std::string token, link, value;
        while (is >> token) {
            if (token == "link") {
                is >> link;
                continue;
            }
            if (link.empty() || !(is >> value)) {
                break;
            }
            uint64_t v = 0;
            const char *end = value.data() + value.size();
            const auto [ptr, ec] = std::from_chars(value.data(), end, v);
            if (ec == std::errc{} && ptr == end && fieldFor(token) != nullptr) {
                snap[link + "/" + token] = v;
            }
        }
        return snap;
    }

    enum class counter_source { SYSFS, RDMA_TOOL, NONE };

    counter_source
    detectedSource() {
        static const counter_source source = [] {
            if (!readSysfs().empty()) {
                return counter_source::SYSFS;
            }
            if (!readRdmaTool().empty()) {
                return counter_source::RDMA_TOOL;
            }
            return counter_source::NONE;
        }();
        return source;
    }

    const char *
    sourceName() {
        switch (detectedSource()) {
        case counter_source::SYSFS:
            return "sysfs";
        case counter_source::RDMA_TOOL:
            return "rdma-tool";
        case counter_source::NONE:
            break;
        }
        return "none";
    }

    std::string
    megabytes(uint64_t bytes) {
        std::ostringstream os;
        os << std::fixed << std::setprecision(2) << static_cast<double>(bytes) / 1e6 << " MB";
        return os.str();
    }

    // An emulated WRITE can still move the payload by RDMA: in libfabric's longread protocol the
    // target RDMA-reads the source buffer.
    uint64_t
    rdmaBytes(const delta &d, bool is_initiator, bool is_write) {
        if (!is_write) {
            return is_initiator ? d.rdmaReadBytes : d.rdmaReadRespBytes;
        }
        return is_initiator ? d.rdmaWriteBytes + d.rdmaReadRespBytes :
                              d.rdmaWriteRecvBytes + d.rdmaReadBytes;
    }

    // The payload leaves the initiator of a WRITE and the target of a READ.
    bool
    sendsPayload(bool is_initiator, bool is_write) {
        return is_initiator == is_write;
    }

    uint64_t
    sendRecvBytes(const delta &d, bool is_initiator, bool is_write) {
        return sendsPayload(is_initiator, is_write) ? d.sendBytes : d.recvBytes;
    }

} // namespace

snapshot_t
read() {
    switch (detectedSource()) {
    case counter_source::SYSFS:
        return readSysfs();
    case counter_source::RDMA_TOOL:
        return readRdmaTool();
    case counter_source::NONE:
        break;
    }
    return {};
}

delta
diff(const snapshot_t &before, const snapshot_t &after) {
    delta d;
    d.available = !before.empty() && !after.empty();
    for (const auto &[key, value] : after) {
        const auto it = before.find(key);
        // No baseline, or the counter went back (device reset): no increase to count.
        if (it == before.end() || value <= it->second) {
            continue;
        }
        if (const auto field = fieldFor(std::string_view(key).substr(key.rfind('/') + 1))) {
            d.*field += value - it->second;
        }
    }
    return d;
}

std::string
verdict(const delta &d, bool is_initiator, bool is_write, uint64_t payload) {
    if (!d.available) {
        return "UNVERIFIED_NO_COUNTERS";
    }
    if (payload == 0) {
        return "NO_PAYLOAD";
    }
    const auto rdma = static_cast<double>(rdmaBytes(d, is_initiator, is_write));
    // NIXL's notifications and connection setup are small sends, so only send traffic of the
    // order of the payload means an emulated transfer.
    const auto send = static_cast<double>(sendRecvBytes(d, is_initiator, is_write));
    const auto bytes = static_cast<double>(payload);
    if (rdma >= 0.99 * bytes) {
        return "RDMA_DIRECT";
    }
    if (send >= 0.5 * (bytes - rdma)) {
        return "BOUNCE_SUSPECTED";
    }
    return "RDMA_SHORT";
}

std::string
describe(const delta &d, bool is_initiator, bool is_write, uint64_t payload) {
    const uint64_t rdma = rdmaBytes(d, is_initiator, is_write);
    std::ostringstream os;
    os << "EFA path (" << (is_initiator ? "initiator" : "target") << ", " << sourceName()
       << "): payload " << megabytes(payload) << ", RDMA " << megabytes(rdma);
    if (payload > 0) {
        os << " (" << std::fixed << std::setprecision(1)
           << 100.0 * static_cast<double>(rdma) / static_cast<double>(payload) << "%)";
    }
    os << ", " << (sendsPayload(is_initiator, is_write) ? "send " : "recv ")
       << megabytes(sendRecvBytes(d, is_initiator, is_write)) << ", retrans_pkts " << d.retransPkts
       << ", retrans_timeouts " << d.retransTimeoutEvents << ", rx_drops " << d.rxDrops << " -> "
       << verdict(d, is_initiator, is_write, payload);
    return os.str();
}

} // namespace xferBenchEfa

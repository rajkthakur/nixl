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

#include "worker/nixl/nixl_worker.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "utils/contention_stats.h"
#include "utils/efa_counters.h"
#include "utils/neuron_load.h"

namespace {

class notifDrain {
public:
    explicit notifDrain(nixlAgent &agent)
        : thread_([this, &agent](std::stop_token stop) {
              while (!stop.stop_requested()) {
                  nixl_notifs_t notifs;
                  if (agent.getNotifs(notifs) == NIXL_SUCCESS) {
                      for (const auto &[peer, list] : notifs) {
                          count_.fetch_add(list.size(), std::memory_order_relaxed);
                      }
                  }
                  std::this_thread::sleep_for(std::chrono::microseconds(100));
              }
          }) {}

    [[nodiscard]] uint64_t
    count() const noexcept {
        return count_.load(std::memory_order_relaxed);
    }

private:
    std::atomic<uint64_t> count_{0};
    std::jthread thread_; // after count_: started after it, joined before it is destroyed
};

// Keeps depth requests over slices of the lists in flight on a thread of its own, reposting each
// as soon as it completes, until stop().
class backgroundTraffic {
public:
    struct result {
        uint64_t bytes = 0;
        double seconds = 0;
        std::string path = "-";
        std::string efaLine;
        bool failed = false;
    };

    backgroundTraffic(nixlAgent &agent, nixl_xfer_op_t op) : agent_(agent), op_(op) {}

    backgroundTraffic(const backgroundTraffic &) = delete;
    backgroundTraffic &
    operator=(const backgroundTraffic &) = delete;

    ~backgroundTraffic() {
        joinThread();
        for (nixlXferReqH *req : reqs_) {
            agent_.releaseXferReq(req);
        }
    }

    [[nodiscard]] int
    start(nixl_mem_t local_seg,
          nixl_mem_t remote_seg,
          const std::vector<xferBenchIOV> &local,
          const std::vector<xferBenchIOV> &remote,
          size_t depth) {
        depth = std::clamp<size_t>(depth, 1, local.size());
        const size_t per_req = local.size() / depth;
        nixl_opt_args_t params;
        if (xferBenchConfig::contention_notif) {
            params.notif = "0xBEEF";
        }
        reqs_.reserve(depth);
        bytesPerReq_.reserve(depth);
        for (size_t s = 0; s < depth; ++s) {
            const auto first = static_cast<std::ptrdiff_t>(s * per_req);
            const auto last = first + static_cast<std::ptrdiff_t>(per_req);
            const std::vector<xferBenchIOV> local_slice(local.begin() + first,
                                                        local.begin() + last);
            const std::vector<xferBenchIOV> remote_slice(remote.begin() + first,
                                                         remote.begin() + last);
            nixl_xfer_dlist_t local_dlist(local_seg);
            nixl_xfer_dlist_t remote_dlist(remote_seg);
            iovListToNixlXferDlist(local_slice, local_dlist);
            iovListToNixlXferDlist(remote_slice, remote_dlist);
            nixlXferReqH *req = nullptr;
            const nixl_status_t rc =
                agent_.createXferReq(op_, local_dlist, remote_dlist, "target", req, &params);
            if (rc != NIXL_SUCCESS) {
                std::cerr << "contention: createXferReq failed: " << nixlEnumStrings::statusStr(rc)
                          << std::endl;
                return -1;
            }
            reqs_.push_back(req);
            bytesPerReq_.push_back(
                std::accumulate(local_slice.begin(),
                                local_slice.end(),
                                uint64_t{0},
                                [](uint64_t sum, const auto &iov) { return sum + iov.len; }));
        }
        efaBefore_ = xferBenchEfa::read();
        t0Ns_ = execLoops::nowNs();
        thread_ = std::jthread([this](std::stop_token stop) { loop(stop); });
        return 0;
    }

    // Stops posting, waits for the requests in flight, and reads the EFA counters.
    result
    stop() {
        joinThread();
        result r;
        r.bytes = bytes_;
        r.seconds = static_cast<double>(t1Ns_ - t0Ns_) / 1e9;
        r.failed = failed_;
        const bool is_write = op_ == NIXL_WRITE;
        const auto d = xferBenchEfa::diff(efaBefore_, xferBenchEfa::read());
        r.path = xferBenchEfa::verdict(d, true, is_write, r.bytes) +
            "|retrans_pkts=" + std::to_string(d.retransPkts) +
            "|rx_drops=" + std::to_string(d.rxDrops);
        if (r.failed) {
            r.path = "TRANSFER_FAILED|" + r.path;
        }
        r.efaLine = xferBenchEfa::describe(d, true, is_write, r.bytes);
        return r;
    }

private:
    void
    joinThread() {
        thread_.request_stop();
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    // bytes_, failed_ and t1Ns_ are written here and read by stop() after the join.
    void
    loop(const std::stop_token &stop) {
        std::vector<char> in_flight(reqs_.size(), 0);
        size_t n_in_flight = 0;
        bool ok = true;
        const auto post = [&](size_t s) {
            const nixl_status_t rc = agent_.postXferReq(reqs_[s]);
            if (rc == NIXL_IN_PROG) {
                in_flight[s] = 1;
                ++n_in_flight;
            } else if (rc == NIXL_SUCCESS) {
                bytes_ += bytesPerReq_[s];
            } else {
                std::cerr << "contention: postXferReq failed: " << nixlEnumStrings::statusStr(rc)
                          << std::endl;
                ok = false;
            }
        };
        for (size_t s = 0; ok && s < reqs_.size(); ++s) {
            post(s);
        }
        // After an error or stop(), only the requests in flight are waited for.
        while (n_in_flight > 0 || (ok && !stop.stop_requested())) {
            for (size_t s = 0; s < reqs_.size(); ++s) {
                if (in_flight[s]) {
                    const nixl_status_t rc = agent_.getXferStatus(reqs_[s]);
                    if (rc == NIXL_IN_PROG) {
                        continue;
                    }
                    in_flight[s] = 0;
                    --n_in_flight;
                    if (rc != NIXL_SUCCESS) {
                        std::cerr << "contention: transfer failed: "
                                  << nixlEnumStrings::statusStr(rc) << std::endl;
                        ok = false;
                        continue;
                    }
                    bytes_ += bytesPerReq_[s];
                }
                if (ok && !stop.stop_requested()) {
                    post(s);
                }
            }
        }
        failed_ = !ok;
        t1Ns_ = execLoops::nowNs();
    }

    nixlAgent &agent_;
    const nixl_xfer_op_t op_;
    std::vector<nixlXferReqH *> reqs_;
    std::vector<uint64_t> bytesPerReq_;
    uint64_t bytes_ = 0;
    bool failed_ = false;
    int64_t t0Ns_ = 0;
    int64_t t1Ns_ = 0;
    xferBenchEfa::snapshot_t efaBefore_;
    std::jthread thread_;
};

struct blockRecord {
    size_t page;
    int pair;
    char arm;
    int64_t t0Ns;
    int64_t t1Ns;
    double bgGbps;
    std::string path;
    itlStats itl;
    double util;
};

std::string
sizeStr(size_t bytes) {
    if (bytes >= (size_t{1} << 20) && bytes % (size_t{1} << 20) == 0) {
        return std::to_string(bytes >> 20) + "M";
    }
    if (bytes >= 1024 && bytes % 1024 == 0) {
        return std::to_string(bytes >> 10) + "K";
    }
    return std::to_string(bytes) + "B";
}

// The decode side loads and starts --load_neff, then tells the other side whether it worked.
int
startLoad(xferBenchRT &rt, neuronLoad &load, bool decode_side, int peer) {
    int ok = 0;
    if (decode_side) {
        ok = load.load(xferBenchConfig::load_neff, parseCoreList(xferBenchConfig::load_cores)) ==
                0 &&
            load.start() == 0;
        if (rt.sendInt(&ok, peer) != 0) {
            return -1;
        }
    } else {
        try {
            if (rt.recvInt(&ok, peer) != 0) {
                return -1;
            }
        }
        catch (const std::exception &e) {
            std::cerr << "contention: waiting for the load to start: " << e.what() << std::endl;
            return -1;
        }
    }
    if (!ok) {
        std::cerr << "contention: the load did not start" << std::endl;
        return -1;
    }
    return 0;
}

// Per block: --itl_core's execution-time stats and the chip HBM utilization of all load cores.
// Writes itl_blocks.csv when out is open.
void
summarizeBlocks(std::vector<blockRecord> &blocks,
                const std::vector<int> &cores,
                const std::vector<execLoops::samples_t> &samples,
                size_t itl_idx,
                double hbm_bytes,
                double peak_gbps,
                std::ofstream &out) {
    if (out.is_open()) {
        out << "bg_page,pair,arm,nc,n,p50_us,p90_us,p99_us,p999_us,max_us,mean_us,std_us,"
               "chip_hbm_gbps,chip_hbm_util,bg_gbps,bg_path\n";
    }
    for (auto &b : blocks) {
        std::vector<itlStats> per_core;
        double execs = 0;
        for (const auto &core_samples : samples) {
            per_core.push_back(summarizeUs(durationsUs(core_samples, b.t0Ns, b.t1Ns)));
            execs += static_cast<double>(per_core.back().n);
        }
        const double secs = static_cast<double>(b.t1Ns - b.t0Ns) / 1e9;
        const double hbm_gbps = hbm_bytes > 0 ? execs * hbm_bytes / secs / 1e9 :
                                                std::numeric_limits<double>::quiet_NaN();
        b.itl = per_core[itl_idx];
        b.util = hbm_gbps / peak_gbps;
        for (size_t i = 0; out.is_open() && i < cores.size(); ++i) {
            const itlStats &s = per_core[i];
            out << b.page << ',' << b.pair << ',' << b.arm << ',' << cores[i] << ',' << s.n << ','
                << std::fixed << std::setprecision(2) << s.p50 << ',' << s.p90 << ',' << s.p99
                << ',' << s.p999 << ',' << s.max << ',' << s.mean << ',' << s.stdev << ','
                << std::setprecision(1) << hbm_gbps << ',' << std::setprecision(4) << b.util << ','
                << std::setprecision(3) << b.bgGbps << ',' << b.path << '\n';
        }
    }
}

// Per page: medians over pairs of the B-vs-A change in p50/p99, with the sign-flip p-value.
// blocks holds the two arms of every pair next to each other, pairs per page in a row.
void
reportItl(const std::vector<blockRecord> &blocks,
          int itl_core,
          double peak_gbps,
          std::ofstream &out) {
    const int pairs = xferBenchConfig::contention_pairs;
    const double util_target = xferBenchConfig::util_target_pct / 100.0;
    std::array<char, 1024> line{};
    std::snprintf(line.data(),
                  line.size(),
                  "==== Decode ITL, core %d, %d A/B pairs x %u ms, HBM peak %.0f GB/s ====",
                  itl_core,
                  pairs,
                  xferBenchConfig::contention_block_ms,
                  peak_gbps);
    std::cout << line.data() << std::endl;
    std::snprintf(line.data(),
                  line.size(),
                  "%-6s %10s %10s %24s %7s %10s %10s %24s %7s %7s %7s %8s",
                  "page",
                  "A_p50_us",
                  "B_p50_us",
                  "dp50% med [min, max]",
                  "p",
                  "A_p99_us",
                  "B_p99_us",
                  "dp99% med [min, max]",
                  "p",
                  "A_util",
                  "B_util",
                  "bg_GB/s");
    std::cout << line.data() << std::endl;
    if (out.is_open()) {
        out << "bg_page,itl_nc,pairs,A_p50_us,B_p50_us,dp50_pct_median,dp50_pct_min,"
               "dp50_pct_max,p_signflip_p50,A_p99_us,B_p99_us,dp99_pct_median,dp99_pct_min,"
               "dp99_pct_max,p_signflip_p99,A_jitter_us,B_jitter_us,A_util,B_util,"
               "util_target_met,bg_gbps_median\n";
    }
    const size_t per_page = 2 * static_cast<size_t>(pairs);
    for (size_t first = 0; first + per_page <= blocks.size(); first += per_page) {
        const size_t page = blocks[first].page;
        std::vector<double> d50, d99, a50, b50, a99, b99, aj, bj, au, bu, bg;
        for (size_t k = first; k < first + per_page; k += 2) {
            const bool a_first = blocks[k].arm == 'A';
            const blockRecord &a = blocks[a_first ? k : k + 1];
            const blockRecord &b = blocks[a_first ? k + 1 : k];
            if (a.itl.n == 0 || b.itl.n == 0) {
                std::cout << "contention: " << sizeStr(page) << " pair " << a.pair
                          << " left out: no execution on core " << itl_core
                          << " ran entirely inside the arm " << (a.itl.n == 0 ? 'A' : 'B')
                          << " block" << std::endl;
                continue;
            }
            d50.push_back((b.itl.p50 - a.itl.p50) / a.itl.p50 * 100);
            d99.push_back((b.itl.p99 - a.itl.p99) / a.itl.p99 * 100);
            a50.push_back(a.itl.p50);
            b50.push_back(b.itl.p50);
            a99.push_back(a.itl.p99);
            b99.push_back(b.itl.p99);
            aj.push_back(a.itl.p99 - a.itl.p50);
            bj.push_back(b.itl.p99 - b.itl.p50);
            if (std::isfinite(a.util) && std::isfinite(b.util)) {
                au.push_back(a.util);
                bu.push_back(b.util);
            }
            bg.push_back(b.bgGbps);
        }
        if (d50.empty()) {
            std::cout << "contention: " << sizeStr(page) << " not reported: no pair has an "
                      << "execution on core " << itl_core << " inside both blocks; raise "
                      << "--contention_block_ms above the NEFF's execution time" << std::endl;
            continue;
        }
        const double p50 = signFlipP(d50);
        const double p99 = signFlipP(d99);
        const auto [min50, max50] = std::minmax_element(d50.begin(), d50.end());
        const auto [min99, max99] = std::minmax_element(d99.begin(), d99.end());
        // NaN, and no verdict, when the HBM bytes per execution are unknown
        const double a_util = medianOf(au);
        const char *met = std::isnan(a_util) ? "" : a_util >= util_target ? "1" : "0";
        if (out.is_open()) {
            out << page << ',' << itl_core << ',' << d50.size() << std::fixed
                << std::setprecision(2) << ',' << medianOf(a50) << ',' << medianOf(b50)
                << std::setprecision(3) << ',' << medianOf(d50) << ',' << *min50 << ',' << *max50
                << std::setprecision(4) << ',' << p50 << std::setprecision(2) << ','
                << medianOf(a99) << ',' << medianOf(b99) << std::setprecision(3) << ','
                << medianOf(d99) << ',' << *min99 << ',' << *max99 << std::setprecision(4) << ','
                << p99 << std::setprecision(2) << ',' << medianOf(aj) << ',' << medianOf(bj)
                << std::setprecision(4) << ',' << a_util << ',' << medianOf(bu) << ',' << met
                << std::setprecision(3) << ',' << medianOf(bg) << '\n';
        }
        std::snprintf(line.data(),
                      line.size(),
                      "%-6s %10.1f %10.1f %+8.2f [%+6.2f, %+6.2f] %7.3f %10.1f %10.1f %+8.2f "
                      "[%+6.2f, %+6.2f] %7.3f %6.1f%% %6.1f%% %8.2f%s",
                      sizeStr(page).c_str(),
                      medianOf(a50),
                      medianOf(b50),
                      medianOf(d50),
                      *min50,
                      *max50,
                      p50,
                      medianOf(a99),
                      medianOf(b99),
                      medianOf(d99),
                      *min99,
                      *max99,
                      p99,
                      a_util * 100,
                      medianOf(bu) * 100,
                      medianOf(bg),
                      a_util < util_target ? "  <-- arm A below the HBM utilization target" : "");
        std::cout << line.data() << std::endl;
    }
}

} // namespace

bool
xferBenchNixlWorker::isDecodeSide() {
    return xferBenchConfig::op_type == XFERBENCH_OP_WRITE ? isTarget() : isInitiator();
}

int
xferBenchNixlWorker::runContention(const list_maker_t &make_lists) {
    const bool is_write = xferBenchConfig::op_type == XFERBENCH_OP_WRITE;
    const bool decode_side = isDecodeSide();
    const int peer = isInitiator() ? 1 : 0;
    const nixl_mem_t remote_seg =
        xferBenchConfig::target_seg_type == XFERBENCH_SEG_TYPE_DRAM ? DRAM_SEG : VRAM_SEG;

    std::optional<notifDrain> drain;
    if (isTarget()) {
        drain.emplace(*agent);
    }
    neuronLoad load;
    if (startLoad(*rt, load, decode_side, peer) != 0) {
        return -1;
    }

    std::vector<blockRecord> blocks;
    const size_t depth = static_cast<size_t>(std::max(1, xferBenchConfig::pipeline_depth));
    const auto settle = std::chrono::milliseconds(xferBenchConfig::contention_settle_ms);
    const auto block = std::chrono::milliseconds(xferBenchConfig::contention_block_ms);
    for (size_t page = xferBenchConfig::start_block_size;
         page <= xferBenchConfig::max_block_size && !signaled();
         page *= 2) {
        const size_t per_req = std::max<size_t>(1, xferBenchConfig::contention_batch_bytes / page);
        const auto local = make_lists(page, per_req * depth);
        const auto remote = exchangeIOV(local, page);
        for (int pair = 0; pair < xferBenchConfig::contention_pairs; ++pair) {
            // ABBA order: even pairs run A first, odd pairs B first, so a slow drift cancels.
            const std::string_view order = pair % 2 == 0 ? "AB" : "BA";
            for (const char arm : order) {
                if (synchronize() != 0) {
                    return -1;
                }
                std::optional<backgroundTraffic> bg;
                if (isInitiator() && arm == 'B') {
                    bg.emplace(*agent, is_write ? NIXL_WRITE : NIXL_READ);
                    if (bg->start(seg_type, remote_seg, local[0], remote[0], depth) != 0) {
                        return -1;
                    }
                }
                int64_t t0_ns = 0;
                int64_t t1_ns = 0;
                if (decode_side) {
                    t0_ns = execLoops::nowNs() +
                        std::chrono::duration_cast<std::chrono::nanoseconds>(settle).count();
                    t1_ns =
                        t0_ns + std::chrono::duration_cast<std::chrono::nanoseconds>(block).count();
                    std::this_thread::sleep_for(
                        std::chrono::nanoseconds(t1_ns - execLoops::nowNs()));
                }
                // The side that runs the background stops it at the end of the decode side's
                // window: at once for READ (it is the decode side), after the barrier for WRITE.
                backgroundTraffic::result moved;
                if (bg && decode_side) {
                    moved = bg->stop();
                }
                if (synchronize() != 0) {
                    return -1;
                }
                if (bg && !decode_side) {
                    moved = bg->stop();
                }
                if (moved.failed) {
                    return -1;
                }
                double gbps =
                    moved.seconds > 0 ? static_cast<double>(moved.bytes) / moved.seconds / 1e9 : 0;
                if (bg) {
                    std::cout << "contention bg " << sizeStr(page) << " pair " << pair << ": "
                              << std::fixed << std::setprecision(2) << gbps << " GB/s; "
                              << moved.efaLine << std::endl;
                }
                if (arm == 'B' && is_write) {
                    std::array<char, 256> msg{};
                    if (isInitiator()) {
                        const std::string text = std::to_string(gbps) + " " + moved.path;
                        std::copy_n(
                            text.begin(), std::min(text.size(), msg.size() - 1), msg.begin());
                        if (rt->sendChar(msg.data(), msg.size(), peer) != 0) {
                            return -1;
                        }
                    } else {
                        if (rt->recvChar(msg.data(), msg.size(), peer) != 0) {
                            return -1;
                        }
                        std::istringstream(std::string(msg.data())) >> gbps >> moved.path;
                    }
                }
                if (decode_side) {
                    blocks.push_back({page, pair, arm, t0_ns, t1_ns, gbps, moved.path, {}, 0});
                    std::cout << "contention block " << sizeStr(page) << " pair " << pair << " arm "
                              << arm;
                    if (arm == 'B') {
                        std::cout << " bg " << std::fixed << std::setprecision(2) << gbps
                                  << " GB/s " << moved.path;
                    }
                    std::cout << std::endl;
                }
            }
        }
    }

    if (drain) {
        std::cout << "contention: target drained " << drain->count() << " notifications"
                  << std::endl;
    }
    if (!decode_side || signaled()) {
        return signaled() ? -1 : 0;
    }
    const auto samples = load.stop();
    if (load.failed()) {
        return -1;
    }

    const auto &cores = load.cores();
    const auto itl = std::find(cores.begin(), cores.end(), xferBenchConfig::itl_core);
    if (itl == cores.end()) {
        std::cout << "--itl_core " << xferBenchConfig::itl_core
                  << " is not a load core; using core " << cores.front() << std::endl;
    }
    const size_t itl_idx = itl == cores.end() ? 0 : static_cast<size_t>(itl - cores.begin());
    const double hbm_bytes =
        neuronNeffHbmBytes(xferBenchConfig::load_neff, xferBenchConfig::load_hbm_bytes);
    if (hbm_bytes <= 0) {
        std::cout << "HBM bytes per execution unknown (--load_hbm_bytes or <load_neff>.json); "
                     "utilization not reported"
                  << std::endl;
    }
    const size_t cores_per_chip = static_cast<size_t>(xferBenchConfig::cores_per_chip);
    const size_t chips = std::max<size_t>(1, (cores.size() + cores_per_chip - 1) / cores_per_chip);
    const double peak_gbps =
        static_cast<double>(xferBenchConfig::hbm_peak_gbps) * static_cast<double>(chips);

    std::ofstream blocks_csv, summary_csv;
    const std::filesystem::path out_dir = xferBenchConfig::contention_out;
    if (!out_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(out_dir, ec);
        blocks_csv.open(out_dir / "itl_blocks.csv");
        summary_csv.open(out_dir / "itl_summary.csv");
        if (!blocks_csv || !summary_csv) {
            std::cerr << "contention: cannot write to " << out_dir << std::endl;
        }
    }
    summarizeBlocks(blocks, cores, samples, itl_idx, hbm_bytes, peak_gbps, blocks_csv);
    reportItl(blocks, cores[itl_idx], peak_gbps, summary_csv);
    if (blocks_csv.is_open() && summary_csv.is_open()) {
        std::cout << "contention: wrote " << (out_dir / "itl_blocks.csv").string() << " and "
                  << (out_dir / "itl_summary.csv").string() << std::endl;
    }
    return 0;
}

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

#ifndef NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_NEURON_LOAD_H
#define NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_NEURON_LOAD_H

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

// Runs a NEFF in a loop on a set of NeuronCores, one thread per core, and records the wall
// time of every nrt_execute. This stands in for a decode step: with an HBM-bound NEFF the
// loop holds the chip's HBM busy, and the per-execution time is the step time ("ITL") that
// background RDMA into the same HBM could stretch. Uses libnrt through dlopen, like neuron.cpp.
class neuronLoad {
public:
    struct sample {
        int64_t start_ns;
        int64_t end_ns;
    };

    neuronLoad();
    ~neuronLoad();
    neuronLoad(const neuronLoad &) = delete;
    neuronLoad &
    operator=(const neuronLoad &) = delete;

    // Loads neff_path on every core in `cores` (NeuronCore indices among the visible ones;
    // empty = all visible) and allocates its input/output tensors in device memory.
    // Returns 0, or prints why and returns -1.
    int
    load(const std::string &neff_path, std::vector<int> cores);
    // Starts one nrt_execute loop thread per core (after a few warm-up executions).
    int
    start();
    // Stops and joins the loop threads.
    void
    stop();

    const std::vector<int> &
    cores() const {
        return cores_;
    }

    // Executions on core index i (into cores()) that ran entirely inside [t0, t1].
    std::vector<double>
    durationsUs(size_t i, int64_t t0_ns, int64_t t1_ns) const;

    // True when an nrt_execute failed (its loop thread stopped).
    bool
    failed() const {
        return failed_.load() != 0;
    }

    static int64_t
    nowNs();

private:
    struct core;
    std::vector<int> cores_;
    std::vector<std::unique_ptr<core>> loops_;
    std::atomic<bool> stop_{false};
    std::atomic<int> failed_{0};
};

// HBM bytes one execution of the NEFF moves: override if > 0, else "hbm_bytes" from
// <neff_path>.json (written by contrib/neuron/gen_hbm_load_neff.py), else 0 (unknown).
double
neuronNeffHbmBytes(const std::string &neff_path, uint64_t override_bytes);

// "0-3,6" -> {0,1,2,3,6}. Empty string -> empty list. Throws std::invalid_argument on a
// malformed entry.
std::vector<int>
parseCoreList(const std::string &s);

#endif // NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_NEURON_LOAD_H

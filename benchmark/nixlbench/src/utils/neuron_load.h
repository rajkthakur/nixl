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
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

// Calls exec(i) in a loop on thread i until stop() or until exec returns false, and records the
// steady-clock start and end of every call.
class execLoops {
public:
    struct sample {
        int64_t startNs;
        int64_t endNs;
    };

    using samples_t = std::vector<sample>;

    execLoops() = default;
    execLoops(const execLoops &) = delete;
    execLoops &
    operator=(const execLoops &) = delete;

    ~execLoops() {
        stop();
    }

    void
    start(size_t threads, std::function<bool(size_t)> exec);

    // Joins the threads and hands over the samples of each, in start order.
    std::vector<samples_t>
    stop();

    [[nodiscard]] bool
    failed() const noexcept {
        return failed_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] static int64_t
    nowNs();

private:
    struct alignas(64) slot {
        samples_t samples;
    };

    std::function<bool(size_t)> exec_;
    std::vector<slot> slots_;
    std::vector<std::jthread> threads_;
    std::atomic<bool> failed_{false};
};

// Durations in us of the samples that lie entirely inside [t0_ns, t1_ns]. samples must be in
// start order, as stop() returns them.
[[nodiscard]] std::vector<double>
durationsUs(const execLoops::samples_t &samples, int64_t t0_ns, int64_t t1_ns);

// Runs a NEFF in a loop on a set of NeuronCores, one thread per core, through libnrt (loaded at
// run time, as in neuron.cpp). With an HBM-bound NEFF this holds the chip's HBM busy as a decode
// step does, and the per-execution time is the step time that transfers into the same HBM can
// stretch.
class neuronLoad {
public:
    neuronLoad();
    ~neuronLoad();
    neuronLoad(const neuronLoad &) = delete;
    neuronLoad &
    operator=(const neuronLoad &) = delete;

    // cores are indices among the visible NeuronCores; empty means all visible. Loads the NEFF
    // and its tensors on every core. Returns 0, or prints why and returns -1.
    [[nodiscard]] int
    load(const std::string &neff_path, std::vector<int> cores);

    // A few warm-up executions per core, then one loop thread per core.
    [[nodiscard]] int
    start();

    // Element i holds the executions on cores()[i].
    std::vector<execLoops::samples_t>
    stop() {
        return loops_.stop();
    }

    [[nodiscard]] bool
    failed() const noexcept {
        return loops_.failed();
    }

    [[nodiscard]] const std::vector<int> &
    cores() const noexcept {
        return cores_;
    }

private:
    struct model;

    std::vector<int> cores_;
    std::vector<std::unique_ptr<model>> models_;
    // Declared last, so its threads are joined before the models they run are freed.
    execLoops loops_;
};

// HBM bytes one execution of the NEFF moves: override_bytes if > 0, else "hbm_bytes" from
// <neff_path>.json (written by contrib/neuron/gen_hbm_load_neff.py), else 0 (unknown).
[[nodiscard]] double
neuronNeffHbmBytes(const std::string &neff_path, uint64_t override_bytes);

// "0-3,6" -> {0, 1, 2, 3, 6}; "" -> {}. Throws std::invalid_argument on a malformed entry, a
// reversed range or a core above maxNeuronCore.
constexpr int maxNeuronCore = 4095;

[[nodiscard]] std::vector<int>
parseCoreList(std::string_view list);

#endif // NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_NEURON_LOAD_H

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

#include "neuron_load.h"
#include "neuron.h"

#include <dlfcn.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <stop_token>
#include <system_error>
#include <utility>

#if __has_include(<nrt/nrt.h>) && __has_include(<nrt/nrt_experimental.h>)
#define NIXLBENCH_HAVE_NRT_HEADERS 1
#include <nrt/nrt.h>
#include <nrt/nrt_experimental.h>
#else
#define NIXLBENCH_HAVE_NRT_HEADERS 0
#endif

int64_t
execLoops::nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void
execLoops::start(size_t threads, std::function<bool(size_t)> exec) {
    stop();
    exec_ = std::move(exec);
    failed_.store(false, std::memory_order_relaxed);
    slots_ = std::vector<slot>(threads);
    threads_.reserve(threads);
    for (size_t i = 0; i < threads; ++i) {
        threads_.emplace_back([this, i](std::stop_token stop) {
            samples_t &samples = slots_[i].samples;
            while (!stop.stop_requested()) {
                const int64_t start_ns = nowNs();
                const bool ok = exec_(i);
                const int64_t end_ns = nowNs();
                if (!ok) {
                    // Relaxed: the flag carries no data; join() orders the samples.
                    failed_.store(true, std::memory_order_relaxed);
                    return;
                }
                samples.push_back({start_ns, end_ns});
            }
        });
    }
}

std::vector<execLoops::samples_t>
execLoops::stop() {
    for (auto &thread : threads_) {
        thread.request_stop();
    }
    threads_.clear();
    std::vector<samples_t> samples;
    samples.reserve(slots_.size());
    for (auto &s : slots_) {
        samples.push_back(std::move(s.samples));
    }
    slots_.clear();
    return samples;
}

std::vector<double>
durationsUs(const execLoops::samples_t &samples, int64_t t0_ns, int64_t t1_ns) {
    auto it = std::lower_bound(samples.begin(),
                               samples.end(),
                               t0_ns,
                               [](const execLoops::sample &s, int64_t t) { return s.startNs < t; });
    std::vector<double> us;
    for (; it != samples.end() && it->endNs <= t1_ns; ++it) {
        us.push_back(static_cast<double>(it->endNs - it->startNs) / 1e3);
    }
    return us;
}

std::vector<int>
parseCoreList(std::string_view list) {
    const auto core = [](std::string_view s) {
        int value = -1;
        const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), value);
        if (s.empty() || ec != std::errc{} || ptr != s.data() + s.size() || value < 0 ||
            value > maxNeuronCore) {
            throw std::invalid_argument("bad NeuronCore '" + std::string(s) + "'");
        }
        return value;
    };
    std::vector<int> cores;
    while (!list.empty()) {
        const size_t comma = list.find(',');
        const std::string_view item = list.substr(0, comma);
        list = comma == std::string_view::npos ? std::string_view() : list.substr(comma + 1);
        if (item.empty()) {
            continue;
        }
        const size_t dash = item.find('-');
        if (dash == std::string_view::npos) {
            cores.push_back(core(item));
            continue;
        }
        const int lo = core(item.substr(0, dash));
        const int hi = core(item.substr(dash + 1));
        if (lo > hi) {
            throw std::invalid_argument("reversed NeuronCore range '" + std::string(item) + "'");
        }
        for (int c = lo; c <= hi; ++c) {
            cores.push_back(c);
        }
    }
    return cores;
}

double
neuronNeffHbmBytes(const std::string &neff_path, uint64_t override_bytes) {
    if (override_bytes > 0) {
        return static_cast<double>(override_bytes);
    }
    std::ifstream file(neff_path + ".json");
    if (!file) {
        return 0;
    }
    const std::string json((std::istreambuf_iterator<char>(file)),
                           std::istreambuf_iterator<char>());
    const size_t key = json.find("\"hbm_bytes\"");
    const size_t colon = key == std::string::npos ? key : json.find(':', key);
    if (colon == std::string::npos) {
        return 0;
    }
    std::istringstream value(json.substr(colon + 1));
    double bytes = 0;
    return value >> bytes ? bytes : 0;
}

#if NIXLBENCH_HAVE_NRT_HEADERS

namespace {

template<typename Fn>
Fn *
nrtSymbol(const char *name) {
    void *lib = neuronLibnrt();
    return lib ? reinterpret_cast<Fn *>(dlsym(lib, name)) : nullptr;
}

// The libnrt entry point for sym, typed from the NRT header: nixlbench does not link libnrt.
#define NRT_SYMBOL(sym) nrtSymbol<decltype(::sym)>(#sym)

template<typename Fn, typename... Args>
bool
nrtCall(const char *name, Fn *fn, Args &&...args) {
    if (!fn) {
        std::cerr << "neuronLoad: libnrt has no " << name << std::endl;
        return false;
    }
    const NRT_STATUS status = fn(std::forward<Args>(args)...);
    if (status != NRT_SUCCESS) {
        std::cerr << "neuronLoad: " << name << " failed: " << static_cast<int>(status) << std::endl;
        return false;
    }
    return true;
}

#define NRT_CALL(sym, ...) nrtCall(#sym, NRT_SYMBOL(sym), __VA_ARGS__)

struct tensorInfoFree {
    void
    operator()(nrt_tensor_info_array_t *info) const {
        NRT_CALL(nrt_free_model_tensor_info, info);
    }
};

constexpr int warmup_executions = 5;

} // namespace

struct neuronLoad::model {
    model() = default;
    model(const model &) = delete;
    model &
    operator=(const model &) = delete;

    ~model() {
        if (const auto destroy_set = NRT_SYMBOL(nrt_destroy_tensor_set)) {
            for (nrt_tensor_set_t **set : {&in, &out}) {
                if (*set) {
                    destroy_set(set);
                }
            }
        }
        if (const auto free_tensor = NRT_SYMBOL(nrt_tensor_free)) {
            for (nrt_tensor_t *t : tensors) {
                free_tensor(&t);
            }
        }
        if (handle) {
            NRT_CALL(nrt_unload, handle);
        }
    }

    nrt_model_t *handle = nullptr;
    nrt_tensor_set_t *in = nullptr;
    nrt_tensor_set_t *out = nullptr;
    std::vector<nrt_tensor_t *> tensors;
};

neuronLoad::neuronLoad() = default;

neuronLoad::~neuronLoad() = default;

int
neuronLoad::load(const std::string &neff_path, std::vector<int> cores) {
    const int visible = neuronCoreCount(); // runs nrt_init on first use
    if (visible <= 0) {
        std::cerr << "neuronLoad: no NeuronCores visible" << std::endl;
        return -1;
    }
    std::ifstream file(neff_path, std::ios::binary);
    if (!file) {
        std::cerr << "neuronLoad: cannot read " << neff_path << std::endl;
        return -1;
    }
    const std::string neff((std::istreambuf_iterator<char>(file)),
                           std::istreambuf_iterator<char>());
    if (cores.empty()) {
        cores.resize(static_cast<size_t>(visible));
        std::iota(cores.begin(), cores.end(), 0);
    }
    for (const int c : cores) {
        if (c >= visible) {
            std::cerr << "neuronLoad: load core " << c << " is not visible; this process sees "
                      << visible << " NeuronCores (NEURON_RT_VISIBLE_CORES, NEURON_RT_NUM_CORES)"
                      << std::endl;
            return -1;
        }
    }
    models_.clear();
    models_.reserve(cores.size());
    for (const int nc : cores) {
        auto m = std::make_unique<model>();
        nrt_tensor_info_array_t *raw_info = nullptr;
        if (!NRT_CALL(nrt_load, neff.data(), neff.size(), nc, 1, &m->handle) ||
            !NRT_CALL(nrt_get_model_tensor_info, m->handle, &raw_info)) {
            return -1;
        }
        const std::unique_ptr<nrt_tensor_info_array_t, tensorInfoFree> info(raw_info);
        if (!NRT_CALL(nrt_allocate_tensor_set, &m->in) ||
            !NRT_CALL(nrt_allocate_tensor_set, &m->out)) {
            return -1;
        }
        m->tensors.reserve(info->tensor_count);
        for (uint64_t i = 0; i < info->tensor_count; ++i) {
            const nrt_tensor_info_t &ti = info->tensor_array[i];
            nrt_tensor_t *t = nullptr;
            if (!NRT_CALL(
                    nrt_tensor_allocate, NRT_TENSOR_PLACEMENT_DEVICE, nc, ti.size, ti.name, &t)) {
                return -1;
            }
            m->tensors.push_back(t);
            if (!NRT_CALL(nrt_tensor_memset, t, 0, 0, ti.size)) {
                return -1;
            }
            if (ti.usage == NRT_TENSOR_USAGE_INPUT &&
                !NRT_CALL(nrt_add_tensor_to_tensor_set, m->in, ti.name, t)) {
                return -1;
            }
            if (ti.usage == NRT_TENSOR_USAGE_OUTPUT &&
                !NRT_CALL(nrt_add_tensor_to_tensor_set, m->out, ti.name, t)) {
                return -1;
            }
        }
        models_.push_back(std::move(m));
    }
    cores_ = std::move(cores);
    std::cout << "neuronLoad: loaded " << neff_path << " on " << cores_.size() << " cores"
              << std::endl;
    return 0;
}

int
neuronLoad::start() {
    const auto execute = NRT_SYMBOL(nrt_execute);
    if (!execute) {
        std::cerr << "neuronLoad: libnrt has no nrt_execute" << std::endl;
        return -1;
    }
    for (const auto &m : models_) {
        for (int i = 0; i < warmup_executions; ++i) {
            if (!NRT_CALL(nrt_execute, m->handle, m->in, m->out)) {
                return -1;
            }
        }
    }
    try {
        loops_.start(models_.size(), [this, execute](size_t i) {
            const model &m = *models_[i];
            const NRT_STATUS status = execute(m.handle, m.in, m.out);
            if (status != NRT_SUCCESS) {
                std::cerr << "neuronLoad: nrt_execute on core " << cores_[i]
                          << " failed: " << static_cast<int>(status) << std::endl;
                return false;
            }
            return true;
        });
    }
    catch (const std::system_error &e) {
        std::cerr << "neuronLoad: cannot start the load threads: " << e.what() << std::endl;
        loops_.stop();
        return -1;
    }
    return 0;
}

#else // !NIXLBENCH_HAVE_NRT_HEADERS

struct neuronLoad::model {};

neuronLoad::neuronLoad() = default;

neuronLoad::~neuronLoad() = default;

int
neuronLoad::load(const std::string &, std::vector<int>) {
    std::cerr << "neuronLoad: nixlbench was built without the Neuron runtime headers "
                 "(nrt/nrt.h); set -Dneuron_inc_path"
              << std::endl;
    return -1;
}

int
neuronLoad::start() {
    return -1;
}

#endif // NIXLBENCH_HAVE_NRT_HEADERS

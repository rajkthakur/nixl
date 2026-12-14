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

#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>

#if __has_include(<nrt/nrt.h>) && __has_include(<nrt/nrt_experimental.h>)
#define NIXLBENCH_HAVE_NRT_HEADERS 1
#include <nrt/nrt.h>
#include <nrt/nrt_experimental.h>
#else
#define NIXLBENCH_HAVE_NRT_HEADERS 0
#endif

int64_t
neuronLoad::nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

std::vector<int>
parseCoreList(const std::string &s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) {
            continue;
        }
        const auto dash = item.find('-');
        if (dash == std::string::npos) {
            out.push_back(std::stoi(item));
        } else {
            const int lo = std::stoi(item.substr(0, dash)), hi = std::stoi(item.substr(dash + 1));
            for (int c = lo; c <= hi; c++) {
                out.push_back(c);
            }
        }
    }
    return out;
}

double
neuronNeffHbmBytes(const std::string &neff_path, uint64_t override_bytes) {
    if (override_bytes > 0) {
        return double(override_bytes);
    }
    std::ifstream f(neff_path + ".json");
    if (!f) {
        return 0;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string js = ss.str();
    const auto k = js.find("\"hbm_bytes\"");
    if (k == std::string::npos) {
        return 0;
    }
    const auto colon = js.find(':', k);
    if (colon == std::string::npos) {
        return 0;
    }
    try {
        return std::stod(js.substr(colon + 1));
    }
    catch (const std::exception &) {
        return 0;
    }
}

#if NIXLBENCH_HAVE_NRT_HEADERS

namespace {

void *
libnrt() {
    static void *const handle = []() -> void * {
        for (const char *p : {"/opt/aws/neuron/lib/libnrt.so.1", "libnrt.so.1"}) {
            if (void *h = dlopen(p, RTLD_NOW)) {
                return h;
            }
        }
        return nullptr;
    }();
    return handle;
}

// The real libnrt entry point for `sym`, typed from the NRT header (no link-time dependency).
#define NRT_FN(sym)                                                                         \
    ([]() {                                                                                 \
        static const auto fn =                                                              \
            reinterpret_cast<decltype(&::sym)>(libnrt() ? dlsym(libnrt(), #sym) : nullptr); \
        return fn;                                                                          \
    }())

#define NRT_CALL(expr_fn, ...)                                                        \
    do {                                                                              \
        auto _fn = NRT_FN(expr_fn);                                                   \
        if (!_fn) {                                                                   \
            std::cerr << "neuronLoad: libnrt has no " #expr_fn << std::endl;          \
            return -1;                                                                \
        }                                                                             \
        const NRT_STATUS _s = _fn(__VA_ARGS__);                                       \
        if (_s != NRT_SUCCESS) {                                                      \
            std::cerr << "neuronLoad: " #expr_fn " failed: " << int(_s) << std::endl; \
            return -1;                                                                \
        }                                                                             \
    } while (0)

} // namespace

struct neuronLoad::core {
    int nc = 0;
    nrt_model_t *model = nullptr;
    nrt_tensor_set_t *in = nullptr;
    nrt_tensor_set_t *out = nullptr;
    std::vector<nrt_tensor_t *> tensors;
    std::vector<sample> samples;
    std::thread th;
};

neuronLoad::neuronLoad() = default;

neuronLoad::~neuronLoad() {
    stop();
    for (auto &c : loops_) {
        if (c->in) {
            NRT_FN(nrt_destroy_tensor_set)(&c->in);
        }
        if (c->out) {
            NRT_FN(nrt_destroy_tensor_set)(&c->out);
        }
        for (auto *t : c->tensors) {
            NRT_FN(nrt_tensor_free)(&t);
        }
        if (c->model) {
            NRT_FN(nrt_unload)(c->model);
        }
    }
}

int
neuronLoad::load(const std::string &neff_path, std::vector<int> cores) {
    if (neuronCoreCount() <= 0) { // also runs nrt_init
        std::cerr << "neuronLoad: no NeuronCores visible" << std::endl;
        return -1;
    }
    std::ifstream f(neff_path, std::ios::binary);
    if (!f) {
        std::cerr << "neuronLoad: cannot read " << neff_path << std::endl;
        return -1;
    }
    const std::string neff((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (cores.empty()) {
        for (int c = 0; c < neuronCoreCount(); c++) {
            cores.push_back(c);
        }
    }
    for (int c : cores) {
        if (c < 0 || c >= neuronCoreCount()) {
            std::cerr << "neuronLoad: load core " << c << " is not visible; this process sees "
                      << neuronCoreCount()
                      << " NeuronCores (NEURON_RT_VISIBLE_CORES / NEURON_RT_NUM_CORES)"
                      << std::endl;
            return -1;
        }
    }
    cores_ = cores;
    for (int nc : cores_) {
        auto c = std::make_unique<core>();
        c->nc = nc;
        NRT_CALL(nrt_load, neff.data(), neff.size(), nc, 1, &c->model);
        nrt_tensor_info_array_t *info = nullptr;
        NRT_CALL(nrt_get_model_tensor_info, c->model, &info);
        NRT_CALL(nrt_allocate_tensor_set, &c->in);
        NRT_CALL(nrt_allocate_tensor_set, &c->out);
        for (uint64_t i = 0; i < info->tensor_count; i++) {
            const nrt_tensor_info_t &ti = info->tensor_array[i];
            nrt_tensor_t *t = nullptr;
            NRT_CALL(nrt_tensor_allocate, NRT_TENSOR_PLACEMENT_DEVICE, nc, ti.size, ti.name, &t);
            c->tensors.push_back(t);
            NRT_CALL(nrt_tensor_memset, t, 0, 0, ti.size);
            if (ti.usage == NRT_TENSOR_USAGE_INPUT) {
                NRT_CALL(nrt_add_tensor_to_tensor_set, c->in, ti.name, t);
            } else if (ti.usage == NRT_TENSOR_USAGE_OUTPUT) {
                NRT_CALL(nrt_add_tensor_to_tensor_set, c->out, ti.name, t);
            }
        }
        NRT_CALL(nrt_free_model_tensor_info, info);
        c->samples.reserve(size_t(4) << 20);
        loops_.push_back(std::move(c));
    }
    std::cout << "neuronLoad: loaded " << neff_path << " on " << cores_.size() << " cores"
              << std::endl;
    return 0;
}

int
neuronLoad::start() {
    const auto exec = NRT_FN(nrt_execute);
    if (!exec) {
        std::cerr << "neuronLoad: libnrt has no nrt_execute" << std::endl;
        return -1;
    }
    for (auto &c : loops_) {
        for (int i = 0; i < 5; i++) {
            NRT_CALL(nrt_execute, c->model, c->in, c->out);
        }
    }
    stop_ = false;
    for (auto &c : loops_) {
        core *p = c.get();
        p->th = std::thread([this, p, exec] {
            while (!stop_.load(std::memory_order_relaxed)) {
                const int64_t t0 = nowNs();
                const NRT_STATUS s = exec(p->model, p->in, p->out);
                const int64_t t1 = nowNs();
                if (s != NRT_SUCCESS) {
                    std::cerr << "neuronLoad: nrt_execute on core " << p->nc
                              << " failed: " << int(s) << std::endl;
                    failed_ = 1;
                    return;
                }
                if (p->samples.size() < p->samples.capacity()) {
                    p->samples.push_back({t0, t1});
                }
            }
        });
    }
    return 0;
}

void
neuronLoad::stop() {
    stop_ = true;
    for (auto &c : loops_) {
        if (c->th.joinable()) {
            c->th.join();
        }
    }
}

std::vector<double>
neuronLoad::durationsUs(size_t i, int64_t t0_ns, int64_t t1_ns) const {
    std::vector<double> out;
    for (const auto &s : loops_.at(i)->samples) {
        if (s.start_ns >= t0_ns && s.end_ns <= t1_ns) {
            out.push_back(double(s.end_ns - s.start_ns) / 1e3);
        }
    }
    return out;
}

#else // !NIXLBENCH_HAVE_NRT_HEADERS

struct neuronLoad::core {};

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

void
neuronLoad::stop() {}

std::vector<double>
neuronLoad::durationsUs(size_t, int64_t, int64_t) const {
    return {};
}

#endif // NIXLBENCH_HAVE_NRT_HEADERS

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

// Progress-thread pacing on a mocked loopback fabric (see libfabric_mock_loopback.h).
// pthrDelay must bound how long an idle progress thread sleeps, not delay work:
//  - a post made while the thread sleeps is posted and completed without waiting out the
//    delay (the post wakes the thread, and the thread does not sleep while it is in flight);
//  - the notification of a write is delivered without waiting out the delay;
//  - once idle, the thread sleeps again, also after a write failed with a CQ error, so
//    pthrDelay still saves CPU;
//  - it polls while a write is in flight or a notification waits for its data, but not
//    forever: a write that never completes or a notification whose data never arrives stops
//    keeping it awake after the stall limit (100 ms).
// The delay used here (200 ms) is far above any time the checks allow (50 ms), so a thread
// that sleeps through work fails them.

#include <time.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "../../utils/libfabric/libfabric_mock_loopback.h"
#include "libfabric_backend.h"
#include "test_utils.h"

using namespace std;
using namespace std::chrono;

static const size_t kFakeRails = 4;
static const string kAgent("PtPacingAgent");
static const uint64_t kLongDelayUs = 200000; // 200 ms
static const milliseconds kMaxLatency(50);
static const seconds kDeadline(10);
// Past NIXL_LIBFABRIC_PROGRESS_STALL_LIMIT (100 ms) in libfabric_backend.cpp
static const milliseconds kPastStallLimit(150);

extern "C" int
__wrap_numa_max_node() {
    return 1;
}

extern "C" int
__wrap_numa_num_configured_nodes() {
    return 2;
}

extern "C" int
__wrap_fi_getinfo(uint32_t /*version*/,
                  const char * /*node*/,
                  const char * /*service*/,
                  uint64_t /*flags*/,
                  const struct fi_info * /*hints*/,
                  struct fi_info **info) {
    *info = mock_fi_info_chain(kFakeRails, 100ull * NIXL_LIBFABRIC_GIGA);
    // As EFA: RMA addresses are virtual addresses, which the loopback write copies to directly
    for (fi_info *fi = *info; fi; fi = fi->next) {
        fi->domain_attr->mr_mode = FI_MR_VIRT_ADDR | FI_MR_PROV_KEY;
    }
    return 0;
}

extern "C" int
__wrap_fi_fabric(struct fi_fabric_attr * /*attr*/, struct fid_fabric **fabric, void * /*context*/) {
    *fabric = mock_fabric_create();
    return 0;
}

namespace {

double
processCpuSeconds() {
    timespec ts{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

int
fail(const string &name, const string &why) {
    cerr << "FAIL " << name << ": " << why << endl;
    return 1;
}

// One engine with the progress thread on, and a buffer whose halves are the source and the
// destination of same-agent writes (as in libfabric_cq_error_test)
class Fixture {
public:
    Fixture(uint64_t pthr_delay_us, const string &spin_us, size_t descs, size_t desc_size)
        : descs_(descs),
          desc_size_(desc_size) {
        if (!spin_us.empty()) {
            params_["progress_spin_us"] = spin_us;
        }
        nixlBackendInitParams init;
        init.localAgent = kAgent;
        init.type = "LIBFABRIC";
        init.customParams = &params_;
        init.enableProgTh = true;
        init.pthrDelay = pthr_delay_us;
        engine_ = make_unique<nixlLibfabricEngine>(&init);
        nixl_exit_on_failure(!engine_->getInitErr(), "Failed to initialize engine", kAgent);

        buf_.assign(2 * descs_ * desc_size_, 0);
        nixlBlobDesc reg;
        reg.addr = reinterpret_cast<uintptr_t>(buf_.data());
        reg.len = buf_.size();
        reg.devId = 0;
        nixl_exit_on_failure(
            engine_->registerMem(reg, DRAM_SEG, local_md_), "registerMem failed", kAgent);
        nixl_exit_on_failure(
            engine_->loadLocalMD(local_md_, remote_md_), "loadLocalMD failed", kAgent);

        for (size_t k = 0; k < descs_; k++) {
            nixlMetaDesc d;
            d.addr = reinterpret_cast<uintptr_t>(buf_.data() + k * desc_size_);
            d.len = desc_size_;
            d.devId = 0;
            d.metadataP = local_md_;
            src_.addDesc(d);
            d.addr = reinterpret_cast<uintptr_t>(buf_.data() + (descs_ + k) * desc_size_);
            d.metadataP = remote_md_;
            dst_.addDesc(d);
        }
    }

    ~Fixture() {
        engine_->unloadMD(remote_md_);
        engine_->deregisterMem(local_md_);
        engine_.reset();
    }

    // Prepares and posts one WRITE of all descriptors, with a notification unless @p notif is
    // empty. Returns postXfer's status.
    nixl_status_t
    post(const string &notif, nixlBackendReqH *&handle) {
        opt_ = nixl_opt_b_args_t();
        opt_.hasNotif = !notif.empty();
        opt_.notifMsg = notif;
        handle = nullptr;
        if (engine_->prepXfer(NIXL_WRITE, src_, dst_, kAgent, handle, &opt_) != NIXL_SUCCESS) {
            return NIXL_ERR_BACKEND;
        }
        memset(buf_.data(), 0x5a, descs_ * desc_size_);
        memset(buf_.data() + descs_ * desc_size_, 0, descs_ * desc_size_);
        return engine_->postXfer(NIXL_WRITE, src_, dst_, kAgent, handle, &opt_);
    }

    nixl_status_t
    check(nixlBackendReqH *handle) {
        return engine_->checkXfer(handle);
    }

    size_t
    notifCount() {
        notif_list_t notifs;
        engine_->getNotifs(notifs);
        return notifs.size();
    }

    // Posts one WRITE of all descriptors and waits for it. Returns the transfer status, and
    // the time from postXfer to completion and, with a notification, to its delivery.
    nixl_status_t
    write(const string &notif, microseconds &xfer_time, microseconds &notif_time) {
        nixlBackendReqH *handle = nullptr;
        const auto start = steady_clock::now();
        const auto deadline = start + kDeadline;
        nixl_status_t status = post(notif, handle);
        if (!handle) {
            return status;
        }
        nixl_opt_b_args_t &opt = opt_;
        while (status == NIXL_IN_PROG && steady_clock::now() < deadline) {
            status = engine_->checkXfer(handle);
        }
        xfer_time = duration_cast<microseconds>(steady_clock::now() - start);

        notif_time = microseconds(0);
        if (status == NIXL_SUCCESS && opt.hasNotif) {
            notif_list_t notifs;
            while (notifs.empty() && steady_clock::now() < deadline) {
                engine_->getNotifs(notifs);
            }
            notif_time = duration_cast<microseconds>(steady_clock::now() - start);
            if (notifs.size() != 1 || notifs[0].second != notif) {
                return NIXL_ERR_MISMATCH;
            }
        }
        if (status == NIXL_SUCCESS) {
            for (size_t i = 0; i < descs_ * desc_size_; i++) {
                if (buf_[descs_ * desc_size_ + i] != 0x5a) {
                    return NIXL_ERR_MISMATCH;
                }
            }
            engine_->releaseReqH(handle);
        }
        // A failed handle is not released: it may still have writes in flight
        return status;
    }

    // Process CPU time over @p window while this thread sleeps, after every CQ has drained
    double
    idleCpuSeconds(milliseconds window) {
        const auto deadline = steady_clock::now() + kDeadline;
        while (!mock_loopback_settled() && steady_clock::now() < deadline) {
            this_thread::sleep_for(milliseconds(1));
        }
        const double cpu0 = processCpuSeconds();
        this_thread::sleep_for(window);
        return processCpuSeconds() - cpu0;
    }

private:
    size_t descs_;
    size_t desc_size_;
    nixl_b_params_t params_;
    unique_ptr<nixlLibfabricEngine> engine_;
    vector<uint8_t> buf_;
    nixlBackendMD *local_md_ = nullptr;
    nixlBackendMD *remote_md_ = nullptr;
    nixl_meta_dlist_t src_{DRAM_SEG};
    nixl_meta_dlist_t dst_{DRAM_SEG};
    nixl_opt_b_args_t opt_;
};

// Process CPU time over @p window while this thread sleeps
double
cpuSecondsOver(milliseconds window) {
    const double cpu0 = processCpuSeconds();
    this_thread::sleep_for(window);
    return processCpuSeconds() - cpu0;
}

// With no spin window the thread is in its idle wait whenever this thread posts, so every post
// has to wake it, and the thread must not sleep while the write is in flight.
int
testPostWakesIdleThread() {
    const string name = "post_wakes_idle_thread";
    cout << "--- " << name << endl;
    Fixture f(kLongDelayUs, "0", 1, 4096);
    mock_loopback_arm(-1, 0);
    for (int i = 0; i < 5; i++) {
        this_thread::sleep_for(milliseconds(20)); // let the thread go back to its wait
        microseconds xfer_time, notif_time;
        const nixl_status_t status = f.write("", xfer_time, notif_time);
        cout << "iter=" << i << " status=" << status << " xfer_us=" << xfer_time.count() << endl;
        if (status != NIXL_SUCCESS) {
            return fail(name, "write failed");
        }
        if (xfer_time > kMaxLatency) {
            return fail(name, "write waited for the progress thread's sleep");
        }
    }
    cout << "PASS " << name << endl;
    return 0;
}

// Default spin window (50 us here): the write completes and its notification is delivered
// without a sleep in between. The notification is sent after the writes are queued, and its
// send wakes the thread too.
int
testNotificationWithoutSleep() {
    const string name = "notification_without_sleep";
    cout << "--- " << name << endl;
    Fixture f(kLongDelayUs, "", 16, 4096);
    mock_loopback_arm(-1, 0);
    for (int i = 0; i < 5; i++) {
        this_thread::sleep_for(milliseconds(20));
        microseconds xfer_time, notif_time;
        const string notif = "pacing-" + to_string(i);
        const nixl_status_t status = f.write(notif, xfer_time, notif_time);
        cout << "iter=" << i << " status=" << status << " xfer_us=" << xfer_time.count()
             << " notif_us=" << notif_time.count() << endl;
        if (status != NIXL_SUCCESS) {
            return fail(name, "write or notification failed");
        }
        if (xfer_time > kMaxLatency || notif_time > kMaxLatency) {
            return fail(name, "write or notification waited for the progress thread's sleep");
        }
    }
    cout << "PASS " << name << endl;
    return 0;
}

// pthrDelay 1 ms, default spin window (50 us): once the transfers are done, the thread wakes
// about 1000 times a second, which costs far less than one core. A thread that kept polling,
// for example because a request stayed counted as in flight, would use about a full core.
int
testIdleCpu(const string &name, long fail_write_index) {
    cout << "--- " << name << endl;
    Fixture f(1000, "", 8, 4096);
    mock_loopback_arm(fail_write_index, 0);
    microseconds xfer_time, notif_time;
    // With a notification, so that every write carries remote CQ data, which is what the mock's
    // failure injection counts
    const nixl_status_t status = f.write("idle-" + name, xfer_time, notif_time);
    const nixl_status_t expected = fail_write_index >= 0 ? NIXL_ERR_BACKEND : NIXL_SUCCESS;
    cout << "status=" << status << " (expected " << expected << ")"
         << " xfer_us=" << xfer_time.count() << endl;
    if (status != expected) {
        return fail(name, "unexpected transfer status");
    }
    const milliseconds window(500);
    const double cpu = f.idleCpuSeconds(window);
    cout << "idle process CPU " << cpu * 1e3 << " ms over " << window.count() << " ms" << endl;
    if (cpu > 0.2 * duration<double>(window).count()) {
        return fail(name, "the progress thread does not sleep when idle");
    }
    cout << "PASS " << name << endl;
    return 0;
}

// A write that never completes (and so never delivers its data to the notification that
// arrived for it) keeps the thread polling, but only up to the stall limit: then pthrDelay
// saves CPU again.
int
testStalledWrite() {
    const string name = "stalled_write";
    cout << "--- " << name << endl;
    Fixture f(1000, "", 1, 4096);
    mock_loopback_arm(-1, 0);
    mock_loopback_lose_write(0, true);
    nixlBackendReqH *handle = nullptr;
    const auto start = steady_clock::now();
    const nixl_status_t status = f.post("stalled", handle);
    if (status != NIXL_IN_PROG) {
        return fail(name, "postXfer returned " + to_string(status));
    }
    const milliseconds busy_window(50);
    const double busy_cpu = cpuSecondsOver(busy_window);
    this_thread::sleep_until(start + kPastStallLimit);
    const milliseconds idle_window(300);
    const double idle_cpu = cpuSecondsOver(idle_window);
    const nixl_status_t check = f.check(handle);
    cout << "process CPU " << busy_cpu * 1e3 << " ms over the first " << busy_window.count()
         << " ms, " << idle_cpu * 1e3 << " ms over " << idle_window.count()
         << " ms past the stall limit; checkXfer=" << check << endl;
    if (check != NIXL_IN_PROG) {
        return fail(name, "the lost write completed");
    }
    if (busy_cpu < 0.5 * duration<double>(busy_window).count()) {
        return fail(name, "the progress thread does not poll while a write is in flight");
    }
    if (idle_cpu > 0.2 * duration<double>(idle_window).count()) {
        return fail(name, "the progress thread polls past the stall limit");
    }
    // The handle is not released: its write is still in flight
    cout << "PASS " << name << endl;
    return 0;
}

// Target side: a notification that arrived before its write keeps the thread polling after the
// initiator's side is done (nothing is in flight), until the stall limit.
int
testAwaitedNotification() {
    const string name = "awaited_notification";
    cout << "--- " << name << endl;
    Fixture f(kLongDelayUs, "", 1, 4096);
    mock_loopback_arm(-1, 0);
    mock_loopback_lose_write(0, false);
    nixlBackendReqH *handle = nullptr;
    const auto start = steady_clock::now();
    nixl_status_t status = f.post("awaited", handle);
    while (status == NIXL_IN_PROG && steady_clock::now() < start + kDeadline) {
        status = f.check(handle);
    }
    if (status != NIXL_SUCCESS) {
        return fail(name, "write failed: " + to_string(status));
    }
    this_thread::sleep_for(milliseconds(5)); // past the spin window
    const milliseconds busy_window(50);
    const double busy_cpu = cpuSecondsOver(busy_window);
    this_thread::sleep_until(start + kPastStallLimit);
    const milliseconds idle_window(300);
    const double idle_cpu = cpuSecondsOver(idle_window);
    const size_t notifs = f.notifCount();
    cout << "process CPU " << busy_cpu * 1e3 << " ms over " << busy_window.count()
         << " ms after the write, " << idle_cpu * 1e3 << " ms over " << idle_window.count()
         << " ms past the stall limit; notifications=" << notifs << endl;
    if (notifs != 0) {
        return fail(name, "a notification without its data was delivered");
    }
    if (busy_cpu < 0.5 * duration<double>(busy_window).count()) {
        return fail(name, "the progress thread does not poll for an awaited notification");
    }
    if (idle_cpu > 0.1 * duration<double>(idle_window).count()) {
        return fail(name, "the progress thread polls past the stall limit");
    }
    cout << "PASS " << name << endl;
    return 0;
}

} // namespace

int
main() {
    mock_loopback_install();

    int failures = 0;
    failures += testPostWakesIdleThread();
    failures += testNotificationWithoutSleep();
    failures += testIdleCpu("idle_cpu", -1);
    // A write that fails with a CQ error must leave the in-flight count too
    failures += testIdleCpu("idle_cpu_after_cq_error", 3);
    failures += testStalledWrite();
    failures += testAwaitedNotification();
    if (failures) {
        cerr << failures << " case(s) failed" << endl;
        return 1;
    }
    cout << "libfabric_pt_pacing_test OK" << endl;
    return 0;
}

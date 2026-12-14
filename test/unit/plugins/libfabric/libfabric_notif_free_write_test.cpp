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

// Same-agent LIBFABRIC WRITEs on the mocked loopback fabric (see libfabric_mock_loopback.h),
// with and without a notification. Checks that:
//  - a WRITE without a notification is posted without FI_REMOTE_CQ_DATA, so the target gets no
//    completion for it and keeps no pending-notification entry (it used to keep one per
//    transfer, with expected_completions = INT_MAX, that nothing ever erased);
//  - a WRITE with a notification still posts every write with FI_REMOTE_CQ_DATA, and its
//    notification is delivered once, after which no pending entry is left;
//  - both hold on every post path: progress thread on (posts deferred to the progress thread)
//    and off (direct and FI_MORE-batched posts), single-rail and striped descriptors, and a
//    handle reposted with the notification switched on and off.

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../../utils/libfabric/libfabric_mock_loopback.h"
#include "libfabric_backend.h"
#include "test_utils.h"

using namespace std;
using namespace std::chrono;

static const size_t kFakeRails = 4;
static const string kAgent("NotifFreeWriteAgent");
static const seconds kDeadline(10);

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

// Friend of nixlLibfabricEngine: reads the receiver-side pending-notification map.
class nixlLibfabricEngineTestPeer {
public:
    static size_t
    pendingNotifications(nixlLibfabricEngine &engine) {
        lock_guard<mutex> lock(engine.receiver_tracking_mutex_);
        return engine.pending_notifications_.size();
    }
};

namespace {

struct Case {
    const char *name;
    bool progress_thread;
    size_t descs;
    size_t desc_size;
    bool striped; // descriptors at the striping threshold: each is split across the rails
};

// One post of a handle, with or without a notification.
struct Post {
    bool notif;
};

class Fixture {
public:
    Fixture(const Case &c) : c_(c), total_(c.descs * c.desc_size) {
        nixlBackendInitParams init;
        init.localAgent = kAgent;
        init.type = "LIBFABRIC";
        init.customParams = &params_;
        init.enableProgTh = c.progress_thread;
        init.pthrDelay = 10;
        engine_ = make_unique<nixlLibfabricEngine>(&init);
        nixl_exit_on_failure(!engine_->getInitErr(), "Failed to initialize engine", kAgent);

        // src and dst are halves of one registration, as in libfabric_same_agent_test
        buf_.assign(2 * total_, 0);
        nixlBlobDesc reg;
        reg.addr = reinterpret_cast<uintptr_t>(buf_.data());
        reg.len = buf_.size();
        reg.devId = 0;
        nixl_exit_on_failure(
            engine_->registerMem(reg, DRAM_SEG, local_md_), "registerMem failed", kAgent);
        nixl_exit_on_failure(
            engine_->loadLocalMD(local_md_, remote_md_), "loadLocalMD failed", kAgent);
    }

    ~Fixture() {
        engine_->unloadMD(remote_md_);
        engine_->deregisterMem(local_md_);
        engine_.reset();
    }

    // Posts one handle once per entry of posts. Returns 0 on success, 1 on a test failure.
    int
    run(const vector<Post> &posts) {
        cout << "--- " << c_.name << endl;
        uint8_t *src = buf_.data();
        uint8_t *dst = buf_.data() + total_;

        nixl_meta_dlist_t src_descs(DRAM_SEG), dst_descs(DRAM_SEG);
        for (size_t k = 0; k < c_.descs; k++) {
            nixlMetaDesc d;
            d.addr = reinterpret_cast<uintptr_t>(src + k * c_.desc_size);
            d.len = c_.desc_size;
            d.devId = 0;
            d.metadataP = local_md_;
            src_descs.addDesc(d);
            d.addr = reinterpret_cast<uintptr_t>(dst + k * c_.desc_size);
            d.metadataP = remote_md_;
            dst_descs.addDesc(d);
        }

        // Prepared without a notification; every post sets its own
        nixl_opt_b_args_t opt;
        opt.hasNotif = false;
        nixlBackendReqH *handle = nullptr;
        if (engine_->prepXfer(NIXL_WRITE, src_descs, dst_descs, kAgent, handle, &opt) !=
            NIXL_SUCCESS) {
            return fail("prepXfer failed");
        }

        for (size_t p = 0; p < posts.size(); p++) {
            opt.hasNotif = posts[p].notif;
            opt.notifMsg = posts[p].notif ? string("notif-") + c_.name + "-" + to_string(p) : "";
            if (postAndCheck(p, handle, src_descs, dst_descs, opt) != 0) {
                return 1;
            }
        }
        engine_->releaseReqH(handle);
        cout << "PASS " << c_.name << endl;
        return 0;
    }

private:
    int
    postAndCheck(size_t p,
                 nixlBackendReqH *handle,
                 const nixl_meta_dlist_t &src_descs,
                 const nixl_meta_dlist_t &dst_descs,
                 const nixl_opt_b_args_t &opt) {
        uint8_t *src = buf_.data();
        uint8_t *dst = buf_.data() + total_;
        const uint8_t pattern = static_cast<uint8_t>(0x11 + p);
        memset(src, pattern, total_);
        memset(dst, 0, total_);

        mock_loopback_arm(-1, 0);
        nixl_status_t status =
            engine_->postXfer(NIXL_WRITE, src_descs, dst_descs, kAgent, handle, &opt);
        const auto deadline = steady_clock::now() + kDeadline;
        while (status == NIXL_IN_PROG && steady_clock::now() < deadline) {
            this_thread::yield();
            status = engine_->checkXfer(handle);
        }
        if (status != NIXL_SUCCESS) {
            return fail("post " + to_string(p) + " ended with status " + to_string(status));
        }
        for (size_t i = 0; i < total_; i++) {
            if (dst[i] != pattern) {
                return fail("post " + to_string(p) + ": destination data mismatch at " +
                            to_string(i));
            }
        }

        // With a notification, wait for it; without one, there is nothing to wait for
        notif_list_t notifs;
        if (opt.hasNotif) {
            while (notifs.empty() && steady_clock::now() < deadline) {
                const nixl_status_t ret = engine_->getNotifs(notifs);
                if (ret != NIXL_SUCCESS && ret != NIXL_IN_PROG) {
                    return fail("getNotifs failed");
                }
                this_thread::yield();
            }
        }

        // Let the progress thread (or getNotifs below) process every queued completion, then
        // read the counters and the receiver state.
        while (!mock_loopback_settled() && steady_clock::now() < deadline) {
            engine_->getNotifs(notifs);
            this_thread::sleep_for(milliseconds(1));
        }
        if (!mock_loopback_settled()) {
            return fail("completion queues did not drain");
        }
        engine_->getNotifs(notifs);

        long with_cq_data, without_cq_data;
        {
            auto &ms = mock_loopback::state();
            lock_guard<mutex> lock(ms.mutex);
            with_cq_data = ms.writes_seen;
            without_cq_data = ms.writes_without_cq_data;
        }
        const size_t pending = nixlLibfabricEngineTestPeer::pendingNotifications(*engine_);
        // Every post of the handle makes the same number of writes: one per descriptor, or one
        // per descriptor and rail when striped.
        const long writes = with_cq_data + without_cq_data;
        if (writes_per_post_ < 0) {
            writes_per_post_ = writes;
        }
        const long descs = static_cast<long>(c_.descs);
        cout << "post=" << p << " notif=" << opt.hasNotif << " writes_with_cq_data=" << with_cq_data
             << " writes_without_cq_data=" << without_cq_data << " notifs=" << notifs.size()
             << " pending_notifications=" << pending << endl;

        if (writes != writes_per_post_ || (c_.striped ? writes <= descs : writes != descs)) {
            return fail("post " + to_string(p) + " made " + to_string(writes) + " writes for " +
                        to_string(descs) + " descriptors" + (c_.striped ? " (striped)" : ""));
        }
        if (opt.hasNotif) {
            if (without_cq_data != 0) {
                return fail("a WRITE with a notification posted " + to_string(without_cq_data) +
                            " writes without FI_REMOTE_CQ_DATA");
            }
            if (notifs.size() != 1 || notifs[0].first != kAgent ||
                notifs[0].second != opt.notifMsg) {
                return fail("notification of post " + to_string(p) +
                            " was not delivered exactly once");
            }
        } else {
            if (with_cq_data != 0) {
                return fail("a WRITE without a notification posted " + to_string(with_cq_data) +
                            " writes with FI_REMOTE_CQ_DATA");
            }
            if (!notifs.empty()) {
                return fail("a WRITE without a notification delivered a notification");
            }
        }
        if (pending != 0) {
            return fail("the target kept " + to_string(pending) +
                        " pending notification(s) after post " + to_string(p));
        }
        return 0;
    }

    int
    fail(const string &why) const {
        cerr << "FAIL " << c_.name << ": " << why << endl;
        return 1;
    }

    Case c_;
    size_t total_;
    long writes_per_post_ = -1;
    nixl_b_params_t params_;
    unique_ptr<nixlLibfabricEngine> engine_;
    vector<uint8_t> buf_;
    nixlBackendMD *local_md_ = nullptr;
    nixlBackendMD *remote_md_ = nullptr;
};

} // namespace

int
main() {
    mock_loopback_install();

    // DRAM registers on several rails, so a descriptor at the striping threshold is split into
    // one write per rail.
    const size_t striped = NIXL_LIBFABRIC_DEFAULT_STRIPING_THRESHOLD;
    const Case cases[] = {
        // Posts deferred to the progress thread (drainPostQueue)
        {"pt_on", true, 64, 4096, false},
        {"pt_on_striped", true, 2, striped, true},
        // Direct posts: FI_MORE groups through postWriteBatch, striped descriptors via postWrite
        {"pt_off", false, 64, 4096, false},
        {"pt_off_striped", false, 2, striped, true},
    };
    // Notification-free posts first, so a placeholder they left would still be pending when
    // the notification posts run; then the notification switched on and off again.
    const vector<Post> posts = {
        {false}, {false}, {false}, {true}, {false}, {true}, {true}, {false}};

    int failures = 0;
    for (const auto &c : cases) {
        Fixture f(c);
        failures += f.run(posts);
    }
    if (failures) {
        cerr << failures << " case(s) failed" << endl;
        return 1;
    }
    cout << "libfabric_notif_free_write_test OK" << endl;
    return 0;
}

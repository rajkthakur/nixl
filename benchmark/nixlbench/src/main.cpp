/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "config.h"
#include <iostream>
#include <nixl.h>
#include <sys/time.h>
#include "utils/utils.h"
#if HAVE_RAW_CLI
#include "utils/raw_cli.h"
#endif
#include "utils/scope_guard.h"
#include "utils/efa_counters.h"
#include "worker/nixl/nixl_worker.h"
#if HAVE_NVSHMEM && HAVE_CUDA
#include "worker/nvshmem/nvshmem_worker.h"
#endif
#include <unistd.h>
#include <memory>
#include <csignal>
#include <random>

static std::pair<size_t, size_t> getStrideScheme(xferBenchWorker &worker, int num_threads) {
    int initiator_device, target_device;
    size_t buffer_size, count, stride;

    initiator_device = xferBenchConfig::num_initiator_dev;
    target_device = xferBenchConfig::num_target_dev;

    // Default value
    count = 1;
    buffer_size = xferBenchConfig::total_buffer_size / (initiator_device * num_threads);

    // TODO: add macro for schemes
    // Maybe, we can squeze ONE_TO_MANY and MANY_TO_ONE into TP scheme
    if (XFERBENCH_SCHEME_ONE_TO_MANY == xferBenchConfig::scheme) {
        if (worker.isInitiator()) {
            count = target_device;
        }
    } else if (XFERBENCH_SCHEME_MANY_TO_ONE == xferBenchConfig::scheme) {
        if (worker.isTarget()) {
            count = initiator_device;
        }
    } else if (XFERBENCH_SCHEME_TP == xferBenchConfig::scheme) {
        if (worker.isInitiator()) {
            if (initiator_device < target_device) {
                count = target_device / initiator_device;
            }
        } else if (worker.isTarget()) {
            if (target_device < initiator_device) {
                count = initiator_device / target_device;
            }
        }
    }
    stride = buffer_size / count;

    // For hugepages: ensure stride is a multiple of 2MB so addresses stay 2MB-aligned
    // This ensures dev_offset = (i * stride) % iov.len is always a multiple of 2MB
    if (xferBenchConfig::use_hugepages) {
        stride = ROUND_UP(stride, HUGEPAGE_SIZE);
    }

    return std::make_pair(count, stride);
}

static std::vector<std::vector<xferBenchIOV>> createTransferDescLists(xferBenchWorker &worker,
                                                                      std::vector<std::vector<xferBenchIOV>> &iov_lists,
                                                                      size_t block_size,
                                                                      size_t batch_size,
                                                                      int num_threads) {
    auto [count, stride] = getStrideScheme(worker, num_threads);
    std::vector<std::vector<xferBenchIOV>> xfer_lists;
    // --randomize_location_mode=blockaligned on a network backend: each side places the blocks at
    // distinct random block-aligned offsets anywhere in its buffer, as a paged KV cache scatters
    // its pages over the pool. Storage backends shuffle the remote offsets instead (exchangeIOV).
    // The seed mixes in the side, block size and batch size: the two sides draw different
    // offsets, and a rerun with the same nonzero --randomize_location_mode_seed moves the same
    // blocks (see resolveBlockPlacementSeed for 0).
    const bool random_blocks = !xferBenchConfig::isStorageBackend() &&
        xferBenchConfig::randomize_location_mode == XFERBENCH_RANDOMIZE_LOCATION_MODE_BLOCK_ALIGNED;
    std::mt19937_64 rng(
        xferBenchConfig::randomize_location_mode_seed ^ (worker.isInitiator() ? 0x1ull : 0x2ull) ^
        (static_cast<uint64_t>(block_size) << 20) ^ (static_cast<uint64_t>(batch_size) << 44));

    for (const auto &iov_list: iov_lists) {
        std::vector<xferBenchIOV> xfer_list;

        for (const auto &iov : iov_list) {
            std::vector<size_t> order;
            if (random_blocks) {
                order =
                    xferBenchUtils::randomBlockOrder(iov.len / block_size, count * batch_size, rng);
            }
            for (size_t i = 0; i < count; i++) {
                size_t dev_offset = random_blocks ? 0 : ((i * stride) % iov.len);

                for (size_t j = 0; j < batch_size; j++) {
                    size_t block_offset = random_blocks ? order[i * batch_size + j] * block_size :
                                                          ((j * block_size) % iov.len);
                    if (block_offset + block_size > iov.len) {
                        // Prevent memory overflow when iov.len is not divisible by block_size
                        block_offset = 0;
                    }
                    xfer_list.push_back(xferBenchIOV((iov.addr + dev_offset) + block_offset,
                                                     block_size,
                                                     iov.devId,
                                                     iov.metaInfo));
                }
            }
        }

        xfer_lists.push_back(xfer_list);
    }

    return xfer_lists;
}

// Bytes one side moves in a row: warmup plus timed iterations, each one request of
// (descriptors per list / descriptor depth) blocks per list, as in execTransferLoop().
static uint64_t
rowPayload(const std::vector<std::vector<xferBenchIOV>> &lists, size_t block_size) {
    const auto plan = xferBenchConfig::iterationPlan(block_size);
    uint64_t total = 0;
    for (const auto &list : lists) {
        const uint64_t request_bytes = (list.size() / plan.descriptor_depth) * block_size;
        total += static_cast<uint64_t>(plan.warmup_iter + plan.num_iter) * request_bytes;
    }
    return total;
}

static bool
efaCheckEnabled() {
    return xferBenchConfig::efa_check && xferBenchConfig::worker_type == XFERBENCH_WORKER_NIXL &&
        xferBenchConfig::backend == XFERBENCH_BACKEND_LIBFABRIC;
}

static void
printEfaCheck(xferBenchWorker &worker,
              const xferBenchEfa::snapshot &before,
              const std::vector<std::vector<xferBenchIOV>> &lists,
              size_t block_size) {
    const auto d = xferBenchEfa::diff(before, xferBenchEfa::read());
    std::cout << xferBenchEfa::describe(d,
                                        worker.isInitiator(),
                                        xferBenchConfig::op_type == XFERBENCH_OP_WRITE,
                                        rowPayload(lists, block_size))
              << std::endl;
}

static int processBatchSizes(xferBenchWorker &worker,
                             std::vector<std::vector<xferBenchIOV>> &iov_lists,
                             size_t block_size, int num_threads) {
    for (size_t batch_size = xferBenchConfig::start_batch_size;
         !worker.signaled() &&
             batch_size <= xferBenchConfig::max_batch_size;
         batch_size *= 2) {
        const int descriptor_depth = xferBenchConfig::worker_type == XFERBENCH_WORKER_NIXL ?
            xferBenchConfig::iterationPlan(block_size).descriptor_depth :
            xferBenchConfig::pipeline_depth;
        size_t effective_batch = batch_size * descriptor_depth;
        auto local_trans_lists =
            createTransferDescLists(worker, iov_lists, block_size, effective_batch, num_threads);

        if (worker.isTarget() && xferBenchConfig::isStorageBackend()) {
            std::cerr << "storage backend should be always an initiator" << std::endl;
            return EXIT_FAILURE;
        }

        for (int repeat = 0; !worker.signaled() && repeat < xferBenchConfig::batch_repeat;
             ++repeat) {
            // Snapshot before the IOV exchange: the initiator starts transferring as soon as the
            // exchange ends, so a snapshot taken after it could miss the first transfers.
            const auto efa_before =
                efaCheckEnabled() ? xferBenchEfa::read() : xferBenchEfa::snapshot{};
            if (worker.isTarget()) {
                worker.exchangeIOV(local_trans_lists, block_size);
                worker.poll(block_size);
                if (efaCheckEnabled()) {
                    printEfaCheck(worker, efa_before, local_trans_lists, block_size);
                }

                if (!worker.validateTransfer(false, local_trans_lists, local_trans_lists)) {
                    return EXIT_FAILURE;
                }
                if (IS_PAIRWISE_AND_SG()) {
                    // TODO: This is here just to call throughput reduction
                    // Separate reduction and print
                    xferBenchUtils::printStats(true, block_size, batch_size, xferBenchStats());
                }
            } else if (worker.isInitiator()) {
                std::vector<std::vector<xferBenchIOV>> remote_trans_lists(
                    worker.exchangeIOV(local_trans_lists, block_size));

                auto result = worker.transfer(block_size, local_trans_lists, remote_trans_lists);
                if (std::holds_alternative<int>(result)) {
                    return 1;
                }

                if (!worker.validateTransfer(true, local_trans_lists, remote_trans_lists)) {
                    return EXIT_FAILURE;
                }

                xferBenchUtils::printStats(
                    false, block_size, batch_size, std::get<xferBenchStats>(result));
                if (efaCheckEnabled()) {
                    printEfaCheck(worker, efa_before, local_trans_lists, block_size);
                }
            }
        }
    }

    return 0;
}

// --randomize_location_mode_seed 0 asks for a random seed, as it does for storage backends. On a
// network backend with --randomize_location_mode blockaligned, draw it once per process and print
// it, so the placement can be repeated.
static void
resolveBlockPlacementSeed() {
    if (xferBenchConfig::isStorageBackend() ||
        xferBenchConfig::randomize_location_mode !=
            XFERBENCH_RANDOMIZE_LOCATION_MODE_BLOCK_ALIGNED ||
        xferBenchConfig::randomize_location_mode_seed != 0) {
        return;
    }
    std::random_device rd;
    const uint64_t high = rd();
    xferBenchConfig::randomize_location_mode_seed = (high << 32) | rd();
    std::cout << "Block placement seed (--randomize_location_mode_seed): "
              << xferBenchConfig::randomize_location_mode_seed << std::endl;
}

namespace {
std::unique_ptr<xferBenchWorker>
createWorker() {
    if (xferBenchConfig::worker_type == XFERBENCH_WORKER_NIXL) {
        std::vector<std::string> devices = xferBenchConfig::parseDeviceList();
        if (devices.empty()) {
            std::cerr << "Failed to parse device list" << std::endl;
            return nullptr;
        }
        return std::make_unique<xferBenchNixlWorker>(devices);
    } else if (xferBenchConfig::worker_type == XFERBENCH_WORKER_NVSHMEM) {
#if HAVE_NVSHMEM && HAVE_CUDA
        return std::make_unique<xferBenchNvshmemWorker>();
#else
        std::cerr << "NVSHMEM worker requested but NVSHMEM or CUDA is not available" << std::endl;
        return nullptr;
#endif
    } else {
        std::cerr << "Unsupported worker type: " << xferBenchConfig::worker_type << std::endl;
        return nullptr;
    }
}
} // namespace

static int
runBenchmark() {
    int ret = 0;
    int num_workers = xferBenchConfig::workerNum();

    resolveBlockPlacementSeed();

    // Create the appropriate worker based on worker configuration
    std::unique_ptr<xferBenchWorker> worker_ptr = createWorker();
    if (!worker_ptr) {
        return EXIT_FAILURE;
    }

    std::signal(SIGINT, worker_ptr->signalHandler);
    std::signal(SIGTERM, worker_ptr->signalHandler);

    // Ensure all processes are ready before exchanging metadata
    ret = worker_ptr->synchronizeStart();
    if (0 != ret) {
        std::cerr << "Failed to synchronize all processes" << std::endl;
        return EXIT_FAILURE;
    }

    std::vector<std::vector<xferBenchIOV>> iov_lists = worker_ptr->allocateMemory(num_workers);
    auto mem_guard = make_scope_guard ([&] {
        worker_ptr->deallocateMemory(iov_lists);
    });

    ret = worker_ptr->exchangeMetadata();
    if (0 != ret) {
        return EXIT_FAILURE;
    }

    if (worker_ptr->isInitiator() && worker_ptr->isMasterRank()) {
        if (!xferBenchConfig::plugin_parameters) {
            xferBenchConfig::printConfig();
        }
        if (!xferBenchConfig::contention) {
            xferBenchUtils::printStatsHeader();
        }
    }

    if (xferBenchConfig::contention) {
        auto *nixl_worker = dynamic_cast<xferBenchNixlWorker *>(worker_ptr.get());
        if (!nixl_worker) {
            std::cerr << "--contention needs the nixl worker" << std::endl;
            return EXIT_FAILURE;
        }
        ret = nixl_worker->runContention([&](size_t block_size, size_t n_blocks) {
            return createTransferDescLists(
                *worker_ptr, iov_lists, block_size, n_blocks, num_workers);
        });
        if (0 != ret) {
            return EXIT_FAILURE;
        }
    } else {
        for (size_t block_size = xferBenchConfig::start_block_size;
             !worker_ptr->signaled() && block_size <= xferBenchConfig::max_block_size;
             block_size *= 2) {
            ret = processBatchSizes(*worker_ptr, iov_lists, block_size, num_workers);
            if (0 != ret) {
                return EXIT_FAILURE;
            }
        }
    }

    ret = worker_ptr->synchronize(true); // Make sure environment is not used anymore
    if (0 != ret) {
        return EXIT_FAILURE;
    }

    return worker_ptr->signaled() ? EXIT_FAILURE : EXIT_SUCCESS;
}

int
main(int argc, char *argv[]) {
#if HAVE_RAW_CLI
    if (nixlbench::isRawCommand(argc, argv)) {
        const auto result = nixlbench::prepareRawCommand(argc, argv, std::cout, std::cerr);
        if (result.status != EXIT_SUCCESS || !result.execute) {
            return result.status;
        }
        return runBenchmark();
    }
#endif

    // Preserve the flags-only interface by routing every non-raw invocation directly to gflags.
    if (xferBenchConfig::parseConfig(argc, argv) != EXIT_SUCCESS) {
        return EXIT_FAILURE;
    }
    return runBenchmark();
}

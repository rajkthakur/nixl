/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Amazon.com, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0
 */

// The LIBFABRIC plugin does not link libcuda or libcudart. Its CUDA calls bind to these hidden
// definitions, which open the library on first use. In the shared plugin, a CUDA call without a
// definition here fails to link.

#include "common/nixl_log.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <cstdio>

namespace {

const char *
dlErrorString() {
    const char *error = dlerror();
    return error != nullptr ? error : "unknown error";
}

// Never closed: the plugin is loaded with RTLD_NODELETE, so the function pointers cached from the
// handle stay in use until the process exits.
void *
openLibrary(const char *name) {
    void *handle = dlopen(name, RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        NIXL_WARN << "CUDA calls of the LIBFABRIC plugin fail: " << dlErrorString();
    }
    return handle;
}

void *
driverLibrary() {
    static void *const handle = openLibrary("libcuda.so.1");
    return handle;
}

void *
runtimeLibrary() {
    static void *const handle = [] {
        char name[32];
        std::snprintf(name, sizeof(name), "libcudart.so.%d", CUDART_VERSION / 1000);
        return openLibrary(name);
    }();
    return handle;
}

template<typename Fn>
Fn *
lookup(void *library, const char *name) {
    if (library == nullptr) {
        return nullptr;
    }
    auto *fn = reinterpret_cast<Fn *>(dlsym(library, name));
    if (fn == nullptr) {
        NIXL_WARN << "CUDA call " << name << " of the LIBFABRIC plugin fails: " << dlErrorString();
    }
    return fn;
}

constexpr CUresult kDriverUnavailable = CUDA_ERROR_SHARED_OBJECT_INIT_FAILED;
constexpr cudaError_t kRuntimeUnavailable = cudaErrorSharedObjectInitFailed;

} // namespace

// The name is stringized after expansion: cuda.h maps some API names to versioned symbols, such
// as cuMemGetAddressRange to cuMemGetAddressRange_v2.
#define NIXL_CUDA_STR(sym) #sym
#define NIXL_CUDA_DRIVER_FN(sym) \
    static auto *const fn = lookup<decltype(sym)>(driverLibrary(), NIXL_CUDA_STR(sym))
#define NIXL_CUDA_RUNTIME_FN(sym) \
    static auto *const fn = lookup<decltype(sym)>(runtimeLibrary(), NIXL_CUDA_STR(sym))
#define NIXL_CUDA_SHIM extern "C" __attribute__((visibility("hidden")))

NIXL_CUDA_SHIM CUresult CUDAAPI
cuGetErrorName(CUresult error, const char **p_str) {
    NIXL_CUDA_DRIVER_FN(cuGetErrorName);
    return fn != nullptr ? fn(error, p_str) : kDriverUnavailable;
}

NIXL_CUDA_SHIM CUresult CUDAAPI
cuDeviceGet(CUdevice *device, int ordinal) {
    NIXL_CUDA_DRIVER_FN(cuDeviceGet);
    return fn != nullptr ? fn(device, ordinal) : kDriverUnavailable;
}

NIXL_CUDA_SHIM CUresult CUDAAPI
cuDeviceGetAttribute(int *value, CUdevice_attribute attrib, CUdevice dev) {
    NIXL_CUDA_DRIVER_FN(cuDeviceGetAttribute);
    return fn != nullptr ? fn(value, attrib, dev) : kDriverUnavailable;
}

NIXL_CUDA_SHIM CUresult CUDAAPI
cuDeviceGetPCIBusId(char *pci_bus_id, int len, CUdevice dev) {
    NIXL_CUDA_DRIVER_FN(cuDeviceGetPCIBusId);
    return fn != nullptr ? fn(pci_bus_id, len, dev) : kDriverUnavailable;
}

NIXL_CUDA_SHIM CUresult CUDAAPI
cuCtxGetCurrent(CUcontext *ctx) {
    NIXL_CUDA_DRIVER_FN(cuCtxGetCurrent);
    return fn != nullptr ? fn(ctx) : kDriverUnavailable;
}

NIXL_CUDA_SHIM CUresult CUDAAPI
cuCtxSetCurrent(CUcontext ctx) {
    NIXL_CUDA_DRIVER_FN(cuCtxSetCurrent);
    return fn != nullptr ? fn(ctx) : kDriverUnavailable;
}

NIXL_CUDA_SHIM CUresult CUDAAPI
cuPointerGetAttributes(unsigned int num_attributes,
                       CUpointer_attribute *attributes,
                       void **data,
                       CUdeviceptr ptr) {
    NIXL_CUDA_DRIVER_FN(cuPointerGetAttributes);
    return fn != nullptr ? fn(num_attributes, attributes, data, ptr) : kDriverUnavailable;
}

NIXL_CUDA_SHIM CUresult CUDAAPI
cuMemGetHandleForAddressRange(void *handle,
                              CUdeviceptr dptr,
                              size_t size,
                              CUmemRangeHandleType handle_type,
                              unsigned long long flags) {
    NIXL_CUDA_DRIVER_FN(cuMemGetHandleForAddressRange);
    return fn != nullptr ? fn(handle, dptr, size, handle_type, flags) : kDriverUnavailable;
}

NIXL_CUDA_SHIM const char *CUDARTAPI
cudaGetErrorString(cudaError_t error) {
    NIXL_CUDA_RUNTIME_FN(cudaGetErrorString);
    return fn != nullptr ? fn(error) : "CUDA runtime unavailable";
}

NIXL_CUDA_SHIM cudaError_t CUDARTAPI
cudaGetDevice(int *device) {
    NIXL_CUDA_RUNTIME_FN(cudaGetDevice);
    return fn != nullptr ? fn(device) : kRuntimeUnavailable;
}

NIXL_CUDA_SHIM cudaError_t CUDARTAPI
cudaSetDevice(int device) {
    NIXL_CUDA_RUNTIME_FN(cudaSetDevice);
    return fn != nullptr ? fn(device) : kRuntimeUnavailable;
}

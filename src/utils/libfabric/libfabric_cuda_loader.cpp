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

// Run-time binding of the CUDA driver and runtime for the LIBFABRIC plugin.
//
// A CUDA build of the plugin used to link libcuda and libcudart, so the plugin (and the
// wheel that ships it) could not be loaded on a host without the NVIDIA driver, such as
// an AWS Trainium host. The plugin calls CUDA only once topology discovery has found an
// NVIDIA GPU, so the CUDA build links neither library. Instead this file defines, with
// hidden visibility, every CUDA function the plugin and the libfabric utils call. The
// linker binds the plugin's calls to these definitions, and they are not exported, so
// other code in the process keeps calling the real CUDA libraries. On the first call a
// definition opens the library with dlopen() and calls the real function.
//
// libcuda.so.1 is the driver's stable soname. The runtime soname carries the major
// version of the CUDA toolkit the plugin is built with (libcudart.so.13). dlopen()
// returns the copy that is already loaded when there is one, e.g. by PyTorch, and
// otherwise searches the same paths as for a DT_NEEDED entry of the plugin.
//
// Adding a CUDA call to the plugin or to src/utils/libfabric needs a definition here;
// without one the plugin fails to link (meson links shared libraries with
// -Wl,--no-undefined).
//
// Not compiled on ROCm builds, which link HIP as before.

#include "common/nixl_log.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <string>

namespace {

// The exported name of a CUDA function: cuda.h maps some API names to versioned symbols
// (e.g. cuMemGetAddressRange to cuMemGetAddressRange_v2), so expand the macro first.
#define NIXL_CUDA_SYMBOL_NAME_(sym) #sym
#define NIXL_CUDA_SYMBOL_NAME(sym) NIXL_CUDA_SYMBOL_NAME_(sym)

constexpr const char *kCudaDriverLibrary = "libcuda.so.1";

const std::string &
cudaRuntimeLibrary() {
    static const std::string name = "libcudart.so." + std::to_string(CUDART_VERSION / 1000);
    return name;
}

void *
openCudaLibrary(const char *name) {
    void *handle = dlopen(name, RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        const char *error = dlerror();
        NIXL_WARN << "Could not load " << name << ", CUDA calls of the LIBFABRIC plugin fail: "
                  << (error != nullptr ? error : "unknown error");
    }
    return handle;
}

void *
cudaDriverHandle() {
    static void *const handle = openCudaLibrary(kCudaDriverLibrary);
    return handle;
}

void *
cudaRuntimeHandle() {
    static void *const handle = openCudaLibrary(cudaRuntimeLibrary().c_str());
    return handle;
}

template<typename Fn>
Fn *
loadCudaSymbol(void *handle, const char *library, const char *name) {
    if (handle == nullptr) {
        return nullptr;
    }
    dlerror();
    void *sym = dlsym(handle, name);
    if (sym == nullptr) {
        const char *error = dlerror();
        NIXL_WARN << "Could not resolve " << name << " in " << library << ": "
                  << (error != nullptr ? error : "unknown error");
    }
    return reinterpret_cast<Fn *>(sym);
}

template<typename Fn>
Fn *
loadDriverSymbol(const char *name) {
    return loadCudaSymbol<Fn>(cudaDriverHandle(), kCudaDriverLibrary, name);
}

template<typename Fn>
Fn *
loadRuntimeSymbol(const char *name) {
    return loadCudaSymbol<Fn>(cudaRuntimeHandle(), cudaRuntimeLibrary().c_str(), name);
}

#define NIXL_CUDA_DRIVER_FN(sym) \
    static const auto fn = loadDriverSymbol<decltype(sym)>(NIXL_CUDA_SYMBOL_NAME(sym))

#define NIXL_CUDA_RUNTIME_FN(sym) \
    static const auto fn = loadRuntimeSymbol<decltype(sym)>(NIXL_CUDA_SYMBOL_NAME(sym))

// Returned when the library or the symbol is missing. Callers only test for success.
constexpr CUresult kCudaDriverUnavailable = CUDA_ERROR_SHARED_OBJECT_INIT_FAILED;
constexpr cudaError_t kCudaRuntimeUnavailable = cudaErrorSharedObjectInitFailed;
constexpr const char *kCudaDriverUnavailableStr = "CUDA driver library libcuda.so.1 unavailable";
constexpr const char *kCudaRuntimeUnavailableStr = "CUDA runtime library libcudart unavailable";

} // namespace

#define NIXL_CUDA_LAZY extern "C" __attribute__((visibility("hidden")))

/****************************************
 * CUDA driver API
 *****************************************/

NIXL_CUDA_LAZY CUresult CUDAAPI
cuGetErrorString(CUresult error, const char **pStr) {
    NIXL_CUDA_DRIVER_FN(cuGetErrorString);
    if (fn == nullptr) {
        // Callers print the string without a null check.
        *pStr = kCudaDriverUnavailableStr;
        return CUDA_SUCCESS;
    }
    return fn(error, pStr);
}

NIXL_CUDA_LAZY CUresult CUDAAPI
cuGetErrorName(CUresult error, const char **pStr) {
    NIXL_CUDA_DRIVER_FN(cuGetErrorName);
    if (fn == nullptr) {
        *pStr = kCudaDriverUnavailableStr;
        return CUDA_SUCCESS;
    }
    return fn(error, pStr);
}

NIXL_CUDA_LAZY CUresult CUDAAPI
cuDeviceGet(CUdevice *device, int ordinal) {
    NIXL_CUDA_DRIVER_FN(cuDeviceGet);
    return fn != nullptr ? fn(device, ordinal) : kCudaDriverUnavailable;
}

NIXL_CUDA_LAZY CUresult CUDAAPI
cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev) {
    NIXL_CUDA_DRIVER_FN(cuDeviceGetAttribute);
    return fn != nullptr ? fn(pi, attrib, dev) : kCudaDriverUnavailable;
}

NIXL_CUDA_LAZY CUresult CUDAAPI
cuDeviceGetPCIBusId(char *pciBusId, int len, CUdevice dev) {
    NIXL_CUDA_DRIVER_FN(cuDeviceGetPCIBusId);
    return fn != nullptr ? fn(pciBusId, len, dev) : kCudaDriverUnavailable;
}

NIXL_CUDA_LAZY CUresult CUDAAPI
cuCtxGetCurrent(CUcontext *pctx) {
    NIXL_CUDA_DRIVER_FN(cuCtxGetCurrent);
    return fn != nullptr ? fn(pctx) : kCudaDriverUnavailable;
}

NIXL_CUDA_LAZY CUresult CUDAAPI
cuCtxSetCurrent(CUcontext ctx) {
    NIXL_CUDA_DRIVER_FN(cuCtxSetCurrent);
    return fn != nullptr ? fn(ctx) : kCudaDriverUnavailable;
}

NIXL_CUDA_LAZY CUresult CUDAAPI
cuPointerGetAttributes(unsigned int numAttributes,
                       CUpointer_attribute *attributes,
                       void **data,
                       CUdeviceptr ptr) {
    NIXL_CUDA_DRIVER_FN(cuPointerGetAttributes);
    return fn != nullptr ? fn(numAttributes, attributes, data, ptr) : kCudaDriverUnavailable;
}

NIXL_CUDA_LAZY CUresult CUDAAPI
cuMemGetHandleForAddressRange(void *handle,
                              CUdeviceptr dptr,
                              size_t size,
                              CUmemRangeHandleType handleType,
                              unsigned long long flags) {
    NIXL_CUDA_DRIVER_FN(cuMemGetHandleForAddressRange);
    return fn != nullptr ? fn(handle, dptr, size, handleType, flags) : kCudaDriverUnavailable;
}

/****************************************
 * CUDA runtime API
 *****************************************/

NIXL_CUDA_LAZY const char *CUDARTAPI
cudaGetErrorString(cudaError_t error) {
    NIXL_CUDA_RUNTIME_FN(cudaGetErrorString);
    return fn != nullptr ? fn(error) : kCudaRuntimeUnavailableStr;
}

NIXL_CUDA_LAZY cudaError_t CUDARTAPI
cudaGetDevice(int *device) {
    NIXL_CUDA_RUNTIME_FN(cudaGetDevice);
    return fn != nullptr ? fn(device) : kCudaRuntimeUnavailable;
}

NIXL_CUDA_LAZY cudaError_t CUDARTAPI
cudaSetDevice(int device) {
    NIXL_CUDA_RUNTIME_FN(cudaSetDevice);
    return fn != nullptr ? fn(device) : kCudaRuntimeUnavailable;
}

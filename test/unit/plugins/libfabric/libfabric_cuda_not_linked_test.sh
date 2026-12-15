#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Amazon.com, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

# Usage: libfabric_cuda_not_linked_test.sh <readelf> <libplugin_LIBFABRIC.so>
set -eu

dynamic=$("$1" -dW --dyn-syms "$2")
if printf '%s\n' "$dynamic" |
    grep -E '\(NEEDED\).*\[lib(cuda|cudart)\.so|[[:space:]]cu(da)?[A-Z][[:alnum:]_]*(@|$)'; then
    echo "$2 needs libcuda or libcudart, or imports or exports the CUDA functions above" >&2
    exit 1
fi

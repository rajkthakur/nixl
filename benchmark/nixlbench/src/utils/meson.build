# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

utils_sources = [
  'contention_stats.cpp',
  'contention_stats.h',
  'efa_counters.cpp',
  'efa_counters.h',
  'neuron.cpp',
  'neuron.h',
  'neuron_load.cpp',
  'neuron_load.h',
  'utils.cpp',
  'utils.h',
  'scope_guard.h',
  'memos_key.h'
]

utils_deps = [
  openmp_dep,
  gflags_dep,
  nixl_lib,
  tomlplusplus_dep,
  dependency('dl', required: true),
]

if raw_cli_available
  utils_sources += ['raw_cli.cpp', 'raw_cli.h']
  utils_deps += [cli11_dep]
endif

if cuda_available
  utils_deps += [cuda_dep]
endif
if nixlbench_rocm_enabled
  utils_deps += [rocm_dep]
endif

# neuron_load.cpp takes libnrt's types from the Neuron runtime headers when they are present;
# libnrt itself is loaded at run time, as in neuron.cpp.
utils_args = []
neuron_inc = get_option('neuron_inc_path')
if neuron_inc != '' and fs.exists(neuron_inc / 'nrt' / 'nrt.h')
  utils_args += ['-isystem', neuron_inc]
  message('Neuron runtime headers: ' + neuron_inc)
else
  message('Neuron runtime headers not found; --contention is disabled')
endif

utils_lib = static_library('utils',
  utils_sources,
  dependencies: utils_deps,
  include_directories: inc_dir,
  cpp_args: utils_args
)
utils_dep = declare_dependency(
  link_with: utils_lib,
  dependencies: utils_deps,
  include_directories: inc_dir
)

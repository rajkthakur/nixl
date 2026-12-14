#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Amazon.com, Inc. and affiliates.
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

"""Build the decode-step proxy NEFF for the contention test.

The kernel streams a large HBM tensor through SBUF and back to HBM with DMA only
(no compute engine in the loop), so its run time is set by HBM bandwidth. A decode
step is HBM-bound the same way (weights + KV read once per token); this kernel lets
the benchmark hold the decode chip above a chosen HBM utilization and measure how
much RDMA writes landing in the same HBM stretch each "token".

Writes <out>.neff and <out>.neff.json ({"hbm_bytes": bytes moved per execution}).
nki.baremetal compiles AND runs the kernel once, so run this on a Neuron instance
with one free core (set NEURON_RT_VISIBLE_CORES) and the same LNC as the benchmark.
NKI >= 0.8 runs neuronx-cc from PATH and, without --target, picks the target from
`neuron-ls` on PATH; when neuron-ls is missing it compiles for trn3, so pass
--target (or put /opt/aws/neuron/bin on PATH) on other generations.

  python3 gen_hbm_load_neff.py --out /tmp/hbm_load --mib 256 --mode sbuf
"""

import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True, help="output path prefix (writes <out>.neff)")
ap.add_argument(
    "--mib",
    type=int,
    default=256,
    help="source tensor size in MiB (read once, written once)",
)
ap.add_argument(
    "--tile", type=int, default=2048, help="free-dim elements per DMA tile (fp16)"
)
ap.add_argument(
    "--mode",
    choices=["sbuf", "hbm", "read"],
    default="sbuf",
    help="sbuf: HBM->SBUF->HBM tiles; hbm: direct HBM->HBM dma_copy per tile; "
    "read: HBM->SBUF only (decode-like weight streaming), one tile written back",
)
ap.add_argument(
    "--passes",
    type=int,
    default=1,
    help="--mode read: stream the tensor this many times per execution (longer 'token', same pattern)",
)
ap.add_argument(
    "--no-dce",
    action="store_true",
    help="CompileConfig(dead_code_elim=False); needed by --mode read so unused loads stay",
)
ap.add_argument(
    "--dge",
    choices=["default", "none", "hwdge", "swdge"],
    default="default",
    help="nisa.dma_copy dge_mode (NKI >= 0.8)",
)
ap.add_argument(
    "--alt-engines",
    action="store_true",
    help="with --dge hwdge: alternate descriptor generation between the sync and scalar engines",
)
ap.add_argument(
    "--target",
    choices=["trn1", "trn2", "trn3"],
    help="compile for this generation (sets NEURON_PLATFORM_TARGET_OVERRIDE); "
    "default: NKI's detection",
)
ap.add_argument(
    "--dma-opt",
    action="store_true",
    help="CompileConfig(dma_optimization=True) (NKI 0.8; not in 0.9)",
)
args = ap.parse_args()

P = 128
ELEM = 2  # fp16
F = args.mib * (1 << 20) // (P * ELEM)
T = args.tile
if F % T:
    sys.exit(f"--mib {args.mib} gives F={F}, not a multiple of --tile {T}")
NT = F // T

if args.target:
    # Read by NKI when it compiles; set before the import so every NKI version sees it.
    os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = args.target

api = None
try:
    import nki  # standalone package (Beta 2 API)
    import nki.isa as nisa
    import nki.language as nl

    api = "nki"
except ImportError:
    try:
        import neuronxcc.nki.isa as nisa
        import neuronxcc.nki.language as nl
        from neuronxcc import nki  # legacy package (Beta 1 API)

        api = "neuronxcc.nki"
    except ImportError:
        sys.exit("neither `nki` nor `neuronxcc.nki` is importable")
target = os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE", "")
if api == "nki" and not hasattr(nki, "baremetal"):
    if shutil.which("neuronx-cc") is None:
        sys.exit("neuronx-cc is not on PATH (NKI >= 0.8 runs it to build the NEFF)")
    try:
        from nki.compiler.target import resolve_target

        target = resolve_target()
    except ImportError:
        pass
print(
    f"NKI api={api} version={getattr(nki, '__version__', '?')} target={target or '?'} "
    f"P={P} F={F} tile={T} tiles={NT} mode={args.mode}",
    flush=True,
)


def dma_kwargs(i):
    kw = {}
    if args.dge != "default":
        kw["dge_mode"] = getattr(nisa.dge_mode, args.dge)
    if args.alt_engines:
        kw["engine"] = nisa.engine.sync if i % 2 == 0 else nisa.engine.scalar
    return kw


def kernel_body(src):
    if args.mode == "read":
        if api != "nki":
            sys.exit("--mode read needs NKI >= 0.8")
        out = nl.ndarray((P, T), dtype=src.dtype, buffer=nl.shared_hbm)
        for _ in range(args.passes):
            loop = range(NT) if args.alt_engines else nl.affine_range(NT)
            for i in loop:
                t = nl.ndarray((P, T), dtype=src.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=t, src=src[:, nl.ds(i * T, T)], **dma_kwargs(i))
        last = nl.ndarray((P, T), dtype=src.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=last, src=src[:, nl.ds((NT - 1) * T, T)])
        nisa.dma_copy(dst=out, src=last)
        return out
    out = nl.ndarray((P, F), dtype=src.dtype, buffer=nl.shared_hbm)
    # With --alt-engines the loop is unrolled in Python so each copy can name its engine.
    loop = range(NT) if args.alt_engines else nl.affine_range(NT)
    for i in loop:
        kw = dma_kwargs(i) if api == "nki" else {}
        if args.mode == "hbm":
            nisa.dma_copy(
                dst=out[:, nl.ds(i * T, T)], src=src[:, nl.ds(i * T, T)], **kw
            )
        elif api == "nki":
            t = nl.ndarray((P, T), dtype=src.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=t, src=src[:, nl.ds(i * T, T)], **kw)
            nisa.dma_copy(dst=out[:, nl.ds(i * T, T)], src=t, **kw)
        else:
            t = nl.load(src[:, nl.ds(i * T, T)])
            nl.store(out[:, nl.ds(i * T, T)], value=t)
    return out


out_neff = os.path.abspath(args.out + ".neff")
work = tempfile.mkdtemp(prefix="hbm_load_")
cwd = os.getcwd()
os.chdir(work)
x = np.random.default_rng(0).standard_normal((P, F)).astype(np.float16)
try:
    if hasattr(nki, "baremetal"):
        # Older NKI: compile + run, NEFF saved as file.neff in cwd.
        y = nki.baremetal(save_neff_name="file.neff")(kernel_body)(x)
        # --mode read writes back only the last tile.
        expected = x[:, (NT - 1) * T :] if args.mode == "read" else x
        ok = np.array_equal(np.asarray(y), expected)
        print(f"kernel ran once on device; output == input: {ok}", flush=True)
        if not ok:
            sys.exit("kernel output mismatch")
        shutil.move(os.path.join(work, "file.neff"), out_neff)
    else:
        # NKI >= 0.8: nki.jit on numpy runs nki.compiler.driver.run_from_bir, which
        # compiles BIR -> NEFF and then executes through the nrtpy bindings (absent in
        # some images). Swap in a run_from_bir that stops after the NEFF is written;
        # nixlbench --contention loads and runs the NEFF itself.
        import nki._standalone.execute  # noqa: F401  (loads the module)
        import nki.compiler.driver as drv

        # nki._standalone re-exports a function named `execute`, which shadows the
        # submodule on attribute access; take the module object from sys.modules.
        ex = sys.modules["nki._standalone.execute"]

        class NeffSaved(Exception):
            pass

        def compile_only(bir, compile_opts, inputs, *a, **k):
            compiled = drv._compile_bir_to_neff(
                bir, compile_opts, drv._tensor_inputs(inputs)
            )
            shutil.copy(compiled.neff_path, out_neff)
            raise NeffSaved(compiled.neff_path)

        ex.run_from_bir = compile_only
        jit_kw = {}
        if args.dma_opt or args.no_dce:
            from nki.compiler import CompileConfig

            # Pass only the options asked for: CompileConfig's fields differ between NKI
            # releases (0.9 has dead_code_elim but no dma_optimization).
            cfg = {}
            if args.no_dce:
                cfg["dead_code_elim"] = False
            if args.dma_opt:
                cfg["dma_optimization"] = True
            try:
                jit_kw["compile_config"] = CompileConfig(**cfg)
            except TypeError as e:
                sys.exit(f"this NKI's CompileConfig does not take {sorted(cfg)}: {e}")
        try:
            nki.jit(kernel_body, **jit_kw)(x)
            sys.exit("NKI returned without reaching run_from_bir; NEFF not captured")
        except NeffSaved as e:
            print(
                f"compiled {e} (execution skipped; the benchmark runs it)", flush=True
            )
finally:
    os.chdir(cwd)
    shutil.rmtree(work, ignore_errors=True)

hbm_bytes = 2 * P * F * ELEM  # read src once + write out once
if args.mode == "read":
    hbm_bytes = (
        args.passes * P * F * ELEM + 2 * P * T * ELEM
    )  # src read `passes` times + one tile out
meta = {
    "hbm_bytes": hbm_bytes,
    "no_dce": args.no_dce,
    "passes": args.passes,
    "src_bytes": P * F * ELEM,
    "mode": args.mode,
    "tile": T,
    "dge": args.dge,
    "alt_engines": args.alt_engines,
    "dma_opt": args.dma_opt,
    "api": api,
    "target": target or None,
    "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG", "<unset>"),
}
with open(out_neff + ".json", "w") as f:
    json.dump(meta, f)
print(
    f"wrote {out_neff} ({os.path.getsize(out_neff)} bytes) and {out_neff}.json {meta}",
    flush=True,
)

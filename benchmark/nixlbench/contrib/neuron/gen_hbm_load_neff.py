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

"""Build the decode-step stand-in NEFF for nixlbench --contention.

The kernel streams an HBM tensor through SBUF with DMA only, so its run time is set
by HBM bandwidth, as a decode step's is. It writes <out>.neff and <out>.neff.json,
whose "hbm_bytes" (bytes one execution moves) --contention uses for HBM utilization.

With NKI >= 0.8 the script only compiles; nixlbench runs the NEFF. NKI then runs
neuronx-cc from PATH and, without --target, asks neuron-ls on PATH for the target.
The older nki.baremetal path also runs the kernel once and checks its output, so it
needs a free NeuronCore (NEURON_RT_VISIBLE_CORES) and the LNC of the benchmark.

  python3 gen_hbm_load_neff.py --out /tmp/hbm_load --mib 128 --mode read --passes 8 \\
      --no-dce --tile 4096 --dge hwdge --alt-engines --target trn2
"""

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile

import numpy as np

log = logging.getLogger("gen_hbm_load_neff")

PARTITIONS = 128
ELEM_BYTES = 2  # fp16


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="output prefix (writes <out>.neff)")
    ap.add_argument("--mib", type=int, default=256, help="source tensor size in MiB")
    ap.add_argument("--tile", type=int, default=2048, help="fp16 elements per DMA tile")
    ap.add_argument(
        "--mode",
        choices=["sbuf", "hbm", "read"],
        default="sbuf",
        help="sbuf: HBM->SBUF->HBM per tile; hbm: HBM->HBM per tile; "
        "read: HBM->SBUF only, as decode streams weights, one tile written back",
    )
    ap.add_argument(
        "--passes",
        type=int,
        default=1,
        help="--mode read: times the tensor is streamed per execution",
    )
    ap.add_argument(
        "--no-dce",
        action="store_true",
        help="CompileConfig(dead_code_elim=False), so --mode read keeps its loads",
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
        help="with --dge hwdge: alternate the sync and scalar engines per tile",
    )
    ap.add_argument(
        "--target",
        help="compile target, e.g. trn2 (sets NEURON_PLATFORM_TARGET_OVERRIDE); "
        "default: NKI's detection through neuron-ls",
    )
    ap.add_argument(
        "--dma-opt",
        action="store_true",
        help="CompileConfig(dma_optimization=True) (NKI 0.8)",
    )
    return ap.parse_args()


def import_nki():
    """Returns (api, nki, nisa, nl) for the standalone or the legacy package."""
    try:
        import nki
        import nki.isa as nisa
        import nki.language as nl

        return "nki", nki, nisa, nl
    except ImportError:
        pass
    try:
        import neuronxcc.nki.isa as nisa
        import neuronxcc.nki.language as nl
        from neuronxcc import nki

        return "neuronxcc.nki", nki, nisa, nl
    except ImportError:
        sys.exit("neither `nki` nor `neuronxcc.nki` is importable")


def make_kernel(args, api, nisa, nl, free, tiles):
    tile = args.tile

    def dma_kwargs(i):
        kw = {}
        if args.dge != "default":
            kw["dge_mode"] = getattr(nisa.dge_mode, args.dge)
        if args.alt_engines:
            kw["engine"] = nisa.engine.sync if i % 2 == 0 else nisa.engine.scalar
        return kw

    def tile_range():
        # Unrolled in Python with --alt-engines, so each copy can name its engine.
        return range(tiles) if args.alt_engines else nl.affine_range(tiles)

    def kernel(src):
        if args.mode == "read":
            out = nl.ndarray((PARTITIONS, tile), dtype=src.dtype, buffer=nl.shared_hbm)
            for _ in range(args.passes):
                for i in tile_range():
                    t = nl.ndarray((PARTITIONS, tile), dtype=src.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(
                        dst=t, src=src[:, nl.ds(i * tile, tile)], **dma_kwargs(i)
                    )
            last = nl.ndarray((PARTITIONS, tile), dtype=src.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=last, src=src[:, nl.ds((tiles - 1) * tile, tile)])
            nisa.dma_copy(dst=out, src=last)
            return out
        out = nl.ndarray((PARTITIONS, free), dtype=src.dtype, buffer=nl.shared_hbm)
        for i in tile_range():
            cols = nl.ds(i * tile, tile)
            if args.mode == "hbm":
                kw = dma_kwargs(i) if api == "nki" else {}
                nisa.dma_copy(dst=out[:, cols], src=src[:, cols], **kw)
            elif api == "nki":
                t = nl.ndarray((PARTITIONS, tile), dtype=src.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=t, src=src[:, cols], **dma_kwargs(i))
                nisa.dma_copy(dst=out[:, cols], src=t, **dma_kwargs(i))
            else:
                nl.store(out[:, cols], value=nl.load(src[:, cols]))
        return out

    return kernel


def build_and_run(nki, kernel, x, expected, out_neff):
    """Older NKI: nki.baremetal compiles, runs once and saves file.neff in the cwd."""
    y = nki.baremetal(save_neff_name="file.neff")(kernel)(x)
    if not np.array_equal(np.asarray(y), expected):
        sys.exit("kernel output mismatch")
    log.info("kernel ran once on the device; output matches the input")
    shutil.move("file.neff", out_neff)


def build_only(nki, kernel, x, args, out_neff):
    """NKI >= 0.8: nki.jit compiles BIR to a NEFF, then executes it through nrtpy
    (absent in some images). A run_from_bir that raises once the NEFF is written
    stops it there."""
    import nki._standalone.execute  # noqa: F401  (loads the module)
    import nki.compiler.driver as drv

    # nki._standalone re-exports a function named `execute` that shadows the module.
    execute = sys.modules["nki._standalone.execute"]

    class NeffSaved(Exception):
        pass

    def compile_only(bir, compile_opts, inputs, *_args, **_kwargs):
        compiled = drv._compile_bir_to_neff(
            bir, compile_opts, drv._tensor_inputs(inputs)
        )
        shutil.copy(compiled.neff_path, out_neff)
        raise NeffSaved(compiled.neff_path)

    execute.run_from_bir = compile_only
    jit_kw = {}
    if args.dma_opt or args.no_dce:
        from nki.compiler import CompileConfig

        # CompileConfig's fields differ between NKI releases, so pass only those asked for.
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
        nki.jit(kernel, **jit_kw)(x)
    except NeffSaved as e:
        log.info("compiled %s; nixlbench --contention runs it", e)
        return
    sys.exit("NKI returned without reaching run_from_bir; no NEFF written")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    free = args.mib * (1 << 20) // (PARTITIONS * ELEM_BYTES)
    if free % args.tile:
        sys.exit(
            f"--mib {args.mib} gives {free} columns, not a multiple of --tile {args.tile}"
        )
    tiles = free // args.tile
    if args.target:
        # NKI reads it when it compiles; set before the import so every version sees it.
        os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = args.target

    api, nki, nisa, nl = import_nki()
    if args.mode == "read" and api != "nki":
        sys.exit("--mode read needs NKI >= 0.8")
    target = os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE", "")
    baremetal = hasattr(nki, "baremetal")
    if not baremetal:
        if shutil.which("neuronx-cc") is None:
            sys.exit("neuronx-cc is not on PATH (NKI >= 0.8 runs it to build the NEFF)")
        try:
            from nki.compiler.target import resolve_target

            target = resolve_target()
        except ImportError:
            pass
    log.info(
        "NKI api=%s version=%s target=%s partitions=%d columns=%d tile=%d tiles=%d mode=%s",
        api,
        getattr(nki, "__version__", "?"),
        target or "?",
        PARTITIONS,
        free,
        args.tile,
        tiles,
        args.mode,
    )

    kernel = make_kernel(args, api, nisa, nl, free, tiles)
    out_neff = os.path.abspath(args.out + ".neff")
    x = np.random.default_rng(0).standard_normal((PARTITIONS, free)).astype(np.float16)
    cwd = os.getcwd()
    work = tempfile.mkdtemp(prefix="hbm_load_")
    os.chdir(work)
    try:
        if baremetal:
            expected = x[:, (tiles - 1) * args.tile :] if args.mode == "read" else x
            build_and_run(nki, kernel, x, expected, out_neff)
        else:
            build_only(nki, kernel, x, args, out_neff)
    finally:
        os.chdir(cwd)
        shutil.rmtree(work, ignore_errors=True)

    src_bytes = PARTITIONS * free * ELEM_BYTES
    if args.mode == "read":
        # The source is read `passes` times, and one tile is read and written back.
        hbm_bytes = args.passes * src_bytes + 2 * PARTITIONS * args.tile * ELEM_BYTES
    else:
        hbm_bytes = 2 * src_bytes
    meta = {
        "hbm_bytes": hbm_bytes,
        "src_bytes": src_bytes,
        "mode": args.mode,
        "passes": args.passes,
        "tile": args.tile,
        "no_dce": args.no_dce,
        "dge": args.dge,
        "alt_engines": args.alt_engines,
        "dma_opt": args.dma_opt,
        "api": api,
        "target": target or None,
        "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG", "<unset>"),
    }
    with open(out_neff + ".json", "w") as f:
        json.dump(meta, f)
    log.info(
        "wrote %s (%d bytes) and %s.json %s",
        out_neff,
        os.path.getsize(out_neff),
        out_neff,
        meta,
    )


if __name__ == "__main__":
    main()

# Backend setup and device validation

Use Python 3.13 and the versions in `requirements.txt`. Keep source-built compiler
environments separate from the portable wheel environment. `compiler.lock.json`
pins compiler source and build dependencies; compiler changes require revalidation.
Rust fixtures and scene conversion use `cpu_oracle.py`, Rust 1.98.1,
`RUSTC_BOOTSTRAP=1` and `-Zmutable-noalias=no`; retain the LLVM attribute probe.

## C and Metal

C execution needs a C++17 compiler. Activate a virtual environment and install
the pinned requirements. On Linux, install the pinned CPU Torch wheel first to
avoid unnecessary CUDA dependencies:

```sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r ports/tilelang/requirements.txt
```

Metal needs Apple silicon and the Xcode command-line tools. Native execution uses
the Rust/khal adapter. Optional offline Metal tools can cache compiled libraries;
otherwise MSL is compiled on the device. Fast math and floating contraction stay
disabled. Device pipeline objects and simulation state are not persisted in the
compiler cache.

## CUDA and Ascend execution adapters

CUDA targets `compute_80` PTX and needs an NVIDIA driver and NVCC. Ascend needs
CANN's environment, `libascendcl.so` and Bisheng. Use `NEXUS_TILELANG_NVCC` or
`NEXUS_TILELANG_BISHENG` to select a compiler and `NEXUS_TILELANG_DEVICE` for the
device ordinal. `NEXUS_TILELANG_DEVICE_CACHE` selects the immutable binary cache.

On Windows, use an x64 Visual Studio developer shell with `cl.exe` and NVCC on
PATH. Activate a Python 3.13 environment, install the requirements and set
`PYTHONUTF8=1`. The host C++ tests use LLVM-MinGW's UCRT x86_64 compiler on PATH
with `CXX=clang++`. `KHAL_SKIP_SPIRV=1` can be used for CPU-only scene export;
unset it for WebGPU, which also needs cargo-gpu on PATH.

For source generation without CUDA runtime libraries, use a separate compiler:

```sh
python ports/tilelang/compiler.py /tmp/nexus-device-compiler --cuda-codegen-only
/tmp/nexus-device-compiler/build-env/bin/python -m pip install --force-reinstall --no-deps /tmp/nexus-device-compiler/wheels/tilelang-*.whl
python ports/tilelang/device_prepare.py --target cuda --target ascend --output ports/tilelang/results-device-ready --cache-directory /tmp/nexus-device-kernel-cache
```

Use that compiler environment's interpreter for preparation. The output must be
new. Preparation exports native initial buffers and lowers/validates the schedule
without running reference physics. `--upload` accepts another cold-start archive;
`--pair-capacity` selects its initial capacity. Compilation is not execution.

With Docker available, `device_container_compile.py` compiles prepared programs
using the digest-pinned vendor images in that tool. Pull those images first;
an image override is explicit and recorded in the receipt.

```sh
python ports/tilelang/device_container_compile.py ports/tilelang/results-device-ready/cuda --target cuda --output /tmp/nexus-cuda-vendor-check
python ports/tilelang/device_container_compile.py ports/tilelang/results-device-ready/ascend --target ascend --output /tmp/nexus-ascend-vendor-check
```

On the device host, probe before execution:

```sh
python ports/tilelang/device_replay.py --target cuda --probe
python ports/tilelang/device_replay.py ports/tilelang/results-device-ready/cuda --target cuda --compile-only
python ports/tilelang/device_replay.py ports/tilelang/results-device-ready/cuda --target cuda --steps 1
python ports/tilelang/smoke.py --target cuda
```

Substitute `ascend` for an NPU. Here `--compile-only` means vendor compilation;
parity-runner `--compile-only` means source lowering. Device replay checks gates
and records outputs/provenance; use contract comparisons to establish correctness.
CUDA smoke runs host regressions on C alongside serial CUDA fixtures within the
shared 290-second deadline. A timeout is incomplete validation. Failures retain
sources and build logs and never substitute CPU physics.

For the viewer, use `scripts/run_tilelang_testbed.py --python PYTHON --backend cuda
--release`. Its `--compare` option adds the Rust CPU reference and should be off
for performance measurements. The display backend is separate from compute.

The optional `compare-cuda-webgpu` binary accepts an absolute Python path, a new
workspace, `wide`, `batched` or `mesh`, and an optional kernel-cache directory:

```sh
python ports/tilelang/cpu_oracle.py --native run --locked --release --no-default-features --features webgpu-comparison --bin compare-cuda-webgpu -- PYTHON WORKSPACE wide
```

Use `NEXUS_DISABLE_BF=1`. WebGPU supplies the CUDA upload; warm frames are timed
with completion synchronized and state reads outside the timer. These timings
must be reported separately from preparation and individual dispatch diagnostics.


## Source compiler and offline Ascend package

The provisional Ascend source profile is `dav-3510` / Ascend 950 SIMT. Confirm the
actual device, CANN, driver and compiler combination before execution. Source
lowering and vendor binary compilation provide separate evidence; neither is an
NPU execution result.

```sh
python ports/tilelang/compiler.py /tmp/nexus-ascend-compiler
```

Keep the build receipt, wheel hash and local patch hash with local artifacts.
The full handoff builder requires a clean source commit, a current local baseline,
complete required CPU execution reports and matching Ascend source reports. Only
prepare that full qualification after an explicit request; routine checks do not
authorize it.

```sh
# After requested full qualification and reconciliation:
python ports/tilelang/handoff.py build --output /tmp/nexus-ascend-handoff --results ports/tilelang/results
python ports/tilelang/handoff.py verify /tmp/nexus-ascend-handoff
```

The immutable bundle contains the exact source archive, compiler pins, contracts,
layouts, reports, generated sources, initial buffers and Rust expected outputs.
Its manifest hashes every file and binds each feature to the CPU noalias probe.
Restore local `baseline.json` and `evidence/` together when resuming validation;
they are not part of the Git source archive. The bundle carries its own reports.

## Exported execution protocol

Buffers are little-endian raw words. Use the exported Rust strides, offsets and
generated argument order. Allocate every storage buffer, including buffers not
bound by a particular stage. Initialize from `.bin`, never `.expected.bin`.
Preserve integer IDs, padding and guard regions exactly.

- A single-kernel binding lists entry point, buffers, grid and iteration count.
- An ordered program (bindings schema 2) allocates shared `storage_buffers` once.
  Execute every stage in order for each program iteration, respecting its buffer
  map and local iteration count. Complete dependent writes before the next stage.
  Every referenced generated source is required; the first kernel alone is not
  the program.
- Resident bundles (bindings schema 3) list capacity variants with frame manifests,
  initial storage and ordered sources. Start at variant zero, check every gate,
  and migrate named persistent regions before retrying collision on overflow.
  Never advance physics or the frame count on a rejected attempt. Initialize new
  capacity from native defaults. The runtime guide, when present, details these
  transactions and source/configuration identities.

The six-float replay `Params` layout differs from `RbdSimParams`. Body lifecycle
contracts specify timestep, speed caps and gravity. `free_step` fuses independent
per-body work only when there are no contacts, joints, hubs or other cross-body
dependencies. It is not a general production frame schedule.

## Execute and return an Ascend session

1. Verify the bundle and extract its source archive. Run
   `handoff.py probe --output /path/to/probe.json` on the
   target and record actual device model/ID, CANN, driver and compiler versions
   in `session.json`, following `session.schema.json`. A successful probe is not
   kernel execution.
2. Compile every referenced `.ascend` source with the compatible vendor toolkit.
   Preserve compiler commands, versions, logs, resource reports and binary hashes.
   Use an executor that implements the buffer ownership and ordered dispatch
   protocol above; qualify its synchronization on the actual device.
3. Wait for execution and save **all storage** buffers as `<Name>.actual.bin` in
   the original case hierarchy. Resident sessions also return `stats.json`: one
   record per committed frame containing `step`, `variant`, `retries` and named
   gate `counts`. Preserve failed inputs and report failures explicitly.
4. Compare with the matching extracted validator and pinned dependencies:

   ```sh
   python ports/tilelang/handoff.py verify-results /path/to/bundle /path/to/returned --output /path/to/comparison.json
   ```

The validator checks case coverage, source identity, untouched storage, numerical
contracts and independent physical invariants. A passing output comparison alone
does not establish where outputs were computed; retain device execution provenance.
Ascend resource limits, synchronization, stability and performance require hardware
qualification. Never relax numerical policies to obtain a device pass.

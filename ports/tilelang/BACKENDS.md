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

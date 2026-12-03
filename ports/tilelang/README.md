# TileLang 3D rigid-body port

This experimental port translates Rust rigid-body shaders while preserving their
module paths, symbols and numerical behavior. It runs on C and Metal, with CUDA and Ascend device adapters.
`parity.json`, `inventory.json` and the feature contracts define exact coverage;
implemented code alone does not establish backend qualification. MPM and 2D are
outside this port's scope. Ascend execution and synchronization need NPU testing.

CUDA also supports reduced-coordinate articulations with explicit Coriolis, one
substep, internal constraints and contacts against static scenery. Other
articulated features remain explicitly unsupported in the contracts.

## Layout and maintenance

- `shaders/` mirrors `src_rbd_shaders`; keep corresponding Rust symbol names.
- `reference/` executes production Rust entry points and exports ABI layouts.
- `native/` contains Rust integration; replay, lowering and validation tools live
  outside the mirrored shader tree.
- `contracts/` defines cases, tolerances, invariants and unsupported features.
- [changes/README.md](changes/README.md) contains concise thematic maintenance
  notes. Update relevant sections for behavior, policy and qualification changes.

`baseline.json`, `evidence/`, `results*/`, builds and caches are local artifacts,
ignored by Git. Restore a baseline and its reports together or create them through
requested validation. Missing or stale artifacts never certify execution.

## Setup and use

Create and activate a Python 3.13 environment, then install the pinned packages.
Use [BACKENDS.md](BACKENDS.md) for C++/Metal tools, compiler builds and device setup.
Run all commands from the repository root with that environment's interpreter:

```sh
python -m venv ports/tilelang/.venv
# Activate the environment before continuing.
python -m pip install -r ports/tilelang/requirements.txt
python ports/tilelang/cpu_oracle.py build --locked --bin bodies --bin colored --bin joints --bin collision --bin twist
```

Rust fixtures and scene conversion require pinned Rust 1.98.1 with mutable-reference
noalias disabled. Use `cpu_oracle.py` for Cargo build/run/test/clippy, preserving
its build guard and LLVM attribute probe. Initial dependency/toolchain setup is
separate from the timed validation pass.

Use `TileLangSimulation` from the `native` crate's `runtime` feature for ongoing
stepping, live controls and checkpoint continuation. [RUNTIME.md](RUNTIME.md)
documents the API, trusted-input boundary, frame transactions and runtime tests.

## Routine validation

```sh
python ports/tilelang/smoke.py
```

The C smoke compares 11 selected cases against fresh Rust output: free-body steps,
colored contacts, ordinary joints, analytic collision and twist friction. It also
runs focused host/cache/runtime regressions. Use one backend per pass; choose
`--target metal` for Metal changes or a configured device backend for device work.

One 290-second deadline covers incremental builds, exports, lowering, compilation
and tests. Timeout fails and cleans up owned subprocesses. `--budget-seconds` can
only shorten the limit; `--list` shows the fixed selection. Receipts and logs go
to a fresh ignored result directory. Add focused regressions for changed behavior.
A smoke pass is partial validation and never updates the full baseline.

## Numerical policy

Float comparisons use per-feature absolute/relative tolerances; IDs, counts,
copied words and guards retain exact checks. Independent geometry, solver and
physical invariants must reject matching corrupt reference/target outputs.
Preserve the scoped trajectory/restart policies in
[SCENE_NUMERICS.md](SCENE_NUMERICS.md) and zero-distance CFM reasoning in
[BOUNDARY_NUMERICS.md](BOUNDARY_NUMERICS.md). Do not widen tolerances, omit stress
cases or modify Rust arithmetic to obtain agreement.

## Qualification

Full matrices, exhaustive regressions, ignored runtime tests and reconciliation
run **only on explicit request**. Qualification must cover every required feature
and the claimed target with current-source execution reports. Keep unsupported
features, unavailable hardware and blocking numerical gaps visible.

For complete runtime qualification, retain dense 120-frame production comparisons,
checkpoint continuation, delayed growth and lifecycle tests; keep sleeping
disabled and preserve finite/unit states, counters, guards and physical bounds.
Validate ordered/fused scheduling substitutions, warmstart accumulation and
inventory coverage. Hardware-free Ascend packages additionally require complete
source-lowering and return-protocol checks; these cannot certify NPU execution.

```sh
# Only when explicitly requested, for the requested targets:
python ports/tilelang/matrix.py --full --target c
python -m unittest discover -s ports/tilelang/tests -v
```

After the requested checks pass, update the maintenance notes with the actual
scope and reconcile. Reconciliation validates complete reports and writes the
ignored baseline and accepted reports; it does not commit or push them.

```sh
python ports/tilelang/parity.py reconcile --evidence-dir ports/tilelang/results
python ports/tilelang/parity.py check --require c
```

Require each target being claimed; `--release` additionally rejects blocking
gaps. CPU execution, source lowering and vendor compilation cannot stand in for
device execution. Reports identify their exact source, fixtures and toolchain.
CI's full qualification workflow follows the same checks and retains its local
baseline/reports as downloadable artifacts.

## Viewer

See [TILELANG_VIEWER.md](TILELANG_VIEWER.md) for running the testbed, visual
comparison, timing and kernel-cache controls.

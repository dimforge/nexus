# Port maintenance notes

Keep one concise set of thematic notes here. Update the relevant section for
semantic changes, intentional differences and validation scope; do not add a
file or journal entry for every edit. Use stable feature IDs when narrowing a
claim. Contracts and the shader inventory define the detailed feature coverage.

Before a requested full reconciliation, update these notes to describe the
changed behavior and the actual validation performed. Reconciliation records
this file's hash and still requires fresh execution reports for every required
feature and target. Updating notes alone cannot validate a source change.

`../baseline.json` and `../evidence/` are ignored local validation state.
Preserve or restore them separately
when needed; they are absent from a clean checkout. Historical reports and notes
do not certify changed sources. `parity.py report` determines the current state.

## Shader port and numerical policies

The 3D rigid-body shaders mirror Rust module paths and symbol names. Body stages,
Coulomb friction, ordinary joints, collision geometry, coloring, radix
sorting and LBVH use Rust behavior as the reference. `reference/` executes the
production Rust entry points and exports layouts instead of copying arithmetic.

Floating-point comparisons use per-feature contracts; IDs, guards and copied
words retain exact checks. Contact-feedback trajectory differences require
identical-state restart checks and independent physical checks. See
`../SCENE_NUMERICS.md` and `../BOUNDARY_NUMERICS.md` for the scoped trajectory and
zero-distance policies. Do not widen these policies to accommodate another case.

## Resident runtime and scene lifecycle

The port also covers simplified twist friction. `native/` owns typed scene
upload, ongoing stepping, capacity growth, live
controls, checkpoint continuation and scene reconstruction. Runtime tests cover
ownership, copying, swaps and transactional failure behavior. Metal execution
and the persistent C control process have separate implementation paths; one
backend's results do not qualify another. See `../RUNTIME.md` for the API and
buffer contracts.

## Viewer and Metal scheduling

The testbed selects a pipeline-owned TileLang adapter and retains specialization/
program caches across appropriate scene changes. Examples use `pipeline.simulate`
for every backend; the viewer only exchanges controls and presentation data.
The adapter owns Rust comparison stepping, scene resets and runtime reuse. This
host-routing change preserves shader math and numerical policies. The example
build with TileLang, viewer lint and five lightweight adapter tests pass, including
failure routing and reset checks. GPU parity and full qualification were not rerun.
Metal batching, fusion and indirect
execution preserve ordered solver dependencies and native live-count policies.
Launch-policy regressions complement numerical comparisons. Keep synchronized
frame timings separate from instrumented dispatch timings; remaining scheduling
differences are recorded below.

The integrated Rust CPU/TileLang contact-reference discrepancy remains a
blocking gap in `../contracts/runtime_scene.json`. It is not accepted numerical
variance, and scheduling improvements do not resolve it.

## CUDA and Ascend adapters

Vendor compiler/driver adapters handle immutable kernels, device buffers,
virtual indirect dispatch and CUDA graph replay. Windows compiler commands and
cache validation have focused host tests. Source lowering or vendor compilation
does not establish device execution,
synchronization or performance. Setup and reproduction commands live in
`../BACKENDS.md`; detailed run outputs remain ignored local artifacts.

## Articulated CUDA simulation

`rbd.multibody.kinematics3d` and `rbd.multibody.dynamics3d` cover reduced-coordinate
kinematics, explicit Coriolis dynamics, internal joint constraints and contacts
against static scenery, with one substep. Keep paired Rust/TileLang shader
modules and shared validation helpers separate from replay tools. WebGPU
comparisons use tolerances rather than bitwise float equality, with checkpoint
and independent solver checks. PhysMark comparisons extend through 8,192
environments. Unsupported articulated features remain explicit in the contracts.

## CI and routine validation

CI checks Python/Rust formatting, focused lint, shader mappings and Linux/Windows
host contracts. The routine C smoke overlaps host regressions with serial
physics comparisons under one 290-second deadline; failure cancels further work.
It retains all 11 selected cases, fresh Rust outputs and the existing numerical
checks. Full matrix qualification remains an explicit, separate request.

## Remaining performance work

- `remaining-launch-policy`: Small hub/round-completion stages still use capacity grids, and all-color fusion uses the specialization capacity heuristic. These are bounded remaining launch-policy differences, not a claim of performance equivalence.
- `cuda-general-collision-register-pressure`: CUDA 13.0.88 PTXAS sm_80 reports 255 registers, 6192 bytes stack frame, 156 bytes spill stores and 184 bytes spill loads in the generated general collision kernel. Static compiler diagnostics only; reassess their runtime impact on the selected device/compiler.

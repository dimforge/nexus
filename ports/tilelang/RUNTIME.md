# Runtime and frame execution

Enable `runtime` on `native/Cargo.toml` to use `TileLangSimulation`. Use
`--no-default-features --features runtime` for C execution, or enable `metal`
on macOS. Scene conversion uses the pinned Rust compiler and noalias guard:

```sh
python ports/tilelang/cpu_oracle.py --native check --locked --no-default-features --features runtime
```

## Construct and step a simulation

`RbdState::read_scene_upload` exports typed native inputs without advancing
physics. Body and collider indices are separate; body slots retain native
batch-interleaved order and ordinary-joint body IDs are environment-local.
Multiple colliders can share a body. Geometry, padding, mass properties and
native defaults come from Rust constructors.

```rust,ignore
use nexus_tilelang_native::runtime::{RuntimeOptions, TileLangBackend, TileLangSimulation};

let upload = nexus_state.read_scene_upload(&source_backend).await?;
let options = RuntimeOptions {
    backend: TileLangBackend::C,
    python: compiler_python,
    port_directory: tilelang_port_directory,
    workspace: new_artifact_directory,
    kernel_cache: None, // Some(cache_directory) opts into immutable compiler reuse.
    initial_pair_capacity: 64,
    max_pair_capacity: 1_048_576,
    trace_steps: None,
    contact_reduction: false,
};
// The compiler, generated executable code and artifact workspace are trusted.
let mut simulation = unsafe { TileLangSimulation::from_upload(&upload, options)? };
let progress = simulation.step()?;
let poses = simulation.body_poses()?;
let velocities = simulation.velocities()?;
```

The workspace must be new and its parent must exist. Compiler sources, Python,
generated libraries and manifests are trusted executable inputs; construction
is unsafe because a binding manifest cannot prove memory bounds or race freedom.
Cold-start uploads rebuild contact persistence. Use checkpoints for continuation.
See [BACKENDS.md](BACKENDS.md) for compiler and device setup.

`step()` commits one frame. `trace_steps: None` allocates no trajectory and allows
ongoing stepping; `Some(N)` rejects stepping beyond N frames. Explicit reads
transfer requested body state. Internal gates read only their small counters.
The C backend retains a Python control process and compiled C++ kernels; Metal
uses the native Rust/khal executor after specialization. Rust reference physics
does not run during specialization or replace translated dynamics.

CUDA and Ascend are selected with `TileLangBackend::Cuda` / `Ascend`. Their Python
adapters own device-resident buffers and ordered streams; failures do not fall
back to CPU physics. `device_frame.py` shares the frame transaction controller.
CUDA uses the Driver API and Ascend uses AscendCL with a Bisheng launch wrapper.
Capacity growth uses device copies, and normal body readback is binary.

## Frame transactions and capacity growth

`frame_cpu.CpuFrameSession` and the native Metal `FrameSession` enforce the same
control contract. A variant contains an ordered program, kernel sources, complete
initial buffers and `frame.json`. Exported ladders are listed in `variants.json`;
the public runtime can specialize further variants as needed.

Broad-phase gates read unclamped pair demand. General collision has a separate
deferred-work gate. Two contact slots are reserved per pair-capacity unit.
Color demand and unfinished-coloring gates must also pass before solving.
Multiple gates can follow one stage: check every named bound independently.

Overflow causes initialization of a larger compatible variant, migration of
persistent regions and collision retry before solver commit. Regions preserve
poses, velocities, links, adjacency, colors, sorted indices, impulses, recycling
records and an enabled trace. Copy occupied SoA tiles, exclude guards and retain
native defaults in new capacity; zero-filled recycling rotations are incorrect.
Scene and parameter identities must match and capacities must be monotone.

Compilation/allocation failure or exhausted capacity preserves the previous
physical state. `set_pair_capacity_limit` permits a later retry; progress counts
migrations since the previous successful frame, including an earlier failed
attempt. A dispatch failure poisons the session because a partially executed
solver cannot safely be retried. A rejected frame never advances its counter.

Schema-2 frames can swap disjoint, equally sized logical buffer owners at commit.
Checkpointing, growth, reset and readback resolve the resulting logical names.
Only successful frames swap caches; contact-state generations copy live rows.
Conditions based on completed capacity gates may omit inactive color stages,
but cannot introduce a new readback or use feedback from a future gate.

An unbounded frame explicitly sets `max_steps` to null and has no trajectory
buffers. Finite traces retain their limit; a missing limit is invalid. The u64
frame counter is checked for overflow before mutation.

## Live controls and continuation

- `set_gravity`, `set_body_poses` and `set_velocities` validate the complete update
  before publication. Teleports retain caches for the next matching pass to
  revalidate; body/collider membership changes require scene reconstruction.
- `checkpoint()` captures persistent state, gravity, capacities, trace cursor and
  frame count. `restore_checkpoint` requires matching source, upload and
  configuration identities. Checkpoints contain trusted cached indices; shape
  checks do not make externally edited solver state safe.
- `reset()` restores the initial upload and resets the frame count while retaining
  compiled variants. `read_scene_upload()` produces a new cold-start archive,
  without the persistence required for checkpoint continuation.
- `set_solver_parameters`, timestep/iteration setters and friction-model changes
  prepare a replacement configuration before publishing it. Identical settings
  do no work. A configuration change invalidates incompatible checkpoints.
- Coulomb and simplified twist friction have different tile layouts. Switching
  models preserves body state, gravity and frame count, but clears adjacency and
  reallocates model-dependent caches, matching the native transition.
- `replace_scene` accepts surviving `(old_body_slot, new_body_slot)` pairs. Each
  body maps once; unmatched bodies use the new upload. It rebuilds contacts and
  coloring and resets the frame count. Errors preserve the previous simulation.

`contact_reduction` is an immutable compilation option: false matches the default
Nexus pipeline; true merges composite contacts. Palette/round growth retries
before commit. Palette values above 63 and unresolved coloring fail explicitly.
Native hubs use ordinary body slots followed by split slots; compare atomic
reservations by ownership and membership, while retaining exact counts and guards.

## Articulated CUDA scenes

CUDA supports reduced-coordinate kinematics, explicit Coriolis dynamics, internal
motors/limits, dry joint friction and couplings, and contacts with static scenery,
using one substep. `set_multibody_motor_target` retargets an existing motor between
steps. Integrated coordinates live in the workspace; link poses are published by
forward kinematics at the start of the step, following Rust GPU ordering.
The multibody contracts retain exact integer/pivot checks, independent solve
residuals and scoped floating-point tolerances. Unsupported articulated inputs
fail explicitly; this does not qualify other backends or long trajectories.

## Scheduling and caches

Colors execute in dependency order. Ordered scatter warmstart can accumulate
floats differently from native per-body gathering; native scene/restart contracts
qualify this substitution. Cooperative Rust CPU fused/tail checks also require
cooperative dispatch and the noalias guard. Disjoint writable velocity slots and
shared read-only static slots remain mandatory.

Canonical sorting preserves subshape, collider-B, collider-A order and stable
ties. Bounded collider keys reserve the all-ones inactive sentinel. Cooperative
scan/radix/refit kernels retain their required workgroup shapes. Backend-specific
barriers and indirect/virtual grids need execution evidence on that backend.

`kernel_cache: Some(path)` enables checked, atomically published compiler
artifacts. Cache identities cover source/IR, layout, target, toolchain, ABI and
flags. Corruption rebuilds the entry. Scene buffers and expected answers are
always fresh. Prepared programs contain no mutable simulation state, and loaded
pipeline objects are not shared across devices. Ordinary parity runs keep
compilation in their validation path.

`preparation_cache()` and `preparation_timings()` expose specialization diagnostics.
Separate preparation, synchronized whole-frame timing, explicit readback and
instrumented dispatch timing when comparing backends. Remaining scheduling and
compiler-resource concerns are recorded in [changes/README.md](changes/README.md).

## Runtime qualification

The expensive ignored runtime tests require fresh native fixtures and an explicit
request. They cover dense 120-frame production comparisons, delayed growth,
multiple gates, exhausted capacity, live controls, hubs, checkpoint/reset,
configuration changes and scene/model switching. Keep sleeping disabled and
retain independent physical bounds and exact counters/guards.

Set `NEXUS_TILELANG_RUNTIME_PYTHON` to the compiler interpreter,
`NEXUS_TILELANG_RUNTIME_WORK` to an existing output directory, and
`NEXUS_TILELANG_RUNTIME_EXPECTED` / `NEXUS_TILELANG_RUNTIME_EXPECTED_UNREDUCED`
to fresh `runtime_scene` mesh fixtures. `NEXUS_TILELANG_HUB_EXPECTED` names the
fresh split-hubs fixture; production comparisons use `NEXUS_DISABLE_BF=1`.

```sh
# Only when explicitly requested, with the environment and fixtures prepared:
python ports/tilelang/cpu_oracle.py --native test --locked --no-default-features --features runtime --tests -- --ignored --test-threads=1 --nocapture
```

The numerical policies in [SCENE_NUMERICS.md](SCENE_NUMERICS.md) and
[BOUNDARY_NUMERICS.md](BOUNDARY_NUMERICS.md) apply to both ordinary execution and
returned device sessions. Passing a small fixture does not qualify every runtime
path; use the [qualification requirements](README.md#qualification).

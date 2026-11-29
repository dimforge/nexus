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

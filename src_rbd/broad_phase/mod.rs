//! GPU-accelerated broad-phase collision detection (LBVH).

mod lbvh;
mod narrow_phase;

pub use lbvh::*;
pub use narrow_phase::*;

/// Shared first pair-filter key for all fixed bodies, including parentless colliders.
/// The broad-phase kernels reject equal first keys before reserving pair slots,
/// so fixed–fixed pairs never reach triangle/segment expansion. Moving bodies
/// use their environment-local body slot instead (which cannot be `u32::MAX`).
pub(crate) const FIXED_BODY_KEY: u32 = u32::MAX;

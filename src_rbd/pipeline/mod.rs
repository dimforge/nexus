//! Physics simulation pipeline orchestrating broad-phase, narrow-phase, and constraint solving.
//!
//! This module provides the high-level physics pipeline that coordinates all stages of a physics
//! simulation step on the GPU. The pipeline manages collision detection, contact generation,
//! constraint solving, and integration.

#[cfg(all(test, feature = "dim3"))]
mod bench_narrow_phase;
mod insertion_removal;
mod lbvh_validation;
mod rbd_state;
mod rbd_state_from_rapier;
mod rbd_step;
#[cfg(feature = "dim3")]
mod scene_upload;
#[cfg(feature = "dim3")]
pub use scene_upload::{RbdArticulationUpload, RbdSceneUpload};
#[cfg(all(test, feature = "dim3"))]
mod test_batched_stacks;
#[cfg(all(test, any(feature = "metal", feature = "webgpu")))]
mod test_multibody_layout;
#[cfg(all(test, feature = "dim2"))]
mod test_polyline_warmstart;
#[cfg(all(test, any(feature = "metal", feature = "webgpu")))]
mod test_small_multibody_solver;

#[cfg(feature = "dim3")]
pub use rbd_state::RbdSnapshot;
pub use rbd_state::{
    DebugContact, DebugLbvhNode, RbdCapacities, RbdGraphKey, RbdResizePolicy, RbdState, RunStats,
};
pub use rbd_step::RbdPipeline;

#[cfg(test)]
mod test_large_warmstart;

#[cfg(all(test, feature = "dim3"))]
mod test_tail_colors;

#[cfg(all(test, feature = "dim3"))]
mod test_twist_friction;

#[cfg(test)]
mod test_color_buckets;

#[cfg(all(test, feature = "dim3", feature = "metal"))]
mod test_multibody_dynamics;
#[cfg(test)]
mod test_web_preparation;

#[cfg(all(test, feature = "dim3", any(feature = "metal", feature = "webgpu")))]
mod test_broad_phase_packing;

#[cfg(all(test, feature = "metal"))]
mod test_multibody_factor;

#[cfg(all(test, any(feature = "metal", feature = "webgpu")))]
mod test_fixed_pairs;

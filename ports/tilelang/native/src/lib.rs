//! Native scene uploads and optional Metal execution for the TileLang port.
#[cfg(feature = "metal")]
mod metal_runtime;
#[cfg(feature = "metal")]
pub use metal_runtime::*;
#[cfg(feature = "metal")]
pub mod frame;
#[cfg(any(feature = "rust-reference", feature = "scene-upload"))]
pub mod upload;
#[cfg(any(feature = "rust-reference", feature = "scene-upload"))]
pub mod upload_cases;

#[cfg(feature = "runtime")]
pub mod runtime;

#[cfg(feature = "webgpu-comparison")]
pub mod multibody_comparison;
#[cfg(feature = "webgpu-comparison")]
mod multibody_joint_comparison;

#[cfg(any(feature = "metal", feature = "runtime"))]
pub mod checkpoint;

#[cfg(feature = "runtime")]
mod scene_lifecycle;

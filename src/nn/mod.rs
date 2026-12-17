//! Neural networks: lc0 weight files, input encoding, and the backends that evaluate them.
pub mod backend;
pub mod cpu;
pub mod encoder;
#[cfg(target_os = "macos")]
pub mod gpu;
#[cfg(not(target_os = "macos"))]
#[path = "cuda.rs"]
pub mod gpu;
pub mod graph;
mod lower;
pub mod policy;
pub mod proto;
pub mod random;
#[cfg(target_os = "macos")]
pub mod shaders;
#[cfg(not(target_os = "macos"))]
#[path = "kernels.rs"]
mod shaders;
pub mod weights;

pub use backend::{Backend, BackendKind, BackendOptions, Evals, create_backend};
pub use encoder::{FillHistory, Planes, encode};
pub use weights::NetFile;

//! Neural networks: lc0 weight files, input encoding, and the backends that evaluate them.
pub mod backend;
pub mod cpu;
pub mod encoder;
pub mod gpu;
pub mod graph;
pub mod policy;
pub mod proto;
pub mod random;
pub mod shaders;
pub mod weights;

pub use backend::{Backend, BackendKind, BackendOptions, Evals, create_backend};
pub use encoder::{FillHistory, Planes, encode};
pub use weights::NetFile;

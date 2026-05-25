//! HTTP frontend (tokenizer + batched worker gRPC).

pub mod types;

mod server;

pub use server::{run, FrontendState};

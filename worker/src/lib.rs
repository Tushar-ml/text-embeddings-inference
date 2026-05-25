pub mod discovery;
pub mod grpc_service;
pub mod init;
pub mod prometheus;

pub mod proto {
    tonic::include_proto!("worker.v1");
}

pub use grpc_service::WorkerServiceState;

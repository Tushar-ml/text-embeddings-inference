//! File-based worker advertisement for the frontend discovery watcher.
use serde::Serialize;
use std::fs;
use std::path::Path;

#[derive(Serialize)]
struct Registration {
    pub address: String,
}

/// Write a unique JSON file `{dir}/worker-<uuid>.json` with the gRPC dial address.
pub fn register_grpc_address(
    directory: impl AsRef<Path>,
    address: impl AsRef<str>,
) -> std::io::Result<()> {
    let directory = directory.as_ref();
    fs::create_dir_all(directory)?;
    let id = uuid::Uuid::new_v4();
    let path = directory.join(format!("worker-{id}.json"));
    let reg = Registration {
        address: address.as_ref().to_string(),
    };
    fs::write(&path, serde_json::to_vec(&reg).expect("encode registration"))?;
    tracing::info!("Registered worker address in {}", path.display());
    Ok(())
}

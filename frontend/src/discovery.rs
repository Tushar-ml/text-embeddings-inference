use serde::Deserialize;
use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Duration;
use tokio::sync::RwLock;
use tokio::time::interval;

#[derive(Debug, Deserialize)]
struct WorkerFile {
    address: String,
}

/// Periodically scan `dir` for `worker-*.json` files and expose unique `http://...` endpoints.
pub fn spawn_file_discovery(
    dir: PathBuf,
    period: Duration,
    endpoints: std::sync::Arc<RwLock<Vec<String>>>,
    static_urls: Vec<String>,
) {
    tokio::spawn(async move {
        let baseline = static_urls;
        let mut tick = interval(period);
        loop {
            tick.tick().await;
            let mut set: HashSet<String> = baseline.iter().cloned().collect();
            if let Ok(rd) = tokio::fs::read_dir(&dir).await {
                let mut rd = rd;
                while let Ok(Some(entry)) = rd.next_entry().await {
                    let name = entry.file_name();
                    let name = name.to_string_lossy();
                    if !name.starts_with("worker-") || !name.ends_with(".json") {
                        continue;
                    }
                    if let Ok(bytes) = tokio::fs::read(entry.path()).await {
                        if let Ok(w) = serde_json::from_slice::<WorkerFile>(&bytes) {
                            let mut a = w.address.trim().to_string();
                            if !a.starts_with("http://") && !a.starts_with("https://") {
                                a = format!("http://{}", a);
                            }
                            set.insert(a);
                        }
                    }
                }
            }
            let mut v: Vec<String> = set.into_iter().collect();
            v.sort();
            let mut w = endpoints.write().await;
            *w = v;
        }
    });
}

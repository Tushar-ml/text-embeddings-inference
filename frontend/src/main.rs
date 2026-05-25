#[cfg(not(target_os = "linux"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use anyhow::Result;
use clap::Parser;
use text_embeddings_frontend::{run, FrontendArgs};

#[tokio::main]
async fn main() -> Result<()> {
    let args = FrontendArgs::parse();
    run(args).await?;
    Ok(())
}

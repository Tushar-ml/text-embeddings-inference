#[cfg(not(target_os = "linux"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;
use text_embeddings_backend::DType;
use text_embeddings_worker::discovery;
use text_embeddings_worker::grpc_service::WorkerServiceState;
use text_embeddings_worker::init::{
    api_info_from_backend_type, backend_model_type, compute_max_input_length, resolve_model_root,
    ModelConfig,
};
use text_embeddings_worker::proto::worker_service_server::WorkerServiceServer;
use text_embeddings_worker::prometheus::prometheus_builder;
use tonic::transport::Server;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(author, version, about)]
struct Args {
    #[arg(long, env)]
    model_id: String,

    #[arg(long, env)]
    revision: Option<String>,

    #[arg(long, env, value_enum)]
    dtype: Option<DType>,

    #[arg(long, env)]
    pooling: Option<text_embeddings_backend::Pool>,

    #[arg(long, env, default_value_t = 16384usize)]
    max_batch_tokens: usize,

    #[arg(long, env)]
    max_batch_requests: Option<usize>,

    #[arg(long, env)]
    huggingface_hub_cache: Option<String>,

    #[arg(long, env)]
    hf_token: Option<String>,

    #[arg(long, env, default_value = "0.0.0.0")]
    grpc_hostname: String,

    #[arg(long, env, default_value_t = 50051u16)]
    grpc_port: u16,

    #[arg(long, env)]
    uds_path: Option<String>,

    #[arg(long, env)]
    dense_path: Option<String>,

    #[arg(long, env)]
    otlp_endpoint: Option<String>,

    #[arg(long, env, default_value = "text-embeddings-inference.worker")]
    otlp_service_name: String,

    #[arg(long, env, default_value_t = 9000u16)]
    prometheus_port: u16,

    #[arg(long, env, default_value_t = true)]
    auto_truncate: bool,

    #[arg(long, env, default_value = "none")]
    discovery_backend: String,

    #[arg(long, env)]
    discovery_dir: Option<std::path::PathBuf>,

    #[arg(long, env)]
    json_output: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    init_tracing(args.json_output);

    #[cfg(target_os = "linux")]
    tokio::spawn(async move {
        use tokio::time::Duration;
        loop {
            tokio::time::sleep(Duration::from_millis(100)).await;
            unsafe {
                libc::malloc_trim(0);
            }
        }
    });

    let pooling = args.pooling;

    let (model_root, api_repo) = resolve_model_root(
        &args.model_id,
        args.revision.clone(),
        args.hf_token.clone(),
        args.huggingface_hub_cache.clone(),
        pooling.clone(),
    )
    .await
    .context("resolve model root")?;

    let config_path = model_root.join("config.json");
    let config_raw = std::fs::read_to_string(config_path).context("`config.json` not found")?;
    let config: ModelConfig = serde_json::from_str(&config_raw).context("parse config.json")?;

    let backend_mt = backend_model_type(&config, &model_root, pooling)
        .context("infer backend model_type")?;
    let api_model = api_info_from_backend_type(&config, &backend_mt);

    let mut max_input_length = compute_max_input_length(&model_root, &config)
        .context("compute max_input_length")?;

    if max_input_length > args.max_batch_tokens {
        if !args.auto_truncate {
            anyhow::bail!(
                "Maximum input length `{max_input_length}` exceeds `--max-batch-tokens={}` and `--auto-truncate` is false.",
                args.max_batch_tokens
            );
        }
        tracing::warn!(
            "Clamping max input length from {max_input_length} to {}",
            args.max_batch_tokens
        );
        max_input_length = args.max_batch_tokens;
    }

    let dtype = if args.dtype.is_none() && config.model_type == "gemma3_text" {
        DType::Float32
    } else {
        args.dtype.unwrap_or_default()
    };

    tracing::info!("Starting model backend");
    let backend = text_embeddings_backend::Backend::new(
        model_root.clone(),
        api_repo,
        dtype.clone(),
        backend_mt,
        args.dense_path,
        args
            .uds_path
            .unwrap_or_else(|| "/tmp/text-embeddings-inference-server".into()),
        args.otlp_endpoint.clone(),
        args.otlp_service_name.clone(),
    )
    .await
    .context("backend init")?;

    backend.health().await.context("backend health")?;

    let padded_model = backend.padded_model;
    let max_batch_requests = backend
        .max_batch_size
        .inspect(|&s| {
            tracing::warn!(
                "Backend max batch size {s} may cap effective `max_batch_requests` on the frontend"
            );
        })
        .or(args.max_batch_requests);

    backend
        .warmup(
            max_input_length,
            args.max_batch_tokens,
            max_batch_requests,
            padded_model,
        )
        .await
        .context("warmup")?;

    // Prometheus scrape (HTTP listener on Prometheus port — same semantics as TEI router)
    let ip: IpAddr = args
        .grpc_hostname
        .parse()
        .unwrap_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED));
    let prom_socket = SocketAddr::new(ip, 0);
    let prom_builder = prometheus_builder(prom_socket, args.prometheus_port, max_input_length)
        .context("prometheus builder")?;
    let (recorder, _) = prom_builder
        .build()
        .context("prometheus recorder")?;
    metrics::set_global_recorder(recorder).context("set prometheus recorder")?;

    if args.discovery_backend == "file" {
        let dir = args
            .discovery_dir
            .clone()
            .or_else(|| {
                std::env::var_os("HOME").map(|h| {
                    PathBuf::from(h).join(".tei").join("workers")
                })
            })
            .context("`--discovery-backend file` requires `$HOME` or `--discovery-dir`")?;
        discovery::register_grpc_address(
            &dir,
            format!("{}:{}", args.grpc_hostname, args.grpc_port),
        )
        .context("discovery registration")?;
    }

    let svc_state = WorkerServiceState {
        backend,
        padded_model,
        dtype,
        api_model,
    };

    let listen: SocketAddr = format!("{}:{}", args.grpc_hostname, args.grpc_port)
        .parse()
        .context("grpc listen socket")?;

    tracing::info!("Worker gRPC listening on {listen}");
    Server::builder()
        .add_service(WorkerServiceServer::new(svc_state))
        .serve(listen)
        .await
        .context("grpc server")?;

    Ok(())
}

fn init_tracing(json_output: bool) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    if json_output {
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .json()
            .init();
    } else {
        tracing_subscriber::fmt().with_env_filter(filter).init();
    }
}

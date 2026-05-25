pub mod pb {
    tonic::include_proto!("worker.v1");
}

pub mod api;
pub mod discovery;
pub mod grpc_batch;
pub mod http;
pub mod metadata;
pub mod prometheus;
pub mod scores;
pub mod shutdown;
pub mod tokenizer_setup;
pub mod worker_client;
pub mod worker_info;

pub use worker_client::LoadBalancerPolicy;

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context as _;
use clap::Parser;
use text_embeddings_core::batch_builder::BatchBudget;
use tokio::sync::{RwLock, Semaphore};

use crate::api::Info;
use crate::http::FrontendState;
use crate::worker_client::WorkerClientPool;
use crate::worker_info::model_type_from_worker;

fn normalize_worker_url(s: &str) -> String {
    let s = s.trim();
    if s.is_empty() {
        return String::new();
    }
    if s.starts_with("http://") || s.starts_with("https://") {
        s.to_string()
    } else {
        format!("http://{}", s)
    }
}

fn parse_worker_list(s: &str) -> Vec<String> {
    s.split(',')
        .map(normalize_worker_url)
        .filter(|x| !x.is_empty())
        .collect()
}

#[derive(Debug, Parser)]
pub struct FrontendArgs {
    #[arg(long, env)]
    pub model_id: String,
    #[arg(long, env)]
    pub revision: Option<String>,
    #[arg(long, env)]
    pub huggingface_hub_cache: Option<String>,
    #[arg(long, env)]
    pub hf_token: Option<String>,

    /// Comma-separated worker gRPC dial URLs, e.g. `http://127.0.0.1:50051`
    #[arg(long, env, default_value = "http://127.0.0.1:50051")]
    pub worker_address: String,

    #[arg(long, env, default_value = "none")]
    pub discovery_backend: String,
    #[arg(long, env)]
    pub discovery_dir: Option<std::path::PathBuf>,
    #[arg(long, env, default_value_t = 2u64)]
    pub discovery_period_secs: u64,

    #[arg(long, env, default_value = "0.0.0.0")]
    pub hostname: String,
    #[arg(long, env, default_value_t = 3000u16)]
    pub port: u16,
    #[arg(long, env, default_value_t = 9000u16)]
    pub prometheus_port: u16,

    #[arg(long, env, default_value_t = 512usize)]
    pub max_concurrent_requests: usize,
    #[arg(long, env, default_value_t = 16384usize)]
    pub max_batch_tokens: usize,
    #[arg(long, env)]
    pub max_batch_requests: Option<usize>,
    #[arg(long, env, default_value_t = 32usize)]
    pub max_client_batch_size: usize,
    #[arg(long, env)]
    pub tokenization_workers: Option<usize>,

    #[arg(long, env, default_value_t = true)]
    pub auto_truncate: bool,

    #[arg(long, env)]
    pub default_prompt: Option<String>,
    #[arg(long, env)]
    pub default_prompt_name: Option<String>,

    #[arg(long, env)]
    pub served_model_name: Option<String>,

    #[arg(long, env, default_value_t = 2_000_000usize)]
    pub payload_limit: usize,
    #[arg(long, env)]
    pub api_key: Option<String>,
    #[arg(long, env)]
    pub cors_allow_origin: Option<Vec<String>>,

    #[arg(long, env, default_value_t = false)]
    pub json_output: bool,

    /// How to assign gRPC batches across workers (`round-robin`, `least-load`, `least-tokens`).
    #[arg(long, env, value_enum, default_value_t = LoadBalancerPolicy::RoundRobin)]
    pub load_balancer: LoadBalancerPolicy,

    /// Emit structured `tracing` lines (target `te_request_timing`) with per-request timings and worker id.
    #[arg(long, env, default_value_t = false)]
    pub request_timing_logs: bool,
}

pub async fn run(args: FrontendArgs) -> anyhow::Result<()> {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    if args.json_output {
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .json()
            .init();
    } else {
        tracing_subscriber::fmt().with_env_filter(filter).init();
    }

    let served_model_name = args
        .served_model_name
        .clone()
        .unwrap_or_else(|| args.model_id.clone());

    let model_root = tokenizer_setup::resolve_model_root_local_or_hub(
        &args.model_id,
        args.revision.clone(),
        args.hf_token.clone(),
        args.huggingface_hub_cache.clone(),
    )
    .await
    .context("resolve tokenizer model root")?;

    let (tokenization, max_input_length) = tokenizer_setup::build_tokenization(
        &model_root,
        args.max_batch_tokens,
        args.auto_truncate,
        args.tokenization_workers,
        args.default_prompt.clone(),
        args.default_prompt_name.clone(),
    )
    .context("tokenizer init")?;

    let urls = parse_worker_list(&args.worker_address);
    if urls.is_empty() {
        anyhow::bail!("at least one --worker-address is required");
    }

    let endpoints = Arc::new(RwLock::new(urls.clone()));

    let use_file_discovery = match args.discovery_backend.as_str() {
        "file" => {
            let dir = args
                .discovery_dir
                .clone()
                .or_else(|| {
                    std::env::var_os("HOME")
                        .map(|h| std::path::PathBuf::from(h).join(".tei").join("workers"))
                })
                .context("file discovery requires $HOME or --discovery-dir")?;
            tokio::fs::create_dir_all(&dir)
                .await
                .with_context(|| format!("create {:?}", dir))?;
            discovery::spawn_file_discovery(
                dir,
                Duration::from_secs(args.discovery_period_secs),
                endpoints.clone(),
                urls.clone(),
            );
            true
        }
        "none" | "" => false,
        other => anyhow::bail!("unknown --discovery-backend {other}"),
    };

    let pool = WorkerClientPool::new(endpoints.clone(), args.load_balancer);

    let mut backoff = Duration::from_millis(200);
    for attempt in 0..60usize {
        if pool.rebuild_channels().await.is_ok() && pool.health().await.is_ok() {
            break;
        }
        if attempt == 59 {
            anyhow::bail!(
                "could not reach any worker via {:?} — start the worker binary first",
                endpoints.read().await
            );
        }
        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(Duration::from_secs(5));
    }

    if use_file_discovery {
        let pool_w = pool.clone();
        let period = Duration::from_secs(args.discovery_period_secs);
        tokio::spawn(async move {
            let mut last = pool_w.current_endpoints_snapshot().await;
            let mut tick = tokio::time::interval(period);
            tick.tick().await;
            loop {
                tick.tick().await;
                let cur = pool_w.current_endpoints_snapshot().await;
                if cur != last {
                    match pool_w.rebuild_channels().await {
                        Ok(()) => {
                            tracing::info!(?cur, "worker endpoints changed; gRPC channels rebuilt");
                            last = cur;
                        }
                        Err(e) => {
                            tracing::warn!(
                                error = %e,
                                ?cur,
                                "gRPC channel rebuild failed after endpoint change"
                            );
                        }
                    }
                }
            }
        });
    }

    let info_resp = pool.info().await.context("worker Info RPC")?;
    let model_type = model_type_from_worker(&info_resp).context("map worker Info")?;

    let worker_cap = (info_resp.max_batch_size_backend != 0)
        .then_some(info_resp.max_batch_size_backend as usize);
    let effective_batch_requests = match (args.max_batch_requests, worker_cap) {
        (Some(u), Some(w)) => Some(u.min(w)),
        (None, Some(w)) => Some(w),
        (Some(u), None) => Some(u),
        (None, None) => None,
    };

    let budget = BatchBudget {
        padded_model: info_resp.padded_model,
        max_batch_tokens: args.max_batch_tokens,
        max_batch_requests: effective_batch_requests,
    };

    let merged_info = Info {
        model_id: args.model_id.clone(),
        model_sha: args.revision.clone(),
        model_dtype: info_resp.model_dtype.clone(),
        served_model_name,
        model_type,
        max_concurrent_requests: args.max_concurrent_requests,
        max_input_length,
        max_batch_tokens: args.max_batch_tokens,
        max_batch_requests: effective_batch_requests,
        max_client_batch_size: args.max_client_batch_size,
        auto_truncate: args.auto_truncate,
        tokenization_workers: args
            .tokenization_workers
            .unwrap_or_else(|| (num_cpus::get() - 1).clamp(1, 64)),
        version: env!("CARGO_PKG_VERSION"),
        sha: option_env!("VERGEN_GIT_SHA"),
        docker_label: option_env!("DOCKER_LABEL"),
    };

    let shared_info = Arc::new(merged_info);

    let ip: IpAddr = args
        .hostname
        .parse()
        .unwrap_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED));
    let prom_socket = SocketAddr::new(ip, 0);
    let prom_builder = prometheus::prometheus_builder(
        prom_socket,
        args.prometheus_port,
        shared_info.max_input_length,
    )
    .context("prometheus builder")?;

    let state = FrontendState {
        tokenization,
        workers: pool,
        info: shared_info.clone(),
        budget,
        concurrency: Arc::new(Semaphore::new(args.max_concurrent_requests)),
        auto_truncate: args.auto_truncate,
        max_client_batch_size: args.max_client_batch_size,
        request_timing_logs: args.request_timing_logs,
    };

    let addr: SocketAddr = format!("{}:{}", args.hostname, args.port)
        .parse()
        .context("http listen address")?;

    http::run(
        state,
        shared_info,
        addr,
        prom_builder,
        args.payload_limit,
        args.api_key,
        args.cors_allow_origin,
    )
    .await?;
    Ok(())
}

# TEI frontend / worker split

This document describes the **decoupled** Text Embeddings Inference layout: an HTTP **`text-embeddings-frontend`** (tokenizer + batching + post-processing) and one or more **`text-embeddings-worker`** processes (full model inference over gRPC). The legacy **`text-embeddings-router`** binary remains in the workspace for backward compatibility (single-process HTTP + backend).

Public Hub / Docker docs still apply for CUDA variants; see the repository [README](./README.md) for GPU images and `--build-arg CUDA_COMPUTE_CAP`.

## Architecture

```mermaid
flowchart LR
    Client -->|HTTP| FE["text-embeddings-frontend"]
    FE -->|WorkerService gRPC| W1["text-embeddings-worker"]
    FE -->|load-balancer policy| W2["text-embeddings-worker"]
    subgraph discovery [Optional discovery]
      D["file: ~/.tei/workers/worker-*.json"]
    end
    W1 -.-> D
    W2 -.-> D
    FE -.-> D
```

Default policy is **round-robin**; you can choose **least-load** (fewest in-flight batches) or **least-tokens** (lowest in-flight token estimate). The frontend tracks load only on the client side (in-flight gRPC per worker). When **`--discovery-backend file`** is enabled, a background task reconnects gRPC channels whenever the merged worker endpoint set changes (same interval as discovery).

- **Frontend**: loads tokenizer and config only, runs **`text_embeddings_core`** tokenization, builds **`text_embeddings_backend_core::Batch`** payloads, sends **`BatchPredict`** / **`BatchEmbed`** RPCs, applies logits post-processing (e.g. rerank softmax/sigmoid).
- **Worker**: wraps existing **`text_embeddings_backend::Backend`** (Candle / ORT / Python path unchanged inside the backend crate), exposes gRPC **`worker.v1.WorkerService`**.
- **`proto/tei.proto`**: unchanged public TEI HTTP/gRPC contract where applicable.
- **`proto/worker.proto`**: new **internal** RPC layer between frontend and workers.

## What was added or changed

| Area | Change |
|------|--------|
| **`proto/worker.proto`** | `BatchPredict`, `BatchEmbed`, `Health`, `Info`; `BatchRequest` aligned with core `Batch`; embed returns `EmbedOutput` (pooled or per-token). |
| **`worker/`** | Crate + `text-embeddings-worker` binary: model download/init, warmup, Prometheus, file discovery registration, tonic server. |
| **`frontend/`** | Crate + `text-embeddings-frontend` binary: tokenizer-only model resolve, **`WorkerClientPool`** (load balancer: `--load-balancer` / in-flight tracking), Axum routes (`/embed`, `/predict`, `/rerank`, `/similarity`, `/tokenize`, `/decode`, `/info`, `/health`, `/metrics`, …). |
| **`core/src/batch_builder.rs`** | `BatchBudget`, `partition_encodings_into_batches` — same packing idea as the router queue for token/request limits across gRPC-bound batches. |
| **`core/Cargo.toml`** | `text-embeddings-backend` dependency enables **`features = ["candle"]`** so frontend/core builds agree on `DType` / backend types when Candle is used. |
| **`router/`** | Unchanged behavior; kept as the monolithic router. |
| **`router/Cargo.toml`**, **`worker/Cargo.toml`** | CUDA feature **`candle-cuda-hopper`** (Flash Attention v3 path for Hopper/sm_90); **`candle-cuda`** and other CUDA presets now explicitly include **`candle`** where needed. |

## Reranking behavior (frontend)

Previously the monolith could queue **one prediction per query–document pair**. With the frontend, rerank typically:

1. Tokenizes **all** `(query, doc_i)` pairs (parallel/async as implemented).
2. Merges encodings into one or more **`Batch`** shards via **`partition_encodings_into_batches`** respecting **`BatchBudget`**.
3. Calls **`BatchPredict`** per shard (minimal RPC count vs one RPC per document).
4. Post-processes scores (e.g. sigmoid / softmax) and sorts.

## Worker discovery (`file`)

- **Worker** (`--discovery-backend file`): writes **`$HOME/.tei/workers/worker-<uuid>.json`** (or `--discovery-dir`) with `{"address": "<host>:<port>"}`.
- **Frontend** (`--discovery-backend file`): periodically reads **`worker-*.json`** in that directory and **merges** those endpoints with **`--worker-address`** (comma-separated baseline list).
- **`--discovery-backend none`**: frontend uses only **`--worker-address`**.

**Important:** the registered address must be **dialable from the frontend host** (not `0.0.0.0`). For local tests set e.g. **`--grpc-hostname 127.0.0.1`** on the worker so the JSON file contains a valid client target.

## Load balancing (`--load-balancer`)

| Value | Behavior |
|--------|----------|
| `round-robin` | Default. Distribute **`BatchPredict`** / **`BatchEmbed`** across workers in RR order (shared counter with periodic health/info probes). |
| `least-load` | Prefer the worker with the smallest **number of in-flight** gRPC inference calls on the frontend. Workers **tied** for the same score use **round-robin** (otherwise every worker at idle would stick to index 0). |
| `least-tokens` | Prefer the worker with the smallest **in-flight tokenizer-units** estimate; **ties** use the same RR as `least-load`. |

This matches the spirit of [NVIDIA Dynamo’s `least-loaded` router mode](https://docs.nvidia.com/dynamo/latest/user-guides/kv-cache-aware-routing) (fewest active connections). Dynamo’s **KV** routing uses a richer cost model and optional **`router_temperature`** for softmax tie-breaking; TEI here only tracks frontend in-flight counts/tokens, so RR on ties is the simple way to spread idle load.

## Request timing logs (`--request-timing-logs`)

When enabled, inference routes emit a structured **`tracing`** event with target **`te_request_timing`** (fields include `worker_id`, `tokenization_ms`, `inference_ms`, `route`, …). Typical filter: **`RUST_LOG=te_request_timing=info`**. Responses also expose **`x-worker-id`** when this flag is on (endpoint URL of the worker that handled the heaviest shard for that request).

## Building

From the workspace root:

```bash
# Default (CPU Candle worker / router); frontend has no GPU feature
cargo build --release -p text-embeddings-frontend -p text-embeddings-worker

# GPU worker (pick one family; needs CUDA toolkit on the build machine)
cargo build --release -p text-embeddings-worker --features candle-cuda          # FlashAttention v2 (typical Ampere+)
cargo build --release -p text-embeddings-worker --features candle-cuda-hopper   # FlashAttention v3 (Hopper / sm_90)
cargo build --release -p text-embeddings-worker --features candle-cuda-turing   # Turing / T4
cargo build --release -p text-embeddings-worker --features candle-cuda-volta    # CUDA without flash
```

Monolithic router with the same CUDA presets:

```bash
cargo build --release -p text-embeddings-router --features candle-cuda-hopper,http
```

Docker images with the right **SM** are described in [README.md](./README.md) (`CUDA_COMPUTE_CAP`, e.g. `90` for H100).

## How to test

### 1. Compile check (no model)

```bash
cd text-embeddings-inference
cargo check -p text-embeddings-frontend -p text-embeddings-worker
cargo check -p text-embeddings-core
```

### 2. Optional unit / integration tests

```bash
# Core batching (no worker required)
cargo test -p text-embeddings-core

# Backend / router tests (per existing Makefile / CI; may need features)
# Example from Makefile (adjust features for your machine):
# cargo test -F text-embeddings-backend-candle/cuda -F text-embeddings-backend-candle/flash-attn \
#   -F text-embeddings-router/candle-cuda --profile release-debug
```

Use the upstream **`Makefile`** and CI **`matrix.json`** when testing full Candle/CUDA stacks.

### 3. Manual end-to-end (two processes)

Terminal A — worker (example: small embedding model on CPU):

```bash
export MODEL_ID=BAAI/bge-small-en-v1.5   # example; pick any supported TEI model

cargo run --release -p text-embeddings-worker -- \
  --model-id "$MODEL_ID" \
  --grpc-hostname 127.0.0.1 \
  --grpc-port 50051 \
  --discovery-backend none
```

Terminal B — frontend:

```bash
cargo run --release -p text-embeddings-frontend -- \
  --model-id "$MODEL_ID" \
  --worker-address http://127.0.0.1:50051 \
  --discovery-backend none \
  --port 3000 \
  --hostname 0.0.0.0
```

With **file discovery**, start the worker using **`--discovery-backend file`** (and matching **`--discovery-dir`** if not using the default), and the frontend with **`--discovery-backend file`** plus a baseline **`--worker-address`** listing at least one known peer if desired.

### 4. HTTP smoke checks

```bash
# Frontend
curl -s http://127.0.0.1:3000/health
curl -s http://127.0.0.1:3000/info | jq .

# Embeddings (model must be embedding-class)
curl -s http://127.0.0.1:3000/embed \
  -H 'Content-Type: application/json' \
  -d '{"inputs":"hello"}' | jq .

# Reranker model: POST /rerank with your model's expected JSON shape (see existing TEI docs)
```

Worker exposes **gRPC** on **`--grpc-port`** (health/info are also used by the frontend client on startup).

### 5. Failure modes to verify

- Start **frontend before worker**: startup should **retry** then exit with an error if no worker becomes healthy (by design).
- **Mismatched `model_id` / tokenizer** between frontend and worker: requests may fail or produce garbage; keep the same Hub id (and revision) on both sides.
- **`--pooling` on a rerank/classifier worker** (e.g. Qwen3 reranker): [`worker/src/init.rs`](worker/src/init.rs) can infer an **embedding** backend, so the frontend’s cached `/info` sees a non-reranker and **`POST /rerank` returns `model is not a reranker`**. Omit `--pooling` for rerankers; use it for embedding checkpoints only.

## Reference: main CLI flags

| Binary | Role |
|--------|------|
| **`text-embeddings-worker`** | `--model-id`, `--revision`, `--grpc-hostname`, `--grpc-port`, `--max-batch-tokens`, `--max-batch-requests`, `--discovery-backend`, `--discovery-dir`, `--prometheus-port`, … |
| **`text-embeddings-frontend`** | Same as above, plus **`--load-balancer`**, **`--request-timing-logs`**, Prometheus counter **`te_worker_requests_total{worker=...}`** per worker endpoint. |

Use **`--help`** on each binary for the full list.

## See also

- [README.md](./README.md) — general TEI usage, CUDA Docker builds, supported hardware.
- [proto/worker.proto](./proto/worker.proto) — internal RPC schema (`worker.v1`).

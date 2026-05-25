//! Axum HTTP server: tokenization locally, inference via TEI worker gRPC.
#![allow(clippy::too_many_arguments)]

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context as _;
use axum::extract::{DefaultBodyLimit, Extension};
use axum::http::{HeaderMap, Method};
use axum::routing::{get, post};
use axum::{http::StatusCode, Json, Router};
use futures::future::{join_all, try_join_all};
use metrics_exporter_prometheus::PrometheusBuilder;
use simsimd::SpatialSimilarity;
use tokenizers::TruncationDirection;
use tokio::sync::Semaphore;
use tower_http::cors::{AllowOrigin, CorsLayer};
use tracing::instrument;
use utoipa::OpenApi;
use utoipa_swagger_ui::SwaggerUi;

use text_embeddings_backend_core::{BackendError, Batch};
use text_embeddings_core::batch_builder::{partition_encodings_into_batches, BatchBudget};
use text_embeddings_core::tokenization::{
    into_tokens, EncodingInput, SimpleToken as CoreSimpleToken, Tokenization,
};
use text_embeddings_core::TextEmbeddingsError;

use crate::api::{ErrorResponse, ErrorType, Info, ModelType};
use crate::http::types::{
    DecodeRequest, DecodeResponse, EmbedRequest, EmbedResponse, Input as HttpInput, InputIds,
    InputType, PredictInput, PredictRequest, PredictResponse, Prediction, Rank, RerankRequest,
    RerankResponse, Sequence, SimilarityRequest, SimilarityResponse, SimpleToken, TokenizeInput,
    TokenizeRequest, TokenizeResponse,
};
use crate::metadata::ResponseMetadata;
use crate::pb::{embed_output, EmbedOutput};
use crate::scores::post_process_logits;
use crate::shutdown::shutdown_signal;
use crate::worker_client::{batch_token_cost, WorkerClientPool, WorkerSelection};

#[derive(Clone)]
pub struct FrontendState {
    pub tokenization: Tokenization,
    pub workers: WorkerClientPool,
    pub info: Arc<Info>,
    pub budget: BatchBudget,
    pub concurrency: Arc<Semaphore>,
    pub auto_truncate: bool,
    pub max_client_batch_size: usize,
    pub request_timing_logs: bool,
}

#[derive(Default, Clone)]
struct InferenceShardInfo {
    shards: Vec<(u64, WorkerSelection)>,
}

impl InferenceShardInfo {
    fn record(&mut self, cost: u64, sel: WorkerSelection) {
        self.shards.push((cost, sel));
    }

    fn primary_endpoint(&self) -> Option<String> {
        self.shards
            .iter()
            .max_by_key(|(c, _)| *c)
            .map(|(_, s)| s.endpoint.clone())
    }

    fn merge(&mut self, other: InferenceShardInfo) {
        self.shards.extend(other.shards);
    }
}

fn backend_inference(msg: impl Into<String>) -> TextEmbeddingsError {
    TextEmbeddingsError::Backend(BackendError::Inference(msg.into()))
}

fn take_pooled(out: EmbedOutput) -> Result<Vec<f32>, TextEmbeddingsError> {
    match out.variant {
        Some(embed_output::Variant::Pooled(f)) => Ok(f.data),
        _ => Err(backend_inference(
            "worker returned non-pooled embedding (expected pooled output)",
        )),
    }
}

fn predictions_from_scores(id2label: &HashMap<String, String>, scores: &[f32]) -> Vec<Prediction> {
    let mut predictions = scores
        .iter()
        .enumerate()
        .map(|(i, score)| Prediction {
            score: *score,
            label: id2label
                .get(&i.to_string())
                .cloned()
                .unwrap_or_else(|| i.to_string()),
        })
        .collect::<Vec<_>>();
    predictions.sort_by(|a, b| a.score.partial_cmp(&b.score).unwrap());
    predictions.reverse();
    predictions
}

async fn pooled_embeddings_for_encodings(
    state: &FrontendState,
    encodings: Vec<text_embeddings_core::tokenization::ValidEncoding>,
    pooling_rows: Vec<bool>,
) -> Result<(Vec<Vec<f32>>, InferenceShardInfo), TextEmbeddingsError> {
    let entries: Vec<_> = encodings
        .into_iter()
        .zip(pooling_rows.into_iter())
        .collect();
    let batches: Vec<Batch> = partition_encodings_into_batches(entries, state.budget);
    let n_batches = batches.len();
    if n_batches > 1 {
        tracing::warn!(
            n_batches,
            "embed: request split into multiple gRPC BatchEmbed shards; raise --max-batch-tokens for lower latency"
        );
    } else {
        tracing::debug!(n_batches, "embed: single BatchEmbed shard");
    }
    let workers = state.workers.clone();
    let responses = try_join_all(batches.into_iter().map(|batch| {
        let w = workers.clone();
        let cost = batch_token_cost(&batch);
        async move {
            let (resp, sel) = w
                .batch_embed(batch)
                .await
                .map_err(|e| backend_inference(e.to_string()))?;
            Ok::<_, TextEmbeddingsError>((resp, sel, cost))
        }
    }))
    .await?;
    let mut pooled_out = Vec::new();
    let mut shard_info = InferenceShardInfo::default();
    for (resp, sel, cost) in responses {
        shard_info.record(cost, sel);
        for row in resp.outputs.into_iter() {
            pooled_out.push(take_pooled(row)?);
        }
    }
    if shard_info.shards.len() > 1 {
        tracing::debug!(
            n_shards = shard_info.shards.len(),
            "embed: multiple worker shards"
        );
    }
    Ok((pooled_out, shard_info))
}

async fn predict_logits_for_encodings(
    state: &FrontendState,
    encodings: Vec<text_embeddings_core::tokenization::ValidEncoding>,
) -> Result<(Vec<Vec<f32>>, InferenceShardInfo), TextEmbeddingsError> {
    let tuples: Vec<_> = encodings.into_iter().map(|e| (e, true)).collect();
    let batches: Vec<Batch> = partition_encodings_into_batches(tuples, state.budget);
    let n_batches = batches.len();
    if n_batches > 1 {
        tracing::warn!(
            n_batches,
            "predict_logits: request split into multiple gRPC BatchPredict shards; raise --max-batch-tokens for lower latency"
        );
    } else {
        tracing::debug!(n_batches, "predict_logits: single BatchPredict shard");
    }
    let workers = state.workers.clone();
    let responses = try_join_all(batches.into_iter().map(|batch| {
        let w = workers.clone();
        let cost = batch_token_cost(&batch);
        async move {
            let (resp, sel) = w
                .batch_predict(batch)
                .await
                .map_err(|e| backend_inference(e.to_string()))?;
            Ok::<_, TextEmbeddingsError>((resp, sel, cost))
        }
    }))
    .await?;
    let mut all = Vec::new();
    let mut shard_info = InferenceShardInfo::default();
    for (resp, sel, cost) in responses {
        shard_info.record(cost, sel);
        for s in resp.scores {
            all.push(s.values);
        }
    }
    if shard_info.shards.len() > 1 {
        tracing::debug!(
            n_shards = shard_info.shards.len(),
            "predict_logits: multiple worker shards"
        );
    }
    Ok((all, shard_info))
}

fn normalize_embedding(v: &mut [f32]) {
    let scale = (1.0
        / v.iter()
            .map(|x| {
                let x = *x as f64;
                x * x
            })
            .sum::<f64>()
            .sqrt()) as f32;
    for x in v.iter_mut() {
        *x *= scale;
    }
}

#[utoipa::path(get, path = "/info", responses((status = 200, body = Info)))]
async fn get_model_info(info: Extension<Arc<Info>>) -> Json<Info> {
    Json((info.0).as_ref().clone())
}

#[instrument(skip(state))]
async fn health(state: Extension<FrontendState>) -> Result<(), (StatusCode, Json<ErrorResponse>)> {
    state.workers.health().await.map_err(|_| {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ErrorResponse {
                error: "unhealthy".into(),
                error_type: ErrorType::Unhealthy,
            }),
        )
    })?;
    Ok(())
}

#[instrument(skip_all)]
async fn rerank(
    state: Extension<FrontendState>,
    Extension(info): Extension<Arc<Info>>,
    Json(req): Json<RerankRequest>,
) -> Result<(HeaderMap, Json<RerankResponse>), (StatusCode, Json<ErrorResponse>)> {
    let span = tracing::Span::current();
    let start = Instant::now();

    if req.texts.is_empty() {
        Err(ErrorResponse {
            error: "`texts` cannot be empty".into(),
            error_type: ErrorType::Empty,
        })?;
    }
    matches!(&info.model_type, ModelType::Reranker(_))
        .then_some(())
        .ok_or_else(|| ErrorResponse {
            error: "model is not a reranker".into(),
            error_type: ErrorType::Backend,
        })?;

    let n = req.texts.len();
    if n > info.max_client_batch_size {
        Err(ErrorResponse {
            error: format!("batch size {n} exceeds max {}", info.max_client_batch_size),
            error_type: ErrorType::Validation,
        })?;
    }

    let _permit = state
        .concurrency
        .clone()
        .try_acquire_owned()
        .map_err(|_| ErrorResponse {
            error: "Model is overloaded".into(),
            error_type: ErrorType::Overloaded,
        })?;

    let truncate = req.truncate.unwrap_or(info.auto_truncate);
    let dir: TruncationDirection = req.truncation_direction.into();

    let tok_start = Instant::now();
    let futs: Vec<_> = req
        .texts
        .iter()
        .map(|t| {
            let tok = state.tokenization.clone();
            let q = req.query.clone();
            let t = t.clone();
            async move {
                tok.encode(EncodingInput::Dual(q, t), truncate, dir, None)
                    .await
            }
        })
        .collect();
    let encodings: Vec<_> = join_all(futs)
        .await
        .into_iter()
        .collect::<Result<_, _>>()
        .map_err(ErrorResponse::from)?;
    let tokenization = tok_start.elapsed();
    let compute_tokens = encodings.iter().map(|e| e.input_ids.len()).sum::<usize>();

    let t_inf = Instant::now();
    let (logits, shard_info) = predict_logits_for_encodings(&state, encodings)
        .await
        .map_err(ErrorResponse::from)?;
    let inference = t_inf.elapsed();

    let query_chars = req.query.chars().count();
    let mut doc_chars = 0usize;
    let mut ranks = Vec::with_capacity(n);
    for (i, (text, logits_row)) in req.texts.iter().zip(logits.into_iter()).enumerate() {
        doc_chars += text.chars().count();
        let processed = post_process_logits(logits_row, req.raw_scores);
        let score = *processed.first().unwrap_or(&f32::NAN);
        if score.is_nan() {
            Err(ErrorResponse {
                error: "score is NaN".into(),
                error_type: ErrorType::Backend,
            })?;
        }
        ranks.push(Rank {
            index: i,
            text: if req.return_text {
                Some(text.clone())
            } else {
                None
            },
            score,
        });
    }
    ranks.sort_by(|x, y| x.score.partial_cmp(&y.score).unwrap());
    ranks.reverse();

    let worker_opt = state
        .request_timing_logs
        .then(|| shard_info.primary_endpoint())
        .flatten();

    let metadata = ResponseMetadata::new(
        query_chars * n + doc_chars,
        compute_tokens,
        start,
        tokenization,
        Duration::ZERO,
        inference,
        worker_opt,
    );
    metadata.record_span(&span);
    metadata.record_metrics();
    metadata.log_request_timing("/rerank", state.request_timing_logs);
    Ok((HeaderMap::from(metadata), Json(RerankResponse(ranks))))
}

async fn classify_one_sequence(
    state: &FrontendState,
    truncate: bool,
    dir: TruncationDirection,
    raw_scores: bool,
    seq: Sequence,
) -> Result<(Vec<f32>, Duration, Duration, InferenceShardInfo), ErrorResponse> {
    let tok0 = Instant::now();
    let enc = state
        .tokenization
        .encode(seq.into(), truncate, dir, None)
        .await
        .map_err(ErrorResponse::from)?;
    let tokenization = tok0.elapsed();

    let inf0 = Instant::now();
    let (mut logits, shard_info) = predict_logits_for_encodings(state, vec![enc])
        .await
        .map_err(ErrorResponse::from)?;
    let inference = inf0.elapsed();

    Ok((
        post_process_logits(logits.pop().unwrap_or_default(), raw_scores),
        tokenization,
        inference,
        shard_info,
    ))
}

#[instrument(skip_all)]
async fn predict(
    state: Extension<FrontendState>,
    Extension(info): Extension<Arc<Info>>,
    Json(req): Json<PredictRequest>,
) -> Result<(HeaderMap, Json<PredictResponse>), (StatusCode, Json<ErrorResponse>)> {
    let span = tracing::Span::current();
    let start = Instant::now();

    matches!(
        &info.model_type,
        ModelType::Classifier(_) | ModelType::Reranker(_)
    )
    .then_some(())
    .ok_or_else(|| ErrorResponse {
        error: "not a classifier model".into(),
        error_type: ErrorType::Backend,
    })?;
    let id2label = match &info.model_type {
        ModelType::Classifier(c) | ModelType::Reranker(c) => &c.id2label,
        ModelType::Embedding(_) => unreachable!(),
    };

    let truncate = req.truncate.unwrap_or(info.auto_truncate);
    let dir = req.truncation_direction.into();
    let rs = req.raw_scores;

    let _permit = state
        .concurrency
        .clone()
        .try_acquire_owned()
        .map_err(|_| ErrorResponse {
            error: "Model is overloaded".into(),
            error_type: ErrorType::Overloaded,
        })?;

    let (response, tokenization_total, inference_total, compute_chars, tokens, shard_info) =
        match &req.inputs {
            PredictInput::Single(seq) => {
                let (scores, tok, inf, shards) =
                    classify_one_sequence(&state, truncate, dir, rs, seq.clone()).await?;
                let predictions = predictions_from_scores(id2label, &scores);
                let compute_chars = seq.count_chars();
                let tk = predictions.len().max(1);
                (
                    PredictResponse::Single(predictions),
                    tok,
                    inf,
                    compute_chars,
                    tk,
                    shards,
                )
            }
            PredictInput::Batch(seqs) => {
                if seqs.is_empty() {
                    Err(ErrorResponse {
                        error: "`inputs` batch empty".into(),
                        error_type: ErrorType::Empty,
                    })?;
                }
                if seqs.len() > info.max_client_batch_size {
                    Err(ErrorResponse {
                        error: "batch too large".into(),
                        error_type: ErrorType::Validation,
                    })?;
                }
                let mut futs = Vec::with_capacity(seqs.len());
                for seq in seqs.iter().cloned() {
                    let st = state.0.clone();
                    futs.push(
                        async move { classify_one_sequence(&st, truncate, dir, rs, seq).await },
                    );
                }
                let outs = join_all(futs)
                    .await
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()?;

                let n = seqs.len() as u128;
                let tokenization_total = Duration::from_nanos(
                    (outs.iter().map(|(_, t, _, _)| t.as_nanos()).sum::<u128>() / n.max(1)) as u64,
                );
                let inference_total = Duration::from_nanos(
                    (outs
                        .iter()
                        .map(|(_, _, inf, _)| inf.as_nanos())
                        .sum::<u128>()
                        / n.max(1)) as u64,
                );

                let mut merged_shards = InferenceShardInfo::default();
                let mut batch_preds = Vec::with_capacity(seqs.len());
                let mut chars = 0usize;
                let mut token_count = 0usize;
                for (seq, (scores, _, _, sh)) in seqs.iter().zip(outs.into_iter()) {
                    chars += seq.count_chars();
                    token_count += scores.len().max(1);
                    batch_preds.push(predictions_from_scores(id2label, &scores));
                    merged_shards.merge(sh);
                }
                (
                    PredictResponse::Batch(batch_preds),
                    tokenization_total,
                    inference_total,
                    chars,
                    token_count,
                    merged_shards,
                )
            }
        };

    let worker_opt = state
        .request_timing_logs
        .then(|| shard_info.primary_endpoint())
        .flatten();

    let metadata = ResponseMetadata::new(
        compute_chars,
        tokens,
        start,
        tokenization_total,
        Duration::ZERO,
        inference_total,
        worker_opt,
    );
    metadata.record_span(&span);
    metadata.record_metrics();
    metadata.log_request_timing("/predict", state.request_timing_logs);
    Ok((HeaderMap::from(metadata), Json(response)))
}

async fn embed_one(
    state: &FrontendState,
    truncate: bool,
    dir: TruncationDirection,
    prompt_name: Option<String>,
    inp: InputType,
    normalize: bool,
    dimensions: Option<usize>,
    pooling: &str,
) -> Result<(Vec<f32>, Duration, Duration, InferenceShardInfo), ErrorResponse> {
    let tok0 = Instant::now();
    let enc = state
        .tokenization
        .encode(inp.into(), truncate, dir, prompt_name)
        .await
        .map_err(ErrorResponse::from)?;
    let tokenization = tok0.elapsed();

    let inf0 = Instant::now();
    let (mut pooled, shard_info) = pooled_embeddings_for_encodings(state, vec![enc], vec![true])
        .await
        .map_err(ErrorResponse::from)?;
    let inference = inf0.elapsed();

    let mut v = pooled.pop().ok_or_else(|| ErrorResponse {
        error: "missing embedding row".into(),
        error_type: ErrorType::Backend,
    })?;
    let is_splade = pooling == "splade";
    if let Some(mrl) = dimensions {
        if mrl == 0 || mrl > v.len() {
            return Err(ErrorResponse {
                error: "invalid dimensions".into(),
                error_type: ErrorType::Validation,
            });
        }
        v.truncate(mrl);
    }
    if normalize && !is_splade {
        normalize_embedding(&mut v);
    }
    Ok((v, tokenization, inference, shard_info))
}

#[instrument(skip_all)]
async fn embed(
    state: Extension<FrontendState>,
    Extension(info): Extension<Arc<Info>>,
    Json(req): Json<EmbedRequest>,
) -> Result<(HeaderMap, Json<EmbedResponse>), (StatusCode, Json<ErrorResponse>)> {
    embed_inner(state.0.clone(), info.clone(), req, "/embed").await
}

async fn embed_inner(
    state: FrontendState,
    info: Arc<Info>,
    req: EmbedRequest,
    timing_route: &'static str,
) -> Result<(HeaderMap, Json<EmbedResponse>), (StatusCode, Json<ErrorResponse>)> {
    let span = tracing::Span::current();
    matches!(&info.model_type, ModelType::Embedding(_))
        .then_some(())
        .ok_or_else(|| ErrorResponse {
            error: "not an embedding model".into(),
            error_type: ErrorType::Backend,
        })?;
    let pooling = match &info.model_type {
        ModelType::Embedding(m) => m.pooling.clone(),
        _ => unreachable!(),
    };
    let truncate = req.truncate.unwrap_or(info.auto_truncate);
    let dir: TruncationDirection = req.truncation_direction.into();
    let is_splade = pooling == "splade";

    let _permit = state
        .concurrency
        .clone()
        .try_acquire_owned()
        .map_err(|_| ErrorResponse {
            error: "Model is overloaded".into(),
            error_type: ErrorType::Overloaded,
        })?;

    if is_splade && req.normalize {
        return Err(ErrorResponse {
            error: "normalize incompatible with SPLADE".into(),
            error_type: ErrorType::Validation,
        }
        .into());
    }

    let start = Instant::now();
    let (response, tokenization_avg, inference_avg, chars, tokens, shard_info) = match &req.inputs {
        HttpInput::Single(inp) => {
            let inp = inp.clone();
            let (v, tok_d, inf_d, shards) = embed_one(
                &state,
                truncate,
                dir,
                req.prompt_name.clone(),
                inp.clone(),
                req.normalize,
                req.dimensions,
                &pooling,
            )
            .await?;
            let compute_chars = match &inp {
                InputType::String(s) => s.chars().count(),
                InputType::Ids(ids) => ids.len(),
            };
            (
                EmbedResponse(vec![v]),
                tok_d,
                inf_d,
                compute_chars,
                1usize,
                shards,
            )
        }
        HttpInput::Batch(rows) => {
            if rows.is_empty() {
                Err(ErrorResponse {
                    error: "empty batch".into(),
                    error_type: ErrorType::Empty,
                })?;
            }
            if rows.len() > info.max_client_batch_size {
                Err(ErrorResponse {
                    error: "batch too large".into(),
                    error_type: ErrorType::Validation,
                })?;
            }
            let mut futs = Vec::with_capacity(rows.len());
            let mut chr = 0usize;
            for r in rows {
                chr += r.count_chars();
                let st = state.clone();
                let r = r.clone();
                let pool = pooling.clone();
                let prompt = req.prompt_name.clone();
                let norm = req.normalize;
                let dim = req.dimensions;
                futs.push(async move {
                    embed_one(&st, truncate, dir, prompt, r, norm, dim, &pool).await
                });
            }
            let outs = join_all(futs)
                .await
                .into_iter()
                .collect::<Result<Vec<_>, _>>()?;
            let n = rows.len() as u128;
            let sum_tok: u128 = outs.iter().map(|(_, t, _, _)| t.as_nanos()).sum();
            let sum_inf: u128 = outs.iter().map(|(_, _, inf, _)| inf.as_nanos()).sum();
            let tokenization_avg = Duration::from_nanos((sum_tok / n.max(1)) as u64);
            let inference_avg = Duration::from_nanos((sum_inf / n.max(1)) as u64);
            let mut merged_shards = InferenceShardInfo::default();
            let mut vecs = Vec::with_capacity(rows.len());
            for (v, _, _, sh) in outs {
                merged_shards.merge(sh);
                vecs.push(v);
            }
            (
                EmbedResponse(vecs),
                tokenization_avg,
                inference_avg,
                chr,
                rows.len(),
                merged_shards,
            )
        }
    };

    let worker_opt = state
        .request_timing_logs
        .then(|| shard_info.primary_endpoint())
        .flatten();

    let metadata = ResponseMetadata::new(
        chars,
        tokens,
        start,
        tokenization_avg,
        Duration::ZERO,
        inference_avg,
        worker_opt,
    );
    metadata.record_span(&span);
    metadata.record_metrics();
    metadata.log_request_timing(timing_route, state.request_timing_logs);
    Ok((HeaderMap::from(metadata), Json(response)))
}

#[instrument(skip_all)]
async fn similarity(
    state: Extension<FrontendState>,
    Extension(info): Extension<Arc<Info>>,
    Json(req): Json<SimilarityRequest>,
) -> Result<(HeaderMap, Json<SimilarityResponse>), (StatusCode, Json<ErrorResponse>)> {
    matches!(&info.model_type, ModelType::Embedding(_))
        .then_some(())
        .ok_or_else(|| ErrorResponse {
            error: "not an embedding model".into(),
            error_type: ErrorType::Backend,
        })?;
    let n_all = req.inputs.sentences.len() + 1;
    if req.inputs.sentences.is_empty() {
        Err(ErrorResponse {
            error: "`inputs.sentences` empty".into(),
            error_type: ErrorType::Empty,
        })?;
    }
    if n_all > info.max_client_batch_size {
        Err(ErrorResponse {
            error: "batch too large".into(),
            error_type: ErrorType::Validation,
        })?;
    }
    let params = req.parameters.unwrap_or_default();
    let embed_req = EmbedRequest {
        inputs: HttpInput::Batch({
            let mut v = vec![InputType::String(req.inputs.source_sentence.clone())];
            v.extend(req.inputs.sentences.iter().cloned().map(InputType::String));
            v
        }),
        truncate: params.truncate,
        truncation_direction: params.truncation_direction,
        prompt_name: params.prompt_name,
        normalize: false,
        dimensions: None,
    };
    let (headers, Json(embed_resp)) =
        embed_inner(state.0.clone(), info.clone(), embed_req, "/similarity").await?;
    let vecs = embed_resp.0;
    let mut distances = Vec::with_capacity(req.inputs.sentences.len());
    let src = &vecs[0];
    for i in 1..vecs.len() {
        distances.push(1.0 - f32::cosine(src, &vecs[i]).unwrap_or(0.0) as f32);
    }
    Ok((headers, Json(SimilarityResponse(distances))))
}

#[instrument(skip_all)]
async fn tokenize(
    state: Extension<FrontendState>,
    Extension(info): Extension<Arc<Info>>,
    Json(req): Json<TokenizeRequest>,
) -> Result<Json<TokenizeResponse>, (StatusCode, Json<ErrorResponse>)> {
    let inner = move |input: String,
                      tok: Tokenization,
                      add_special_tokens: bool,
                      prompt_name: Option<String>| async move {
        let (prompt_opt, encoding) = tok
            .tokenize(
                EncodingInput::Single(input.clone()),
                add_special_tokens,
                prompt_name,
            )
            .await
            .map_err(ErrorResponse::from)?;
        let display_input = prompt_opt.unwrap_or_else(|| input.clone());
        let tokens: Vec<SimpleToken> = into_tokens(encoding, &display_input)
            .into_iter()
            .map(
                |CoreSimpleToken {
                     id,
                     text,
                     special,
                     start,
                     stop,
                 }| SimpleToken {
                    id,
                    text,
                    special,
                    start,
                    stop,
                },
            )
            .collect();
        Ok::<_, ErrorResponse>(tokens)
    };

    match &req.inputs {
        TokenizeInput::Single(s) => Ok(Json(TokenizeResponse(vec![
            inner(
                s.clone(),
                state.tokenization.clone(),
                req.add_special_tokens,
                req.prompt_name.clone(),
            )
            .await?,
        ]))),
        TokenizeInput::Batch(inputs) => {
            if inputs.is_empty() {
                Err(ErrorResponse {
                    error: "empty inputs".into(),
                    error_type: ErrorType::Empty,
                })?;
            }
            if inputs.len() > info.max_client_batch_size {
                Err(ErrorResponse {
                    error: "batch too large".into(),
                    error_type: ErrorType::Validation,
                })?;
            }
            let mut f = Vec::new();
            for s in inputs {
                f.push(inner(
                    s.clone(),
                    state.tokenization.clone(),
                    req.add_special_tokens,
                    req.prompt_name.clone(),
                ));
            }
            let out = join_all(f)
                .await
                .into_iter()
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Json(TokenizeResponse(out)))
        }
    }
}

#[instrument(skip_all)]
async fn decode(
    state: Extension<FrontendState>,
    Json(req): Json<DecodeRequest>,
) -> Result<Json<DecodeResponse>, (StatusCode, Json<ErrorResponse>)> {
    let tok = state.tokenization.clone();

    let decode_inner = move |ids: Vec<u32>, skip: bool, tok: Tokenization| async move {
        tok.decode(ids, skip).await.map_err(ErrorResponse::from)
    };

    let texts = match req.ids {
        InputIds::Single(ids) => {
            vec![decode_inner(ids, req.skip_special_tokens, tok.clone()).await?]
        }
        InputIds::Batch(ids) => {
            if ids.is_empty() {
                Err(ErrorResponse {
                    error: "`ids` cannot be empty".into(),
                    error_type: ErrorType::Empty,
                })?;
            }
            let batch_size = ids.len();
            if batch_size > state.max_client_batch_size {
                Err(ErrorResponse {
                    error: format!(
                        "batch size {batch_size} > maximum allowed batch size {}",
                        state.max_client_batch_size
                    ),
                    error_type: ErrorType::Validation,
                })?;
            }
            let mut futures = Vec::with_capacity(batch_size);
            for row in ids {
                futures.push(decode_inner(row, req.skip_special_tokens, tok.clone()));
            }
            join_all(futures)
                .await
                .into_iter()
                .collect::<Result<Vec<String>, ErrorResponse>>()?
        }
    };
    Ok(Json(DecodeResponse(texts)))
}

async fn metrics_prom(prom: Extension<metrics_exporter_prometheus::PrometheusHandle>) -> String {
    prom.render()
}

#[derive(OpenApi)]
#[openapi(paths(get_model_info))]
struct ApiDoc;

pub async fn run(
    state: FrontendState,
    info: Arc<Info>,
    addr: SocketAddr,
    prom_builder: PrometheusBuilder,
    payload_limit: usize,
    api_key: Option<String>,
    cors_allow_origin: Option<Vec<String>>,
) -> anyhow::Result<()> {
    let (recorder, _) = prom_builder.build().context("prometheus build")?;
    let prom_handle = recorder.handle();
    metrics::set_global_recorder(recorder).context("prometheus recorder")?;

    let allow_origin: Option<AllowOrigin> = cors_allow_origin.map(|origins| {
        if origins.iter().any(|o| o == "*") {
            AllowOrigin::any()
        } else {
            AllowOrigin::list(origins.into_iter().map(|o| o.parse().unwrap()))
        }
    });
    let cors_layer = CorsLayer::new()
        .allow_methods([Method::GET, Method::POST])
        .allow_headers([axum::http::header::CONTENT_TYPE])
        .allow_origin(allow_origin.unwrap_or(AllowOrigin::any()));

    let mut routes = Router::new()
        .route("/info", get(get_model_info))
        .route("/embed", post(embed))
        .route("/predict", post(predict))
        .route("/rerank", post(rerank))
        .route("/similarity", post(similarity))
        .route("/tokenize", post(tokenize))
        .route("/decode", post(decode));

    let public = Router::new()
        .route("/health", get(health))
        .route("/", get(health))
        .route("/ping", get(health))
        .route("/metrics", get(metrics_prom));

    routes = match &info.model_type {
        ModelType::Classifier(_) => routes
            .route("/", post(predict))
            .route("/invocations", post(predict)),
        ModelType::Reranker(_) => routes
            .route("/", post(rerank))
            .route("/invocations", post(rerank)),
        ModelType::Embedding(_) => {
            if std::env::var("TASK").ok().as_deref() == Some("sentence-similarity") {
                routes
                    .route("/", post(similarity))
                    .route("/invocations", post(similarity))
            } else {
                routes
                    .route("/", post(embed))
                    .route("/invocations", post(embed))
            }
        }
    };

    if let Some(api_key) = api_key {
        let prefix = format!("Bearer {}", api_key);
        let api_key: &'static str = prefix.leak();
        routes = routes.layer(axum::middleware::from_fn(
            move |headers: HeaderMap,
                  request: axum::extract::Request,
                  next: axum::middleware::Next| async move {
                use axum::http::header::AUTHORIZATION;
                match headers.get(AUTHORIZATION) {
                    Some(t) if t == api_key => Ok(next.run(request).await),
                    _ => Err(StatusCode::UNAUTHORIZED),
                }
            },
        ));
    }

    let app = Router::new()
        .merge(SwaggerUi::new("/docs").url("/api-doc/openapi.json", ApiDoc::openapi()))
        .merge(routes)
        .merge(public)
        .layer(Extension(state))
        .layer(Extension(info.clone()))
        .layer(Extension(prom_handle.clone()))
        .layer(DefaultBodyLimit::max(payload_limit))
        .layer(cors_layer);

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("bind {addr}"))?;
    tracing::info!("Frontend HTTP listening on {addr}");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

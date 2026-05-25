use text_embeddings_backend::{Backend, BackendError, Embedding, ModelType};
use tonic::{Request, Response, Status};

use crate::proto::worker_service_server::WorkerService;

use crate::proto::{
    self, BatchEmbedResponse, BatchPredictResponse, ClassifierProto, EmbeddingProto, EmbedOutput,
    FloatVec, HealthResponse, InfoResponse, Score, TokenSequence, WorkerModelKind,
};

/// Shared service state assembled at worker startup.
#[derive(Clone)]
pub struct WorkerServiceState {
    pub backend: Backend,
    pub padded_model: bool,
    pub dtype: text_embeddings_backend::DType,
    pub api_model: crate::init::ApiModelInfo,
}

fn status_from_backend_err(e: BackendError) -> Status {
    Status::internal(e.to_string())
}

pub fn grpc_batch_into_core(
    batch: proto::BatchRequest,
) -> Result<text_embeddings_backend::Batch, Status> {
    if batch.cu_seq_lengths.len() < 2 {
        return Err(Status::invalid_argument(
            "`cu_seq_lengths` must have length batch_size + 1",
        ));
    }
    let batch_size = batch.cu_seq_lengths.len() - 1;
    let total_tokens = *batch
        .cu_seq_lengths
        .last()
        .expect("cu_seq_lengths non-empty tail") as usize;

    if batch.input_ids.len() != total_tokens
        || batch.token_type_ids.len() != total_tokens
        || batch.position_ids.len() != total_tokens
    {
        return Err(Status::invalid_argument(
            "`input_*` flattened lengths must match last `cu_seq_lengths` element",
        ));
    }

    if batch.pooled_indices.len() + batch.raw_indices.len() != batch_size {
        return Err(Status::invalid_argument(
            "`pooled_indices.len() + raw_indices.len()` must equal batch_size",
        ));
    }

    Ok(text_embeddings_backend::Batch {
        input_ids: batch.input_ids,
        token_type_ids: batch.token_type_ids,
        position_ids: batch.position_ids,
        cumulative_seq_lengths: batch.cu_seq_lengths,
        max_length: batch.max_length,
        pooled_indices: batch.pooled_indices,
        raw_indices: batch.raw_indices,
    })
}

fn embeddings_to_proto_outputs(
    batch_len: usize,
    embeddings: text_embeddings_backend::Embeddings,
) -> Result<Vec<EmbedOutput>, Status> {
    let mut outs = Vec::with_capacity(batch_len);
    let mut emb_map = embeddings;
    for i in 0..batch_len {
        let embedding = emb_map.remove(&i).ok_or_else(|| {
            Status::internal(format!("missing embedding for batch index {}", i))
        })?;
        let out = match embedding {
            Embedding::Pooled(v) => EmbedOutput {
                variant: Some(proto::embed_output::Variant::Pooled(FloatVec { data: v })),
            },
            Embedding::All(rows) => {
                let tokens = TokenSequence {
                    token_vectors: rows
                        .into_iter()
                        .map(|r| FloatVec { data: r })
                        .collect(),
                };
                EmbedOutput {
                    variant: Some(proto::embed_output::Variant::Tokens(tokens)),
                }
            }
        };
        outs.push(out);
    }
    Ok(outs)
}

#[tonic::async_trait]
impl WorkerService for WorkerServiceState {
    async fn batch_predict(
        &self,
        request: Request<proto::BatchRequest>,
    ) -> Result<Response<BatchPredictResponse>, Status> {
        let batch_req = request.into_inner();
        let batch = grpc_batch_into_core(batch_req)?;

        if !matches!(self.backend.model_type, ModelType::Classifier) {
            return Err(Status::failed_precondition(
                "`BatchPredict` requested for non-classifier backend",
            ));
        }

        let batch_len = batch.len();

        let (predictions, _dur) = self
            .backend
            .clone()
            .predict(batch)
            .await
            .map_err(status_from_backend_err)?;

        let mut preds = predictions;
        let mut scores = Vec::with_capacity(batch_len);
        for i in 0..batch_len {
            let row = preds.remove(&i).ok_or_else(|| {
                Status::internal(format!("missing prediction for batch index {}", i))
            })?;
            scores.push(Score { values: row });
        }

        Ok(Response::new(BatchPredictResponse { scores }))
    }

    async fn batch_embed(
        &self,
        request: Request<proto::BatchRequest>,
    ) -> Result<Response<BatchEmbedResponse>, Status> {
        let batch_req = request.into_inner();
        let batch = grpc_batch_into_core(batch_req)?;

        if !matches!(self.backend.model_type, ModelType::Embedding(..)) {
            return Err(Status::failed_precondition(
                "`BatchEmbed` requested for classifier / reranker backend",
            ));
        }

        let batch_len = batch.len();

        let (embeddings, _dur) = self
            .backend
            .clone()
            .embed(batch)
            .await
            .map_err(status_from_backend_err)?;

        let outputs = embeddings_to_proto_outputs(batch_len, embeddings)?;
        Ok(Response::new(BatchEmbedResponse { outputs }))
    }

    async fn health(
        &self,
        _request: Request<proto::HealthRequest>,
    ) -> Result<Response<HealthResponse>, Status> {
        self.backend
            .clone()
            .health()
            .await
            .map_err(status_from_backend_err)?;
        Ok(Response::new(HealthResponse {}))
    }

    async fn info(
        &self,
        _request: Request<proto::InfoRequest>,
    ) -> Result<Response<InfoResponse>, Status> {
        let kind = match &self.backend.model_type {
            ModelType::Classifier => {
                let id2label = self
                    .api_model
                    .id2label
                    .clone()
                    .unwrap_or_default();
                WorkerModelKind {
                    kind: Some(proto::worker_model_kind::Kind::Classifier(ClassifierProto {
                        id2label,
                        is_reranker: self.api_model.is_reranker,
                    })),
                }
            }
            ModelType::Embedding(_) => WorkerModelKind {
                kind: Some(proto::worker_model_kind::Kind::Embedding(EmbeddingProto {
                    pooling: self.api_model.pooling.clone().unwrap_or_default(),
                })),
            },
        };

        Ok(Response::new(InfoResponse {
            model_dtype: self.dtype.to_string(),
            padded_model: self.padded_model,
            max_batch_size_backend: self.backend.max_batch_size.unwrap_or(0) as u32,
            model_kind: Some(kind),
        }))
    }
}

//! HTTP-facing types for OpenAPI (adapted from the router crate).
use serde::Serialize;
#[allow(unused_imports)]
use serde_json::json;
use text_embeddings_core::TextEmbeddingsError;
use utoipa::ToSchema;

#[derive(Clone, Debug, Serialize, ToSchema)]
pub struct EmbeddingModel {
    #[schema(example = "cls")]
    pub pooling: String,
}

#[derive(Clone, Debug, Serialize, ToSchema)]
pub struct ClassifierModel {
    #[schema(example = json!({"0": "LABEL"}))]
    pub id2label: std::collections::HashMap<String, String>,
    #[schema(example = json!({"LABEL": 0}))]
    pub label2id: std::collections::HashMap<String, usize>,
}

#[derive(Clone, Debug, Serialize, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum ModelType {
    Classifier(ClassifierModel),
    Embedding(EmbeddingModel),
    Reranker(ClassifierModel),
}

#[derive(Clone, Debug, Serialize, ToSchema)]
pub struct Info {
    #[schema(example = "thenlper/gte-base")]
    pub model_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(nullable = true)]
    pub model_sha: Option<String>,
    #[schema(example = "float16")]
    pub model_dtype: String,
    pub served_model_name: String,
    pub model_type: ModelType,
    #[schema(example = "128")]
    pub max_concurrent_requests: usize,
    #[schema(example = "512")]
    pub max_input_length: usize,
    #[schema(example = "2048")]
    pub max_batch_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_batch_requests: Option<usize>,
    #[schema(example = "32")]
    pub max_client_batch_size: usize,
    pub auto_truncate: bool,
    #[schema(example = "4")]
    pub tokenization_workers: usize,
    pub version: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub docker_label: Option<&'static str>,
}

#[derive(Serialize, ToSchema)]
pub enum ErrorType {
    Unhealthy,
    Backend,
    Overloaded,
    Validation,
    Tokenizer,
    Empty,
}

#[derive(Serialize, ToSchema)]
pub struct ErrorResponse {
    pub error: String,
    pub error_type: ErrorType,
}

impl From<TextEmbeddingsError> for ErrorResponse {
    fn from(err: TextEmbeddingsError) -> Self {
        use text_embeddings_backend_core::BackendError;
        let error_type = match err {
            TextEmbeddingsError::Tokenizer(_) => ErrorType::Tokenizer,
            TextEmbeddingsError::Validation(_) => ErrorType::Validation,
            TextEmbeddingsError::Empty(_) => ErrorType::Empty,
            TextEmbeddingsError::Overloaded(_) => ErrorType::Overloaded,
            TextEmbeddingsError::Backend(BackendError::Unhealthy) => ErrorType::Unhealthy,
            TextEmbeddingsError::Backend(_) => ErrorType::Backend,
        };
        Self {
            error: err.to_string(),
            error_type,
        }
    }
}

impl From<&ErrorType> for axum::http::StatusCode {
    fn from(value: &ErrorType) -> Self {
        match value {
            ErrorType::Unhealthy => axum::http::StatusCode::SERVICE_UNAVAILABLE,
            ErrorType::Backend => axum::http::StatusCode::FAILED_DEPENDENCY,
            ErrorType::Overloaded => axum::http::StatusCode::TOO_MANY_REQUESTS,
            ErrorType::Tokenizer | ErrorType::Validation => {
                axum::http::StatusCode::UNPROCESSABLE_ENTITY
            }
            ErrorType::Empty => axum::http::StatusCode::BAD_REQUEST,
        }
    }
}

impl From<ErrorResponse> for (axum::http::StatusCode, axum::Json<ErrorResponse>) {
    fn from(err: ErrorResponse) -> Self {
        (
            axum::http::StatusCode::from(&err.error_type),
            axum::Json(err),
        )
    }
}

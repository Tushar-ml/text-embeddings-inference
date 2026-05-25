//! Model download + backend construction (tokenizer not loaded on the worker).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use hf_hub::api::tokio::ApiBuilder;
use hf_hub::{Repo, RepoType};
use serde::Deserialize;
use text_embeddings_backend::{ModelType as BackendModelType, Pool};

#[derive(Clone, Debug)]
pub struct ApiModelInfo {
    pub id2label: Option<HashMap<String, String>>,
    pub is_reranker: bool,
    pub pooling: Option<String>,
}

pub async fn resolve_model_root(
    model_id: &str,
    revision: Option<String>,
    hf_token: Option<String>,
    huggingface_hub_cache: Option<String>,
    pooling_override: Option<Pool>,
) -> Result<(PathBuf, Option<hf_hub::api::tokio::ApiRepo>)> {
    let model_id_path = Path::new(model_id);
    Ok(
        if model_id_path.exists() && model_id_path.is_dir() {
            (model_id_path.to_path_buf(), None)
        } else {
            let mut builder = ApiBuilder::from_env().with_progress(false);

            if let Some(cache_dir) = huggingface_hub_cache {
                builder = builder.with_cache_dir(cache_dir.into());
            }
            if hf_token.is_some() {
                builder = builder.with_token(hf_token);
            }
            if let Ok(origin) = std::env::var("HF_HUB_USER_AGENT_ORIGIN") {
                builder = builder.with_user_agent("origin", origin.as_str());
            }

            let api = builder.build().unwrap();
            let api_repo = api.repo(Repo::with_revision(
                model_id.to_string(),
                RepoType::Model,
                revision.clone().unwrap_or_else(|| "main".to_string()),
            ));

            let download_pool_config = pooling_override.is_none();
            (
                text_embeddings_core::download::download_artifacts(&api_repo, download_pool_config)
                    .await
                    .context("Could not download model artifacts")?,
                Some(api_repo),
            )
        },
    )
}

#[derive(Debug, Deserialize)]
pub struct ModelConfig {
    pub architectures: Vec<String>,
    pub model_type: String,
    #[serde(alias = "n_positions")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub pad_token_id: Option<usize>,
    pub id2label: Option<HashMap<String, String>>,
    pub label2id: Option<HashMap<String, usize>>,
    #[serde(default)]
    pub auto_map: Option<HashMap<String, String>>,
}

#[derive(Debug, Deserialize)]
pub struct PoolConfig {
    pooling_mode_cls_token: bool,
    pooling_mode_mean_tokens: bool,
    #[serde(default)]
    pooling_mode_lasttoken: bool,
}

impl TryFrom<PoolConfig> for Pool {
    type Error = anyhow::Error;

    fn try_from(config: PoolConfig) -> Result<Self> {
        if config.pooling_mode_cls_token {
            return Ok(Pool::Cls);
        }
        if config.pooling_mode_mean_tokens {
            return Ok(Pool::Mean);
        }
        if config.pooling_mode_lasttoken {
            return Ok(Pool::LastToken);
        }
        Err(anyhow!("Pooling config {config:?} is not supported"))
    }
}

pub fn backend_model_type(
    config: &ModelConfig,
    model_root: &Path,
    pooling_override: Option<Pool>,
) -> Result<BackendModelType> {
    for arch in &config.architectures {
        if arch == "NewForTokenClassification"
            && (config.id2label.is_none() || config.label2id.is_none())
        {
            tracing::warn!("Ignoring `NewForTokenClassification` architecture without classification labels.");
            continue;
        }
        if arch.ends_with("CausalLM") && config.id2label.is_some() && config.label2id.is_some() {
            tracing::warn!(
                "`{arch}` with `id2label`/`label2id`: treating model as classifier / reranker."
            );
            return Ok(BackendModelType::Classifier);
        }

        if Some(Pool::Splade) == pooling_override && arch.ends_with("MaskedLM") {
            return Ok(BackendModelType::Embedding(Pool::Splade));
        } else if arch.ends_with("Classification") {
            if pooling_override.is_some() {
                tracing::warn!(
                    "`--pooling` is set but model is a classifier — ignoring pooling override."
                );
            }
            return Ok(BackendModelType::Classifier);
        }
    }

    if Some(Pool::Splade) == pooling_override {
        return Err(anyhow!(
            "Splade pooling is unsupported: model is not a MaskedLM architecture"
        ));
    }

    let pool = match pooling_override {
        Some(pool) => pool,
        None => {
            let config_path = model_root.join("1_Pooling/config.json");
            match std::fs::read_to_string(&config_path) {
                Ok(config) => {
                    let config: PoolConfig =
                        serde_json::from_str(&config).context("Failed to parse `1_Pooling/config.json`")?;
                    Pool::try_from(config)?
                }
                Err(err) => {
                    if !config.model_type.to_lowercase().contains("bert") {
                        return Err(err).context(
                            "`--pooling` not provided and pooling config (`1_Pooling/config.json`) is missing.",
                        );
                    }
                    tracing::warn!("Defaulting pooling to CLS for this BERT-style model.");
                    Pool::Cls
                }
            }
        }
    };

    Ok(BackendModelType::Embedding(pool))
}

#[derive(Debug, Deserialize)]
struct STConfig {
    max_seq_length: usize,
}

pub fn compute_max_input_length(model_root: &Path, config: &ModelConfig) -> Result<usize> {
    let position_offset = if matches!(
        config.model_type.as_str(),
        "xlm-roberta" | "camembert" | "roberta"
    ) {
        config.pad_token_id.unwrap_or(0) + 1
    } else {
        0
    };

    let mut st_max: Option<usize> = None;
    for name in text_embeddings_core::download::ST_CONFIG_NAMES {
        let path = model_root.join(name);
        if let Ok(s) = std::fs::read_to_string(&path) {
            let st: STConfig = serde_json::from_str(&s)
                .with_context(|| format!("Failed to parse `{}`", name))?;
            st_max = Some(st.max_seq_length);
            break;
        }
    }

    let base_input_length =
        st_max.unwrap_or_else(|| config.max_position_embeddings.saturating_sub(position_offset));

    Ok(base_input_length)
}

pub fn api_info_from_backend_type(
    config: &ModelConfig,
    backend_model_type: &BackendModelType,
) -> ApiModelInfo {
    match backend_model_type {
        BackendModelType::Classifier => {
            let id2label = config.id2label.clone();
            let n_classes = id2label.as_ref().map(|m| m.len()).unwrap_or(0);
            ApiModelInfo {
                id2label,
                is_reranker: n_classes <= 1,
                pooling: None,
            }
        }
        BackendModelType::Embedding(p) => ApiModelInfo {
            id2label: None,
            is_reranker: false,
            pooling: Some(p.to_string()),
        },
    }
}


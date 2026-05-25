use anyhow::{anyhow, Context, Result};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use text_embeddings_core::tokenization::Tokenization;
use tokenizers::processors::sequence::Sequence;
use tokenizers::processors::template::TemplateProcessing;
use tokenizers::{PostProcessorWrapper, Tokenizer};

#[derive(Debug, serde::Deserialize)]
pub struct ModelConfig {
    pub architectures: Vec<String>,
    pub model_type: String,
    #[serde(alias = "n_positions")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub pad_token_id: Option<usize>,
    #[serde(default)]
    pub auto_map: Option<HashMap<String, String>>,
}

#[derive(Debug, serde::Deserialize)]
struct STConfig {
    max_seq_length: usize,
}

#[derive(Debug, serde::Deserialize)]
struct NewSTConfig {
    prompts: Option<HashMap<String, String>>,
}

#[allow(clippy::too_many_arguments)]
pub fn build_tokenization(
    model_root: &Path,
    max_batch_tokens: usize,
    auto_truncate: bool,
    tokenization_workers: Option<usize>,
    default_prompt: Option<String>,
    default_prompt_name: Option<String>,
) -> Result<(Tokenization, usize)> {
    let config_path = model_root.join("config.json");
    let config: ModelConfig =
        serde_json::from_str(&fs::read_to_string(config_path)?).context("parse config.json")?;

    let tokenizer_path = model_root.join("tokenizer.json");
    let mut tokenizer = Tokenizer::from_file(tokenizer_path)
        .map_err(|e| anyhow!("tokenizer.json invalid: {}", e))?;
    tokenizer.with_padding(None);

    if config.model_type == "qwen2"
        && config
            .auto_map
            .as_ref()
            .is_some_and(|m| m.get("AutoModel") == Some(&"modeling_qwen.Qwen2Model".to_string()))
    {
        tracing::warn!("Qwen2 remote-code tokenizer: injecting post processor when missing.");
        let template = TemplateProcessing::builder()
            .try_single("$A:0 <|endoftext|>:0")
            .unwrap()
            .try_pair("$A:0 <|endoftext|>:0 $B:1 <|endoftext|>:1")
            .unwrap()
            .special_tokens(vec![("<|endoftext|>", 151643)])
            .build()
            .unwrap();
        match tokenizer.get_post_processor() {
            None => tokenizer.with_post_processor(Some(template)),
            Some(post_processor) => {
                let post_processor = Sequence::new(vec![
                    post_processor.clone(),
                    PostProcessorWrapper::Template(template),
                ]);
                tokenizer.with_post_processor(Some(post_processor))
            }
        };
    }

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
        let p = model_root.join(name);
        if let Ok(s) = fs::read_to_string(p) {
            let st: STConfig = serde_json::from_str(&s).with_context(|| format!("parse {name}"))?;
            st_max = Some(st.max_seq_length);
            break;
        }
    }

    let base_input_length = st_max.unwrap_or_else(|| {
        config
            .max_position_embeddings
            .saturating_sub(position_offset)
    });

    let max_input_length = if base_input_length > max_batch_tokens {
        if !auto_truncate {
            anyhow::bail!(
                "max input length {base_input_length} exceeds --max-batch-tokens {max_batch_tokens} (set --auto-truncate true)"
            );
        }
        tracing::warn!("Truncating max input length to {max_batch_tokens}");
        max_batch_tokens
    } else {
        base_input_length
    };

    let tokenization_workers =
        tokenization_workers.unwrap_or_else(|| (num_cpus::get() - 1).clamp(1, 64));

    let mut new_st: Option<NewSTConfig> = None;
    let st_path = model_root.join("config_sentence_transformers.json");
    if let Ok(s) = fs::read_to_string(&st_path) {
        new_st = Some(serde_json::from_str(&s).context("parse config_sentence_transformers")?);
    }

    let mut prompts = new_st.and_then(|c| c.prompts);
    if config.architectures[0] == "Qwen3ForCausalLM" && prompts.is_none() {
        let prompts_map = prompts.get_or_insert_with(HashMap::new);
        let entries = [
            ("query", "<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: "),
            ("document", "\n<Document>: "),
            ("prefix", "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"),
            ("suffix", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        ];
        for (k, v) in entries {
            prompts_map.insert(k.to_string(), v.to_string());
        }
    }

    let default_prompt = if let Some(name) = default_prompt_name.as_ref() {
        match &prompts {
            None => anyhow::bail!("--default-prompt-name set but no prompts in ST config"),
            Some(p) if !p.contains_key(name) => {
                anyhow::bail!("prompt name {name} missing in ST config")
            }
            Some(p) => p.get(name).cloned(),
        }
    } else {
        default_prompt
    };

    let tokenization = Tokenization::new(
        tokenization_workers,
        tokenizer,
        max_input_length,
        position_offset,
        default_prompt,
        prompts,
    );

    Ok((tokenization, max_input_length))
}

pub async fn resolve_model_root_local_or_hub(
    model_id: &str,
    revision: Option<String>,
    hf_token: Option<String>,
    huggingface_hub_cache: Option<String>,
) -> Result<PathBuf> {
    let p = Path::new(model_id);
    if p.exists() && p.is_dir() {
        return Ok(p.to_path_buf());
    }
    let mut builder = hf_hub::api::tokio::ApiBuilder::from_env().with_progress(false);
    if let Some(c) = huggingface_hub_cache {
        builder = builder.with_cache_dir(c.into());
    }
    if hf_token.is_some() {
        builder = builder.with_token(hf_token);
    }
    let api = builder.build().unwrap();
    let repo = api.repo(hf_hub::Repo::with_revision(
        model_id.to_string(),
        hf_hub::RepoType::Model,
        revision.unwrap_or_else(|| "main".into()),
    ));
    let root = text_embeddings_core::download::download_artifacts(&repo, true)
        .await
        .map_err(|e| anyhow!("download: {e}"))?;
    Ok(root)
}

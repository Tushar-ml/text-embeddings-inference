//! Map worker `Info` gRPC payload into HTTP [`crate::api::ModelType`].
use std::collections::HashMap;

use anyhow::{anyhow, Result};

use crate::api::{ClassifierModel, EmbeddingModel, ModelType};
use crate::pb;

pub fn model_type_from_worker(info: &pb::InfoResponse) -> Result<ModelType> {
    let kind = info
        .model_kind
        .as_ref()
        .ok_or_else(|| anyhow!("worker Info missing model_kind"))?;
    let inner = kind
        .kind
        .as_ref()
        .ok_or_else(|| anyhow!("worker Info kind is empty"))?;
    Ok(match inner {
        pb::worker_model_kind::Kind::Classifier(c) => {
            let id2label = c.id2label.clone();
            let mut label2id = HashMap::new();
            for (idx, label) in &id2label {
                if let Ok(i) = idx.parse::<usize>() {
                    label2id.insert(label.clone(), i);
                }
            }
            let classifier = ClassifierModel { id2label, label2id };
            if c.is_reranker {
                ModelType::Reranker(classifier)
            } else {
                ModelType::Classifier(classifier)
            }
        }
        pb::worker_model_kind::Kind::Embedding(e) => ModelType::Embedding(EmbeddingModel {
            pooling: e.pooling.clone(),
        }),
    })
}

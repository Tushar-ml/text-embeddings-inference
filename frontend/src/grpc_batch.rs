use text_embeddings_backend_core::Batch;

use crate::pb;

pub fn batch_to_proto(b: Batch) -> pb::BatchRequest {
    pb::BatchRequest {
        input_ids: b.input_ids,
        token_type_ids: b.token_type_ids,
        position_ids: b.position_ids,
        cu_seq_lengths: b.cumulative_seq_lengths,
        max_length: b.max_length,
        pooled_indices: b.pooled_indices,
        raw_indices: b.raw_indices,
    }
}

//! Build [`text_embeddings_backend::Batch`] tensors from validated encodings, mirroring
//! [`crate::queue`]'s packing rules for dynamic batch limits.

use std::cmp::max;
use std::collections::VecDeque;

use text_embeddings_backend::Batch;

use crate::tokenization::ValidEncoding;

/// Constraints used when partitioning encodings into one or more backend batches.
#[derive(Clone, Copy, Debug)]
pub struct BatchBudget {
    pub padded_model: bool,
    pub max_batch_tokens: usize,
    pub max_batch_requests: Option<usize>,
}

/// Concatenate validated encodings into batches without exceeding [`BatchBudget`].
///
/// `pooling = true` → sequence index is listed in [`Batch::pooled_indices`]; otherwise in
/// [`Batch::raw_indices`], identical to router queue bookkeeping.
pub fn partition_encodings_into_batches(
    entries: Vec<(ValidEncoding, bool)>,
    budget: BatchBudget,
) -> Vec<Batch> {
    let capacity = budget
        .max_batch_requests
        .unwrap_or(entries.len())
        .max(1);

    let mut deque: VecDeque<(ValidEncoding, bool)> = entries.into();
    let mut out = Vec::new();

    'outer: while !deque.is_empty() {
        let mut input_ids = Vec::with_capacity(budget.max_batch_tokens);
        let mut token_type_ids = Vec::with_capacity(budget.max_batch_tokens);
        let mut position_ids = Vec::with_capacity(budget.max_batch_tokens);

        let mut pooled_indices = Vec::with_capacity(capacity);
        let mut raw_indices = Vec::with_capacity(capacity);
        let mut cu_seq_lengths = Vec::with_capacity(capacity + 1);
        cu_seq_lengths.push(0);

        let mut current_tokens = 0usize;
        let mut max_length = 0u32;
        let mut entry_index = 0u32;
        let mut metadata_len = 0usize;

        loop {
            let Some((peek_entry, _)) = deque.front() else {
                break;
            };
            let entry_tokens = peek_entry.input_ids.len();

            let total_tokens = if budget.padded_model {
                max(max_length, entry_tokens as u32) * (metadata_len + 1) as u32
            } else {
                (current_tokens + entry_tokens) as u32
            } as usize;

            if total_tokens > budget.max_batch_tokens {
                if metadata_len > 0 {
                    break;
                }
                let (single, pool) = deque.pop_front().unwrap();
                out.push(encoding_to_singleton_batch(&single, 0, pool));
                continue 'outer;
            }

            let (entry, pooling) = deque.pop_front().unwrap();

            if pooling {
                pooled_indices.push(entry_index);
            } else {
                raw_indices.push(entry_index);
            }

            max_length = max(max_length, entry_tokens as u32);

            input_ids.extend(entry.input_ids.iter().copied());
            token_type_ids.extend(entry.token_type_ids.iter().copied());
            position_ids.extend(entry.position_ids.iter().copied());

            current_tokens += entry_tokens;
            metadata_len += 1;
            cu_seq_lengths.push(current_tokens as u32);
            entry_index += 1;

            if Some(metadata_len) == budget.max_batch_requests {
                break;
            }
        }

        if metadata_len > 0 {
            out.push(Batch {
                input_ids,
                token_type_ids,
                position_ids,
                cumulative_seq_lengths: cu_seq_lengths,
                max_length,
                pooled_indices,
                raw_indices,
            });
        }
    }

    out
}

fn encoding_to_singleton_batch(encoding: &ValidEncoding, entry_index: u32, pooling: bool) -> Batch {
    let tokens = encoding.input_ids.len();
    let pooled_indices = if pooling { vec![entry_index] } else { vec![] };
    let raw_indices = if pooling { vec![] } else { vec![entry_index] };

    Batch {
        input_ids: encoding.input_ids.clone(),
        token_type_ids: encoding.token_type_ids.clone(),
        position_ids: encoding.position_ids.clone(),
        cumulative_seq_lengths: vec![0, tokens as u32],
        max_length: tokens as u32,
        pooled_indices,
        raw_indices,
    }
}

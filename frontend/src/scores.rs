/// Applies the same post-processing as [`text_embeddings_core::infer::Infer::predict`].
pub fn post_process_logits(mut scores: Vec<f32>, raw_scores: bool) -> Vec<f32> {
    if raw_scores {
        return scores;
    }
    if scores.len() > 1 {
        let max = *scores
            .iter()
            .max_by(|x, y| x.abs().partial_cmp(&y.abs()).unwrap())
            .unwrap();
        let mut den = 0.0f32;
        for v in scores.iter_mut() {
            *v = (*v - max).exp();
            den += *v;
        }
        for v in scores.iter_mut() {
            *v /= den;
        }
    } else if !scores.is_empty() {
        scores[0] = 1.0 / (1.0 + (-scores[0]).exp());
    }
    scores
}

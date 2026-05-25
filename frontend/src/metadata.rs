//! Response timing headers compatible with TEI router.
use std::time::{Duration, Instant};
use tracing::Span;

pub struct ResponseMetadata {
    pub(crate) compute_chars: usize,
    pub(crate) compute_tokens: usize,
    pub(crate) start_time: Instant,
    pub(crate) tokenization_time: Duration,
    pub(crate) queue_time: Duration,
    pub(crate) inference_time: Duration,
    /// When set (e.g. gated by frontend timing flag), surfaced as `x-worker-id`.
    pub(crate) worker_id: Option<String>,
}

impl ResponseMetadata {
    pub fn new(
        compute_chars: usize,
        compute_tokens: usize,
        start_time: Instant,
        tokenization_time: Duration,
        queue_time: Duration,
        inference_time: Duration,
        worker_id: Option<String>,
    ) -> Self {
        Self {
            compute_chars,
            compute_tokens,
            start_time,
            tokenization_time,
            queue_time,
            inference_time,
            worker_id,
        }
    }

    pub fn record_span(&self, span: &Span) {
        span.record("compute_chars", self.compute_chars);
        span.record("compute_tokens", self.compute_tokens);
        span.record("total_time", format!("{:?}", self.start_time.elapsed()));
        span.record("tokenization_time", format!("{:?}", self.tokenization_time));
        span.record("queue_time", format!("{:?}", self.queue_time));
        span.record("inference_time", format!("{:?}", self.inference_time));
        if let Some(ref w) = self.worker_id {
            span.record("worker_id", w.as_str());
        }
    }

    pub fn record_metrics(&self) {
        metrics::histogram!("te_request_duration").record(self.start_time.elapsed().as_secs_f64());
        metrics::histogram!("te_request_tokenization_duration")
            .record(self.tokenization_time.as_secs_f64());
        metrics::histogram!("te_request_queue_duration").record(self.queue_time.as_secs_f64());
        metrics::histogram!("te_request_inference_duration")
            .record(self.inference_time.as_secs_f64());
    }

    /// Structured line for log pipelines; gate with frontend `--request-timing-logs` plus
    /// `RUST_LOG=te_request_timing=info` if you want this without raising global verbosity.
    pub fn log_request_timing(&self, route: &'static str, enabled: bool) {
        if !enabled {
            return;
        }
        tracing::info!(
            target: "te_request_timing",
            message = "request_timing",
            route = route,
            worker_id = %self.worker_id.as_deref().unwrap_or("-"),
            tokenization_ms = self.tokenization_time.as_millis() as u64,
            inference_ms = self.inference_time.as_millis() as u64,
            queue_ms = self.queue_time.as_millis() as u64,
            total_ms = self.start_time.elapsed().as_millis() as u64,
            compute_tokens = self.compute_tokens,
            compute_chars = self.compute_chars,
        );
    }
}

impl From<ResponseMetadata> for ::http::HeaderMap {
    fn from(value: ResponseMetadata) -> Self {
        let mut headers = Self::new();
        headers.insert("x-compute-type", "gpu+optimized".parse().unwrap());
        headers.insert(
            "x-compute-time",
            value
                .start_time
                .elapsed()
                .as_millis()
                .to_string()
                .parse()
                .unwrap(),
        );
        headers.insert(
            "x-compute-characters",
            value.compute_chars.to_string().parse().unwrap(),
        );
        headers.insert(
            "x-compute-tokens",
            value.compute_tokens.to_string().parse().unwrap(),
        );
        headers.insert(
            "x-total-time",
            value
                .start_time
                .elapsed()
                .as_millis()
                .to_string()
                .parse()
                .unwrap(),
        );
        headers.insert(
            "x-tokenization-time",
            value
                .tokenization_time
                .as_millis()
                .to_string()
                .parse()
                .unwrap(),
        );
        headers.insert(
            "x-queue-time",
            value.queue_time.as_millis().to_string().parse().unwrap(),
        );
        headers.insert(
            "x-inference-time",
            value
                .inference_time
                .as_millis()
                .to_string()
                .parse()
                .unwrap(),
        );
        if let Some(wid) = value.worker_id {
            if let Ok(v) = ::http::HeaderValue::try_from(wid.as_str()) {
                headers.insert("x-worker-id", v);
            }
        }
        headers
    }
}

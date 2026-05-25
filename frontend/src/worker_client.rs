use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::ValueEnum;
use text_embeddings_backend_core::Batch;
use tokio::sync::RwLock;
use tonic::transport::{Channel, Endpoint};

use crate::grpc_batch::batch_to_proto;
use crate::pb::worker_service_client::WorkerServiceClient;
use crate::pb::{BatchEmbedResponse, BatchPredictResponse, InfoResponse};

/// How the frontend assigns each gRPC batch to a worker.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum LoadBalancerPolicy {
    #[default]
    #[value(name = "round-robin")]
    RoundRobin,
    #[value(name = "least-load")]
    LeastLoad,
    #[value(name = "least-tokens")]
    LeastTokens,
}

/// Identifies which worker handled a shard.
#[derive(Debug, Clone)]
pub struct WorkerSelection {
    pub index: usize,
    /// gRPC dial URL (e.g. `http://emb-worker-0:50051`), stable across restarts where possible.
    pub endpoint: String,
}

pub(crate) fn batch_token_cost(batch: &Batch) -> u64 {
    batch.cumulative_seq_lengths.last().copied().unwrap_or(0) as u64
}

pub(crate) struct WorkerSlot {
    endpoint: String,
    client: WorkerServiceClient<Channel>,
    in_flight: AtomicUsize,
    in_flight_tokens: AtomicU64,
}

struct InFlightGuard {
    slot: Arc<WorkerSlot>,
    tokens: u64,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.slot.in_flight.fetch_sub(1, Ordering::Relaxed);
        self.slot
            .in_flight_tokens
            .fetch_sub(self.tokens, Ordering::Relaxed);
    }
}

#[derive(Clone)]
pub struct WorkerClientPool {
    slots: Arc<RwLock<Vec<Arc<WorkerSlot>>>>,
    endpoints: Arc<RwLock<Vec<String>>>,
    policy: LoadBalancerPolicy,
    rr: Arc<AtomicUsize>,
}

/// Tie-break among equally loaded workers with the same shared counter as round-robin.
///
/// When every worker has the same load (typical at idle), `min_by_key(..., i)` would always return
/// index `0`; that starves other workers. Dynamo-style **least-loaded** expects the least active
/// connections, with distribution when metrics match (Dynamo also uses randomness / temperature
/// for cost-based routing tangled loads; here we use deterministic RR over tied minima).
pub(crate) fn pick_among_tied_min_copy<T: Ord + Copy>(
    n: usize,
    mut key: impl FnMut(usize) -> T,
    rr: &AtomicUsize,
) -> usize {
    let mut min_k: Option<T> = None;
    let mut ties: Vec<usize> = Vec::new();
    for i in 0..n {
        let k = key(i);
        match min_k {
            None => {
                min_k = Some(k);
                ties.clear();
                ties.push(i);
            }
            Some(m) => match k.cmp(&m) {
                std::cmp::Ordering::Less => {
                    min_k = Some(k);
                    ties.clear();
                    ties.push(i);
                }
                std::cmp::Ordering::Equal => ties.push(i),
                std::cmp::Ordering::Greater => {}
            },
        }
    }
    if ties.is_empty() {
        return 0;
    }
    let j = rr.fetch_add(1, Ordering::Relaxed) % ties.len();
    ties[j]
}

/// Snapshot-based worker pick (pure; used by [`WorkerClientPool`] and unit tests).
pub(crate) fn worker_load_pick(
    policy: LoadBalancerPolicy,
    rr: &AtomicUsize,
    in_flight_req: &[usize],
    in_flight_tok: &[u64],
    batch_cost: u64,
) -> usize {
    let n = in_flight_req.len();
    if n == 0 || in_flight_tok.len() != n {
        return 0;
    }
    match policy {
        LoadBalancerPolicy::RoundRobin => rr.fetch_add(1, Ordering::Relaxed) % n,
        LoadBalancerPolicy::LeastLoad => pick_among_tied_min_copy(n, |i| {
            (
                in_flight_req[i],
                in_flight_tok[i],
            )
        }, rr),
        LoadBalancerPolicy::LeastTokens => pick_among_tied_min_copy(n, |i| {
            let projected = in_flight_tok[i].saturating_add(batch_cost);
            (
                projected,
                in_flight_req[i],
            )
        }, rr),
    }
}

impl WorkerClientPool {
    pub fn new(endpoints: Arc<RwLock<Vec<String>>>, policy: LoadBalancerPolicy) -> Self {
        Self {
            slots: Arc::new(RwLock::new(Vec::new())),
            endpoints,
            policy,
            rr: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub fn policy(&self) -> LoadBalancerPolicy {
        self.policy
    }

    pub async fn rebuild_channels(&self) -> Result<()> {
        let urls = self.endpoints.read().await.clone();
        let mut out = Vec::with_capacity(urls.len());
        for u in urls {
            let ep = Endpoint::from_shared(u.clone()).with_context(|| format!("bad URL {u}"))?;
            let channel = ep.connect().await?;
            out.push(Arc::new(WorkerSlot {
                endpoint: u.clone(),
                client: WorkerServiceClient::new(channel),
                in_flight: AtomicUsize::new(0),
                in_flight_tokens: AtomicU64::new(0),
            }));
        }
        *self.slots.write().await = out;
        Ok(())
    }

    /// Endpoints cached in the pool (mirror of discovery / static list).
    pub async fn current_endpoints_snapshot(&self) -> Vec<String> {
        self.endpoints.read().await.clone()
    }

    fn pick_probe_index(&self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        self.rr.fetch_add(1, Ordering::Relaxed) % n
    }

    pub(crate) fn select_worker_index(
        policy: LoadBalancerPolicy,
        rr: &AtomicUsize,
        slots: &[Arc<WorkerSlot>],
        batch_cost: u64,
    ) -> usize {
        let n = slots.len();
        if n == 0 {
            return 0;
        }
        let reqs: Vec<usize> = slots
            .iter()
            .map(|s| s.in_flight.load(Ordering::Relaxed))
            .collect();
        let toks: Vec<u64> = slots
            .iter()
            .map(|s| s.in_flight_tokens.load(Ordering::Relaxed))
            .collect();
        worker_load_pick(policy, rr, &reqs, &toks, batch_cost)
    }

    async fn reserve_slot(
        &self,
        batch_cost: u64,
    ) -> Result<(WorkerServiceClient<Channel>, InFlightGuard, WorkerSelection)> {
        let slots = self.slots.read().await;
        if slots.is_empty() {
            anyhow::bail!("no worker gRPC clients available");
        }
        let idx = Self::select_worker_index(self.policy, &self.rr, &slots, batch_cost);
        let slot = slots[idx].clone();
        drop(slots);

        slot.in_flight.fetch_add(1, Ordering::Relaxed);
        slot.in_flight_tokens
            .fetch_add(batch_cost, Ordering::Relaxed);

        metrics::counter!("te_worker_requests_total", "worker" => slot.endpoint.clone())
            .increment(1);

        let guard = InFlightGuard {
            slot: slot.clone(),
            tokens: batch_cost,
        };
        let selection = WorkerSelection {
            index: idx,
            endpoint: slot.endpoint.clone(),
        };
        Ok((slot.client.clone(), guard, selection))
    }

    async fn client_for_probe(&self) -> Result<WorkerServiceClient<Channel>> {
        let slots = self.slots.read().await;
        if slots.is_empty() {
            anyhow::bail!("no worker gRPC clients available");
        }
        let i = self.pick_probe_index(slots.len());
        Ok(slots[i].client.clone())
    }

    pub async fn health(&self) -> Result<()> {
        let mut c = self.client_for_probe().await?;
        c.health(tonic::Request::new(crate::pb::HealthRequest {}))
            .await
            .map_err(|e| anyhow::anyhow!(e))?;
        Ok(())
    }

    pub async fn info(&self) -> Result<InfoResponse> {
        let mut c = self.client_for_probe().await?;
        let r = c
            .info(tonic::Request::new(crate::pb::InfoRequest {}))
            .await
            .map_err(|e| anyhow::anyhow!(e))?
            .into_inner();
        Ok(r)
    }

    pub async fn batch_predict(
        &self,
        batch: Batch,
    ) -> Result<(BatchPredictResponse, WorkerSelection)> {
        let cost = batch_token_cost(&batch);
        let (mut client, _guard, selection) = self.reserve_slot(cost).await?;
        let req = batch_to_proto(batch);
        let resp = client
            .batch_predict(tonic::Request::new(req))
            .await
            .map_err(|e| anyhow::anyhow!(e))?
            .into_inner();
        Ok((resp, selection))
    }

    pub async fn batch_embed(&self, batch: Batch) -> Result<(BatchEmbedResponse, WorkerSelection)> {
        let cost = batch_token_cost(&batch);
        let (mut client, _guard, selection) = self.reserve_slot(cost).await?;
        let req = batch_to_proto(batch);
        let resp = client
            .batch_embed(tonic::Request::new(req))
            .await
            .map_err(|e| anyhow::anyhow!(e))?
            .into_inner();
        Ok((resp, selection))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn least_load_picks_min_in_flight() {
        let rr = AtomicUsize::new(0);
        let i = worker_load_pick(
            LoadBalancerPolicy::LeastLoad,
            &rr,
            &[2, 1, 3],
            &[10, 10, 10],
            5,
        );
        assert_eq!(i, 1);
    }

    #[test]
    fn least_tokens_picks_min_projected_tokens() {
        let rr = AtomicUsize::new(0);
        let batch_cost = 10u64;
        let i = worker_load_pick(
            LoadBalancerPolicy::LeastTokens,
            &rr,
            &[0, 0, 0],
            &[100, 50, 80],
            batch_cost,
        );
        assert_eq!(i, 1);
    }

    /// All workers equally idle: previous bug always picked 0; RR over ties must alternate.
    #[test]
    fn least_load_round_robins_when_all_tied() {
        let rr = AtomicUsize::new(0);
        assert_eq!(
            worker_load_pick(
                LoadBalancerPolicy::LeastLoad,
                &rr,
                &[0, 0],
                &[0, 0],
                0,
            ),
            0
        );
        assert_eq!(
            worker_load_pick(
                LoadBalancerPolicy::LeastLoad,
                &rr,
                &[0, 0],
                &[0, 0],
                0,
            ),
            1
        );
        assert_eq!(
            worker_load_pick(
                LoadBalancerPolicy::LeastLoad,
                &rr,
                &[0, 0],
                &[0, 0],
                0,
            ),
            0
        );
    }

    #[test]
    fn least_tokens_round_robins_when_all_tied() {
        let rr = AtomicUsize::new(0);
        let c = 5u64;
        assert_eq!(
            worker_load_pick(LoadBalancerPolicy::LeastTokens, &rr, &[0, 0], &[0, 0], c),
            0
        );
        assert_eq!(
            worker_load_pick(LoadBalancerPolicy::LeastTokens, &rr, &[0, 0], &[0, 0], c),
            1
        );
    }
}

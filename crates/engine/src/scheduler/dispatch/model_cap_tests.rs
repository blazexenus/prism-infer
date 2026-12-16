use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use prism_hal::HalDevice;
use prism_protocol::AccelBackend;
use tokio::sync::{mpsc, oneshot};

use super::{
    LpmDispatchQueue, LpmDispatchRequest, PrefixLookup, QueuedRequest, RadixPrefixCache,
    RequestPriority,
};
use crate::error::InferError;

fn req(
    priority: RequestPriority,
    salt: &str,
    model: &str,
    tokens: Vec<u32>,
) -> LpmDispatchRequest {
    LpmDispatchRequest {
        priority,
        cache_salt: salt.to_owned(),
        model_id: model.to_owned(),
        prompt_tokens: tokens,
        no_disk_cache: false,
    }
}

struct MockPrefixLookup {
    cached: Mutex<HashMap<String, Vec<u32>>>,
}

impl MockPrefixLookup {
    fn new() -> Self {
        Self {
            cached: Mutex::new(HashMap::new()),
        }
    }

    fn set_prefix(&self, salt: &str, tokens: Vec<u32>) {
        let mut guard = self.cached.lock().unwrap_or_else(PoisonError::into_inner);
        guard.insert(salt.to_owned(), tokens);
    }
}

impl PrefixLookup for MockPrefixLookup {
    fn matched_tokens(&self, _radix: &RadixPrefixCache, request: &QueuedRequest) -> usize {
        let guard = self.cached.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(cached) = guard.get(&request.cache_salt) else {
            return 0;
        };
        cached
            .iter()
            .zip(request.prompt_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count()
    }
}

#[tokio::test]
async fn model_cap_serializes_capped_model_while_unblocking_unlimited_model()
-> Result<(), Box<dyn std::error::Error>> {
    let queue = LpmDispatchQueue::new(8, 2);
    let holder_m1 = queue
        .acquire_with_model_cap(
            req(RequestPriority::Normal, "s0", "gpu-m1", vec![1, 2]),
            None,
            Duration::from_secs(1),
            None,
            Some(1),
        )
        .await?;
    assert_eq!(queue.available_permits(), 7);

    let active_m1 = Arc::new(AtomicUsize::new(0));
    let max_seen_m1 = Arc::new(AtomicUsize::new(0));
    let (done_tx, mut done_rx) = mpsc::unbounded_channel();

    for tag in ["w1", "w2"] {
        let q = queue.clone();
        let active = Arc::clone(&active_m1);
        let max_seen = Arc::clone(&max_seen_m1);
        let tx = done_tx.clone();
        tokio::spawn(async move {
            if let Ok(permit) = q
                .acquire_with_model_cap(
                    req(RequestPriority::Normal, tag, "gpu-m1", vec![1, 2, 3]),
                    None,
                    Duration::from_secs(2),
                    None,
                    Some(1),
                )
                .await
            {
                let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                max_seen.fetch_max(cur, Ordering::SeqCst);
                tokio::task::yield_now().await;
                active.fetch_sub(1, Ordering::SeqCst);
                drop(permit);
                let _ = tx.send(tag);
            }
        });
    }
    tokio::task::yield_now().await;
    // Both waiters for gpu-m1 stay queued inside LpmDispatchQueue even though 7 global slots are free.
    assert_eq!(queue.current_waiting(), 2);
    assert_eq!(queue.available_permits(), 7);

    // Even with waiting queue full (2/2) for gpu-m1, an unlimited model must admit immediately.
    let unlimited_1 = queue
        .acquire_with_model_cap(
            req(RequestPriority::Normal, "s_cpu_1", "cpu-m2", vec![9]),
            None,
            Duration::from_millis(50),
            None,
            None,
        )
        .await?;
    let unlimited_2 = queue
        .acquire_with_model_cap(
            req(RequestPriority::Normal, "s_cpu_2", "cpu-m2", vec![10]),
            None,
            Duration::from_millis(50),
            None,
            None,
        )
        .await?;
    assert_eq!(queue.available_permits(), 5);
    assert_eq!(queue.current_waiting(), 2);

    drop(holder_m1);
    let first = done_rx.recv().await.ok_or("missing first capped waiter")?;
    let second = done_rx.recv().await.ok_or("missing second capped waiter")?;
    assert_ne!(first, second);
    assert_eq!(max_seen_m1.load(Ordering::SeqCst), 1);

    drop(unlimited_1);
    drop(unlimited_2);
    assert_eq!(queue.available_permits(), 8);
    assert_eq!(queue.current_waiting(), 0);
    Ok(())
}

#[tokio::test]
async fn model_cap_waiters_ordered_by_priority_then_prefix_lookup()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let radix = Arc::new(RadixPrefixCache::new(dev, 8, None));
    let queue = LpmDispatchQueue::new(8, 16).with_radix_cache(Arc::clone(&radix));
    let lookup = Arc::new(MockPrefixLookup::new());

    let holder = queue
        .acquire_with_model_cap(
            req(RequestPriority::Normal, "t1", "gpu-b1", vec![10, 20, 30, 40]),
            Some(&radix),
            Duration::from_secs(1),
            Some(Arc::clone(&lookup) as Arc<dyn PrefixLookup>),
            Some(1),
        )
        .await?;

    let (order_tx, mut order_rx) = mpsc::unbounded_channel();

    struct GatedWaiterSpawner {
        queue: LpmDispatchQueue,
        radix: Arc<RadixPrefixCache>,
        lookup: Arc<MockPrefixLookup>,
        order_tx: mpsc::UnboundedSender<(&'static str, oneshot::Sender<()>)>,
    }

    impl GatedWaiterSpawner {
        fn spawn(
            &self,
            label: &'static str,
            priority: RequestPriority,
            salt: &'static str,
            tokens: Vec<u32>,
        ) -> tokio::task::JoinHandle<()> {
            let queue = self.queue.clone();
            let radix = Arc::clone(&self.radix);
            let lookup = Arc::clone(&self.lookup);
            let order_tx = self.order_tx.clone();
            tokio::spawn(async move {
                if let Ok(permit) = queue
                    .acquire_with_model_cap(
                        req(priority, salt, "gpu-b1", tokens),
                        Some(&radix),
                        Duration::from_secs(2),
                        Some(lookup as Arc<dyn PrefixLookup>),
                        Some(1),
                    )
                    .await
                {
                    let (rel_tx, rel_rx) = oneshot::channel();
                    let _ = order_tx.send((label, rel_tx));
                    let _ = rel_rx.await;
                    drop(permit);
                }
            })
        }
    }

    let spawner = GatedWaiterSpawner {
        queue: queue.clone(),
        radix: Arc::clone(&radix),
        lookup: Arc::clone(&lookup),
        order_tx,
    };

    let t_unrelated = spawner.spawn("unrelated", RequestPriority::Normal, "other", vec![99, 98]);
    tokio::task::yield_now().await;

    let t_short = spawner.spawn("short-prefix", RequestPriority::Normal, "t1", vec![10, 20, 999]);
    tokio::task::yield_now().await;

    // Update PrefixLookup snapshot dynamically while holder is still active.
    lookup.set_prefix("t1", vec![10, 20, 30, 40]);

    let t_long = spawner.spawn(
        "long-prefix",
        RequestPriority::Normal,
        "t1",
        vec![10, 20, 30, 40, 50],
    );
    tokio::task::yield_now().await;

    let t_high = spawner.spawn("high", RequestPriority::High, "other2", vec![77]);
    tokio::task::yield_now().await;

    assert_eq!(queue.current_waiting(), 4);
    drop(holder);

    let mut admitted = Vec::new();
    for expected_remaining in (0..4).rev() {
        let (label, rel_tx) = order_rx.recv().await.ok_or("missing waiter admission")?;
        assert_eq!(queue.current_waiting(), expected_remaining);
        assert_eq!(queue.available_permits(), 7);
        admitted.push(label);
        let _ = rel_tx.send(());
    }
    let _ = tokio::join!(t_unrelated, t_short, t_long, t_high);
    assert_eq!(admitted, vec!["high", "long-prefix", "short-prefix", "unrelated"]);
    assert_eq!(queue.available_permits(), 8);
    assert_eq!(queue.current_waiting(), 0);
    Ok(())
}

#[tokio::test]
async fn model_cap_cancel_and_drop_leaks_zero_permits()
-> Result<(), Box<dyn std::error::Error>> {
    let queue = LpmDispatchQueue::new(8, 4);
    let holder = queue
        .acquire_with_model_cap(
            req(RequestPriority::Normal, "s0", "gpu-m1", vec![1]),
            None,
            Duration::from_secs(1),
            None,
            Some(1),
        )
        .await?;

    // Timeout cleans up waiter ticket without leaking global or model permits.
    let timed_out = queue
        .acquire_with_model_cap(
            req(RequestPriority::Normal, "s_timeout", "gpu-m1", vec![2]),
            None,
            Duration::from_millis(15),
            None,
            Some(1),
        )
        .await;
    assert!(matches!(timed_out, Err(InferError::TooManyRequests(_))));
    assert_eq!(queue.current_waiting(), 0);
    assert_eq!(queue.available_permits(), 7);

    let q_cancel = queue.clone();
    let cancel_handle = tokio::spawn(async move {
        q_cancel
            .acquire_with_model_cap(
                req(RequestPriority::High, "s_cancel", "gpu-m1", vec![3]),
                None,
                Duration::from_secs(5),
                None,
                Some(1),
            )
            .await
    });
    tokio::task::yield_now().await;

    let q_ok = queue.clone();
    let ok_handle = tokio::spawn(async move {
        q_ok.acquire_with_model_cap(
            req(RequestPriority::Normal, "s_ok", "gpu-m1", vec![4]),
            None,
            Duration::from_secs(2),
            None,
            Some(1),
        )
        .await
    });
    tokio::task::yield_now().await;
    assert_eq!(queue.current_waiting(), 2);

    cancel_handle.abort();
    let _ = cancel_handle.await;
    drop(holder);

    let ok_permit = ok_handle.await??;
    assert_eq!(queue.available_permits(), 7);
    assert_eq!(queue.current_waiting(), 0);
    drop(ok_permit);

    assert_eq!(queue.available_permits(), 8);
    assert_eq!(queue.current_waiting(), 0);

    // Model cap slot is clean and immediately re-acquirable.
    let reacquired = queue
        .acquire_with_model_cap(
            req(RequestPriority::Normal, "s_after", "gpu-m1", vec![5]),
            None,
            Duration::from_millis(50),
            None,
            Some(1),
        )
        .await?;
    drop(reacquired);
    assert_eq!(queue.available_permits(), 8);
    Ok(())
}

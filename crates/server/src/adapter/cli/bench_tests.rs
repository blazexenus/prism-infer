use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use super::super::client::PrismHttpClient;
use super::super::format::MonoStyle;
use super::super::{CliContext, CliExitCode};
use super::bench_metrics::parse_prometheus_metrics_sample;
use super::*;

fn test_cli_ctx(host: String, api_key: Option<String>) -> CliContext {
    CliContext {
        host,
        explicit_host: true,
        api_key,
        json: false,
        use_ansi: false,
        timeout_secs: 15,
        hal_plugin_dir: None,
        exe_dir: None,
        env_hal_dir: None,
        env_vram_budget_mb: None,
        env_pinned_ram_budget_mb: None,
        env_allow_degraded_offload: false,
        hf_token: None,
        modelscope_token: None,
    }
}

fn default_bench_args() -> BenchArgs {
    BenchArgs {
        target: None,
        task: BenchTask::Chat,
        mode: BenchMode::Single,
        format: BenchOutputFormat::Table,
        output: None,
        prompt: Some("hello".to_owned()),
        prediction: None,
        prompt_len: 4,
        turns: 1,
        context_lens: None,
        concurrency: 1,
        reuse_prefix: false,
        kv_cache_dtype: KvCacheDtypeArg::Fp16,
        max_tokens: 16,
        rerank_docs: 2,
        mix_cancel_rate: 0.0,
        warmup: 0,
        runs: 2,
        backend: "cpu".to_owned(),
        quantization: "auto".to_owned(),
        max_model_len: None,
    }
}

async fn read_full_http_request(stream: &mut tokio::net::TcpStream) -> Option<String> {
    let mut raw = Vec::with_capacity(4096);
    let mut buf = [0_u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut expected_body: usize = 0;

    loop {
        let n = stream.read(&mut buf).await.ok()?;
        if n == 0 {
            break;
        }
        raw.extend_from_slice(&buf[..n]);
        if header_end.is_none()
            && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
        {
            let end = pos + 4;
            header_end = Some(end);
            let head_str = String::from_utf8_lossy(&raw[..pos]);
            for line in head_str.lines() {
                if let Some((k, v)) = line.split_once(':')
                    && k.trim().eq_ignore_ascii_case("content-length")
                    && let Ok(len) = v.trim().parse::<usize>()
                {
                    expected_body = len;
                }
            }
        }
        if let Some(end) = header_end
            && raw.len() >= end + expected_body
        {
            break;
        }
    }
    Some(String::from_utf8_lossy(&raw).into_owned())
}

#[test]
fn parse_context_lens_validates_positive_csv_values() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(parse_context_lens("512, 2048,8192")?, vec![512, 2048, 8192]);
    assert!(parse_context_lens("").is_err());
    assert!(parse_context_lens("0,16").is_err());
    assert!(parse_context_lens("16,abc").is_err());
    Ok(())
}

#[test]
fn parse_prometheus_metrics_extracts_disk_reads_and_process_gauges() {
    let prom = "\
# HELP prism_nvme_kv_bytes_read_total Total bytes read back from the L3 NVMe KV tier.
# TYPE prism_nvme_kv_bytes_read_total counter
prism_nvme_kv_bytes_read_total 4096
# HELP prism_infer_cold_read_bytes_total Total MoE expert cold-read bytes fetched on cache misses.
# TYPE prism_infer_cold_read_bytes_total counter
prism_infer_cold_read_bytes_total 8192
prism_infer_process_rss_bytes 33554432
prism_infer_process_open_fds 42
";
    let parsed = parse_prometheus_metrics_sample(prom);
    assert_eq!(parsed.physical_disk_read_bytes, Some(12_288));
    assert_eq!(parsed.process_rss_bytes, Some(33_554_432));
    assert_eq!(parsed.process_open_fds, Some(42));

    let empty = parse_prometheus_metrics_sample("# comment only\n");
    assert_eq!(empty.physical_disk_read_bytes, None);
    assert_eq!(empty.process_rss_bytes, None);
    assert_eq!(empty.process_open_fds, None);
}

#[test]
fn summarize_bench_computes_wave_p0_fields_csv_and_excludes_cancelled_from_percentiles()
-> Result<(), Box<dyn std::error::Error>> {
    let samples = vec![
        build_sample(1, 100, 0, 20, 10.0, 105.0, false),
        build_sample(2, 120, 90, 20, 4.0, 80.0, false),
        build_sample(3, 140, 105, 20, 6.0, 90.0, false),
        build_sample(4, 0, 0, 0, 1.0, 2.0, true),
    ];
    let report = summarize_bench(
        BenchSummaryMeta {
            model_id: "qwen3",
            route: "http",
            task: BenchTask::Chat,
            mode: BenchMode::MultiTurn,
            concurrency: 1,
            warmup: 1,
            wall_elapsed_ms: 275.0,
            peak_vram_bytes: Some(1_048_576),
            peak_rss_bytes: Some(2_097_152),
            peak_open_fds: Some(64),
            physical_disk_read_bytes: Some(16_384),
        },
        samples,
    );
    assert_eq!(report.task, BenchTask::Chat);
    assert_eq!(report.mode, BenchMode::MultiTurn);
    assert_eq!(report.runs, 4);
    assert_eq!(report.cancelled_count, 1);
    assert_eq!(report.cached_tokens, 195);
    assert_eq!(report.peak_vram_bytes, Some(1_048_576));
    assert_eq!(report.peak_rss_bytes, Some(2_097_152));
    assert_eq!(report.peak_open_fds, Some(64));
    assert_eq!(report.physical_disk_read_bytes, Some(16_384));
    assert_eq!(report.host_os, std::env::consts::OS);
    assert_eq!(report.host_arch, std::env::consts::ARCH);
    assert_eq!(report.p50_ttft_ms, 6.0);
    assert!(report.avg_prefix_hit_ratio > 0.45 && report.avg_prefix_hit_ratio < 0.55);
    assert!(report.total_throughput_tok_s > 200.0);

    let csv = render_bench_csv(&report);
    assert!(csv.starts_with("model,route,task,mode,run,prompt_tokens,cached_tokens"));
    assert!(csv.lines().next().is_some_and(|hdr| {
        hdr.ends_with(",peak_vram_bytes,peak_rss_bytes,peak_open_fds,physical_disk_read_bytes,host_os,host_arch")
    }));
    assert_eq!(csv.lines().count(), 5);
    assert!(csv.contains("qwen3,http,chat,multi-turn,4,0,0,0,"));
    assert!(csv.contains(&format!(
        ",true,1048576,2097152,64,16384,{},{}\n",
        std::env::consts::OS,
        std::env::consts::ARCH
    )));

    let table = format_bench_table(MonoStyle::new(false), &report);
    assert!(table.contains("peak_open_fds=64"));
    assert!(table.contains("physical_disk_read="));
    assert!(table.contains(&format!("host={}/{}", std::env::consts::OS, std::env::consts::ARCH)));

    let json_val = serde_json::to_value(&report)?;
    assert_eq!(json_val["peak_vram_bytes"], 1_048_576);
    assert_eq!(json_val["peak_rss_bytes"], 2_097_152);
    assert_eq!(json_val["peak_open_fds"], 64);
    assert_eq!(json_val["physical_disk_read_bytes"], 16_384);
    assert_eq!(json_val["host_os"], std::env::consts::OS);
    assert_eq!(json_val["host_arch"], std::env::consts::ARCH);
    assert_eq!(json_val["cached_tokens"], 195);
    assert_eq!(json_val["cancelled_count"], 1);
    Ok(())
}

#[tokio::test]
async fn bench_http_retrieval_and_mix_cancel_rate_work_end_to_end()
-> Result<(), Box<dyn std::error::Error>> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let base_url = format!("http://{addr}");

    let server = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let Some(req) = read_full_http_request(&mut stream).await else {
                    return;
                };
                let path = req
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("/");
                if path == "/healthz/devices" {
                    let body = r#"{"status":"healthy","version":"0.1.0","engine_version":"0.1.0","format_version":3,"backend":"cpu","dispatchable":true,"healthy_device_count":1,"quarantined_device_count":0,"devices":[{"device_id":0,"status":"healthy","dispatchable":true,"routing_weight":1,"temp_celsius":40.0,"ecc_uncorrected_errors":0,"vram_used_bytes":4096,"vram_total_bytes":8192,"throttled":false,"driver_healthy":true,"quarantine_reason":null,"detail":null}],"shm_supervisor":{"overall_state":"healthy","heartbeat_timeout_ms":5000,"recovery_deadline_ms":10000,"total_workers":1,"healthy_workers":1,"recovering_workers":0,"faulted_workers":0,"reclaimed_orphan_handles":0,"recovery_success_total":0,"recovery_failures_total":0,"active_request_leases":0,"workers":[]},"concurrency":{"max_concurrency":4,"available_permits":4,"active_requests":0,"open_http_streams":0,"queued_requests":0,"max_waiting_requests":8,"total_requests":1,"completed_requests":1,"aborted_requests":0,"active_decode_seqs":0,"lpm_dispatched_total":0,"lpm_prefix_clustered_total":0,"admission_paused":false,"preemption_events":0},"process_rss_bytes":7777777,"process_open_fds":51}"#;
                    let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                    let _ = stream.write_all(resp.as_bytes()).await;
                } else if path == "/metrics" {
                    let body = "prism_nvme_kv_bytes_read_total 100\nprism_infer_cold_read_bytes_total 200\n";
                    let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                    let _ = stream.write_all(resp.as_bytes()).await;
                } else if path == "/v1/embeddings" {
                    let body = r#"{"object":"list","model":"emb","data":[{"object":"embedding","index":0,"embedding":[0.1,0.2]}],"usage":{"prompt_tokens":5,"total_tokens":5}}"#;
                    let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                    let _ = stream.write_all(resp.as_bytes()).await;
                } else if path == "/v1/rerank" {
                    let body = r#"{"model":"rerank","results":[{"index":0,"relevance_score":0.9}],"usage":{"prompt_tokens":12,"total_tokens":12}}"#;
                    let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                    let _ = stream.write_all(resp.as_bytes()).await;
                } else if path == "/v1/chat/completions" {
                    let sse = concat!(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{\"content\":\" there\"}}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":2,\"prompt_tokens_details\":{\"cached_tokens\":3}}}\n\n",
                        "data: [DONE]\n\n"
                    );
                    let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}", sse.len());
                    let _ = stream.write_all(resp.as_bytes()).await;
                }
            });
        }
    });

    let cancel = Arc::new(AtomicBool::new(false));
    let cli_http = PrismHttpClient::new(base_url.clone(), None, 10)?;
    let emb_report = run_http_retrieval(
        cli_http.clone(),
        "emb",
        &BenchExecConfig {
            task: BenchTask::Embedding,
            mode: BenchMode::Single,
            base_prompt: None,
            prompt_text: "hello".to_owned(),
            prompt_len: 4,
            warmup: 0,
            runs: 3,
            turns: 1,
            context_lens: vec![8],
            concurrency: 1,
            max_tokens: 16,
            rerank_docs: 2,
            reuse_prefix: false,
            mix_cancel_rate: 0.0,
            prediction: None,
            session_id: "t1".to_owned(),
        },
        &cancel,
    )
    .await?;
    assert_eq!(emb_report.task, BenchTask::Embedding);
    assert_eq!(emb_report.runs, 3);
    assert!(emb_report.qps > 0.0);
    assert_eq!(emb_report.peak_vram_bytes, Some(4096));
    assert_eq!(emb_report.peak_rss_bytes, Some(7_777_777));
    assert_eq!(emb_report.peak_open_fds, Some(51));
    assert_eq!(emb_report.physical_disk_read_bytes, Some(0));

    let rerank_report = run_http_retrieval(
        cli_http,
        "rerank",
        &BenchExecConfig {
            task: BenchTask::Rerank,
            mode: BenchMode::Single,
            base_prompt: None,
            prompt_text: "query".to_owned(),
            prompt_len: 4,
            warmup: 0,
            runs: 2,
            turns: 1,
            context_lens: vec![8],
            concurrency: 1,
            max_tokens: 16,
            rerank_docs: 2,
            reuse_prefix: false,
            mix_cancel_rate: 0.0,
            prediction: None,
            session_id: "t2".to_owned(),
        },
        &cancel,
    )
    .await?;
    assert_eq!(rerank_report.task, BenchTask::Rerank);
    assert_eq!(rerank_report.runs, 2);

    let bench_http = BenchHttpClient::new(base_url, None, 10)?;
    let chat_report = run_http_modes(
        bench_http,
        "chat",
        &BenchExecConfig {
            task: BenchTask::Chat,
            mode: BenchMode::Single,
            base_prompt: None,
            prompt_text: "hello".to_owned(),
            prompt_len: 4,
            warmup: 0,
            runs: 4,
            turns: 1,
            context_lens: vec![8],
            concurrency: 1,
            max_tokens: 16,
            rerank_docs: 2,
            reuse_prefix: true,
            mix_cancel_rate: 0.5,
            prediction: None,
            session_id: "t3".to_owned(),
        },
        &cancel,
    )
    .await?;
    assert_eq!(chat_report.runs, 4);
    assert_eq!(chat_report.cancelled_count, 2);
    assert_eq!(chat_report.cached_tokens, 6);
    assert_eq!(chat_report.peak_vram_bytes, Some(4096));
    assert_eq!(chat_report.peak_rss_bytes, Some(7_777_777));
    assert_eq!(chat_report.peak_open_fds, Some(51));

    server.abort();
    Ok(())
}

#[tokio::test]
async fn bench_http_messages_prediction_server_metrics_and_output_file_work_end_to_end()
-> Result<(), Box<dyn std::error::Error>> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let base_url = format!("http://{addr}");

    let captured_messages_reqs = Arc::new(Mutex::new(Vec::<String>::new()));
    let captured_chat_bodies = Arc::new(Mutex::new(Vec::<serde_json::Value>::new()));
    let health_polls = Arc::new(AtomicUsize::new(0));
    let nvme_counter = Arc::new(AtomicU64::new(1_000));
    let cold_counter = Arc::new(AtomicU64::new(500));

    let msg_reqs_srv = Arc::clone(&captured_messages_reqs);
    let chat_bodies_srv = Arc::clone(&captured_chat_bodies);
    let health_polls_srv = Arc::clone(&health_polls);
    let nvme_srv = Arc::clone(&nvme_counter);
    let cold_srv = Arc::clone(&cold_counter);

    let server = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let msg_reqs = Arc::clone(&msg_reqs_srv);
            let chat_bodies = Arc::clone(&chat_bodies_srv);
            let polls = Arc::clone(&health_polls_srv);
            let nvme = Arc::clone(&nvme_srv);
            let cold = Arc::clone(&cold_srv);
            tokio::spawn(async move {
                let Some(req) = read_full_http_request(&mut stream).await else {
                    return;
                };
                let path = req
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("/");
                let body_part = req.split_once("\r\n\r\n").map_or("", |(_, b)| b);

                if path == "/healthz/devices" {
                    let poll_idx = polls.fetch_add(1, Ordering::Relaxed);
                    let (rss, fds, vram) = if poll_idx == 1 {
                        (987_654_321_u64, 188_u64, 16_384_u64)
                    } else {
                        (500_000_000_u64, 120_u64, 8_192_u64)
                    };
                    let body = format!(
                        r#"{{"status":"healthy","version":"0.1.0","engine_version":"0.1.0","format_version":3,"backend":"cpu","dispatchable":true,"healthy_device_count":1,"quarantined_device_count":0,"devices":[{{"device_id":0,"status":"healthy","dispatchable":true,"routing_weight":1,"temp_celsius":40.0,"ecc_uncorrected_errors":0,"vram_used_bytes":{vram},"vram_total_bytes":65536,"throttled":false,"driver_healthy":true,"quarantine_reason":null,"detail":null}}],"shm_supervisor":{{"overall_state":"healthy","heartbeat_timeout_ms":5000,"recovery_deadline_ms":10000,"total_workers":1,"healthy_workers":1,"recovering_workers":0,"faulted_workers":0,"reclaimed_orphan_handles":0,"recovery_success_total":0,"recovery_failures_total":0,"active_request_leases":0,"workers":[]}},"concurrency":{{"max_concurrency":4,"available_permits":4,"active_requests":0,"open_http_streams":0,"queued_requests":0,"max_waiting_requests":8,"total_requests":1,"completed_requests":1,"aborted_requests":0,"active_decode_seqs":0,"lpm_dispatched_total":0,"lpm_prefix_clustered_total":0,"admission_paused":false,"preemption_events":0}},"process_rss_bytes":{rss},"process_open_fds":{fds}}}"#
                    );
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                } else if path == "/metrics" {
                    let nv = nvme.load(Ordering::Relaxed);
                    let cd = cold.load(Ordering::Relaxed);
                    let body = format!(
                        "# TYPE prism_nvme_kv_bytes_read_total counter\n\
                         prism_nvme_kv_bytes_read_total {nv}\n\
                         # TYPE prism_infer_cold_read_bytes_total counter\n\
                         prism_infer_cold_read_bytes_total {cd}\n"
                    );
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                } else if path == "/v1/messages" {
                    if let Ok(mut guard) = msg_reqs.lock() {
                        guard.push(req.clone());
                    }
                    nvme.fetch_add(1_024, Ordering::Relaxed);
                    cold.fetch_add(512, Ordering::Relaxed);
                    let sse = concat!(
                        "event: message_start\n",
                        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-local\",\"content\":[],\"usage\":{\"input_tokens\":10,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":0,\"output_tokens\":0}}}\n\n",
                        "event: content_block_start\n",
                        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
                        "event: content_block_delta\n",
                        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n",
                        "event: content_block_delta\n",
                        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\" world\"}}\n\n",
                        "event: content_block_stop\n",
                        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
                        "event: message_delta\n",
                        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"input_tokens\":2,\"cache_creation_input_tokens\":1,\"cache_read_input_tokens\":7,\"output_tokens\":5}}\n\n",
                        "event: message_stop\n",
                        "data: {\"type\":\"message_stop\"}\n\n"
                    );
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                        sse.len()
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                } else if path == "/v1/chat/completions" {
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(body_part)
                        && let Ok(mut guard) = chat_bodies.lock()
                    {
                        guard.push(val);
                    }
                    // Wait deterministically until the 250ms background sampler records poll_idx == 1 peak.
                    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
                    let mut ticker = tokio::time::interval(Duration::from_millis(20));
                    while polls.load(Ordering::Acquire) < 2
                        && tokio::time::Instant::now() < deadline
                    {
                        ticker.tick().await;
                    }
                    nvme.fetch_add(3_096, Ordering::Relaxed);
                    cold.fetch_add(1_548, Ordering::Relaxed);
                    let sse = concat!(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"fn main() {}\"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{\"content\":\"\"}}],\"usage\":{\"prompt_tokens\":6,\"completion_tokens\":4,\"prompt_tokens_details\":{\"cached_tokens\":2}}}\n\n",
                        "data: [DONE]\n\n"
                    );
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                        sse.len()
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                }
            });
        }
    });

    // 1. Anthropic `/v1/messages` with `--mix-cancel-rate 0.5`
    let cancel = Arc::new(AtomicBool::new(false));
    let bench_http = BenchHttpClient::new(base_url.clone(), Some("sk-ant-test".to_owned()), 10)?;
    let msg_report = run_http_modes(
        bench_http,
        "claude-local",
        &BenchExecConfig {
            task: BenchTask::Messages,
            mode: BenchMode::Single,
            base_prompt: None,
            prompt_text: "hello".to_owned(),
            prompt_len: 4,
            warmup: 0,
            runs: 4,
            turns: 1,
            context_lens: vec![8],
            concurrency: 1,
            max_tokens: 32,
            rerank_docs: 2,
            reuse_prefix: true,
            mix_cancel_rate: 0.5,
            prediction: None,
            session_id: "msg-t1".to_owned(),
        },
        &cancel,
    )
    .await?;
    assert_eq!(msg_report.task, BenchTask::Messages);
    assert_eq!(msg_report.runs, 4);
    assert_eq!(msg_report.cancelled_count, 2);
    // 2 completed runs * 7 cache_read_input_tokens = 14
    assert_eq!(msg_report.cached_tokens, 14);
    let completed_samples: Vec<&BenchRunSample> =
        msg_report.samples.iter().filter(|s| !s.cancelled).collect();
    assert_eq!(completed_samples.len(), 2);
    for s in completed_samples {
        assert_eq!(s.prompt_tokens, 10);
        assert_eq!(s.cached_tokens, 7);
        assert_eq!(s.completion_tokens, 5);
    }
    assert_eq!(msg_report.physical_disk_read_bytes, Some(4 * (1_024 + 512)));
    {
        let reqs = captured_messages_reqs
            .lock()
            .map_err(|_| "lock poisoned")?;
        assert_eq!(reqs.len(), 4);
        let first_lower = reqs[0].to_ascii_lowercase();
        assert!(first_lower.contains("anthropic-version: 2023-06-01"));
        assert!(first_lower.contains("x-api-key: sk-ant-test"));
        assert!(first_lower.contains("authorization: bearer sk-ant-test"));
        let (_, json_body) = reqs[0].split_once("\r\n\r\n").ok_or("missing body")?;
        let parsed: serde_json::Value = serde_json::from_str(json_body)?;
        assert_eq!(parsed["model"], "claude-local");
        assert_eq!(parsed["stream"], true);
        assert_eq!(parsed["max_tokens"], 32);
        assert_eq!(parsed["messages"][0]["role"], "user");
    }

    // 2. End-to-end `execute_bench` with `--prediction`, 250ms background peak capture,
    //    server RSS/FD, disk-read delta, and `--output <tmpfile>`
    health_polls.store(0, Ordering::Relaxed);
    nvme_counter.store(1_000, Ordering::Relaxed);
    cold_counter.store(500, Ordering::Relaxed);

    let tmp = tempfile::tempdir()?;
    let out_file = tmp.path().join("nested").join("bench_report.json");
    let ctx = test_cli_ctx(base_url, Some("sk-test".to_owned()));
    let mut args = default_bench_args();
    args.target = Some("qwen3-local".to_owned());
    args.task = BenchTask::Chat;
    args.mode = BenchMode::Single;
    args.format = BenchOutputFormat::Json;
    args.runs = 1;
    args.prediction = Some("fn main() {}".to_owned());
    args.output = Some(out_file.clone());

    execute_bench(&ctx, args).await?;

    let saved = std::fs::read_to_string(&out_file)?;
    let report_json: serde_json::Value = serde_json::from_str(&saved)?;
    assert_eq!(report_json["model"], "qwen3-local");
    assert_eq!(report_json["route"], "http");
    assert_eq!(report_json["peak_vram_bytes"], 16_384);
    assert_eq!(report_json["peak_rss_bytes"], 987_654_321);
    assert_eq!(report_json["peak_open_fds"], 188);
    assert_eq!(report_json["physical_disk_read_bytes"], 3_096 + 1_548);
    assert_eq!(report_json["host_os"], std::env::consts::OS);
    assert_eq!(report_json["host_arch"], std::env::consts::ARCH);

    {
        let bodies = captured_chat_bodies.lock().map_err(|_| "lock poisoned")?;
        assert_eq!(bodies.len(), 1);
        assert_eq!(bodies[0]["prediction"]["type"], "content");
        assert_eq!(bodies[0]["prediction"]["content"], "fn main() {}");
    }

    server.abort();
    Ok(())
}

#[tokio::test]
async fn bench_missing_target_errors_unless_decode_floor_and_decode_floor_writes_valid_json()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = test_cli_ctx("http://127.0.0.1:18100".to_owned(), None);

    // 1. Omitting target on non-decode-floor mode returns clear usage error.
    let err = match execute_bench(&ctx, default_bench_args()).await {
        Ok(()) => return Err("expected usage error when target is missing".into()),
        Err(err) => err,
    };
    assert_eq!(err.code, CliExitCode::UsageError);
    assert!(
        err.message
            .contains("TARGET is required unless --mode decode-floor is set"),
        "unexpected error message: {}",
        err.message
    );

    // 2. `--mode decode-floor --backend cpu --format json --output <tmpfile>` writes valid JSON ledger.
    let tmp = tempfile::tempdir()?;
    let out_file = tmp.path().join("floor").join("decode_floor.json");
    let mut args = default_bench_args();
    args.target = None;
    args.mode = BenchMode::DecodeFloor;
    args.backend = "cpu".to_owned();
    args.format = BenchOutputFormat::Json;
    args.output = Some(out_file.clone());

    execute_bench(&ctx, args).await?;

    let raw = std::fs::read_to_string(&out_file)?;
    let val: serde_json::Value = serde_json::from_str(&raw)?;
    assert_eq!(val["backend"], "cpu");
    assert!(
        val["device_name"]
            .as_str()
            .is_some_and(|s| !s.is_empty())
    );
    assert!(
        val["hardware_floor_gbps"]
            .as_f64()
            .is_some_and(|v| v.is_finite() && v > 0.0)
    );
    assert!(
        val["host_floor_gbps"]
            .as_f64()
            .is_some_and(|v| v.is_finite() && v > 0.0)
    );
    assert_eq!(val["floor_gate_pct"], prism_hal::DECODE_FLOOR_GATE_PCT);
    assert_eq!(val["host_os"], std::env::consts::OS);
    assert_eq!(val["host_arch"], std::env::consts::ARCH);
    let entries = val["entries"]
        .as_array()
        .ok_or("missing entries array in decode-floor JSON")?;
    assert!(!entries.is_empty(), "decode-floor entries must not be empty");
    let first = &entries[0];
    assert!(first["op"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(first["quant"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(first["measured_gbps"].as_f64().is_some());
    assert!(first["floor_gbps"].as_f64().is_some());
    assert!(first["efficiency_pct"].as_f64().is_some());
    assert!(first["below_floor_gate"].is_boolean());

    let passing = val["passing_count"].as_u64().ok_or("missing passing_count")?;
    let below = val["below_gate_count"]
        .as_u64()
        .ok_or("missing below_gate_count")?;
    assert_eq!(passing + below, entries.len() as u64);

    // 3. Also verify CSV and table output for decode-floor DTO.
    let csv_file = tmp.path().join("floor").join("decode_floor.csv");
    let mut csv_args = default_bench_args();
    csv_args.target = None;
    csv_args.mode = BenchMode::DecodeFloor;
    csv_args.backend = "cpu".to_owned();
    csv_args.format = BenchOutputFormat::Csv;
    csv_args.output = Some(csv_file.clone());
    execute_bench(&ctx, csv_args).await?;
    let csv_raw = std::fs::read_to_string(&csv_file)?;
    assert!(csv_raw.starts_with("backend,device_name,host_os,host_arch,hardware_floor_gbps"));
    assert_eq!(csv_raw.lines().count(), entries.len() + 1);

    Ok(())
}

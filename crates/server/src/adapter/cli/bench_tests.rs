use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use super::super::client::PrismHttpClient;
use super::*;

#[test]
fn parse_context_lens_validates_positive_csv_values() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(parse_context_lens("512, 2048,8192")?, vec![512, 2048, 8192]);
    assert!(parse_context_lens("").is_err());
    assert!(parse_context_lens("0,16").is_err());
    assert!(parse_context_lens("16,abc").is_err());
    Ok(())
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
    assert_eq!(report.p50_ttft_ms, 6.0);
    assert!(report.avg_prefix_hit_ratio > 0.45 && report.avg_prefix_hit_ratio < 0.55);
    assert!(report.total_throughput_tok_s > 200.0);

    let csv = render_bench_csv(&report);
    assert!(csv.starts_with("model,route,task,mode,run,prompt_tokens,cached_tokens"));
    assert_eq!(csv.lines().count(), 5);
    assert!(csv.contains("qwen3,http,chat,multi-turn,4,0,0,0,"));
    assert!(csv.ends_with(",true\n"));

    let json_val = serde_json::to_value(&report)?;
    assert_eq!(json_val["peak_vram_bytes"], 1_048_576);
    assert_eq!(json_val["peak_rss_bytes"], 2_097_152);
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
                let mut buf = [0_u8; 4096];
                let Ok(n) = stream.read(&mut buf).await else {
                    return;
                };
                let req = String::from_utf8_lossy(&buf[..n]);
                let path = req
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("/");
                if path == "/healthz/devices" {
                    let body = r#"{"status":"healthy","version":"0.1.0-alpha2","engine_version":"0.1.0-alpha2","format_version":3,"backend":"cpu","dispatchable":true,"healthy_device_count":1,"quarantined_device_count":0,"devices":[{"device_id":0,"status":"healthy","dispatchable":true,"routing_weight":1,"temp_celsius":40.0,"ecc_uncorrected_errors":0,"vram_used_bytes":4096,"vram_total_bytes":8192,"throttled":false,"driver_healthy":true,"quarantine_reason":null,"detail":null}],"shm_supervisor":{"overall_state":"healthy","heartbeat_timeout_ms":5000,"recovery_deadline_ms":10000,"total_workers":1,"healthy_workers":1,"recovering_workers":0,"faulted_workers":0,"reclaimed_orphan_handles":0,"recovery_success_total":0,"recovery_failures_total":0,"active_request_leases":0,"workers":[]},"concurrency":{"max_concurrency":4,"available_permits":4,"active_requests":0,"open_http_streams":0,"queued_requests":0,"max_waiting_requests":8,"total_requests":1,"completed_requests":1,"aborted_requests":0,"active_decode_seqs":0,"lpm_dispatched_total":0,"lpm_prefix_clustered_total":0,"admission_paused":false,"preemption_events":0}}"#;
                    let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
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
            session_id: "t1".to_owned(),
        },
        &cancel,
    )
    .await?;
    assert_eq!(emb_report.task, BenchTask::Embedding);
    assert_eq!(emb_report.runs, 3);
    assert!(emb_report.qps > 0.0);
    assert_eq!(emb_report.peak_vram_bytes, Some(4096));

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
            session_id: "t3".to_owned(),
        },
        &cancel,
    )
    .await?;
    assert_eq!(chat_report.runs, 4);
    assert_eq!(chat_report.cancelled_count, 2);
    assert_eq!(chat_report.cached_tokens, 6);
    assert_eq!(chat_report.peak_vram_bytes, Some(4096));

    server.abort();
    Ok(())
}

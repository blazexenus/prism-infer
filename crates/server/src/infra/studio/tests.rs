use std::io::Write;
use std::sync::{Arc, PoisonError};
use std::time::{Duration, Instant};

use prism_hal::HalDevice;
use prism_protocol::{AccelBackend, HardwareConfig, ModelPullSource, QuantizationMode};

use super::*;

#[tokio::test]
async fn cancel_job_handles_running_pull_idempotency_and_not_found()
-> Result<(), Box<dyn std::error::Error>> {
    let device = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(device, HardwareConfig::default()));
    let runner = InMemoryJobRunner::new(pool);

    let missing = runner.cancel_job("job-does-not-exist");
    assert!(matches!(missing, Err(ServerError::NotFound { .. })));

    let tmp = tempfile::tempdir()?;
    let started = runner.start_pull_job(StartPullJobRequest {
        source: ModelPullSource::ModelScope,
        repo: "Qwen/Qwen3-0.6B-Test".to_owned(),
        file: "weights.safetensors".to_owned(),
        out_dir: tmp.path().to_string_lossy().into_owned(),
        sha256: None,
        revision: None,
    })?;
    assert_eq!(started.progress_pct, Some(0));

    let cancelled = runner.cancel_job(&started.id)?;
    assert_eq!(cancelled.status, StudioJobStatus::Cancelled);
    assert!(cancelled.summary.starts_with("cancelled:"));

    let cancelled_again = runner.cancel_job(&started.id)?;
    assert_eq!(cancelled_again.status, StudioJobStatus::Cancelled);
    assert_eq!(cancelled_again.summary, cancelled.summary);

    tokio::task::yield_now().await;
    let fetched = runner.get_job(&started.id).ok_or("missing cancelled job")?;
    assert_eq!(fetched.status, StudioJobStatus::Cancelled);
    Ok(())
}

#[tokio::test]
async fn start_pull_job_tracks_real_byte_progress_to_completion()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let bundle_dir = tmp.path().join("offline_bundle");
    let out_dir = tmp.path().join("pull_out");
    std::fs::create_dir_all(&bundle_dir)?;
    let payload = vec![0x5Au8; 256 * 1024 + 123];
    std::fs::write(bundle_dir.join("weights.bin"), &payload)?;

    let device = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(device, HardwareConfig::default()));
    let runner = InMemoryJobRunner::new(pool);

    let started = runner.start_pull_job(StartPullJobRequest {
        source: ModelPullSource::OfflineBundle,
        repo: bundle_dir.to_string_lossy().into_owned(),
        file: "weights.bin".to_owned(),
        out_dir: out_dir.to_string_lossy().into_owned(),
        sha256: None,
        revision: None,
    })?;

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut finished = None;
    while Instant::now() < deadline {
        if let Some(rec) = runner.get_job(&started.id)
            && matches!(
                rec.status,
                StudioJobStatus::Completed | StudioJobStatus::Failed | StudioJobStatus::Cancelled
            )
        {
            finished = Some(rec);
            break;
        }
        tokio::task::yield_now().await;
    }
    let rec = finished.ok_or("pull job did not finish within timeout")?;
    assert_eq!(rec.status, StudioJobStatus::Completed, "err={:?}", rec.error);
    assert_eq!(rec.progress_pct, Some(100));
    assert_eq!(rec.bytes_processed, Some(payload.len() as u64));
    assert_eq!(rec.total_bytes, Some(payload.len() as u64));
    assert_eq!(std::fs::read(out_dir.join("weights.bin"))?, payload);
    Ok(())
}

#[tokio::test]
async fn start_pack_job_reports_real_progress_and_supports_cooperative_cancel()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("pack_src");
    let out_dir = tmp.path().join("pack_out");
    std::fs::create_dir_all(&model_dir)?;
    std::fs::create_dir_all(&out_dir)?;

    let header = r#"{"model.layers.0.self_attn.q_proj.weight":{"dtype":"F32","shape":[64,128],"data_offsets":[0,32768]},"model.layers.0.self_attn.k_proj.weight":{"dtype":"F32","shape":[64,128],"data_offsets":[32768,65536]},"model.layers.0.self_attn.v_proj.weight":{"dtype":"F32","shape":[64,128],"data_offsets":[65536,98304]},"model.layers.0.self_attn.o_proj.weight":{"dtype":"F32","shape":[64,128],"data_offsets":[98304,131072]}}"#;
    let mut st = std::fs::File::create(model_dir.join("model.safetensors"))?;
    st.write_all(&(header.len() as u64).to_le_bytes())?;
    st.write_all(header.as_bytes())?;
    for i in 0..32_768 {
        st.write_all(&((i as f32) * 0.001).to_le_bytes())?;
    }
    drop(st);

    let device = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let pool = Arc::new(ModelPool::new(device, HardwareConfig::default()));
    let runner = InMemoryJobRunner::new(pool);

    let out_ok = out_dir.join("ok.prism");
    let started = runner.start_pack_job(StartPackJobRequest {
        model_dir: model_dir.to_string_lossy().into_owned(),
        output_path: out_ok.to_string_lossy().into_owned(),
        quantization: QuantizationMode::W8HadamardAuto,
    })?;

    let deadline = Instant::now() + Duration::from_secs(10);
    let mut completed = None;
    while Instant::now() < deadline {
        if let Some(rec) = runner.get_job(&started.id)
            && matches!(
                rec.status,
                StudioJobStatus::Completed | StudioJobStatus::Failed | StudioJobStatus::Cancelled
            )
        {
            completed = Some(rec);
            break;
        }
        tokio::task::yield_now().await;
    }
    let ok_rec = completed.ok_or("pack job did not complete within timeout")?;
    assert_eq!(ok_rec.status, StudioJobStatus::Completed, "err={:?}", ok_rec.error);
    assert_eq!(ok_rec.progress_pct, Some(100));
    assert_eq!(ok_rec.total_bytes, Some(131_072));
    assert_eq!(ok_rec.bytes_processed, Some(131_072));
    assert!(out_ok.is_file());

    let cancel_out_dir = tmp.path().join("cancel_out");
    std::fs::create_dir_all(&cancel_out_dir)?;
    let out_cancel = cancel_out_dir.join("aborted.prism");
    let started_cancel = runner.start_pack_job(StartPackJobRequest {
        model_dir: model_dir.to_string_lossy().into_owned(),
        output_path: out_cancel.to_string_lossy().into_owned(),
        quantization: QuantizationMode::W8HadamardAuto,
    })?;
    let cancelled = runner.cancel_job(&started_cancel.id)?;
    assert_eq!(cancelled.status, StudioJobStatus::Cancelled);

    let cancel_deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < cancel_deadline {
        let still_active = runner
            .controls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains_key(&started_cancel.id);
        if !still_active {
            break;
        }
        tokio::task::yield_now().await;
    }
    let final_rec = runner
        .get_job(&started_cancel.id)
        .ok_or("missing cancelled pack job")?;
    assert_eq!(final_rec.status, StudioJobStatus::Cancelled);
    assert!(!out_cancel.exists(), "cancelled pack must not produce output .prism");
    for entry in std::fs::read_dir(&cancel_out_dir)? {
        let fname = entry?.file_name().to_string_lossy().into_owned();
        assert!(
            !fname.contains(".tmp."),
            "dirty temporary file remained after pack cancel: {fname}"
        );
    }
    Ok(())
}

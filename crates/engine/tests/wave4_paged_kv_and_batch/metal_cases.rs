//! Metal-specific L2/L3 slot swap, async decode parity/cancellation, and multi-tenant checks.

use std::path::Path;
#[cfg(target_os = "macos")]
use std::sync::Arc;
#[cfg(target_os = "macos")]
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(target_os = "macos")]
use prism_engine::error::InferError;
#[cfg(target_os = "macos")]
use prism_engine::runtime::causal_lm::{
    EvictMetalSlotArgs, GenerateChatRequest, MetalAsyncStepInput, MetalAsyncStepOutcome,
    MetalAsyncStepState, MetalSwapTier, RestoreMetalSlotArgs, SamplingParams,
    evict_metal_slot_to_l2_l3, restore_metal_slot_from_l2_l3, run_metal_async_decode_step,
};
#[cfg(target_os = "macos")]
use prism_engine::runtime::tokenizer::{ChatMessageInput, IncrementalUtf8Decoder};
#[cfg(target_os = "macos")]
use prism_engine::scheduler::kv_pool::{GranulePagedKvAllocator, KV_BLOCK_SIZE, PagedKvLayout};
use prism_engine::scheduler::nvme_kv::NvmeKvTierPool;
#[cfg(target_os = "macos")]
use prism_engine::scheduler::radix::RadixPrefixCache;
use prism_hal::HalDevice;
#[cfg(target_os = "macos")]
use prism_hal::metal_graph::MetalSampleParams;
#[cfg(target_os = "macos")]
use prism_protocol::{AccelBackend, EngineSubmitEnvelope, QuantizationMode};

use super::fixtures::TestResult;
#[cfg(target_os = "macos")]
use super::fixtures::{load_model_for_test, write_tiny_qwen3_model};

pub fn verify_metal_slot_l2_l3_roundtrip_and_6_tenant_reload(
    auto_dev: &HalDevice,
    tmp_dir: &Path,
    nvme_dir: &Path,
    nvme: &NvmeKvTierPool,
) -> TestResult {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (auto_dev, tmp_dir, nvme_dir, nvme);
        Ok(())
    }
    #[cfg(target_os = "macos")]
    {
        assert_eq!(
            auto_dev.backend(),
            AccelBackend::Metal,
            "macOS Auto device must initialize Metal backend without silent CPU fallback"
        );
        let model_dir = tmp_dir.join("qwen3-swap");
        std::fs::create_dir_all(&model_dir)?;
        write_tiny_qwen3_model(&model_dir, 128)?;
        let model = load_model_for_test(
            auto_dev,
            &model_dir,
            "swap-metal",
            QuantizationMode::W8HadamardAuto,
            128,
        )?;
        assert_eq!(
            model.active_execution_backend(),
            AccelBackend::Metal,
            "macOS swap-metal model must execute on Metal without silent CPU fallback"
        );
        assert!(
            model.metal_graph().is_some(),
            "macOS swap-metal model must build MetalCausalGraph without silent skip"
        );
        let graph = model
            .metal_graph()
            .ok_or("missing MetalCausalGraph on macOS")?;
    let blk_bytes = graph.kv_block_bytes(KV_BLOCK_SIZE as u32)?;
    let kv_dim = blk_bytes.div_ceil(4).div_ceil(2 * KV_BLOCK_SIZE).max(1);
    let mut m_alloc = GranulePagedKvAllocator::with_total_blocks(
        16,
        PagedKvLayout::new(1, kv_dim, 8),
        auto_dev.clone(),
    )?;
    let prefix = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18];
    graph.select_kv_slot(0)?;
    graph.reset_kv_slot(0, false)?;
    let _ = graph.prefill_tokens(&prefix, 0, None)?;
    let mut expected_logits = vec![0.0f32; model.arch.vocab_size];
    let expected_tok = graph.forward_token(19, prefix.len(), Some(&mut expected_logits))?;

    let meta_l2 = evict_metal_slot_to_l2_l3(EvictMetalSlotArgs {
        graph,
        device: auto_dev,
        slot_idx: 0,
        request_id: 100,
        cache_salt: "metal-l2",
        tokens: &prefix,
        no_disk_cache: false,
        prefer_l3_nvme: false,
        paged_kv: &mut m_alloc,
        nvme: Some(nvme),
    })?;
    assert_eq!(meta_l2.tier, MetalSwapTier::L2PinnedRam);
    restore_metal_slot_from_l2_l3(RestoreMetalSlotArgs {
        graph,
        device: auto_dev,
        target_slot_idx: 1,
        meta: &meta_l2,
        paged_kv: &mut m_alloc,
        nvme: Some(nvme),
    })?;
    graph.select_kv_slot(1)?;
    let mut l2_logits = vec![0.0f32; model.arch.vocab_size];
    assert_eq!(graph.forward_token(19, prefix.len(), Some(&mut l2_logits))?, expected_tok);
    assert_eq!(l2_logits, expected_logits);

    let meta_l3 = evict_metal_slot_to_l2_l3(EvictMetalSlotArgs {
        graph,
        device: auto_dev,
        slot_idx: 1,
        request_id: 101,
        cache_salt: "metal-l3",
        tokens: &prefix,
        no_disk_cache: false,
        prefer_l3_nvme: true,
        paged_kv: &mut m_alloc,
        nvme: Some(nvme),
    })?;
    assert_eq!(meta_l3.tier, MetalSwapTier::L3Nvme);
    restore_metal_slot_from_l2_l3(RestoreMetalSlotArgs {
        graph,
        device: auto_dev,
        target_slot_idx: 0,
        meta: &meta_l3,
        paged_kv: &mut m_alloc,
        nvme: Some(nvme),
    })?;
    graph.select_kv_slot(0)?;
    let mut l3_logits = vec![0.0f32; model.arch.vocab_size];
    assert_eq!(graph.forward_token(19, prefix.len(), Some(&mut l3_logits))?, expected_tok);
    assert_eq!(l3_logits, expected_logits);

    let nvme_before_priv = nvme.bytes_written();
    assert!(evict_metal_slot_to_l2_l3(EvictMetalSlotArgs {
        graph,
        device: auto_dev,
        slot_idx: 0,
        request_id: 102,
        cache_salt: "metal-priv",
        tokens: &prefix,
        no_disk_cache: true,
        prefer_l3_nvme: true,
        paged_kv: &mut m_alloc,
        nvme: Some(nvme),
    })
    .is_err());
    assert_eq!(nvme.bytes_written(), nvme_before_priv);

    let radix = RadixPrefixCache::with_nvme_limit(
        auto_dev.clone(),
        4,
        Some(nvme_dir.to_path_buf()),
        1024 * 1024,
    );
    let cancel = Arc::new(AtomicBool::new(false));
    let params = SamplingParams {
        max_tokens: 3,
        temperature: 0.0,
        ..Default::default()
    };
    let mut turn1_outputs = Vec::new();
    for t in 0..6usize {
        let msgs = vec![ChatMessageInput {
            role: "user".to_owned(),
            content: format!("a b c d {}", (b'e' + t as u8) as char),
        }];
        let env = EngineSubmitEnvelope {
            cache_salt: format!("rot-{t}"),
            no_disk_cache: false,
            ..Default::default()
        };
        let out = model.generate_chat(
            auto_dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs,
                media: &[],
                params: &params,
                envelope: &env,
                cancel: &cancel,
            },
            |_| {},
        )?;
        turn1_outputs.push((msgs, out.text));
    }
    for (t, (mut msgs, reply)) in turn1_outputs.into_iter().enumerate() {
        msgs.push(ChatMessageInput {
            role: "assistant".to_owned(),
            content: reply,
        });
        msgs.push(ChatMessageInput {
            role: "user".to_owned(),
            content: "x y z".to_owned(),
        });
        let env = EngineSubmitEnvelope {
            cache_salt: format!("rot-{t}"),
            no_disk_cache: false,
            ..Default::default()
        };
        let t2 = model.generate_chat(
            auto_dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs,
                media: &[],
                params: &params,
                envelope: &env,
                cancel: &cancel,
            },
            |_| {},
        )?;
        assert!(
            t2.radix_hit_tokens > 0,
            "evicted tenant rot-{t} must transparently reload from L2/L3"
        );
        let cold_env = EngineSubmitEnvelope {
            cache_salt: format!("cold-rot-{t}"),
            no_disk_cache: true,
            ..Default::default()
        };
        let cold = model.generate_chat(
            auto_dev,
            &radix,
            &GenerateChatRequest {
                messages: &msgs,
                media: &[],
                params: &params,
                envelope: &cold_env,
                cancel: &cancel,
            },
            |_| {},
        )?;
        assert_eq!(t2.text, cold.text);
    }
    Ok(())
    }
}

pub fn verify_async_metal_decode_parity_and_cancel() -> TestResult {
    #[cfg(not(target_os = "macos"))]
    {
        Ok(())
    }
    #[cfg(target_os = "macos")]
    {
        let tmp = tempfile::tempdir()?;
        write_tiny_qwen3_model(tmp.path(), 128)?;
        let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let cpu_model = load_model_for_test(
            &cpu_dev,
            tmp.path(),
            "async-cpu",
            QuantizationMode::W8HadamardAuto,
            128,
        )?;
        let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
        assert_eq!(
            auto_dev.backend(),
            AccelBackend::Metal,
            "macOS Auto device must initialize Metal backend without silent CPU fallback"
        );
        let model = load_model_for_test(
            &auto_dev,
            tmp.path(),
            "async-metal",
            QuantizationMode::W8HadamardAuto,
            128,
        )?;
        assert_eq!(
            model.active_execution_backend(),
            AccelBackend::Metal,
            "macOS async-metal model must execute on Metal without silent CPU fallback"
        );
        assert!(
            model.metal_graph().is_some(),
            "macOS async-metal model must build MetalCausalGraph without silent skip"
        );
        let graph = model
            .metal_graph()
            .ok_or("missing MetalCausalGraph on macOS")?;
        assert!(graph.supports_device_sampling());

    let prompt = [29u32, 0, 25, 1, 25, 2, 31];
    for (label, temp) in [("greedy", 0.0f32), ("stochastic", 0.7f32)] {
        graph.select_kv_slot(0)?;
        graph.reset_kv_slot(0, true)?;
        let mut cur_sync = graph.prefill_tokens(&prompt, 0, None)?;
        let mut sync_toks = Vec::new();
        let mut hist_sync = Vec::new();
        for step in 0..6usize {
            hist_sync.push(cur_sync);
            let sp = build_step_params(temp, step, &hist_sync);
            let out = graph.forward_token_sampled(cur_sync, prompt.len() + step, &sp)?;
            sync_toks.push(out.token_id);
            cur_sync = out.token_id;
        }

        graph.reset_kv_slot(0, true)?;
        let mut cur_async = graph.prefill_tokens(&prompt, 0, None)?;
        let mut async_toks = Vec::new();
        let mut hist_async = Vec::new();
        let mut utf8_dec = IncrementalUtf8Decoder::new();
        let mut emitted = String::new();
        let mut streamed = String::new();
        let cancel = AtomicBool::new(false);
        for step in 0..6usize {
            hist_async.push(cur_async);
            let sp = build_step_params(temp, step, &hist_async);
            let outcome = run_metal_async_decode_step(
                MetalAsyncStepInput {
                    graph,
                    token_id: cur_async,
                    pos: prompt.len() + step,
                    sample_params: &sp,
                    tokenizer: &model.tokenizer,
                    cancel: &cancel,
                    stop_abort: None,
                },
                MetalAsyncStepState {
                    utf8_dec: &mut utf8_dec,
                    emitted_text: &mut emitted,
                },
                &mut |d| streamed.push_str(d),
            )?;
            let MetalAsyncStepOutcome::Completed { sampled } = outcome else {
                return Err("unexpected StopAborted".into());
            };
            async_toks.push(sampled.token_id);
            cur_async = sampled.token_id;
        }
        assert_eq!(async_toks, sync_toks, "{label} async vs sync mismatch");
        assert_eq!(streamed, emitted);
    }

    let radix = RadixPrefixCache::new(auto_dev.clone(), 8, None);
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "a b c d e f".to_owned(),
    }];
    let params = SamplingParams {
        max_tokens: 6,
        temperature: 0.0,
        ..Default::default()
    };
    let cancel_false = Arc::new(AtomicBool::new(false));
    let env = EngineSubmitEnvelope {
        cache_salt: "async-e2e".to_owned(),
        no_disk_cache: false,
        ..Default::default()
    };
    let cpu_out = cpu_model.generate_chat(
        &cpu_dev,
        &radix,
        &GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &env,
            cancel: &cancel_false,
        },
        |_| {},
    )?;
    let mut gpu_streamed = String::new();
    let gpu_out = model.generate_chat(
        &auto_dev,
        &radix,
        &GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &env,
            cancel: &cancel_false,
        },
        |d| gpu_streamed.push_str(d),
    )?;
    assert!(!gpu_out.text.is_empty());
    assert_eq!(gpu_streamed, gpu_out.text);
    assert_eq!(gpu_out.text, cpu_out.text);

    let cancel_mid = Arc::new(AtomicBool::new(false));
    let mut chunks = 0usize;
    let cancel_res = model.generate_chat(
        &auto_dev,
        &radix,
        &GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &EngineSubmitEnvelope {
                cache_salt: "cancel-mid".to_owned(),
                no_disk_cache: true,
                ..Default::default()
            },
            cancel: &cancel_mid,
        },
        |_| {
            chunks += 1;
            if chunks == 2 {
                cancel_mid.store(true, Ordering::Relaxed);
            }
        },
    );
    assert!(matches!(cancel_res, Err(InferError::Cancelled)));

    graph.select_kv_slot(0)?;
    graph.reset_kv_slot(0, true)?;
    let _ = graph.prefill_tokens(&prompt, 0, None)?;
    let stop_flag = AtomicBool::new(false);
    let mut dec = IncrementalUtf8Decoder::new();
    let mut txt = String::new();
    let aborted = run_metal_async_decode_step(
        MetalAsyncStepInput {
            graph,
            token_id: 0,
            pos: prompt.len(),
            sample_params: &MetalSampleParams::default(),
            tokenizer: &model.tokenizer,
            cancel: &cancel_false,
            stop_abort: Some(&stop_flag),
        },
        MetalAsyncStepState {
            utf8_dec: &mut dec,
            emitted_text: &mut txt,
        },
        &mut |_| stop_flag.store(true, Ordering::Release),
    )?;
    assert_eq!(aborted, MetalAsyncStepOutcome::StopAborted);

    let fresh = model.generate_chat(
        &auto_dev,
        &radix,
        &GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &EngineSubmitEnvelope {
                cache_salt: "after-cancel".to_owned(),
                no_disk_cache: false,
                ..Default::default()
            },
            cancel: &cancel_false,
        },
        |_| {},
    )?;
    assert_eq!(fresh.text, cpu_out.text);
    Ok(())
    }
}

#[cfg(target_os = "macos")]
fn build_step_params(temp: f32, step: usize, hist: &[u32]) -> MetalSampleParams<'_> {
    if temp <= 1e-5 {
        MetalSampleParams::default()
    } else {
        MetalSampleParams {
            temperature: temp,
            top_p: 0.9,
            min_p: 0.05,
            top_k: 4,
            repetition_penalty: 1.15,
            frequency_penalty: 0.05,
            rng_seed: 0xDEAD_BEEF_u64 + step as u64,
            history_tokens: hist,
            vocab_bitmask: None,
        }
    }
}

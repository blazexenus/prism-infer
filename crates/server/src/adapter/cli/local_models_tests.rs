use super::*;

#[test]
fn scan_local_models_lists_gguf_safetensors_and_prism_with_sizes()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().join("models");
    std::fs::create_dir_all(&root)?;

    std::fs::write(root.join("solo.gguf"), vec![0u8; 1024])?;
    std::fs::write(root.join("packed.prism"), vec![1u8; 2048])?;

    let st_dir = root.join("Qwen3-0.6B");
    std::fs::create_dir_all(&st_dir)?;
    std::fs::write(st_dir.join("config.json"), b"{}")?;
    std::fs::write(st_dir.join("model.safetensors"), vec![2u8; 4096])?;

    let gguf_dir = root.join("Qwen3-GGUF");
    std::fs::create_dir_all(&gguf_dir)?;
    std::fs::write(gguf_dir.join("q4.gguf"), vec![3u8; 512])?;
    std::fs::write(gguf_dir.join("mmproj-f16.gguf"), vec![4u8; 256])?;

    let roots = resolve_local_model_roots(Some(&root), None, tmp.path())?;
    let found = scan_local_models_in_dirs(&roots)?;
    assert_eq!(found.len(), 4);

    let st = found
        .iter()
        .find(|e| e.name == "Qwen3-0.6B")
        .ok_or("missing safetensors dir")?;
    assert_eq!(st.format, LocalModelFormat::Safetensors);
    assert_eq!(st.size_bytes, 4098);

    let gd = found
        .iter()
        .find(|e| e.name == "Qwen3-GGUF")
        .ok_or("missing gguf dir")?;
    assert_eq!(gd.format, LocalModelFormat::Gguf);
    assert_eq!(gd.size_bytes, 768);
    Ok(())
}

#[test]
fn rm_security_blocks_traversal_nested_and_requires_yes_noninteractive()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().join("managed");
    std::fs::create_dir_all(&root)?;
    let outside = tmp.path().join("outside.txt");
    std::fs::write(&outside, b"keep")?;

    let model_dir = root.join("Qwen3-Test");
    std::fs::create_dir_all(&model_dir)?;
    std::fs::write(model_dir.join("config.json"), b"{}")?;
    std::fs::write(model_dir.join("model.safetensors"), b"weights")?;

    // Traversal and nested deletion must be rejected.
    assert!(resolve_direct_child_for_rm(&root, "../outside.txt").is_err());
    assert!(resolve_direct_child_for_rm(&root, "Qwen3-Test/config.json").is_err());
    assert!(
        resolve_direct_child_for_rm(&root, &outside.to_string_lossy()).is_err()
    );
    assert!(outside.exists());

    // Non-interactive rm without --yes must fail cleanly without deleting.
    let ctx = CliContext {
        host: CliContext::default_host(),
        explicit_host: false,
        api_key: None,
        json: true,
        use_ansi: false,
        timeout_secs: 30,
        hal_plugin_dir: None,
        exe_dir: None,
        env_hal_dir: None,
        env_vram_budget_mb: None,
        env_pinned_ram_budget_mb: None,
        env_allow_degraded_offload: false,
        hf_token: None,
        modelscope_token: None,
    };
    assert!(
        execute_rm(
            &ctx,
            RmArgs {
                model: "Qwen3-Test".to_owned(),
                dir: Some(root.clone()),
                yes: false,
            },
        )
        .is_err()
    );
    assert!(model_dir.exists());

    // With --yes, direct child directory is removed cleanly.
    execute_rm(
        &ctx,
        RmArgs {
            model: "Qwen3-Test".to_owned(),
            dir: Some(root),
            yes: true,
        },
    )?;
    assert!(!model_dir.exists());
    assert!(outside.exists());
    Ok(())
}

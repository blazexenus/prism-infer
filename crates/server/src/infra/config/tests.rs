use prism_protocol::{
    AccelBackend, ApiKeyRole, DEFAULT_HAL_PLUGIN_DIR, KvCacheDtype, ModelTaskKind,
    QuantizationMode, RunMode,
};

use super::*;
use crate::app::config::{hal_plugin_filename, resolve_hal_plugin_dir, resolve_serve_plan};
use crate::domain::ServeCliArgs;

#[test]
fn engine_toml_parses_docs_section_6_1_and_single_models_table()
-> Result<(), Box<dyn std::error::Error>> {
    let sample = r#"
[server]
listen = "0.0.0.0:19000"
uds_path = ""
drain_timeout_secs = 15
max_waiting_requests = 256
queue_timeout_ms = 45000

[hardware]
accel_backend = "cuda"
worker_isolation = "subprocess_shm"
vram_utilization_cap = 0.90
radix_l2_pinned_gb = 16
radix_l3_nvme_dir = "/nvme/radix"
radix_l3_max_gb = 128
prism_cache_dir = "/nvme/prism"
prism_max_disk_gb = 512

[[models]]
id = "qwen3-8b"
aliases = ["default-llm", "fast"]
path = "/models/Qwen3-8B"
task = "chat"
quantization = "auto"
kv_cache_dtype = "fp8"
residency = "always"
max_context_len = 32768
sla_min_kv_tokens = 32768

[models.defaults]
temperature = 0.7
top_p = 0.9
top_k = 40
repetition_penalty = 1.1
max_tokens_limit = 8192
"#;
    let parsed = parse_engine_toml(sample)?;
    assert_eq!(parsed.server.listen, "0.0.0.0:19000");
    assert_eq!(parsed.server.max_waiting_requests, 256);
    assert_eq!(parsed.server.queue_timeout_ms, 45000);
    assert_eq!(parsed.hardware.accel_backend, AccelBackend::Cuda);
    assert_eq!(parsed.hardware.hal_plugin_dir, DEFAULT_HAL_PLUGIN_DIR);
    assert!(parsed.explicit_hal_plugin_dir.is_none());
    assert_eq!(parsed.models.len(), 1);
    assert_eq!(parsed.models[0].id, "qwen3-8b");
    assert_eq!(parsed.models[0].aliases, vec!["default-llm", "fast"]);
    assert_eq!(parsed.models[0].kv_cache_dtype, KvCacheDtype::Fp8);
    assert!((parsed.models[0].defaults.temperature - 0.7).abs() < 1e-6);
    assert_eq!(parsed.models[0].defaults.top_k, 40);
    assert_eq!(parsed.models[0].defaults.max_tokens_limit, 8192);

    // Also accept `[models]` single-table syntax
    let single_tbl = r#"
[models]
id = "embed-small"
path = "/models/embed"
task = "embedding"
"#;
    let parsed_single = parse_engine_toml(single_tbl)?;
    assert_eq!(parsed_single.models.len(), 1);
    assert_eq!(parsed_single.models[0].id, "embed-small");
    assert_eq!(parsed_single.models[0].task, ModelTaskKind::Embedding);

    // Reject unknown top-level keys (`deny_unknown_fields`)
    let bad_toml = r#"
[unknown_section]
foo = 1
"#;
    assert!(parse_engine_toml(bad_toml).is_err());
    Ok(())
}

#[test]
fn cli_overrides_take_precedence_over_engine_toml() -> Result<(), Box<dyn std::error::Error>> {
    let toml_cfg = parse_engine_toml(
        r#"
[server]
listen = "127.0.0.1:18100"
max_waiting_requests = 64
queue_timeout_ms = 12000

[hardware]
accel_backend = "cuda"
hal_plugin_dir = "/opt/toml-hal"
prism_cache_dir = "/opt/toml-cache"
prism_max_disk_gb = 100

[[models]]
id = "qwen3-8b"
path = "/models/from-toml"
task = "chat"
quantization = "w4_hadamard"
max_context_len = 8192
"#,
    )?;
    let cli_hal = PathBuf::from("/opt/cli-hal");
    let cli_cache = PathBuf::from("/opt/cli-cache");
    let cli_model = PathBuf::from("/models/from-cli");
    let plan = resolve_serve_plan(
        ServeCliArgs {
            tcp: Some("127.0.0.1:29000".to_owned()),
            served_model_name: Some("qwen3-8b".to_owned()),
            backend: Some("cpu".to_owned()),
            max_model_len: Some(16384),
            max_concurrency: Some(16),
            model_dir: Some(cli_model),
            prism: None,
            task: Some("rerank".to_owned()),
            quantization: Some("float".to_owned()),
            hal_plugin_dir: Some(cli_hal.clone()),
            prism_cache_dir: Some(cli_cache),
            prism_max_disk_gb: Some(250),
            mode: Some("offline-batch".to_owned()),
            cors_origins: Vec::new(),
        },
        Some(toml_cfg),
        None,
        None,
    )?;
    assert_eq!(plan.run_mode, RunMode::OfflineBatch);
    assert_eq!(plan.server.listen, "127.0.0.1:29000");
    assert_eq!(plan.server.max_waiting_requests, 64);
    assert_eq!(plan.server.queue_timeout_ms, 12000);
    assert_eq!(plan.hardware.accel_backend, AccelBackend::Cpu);
    assert_eq!(plan.hal_plugin_dir.as_deref(), Some(cli_hal.as_path()));
    assert_eq!(plan.hardware.prism_cache_dir, "/opt/cli-cache");
    assert_eq!(plan.hardware.prism_max_disk_gb, 250);
    assert_eq!(plan.max_concurrency, 16);
    assert_eq!(plan.models.len(), 1);
    assert_eq!(plan.models[0].0.path, "/models/from-cli");
    assert_eq!(plan.models[0].0.task, ModelTaskKind::Rerank);
    assert_eq!(plan.models[0].0.quantization, QuantizationMode::Float);
    assert_eq!(plan.models[0].0.max_context_len, 16384);
    Ok(())
}

#[test]
fn hal_plugin_search_order_prefers_cli_config_exe_env_then_default()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let cli_dir = tmp.path().join("cli");
    let cfg_dir = tmp.path().join("cfg");
    let exe_dir = tmp.path().join("exe");
    let env_dir = tmp.path().join("env");
    let sys_dir = tmp.path().join("sys");
    for d in [&cli_dir, &cfg_dir, &exe_dir, &env_dir, &sys_dir] {
        std::fs::create_dir_all(d)?;
    }
    let lib_name = hal_plugin_filename(AccelBackend::Cuda).ok_or("missing cuda plugin name")?;
    std::fs::write(exe_dir.join(lib_name), b"exe")?;
    std::fs::write(env_dir.join(lib_name), b"env")?;
    std::fs::write(sys_dir.join(lib_name), b"sys")?;

    assert_eq!(
        resolve_hal_plugin_dir(
            Some(&cli_dir),
            Some(&cfg_dir),
            Some(&exe_dir),
            Some(&env_dir),
            &sys_dir,
            AccelBackend::Auto,
        ),
        Some(cli_dir)
    );
    assert_eq!(
        resolve_hal_plugin_dir(
            None,
            Some(&cfg_dir),
            Some(&exe_dir),
            Some(&env_dir),
            &sys_dir,
            AccelBackend::Auto,
        ),
        Some(cfg_dir)
    );
    assert_eq!(
        resolve_hal_plugin_dir(
            None,
            None,
            Some(&exe_dir),
            Some(&env_dir),
            &sys_dir,
            AccelBackend::Auto,
        ),
        Some(exe_dir.clone())
    );
    std::fs::remove_file(exe_dir.join(lib_name))?;
    assert_eq!(
        resolve_hal_plugin_dir(
            None,
            None,
            Some(&exe_dir),
            Some(&env_dir),
            &sys_dir,
            AccelBackend::Auto,
        ),
        Some(env_dir.clone())
    );
    std::fs::remove_file(env_dir.join(lib_name))?;
    assert_eq!(
        resolve_hal_plugin_dir(
            None,
            None,
            Some(&exe_dir),
            Some(&env_dir),
            &sys_dir,
            AccelBackend::Auto,
        ),
        Some(sys_dir)
    );
    Ok(())
}

#[test]
fn engine_toml_parses_enterprise_section_and_defaults_safely_when_omitted()
-> Result<(), Box<dyn std::error::Error>> {
    let legacy_cfg = parse_engine_toml(
        r#"
[server]
listen = "127.0.0.1:18100"
"#,
    )?;
    assert!(legacy_cfg.enterprise.audit_headers);
    assert!(!legacy_cfg.enterprise.pii_redaction);
    assert_eq!(legacy_cfg.enterprise.exact_cache_mb, 0);
    assert!(legacy_cfg.enterprise.normalized_batch_dir().is_none());
    assert!(legacy_cfg.enterprise.vegas_ttft_control);
    assert!(!legacy_cfg.enterprise.spillover.enabled);
    assert!(legacy_cfg.enterprise.api_keys.is_empty());

    let full_cfg = parse_engine_toml(
        r#"
[server]
listen = "127.0.0.1:18100"
cors_allowed_origins = ["http://localhost:5173"]

[enterprise]
audit_headers = false
pii_redaction = true
exact_cache_mb = 64
batch_dir = "/var/lib/prism/batches"
vegas_ttft_control = true
studio_allowed_roots = ["/models", "/var/cache/prism-infer"]

[enterprise.spillover]
enabled = true
base_url = "https://fallback.internal/v1"
api_key_env = "PRISM_FALLBACK_KEY"
timeout_ms = 8000

[[enterprise.api_keys]]
key_sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
scope = "team-a"
rpm_limit = 120
tpm_limit = 50000
max_concurrency = 4
daily_token_limit = 5000000

[[enterprise.api_keys]]
key_sha256 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
role = "admin"
scope = "ops-admin"
"#,
    )?;
    assert!(!full_cfg.enterprise.audit_headers);
    assert!(full_cfg.enterprise.pii_redaction);
    assert_eq!(full_cfg.enterprise.exact_cache_mb, 64);
    assert_eq!(
        full_cfg.server.cors_allowed_origins,
        vec!["http://localhost:5173"]
    );
    assert_eq!(
        full_cfg.enterprise.studio_allowed_roots,
        vec!["/models", "/var/cache/prism-infer"]
    );
    assert_eq!(
        full_cfg.enterprise.normalized_batch_dir(),
        Some("/var/lib/prism/batches")
    );
    assert!(full_cfg.enterprise.spillover.enabled);
    assert_eq!(
        full_cfg.enterprise.spillover.base_url,
        "https://fallback.internal/v1"
    );
    assert_eq!(full_cfg.enterprise.spillover.timeout_ms, 8000);
    assert_eq!(full_cfg.enterprise.api_keys.len(), 2);
    assert_eq!(full_cfg.enterprise.api_keys[0].scope, "team-a");
    assert_eq!(full_cfg.enterprise.api_keys[0].role, ApiKeyRole::Inference);
    assert_eq!(full_cfg.enterprise.api_keys[1].role, ApiKeyRole::Admin);
    assert_eq!(full_cfg.enterprise.api_keys[0].rpm_limit, 120);
    assert_eq!(full_cfg.enterprise.api_keys[0].tpm_limit, 50_000);
    assert_eq!(full_cfg.enterprise.api_keys[0].max_concurrency, 4);
    assert_eq!(full_cfg.enterprise.api_keys[0].daily_token_limit, 5_000_000);

    let report = build_sanitized_config_report(&full_cfg);
    assert_eq!(report.api_keys[0].key_sha256_prefix, "aaaaaaaa...");
    assert_eq!(report.api_keys[0].role, ApiKeyRole::Inference);
    assert_eq!(report.api_keys[1].role, ApiKeyRole::Admin);
    assert!(report.spillover_api_key_env_configured);

    let docker_cfg = parse_engine_toml(include_str!("../../../../../config/engine.docker.toml"))?;
    assert_eq!(
        docker_cfg.enterprise.studio_allowed_roots,
        vec!["/models", "/var/cache/prism-infer"]
    );
    let schema = generate_config_json_schema()?;
    assert!(schema.get("properties").is_some());
    Ok(())
}

#[test]
fn uds_path_platform_policy_is_enforced_without_silent_fallback()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg = include_str!("../../../../../config/engine.localhost.toml");
    let with_uds = cfg.replace("[server]", "[server]\nuds_path = 'engine.sock'");
    #[cfg(unix)]
    {
        let parsed = parse_engine_toml(&with_uds)?;
        assert_eq!(parsed.server.uds_path, "engine.sock");
    }
    #[cfg(not(unix))]
    {
        assert!(parse_engine_toml(&with_uds).is_err());
    }
    assert!(parse_engine_toml(cfg).is_ok());
    Ok(())
}

#[test]
fn inject_env_admin_api_keys_hashes_plaintext_and_rejects_malformed_sha256()
-> Result<(), Box<dyn std::error::Error>> {
    let mut enterprise = EnterpriseConfig::default();
    let none_injected = inject_env_admin_api_keys(&mut enterprise, None, Some("   "))?;
    assert!(none_injected.is_empty());
    assert!(enterprise.api_keys.is_empty());

    let err = inject_env_admin_api_keys(&mut enterprise, None, Some("not-valid-hex"))
        .err()
        .ok_or("malformed PRISM_ADMIN_API_KEY_SHA256 must fail closed")?;
    assert!(matches!(err, ServerError::Config(_)));
    assert!(!err.to_string().contains("not-valid-hex"));

    let secret = "docker-admin-secret-token";
    let expected_digest = sha256_hex_lower(secret.as_bytes());
    let prefixes = inject_env_admin_api_keys(
        &mut enterprise,
        Some(&format!("  {secret}  ")),
        Some(&expected_digest.to_ascii_uppercase()),
    )?;
    assert_eq!(prefixes.len(), 1);
    assert_eq!(enterprise.api_keys.len(), 1);
    assert_eq!(enterprise.api_keys[0].role, ApiKeyRole::Admin);
    assert_eq!(enterprise.api_keys[0].key_sha256, expected_digest);
    assert_ne!(enterprise.api_keys[0].key_sha256, secret);
    Ok(())
}

#[test]
fn worker_isolation_advisory_flags_subprocess_shm_explicitly()
-> Result<(), Box<dyn std::error::Error>> {
    let shm_cfg = parse_engine_toml(
        r#"
[hardware]
worker_isolation = "subprocess_shm"
"#,
    )?;
    let advisory =
        worker_isolation_advisory(&shm_cfg).ok_or("expected advisory for subprocess_shm")?;
    assert!(advisory.contains("in-process"));
    assert!(advisory.contains("SHM"));

    let auto_cfg = parse_engine_toml("[hardware]\nworker_isolation = \"auto\"\n")?;
    assert!(worker_isolation_advisory(&auto_cfg).is_none());
    Ok(())
}

#[test]
fn draft_budget_is_validated_before_serving() {
    let sample = include_str!("../../../../../config/engine.example.toml");
    for step in ["auto", "0", "3", "7"] {
        assert!(
            parse_engine_toml(&sample.replace("# mtp_steps = \"auto\"", &format!("mtp_steps = \"{step}\""))).is_ok()
        );
    }
    for invalid in ["8", "-1", "nan"] {
        assert!(
            parse_engine_toml(&sample.replace("# mtp_steps = \"auto\"", &format!("mtp_steps = \"{invalid}\""))).is_err()
        );
    }
}

#[test]
fn engine_example_toml_parses_cleanly_and_served_model_name_overrides_single_toml_model()
-> Result<(), Box<dyn std::error::Error>> {
    let parsed = parse_engine_toml(include_str!("../../../../../config/engine.example.toml"))?;
    assert_eq!(parsed.server.listen, "127.0.0.1:18100");
    assert_eq!(parsed.server.drain_timeout_secs, 20);
    assert_eq!(parsed.server.max_waiting_requests, 128);
    assert_eq!(parsed.server.queue_timeout_ms, 30_000);
    assert_eq!(parsed.hardware.accel_backend, AccelBackend::Auto);
    assert_eq!(parsed.models.len(), 1);
    assert_eq!(parsed.models[0].id, "qwen3.5-4b");
    assert_eq!(parsed.models[0].path, "/path/to/Qwen3.5-4B-Q4_K_M.gguf");
    assert_eq!(parsed.models[0].task, ModelTaskKind::Chat);
    assert_eq!(parsed.models[0].quantization, QuantizationMode::Auto);
    assert_eq!(parsed.models[0].max_context_len, 0);
    assert!(parsed.enterprise.audit_headers);
    assert!(!parsed.enterprise.pii_redaction);
    assert_eq!(parsed.enterprise.exact_cache_mb, 256);
    assert!(parsed.enterprise.vegas_ttft_control);
    assert!(parsed.enterprise.normalized_batch_dir().is_none());

    let plan = resolve_serve_plan(
        ServeCliArgs {
            tcp: None,
            served_model_name: Some("custom-served-name".to_owned()),
            backend: None,
            max_model_len: Some(4096),
            max_concurrency: None,
            model_dir: None,
            prism: None,
            task: None,
            quantization: None,
            hal_plugin_dir: None,
            prism_cache_dir: None,
            prism_max_disk_gb: None,
            mode: None,
            cors_origins: Vec::new(),
        },
        Some(parsed),
        None,
        None,
    )?;
    assert_eq!(plan.models.len(), 1);
    assert_eq!(plan.models[0].0.id, "custom-served-name");
    assert_eq!(plan.models[0].0.path, "/path/to/Qwen3.5-4B-Q4_K_M.gguf");
    assert_eq!(plan.models[0].0.max_context_len, 4096);
    Ok(())
}

#[test]
fn engine_toml_parses_cache_default_salt_policy_and_propagates_to_serve_plan()
-> Result<(), Box<dyn std::error::Error>> {
    use prism_protocol::DefaultSaltPolicy;

    let default_parsed = parse_engine_toml("[server]\nlisten = \"127.0.0.1:18100\"\n")?;
    assert_eq!(
        default_parsed.cache.default_salt_policy,
        DefaultSaltPolicy::LoopbackShared
    );

    let scoped_parsed = parse_engine_toml(
        "[cache]\ndefault_salt_policy = \"api_key_scoped\"\n",
    )?;
    assert_eq!(
        scoped_parsed.cache.default_salt_policy,
        DefaultSaltPolicy::ApiKeyScoped
    );

    let local_parsed = parse_engine_toml(
        "[cache]\ndefault_salt_policy = \"request_local\"\n",
    )?;
    assert_eq!(
        local_parsed.cache.default_salt_policy,
        DefaultSaltPolicy::RequestLocal
    );

    let plan = resolve_serve_plan(
        ServeCliArgs {
            tcp: None,
            served_model_name: None,
            backend: None,
            max_model_len: None,
            max_concurrency: None,
            model_dir: None,
            prism: None,
            task: None,
            quantization: None,
            hal_plugin_dir: None,
            prism_cache_dir: None,
            prism_max_disk_gb: None,
            mode: None,
            cors_origins: Vec::new(),
        },
        Some(local_parsed),
        None,
        None,
    )?;
    assert_eq!(plan.cache.default_salt_policy, DefaultSaltPolicy::RequestLocal);
    Ok(())
}

#[test]
fn empty_or_whitespace_api_key_scope_is_rejected_fail_fast() {
    for bad_toml in [
        "[[enterprise.api_keys]]\nkey_sha256 = \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"\n",
        "[[enterprise.api_keys]]\nkey_sha256 = \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"\nscope = \"\"\n",
        "[[enterprise.api_keys]]\nkey_sha256 = \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"\nscope = \"   \t  \"\n",
    ] {
        let res = parse_engine_toml(bad_toml);
        assert!(
            matches!(res, Err(ServerError::Config(ref msg)) if msg.contains("scope")),
            "expected Config error for empty scope, got {res:?}"
        );
    }
}

#[test]
fn auto_config_detection_respects_no_auto_config_and_cli_override_precedence()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::app::config::resolve_auto_config_path;

    let tmp = tempfile::tempdir()?;
    assert!(resolve_auto_config_path(None, false, tmp.path()).is_none());

    let auto_path = tmp.path().join("engine.toml");
    std::fs::write(
        &auto_path,
        "[server]\nlisten = \"127.0.0.1:18222\"\ncors_allowed_origins = [\"http://localhost:5173\"]\n\
         [hardware]\naccel_backend = \"cuda\"\n",
    )?;
    assert_eq!(
        resolve_auto_config_path(None, false, tmp.path()),
        Some((auto_path.clone(), true))
    );
    assert!(resolve_auto_config_path(None, true, tmp.path()).is_none());

    let explicit = tmp.path().join("custom.toml");
    assert_eq!(
        resolve_auto_config_path(Some(&explicit), false, tmp.path()),
        Some((explicit, false))
    );

    let parsed = load_engine_toml_file(&auto_path)?;
    let plan = resolve_serve_plan(
        ServeCliArgs {
            tcp: Some("127.0.0.1:19999".to_owned()),
            served_model_name: None,
            backend: Some("cpu".to_owned()),
            max_model_len: None,
            max_concurrency: Some(4),
            model_dir: None,
            prism: None,
            task: None,
            quantization: None,
            hal_plugin_dir: None,
            prism_cache_dir: None,
            prism_max_disk_gb: None,
            mode: None,
            cors_origins: vec![
                "http://localhost:5173/".to_owned(),
                "https://studio.example.test".to_owned(),
            ],
        },
        Some(parsed),
        None,
        None,
    )?;
    assert_eq!(plan.server.listen, "127.0.0.1:19999");
    assert_eq!(plan.hardware.accel_backend, AccelBackend::Cpu);
    assert_eq!(plan.max_concurrency, 4);
    assert_eq!(
        plan.server.cors_allowed_origins,
        vec![
            "http://localhost:5173".to_owned(),
            "https://studio.example.test".to_owned()
        ]
    );
    Ok(())
}

#[test]
fn inject_cli_api_keys_hashes_plaintext_supports_roles_and_never_exposes_secret() {
    let mut enterprise = EnterpriseConfig::default();
    let secret_a = "cli-secret-token-alpha";
    let secret_b = "cli-secret-token-beta";
    let prefixes = inject_cli_api_keys(
        &mut enterprise,
        &[
            "  ".to_owned(),
            secret_a.to_owned(),
            secret_b.to_owned(),
            secret_a.to_owned(),
        ],
        ApiKeyRole::Inference,
    );
    assert_eq!(prefixes.len(), 2);
    assert_eq!(enterprise.api_keys.len(), 2);
    assert!(enterprise.api_keys.iter().all(|k| k.role == ApiKeyRole::Inference));
    assert!(enterprise.api_keys.iter().all(|k| !k.key_sha256.contains("cli-secret")));
    assert_ne!(enterprise.api_keys[0].scope, enterprise.api_keys[1].scope);

    // Passing the same key with Admin role promotes it without duplicating.
    let promoted = inject_cli_api_keys(&mut enterprise, &[secret_a.to_owned()], ApiKeyRole::Admin);
    assert_eq!(promoted.len(), 1);
    assert_eq!(enterprise.api_keys.len(), 2);
    assert_eq!(enterprise.api_keys[0].role, ApiKeyRole::Admin);
}

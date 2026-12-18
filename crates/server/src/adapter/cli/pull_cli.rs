//! `prism pull` CLI adapter with `--mirror` / `HF_ENDPOINT`, multi-file repo pull, and throttled terminal progress.

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use clap::Args;
use prism_engine::loader::pull::{
    PullOptions, PullRepoOptions, PullRepoReport, PullRepoRequest, RepoPullProgress,
    parse_pull_source, pull_repo_with_options, resolve_endpoint_override,
};
use prism_protocol::ModelPullSource;

use super::format::{format_bytes, print_json, render_table};
use super::{CliContext, CliError};

const TTY_RENDER_INTERVAL: Duration = Duration::from_millis(100);
const NON_TTY_RENDER_INTERVAL: Duration = Duration::from_secs(2);
const PROGRESS_BAR_WIDTH: usize = 20;

#[derive(Debug, Clone, Args)]
pub struct PullArgs {
    /// Model pull source (`huggingface`, `hf-mirror`, `modelscope`, or `offline`).
    #[arg(long, default_value = "huggingface")]
    pub source: String,
    /// Repository identifier (`org/model`) or local offline bundle directory.
    #[arg(long)]
    pub repo: String,
    /// Optional relative file path, glob, or quantization suffix (omit to pull full repository).
    #[arg(long)]
    pub file: Option<String>,
    /// Output directory (defaults to `<local_models_dir>/<repo_name>`).
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Optional expected SHA-256 hex digest (for single-file verification).
    #[arg(long)]
    pub sha256: Option<String>,
    /// Optional branch, tag, or commit revision.
    #[arg(long)]
    pub revision: Option<String>,
    /// Custom mirror/endpoint base URL (overrides `HF_ENDPOINT` and default mirror).
    #[arg(long)]
    pub mirror: Option<String>,
}

#[derive(Debug)]
struct ProgressRenderState {
    started_at: Instant,
    last_emit_at: Option<Instant>,
    last_non_tty_pct_bucket: Option<u64>,
    last_file: String,
    is_tty: bool,
}

impl ProgressRenderState {
    fn new(is_tty: bool) -> Self {
        Self {
            started_at: Instant::now(),
            last_emit_at: None,
            last_non_tty_pct_bucket: None,
            last_file: String::new(),
            is_tty,
        }
    }

    fn maybe_render_line(&mut self, p: &RepoPullProgress, now: Instant) -> Option<String> {
        let elapsed = now.saturating_duration_since(self.started_at);
        let file_changed = self.last_file != p.current_file;
        let is_done = p
            .overall_total_bytes
            .is_some_and(|total| total > 0 && p.overall_downloaded_bytes >= total);

        if self.is_tty {
            let interval_ok = self
                .last_emit_at
                .is_none_or(|prev| now.saturating_duration_since(prev) >= TTY_RENDER_INTERVAL);
            if !interval_ok && !file_changed && !is_done {
                return None;
            }
        } else {
            let pct_bucket = p.overall_total_bytes.and_then(|total| {
                (total > 0).then_some((p.overall_downloaded_bytes.saturating_mul(100) / total) / 20)
            });
            let bucket_changed = pct_bucket.is_some() && pct_bucket != self.last_non_tty_pct_bucket;
            let interval_ok = self
                .last_emit_at
                .is_none_or(|prev| now.saturating_duration_since(prev) >= NON_TTY_RENDER_INTERVAL);
            if !interval_ok && !bucket_changed && !file_changed && !is_done {
                return None;
            }
            self.last_non_tty_pct_bucket = pct_bucket;
        }

        self.last_emit_at = Some(now);
        self.last_file = p.current_file.clone();
        Some(format_progress_line(p, elapsed, self.is_tty))
    }
}

#[must_use]
pub fn format_eta_hms(secs: u64) -> String {
    let hours = secs / 3600;
    let mins = (secs % 3600) / 60;
    let rem = secs % 60;
    if hours > 0 {
        format!("{hours:02}:{mins:02}:{rem:02}")
    } else {
        format!("{mins:02}:{rem:02}")
    }
}

#[must_use]
pub fn format_progress_line(p: &RepoPullProgress, elapsed: Duration, is_tty: bool) -> String {
    let elapsed_secs = elapsed.as_secs_f64().max(0.001);
    let bytes_per_sec = p.overall_downloaded_bytes as f64 / elapsed_secs;
    let mib_per_sec = bytes_per_sec / (1024.0 * 1024.0);
    let downloaded_str = format_bytes(p.overall_downloaded_bytes);
    let total_str = p
        .overall_total_bytes
        .map_or_else(|| "?".to_owned(), format_bytes);
    let eta_str = match p.overall_total_bytes {
        Some(total) if total > p.overall_downloaded_bytes && bytes_per_sec > 1.0 => {
            let rem_secs = ((total - p.overall_downloaded_bytes) as f64 / bytes_per_sec).round() as u64;
            format!("ETA {}", format_eta_hms(rem_secs))
        }
        Some(_) => "ETA 00:00".to_owned(),
        None => "ETA --:--".to_owned(),
    };
    let pct = p.overall_total_bytes.and_then(|total| {
        (total > 0).then_some(
            ((p.overall_downloaded_bytes as f64 / total as f64) * 100.0).clamp(0.0, 100.0),
        )
    });
    let file_label = format!("[{}/{} {}]", p.file_index, p.file_count, p.current_file);

    if is_tty {
        let filled = pct.map_or(0, |v| ((v / 100.0) * PROGRESS_BAR_WIDTH as f64).round() as usize);
        let filled = filled.min(PROGRESS_BAR_WIDTH);
        let bar = format!(
            "[{}{}]",
            "#".repeat(filled),
            ".".repeat(PROGRESS_BAR_WIDTH - filled)
        );
        let pct_str = pct.map_or_else(|| "  --.-%".to_owned(), |v| format!("{v:5.1}%"));
        format!(
            "{bar} {pct_str}  {downloaded_str} / {total_str}  {mib_per_sec:.2} MiB/s  {eta_str}  {file_label}"
        )
    } else {
        let pct_str = pct.map_or_else(String::new, |v| format!(" ({v:.1}%)"));
        format!(
            "pull {file_label} {downloaded_str} / {total_str}{pct_str}  {mib_per_sec:.2} MiB/s  {eta_str}"
        )
    }
}

#[must_use]
pub fn default_pull_out_dir(default_local_dir: Option<&Path>, repo: &str) -> PathBuf {
    let base = default_local_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("models"));
    let leaf = repo
        .trim()
        .trim_matches('/')
        .split('/')
        .next_back()
        .filter(|s| !s.is_empty())
        .unwrap_or("model");
    let sanitized: String = leaf
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .collect();
    base.join(if sanitized.is_empty() {
        "model"
    } else {
        sanitized.as_str()
    })
}

pub async fn execute_pull(ctx: &CliContext, args: PullArgs) -> Result<(), CliError> {
    execute_pull_with_env(ctx, args, None, None).await
}

pub async fn execute_pull_with_env(
    ctx: &CliContext,
    args: PullArgs,
    hf_endpoint: Option<&str>,
    default_local_dir: Option<&Path>,
) -> Result<(), CliError> {
    let parsed_source = parse_pull_source(&args.source)?;
    let auth_token = match parsed_source {
        ModelPullSource::ModelScope => ctx.modelscope_token.as_deref(),
        ModelPullSource::HfMirror | ModelPullSource::HuggingFace => ctx.hf_token.as_deref(),
        ModelPullSource::OfflineBundle => None,
    };
    let endpoint_override =
        resolve_endpoint_override(args.mirror.as_deref(), hf_endpoint, parsed_source);
    let out_dir = args
        .out
        .unwrap_or_else(|| default_pull_out_dir(default_local_dir, &args.repo));

    let cancel = Arc::new(AtomicBool::new(false));
    let sig_cancel = Arc::clone(&cancel);
    let sig_task = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            sig_cancel.store(true, Ordering::Release);
        }
    });

    let is_tty = std::io::stderr().is_terminal();
    let render_state = Arc::new(Mutex::new(ProgressRenderState::new(is_tty)));
    let state_cb = Arc::clone(&render_state);
    let repo_progress: Arc<dyn Fn(RepoPullProgress) + Send + Sync> = Arc::new(move |p| {
        let Ok(mut guard) = state_cb.lock() else {
            return;
        };
        if let Some(line) = guard.maybe_render_line(&p, Instant::now()) {
            if guard.is_tty {
                eprint!("\r\x1b[2K{line}");
                let _ = std::io::stderr().flush();
            } else {
                eprintln!("{line}");
            }
        }
    });

    let res = pull_repo_with_options(
        &PullRepoRequest {
            source: parsed_source,
            repo: args.repo,
            file: args.file,
            out_dir,
            sha256: args.sha256,
            revision: args.revision,
            endpoint_override,
        },
        auth_token,
        PullRepoOptions {
            pull_options: PullOptions {
                cancel: Some(cancel),
                ..PullOptions::default()
            },
            repo_progress: Some(repo_progress),
        },
    )
    .await;
    sig_task.abort();
    if is_tty {
        eprint!("\r\x1b[2K");
        let _ = std::io::stderr().flush();
    }

    let report: PullRepoReport = res?;
    tracing::info!(
        source = report.source.as_str(),
        repo = %report.repo,
        revision = %report.revision,
        out_dir = %report.out_dir,
        file_count = report.files.len(),
        total_bytes_written = report.total_bytes_written,
        "pulled model repository artifacts successfully"
    );

    if ctx.json {
        return print_json(&report);
    }

    let style = ctx.style();
    println!(
        "{} {}  ({} file(s), {} total) -> {}",
        style.bold("prism pull"),
        style.bold(&report.repo),
        report.files.len(),
        format_bytes(report.total_bytes_written),
        report.out_dir
    );
    let rows: Vec<Vec<String>> = report
        .files
        .iter()
        .map(|f| {
            let short_sha = if f.sha256.len() > 12 {
                format!("{}...", &f.sha256[..12])
            } else {
                f.sha256.clone()
            };
            vec![
                f.file.clone(),
                format_bytes(f.bytes_written),
                style.dim(&short_sha),
                if f.verified {
                    "verified".to_owned()
                } else {
                    "ok".to_owned()
                },
            ]
        })
        .collect();
    print!(
        "{}",
        render_table(
            &["FILE", "SIZE", "SHA256", "STATUS"],
            &rows,
            &[false, true, false, false],
            style,
        )
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_formatting_and_throttling_produce_speed_and_eta() {
        let mut tty = ProgressRenderState::new(true);
        let t0 = tty.started_at;
        let p1 = RepoPullProgress {
            file_index: 1,
            file_count: 2,
            current_file: "model.gguf".to_owned(),
            file_downloaded_bytes: 50 * 1024 * 1024,
            file_total_bytes: Some(100 * 1024 * 1024),
            overall_downloaded_bytes: 50 * 1024 * 1024,
            overall_total_bytes: Some(100 * 1024 * 1024),
        };
        let line1 = tty.maybe_render_line(&p1, t0 + Duration::from_secs(2));
        assert!(line1.is_some());
        let text1 = line1.unwrap_or_default();
        assert!(text1.contains("50.0%"));
        assert!(text1.contains("25.00 MiB/s"));
        assert!(text1.contains("ETA 00:02"));

        // Throttled within 100ms for same file and incomplete total
        let line2 = tty.maybe_render_line(&p1, t0 + Duration::from_millis(2050));
        assert!(line2.is_none());

        // Non-TTY format is concise and throttled
        let mut non_tty = ProgressRenderState::new(false);
        let nt0 = non_tty.started_at;
        let nt_line = non_tty.maybe_render_line(&p1, nt0 + Duration::from_secs(2));
        assert!(nt_line.is_some());
        assert!(nt_line.unwrap_or_default().contains("pull [1/2 model.gguf]"));
    }
}

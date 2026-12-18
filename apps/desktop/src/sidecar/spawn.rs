use std::collections::VecDeque;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::task::{AbortHandle, JoinHandle};

use crate::DesktopError;
use crate::studio_config::write_sidecar_engine_toml;

use super::discovery::{
    allocate_ephemeral_loopback_port, allocate_unix_socket_path, read_non_empty_env_path,
    remove_uds_if_present, resolve_sidecar_bin,
};
#[cfg(unix)]
use super::GRACEFUL_STOP_TIMEOUT_SECS;
use super::{
    HEALTH_POLL_INTERVAL_MS, MONITOR_HEALTH_EVERY_TICKS, MONITOR_INTERVAL_MS,
    STDERR_DRAIN_WAIT_MS, STDERR_LINE_MAX_CHARS, STDERR_TAIL_MAX_LINES, SidecarStateKind,
    SidecarStatusSnapshot, SidecarSupervisor, SidecarUpstream, generate_256bit_hex_token,
};

pub(super) struct ActiveSidecar {
    pub(super) generation: u64,
    pub(super) pid: u32,
    pub(super) child: Child,
    stdin: Option<ChildStdin>,
    pub(super) uds_path: Option<PathBuf>,
    pub(super) stopping: Arc<AtomicBool>,
    stderr_task: Option<JoinHandle<()>>,
    monitor_handle: Option<AbortHandle>,
}

impl ActiveSidecar {
    pub(super) fn drop_stdin(&mut self) {
        drop(self.stdin.take());
    }

    pub(super) fn abort_monitor(&mut self) {
        if let Some(handle) = self.monitor_handle.take() {
            handle.abort();
        }
    }
}

impl Drop for ActiveSidecar {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::SeqCst);
        self.abort_monitor();
        self.drop_stdin();
        if let Some(handle) = self.stderr_task.take() {
            handle.abort();
        }
        let _ = self.child.start_kill();
        let _ = self.child.try_wait();
        remove_uds_if_present(self.uds_path.as_deref());
    }
}

impl SidecarSupervisor {
    pub(super) async fn stop_active_locked(&self) {
        let active_opt = {
            let mut guard = self.active.lock().await;
            guard.take()
        };
        if let Some(mut active) = active_opt {
            active.stopping.store(true, Ordering::SeqCst);
            active.abort_monitor();
            active.drop_stdin();
            terminate_child_gracefully(&mut active.child, active.pid).await;
            if let Some(stderr_task) = active.stderr_task.take() {
                let _ = tokio::time::timeout(
                    Duration::from_millis(STDERR_DRAIN_WAIT_MS),
                    stderr_task,
                )
                .await;
            }
            remove_uds_if_present(active.uds_path.as_deref());
        }
    }

    pub(super) async fn spawn_and_wait_locked(
        self: &Arc<Self>,
        is_restart: bool,
    ) -> Result<SidecarStatusSnapshot, DesktopError> {
        clear_stderr_tail(&self.stderr_tail);

        let env_bin = read_non_empty_env_path("PRISM_SIDECAR_BIN");
        let bin_path = resolve_sidecar_bin(
            self.launch_options.exe_dir.as_deref(),
            self.launch_options.resource_dir.as_deref(),
            self.launch_options.sidecar_bin_override.as_deref(),
            env_bin.as_deref(),
        )?;

        let port = allocate_ephemeral_loopback_port()?;
        let listen_addr = format!("127.0.0.1:{port}");
        let base_url = format!("http://{listen_addr}");
        let uds_path = allocate_unix_socket_path();
        let uds_str = uds_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());

        let prefs = self.config_store.preferences();
        let hw_cfg = prefs.hardware.to_hardware_config_with_resource_discovery(
            self.launch_options.exe_dir.as_deref(),
            self.launch_options.resource_dir.as_deref(),
            self.launch_options.env_hal_dir.as_deref(),
        );
        let engine_toml_path = self.config_store.sidecar_engine_toml_path();
        write_sidecar_engine_toml(
            &engine_toml_path,
            &hw_cfg,
            &listen_addr,
            uds_str.as_deref(),
            &self.launch_options.cors_origins,
        )?;

        let session_token = generate_256bit_hex_token()?;
        let external_key = self.external_bridge_bearer_key();

        let generation = {
            let mut meta = match self.meta.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            meta.generation = meta.generation.saturating_add(1);
            if is_restart || meta.has_started_once {
                meta.restart_count = meta.restart_count.saturating_add(1);
            }
            meta.has_started_once = true;
            meta.status = SidecarStateKind::Starting;
            meta.pid = None;
            meta.base_url = Some(base_url.clone());
            meta.uds_path = uds_path.clone();
            meta.session_token = session_token.clone();
            meta.last_exit_code = None;
            meta.last_exit_reason = None;
            meta.generation
        };
        let _ = self.state_watch_tx.send(SidecarStateKind::Starting);

        let mut cmd = Command::new(&bin_path);
        cmd.arg("serve")
            .arg("--no-auto-config")
            .arg("--config")
            .arg(&engine_toml_path)
            .arg("--tcp")
            .arg(&listen_addr);
        for origin in &self.launch_options.cors_origins {
            cmd.arg("--cors-origin").arg(origin);
        }
        cmd.env("PRISM_ADMIN_API_KEY", &session_token);
        cmd.env_remove("PRISM_ADMIN_API_KEY_SHA256");
        if let Some(ref ext) = external_key {
            cmd.env("PRISM_INFERENCE_API_KEY", ext);
        } else {
            cmd.env_remove("PRISM_INFERENCE_API_KEY");
        }
        cmd.kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                let reason = format!(
                    "failed to spawn sidecar '{}': {err}",
                    bin_path.display()
                );
                self.record_failure(generation, None, reason.clone());
                return Err(DesktopError::Sidecar(reason));
            }
        };
        let pid = child.id().unwrap_or(0);
        let stdin = child.stdin.take();
        let stderr_pipe = child.stderr.take();
        let stderr_buf = Arc::clone(&self.stderr_tail);
        let stderr_task = stderr_pipe.map(|pipe| {
            tokio::spawn(async move {
                let mut lines = BufReader::new(pipe).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    push_stderr_line(&stderr_buf, line);
                }
            })
        });

        let stopping = Arc::new(AtomicBool::new(false));
        {
            let mut active_guard = self.active.lock().await;
            *active_guard = Some(ActiveSidecar {
                generation,
                pid,
                child,
                stdin,
                uds_path: uds_path.clone(),
                stopping: Arc::clone(&stopping),
                stderr_task,
                monitor_handle: None,
            });
        }
        {
            let mut meta = match self.meta.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            meta.pid = Some(pid);
        }

        tracing::info!(
            pid,
            listen = %listen_addr,
            uds_configured = uds_str.is_some(),
            sidecar_bin = %bin_path.display(),
            "spawned prism serve sidecar"
        );

        let health_url = format!("{base_url}/healthz");
        let deadline = Instant::now() + self.launch_options.startup_timeout;
        let mut ready = false;
        while Instant::now() < deadline {
            if let Some(exit_status) = self.check_child_exited(generation).await {
                let reason = self.format_crash_reason(Some(exit_status), "exited during startup");
                self.finish_crashed_child(generation, exit_status.code(), reason.clone())
                    .await;
                return Err(DesktopError::Sidecar(reason));
            }
            if let Ok(resp) = self
                .http_client
                .get(&health_url)
                .bearer_auth(&session_token)
                .send()
                .await
                && resp.status().is_success()
            {
                ready = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(HEALTH_POLL_INTERVAL_MS)).await;
        }

        if !ready {
            self.stop_active_locked().await;
            let tail = read_stderr_tail(&self.stderr_tail);
            let reason = if tail.is_empty() {
                format!(
                    "sidecar timed out after {}s waiting for {health_url}",
                    self.launch_options.startup_timeout.as_secs()
                )
            } else {
                format!(
                    "sidecar timed out after {}s waiting for {health_url}; stderr: {}",
                    self.launch_options.startup_timeout.as_secs(),
                    tail.join(" | ")
                )
            };
            self.record_failure(generation, None, reason.clone());
            return Err(DesktopError::Sidecar(reason));
        }

        self.config_store.mark_hardware_booted(&prefs.hardware);
        {
            let mut meta = match self.meta.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if meta.generation == generation {
                meta.status = SidecarStateKind::Running;
            }
        }
        let _ = self.state_watch_tx.send(SidecarStateKind::Running);
        let _ = self.upstream_watch_tx.send(Some(SidecarUpstream {
            base_url,
            session_token,
            external_bridge_bearer_key: external_key,
        }));

        self.spawn_monitor_task(generation, health_url).await;
        Ok(self.status_snapshot())
    }

    async fn check_child_exited(&self, generation: u64) -> Option<std::process::ExitStatus> {
        let mut guard = self.active.lock().await;
        let active = guard.as_mut()?;
        if active.generation != generation {
            return None;
        }
        match active.child.try_wait() {
            Ok(Some(status)) => Some(status),
            _ => None,
        }
    }

    async fn finish_crashed_child(
        &self,
        generation: u64,
        exit_code: Option<i32>,
        fallback_reason: String,
    ) {
        let taken = {
            let mut guard = self.active.lock().await;
            if guard.as_ref().is_some_and(|a| a.generation == generation) {
                guard.take()
            } else {
                None
            }
        };
        if let Some(mut active) = taken {
            active.abort_monitor();
            active.drop_stdin();
            if let Some(stderr_task) = active.stderr_task.take() {
                let _ = tokio::time::timeout(
                    Duration::from_millis(STDERR_DRAIN_WAIT_MS),
                    stderr_task,
                )
                .await;
            }
            remove_uds_if_present(active.uds_path.as_deref());
        }
        let tail = read_stderr_tail(&self.stderr_tail);
        let reason = if tail.is_empty() {
            fallback_reason
        } else {
            format!("{fallback_reason}; stderr: {}", tail.join(" | "))
        };
        self.record_failure(generation, exit_code, reason);
    }

    fn record_failure(&self, generation: u64, exit_code: Option<i32>, reason: String) {
        {
            let mut meta = match self.meta.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if meta.generation != generation {
                return;
            }
            meta.status = SidecarStateKind::Crashed;
            meta.pid = None;
            meta.base_url = None;
            meta.uds_path = None;
            meta.last_exit_code = exit_code;
            meta.last_exit_reason = Some(reason.clone());
        }
        let _ = self.state_watch_tx.send(SidecarStateKind::Crashed);
        let _ = self.upstream_watch_tx.send(None);
        tracing::error!(generation, exit_code, reason = %reason, "prism serve sidecar transitioned to crashed state");
    }

    fn format_crash_reason(
        &self,
        exit_status: Option<std::process::ExitStatus>,
        context: &str,
    ) -> String {
        let code_str = match exit_status {
            Some(st) => format!("status {st}"),
            None => "unknown exit status".to_owned(),
        };
        let tail = read_stderr_tail(&self.stderr_tail);
        if tail.is_empty() {
            format!("sidecar {context} ({code_str})")
        } else {
            format!("sidecar {context} ({code_str}); stderr: {}", tail.join(" | "))
        }
    }

    async fn spawn_monitor_task(self: &Arc<Self>, generation: u64, health_url: String) {
        let sup = Arc::clone(self);
        let handle = tokio::spawn(async move {
            let mut tick_count: u32 = 0;
            let mut interval =
                tokio::time::interval(Duration::from_millis(MONITOR_INTERVAL_MS));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            interval.tick().await;
            loop {
                interval.tick().await;
                tick_count = tick_count.wrapping_add(1);

                let (exited, stopping) = {
                    let mut guard = sup.active.lock().await;
                    let Some(active) = guard.as_mut() else {
                        break;
                    };
                    if active.generation != generation {
                        break;
                    }
                    let stopping = active.stopping.load(Ordering::SeqCst);
                    let exited = match active.child.try_wait() {
                        Ok(opt) => opt,
                        Err(err) => {
                            tracing::warn!(error = %err, "failed to poll sidecar child exit");
                            None
                        }
                    };
                    (exited, stopping)
                };

                if stopping {
                    break;
                }
                if let Some(exit_status) = exited {
                    let reason = format!("sidecar exited unexpectedly ({exit_status})");
                    sup.finish_crashed_child(generation, exit_status.code(), reason)
                        .await;
                    break;
                }

                if tick_count.is_multiple_of(MONITOR_HEALTH_EVERY_TICKS) {
                    let token = sup.session_token();
                    if let Err(err) = sup
                        .http_client
                        .get(&health_url)
                        .bearer_auth(&token)
                        .send()
                        .await
                    {
                        tracing::debug!(error = %err, "sidecar periodic /healthz probe failed");
                    }
                }
            }
        });

        let mut guard = self.active.lock().await;
        if let Some(ref mut active) = *guard
            && active.generation == generation
        {
            active.monitor_handle = Some(handle.abort_handle());
        } else {
            handle.abort();
        }
    }
}

async fn terminate_child_gracefully(child: &mut Child, pid: u32) {
    #[cfg(unix)]
    if pid > 0 {
        let pid_arg = pid.to_string();
        let sent_term = Command::new("kill")
            .args(["-TERM", &pid_arg])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await
            .is_ok_and(|st| st.success());
        if sent_term {
            match tokio::time::timeout(
                Duration::from_secs(GRACEFUL_STOP_TIMEOUT_SECS),
                child.wait(),
            )
            .await
            {
                Ok(Ok(_)) => return,
                Ok(Err(err)) => {
                    tracing::debug!(pid, error = %err, "error awaiting sidecar exit after SIGTERM");
                }
                Err(_) => {
                    tracing::warn!(pid, "sidecar graceful SIGTERM timed out; sending SIGKILL");
                }
            }
        }
    }
    #[cfg(not(unix))]
    let _ = pid;

    let _ = child.kill().await;
    let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
}

fn push_stderr_line(buf: &Arc<Mutex<VecDeque<String>>>, raw: String) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    let truncated: String = trimmed.chars().take(STDERR_LINE_MAX_CHARS).collect();
    tracing::debug!(target: "prism_sidecar", "{truncated}");
    let mut guard = match buf.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if guard.len() >= STDERR_TAIL_MAX_LINES {
        guard.pop_front();
    }
    guard.push_back(truncated);
}

fn clear_stderr_tail(buf: &Arc<Mutex<VecDeque<String>>>) {
    let mut guard = match buf.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.clear();
}

pub(super) fn read_stderr_tail(buf: &Arc<Mutex<VecDeque<String>>>) -> Vec<String> {
    let guard = match buf.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.iter().cloned().collect()
}

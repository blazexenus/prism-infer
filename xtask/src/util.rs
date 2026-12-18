use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Output};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

pub fn find_repo_root() -> Result<PathBuf, String> {
    let cwd = std::env::current_dir()
        .map_err(|e| format!("failed to get current working directory: {e}"))?;
    let mut cur = Some(cwd.as_path());
    while let Some(dir) = cur {
        if dir.join("Cargo.toml").is_file()
            && dir.join("VERSION").is_file()
            && dir.join("crates").is_dir()
        {
            return Ok(dir.to_path_buf());
        }
        cur = dir.parent();
    }

    let manifest_parent = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .ok_or_else(|| "unable to locate prism-infer repository root".to_string())?;
    if manifest_parent.join("Cargo.toml").is_file() && manifest_parent.join("VERSION").is_file() {
        return Ok(manifest_parent.to_path_buf());
    }

    Err("unable to locate prism-infer repository root".to_string())
}

pub fn rel_display(path: &Path, root: &Path) -> String {
    match path.strip_prefix(root) {
        Ok(rel) => rel.to_string_lossy().replace('\\', "/"),
        Err(_) => path.to_string_lossy().replace('\\', "/"),
    }
}

pub fn read_version(root: &Path) -> Result<String, String> {
    let path = root.join("VERSION");
    let raw = std::fs::read_to_string(&path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{} is empty", path.display()));
    }
    Ok(trimmed.to_string())
}

pub fn read_cargo_workspace_version(root: &Path) -> Result<String, String> {
    let path = root.join("Cargo.toml");
    let raw = std::fs::read_to_string(&path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let parsed: toml::Value = toml::from_str(&raw)
        .map_err(|e| format!("failed to parse {}: {e}", path.display()))?;
    parsed
        .get("workspace")
        .and_then(|v| v.get("package"))
        .and_then(|v| v.get("version"))
        .and_then(toml::Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| format!("missing [workspace.package].version in {}", path.display()))
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    hex_encode(&digest)
}

pub fn sha256_file(path: &Path) -> Result<String, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open {} for sha256: {e}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("failed to read {} for sha256: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_encode(&hasher.finalize()))
}

pub fn wait_child_with_timeout(child: &mut Child, timeout: Duration) -> Result<ExitStatus, String> {
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Ok(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!(
                        "process timed out after {:.1}s",
                        timeout.as_secs_f64()
                    ));
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => return Err(format!("failed waiting on child process: {e}")),
        }
    }
}

pub fn run_command_with_timeout(
    cmd: &mut Command,
    timeout: Duration,
    capture_stdout: bool,
) -> Result<Output, String> {
    use std::process::Stdio;
    if capture_stdout {
        cmd.stdout(Stdio::piped());
    }
    cmd.stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn command {:?}: {e}", cmd.get_program()))?;

    let stdout_handle = child.stdout.take();
    let stderr_handle = child.stderr.take();

    std::thread::scope(|scope| {
        let out_t = scope.spawn(move || -> io::Result<Vec<u8>> {
            let mut buf = Vec::new();
            if let Some(mut out) = stdout_handle {
                out.read_to_end(&mut buf)?;
            }
            Ok(buf)
        });
        let err_t = scope.spawn(move || -> io::Result<Vec<u8>> {
            let mut buf = Vec::new();
            if let Some(mut err) = stderr_handle {
                err.read_to_end(&mut buf)?;
            }
            Ok(buf)
        });

        let status = wait_child_with_timeout(&mut child, timeout)?;
        let stdout = out_t
            .join()
            .map_err(|_| "stdout reader thread panicked".to_string())?
            .map_err(|e| format!("failed reading child stdout: {e}"))?;
        let stderr = err_t
            .join()
            .map_err(|_| "stderr reader thread panicked".to_string())?
            .map_err(|e| format!("failed reading child stderr: {e}"))?;

        Ok(Output {
            status,
            stdout,
            stderr,
        })
    })
}

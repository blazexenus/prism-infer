//! Pure monochrome B&W ANSI styling, tabular layout, and JSON output helpers for `prism` CLI.

use std::path::Path;

use prism_protocol::EngineRuntimeStatus;
use serde::Serialize;

use super::CliError;

const KIB_F64: f64 = 1024.0;
const MIB_F64: f64 = KIB_F64 * 1024.0;
const GIB_F64: f64 = MIB_F64 * 1024.0;
const TIB_F64: f64 = GIB_F64 * 1024.0;
const TABLE_COL_GAP: usize = 2;

/// Pure monochrome B&W ANSI formatter (zero chromatic colors, respects `NO_COLOR` & TTY).
#[derive(Debug, Clone, Copy)]
pub struct MonoStyle {
    enabled: bool,
}

impl MonoStyle {
    #[must_use]
    pub const fn new(enabled: bool) -> Self {
        Self { enabled }
    }

    #[must_use]
    pub const fn is_enabled(self) -> bool {
        self.enabled
    }

    #[must_use]
    pub fn bold(self, text: &str) -> String {
        if self.enabled {
            format!("\x1b[1m{text}\x1b[0m")
        } else {
            text.to_owned()
        }
    }

    #[must_use]
    pub fn dim(self, text: &str) -> String {
        if self.enabled {
            format!("\x1b[2m{text}\x1b[0m")
        } else {
            text.to_owned()
        }
    }

    #[must_use]
    pub fn inverse(self, text: &str) -> String {
        if self.enabled {
            format!("\x1b[7m{text}\x1b[0m")
        } else {
            text.to_owned()
        }
    }

    #[must_use]
    pub fn status_badge(self, status: EngineRuntimeStatus) -> String {
        match status {
            EngineRuntimeStatus::Ready => format!("● {}", self.bold("ready")),
            EngineRuntimeStatus::Starting => format!("◇ {}", self.dim("starting")),
            EngineRuntimeStatus::Sleeping => format!("○ {}", self.dim("sleeping")),
            EngineRuntimeStatus::Failed => self.inverse(" ■ FAILED "),
        }
    }

    #[must_use]
    pub fn dispatchable_badge(self, ok: bool) -> String {
        if ok {
            format!("● {}", self.bold("healthy"))
        } else {
            self.inverse(" ■ UNHEALTHY ")
        }
    }

    #[must_use]
    pub fn error_prefix(self) -> String {
        self.inverse(" ERROR ")
    }
}

/// Computes visible character width excluding CSI `\x1b[...m` sequences.
#[must_use]
pub fn visible_width(s: &str) -> usize {
    let mut width = 0usize;
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' && chars.clone().next() == Some('[') {
            let _ = chars.next();
            for seq_ch in chars.by_ref() {
                if seq_ch.is_ascii_alphabetic() {
                    break;
                }
            }
            continue;
        }
        width += 1;
    }
    width
}

/// Renders a crisp monochrome table with aligned columns (left or right per column).
#[must_use]
pub fn render_table(
    headers: &[&str],
    rows: &[Vec<String>],
    right_align: &[bool],
    style: MonoStyle,
) -> String {
    let cols = headers.len();
    if cols == 0 {
        return String::new();
    }
    let mut widths: Vec<usize> = headers.iter().map(|h| visible_width(h)).collect();
    for row in rows {
        for (idx, cell) in row.iter().take(cols).enumerate() {
            widths[idx] = widths[idx].max(visible_width(cell));
        }
    }

    let mut out = String::new();
    for (idx, header) in headers.iter().enumerate() {
        let pad = widths[idx].saturating_sub(visible_width(header));
        let is_right = right_align.get(idx).copied().unwrap_or(false);
        let formatted = style.bold(header);
        if is_right {
            out.push_str(&" ".repeat(pad));
            out.push_str(&formatted);
        } else {
            out.push_str(&formatted);
            if idx + 1 < cols {
                out.push_str(&" ".repeat(pad));
            }
        }
        if idx + 1 < cols {
            out.push_str(&" ".repeat(TABLE_COL_GAP));
        }
    }
    out.push('\n');

    let total_rule: usize =
        widths.iter().sum::<usize>() + TABLE_COL_GAP * cols.saturating_sub(1);
    out.push_str(&style.dim(&"─".repeat(total_rule)));
    out.push('\n');

    for row in rows {
        for (idx, &col_width) in widths.iter().enumerate().take(cols) {
            let cell = row.get(idx).map_or("", String::as_str);
            let pad = col_width.saturating_sub(visible_width(cell));
            let is_right = right_align.get(idx).copied().unwrap_or(false);
            if is_right {
                out.push_str(&" ".repeat(pad));
                out.push_str(cell);
            } else {
                out.push_str(cell);
                if idx + 1 < cols {
                    out.push_str(&" ".repeat(pad));
                }
            }
            if idx + 1 < cols {
                out.push_str(&" ".repeat(TABLE_COL_GAP));
            }
        }
        out.push('\n');
    }
    out
}

/// Formats byte counts using binary IEC units.
#[must_use]
pub fn format_bytes(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= TIB_F64 {
        format!("{:.2} TiB", b / TIB_F64)
    } else if b >= GIB_F64 {
        format!("{:.2} GiB", b / GIB_F64)
    } else if b >= MIB_F64 {
        format!("{:.1} MiB", b / MIB_F64)
    } else if b >= KIB_F64 {
        format!("{:.1} KiB", b / KIB_F64)
    } else {
        format!("{bytes} B")
    }
}

/// Serializes `value` as pretty JSON onto stdout.
pub fn print_json<T: Serialize>(value: &T) -> Result<(), CliError> {
    let rendered = serde_json::to_string_pretty(value)?;
    println!("{rendered}");
    Ok(())
}

/// Walks up `path` until an existing filesystem path is found.
#[must_use]
pub fn nearest_existing_ancestor(path: &Path) -> Option<std::path::PathBuf> {
    let mut cur = if path.as_os_str().is_empty() {
        std::path::Path::new(".")
    } else {
        path
    };
    loop {
        if cur.exists() {
            return Some(cur.to_path_buf());
        }
        cur = cur.parent()?;
    }
}

/// Parses POSIX `df -k -P` stdout into `(available_bytes, total_bytes)`.
#[must_use]
pub fn parse_df_k_posix_output(raw: &str) -> Option<(u64, u64)> {
    let line = raw.lines().rev().find(|l| !l.trim().is_empty())?;
    let cols: Vec<&str> = line.split_whitespace().collect();
    let pct_idx = cols.iter().position(|c| c.ends_with('%'))?;
    if pct_idx < 3 {
        return None;
    }
    let avail_kib = cols[pct_idx - 1].parse::<u64>().ok()?;
    let total_kib = cols[pct_idx - 3].parse::<u64>().ok()?;
    Some((avail_kib.saturating_mul(1024), total_kib.saturating_mul(1024)))
}

/// Probes `(available_bytes, total_bytes)` for the filesystem hosting `path` without `unsafe`.
#[must_use]
pub fn sample_disk_space_bytes(path: &Path) -> Option<(u64, u64)> {
    let target = nearest_existing_ancestor(path)?;
    #[cfg(unix)]
    {
        let out = std::process::Command::new("df")
            .args(["-k", "-P"])
            .arg(&target)
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        parse_df_k_posix_output(&text)
    }
    #[cfg(not(unix))]
    {
        let _ = target;
        None
    }
}

/// Samples current process resident set size (peak when available on Linux) in bytes without `unsafe`.
#[must_use]
pub fn sample_process_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        let mut vm_rss = None;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:")
                && let Some(kib) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok())
            {
                return Some(kib.saturating_mul(1024));
            }
            if let Some(rest) = line.strip_prefix("VmRSS:")
                && let Some(kib) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok())
            {
                vm_rss = Some(kib.saturating_mul(1024));
            }
        }
        if vm_rss.is_some() {
            return vm_rss;
        }
    }
    #[cfg(unix)]
    {
        let pid = std::process::id().to_string();
        let out = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &pid])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let kib = String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse::<u64>()
            .ok()?;
        Some(kib.saturating_mul(1024))
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// Formats an actionable guidance message when a daemon is not listening at `host`.
#[must_use]
pub fn daemon_unreachable_message(host: &str, detail: &str) -> String {
    format!(
        "cannot connect to prism daemon at {host} ({detail})\n\
         hint: start a local daemon with:  prism serve --model-dir <path>\n\
         hint: or run a local artifact:    prism run <path/to/model.gguf> \"prompt\"\n\
         hint: or target another endpoint: prism --host http://<host>:18100 <command>"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monochrome_style_respects_disabled_flag_and_uses_no_chromatic_sgr() {
        let off = MonoStyle::new(false);
        assert_eq!(off.bold("hello"), "hello");
        assert_eq!(off.dim("hello"), "hello");
        assert_eq!(off.inverse("hello"), "hello");

        let on = MonoStyle::new(true);
        let rendered = format!(
            "{} {} {} {}",
            on.bold("b"),
            on.dim("d"),
            on.inverse("i"),
            on.status_badge(EngineRuntimeStatus::Ready)
        );
        assert!(rendered.contains("\x1b[1m"));
        assert!(rendered.contains("\x1b[2m"));
        assert!(rendered.contains("\x1b[7m"));
        for forbidden in ["\x1b[3", "\x1b[4", "\x1b[9"] {
            assert!(!rendered.contains(forbidden), "found chromatic code {forbidden}");
        }
    }

    #[test]
    fn visible_width_and_render_table_align_styled_cells() {
        let on = MonoStyle::new(true);
        assert_eq!(visible_width(&on.bold("abc")), 3);
        let out = render_table(
            &["NAME", "COUNT"],
            &[vec![on.bold("alpha"), "42".to_owned()]],
            &[false, true],
            on,
        );
        assert!(out.contains("alpha"));
        assert!(out.contains("42"));
    }

    #[test]
    fn disk_and_rss_probes_parse_and_sample_cleanly() -> Result<(), Box<dyn std::error::Error>> {
        let df_sample = "Filesystem 1024-blocks Used Available Capacity Mounted on\n\
                         /dev/disk3s1 488245288 100000000 388245288 21% /\n";
        assert_eq!(
            parse_df_k_posix_output(df_sample),
            Some((388_245_288 * 1024, 488_245_288 * 1024))
        );
        let tmp = tempfile::tempdir()?;
        let missing_child = tmp.path().join("nested").join("not_created_yet");
        assert_eq!(nearest_existing_ancestor(&missing_child), Some(tmp.path().to_path_buf()));
        #[cfg(unix)]
        {
            assert!(sample_disk_space_bytes(tmp.path()).is_some());
            assert!(sample_process_rss_bytes().is_some_and(|b| b > 0));
        }
        Ok(())
    }
}

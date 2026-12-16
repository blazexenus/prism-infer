//! Model-id clustering index for JSONL batch inputs to minimize model-switch cold reads.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use serde::Deserialize;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct IndexedBatchLine {
    pub(super) line_idx: u64,
    pub(super) offset: u64,
    pub(super) len: usize,
}

#[derive(Deserialize)]
struct BatchLineModelPeek {
    #[serde(default)]
    body: Option<BatchBodyModelPeek>,
}

#[derive(Deserialize)]
struct BatchBodyModelPeek {
    #[serde(default)]
    model: Option<String>,
}

/// Scans `path` once and clusters non-empty JSONL lines by `body.model` (preserving
/// first-seen model group order and original line order within each group).
pub(super) fn index_and_cluster_batch_lines(path: &Path) -> std::io::Result<Vec<IndexedBatchLine>> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut buf = String::new();
    let mut offset = 0u64;
    let mut line_idx = 0u64;
    let mut total_items = 0usize;
    let mut clusters: Vec<Vec<IndexedBatchLine>> = Vec::new();
    let mut cluster_idx_by_model: HashMap<String, usize> = HashMap::new();
    let mut unkeyed: Vec<IndexedBatchLine> = Vec::new();

    loop {
        buf.clear();
        let read_bytes = reader.read_line(&mut buf)?;
        if read_bytes == 0 {
            break;
        }
        let line_offset = offset;
        offset = offset.saturating_add(read_bytes as u64);
        let trimmed = buf.trim();
        if trimmed.is_empty() {
            continue;
        }
        line_idx = line_idx.saturating_add(1);
        total_items = total_items.saturating_add(1);
        let entry = IndexedBatchLine {
            line_idx,
            offset: line_offset,
            len: read_bytes,
        };
        let model_key = serde_json::from_str::<BatchLineModelPeek>(trimmed)
            .ok()
            .and_then(|p| p.body)
            .and_then(|b| b.model)
            .map(|m| m.trim().to_owned())
            .filter(|m| !m.is_empty());

        if let Some(model_id) = model_key {
            let idx = if let Some(&existing) = cluster_idx_by_model.get(&model_id) {
                existing
            } else {
                let next_idx = clusters.len();
                cluster_idx_by_model.insert(model_id, next_idx);
                clusters.push(Vec::new());
                next_idx
            };
            clusters[idx].push(entry);
        } else {
            unkeyed.push(entry);
        }
    }

    let mut ordered = Vec::with_capacity(total_items);
    for cluster in clusters {
        ordered.extend(cluster);
    }
    ordered.extend(unkeyed);
    Ok(ordered)
}

/// Reads the exact line slice referenced by `entry` from an open input `File`.
pub(super) fn read_indexed_line(file: &mut File, entry: &IndexedBatchLine) -> std::io::Result<String> {
    file.seek(SeekFrom::Start(entry.offset))?;
    let mut bytes = vec![0u8; entry.len];
    file.read_exact(&mut bytes)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct IdOnly {
        custom_id: String,
    }

    #[test]
    fn clusters_interleaved_models_preserving_intra_model_order_and_line_indices()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let jsonl_path = tmp.path().join("interleaved.jsonl");
        let content = concat!(
            "{bad-json-line\n",
            "{\"custom_id\":\"a1\",\"body\":{\"model\":\"model-a\",\"messages\":[]}}\n",
            "\n",
            "{\"custom_id\":\"b1\",\"body\":{\"model\":\"model-b\",\"messages\":[]}}\r\n",
            "{\"custom_id\":\"a2\",\"body\":{\"model\":\"model-a\",\"messages\":[]}}\n",
            "{\"custom_id\":\"b2\",\"body\":{\"model\":\"model-b\",\"messages\":[]}}"
        );
        std::fs::write(&jsonl_path, content)?;

        let plan = index_and_cluster_batch_lines(&jsonl_path)?;
        assert_eq!(plan.len(), 5);
        assert_eq!(
            plan.iter().map(|e| e.line_idx).collect::<Vec<_>>(),
            vec![2, 4, 3, 5, 1]
        );

        let mut f = File::open(&jsonl_path)?;
        let mut custom_ids = Vec::new();
        for entry in &plan {
            let line = read_indexed_line(&mut f, entry)?;
            let trimmed = line.trim();
            if let Ok(parsed) = serde_json::from_str::<IdOnly>(trimmed) {
                custom_ids.push(parsed.custom_id);
            } else {
                custom_ids.push(format!("line_{}", entry.line_idx));
            }
        }
        assert_eq!(custom_ids, vec!["a1", "a2", "b1", "b2", "line_1"]);
        Ok(())
    }
}

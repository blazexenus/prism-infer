//! Embedding and reranking local batch executors.

use prism_engine::error::InferError;
use prism_engine::policy::pii::RedactSession;
use prism_engine::runtime::pool::ModelPool;

use super::types::{
    BatchEmbedItem, BatchEmbedResp, BatchEmbeddingBody, BatchEmbeddingInput, BatchRerankBody,
    BatchRerankItem, BatchRerankResp, BatchUsage,
};

pub(super) fn execute_batch_embeddings(
    pool: &ModelPool,
    body: serde_json::Value,
    pii_redaction: bool,
) -> Result<(serde_json::Value, usize), InferError> {
    use prism_engine::runtime::encoder::l2_normalize_slice;

    let req: BatchEmbeddingBody = serde_json::from_value(body)?;
    let mut inputs = match req.input {
        BatchEmbeddingInput::One(s) => vec![s],
        BatchEmbeddingInput::Many(v) => v,
    };
    if pii_redaction {
        let mut sess = RedactSession::new();
        for text in &mut inputs {
            *text = sess.redact_text(text);
        }
    }
    let batch_out = pool.embed_batch_with_policy(&req.model, &inputs, false)?;
    let mut items = Vec::with_capacity(batch_out.len());
    let mut total = 0usize;
    for (idx, (mut vec, toks)) in batch_out.into_iter().enumerate() {
        if let Some(d) = req.dimensions
            && d > 0
            && d < vec.len()
        {
            vec.truncate(d);
            l2_normalize_slice(&mut vec);
        }
        total += toks;
        items.push(BatchEmbedItem {
            object: "embedding",
            index: idx,
            embedding: vec,
        });
    }
    let resp = BatchEmbedResp {
        object: "list",
        model: req.model,
        data: items,
        usage: BatchUsage {
            prompt_tokens: total,
            completion_tokens: 0,
            total_tokens: total,
        },
    };
    Ok((serde_json::to_value(resp)?, total))
}

pub(super) fn execute_batch_rerank(
    pool: &ModelPool,
    body: serde_json::Value,
    pii_redaction: bool,
) -> Result<(serde_json::Value, usize), InferError> {
    let req: BatchRerankBody = serde_json::from_value(body)?;
    let (query, docs) = if pii_redaction {
        let mut sess = RedactSession::new();
        let q = sess.redact_text(&req.query);
        let ds = req
            .documents
            .iter()
            .map(|d| sess.redact_text(d))
            .collect::<Vec<_>>();
        (q, ds)
    } else {
        (req.query, req.documents)
    };
    let (scores, toks) =
        pool.rerank_documents_batch_with_policy(&req.model, &query, &docs, false)?;
    let mut results: Vec<BatchRerankItem> = scores
        .into_iter()
        .enumerate()
        .map(|(index, relevance_score)| BatchRerankItem {
            index,
            relevance_score,
        })
        .collect();
    results.sort_by(|a, b| b.relevance_score.total_cmp(&a.relevance_score));
    if let Some(n) = req.top_n
        && n > 0
        && n < results.len()
    {
        results.truncate(n);
    }
    let resp = BatchRerankResp {
        model: req.model,
        results,
        usage: BatchUsage {
            prompt_tokens: toks,
            completion_tokens: 0,
            total_tokens: toks,
        },
    };
    Ok((serde_json::to_value(resp)?, toks))
}


use super::*;
use prism_engine::frontend::{ParsedStreamDelta, ParsedToolCall, ParsedToolFunction};

#[test]
fn responses_stream_accumulator_aligns_empty_message_and_isolates_split_message_and_reasoning_blocks()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. Reasoning-only stream without text or tool_calls still emits empty Message item.
    let mut acc_reasoning = ResponsesStreamAccumulator::new("msg-init-1".to_owned());
    let mut evs_reasoning = Vec::new();
    assert!(acc_reasoning.push_delta(
        ParsedStreamDelta {
            reasoning_content: "thinking only".to_owned(),
            ..Default::default()
        },
        &mut |ev| {
            if let Ok(v) = serde_json::to_value(ev) {
                evs_reasoning.push(v);
            }
            true
        },
    ));
    acc_reasoning.finish(&mut |ev| {
        if let Ok(v) = serde_json::to_value(ev) {
            evs_reasoning.push(v);
        }
        true
    });
    assert_eq!(acc_reasoning.finalized_output.len(), 2);
    assert!(matches!(
        acc_reasoning.finalized_output[0],
        ResponsesOutputItem::Reasoning { .. }
    ));
    match &acc_reasoning.finalized_output[1] {
        ResponsesOutputItem::Message { id, content, .. } => {
            assert_eq!(id, "msg-init-1");
            assert_eq!(content.len(), 1);
            assert_eq!(content[0].text, "");
        }
        other => return Err(format!("expected trailing empty Message, got {other:?}").into()),
    }

    // 2. Text -> ToolCall -> Text assigns distinct IDs and does not concatenate prior block text.
    let mut acc_split = ResponsesStreamAccumulator::new("msg-first".to_owned());
    let mut evs_split = Vec::new();
    let mut collect = |ev: &ResponsesStreamEvent| -> bool {
        if let Ok(v) = serde_json::to_value(ev) {
            evs_split.push(v);
        }
        true
    };
    assert!(acc_split.push_delta(
        ParsedStreamDelta {
            content: "alpha".to_owned(),
            ..Default::default()
        },
        &mut collect,
    ));
    assert!(acc_split.push_delta(
        ParsedStreamDelta {
            tool_calls: vec![ParsedToolCall {
                index: 0,
                id: "call_1".to_owned(),
                kind: "function",
                function: ParsedToolFunction {
                    name: "ping".to_owned(),
                    arguments: "{}".to_owned(),
                },
            }],
            ..Default::default()
        },
        &mut collect,
    ));
    assert!(acc_split.push_delta(
        ParsedStreamDelta {
            content: "beta".to_owned(),
            ..Default::default()
        },
        &mut collect,
    ));
    acc_split.finish(&mut collect);

    assert_eq!(acc_split.full_content, "alphabeta");
    assert_eq!(acc_split.finalized_output.len(), 3);
    let (id1, text1) = match &acc_split.finalized_output[0] {
        ResponsesOutputItem::Message { id, content, .. } => {
            (id.clone(), content[0].text.clone())
        }
        other => return Err(format!("expected first Message, got {other:?}").into()),
    };
    let (id2, text2) = match &acc_split.finalized_output[2] {
        ResponsesOutputItem::Message { id, content, .. } => {
            (id.clone(), content[0].text.clone())
        }
        other => return Err(format!("expected second Message, got {other:?}").into()),
    };
    assert_eq!(id1, "msg-first");
    assert_ne!(id1, id2);
    assert_eq!(text1, "alpha");
    assert_eq!(text2, "beta");

    // 3. Reasoning -> ToolCall -> Reasoning generates distinct reasoning item IDs and isolates summaries.
    let mut acc_rs = ResponsesStreamAccumulator::new("msg-rs".to_owned());
    let mut evs_rs = Vec::new();
    let mut collect_rs = |ev: &ResponsesStreamEvent| -> bool {
        if let Ok(v) = serde_json::to_value(ev) {
            evs_rs.push(v);
        }
        true
    };
    assert!(acc_rs.push_delta(
        ParsedStreamDelta {
            reasoning_content: "step one".to_owned(),
            ..Default::default()
        },
        &mut collect_rs,
    ));
    assert!(acc_rs.push_delta(
        ParsedStreamDelta {
            tool_calls: vec![ParsedToolCall {
                index: 0,
                id: "call_r1".to_owned(),
                kind: "function",
                function: ParsedToolFunction {
                    name: "lookup".to_owned(),
                    arguments: "{}".to_owned(),
                },
            }],
            ..Default::default()
        },
        &mut collect_rs,
    ));
    assert!(acc_rs.push_delta(
        ParsedStreamDelta {
            reasoning_content: "step two".to_owned(),
            ..Default::default()
        },
        &mut collect_rs,
    ));
    acc_rs.finish(&mut collect_rs);

    assert_eq!(acc_rs.full_reasoning, "step onestep two");
    assert_eq!(acc_rs.finalized_output.len(), 3);
    let (rid1, rsum1) = match &acc_rs.finalized_output[0] {
        ResponsesOutputItem::Reasoning { id, summary, .. } => {
            (id.clone(), summary[0].text.clone())
        }
        other => return Err(format!("expected first Reasoning, got {other:?}").into()),
    };
    let (rid2, rsum2) = match &acc_rs.finalized_output[2] {
        ResponsesOutputItem::Reasoning { id, summary, .. } => {
            (id.clone(), summary[0].text.clone())
        }
        other => return Err(format!("expected second Reasoning, got {other:?}").into()),
    };
    assert_ne!(rid1, rid2);
    assert_eq!(rsum1, "step one");
    assert_eq!(rsum2, "step two");
    Ok(())
}

use super::*;
use crate::app::dispatch::fallback_flatten_structured_tools;
use prism_engine::frontend::ChatTemplateRenderer;

fn convert_content(role: &str, content: AnthropicMessageContentIn) -> (Vec<StructuredChatMessage>, Vec<MediaAttachment>) {
    let mut msgs = Vec::new();
    let mut media = Vec::new();
    push_anthropic_message_structured(
        AnthropicMessageIn {
            role: role.to_owned(),
            content,
        },
        &mut msgs,
        &mut media,
    );
    (msgs, media)
}

#[test]
fn anthropic_content_extracts_base64_and_url_media_attachments()
-> Result<(), Box<dyn std::error::Error>> {
    let json = r#"[
        {"type":"text","text":"inspect"},
        {"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},
        {"type":"image","source":{"type":"url","url":"data:image/jpeg;base64,BBBB"}}
    ]"#;
    let content: AnthropicMessageContentIn = serde_json::from_str(json)?;
    let (msgs, media) = convert_content("user", content);
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0].content, "inspect\n<|image_pad|>\n<|image_pad|>");
    assert_eq!(media.len(), 2);
    assert_eq!(
        media[0],
        MediaAttachment::from_base64(MediaKind::Image, "image/png", "AAAA")
    );
    assert_eq!(
        media[1],
        MediaAttachment::from_image_uri("data:image/jpeg;base64,BBBB")
    );
    Ok(())
}

#[test]
fn anthropic_tool_result_splits_into_tool_messages_and_parses_nested_images()
-> Result<(), Box<dyn std::error::Error>> {
    let json = r#"[
        {
            "type":"tool_result",
            "tool_use_id":"toolu_abc",
            "content":[
                {"type":"text","text":"screen:"},
                {"type":"image","source":{"type":"base64","media_type":"image/png","data":"CCCC"}},
                {"type":"tool_result","content":[{"type":"image","source":{"type":"url","url":"data:image/webp;base64,DDDD"}}]},
                {"ok":true}
            ]
        }
    ]"#;
    let content: AnthropicMessageContentIn = serde_json::from_str(json)?;
    let (msgs, media) = convert_content("user", content);
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0].role, "tool");
    assert_eq!(msgs[0].tool_call_id.as_deref(), Some("toolu_abc"));
    assert_eq!(
        msgs[0].content,
        "screen:\n<|image_pad|>\n<|image_pad|>\n{\"ok\":true}"
    );
    assert_eq!(media.len(), 2);
    assert_eq!(
        media[0],
        MediaAttachment::from_base64(MediaKind::Image, "image/png", "CCCC")
    );
    assert_eq!(
        media[1],
        MediaAttachment::from_image_uri("data:image/webp;base64,DDDD")
    );
    Ok(())
}

#[test]
fn anthropic_tool_use_escapes_special_characters_when_flattened()
-> Result<(), Box<dyn std::error::Error>> {
    let json = r#"[
        {
            "type":"tool_use",
            "id":"toolu_quote",
            "name":"quote\"\\name",
            "input":{"cmd":"echo \"hi\"\nnext"}
        }
    ]"#;
    let content: AnthropicMessageContentIn = serde_json::from_str(json)?;
    let (mut msgs, _) = convert_content("assistant", content);
    assert_eq!(msgs.len(), 1);
    let calls = msgs[0].tool_calls.as_ref().ok_or("missing structured tool_calls")?;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["id"].as_str(), Some("toolu_quote"));
    assert_eq!(calls[0]["type"].as_str(), Some("function"));
    assert_eq!(calls[0]["function"]["name"].as_str(), Some("quote\"\\name"));

    fallback_flatten_structured_tools(&mut msgs);
    let inner = msgs[0]
        .content
        .strip_prefix("<tool_call>")
        .and_then(|s| s.strip_suffix("</tool_call>"))
        .ok_or("missing tool_call tags")?;
    let parsed: serde_json::Value = serde_json::from_str(inner)?;
    assert_eq!(parsed["name"].as_str(), Some("quote\"\\name"));
    assert_eq!(parsed["arguments"]["cmd"].as_str(), Some("echo \"hi\"\nnext"));
    Ok(())
}

#[test]
fn anthropic_multiturn_tool_use_and_tool_result_render_structured_minijinja()
-> Result<(), Box<dyn std::error::Error>> {
    let req: AnthropicMessagesRequest = serde_json::from_str(
        r#"{
            "model": "qwen3",
            "tools": [{"name": "get_weather", "description": "Get weather", "input_schema": {"type": "object"}}],
            "messages": [
                {"role": "user", "content": "Weather in SF?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "check sf", "signature": "sig"},
                        {"type": "text", "text": "Checking..."},
                        {"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {"city": "SF"}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_01", "content": "{\"temp\":22}"},
                        {"type": "text", "text": "Summarize"}
                    ]
                }
            ]
        }"#,
    )?;
    let tools_json = anthropic_tools_to_openai_json(&req.tools);
    let parsed = parse_anthropic_body(req, None);
    assert_eq!(parsed.user_messages.len(), 4);
    assert_eq!(parsed.user_messages[0].role, "user");
    assert_eq!(parsed.user_messages[1].role, "assistant");
    assert_eq!(parsed.user_messages[1].reasoning_content.as_deref(), Some("check sf"));
    assert_eq!(parsed.user_messages[1].content, "Checking...");
    assert!(parsed.user_messages[1].tool_calls.is_some());
    assert_eq!(parsed.user_messages[2].role, "tool");
    assert_eq!(parsed.user_messages[2].tool_call_id.as_deref(), Some("toolu_01"));
    assert_eq!(parsed.user_messages[2].content, "{\"temp\":22}");
    assert_eq!(parsed.user_messages[3].role, "user");
    assert_eq!(parsed.user_messages[3].content, "Summarize");

    let tpl = concat!(
        "{% for m in messages %}",
        "[{{ m.role }}]",
        "{% if m.tool_call_id is defined %}(id={{ m.tool_call_id }}){% endif %}",
        "{% if m.reasoning_content is defined %}<think>{{ m.reasoning_content }}</think>{% endif %}",
        "{{ m.content }}",
        "{% if m.tool_calls is defined %}<calls>{{ m.tool_calls[0].id }}:{{ m.tool_calls[0].function.name }}:{{ m.tool_calls[0].function.arguments }}</calls>{% endif %}",
        "\n{% endfor %}",
    );
    let renderer = ChatTemplateRenderer::from_template_str(tpl);
    let rendered = renderer.render_structured_messages(&parsed.user_messages, Some(&tools_json), None);
    assert!(rendered.contains("[assistant]<think>check sf</think>Checking...<calls>toolu_01:get_weather:{\"city\":\"SF\"}</calls>"), "got: {rendered}");
    assert!(rendered.contains("[tool](id=toolu_01){\"temp\":22}"), "got: {rendered}");
    assert!(rendered.contains("[user]Summarize"), "got: {rendered}");
    Ok(())
}

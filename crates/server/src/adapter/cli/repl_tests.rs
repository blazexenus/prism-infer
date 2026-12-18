use super::*;

#[test]
fn save_command_exports_markdown_and_json_cleanly() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let history = vec![
        RecordedTurn {
            message: RichClientChatMessage::text("user", "Hello!"),
            reasoning_content: None,
        },
        RecordedTurn {
            message: RichClientChatMessage::text("assistant", "Hi there."),
            reasoning_content: Some("greet politely".to_owned()),
        },
    ];

    let md_path = tmp.path().join("exports").join("chat.md");
    let (md_fmt, md_cnt) =
        export_chat_history(&md_path, "qwen3-8b", Some("Be concise."), &history)?;
    assert_eq!(md_fmt, SaveFormat::Markdown);
    assert_eq!(md_cnt, 2);
    let md_raw = std::fs::read_to_string(&md_path)?;
    assert!(md_raw.contains("# Prism Chat Session"));
    assert!(md_raw.contains("Be concise."));
    assert!(md_raw.contains("greet politely"));
    assert!(md_raw.contains("Hi there."));

    let json_path = tmp.path().join("exports").join("chat.json");
    let (json_fmt, json_cnt) =
        export_chat_history(&json_path, "qwen3-8b", Some("Be concise."), &history)?;
    assert_eq!(json_fmt, SaveFormat::Json);
    assert_eq!(json_cnt, 2);
    let parsed: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path)?)?;
    assert_eq!(parsed["model"], "qwen3-8b");
    assert_eq!(parsed["turns"], 1);
    assert_eq!(parsed["messages"][1]["reasoning_content"], "greet politely");
    Ok(())
}

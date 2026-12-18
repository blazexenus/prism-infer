//! `llguidance` grammar construction for `tool_choice` (`required` / named function)
//! integrated with two-phase `<think>` delayed activation.

use llguidance::api::{GrammarWithLexer, TopLevelGrammar};
use serde_json::{Map, Value};

use crate::error::InferError;

use super::{ResponseFormatDto, StructuredGrammarPlan};

const TOOL_CALL_PARALLEL_LARK_GRAMMAR: &str = concat!(
    "start: WS? tool_call (WS? tool_call)* WS?\n",
    "tool_call: \"<tool_call>\" WS? @tool_payload WS? \"</tool_call>\"\n",
    "WS: /[ \\t\\r\\n]{1,4}/\n",
);

const TOOL_CALL_SINGLE_LARK_GRAMMAR: &str = concat!(
    "start: WS? tool_call WS?\n",
    "tool_call: \"<tool_call>\" WS? @tool_payload WS? \"</tool_call>\"\n",
    "WS: /[ \\t\\r\\n]{1,4}/\n",
);

/// Returns the Lark wrapper grammar for `<tool_call>` decoding with parallel or single-call enforcement.
#[must_use]
pub const fn build_tool_call_lark_grammar(allow_parallel: bool) -> &'static str {
    if allow_parallel {
        TOOL_CALL_PARALLEL_LARK_GRAMMAR
    } else {
        TOOL_CALL_SINGLE_LARK_GRAMMAR
    }
}

/// Strongly typed `tool_choice` constraint for constrained tool-call decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolChoiceConstraint<'a> {
    Auto,
    None,
    Required,
    Named(&'a str),
}

impl StructuredGrammarPlan {
    /// Builds a `StructuredGrammarPlan` constraining assistant output to `<tool_call>{...}</tool_call>`
    /// when `tool_choice` is [`ToolChoiceConstraint::Required`] or [`ToolChoiceConstraint::Named`],
    /// linked with two-phase `<think>` activation via `explicit_thinking`.
    pub fn from_tool_choice(
        tool_choice: Option<ToolChoiceConstraint<'_>>,
        tools: &[Value],
        explicit_thinking: Option<bool>,
    ) -> Result<Option<Self>, InferError> {
        Self::from_tool_choice_with_parallel(tool_choice, tools, explicit_thinking, true)
    }

    /// Builds a `StructuredGrammarPlan` constraining assistant output to `<tool_call>{...}</tool_call>`,
    /// permitting either parallel calls (`allow_parallel = true`) or strictly a single call (`false`).
    pub fn from_tool_choice_with_parallel(
        tool_choice: Option<ToolChoiceConstraint<'_>>,
        tools: &[Value],
        explicit_thinking: Option<bool>,
        allow_parallel: bool,
    ) -> Result<Option<Self>, InferError> {
        let Some(choice) = tool_choice else {
            return Ok(None);
        };
        let payload_schema = match choice {
            ToolChoiceConstraint::Auto | ToolChoiceConstraint::None => return Ok(None),
            ToolChoiceConstraint::Required => build_required_tool_payload_schema(tools)?,
            ToolChoiceConstraint::Named(name) => build_named_tool_payload_schema(tools, name)?,
        };

        let mut root =
            GrammarWithLexer::from_lark(build_tool_call_lark_grammar(allow_parallel).to_owned());
        root.name = Some("root".to_owned());
        let mut payload = GrammarWithLexer::from_json_schema(payload_schema);
        payload.name = Some("tool_payload".to_owned());

        let grammar = TopLevelGrammar {
            grammars: vec![root, payload],
            max_tokens: None,
        };
        serde_json::to_string(&grammar).map_err(|e| {
            InferError::InvalidRequest(format!("invalid llguidance tool_choice grammar: {e}"))
        })?;

        let delay_until_think_close = matches!(explicit_thinking, Some(true));
        let auto_disable_thinking = !delay_until_think_close;
        Ok(Some(Self {
            grammar,
            delay_until_think_close,
            auto_disable_thinking,
        }))
    }

    /// Resolves a unified `StructuredGrammarPlan` from `response_format` and `tool_choice`.
    pub fn from_request_with_tool_choice(
        response_format: Option<&ResponseFormatDto>,
        tool_choice: Option<ToolChoiceConstraint<'_>>,
        tools: &[Value],
        explicit_thinking: Option<bool>,
    ) -> Result<Option<Self>, InferError> {
        Self::from_request_with_tool_choice_with_parallel(
            response_format,
            tool_choice,
            tools,
            explicit_thinking,
            true,
        )
    }

    /// Resolves a unified `StructuredGrammarPlan` from `response_format`, `tool_choice`, and `allow_parallel`.
    pub fn from_request_with_tool_choice_with_parallel(
        response_format: Option<&ResponseFormatDto>,
        tool_choice: Option<ToolChoiceConstraint<'_>>,
        tools: &[Value],
        explicit_thinking: Option<bool>,
        allow_parallel: bool,
    ) -> Result<Option<Self>, InferError> {
        match tool_choice {
            None | Some(ToolChoiceConstraint::Auto | ToolChoiceConstraint::None) => {
                Self::from_request(response_format, explicit_thinking)
            }
            Some(ToolChoiceConstraint::Required | ToolChoiceConstraint::Named(_)) => {
                if let Some(rf) = response_format
                    && Self::from_request(Some(rf), explicit_thinking)?.is_some()
                {
                    return Err(InferError::InvalidRequest(
                        "response_format cannot be combined with required or named tool_choice"
                            .to_owned(),
                    ));
                }
                Self::from_tool_choice_with_parallel(
                    tool_choice,
                    tools,
                    explicit_thinking,
                    allow_parallel,
                )
            }
        }
    }
}

fn build_required_tool_payload_schema(tools: &[Value]) -> Result<Value, InferError> {
    if tools.is_empty() {
        return Err(InferError::InvalidRequest(
            "tool_choice='required' requires non-empty tools".to_owned(),
        ));
    }
    let mut defs = Map::new();
    let mut legacy_defs = Map::new();
    let mut variants = Vec::with_capacity(tools.len());
    for tool in tools {
        let (name, params) = extract_tool_name_and_params(tool)?;
        variants.push(Value::Object(build_single_call_schema(
            name,
            params,
            &mut defs,
            &mut legacy_defs,
        )));
    }
    let mut root = if variants.len() == 1 {
        match variants.into_iter().next() {
            Some(Value::Object(obj)) => obj,
            _ => return Err(InferError::InvalidRequest("missing tool variant".to_owned())),
        }
    } else {
        let mut obj = Map::new();
        obj.insert("anyOf".to_owned(), Value::Array(variants));
        obj
    };
    attach_defs_and_guidance(&mut root, defs, legacy_defs);
    Ok(Value::Object(root))
}

fn build_named_tool_payload_schema(
    tools: &[Value],
    target_name: &str,
) -> Result<Value, InferError> {
    let trimmed = target_name.trim();
    if trimmed.is_empty() {
        return Err(InferError::InvalidRequest(
            "tool_choice function name must not be empty".to_owned(),
        ));
    }
    if tools.is_empty() {
        return Err(InferError::InvalidRequest(format!(
            "tool_choice function '{trimmed}' requires non-empty tools"
        )));
    }
    for tool in tools {
        let (name, params) = extract_tool_name_and_params(tool)?;
        if name == trimmed {
            let mut defs = Map::new();
            let mut legacy_defs = Map::new();
            let mut root = build_single_call_schema(name, params, &mut defs, &mut legacy_defs);
            attach_defs_and_guidance(&mut root, defs, legacy_defs);
            return Ok(Value::Object(root));
        }
    }
    Err(InferError::InvalidRequest(format!(
        "tool_choice function '{trimmed}' not found in tools"
    )))
}

fn extract_tool_name_and_params(tool: &Value) -> Result<(&str, Value), InferError> {
    let func = tool.get("function").unwrap_or(tool);
    let name = func
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            InferError::InvalidRequest(
                "each tool definition must include a non-empty function name".to_owned(),
            )
        })?;
    let params = match func.get("parameters") {
        Some(Value::Object(map)) => Value::Object(map.clone()),
        Some(Value::Null) | None => {
            let mut obj = Map::new();
            obj.insert("type".to_owned(), Value::String("object".to_owned()));
            Value::Object(obj)
        }
        Some(_) => {
            return Err(InferError::InvalidRequest(format!(
                "tool '{name}' parameters must be a JSON object"
            )));
        }
    };
    Ok((name, params))
}

fn build_single_call_schema(
    name: &str,
    mut params: Value,
    hoisted_defs: &mut Map<String, Value>,
    hoisted_legacy_defs: &mut Map<String, Value>,
) -> Map<String, Value> {
    if let Some(obj) = params.as_object_mut() {
        if let Some(Value::Object(d)) = obj.remove("$defs") {
            hoisted_defs.extend(d);
        }
        if let Some(Value::Object(d)) = obj.remove("definitions") {
            hoisted_legacy_defs.extend(d);
        }
    }
    let mut name_schema = Map::new();
    name_schema.insert("const".to_owned(), Value::String(name.to_owned()));

    let mut props = Map::new();
    props.insert("name".to_owned(), Value::Object(name_schema));
    props.insert("arguments".to_owned(), params);

    let mut call = Map::new();
    call.insert("type".to_owned(), Value::String("object".to_owned()));
    call.insert("properties".to_owned(), Value::Object(props));
    call.insert(
        "required".to_owned(),
        Value::Array(vec![
            Value::String("name".to_owned()),
            Value::String("arguments".to_owned()),
        ]),
    );
    call.insert("additionalProperties".to_owned(), Value::Bool(false));
    call
}

fn attach_defs_and_guidance(
    root: &mut Map<String, Value>,
    defs: Map<String, Value>,
    legacy_defs: Map<String, Value>,
) {
    if !defs.is_empty() {
        root.insert("$defs".to_owned(), Value::Object(defs));
    }
    if !legacy_defs.is_empty() {
        root.insert("definitions".to_owned(), Value::Object(legacy_defs));
    }
    if !root.contains_key("x-guidance") {
        let mut xg = Map::new();
        xg.insert("whitespace_flexible".to_owned(), Value::Bool(false));
        root.insert("x-guidance".to_owned(), Value::Object(xg));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use llguidance::toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};
    use llguidance::{Matcher, ParserFactory};
    use serde_json::{Map, Value};

    use super::{ResponseFormatDto, StructuredGrammarPlan, ToolChoiceConstraint};

    struct ByteTokEnv {
        trie: TokTrie,
    }

    impl ByteTokEnv {
        fn build_tok_env() -> TokEnv {
            let mut words: Vec<Vec<u8>> = (0u8..=255).map(|b| vec![b]).collect();
            let eos = words.len() as TokenId;
            let mut eos_word = b"<|eos|>".to_vec();
            eos_word.insert(0, TokTrie::SPECIAL_TOKEN_MARKER);
            words.push(eos_word);
            let info = TokRxInfo::new(words.len() as u32, eos);
            Arc::new(Self {
                trie: TokTrie::from(&info, &words),
            })
        }
    }

    impl TokenizerEnv for ByteTokEnv {
        fn tok_trie(&self) -> &TokTrie {
            &self.trie
        }

        fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
            s.iter().map(|&b| TokenId::from(b)).collect()
        }

        fn tokenize_is_canonical(&self) -> bool {
            true
        }
    }

    fn accepts_text(factory: &ParserFactory, plan: &StructuredGrammarPlan, text: &str) -> bool {
        let mut matcher = Matcher::new(factory.create_parser(plan.grammar.clone()));
        if matcher.get_error().is_some() {
            return false;
        }
        let tokens: Vec<TokenId> = text.as_bytes().iter().map(|&b| TokenId::from(b)).collect();
        let Ok(consumed) = matcher.try_consume_tokens(&tokens) else {
            return false;
        };
        if consumed != tokens.len() {
            return false;
        }
        matcher.is_accepting().unwrap_or(false)
    }

    fn make_tool_def(name: &str, prop_name: &str, required: bool) -> Value {
        let mut prop_type = Map::new();
        prop_type.insert("type".to_owned(), Value::String("string".to_owned()));
        let mut props = Map::new();
        props.insert(prop_name.to_owned(), Value::Object(prop_type));

        let mut params = Map::new();
        params.insert("type".to_owned(), Value::String("object".to_owned()));
        params.insert("properties".to_owned(), Value::Object(props));
        if required {
            params.insert(
                "required".to_owned(),
                Value::Array(vec![Value::String(prop_name.to_owned())]),
            );
        }

        let mut func = Map::new();
        func.insert("name".to_owned(), Value::String(name.to_owned()));
        func.insert("parameters".to_owned(), Value::Object(params));

        let mut tool = Map::new();
        tool.insert("type".to_owned(), Value::String("function".to_owned()));
        tool.insert("function".to_owned(), Value::Object(func));
        Value::Object(tool)
    }

    #[test]
    fn tool_choice_builds_required_and_named_plans_with_think_linkage() {
        let tools = vec![
            make_tool_def("get_weather", "city", true),
            make_tool_def("get_time", "tz", false),
        ];

        assert!(
            StructuredGrammarPlan::from_tool_choice(
                Some(ToolChoiceConstraint::Auto),
                &tools,
                None,
            )
            .unwrap_or_else(|e| panic!("{e}"))
            .is_none()
        );
        assert!(
            StructuredGrammarPlan::from_tool_choice(
                Some(ToolChoiceConstraint::None),
                &tools,
                None,
            )
            .unwrap_or_else(|e| panic!("{e}"))
            .is_none()
        );

        let req_plan = StructuredGrammarPlan::from_tool_choice(
            Some(ToolChoiceConstraint::Required),
            &tools,
            None,
        )
        .unwrap_or_else(|e| panic!("{e}"))
        .unwrap_or_else(|| panic!("expected required tool plan"));
        assert!(req_plan.auto_disable_thinking);
        assert!(!req_plan.delay_until_think_close);
        assert_eq!(req_plan.grammar.grammars.len(), 2);

        let named_think = StructuredGrammarPlan::from_request_with_tool_choice(
            None,
            Some(ToolChoiceConstraint::Named("get_time")),
            &tools,
            Some(true),
        )
        .unwrap_or_else(|e| panic!("{e}"))
        .unwrap_or_else(|| panic!("expected named tool plan"));
        assert!(named_think.delay_until_think_close);
        assert!(!named_think.auto_disable_thinking);

        let tok_env = ByteTokEnv::build_tok_env();
        let factory = ParserFactory::new_simple(&tok_env)
            .unwrap_or_else(|e| panic!("ParserFactory::new_simple failed: {e}"));
        assert!(accepts_text(
            &factory,
            &req_plan,
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"NYC\"}}</tool_call>",
        ));
        assert!(accepts_text(
            &factory,
            &req_plan,
            "\n\n<tool_call>{\"name\":\"get_time\",\"arguments\":{\"tz\":\"UTC\"}}</tool_call>",
        ));
        assert!(!accepts_text(&factory, &req_plan, "plain prose answer"));
        assert!(accepts_text(
            &factory,
            &named_think,
            "\n<tool_call>{\"name\":\"get_time\",\"arguments\":{\"tz\":\"UTC\"}}</tool_call>",
        ));
        assert!(!accepts_text(
            &factory,
            &named_think,
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"NYC\"}}</tool_call>",
        ));

        assert!(
            StructuredGrammarPlan::from_tool_choice(
                Some(ToolChoiceConstraint::Required),
                &[],
                None,
            )
            .is_err()
        );
        assert!(
            StructuredGrammarPlan::from_tool_choice(
                Some(ToolChoiceConstraint::Named("missing")),
                &tools,
                None,
            )
            .is_err()
        );

        let json_rf = ResponseFormatDto {
            kind: "json_object".to_owned(),
            json_schema: None,
        };
        assert!(
            StructuredGrammarPlan::from_request_with_tool_choice(
                Some(&json_rf),
                Some(ToolChoiceConstraint::Required),
                &tools,
                None,
            )
            .is_err()
        );
        let text_rf = ResponseFormatDto {
            kind: "text".to_owned(),
            json_schema: None,
        };
        assert!(
            StructuredGrammarPlan::from_request_with_tool_choice(
                Some(&text_rf),
                Some(ToolChoiceConstraint::Named("get_weather")),
                &tools,
                Some(false),
            )
            .unwrap_or_else(|e| panic!("{e}"))
            .is_some()
        );
    }
    #[test]
    fn single_tool_grammar_rejects_parallel_tool_calls_when_disallowed() {
        let tools = vec![
            make_tool_def("get_weather", "city", true),
            make_tool_def("get_time", "tz", false),
        ];
        let tok_env = ByteTokEnv::build_tok_env();
        let factory = ParserFactory::new_simple(&tok_env)
            .unwrap_or_else(|e| panic!("ParserFactory::new_simple failed: {e}"));

        let single_plan = StructuredGrammarPlan::from_tool_choice_with_parallel(
            Some(ToolChoiceConstraint::Required),
            &tools,
            None,
            false,
        )
        .unwrap_or_else(|e| panic!("{e}"))
        .unwrap_or_else(|| panic!("expected single tool plan"));

        let parallel_plan = StructuredGrammarPlan::from_tool_choice_with_parallel(
            Some(ToolChoiceConstraint::Required),
            &tools,
            None,
            true,
        )
        .unwrap_or_else(|e| panic!("{e}"))
        .unwrap_or_else(|| panic!("expected parallel tool plan"));

        let one_call = "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"NYC\"}}</tool_call>";
        let two_calls = "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"NYC\"}}</tool_call>\n<tool_call>{\"name\":\"get_time\",\"arguments\":{\"tz\":\"UTC\"}}</tool_call>";

        assert!(accepts_text(&factory, &single_plan, one_call));
        assert!(!accepts_text(&factory, &single_plan, two_calls));
        assert!(accepts_text(&factory, &parallel_plan, one_call));
        assert!(accepts_text(&factory, &parallel_plan, two_calls));
    }
}

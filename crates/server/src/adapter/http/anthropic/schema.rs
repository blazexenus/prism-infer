//! Strongly typed Anthropic Messages API `tool_choice` and `thinking` request contracts.

use prism_engine::error::InferError;
use prism_engine::frontend::ToolChoiceConstraint;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "snake_case")]
pub(crate) enum AnthropicToolChoiceString {
    Auto,
    Any,
    None,
    Required,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum AnthropicToolChoiceObject {
    Auto {
        #[serde(default)]
        disable_parallel_tool_use: Option<bool>,
    },
    Any {
        #[serde(default)]
        disable_parallel_tool_use: Option<bool>,
    },
    Required {
        #[serde(default)]
        disable_parallel_tool_use: Option<bool>,
    },
    None {},
    Tool {
        name: String,
        #[serde(default)]
        disable_parallel_tool_use: Option<bool>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(untagged)]
pub(crate) enum AnthropicToolChoice {
    Object(AnthropicToolChoiceObject),
    String(AnthropicToolChoiceString),
}

impl AnthropicToolChoice {
    pub(crate) fn as_constraint(&self) -> ToolChoiceConstraint<'_> {
        match self {
            Self::String(AnthropicToolChoiceString::Auto)
            | Self::Object(AnthropicToolChoiceObject::Auto { .. }) => ToolChoiceConstraint::Auto,
            Self::String(AnthropicToolChoiceString::None)
            | Self::Object(AnthropicToolChoiceObject::None {}) => ToolChoiceConstraint::None,
            Self::String(AnthropicToolChoiceString::Any | AnthropicToolChoiceString::Required)
            | Self::Object(
                AnthropicToolChoiceObject::Any { .. } | AnthropicToolChoiceObject::Required { .. },
            ) => ToolChoiceConstraint::Required,
            Self::Object(AnthropicToolChoiceObject::Tool { name, .. }) => {
                ToolChoiceConstraint::Named(name.as_str())
            }
        }
    }

    pub(crate) const fn is_none(&self) -> bool {
        matches!(
            self,
            Self::String(AnthropicToolChoiceString::None)
                | Self::Object(AnthropicToolChoiceObject::None {})
        )
    }

    pub(crate) const fn allow_parallel_tool_use(&self) -> bool {
        !matches!(
            self,
            Self::Object(
                AnthropicToolChoiceObject::Auto {
                    disable_parallel_tool_use: Some(true),
                } | AnthropicToolChoiceObject::Any {
                    disable_parallel_tool_use: Some(true),
                } | AnthropicToolChoiceObject::Required {
                    disable_parallel_tool_use: Some(true),
                } | AnthropicToolChoiceObject::Tool {
                    disable_parallel_tool_use: Some(true),
                    ..
                }
            )
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum AnthropicThinkingConfig {
    Enabled {
        #[serde(default)]
        budget_tokens: Option<usize>,
    },
    Disabled {},
}

impl AnthropicThinkingConfig {
    pub(crate) fn resolve(self) -> Result<(bool, Option<usize>), InferError> {
        match self {
            Self::Enabled { budget_tokens } => {
                if budget_tokens == Some(0) {
                    return Err(InferError::InvalidRequest(
                        "thinking.budget_tokens must be greater than 0 when thinking.type='enabled'"
                            .to_owned(),
                    ));
                }
                Ok((true, budget_tokens))
            }
            Self::Disabled {} => Ok((false, None)),
        }
    }
}

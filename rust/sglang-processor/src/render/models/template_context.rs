//! Shared Jinja template context, kwargs validation, and message helpers for
//! model-specific renderers around Dynamo's formatters.

use std::collections::HashMap;

use dynamo_renderer::OAIChatLikeRequest;
use serde_json::Value;

use super::ModelReasoningHooks;
use super::pydantic_dump::normalize_tools;
use crate::py::py_truthy;
use crate::render::RenderError;
use crate::render::template::{ChatInput, template_reasoning_args};

/// `apply_chat_template` arguments SGLang passes itself: as kwargs they fail the
/// render with 400 (Python `ValueError` / `TypeError`).
const RESERVED_KWARGS: &[&str] = &[
    "add_generation_prompt",
    "conversation",
    "messages",
    "return_dict",
    "tokenize",
    "tools",
];

/// `apply_chat_template` args that trigger Python tokenization/template overrides
/// or require Python fallback when present in `kwargs`.
const TOKENIZATION_KWARGS: &[&str] = &[
    "truncation",
    "max_length",
    "padding",
    "return_tensors",
    "tokenizer_kwargs",
];

/// Dynamo's own template context, which `chat_template_kwargs` cannot override
/// as they override `apply_chat_template`'s special tokens in Python.
const CONTEXT_TOKENS: &[&str] = &["bos_token", "eos_token", "unk_token"];

/// Validate `chat_template_kwargs` against `apply_chat_template`'s reserved kwargs,
/// `continue_final_message` / `return_assistant_tokens_mask`, `documents`,
/// template/tokenization override kwargs, and optional context tokens. Returns
/// whether `continue_final_message` was truthy in `kwargs`.
pub(in crate::render) fn validate_jinja_kwargs(
    request: &Value,
    kwargs: &mut HashMap<String, Value>,
    add_generation_prompt: bool,
    check_tokenization_kwargs: bool,
    reject_context_tokens: bool,
) -> Result<bool, RenderError> {
    if request["chat_template_kwargs"]
        .as_object()
        .is_some_and(|own| own.contains_key("chat_template"))
    {
        return Err(RenderError::Failed(
            "Request-supplied chat_template is not allowed.".into(),
        ));
    }
    if let Some(key) = RESERVED_KWARGS
        .iter()
        .find(|key| kwargs.contains_key(**key))
    {
        return Err(RenderError::Failed(format!("chat_template_kwargs.{key}")));
    }
    let continuation = kwargs
        .remove("continue_final_message")
        .is_some_and(|value| py_truthy(&value));
    let mask = kwargs
        .remove("return_assistant_tokens_mask")
        .is_some_and(|value| py_truthy(&value));
    if continuation && (add_generation_prompt || mask) {
        return Err(RenderError::Failed(
            "continue_final_message is incompatible with add_generation_prompt or an assistant mask"
                .into(),
        ));
    }
    if mask {
        return Err(RenderError::Failed(
            "return_assistant_tokens_mask requires return_dict=True".into(),
        ));
    }
    // `render_jinja_template` raises unless `documents` iterates as dicts.
    if !valid_documents(kwargs.get("documents").unwrap_or(&Value::Null)) {
        return Err(RenderError::Failed(
            "chat_template_kwargs.documents must iterate as objects".into(),
        ));
    }
    if kwargs.contains_key("chat_template") {
        return Err(RenderError::Declined(
            "chat_template_kwargs.chat_template".into(),
        ));
    }
    if check_tokenization_kwargs
        && let Some(key) = TOKENIZATION_KWARGS
            .iter()
            .find(|key| kwargs.contains_key(**key))
    {
        return Err(RenderError::Declined(format!("chat_template_kwargs.{key}")));
    }
    if reject_context_tokens
        && let Some(key) = CONTEXT_TOKENS.iter().find(|key| kwargs.contains_key(**key))
    {
        return Err(RenderError::Declined(format!("chat_template_kwargs.{key}")));
    }
    Ok(continuation)
}

/// The kwargs SGLang's Jinja models render with: request kwargs over request
/// effort, filled in by server defaults, validated via `validate_jinja_kwargs`.
/// Returns `(args, kwargs_continue_final_message)`.
pub(super) fn prepare_model_jinja_args(
    request: &Value,
    defaults: &HashMap<String, Value>,
    input: ChatInput,
    hooks: ModelReasoningHooks,
    reject_context_tokens: bool,
) -> Result<(HashMap<String, Value>, bool), RenderError> {
    let (mut kwargs, effort) = template_reasoning_args(request, defaults, hooks)?;
    let continuation = validate_jinja_kwargs(
        request,
        &mut kwargs,
        input.format().unwrap_or(true),
        input.format().is_some(),
        reject_context_tokens,
    )?;
    if let Some(effort) = effort {
        kwargs.entry("reasoning_effort".into()).or_insert(effort);
    }
    Ok((kwargs, continuation))
}

/// `_process_messages`: the request tools as `Tool.model_dump()` gives them; only
/// the named tool for a named `tool_choice`, and none for `"none"`.
pub(super) fn template_tools(
    request: &Value,
    input: ChatInput,
) -> Result<Option<Vec<Value>>, String> {
    let choice = &request["tool_choice"];
    let Some(tools) = request["tools"]
        .as_array()
        .filter(|tools| !tools.is_empty())
    else {
        return Ok(None);
    };
    if choice == "none" {
        return Ok(None);
    }
    let mut tools = normalize_tools(tools, input)?;
    if choice.is_object() {
        tools.retain(|tool| tool["function"]["name"] == choice["function"]["name"]);
    }
    Ok((!tools.is_empty()).then_some(tools))
}

/// Templates like GLM-5.3 and Qwen3.8 concatenate text parts directly, where
/// Dynamo joins them with newlines.
pub(super) fn join_text_parts(message: &mut Value) {
    if let Some(parts) = message["content"]
        .as_array()
        .filter(|parts| !parts.is_empty() && parts.iter().all(|part| part["type"] == "text"))
    {
        message["content"] = parts
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect::<String>()
            .into();
    }
}

/// `render_jinja_template`: Python iterates `documents` and requires each item
/// to be a dict, so only an empty string or object passes besides a list of objects.
pub(in crate::render) fn valid_documents(documents: &Value) -> bool {
    match documents {
        Value::Null => true,
        Value::Array(items) => items.iter().all(Value::is_object),
        Value::String(text) => text.is_empty(),
        Value::Object(fields) => fields.is_empty(),
        Value::Bool(_) | Value::Number(_) => false,
    }
}

/// Whether `value` holds a negative zero: serde_json reads JSON `-0` as `-0.0`,
/// where the engine's orjson reads the integer `0`.
pub(super) fn has_negative_zero(value: &Value) -> bool {
    match value {
        Value::Number(number) => number
            .as_f64()
            .is_some_and(|f| f == 0.0 && f.is_sign_negative()),
        Value::Array(items) => items.iter().any(has_negative_zero),
        Value::Object(fields) => fields.values().any(has_negative_zero),
        _ => false,
    }
}

/// Whether `value` holds a number Dynamo's serde_json prints unlike Python's
/// `json.dumps`: floats in exponent notation (`1e-06`, `1e+16`), integers
/// beyond 64 bits, and negative zero, which serde_json also reads from `-0`.
pub(super) fn prints_unlike_python(value: &Value) -> bool {
    match value {
        Value::Number(number) => number.as_f64().is_some_and(|f| {
            let positive_zero = f == 0.0 && f.is_sign_positive();
            number.is_f64() && !positive_zero && !(1e-4..1e16).contains(&f.abs())
        }),
        Value::Array(items) => items.iter().any(prints_unlike_python),
        Value::Object(fields) => fields.values().any(prints_unlike_python),
        _ => false,
    }
}

/// Dynamo's HF formatter rewrites message contents (joining text parts or
/// wrapping strings in lists). SGLang has already normalized them, so restore
/// that context immediately before evaluating the template. Generic callers
/// without this private context keep Dynamo's normal rendering path. Returns the
/// context key: `name`, lengthened until the template does not mention it.
pub(crate) fn preserve_messages(config: &mut Value, name: &str) -> String {
    wrap_context(config, name, |key| format!("{{% set messages = {key} %}}"))
}

/// The generic checkpoint context also replaces the three token variables
/// that Dynamo defines even when the tokenizer does not have those tokens.
pub(crate) fn preserve_jinja_context(config: &mut Value) -> String {
    wrap_context(config, "__sglang_chat_context", |key| {
        ["messages", "bos_token", "eos_token", "unk_token"]
            .iter()
            .map(|field| format!("{{% set {field} = {key}.{field} %}}"))
            .collect()
    })
}

fn wrap_context(config: &mut Value, name: &str, bindings: impl FnOnce(&str) -> String) -> String {
    let source = config["chat_template"].as_str().unwrap_or_default();
    let mut context = name.to_owned();
    while source.contains(&context) {
        context.push('_');
    }
    let bindings = bindings(&context);
    if let Some(source) = config["chat_template"].as_str() {
        config["chat_template"] =
            format!("{{% if {context} is defined %}}{bindings}{{% endif +%}}{source}").into();
    }
    context
}

/// The template context SGLang builds, as the request Dynamo renders.
pub(super) struct TemplateRequest {
    pub messages: Vec<Value>,
    pub tools: Option<Vec<Value>>,
    pub args: HashMap<String, Value>,
    pub add_generation_prompt: bool,
}

impl OAIChatLikeRequest for TemplateRequest {
    fn model(&self) -> String {
        String::new()
    }

    fn messages(&self) -> minijinja::Value {
        minijinja::Value::from_serialize(&self.messages)
    }

    fn tools(&self) -> Option<minijinja::Value> {
        self.tools.as_ref().map(minijinja::Value::from_serialize)
    }

    fn should_add_generation_prompt(&self) -> bool {
        self.add_generation_prompt
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
        Some(&self.args)
    }
}

/// The template context SGLang builds, as the request Dynamo renders: the
/// messages travel in `args` under the [`preserve_messages`] /
/// [`preserve_jinja_context`] key, so Dynamo's own `messages`, which the
/// wrapped template replaces, stay empty.
pub(in crate::render) struct PreservedRequest {
    pub tools: Option<Vec<Value>>,
    pub args: HashMap<String, Value>,
    pub add_generation_prompt: bool,
}

impl OAIChatLikeRequest for PreservedRequest {
    fn model(&self) -> String {
        String::new()
    }

    fn messages(&self) -> minijinja::Value {
        minijinja::Value::from(Vec::<minijinja::Value>::new())
    }

    fn tools(&self) -> Option<minijinja::Value> {
        self.tools.as_ref().map(minijinja::Value::from_serialize)
    }

    fn should_add_generation_prompt(&self) -> bool {
        self.add_generation_prompt
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
        Some(&self.args)
    }
}

/// Borrowed counterpart to [`PreservedRequest`] used by [`JinjaTemplate`] to
/// avoid cloning `tools` and `args` before rendering.
pub(in crate::render) struct PreservedRefRequest<'a> {
    pub tools: Option<&'a [Value]>,
    pub args: &'a HashMap<String, Value>,
    pub add_generation_prompt: bool,
}

impl OAIChatLikeRequest for PreservedRefRequest<'_> {
    fn model(&self) -> String {
        String::new()
    }

    fn messages(&self) -> minijinja::Value {
        minijinja::Value::from(Vec::<minijinja::Value>::new())
    }

    fn tools(&self) -> Option<minijinja::Value> {
        self.tools.map(minijinja::Value::from_serialize)
    }

    fn should_add_generation_prompt(&self) -> bool {
        self.add_generation_prompt
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
        Some(self.args)
    }
}

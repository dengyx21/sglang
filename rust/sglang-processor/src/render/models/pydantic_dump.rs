//! The pydantic dumps of SGLang's `ChatCompletionRequest` that the model
//! renderers build their templates and encoders from.

use serde_json::{Map, Value, json};

use super::schema_types::normalize_json_schema_types;
use crate::render::RenderError;

/// The request's `continue_final_message`, coerced as pydantic's `bool`.
pub fn continues_final_message(request: &Value) -> Result<bool, String> {
    request
        .get("continue_final_message")
        .map_or(Ok(false), pydantic_bool)
}

/// `_handle_last_assistant_message`: the `continue_final_message` prefix, taken
/// off a final assistant turn with text content; without the flag that turn
/// renders as a user turn unless it carries `reasoning_content` for the
/// template to render.
pub(crate) fn split_continuation(messages: &mut Vec<Value>, continuing: bool) -> String {
    let Some(last) = messages.last_mut().filter(|m| m["role"] == "assistant") else {
        return String::new();
    };
    let Some(content) = last["content"].as_str().map(str::to_owned) else {
        return String::new();
    };
    if continuing {
        messages.pop();
        return content;
    }
    if last["reasoning_content"].is_null() {
        *last = json!({"role": "user", "content": content});
    }
    String::new()
}

/// The pydantic dump SGLang renders: roles lowercased, assistant `reasoning`
/// promoted to `reasoning_content` when unset (`_reasoning_alias`), unknown
/// and null fields dropped, `user` reduced to role and content, and null
/// content blanked.
pub(super) fn engine_message(message: Value) -> Value {
    let mut message = match message {
        Value::Object(message) => message,
        _ => Map::new(),
    };
    let role = message
        .get("role")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_lowercase();
    if role == "assistant"
        && message.get("reasoning_content").is_none_or(Value::is_null)
        && let Some(reasoning) = message.get("reasoning").filter(|v| v.is_string()).cloned()
    {
        message.insert("reasoning_content".into(), reasoning);
    }
    let kept: &[&str] = if role == "user" {
        &["content"]
    } else {
        &[
            "content",
            "tool_call_id",
            "name",
            "reasoning_content",
            "tool_calls",
            "tools",
        ]
    };
    message.retain(|key, value| kept.contains(&key.as_str()) && !value.is_null());
    message.insert("role".into(), role.into());
    message.entry("content").or_insert_with(|| "".into());
    if let Some(Value::Array(calls)) = message.get_mut("tool_calls") {
        calls
            .iter_mut()
            .for_each(|call| *call = tool_call_dump(call));
    }
    message.into()
}

/// `ToolCall.model_dump()`: its declared fields only, unset ones null.
fn tool_call_dump(call: &Value) -> Value {
    let function = &call["function"];
    json!({
        "id": call["id"],
        "index": call["index"],
        "type": "function",
        "function": {"name": function["name"], "arguments": function["arguments"]},
    })
}

/// Each assistant tool call's `function.arguments`, absent ones as `null`.
pub(super) fn tool_arguments(message: &mut Value) -> impl Iterator<Item = &mut Value> {
    let is_assistant = message["role"] == "assistant";
    message
        .get_mut("tool_calls")
        .filter(|_| is_assistant)
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
        .filter_map(|call| call.get_mut("function")?.as_object_mut())
        .map(|function| function.entry("arguments").or_insert(Value::Null))
}

/// `Tool.model_dump()`'s `function` for each request tool, typed `"function"`;
/// the encoder serializes it verbatim.
pub(super) fn normalize_tools(tools: &[Value]) -> Result<Vec<Value>, String> {
    tools
        .iter()
        .map(|tool| Ok(json!({"type": "function", "function": function_dump(tool)?})))
        .collect()
}

/// `validate_assistant_tool_call_names` + `normalize_assistant_tool_call_arguments(strict=True)`:
/// each assistant call must have a non-empty string `function.name`, and string
/// arguments must parse to a JSON object. Nesting beyond serde_json's recursion
/// limit, which orjson parses, is left to the engine.
pub(super) fn parse_tool_arguments(message: &mut Value) -> Result<(), RenderError> {
    if message["role"] != "assistant" {
        return Ok(());
    }
    let calls = message.get_mut("tool_calls").and_then(Value::as_array_mut);
    for (index, call) in calls.into_iter().flatten().enumerate() {
        let Some(function) = call.get_mut("function").and_then(Value::as_object_mut) else {
            continue;
        };
        if function
            .get("name")
            .and_then(Value::as_str)
            .is_none_or(str::is_empty)
        {
            return Err(format!("tool_calls[{index}]: 'function.name' is required").into());
        }
        if let Some(arguments) = function.get_mut("arguments")
            && let Some(text) = arguments.as_str()
        {
            let parsed = serde_json::from_str::<Value>(text).map_err(|error| {
                if error.to_string().starts_with("recursion limit exceeded") {
                    RenderError::Declined("deeply nested tool arguments".into())
                } else {
                    "Assistant tool call function.arguments must be valid JSON.".into()
                }
            })?;
            if !parsed.is_object() {
                return Err("Assistant tool call function.arguments must be a JSON object.".into());
            }
            *arguments = parsed;
        }
    }
    Ok(())
}

/// `protocol.py::Function.model_dump()`, after `Tool._propagate_defer_loading`
/// and `_validate_request`'s schema-type normalization. `Function._serialize`
/// keeps the keys in the order the client sent them, then the rest as declared,
/// and leaves out an unset `strict` or `defer_loading`.
pub(crate) fn function_dump(tool: &Value) -> Result<Map<String, Value>, String> {
    let f = &tool["function"];
    let name = f["name"].as_str().ok_or("tool function requires name")?;
    let flag = |value: Option<&Value>| {
        value
            .filter(|value| !value.is_null())
            .map(pydantic_bool)
            .transpose()
    };
    let defer = match flag(f.get("defer_loading"))? {
        Some(defer) => Some(defer),
        None => flag(tool.get("defer_loading"))?,
    };
    let mut parameters = f["parameters"].clone();
    normalize_json_schema_types(&mut parameters);
    let declared = [
        ("description", Some(f["description"].clone())),
        ("name", Some(name.into())),
        ("parameters", Some(parameters)),
        ("strict", flag(f.get("strict"))?.map(Value::from)),
        ("defer_loading", defer.map(Value::from)),
    ];
    let sent = f
        .as_object()
        .into_iter()
        .flat_map(|function| function.keys().map(String::as_str));
    let mut function = Map::new();
    for key in sent.chain(declared.iter().map(|(key, _)| *key)) {
        if let Some((_, Some(value))) = declared.iter().find(|(name, _)| *name == key) {
            function.entry(key).or_insert_with(|| value.clone());
        }
    }
    Ok(function)
}

pub(crate) use crate::chat_protocol::pydantic_bool;

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{engine_message, parse_tool_arguments, split_continuation};

    #[test]
    fn split_continuation_keeps_assistant_with_reasoning_content() {
        for reasoning in [json!("thought"), json!("")] {
            let mut messages = vec![
                json!({"role": "user", "content": "Hi"}),
                json!({"role": "assistant", "content": "Partial", "reasoning_content": reasoning}),
            ];
            let original = messages.clone();
            assert_eq!(split_continuation(&mut messages, false), "");
            assert_eq!(messages, original);
        }

        for reasoning in [None, Some(json!(null))] {
            let mut assistant = json!({"role": "assistant", "content": "Partial"});
            if let Some(value) = reasoning {
                assistant["reasoning_content"] = value;
            }
            let mut messages = vec![json!({"role": "user", "content": "Hi"}), assistant];
            assert_eq!(split_continuation(&mut messages, false), "");
            assert_eq!(messages[1], json!({"role": "user", "content": "Partial"}));
        }

        let mut messages = vec![
            json!({"role": "user", "content": "Hi"}),
            json!({"role": "assistant", "content": "Partial", "reasoning_content": "thought"}),
        ];
        assert_eq!(split_continuation(&mut messages, true), "Partial");
        assert_eq!(messages.len(), 1);
    }

    #[test]
    fn engine_message_promotes_assistant_reasoning_alias() {
        for role in ["assistant", "ASSISTANT"] {
            let dumped = engine_message(json!({
                "role": role,
                "content": "Ans",
                "reasoning": "Thought",
            }));
            assert_eq!(dumped["role"], "assistant");
            assert_eq!(dumped["reasoning_content"], "Thought");
            assert!(dumped.get("reasoning").is_none());

            let dumped_null = engine_message(json!({
                "role": role,
                "content": "Ans",
                "reasoning": "Thought",
                "reasoning_content": null,
            }));
            assert_eq!(dumped_null["reasoning_content"], "Thought");
        }

        let explicit_wins = engine_message(json!({
            "role": "assistant",
            "content": "Ans",
            "reasoning": "Fallback",
            "reasoning_content": "Explicit",
        }));
        assert_eq!(explicit_wins["reasoning_content"], "Explicit");
        assert!(explicit_wins.get("reasoning").is_none());

        let non_string_ignored = engine_message(json!({
            "role": "assistant",
            "content": "Ans",
            "reasoning": 42,
        }));
        assert!(non_string_ignored.get("reasoning_content").is_none());

        let user_ignored = engine_message(json!({
            "role": "user",
            "content": "Hi",
            "reasoning": "Thought",
        }));
        assert_eq!(user_ignored, json!({"role": "user", "content": "Hi"}));
    }

    #[test]
    fn parse_tool_arguments_requires_function_name() {
        for name in [json!(null), json!(""), json!(123)] {
            let mut message = engine_message(json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{"id": "a", "type": "function", "function": {"name": name, "arguments": "{}"}}],
            }));
            assert!(matches!(
                parse_tool_arguments(&mut message),
                Err(crate::render::RenderError::Failed(msg)) if msg.contains("'function.name' is required")
            ));
        }
    }
}
